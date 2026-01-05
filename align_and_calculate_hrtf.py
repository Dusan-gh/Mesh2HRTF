#!/usr/bin/env python3
import os, json, shutil, sys, math, subprocess, glob, re, trimesh, bpy
from mathutils import Vector
from datetime import datetime
from pathlib import Path
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from distutils.dir_util import copy_tree
from ply_to_stl import ply_to_stl

from mesh2hrtf import manage_numcalc, output2hrtf
import mesh2hrtf as m2h

# ---------- viz colors ----------
ORANGE = np.array([255, 165, 0, 255], dtype=np.uint8) 
PURPLE = np.array([128, 0, 128, 255], dtype=np.uint8)
RED    = np.array([255, 0, 0, 255],   dtype=np.uint8)   # +X
GREEN  = np.array([0, 255, 0, 255],   dtype=np.uint8)   # +Y
BLUE   = np.array([0, 0, 255, 255],   dtype=np.uint8)   # +Z
CYAN = np.array([0, 255, 255, 255], dtype=np.uint8)
GOLD = np.array([255, 215, 0, 255], dtype=np.uint8)

# ---------- normals / concave-vs-convex ----------

def infer_shape_mode(V, F):
    """
    Decide whether to reward 'concave' (outside view) or 'convex' (inside view)
    by average vertex normal direction vs. center.
    """
    try:
        if F is None or len(F) == 0:
            return 'concave'
        m = trimesh.Trimesh(vertices=V, faces=F, process=False)
        n = m.vertex_normals                     # (N,3)
        c = V.mean(axis=0)
        s = np.mean(np.einsum('ij,ij->i', n, V - c))
        return 'concave' if s > 0 else 'convex'
    except Exception:
        return 'concave'


def _shape_abs_radial(vertex, nbrs_pts, outward_dir):
    """
    Like _shape_score_radial but returns |signed distance| (strength of bowl/outdent),
    so we don't care whether normals are inward or outward.
    """
    if nbrs_pts is None or len(nbrs_pts) < 5:
        return 0.0
    ctr = nbrs_pts.mean(axis=0)
    C = np.cov((nbrs_pts - ctr).T)
    w, U = np.linalg.eigh(C) 
    n = U[:, 0]
    if (vertex - ctr).dot(outward_dir) < 0:
        n = -n
    d = (vertex - ctr).dot(n)
    return abs(d)

def _prior_penalty_mid_xz(p, x_mid, x_span, z_mid, z_span):
    """Gentle prior: prefer mid-depth (X) and mid-height (Z)."""
    if x_span <= 1e-9 or z_span <= 1e-9:
        return 0.0
    px = abs(p[0] - x_mid) / x_span
    pz = abs(p[2] - z_mid) / z_span
    return 0.20*px + 0.50*pz

def _lateral_front_penalty(p, mu, x0, y0, spans):
    """
    Extra term to downweight eyes and reward lateral direction.
    Returns a small number added to the local shape score.
    """
    v = p - mu
    xspan, yspan, zspan = spans
    fx = max(0.0, v.dot(x0)) / (xspan + 1e-12)                         # forward fraction
    lat = abs((v / (np.linalg.norm(v) + 1e-12)).dot(y0))                # |cos to lateral|
    return -0.6 * fx + 0.2 * lat


def _signed_inward_along_dir(vertex, nbrs_pts, outward_dir):
    """
    Positive when the point is inward (concave).
    Robust to inside/out meshes because we orient the plane normal with outward_dir.
    """
    if nbrs_pts is None or len(nbrs_pts) < 5:
        return 0.0
    ctr = nbrs_pts.mean(axis=0)
    C = np.cov((nbrs_pts - ctr).T)
    w, U = np.linalg.eigh(C)
    n = U[:, 0]  # smallest-eigvec ≈ local plane normal
    if (vertex - ctr).dot(outward_dir) < 0:
        n = -n
    d = (vertex - ctr).dot(n)
    return -d  # inward = positive


# ---------- ear-first, pose-free detection ----------
def detect_ears_pose_free(V, F, *,
                          z_trim=(12, 88), x_gate=(15, 85),
                          subsample_max=6000, k_local=60,
                          topK=400):
    """
    Pose-free ear detection with *independent* per-side selection.
    Returns (c_left, c_right, idx_left, idx_right, mode) in original coordinates.

    Key changes vs. prior version:
      - Both ears are selected with the same local ear-likeness objective.
      - No peer-driven ring/envelope/mirror constraints.
      - A soft bilateral sanity check validates/adjusts the weaker side.
    """
    N = len(V)
    mu = V.mean(axis=0)

    # --- PCA frame
    X0 = V - mu
    C = np.cov(X0.T)
    w, U = np.linalg.eigh(C)
    U = U[:, np.argsort(w)[::-1]]     # desc order
    y0, z0, x0 = U[:, 0], U[:, 1], U[:, 2]   # lateral, vertical, front-back

    # --- trim candidates by robust Z and X extents in PCA frame
    z_proj = X0 @ z0
    x_proj = X0 @ x0
    zmin, zmax = np.percentile(z_proj, list(z_trim))
    keep = (z_proj >= zmin) & (z_proj <= zmax)
    if keep.any():
        xlo, xhi = np.percentile(x_proj[keep], list(x_gate))
    else:
        xlo, xhi = np.percentile(x_proj, list(x_gate))
    keep = keep & (x_proj >= xlo) & (x_proj <= xhi)

    idx_all = np.nonzero(keep)[0]
    if len(idx_all) < 200: # too few points left
        idx_all = np.arange(N)

    # global KNN for local neighborhoods
    from sklearn.neighbors import NearestNeighbors
    nbrs = NearestNeighbors(n_neighbors=min(64, len(V)), algorithm='auto').fit(V)

    # --- global spans & mids for priors
    spans = np.ptp(V, axis=0)
    mids = V.min(axis=0) + 0.5 * spans
    x_mid, z_mid = mids[0], mids[2]
    x_span, z_span = spans[0], spans[2]

    # --- full spans for mild frontal/lateral penalties
    P_all = V - mu
    PY = P_all @ y0
    PX = P_all @ x0
    PZ = P_all @ z0
    yspan_full = np.ptp(PY) + 1e-12
    xspan_full = np.ptp(PX) + 1e-12
    zspan_full = np.ptp(PZ) + 1e-12

    # --- local ear-likeness score
    def _ear_local_score(i):
        # neighborhood
        _, loc = nbrs.kneighbors(V[i].reshape(1, -1), n_neighbors=min(70, len(V)))
        loc = loc.ravel()

        v = V[i] - mu
        nv = np.linalg.norm(v)
        outward = v / (nv + 1e-12)

        s_abs = _shape_abs_radial(V[i], V[loc], outward)              # bowl/pointedness strength
        pen_mid_xz = _prior_penalty_mid_xz(V[i], x_mid, x_span, z_mid, z_span)
        bias_lat_f = _lateral_front_penalty(V[i], mu, x0, y0, spans)

        inward_side = _signed_inward_along_dir(
            V[i], V[loc], (np.sign(v @ y0) or 1.0) * y0
        )  # eyes/nostrils lateral
        inward_front = _signed_inward_along_dir(V[i], V[loc], x0)  # eyes/nostrils concavity

        # final score:
        # +bowl/pointedness
        sc = (
            1.0 * s_abs
            + 1.6 * max(inward_side, 0.0)
            - 1.0 * max(inward_front, 0.0)
            - 0.5 * pen_mid_xz
            + 0.2 * bias_lat_f
        )
        return sc

    # --- split candidates by sign of Y in PCA frame
    left_idxs = idx_all[PY[idx_all] > 0]
    right_idxs = idx_all[PY[idx_all] < 0]
    if len(left_idxs) == 0 or len(right_idxs) == 0:
        # degenerate case: split by median Y
        y_med = np.median(PY[idx_all])
        left_idxs = idx_all[PY[idx_all] > y_med]
        right_idxs = idx_all[PY[idx_all] <= y_med]

    if len(left_idxs) == 0 or len(right_idxs) == 0:
        # still degenerate: just pick extremes
        iL = int(np.argmax(PY))
        iR = int(np.argmin(PY))
        cL, cR = V[iL], V[iR]
        return cL, cR, iL, iR, infer_shape_mode(V, F)

    # score all candidates per side
    left_scores = np.array([_ear_local_score(i) for i in left_idxs], dtype=np.float32)
    right_scores = np.array([_ear_local_score(i) for i in right_idxs], dtype=np.float32)

    # pick top-K per side for refinement
    K_side = min(max(40, topK // 8), 120)  # adjustable
    orderL = np.argsort(left_scores)[-min(K_side, len(left_scores)):]
    orderR = np.argsort(right_scores)[-min(K_side, len(right_scores)):]
    topL = left_idxs[orderL]
    topR = right_idxs[orderR]

    # refinement: re-score candidates in local bubble, pick best
    def refine_independent(i_seed):
        # candidates in local bubble
        _, cand = nbrs.kneighbors(V[i_seed].reshape(1, -1), n_neighbors=min(160, len(V)))
        cand = cand.ravel()

        best_i, best_sc = i_seed, -1e9
        for i in cand:
            sc = _ear_local_score(i)

            # extra mild penalties
            py = abs(((V[i] - mu) @ y0))
            px = abs(((V[i] - mu) @ x0))
            sc -= 0.4 * (px / (xspan_full + 1e-12))
            if py < 0.25 * yspan_full:
                sc -= 1.0  # too close to midline

            if sc > best_sc:
                best_sc, best_i = sc, i
        return V[best_i], int(best_i), float(best_sc)

    # final selection
    iL0 = topL[np.argmax(left_scores[orderL])]
    iR0 = topR[np.argmax(right_scores[orderR])]
    cL, idxL, scL = refine_independent(iL0)
    cR, idxR, scR = refine_independent(iR0)

    # --- bilateral sanity check
    def proj_trip(p):
        v = p - mu
        return abs(v @ y0), abs(v @ x0), (v @ z0)

    rL, fL, hL = proj_trip(cL)
    rR, fR, hR = proj_trip(cR)

    ok = True
    if abs(rL - rR) > 0.15 * yspan_full:
        ok = False          # lateral mismatch
    if abs(hL - hR) > 0.20 * zspan_full:
        ok = False          # height mismatch
    if (fL + fR) / (2.0 * (xspan_full + 1e-12)) > 0.28:
        ok = False          # too far forward

    if not ok:
        # refine the weaker side by trying other candidates
        # determine weaker side
        replace_left = (scL < scR)
        pool = topL if replace_left else topR

        # sort pool by pre-refinement score, descending
        pre_scores = left_scores if replace_left else right_scores
        # careful: pre_scores align with left_idxs/right_idxs; build an index map
        side_idxs = left_idxs if replace_left else right_idxs
        rank_order = np.argsort(pre_scores)[::-1]

        # reference values from the stronger side
        r_ref, f_ref, h_ref = (rR, fR, hR) if replace_left else (rL, fL, hL)
        idx_ref = idxR if replace_left else idxL

        tried = {idxL, idxR}
        for k in rank_order[:min(len(rank_order), 20)]:  # try top 20 candidates
            cand_i = int(side_idxs[k])
            if cand_i in tried:
                continue
            tried.add(cand_i)
            cC, idxC, scC = refine_independent(cand_i)
            rC, fC, hC = proj_trip(cC)
            ok2 = (
                abs(rC - r_ref) <= 0.15 * yspan_full and
                abs(hC - h_ref) <= 0.20 * zspan_full and
                ((fC + f_ref) / (2.0 * (xspan_full + 1e-12)) <= 0.28)
            )
            if ok2:
                if replace_left:
                    cL, idxL, scL = cC, idxC, scC
                else:
                    cR, idxR, scR = cC, idxC, scC
                break

    descL = orderL[np.argsort(left_scores[orderL])[::-1]]
    descR = orderR[np.argsort(right_scores[orderR])[::-1]]
    cand_left  = left_idxs[descL].tolist()
    cand_right = right_idxs[descR].tolist()

    mode = infer_shape_mode(V, F)  # determine concave-vs-convex
    extras = {
        "cand_left":  cand_left,
        "cand_right": cand_right
    }
    return cL, cR, idxL, idxR, mode, extras


# ---------- build axes from ears + nose protrusion ----------

def axes_from_ears(V, cL, cR):
    """
    Frame:
      +Y : left -> right (ear-to-ear)
      +Z : up (chosen by robust cap score on XZ plane after Y alignment)
      +X : forward (nose) = Z x Y (right-handed)
    Returns V_rot, R (3x3), with det(R)=+1
    """
    mu = V.mean(axis=0)
    eY = np.array([0., 1., 0.])
    eX = np.array([1., 0., 0.])

    # Rotate ears to +Y axis
    y_hat = cL - cR
    y_hat /= (np.linalg.norm(y_hat) + 1e-12)
    T1 = trimesh.geometry.align_vectors(y_hat, eY)         # 4x4
    R1 = T1[:3, :3]
    V1 = (V - mu) @ R1.T + mu
    cL1 = (cL - mu) @ R1.T + mu
    cR1 = (cR - mu) @ R1.T + mu

    # Find +Z (up) direction by scoring projections in XZ plane
    # score(theta) = P95( proj_+ ) - P75( |proj_-| ), where proj = <v, z_dir>
    # Use a mid-Y band to avoid ears/shoulders bias
    Y = V1[:, 1]
    y_mid = 0.5 * (cL1[1] + cR1[1])
    yspan = np.ptp(Y) + 1e-12
    band = np.abs(Y - y_mid) <= 0.35 * yspan
    P = V1[band] - mu
    if P.shape[0] < 200:
        P = V1 - mu  # fallback to all points

    XZ = P[:, [0, 2]]
    thetas = np.linspace(0.0, 2*np.pi, 721, endpoint=True)  # 0.5° steps
    dirs = np.stack([np.cos(thetas), np.sin(thetas)], axis=1)      # (K,2)
    projs = XZ @ dirs.T                                            # (N,K)
    p95_pos = np.percentile(np.maximum(projs, 0.0), 95, axis=0)
    p75_neg = np.percentile(np.maximum(-projs, 0.0), 75, axis=0)
    scores = p95_pos - p75_neg
    k = int(np.argmax(scores))
    z_dir_pre = np.array([dirs[k,0], 0.0, dirs[k,1]])               # lift to 3D
    z_hat = z_dir_pre / (np.linalg.norm(z_dir_pre) + 1e-12)

    # rotate around +Y so z_dir_pre becomes +Z
    # angle between +Z and z_hat
    ang = np.arctan2(z_hat[0], z_hat[2])  # angle from +Z to z_hat
    ca, sa = np.cos(-ang), np.sin(-ang)
    R2 = np.array([[ ca, 0.0, -sa],
                   [ 0.0, 1.0,  0.0],
                   [ sa, 0.0,  ca ]], dtype=float)

    # final rotation
    R = R2 @ R1
    V2 = (V - mu) @ R.T + mu

    # 3) Build +X = Z x Y
    # After step 2, Z is up-ish and Y is ear-to-ear. Define X = Z x Y.
    Yw = (R @ eY)        # world +Y
    Zw = (R @ np.array([0.,0.,1.]))
    Xw = np.cross(Zw, Yw)
    # Orthonormalize
    Yw /= (np.linalg.norm(Yw) + 1e-12)
    Zw -= (Zw @ Yw) * Yw; Zw /= (np.linalg.norm(Zw) + 1e-12)
    Xw = np.cross(Zw, Yw); Xw /= (np.linalg.norm(Xw) + 1e-12)

    R = np.vstack([Xw, Yw, Zw])  # rows are target axes
    if np.linalg.det(R) < 0:
        R[0,:] *= -1  # flip X, keep RH system
    V3 = (V - mu) @ R.T + mu

    # Final sign rules:
    Xc, Yc, Zc = V3[:,0], V3[:,1], V3[:,2]
    # +Z should be up
    if Zc.max() < abs(Zc.min()):
        R = np.diag([-1, 1, -1]) @ R
        V3 = (V - mu) @ R.T + mu
        Xc, Yc, Zc = V3[:,0], V3[:,1], V3[:,2]
    # ensure +X is forward (nose)
    # decide by comparing counts beyond 70% of max extent
    thr = 0.70 * max(Xc.max(), abs(Xc.min())) + 1e-9
    pos_count = int((Xc >=  thr).sum())
    neg_count = int((Xc <= -thr).sum())
    if pos_count > neg_count:  # if +X looks like the broad back, flip
        R = np.diag([-1, -1, 1]) @ R
        V3 = (V - mu) @ R.T + mu
        Xc, Yc = V3[:,0], V3[:,1]
    # ensure +Y is LEFT (left ear higher Y)
    cL3 = (cL - mu) @ R.T + mu
    cR3 = (cR - mu) @ R.T + mu
    if cL3[1] < cR3[1]:
        R = np.diag([-1, -1, 1]) @ R
        V3 = (V - mu) @ R.T + mu

    return V3, R

# ---------- recenter, scale, sources ----------

def recenter_at_mid_ears(V, cL, cR):
    origin = 0.5*(cL + cR)
    return V - origin, origin

def estimate_scale_m(vertices, target_head_width_m=155, lateral_axis=1):
    span = np.ptp(vertices[:, lateral_axis])
    return (target_head_width_m / span) if span > 0 else 1.0

def inward_offset(point, axis=0, offset=0.002):
    p = point.copy()
    p[axis] += offset
    return p


def nearest_face_to_point(mesh, p):
    centers = mesh.triangles_center
    di = np.argmin(np.einsum('ij,ij->i', centers - p, centers - p))
    return int(di)

def color_face_vertices(mesh, fidx, color=PURPLE):
    if mesh.visual.vertex_colors is None or len(mesh.visual.vertex_colors) != len(mesh.vertices):
        base = np.full((len(mesh.vertices), 4), 200, dtype=np.uint8)
        base[:,3] = 255; mesh.visual.vertex_colors = base
    vids = mesh.faces[fidx]
    mesh.visual.vertex_colors[vids] = color


# === MOD: helper to score a bilateral pair from index lists (used with detR extras)
def _score_pair_geometry(V, iL, iR):
    mu = V.mean(axis=0)
    X0 = V - mu
    C  = np.cov(X0.T)
    w, U = np.linalg.eigh(C)
    U    = U[:, np.argsort(w)[::-1]]
    y0, z0, x0 = U[:,0], U[:,1], U[:,2]

    P  = V - mu
    PY = P @ y0; PX = P @ x0; PZ = P @ z0
    yspan = np.ptp(PY) + 1e-12
    xspan = np.ptp(PX) + 1e-12
    zspan = np.ptp(PZ) + 1e-12

    pyL, pxL, pzL = (V[iL]-mu) @ y0, (V[iL]-mu) @ x0, (V[iL]-mu) @ z0
    pyR, pxR, pzR = (V[iR]-mu) @ y0, (V[iR]-mu) @ x0, (V[iR]-mu) @ z0

    if np.sign(pyL) * np.sign(pyR) != -1:
        return -1e9
    dy  = abs(pyL - pyR) / yspan
    fwd = (abs(pxL) + abs(pxR)) / (2*xspan)
    dz  = abs(pzL - pzR) / zspan
    sym = abs(pyL + pyR) / (0.5*yspan)
    return 3.0*dy - 1.1*fwd - 1.0*dz - 0.6*sym

def ensure_empty_dir(p: Path):
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)

# ------------------- pipeline -------------------

def build_project_from_ply(ply_path, out_dir, numcalc_dir=None,
                           target_head_width_m=155, source_area_m2=3.5e-5,
                           max_freq=6000.0, f_step=100.0,
                           lateral_axis=1):  # keep 1 (Y) for scaling
    """
    Fully automatic: ear-first axis definition, then Mesh2HRTF.
    """
    ply_path = Path(ply_path).resolve()
    out_dir  = Path(out_dir).resolve()
    ensure_empty_dir(out_dir)

    # Load mesh
    base = trimesh.load(ply_path, process=False)
    V = np.asarray(base.vertices)
    F = np.asarray(base.faces)
    print(f"Loaded mesh: {ply_path.name}, verts={len(V)}, faces={len(F)}")

    # Pose-free ear detection (robust to incomplete back / tilted scans)
    detL = detect_ears_pose_free(V, F, z_trim=(25, 75))
    detR = detect_ears_pose_free(V, F, z_trim=(25, 75), x_gate=(0, 100))

    # === MOD: use detL pair as Pair A (purple); pull candidates from detR.extras for Pair B (red)
    # detL unpack (accept both 5-tuple or 6-tuple)
    if len(detL) == 5:
        c1A, c2A, idx1A, idx2A, shape_modeL = detL
        extrasL = None
    else:
        c1A, c2A, idx1A, idx2A, shape_modeL, extrasL = detL

    # detR unpack; get candidate lists
    if len(detR) == 5:
        c1Rtmp, c2Rtmp, idx1Rtmp, idx2Rtmp, shape_modeR = detR
        extrasR = None
    else:
        c1Rtmp, c2Rtmp, idx1Rtmp, idx2Rtmp, shape_modeR, extrasR = detR

    # Build best pair from detR extras if available; otherwise fall back to detR's pair
    if extrasR and extrasR.get("cand_left") and extrasR.get("cand_right"):
        Ls = extrasR["cand_left"]
        Rs = extrasR["cand_right"]
        best = (-1e9, None, None)
        # Try a modest cross-product
        for iL in Ls[:80]:
            for iR in Rs[:80]:
                s = _score_pair_geometry(V, int(iL), int(iR))
                if s > best[0]:
                    best = (s, int(iL), int(iR))
        if best[1] is not None:
            idx1B, idx2B = best[1], best[2]
        else:
            idx1B, idx2B = idx1Rtmp, idx2Rtmp
    else:
        idx1B, idx2B = idx1Rtmp, idx2Rtmp
    # === MOD END

    c1, c2, idx1, idx2, shape_mode = c1A, c2A, idx1A, idx2A, shape_modeL

    # Build axes from ears (+Y along ear line), +X by protrusion, Z = X×Y
    V_aligned, R = axes_from_ears(V, c1, c2)

    print("det(R) =", np.linalg.det(R))
    print("extents X+ / X-:", V_aligned[:,0].max(), abs(V_aligned[:,0].min()))
    print("extents Y+ / Y-:", V_aligned[:,1].max(), abs(V_aligned[:,1].min()))
    print("extents Z+ / Z-:", V_aligned[:,2].max(), abs(V_aligned[:,2].min()))

    # After alignment, compute true L/R and recalc centers (for clean outputs)
    mu = V.mean(axis=0)
    c1a = (c1 - mu) @ R.T + mu
    c2a = (c2 - mu) @ R.T + mu
    if c1a[1] >= c2a[1]:
        cL_raw, cR_raw = c1a, c2a
    else:
        cL_raw, cR_raw = c2a, c1a

    # Recenter origin at mid-ears
    V_centered, origin_ears = recenter_at_mid_ears(V_aligned, cL_raw, cR_raw)
    cL0 = cL_raw - origin_ears
    cR0 = cR_raw - origin_ears

    # Scale to meters using ear-to-ear span (Y)
    s = estimate_scale_m(V_centered, target_head_width_m=target_head_width_m, lateral_axis=lateral_axis)
    V_m = V_centered * s
    cL  = cL0 * s
    cR  = cR0 * s

    # Sources slightly 'inward' along X
    srcL = inward_offset(cL, axis=0, offset=+0.002) if False else inward_offset(cL, axis=0, offset=+0.002)  # keep behavior
    srcR = inward_offset(cR, axis=0, offset=-0.002)

    # Export aligned/centered/scaled mesh
    mesh_aligned = trimesh.Trimesh(vertices=V_m, faces=F, process=False)
    mesh_path = out_dir / "clean_model.ply"
    mesh_aligned.export(mesh_path)
    print(f"Saved aligned+centered+scaled mesh → {mesh_path}")

    # Visualization export
    marked = mesh_aligned.copy()

    # Pair A (from detL) in PURPLE
    fL_A = nearest_face_to_point(marked, V_m[idx1])
    fR_A = nearest_face_to_point(marked, V_m[idx2])
    color_face_vertices(marked, fL_A, PURPLE)
    color_face_vertices(marked, fR_A, PURPLE)

    # Pair B (from detR extras) in RED (if you kept it)
    fL_B = nearest_face_to_point(marked, V_m[idx1B])
    fR_B = nearest_face_to_point(marked, V_m[idx2B])
    color_face_vertices(marked, fL_B, RED)
    color_face_vertices(marked, fR_B, RED)

    # === MOD: new CYAN extras from detR, filtered by Z band around left ear
    seen_faces = {fL_A, fR_A, fL_B, fR_B}

    # PCA frame on original V to get stable vertical axis
    _mu = V.mean(axis=0)
    _C  = np.cov((V - _mu).T)
    _w, _U = np.linalg.eigh(_C)
    _U     = _U[:, np.argsort(_w)[::-1]]
    _z0    = _U[:, 1]  # only stable vertical

    # Z of left ear (from Pair A / detL) and head Z span
    _zproj  = (V - _mu) @ _z0
    _zspan  = np.ptp(_zproj) + 1e-12
    _zL     = (V[idx1] - _mu) @ _z0

    # Z tolerance (± fraction of head height) — tweak if you like
    z_tol_frac = 0.1  # ±8%
    _z_lo = _zL - z_tol_frac * _zspan
    _z_hi = _zL + z_tol_frac * _zspan

    # helper to mark a single vertex (by index in *original* V) on the scaled/aligned mesh
    def _mark_cyan_vertex_by_index(vi: int):
        if vi < 0 or vi >= len(V_m):
            return
        f = nearest_face_to_point(marked, V_m[vi])  # note: we color in the aligned/scaled mesh
        if f in seen_faces:
            return
        color_face_vertices(marked, f, CYAN)
        seen_faces.add(f)

    # Gather extras and filter by Z band around left ear
    if extrasR:
        candL = [int(i) for i in (extrasR.get("cand_left")  or [])]
        candR = [int(i) for i in (extrasR.get("cand_right") or [])]
        cyan_idxs = candL + candR

        # Z filter in original coordinates
        filtered = []
        for vi in cyan_idxs:
            zi = (V[vi] - _mu) @ _z0
            if _z_lo <= zi <= _z_hi:
                filtered.append(vi)

        # color only the filtered ones as CYAN
        orig_set = set(map(int, cyan_idxs))
        filt_set = set(map(int, filtered))
        rejected = sorted(orig_set - filt_set)
        rejectedR = sorted(set(candR) - filt_set)
        for vi in rejectedR:
            _mark_cyan_vertex_by_index(vi)

        #print(f"[viz] CYAN extras after Z filter: {len(rejectedR)} kept (band = ±{int(z_tol_frac*100)}% height)")

    if rejectedR:
        left_p = V[idx1]  # left ear point from Pair A
        rej_idx = np.array(rejectedR, dtype=int)

        # compute squared distances from left ear point
        diffs = V[rej_idx] - left_p
        d2 = np.einsum('ij,ij->i', diffs, diffs)

        idx2B = int(rej_idx[np.argmax(d2)])  # chosen RIGHT index

        # Pair B faces in RED (updated)
        fR_B = nearest_face_to_point(marked, V_m[idx2B])
        
        # GET GOLD PAIR FROM USER SELECTION
        fL_gold = nearest_face_to_point(marked, V_m[idx1])
        fR_gold = nearest_face_to_point(marked, V_m[idx2B])
        color_face_vertices(marked, fL_gold, GOLD)
        color_face_vertices(marked, fR_gold, GOLD)
        print(f"[link] GOLD pair selected: left idx={idx1}, right idx={idx2B}")

        # --- RE-RUN THE ALIGNMENT USING THE GOLD PAIR ---
        if (fL_gold is not None) and (fR_gold is not None):
            # get original V,F again
            mesh0 = trimesh.Trimesh(vertices=V, faces=F, process=False)
            centers0 = mesh0.triangles_center
            cL_use = centers0[int(fL_gold)]
            cR_use = centers0[int(fR_gold)]

            # build axes from GOLD ears
            V_aligned, R = axes_from_ears(V, cR_use, cL_use)

            # Apply additional flips to standardize orientation:
            Ry180 = np.diag([-1.0, 1.0, -1.0])
            R = Ry180 @ R
            V_aligned = (V - V.mean(0)) @ R.T + V.mean(0)

            # 180° about Y (keeps Y, flips X and Z)
            Rx180 = np.diag([1.0, -1.0, -1.0])
            R = Rx180 @ R
            V_aligned = (V - V.mean(0)) @ R.T + V.mean(0)
            
            # recompute cL, cR in aligned frame
            mu = V.mean(axis=0)
            c1a = (cL_use - mu) @ R.T + mu
            c2a = (cR_use - mu) @ R.T + mu
            cL_raw, cR_raw = (c1a, c2a) if c1a[1] >= c2a[1] else (c2a, c1a)

            # recenter at mid-ears
            V_centered, origin_ears = recenter_at_mid_ears(V_aligned, cL_raw, cR_raw)
            cL0 = cL_raw - origin_ears
            cR0 = cR_raw - origin_ears

            # scale to meters
            s   = estimate_scale_m(V_centered, target_head_width_m=target_head_width_m, lateral_axis=lateral_axis)
            V_m = V_centered * s
            cL  = cL0 * s
            cR  = cR0 * s

            # Sources slightly 'inward' along X
            srcL = inward_offset(cL, axis=0, offset=+0.002)
            srcR = inward_offset(cR, axis=0, offset=-0.002)

            # Export aligned/centered/scaled mesh (overwrite)
            mesh_aligned = trimesh.Trimesh(vertices=V_m, faces=F, process=False)
            mesh_aligned.export(mesh_path)   # <-- overwrite clean_model.ply
            print(f"[GOLD] Re-saved aligned+centered+scaled mesh → {mesh_path}")

            # Visualize the GOLD pair on the mesh
            marked = mesh_aligned.copy()

        # export visualization with GOLD pair
        marked_path = out_dir / "clean_model_marked.ply"
        marked.export(marked_path)


    left_face_ids_gold  = [int(fL_gold)]
    right_face_ids_gold = [int(fR_gold)]
    left_faces  = sorted(list(left_face_ids_gold))   # use GOLD faces only
    right_faces = sorted(list(right_face_ids_gold))
    
    def face_centroid(V_m, F, face_indices):
        """Average centroid for one or more faces."""
        centers = []
        for fi in face_indices:
            vids = F[fi]             # (3,)
            verts = V_m[vids]        # (3,3)
            centers.append(verts.mean(axis=0))
        centers = np.vstack(centers)  # (k,3)
        return centers.mean(axis=0)   # (3,)



    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    GRADING_DIR = os.path.abspath(os.path.join(BASE_DIR, "mesh2hrtf-tools-code", "hrtf_mesh_grading_WindowsExe"))
    
    os.makedirs(GRADING_DIR, exist_ok=True)

    original = os.path.join(out_dir, "clean_model.ply")

    orig_stl  = os.path.join(GRADING_DIR, "3Dmesh_orig.stl")

    ply_to_stl(original,  orig_stl)

    bat_path = os.path.join(GRADING_DIR, "- run_hrtf_mesh_grading.bat")

    if not os.path.isfile(bat_path):
        raise FileNotFoundError(f"Could not find {bat_path}")

    result = subprocess.run(
            ["cmd", "/c", bat_path],
            cwd=GRADING_DIR,
            check=True,             # raises CalledProcessError if it fails
        )

    BLENDER_EXE = r"C:/Program Files/Blender Foundation/Blender 4.5/blender.exe"

    EXPORT_PATH = r"./mesh2hrtf-tools-code/NumCalc_WindowsExe"
    #NUMCALC_BAT = os.path.join(EXPORT_PATH, "- run_NumCalc_instance.bat")
    MESH2HRTF_PATH = r"./Mesh2HRTF/mesh2hrtf"
    FINALIZE_DIR = os.path.join("./mesh2hrtf-tools-code/Finalize_HRTF_simulation")
    SOFA_SCRIPT_PATH = os.path.join(FINALIZE_DIR, "finalize_hrtf_simulation.py")
    EAR_JSON = os.path.join(out_dir, "ear_positions.json")
    project_L   = os.path.join(EXPORT_PATH, "myHRTF_project_L")
    project_R   = os.path.join(EXPORT_PATH, "myHRTF_project_R")
    project_L_inp = os.path.join(project_L, "NumCalc", "source_1")
    project_R_inp = os.path.join(project_R, "NumCalc", "source_1")

    data = {
        "left_ear": face_centroid(V_m, F, left_faces).tolist(),
        "right_ear": face_centroid(V_m, F, right_faces).tolist(),
    }

    with open(EAR_JSON, 'w') as f:
        json.dump(data, f, indent=2)

    subprocess.run([
            BLENDER_EXE,
            "--background",
            "--factory-startup",                # start with clean scene
            "--python", os.path.join(BASE_DIR, "auto_mesh2hrtf_export.py"),
            "--",
            f"--grading-dir={GRADING_DIR}",
            f"--export-path={EXPORT_PATH}",
            f"--mesh2hrtf-path={MESH2HRTF_PATH}",
            f"--ear-json={EAR_JSON}",
        ], check=True)


    print("[*] Running manage_numcalc…")
    #if not os.path.isfile(NUMCALC_EXE): #AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
    #    raise FileNotFoundError(f"Could not find {NUMCALC_EXE}")

    #for p in (project_L_inp, project_R_inp):
    #subprocess.run(
    #        [NUMCALC_BAT],
    #        #cwd=p,
    #        check=True,             # raises CalledProcessError if it fails
    #    )

    if numcalc_dir:
        manage_numcalc(str(EXPORT_PATH), numcalc_path=str(numcalc_dir), confirm_errors=False, wait_time=60)
    else:
        manage_numcalc(str(EXPORT_PATH), confirm_errors=False)

    print("[*] Finalizing the SOFA files…")
    
    for p in (project_L, project_R):
        proj_name = os.path.basename(p)   
        dst = os.path.join(FINALIZE_DIR, proj_name)

        if not os.path.isdir(p) and not os.path.isdir(dst):
            raise FileNotFoundError(f"Project folder '{p}' not found in {src} or {dst}")

        # If already in FINALIZE_DIR, skip move
        if os.path.isdir(dst):
            print(f"[i] Project {p} already in {FINALIZE_DIR}")
            continue

        print(f"[*] Moving {p} -> {dst}")
        shutil.move(p, dst)

    if not os.path.isfile(SOFA_SCRIPT_PATH):
        raise FileNotFoundError(f"Could not find {SOFA_SCRIPT_PATH}")

    print("[*] Running finalize_hrtf_simulation.py …")

    # IMPORTANT: use the Python where 'mesh2hrtf' is installed
    subprocess.run(
        [sys.executable, "finalize_hrtf_simulation.py"],
        cwd=FINALIZE_DIR,
        check=True,
    )
# ------------------- CLI -------------------

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python auto_hrtf_from_ply.py <mesh.ply> <out_project_dir> [numcalc_dir]")
        sys.exit(1)
    ply = sys.argv[1]
    outp = sys.argv[2]
    numcalc = sys.argv[3] if len(sys.argv) >= 4 else None
    build_project_from_ply(ply, outp, numcalc_dir=numcalc)
