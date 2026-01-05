#!/usr/bin/env python3
import os, json, shutil, sys
from pathlib import Path
import numpy as np
import trimesh
from sklearn.cluster import KMeans

from mesh2hrtf import manage_numcalc, output2hrtf
import mesh2hrtf as m2h

# ------------------- utilities -------------------

def ensure_empty_dir(p: Path):
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)

def pca_align(vertices: np.ndarray):
    """
    Align mesh so:
      +X = left->right (widest axis),
      +Z = up (tallest axis),
      +Y = forward (remaining axis, right-handed).
    Returns rotated vertices and rotation matrix R (3x3).
    """
    V = vertices - vertices.mean(axis=0)
    C = np.cov(V.T)
    w, U = np.linalg.eigh(C)  # columns of U are eigenvectors
    # sort by variance (eigenvalues) descending
    order = np.argsort(w)[::-1]
    U = U[:, order]
    # U[:,0] -> widest axis, U[:,1] -> second, U[:,2] -> smallest
    # Build target basis: ex=(1,0,0), ez=(0,0,1), ey=(0,1,0)
    # We want U[:,0] -> ex, U[:,2] -> ez (tallest very often is middle, but we enforce via bbox)
    # We'll assign axes based on bbox extents after an initial rotation for robustness.
    R0 = U.T  # rotate into PCA space
    V0 = V @ R0.T
    # decide which PCA axis is tallest by extents
    extents = np.ptp(V0, axis=0)  # [ex, ey, ez] in PCA coords
    x_idx = int(np.argmax(extents))                 # widest
    z_idx = int(np.argmax(np.delete(extents, x_idx)))
    if z_idx >= x_idx:
        z_idx += 1  # reinsert index shift
    y_idx = [i for i in [0,1,2] if i not in (x_idx, z_idx)][0]
    # Build remap matrix from PCA axes -> target (X,Y,Z)
    M = np.zeros((3,3))
    M[0, x_idx] = 1.0  # -> X
    M[1, y_idx] = 1.0  # -> Y
    M[2, z_idx] = 1.0  # -> Z
    R = M @ R0
    V_aligned = V @ R.T
    # Flip so X increases from left (-) to right (+) using ear extremes later; for now keep as is
    return V_aligned + vertices.mean(axis=0), R

def estimate_scale_m(vertices_aligned: np.ndarray, target_head_width_m=0.155):
    """
    Estimate uniform scale to map mesh units to meters, by matching head width (X extent).
    """
    width = np.ptp(vertices_aligned[:,0])  # units of the mesh
    if width <= 0:
        return 1.0
    return target_head_width_m / width

def find_ear_centers(vertices: np.ndarray, frac=0.03):
    """
    Very simple ear guess:
      - take the extreme ±X bands (top/bottom trimmed),
      - KMeans cluster to the most lateral blobs,
      - return centroids (left and right).
    """
    X = vertices.copy()
    # trim extreme top/bottom (to reduce hair/chin effects)
    zmin, zmax = np.percentile(X[:,2], [5, 95])
    sel = (X[:,2] >= zmin) & (X[:,2] <= zmax)
    X = X[sel]

    # left band: lowest few percent of X, right band: highest few percent
    xmin, xmax = np.min(X[:,0]), np.max(X[:,0])
    band = frac * (xmax - xmin)
    left_pts  = X[X[:,0] <= xmin + band]
    right_pts = X[X[:,0] >= xmax - band]

    def cluster_center(A):
        if len(A) < 20:
            return A.mean(axis=0)
        km = KMeans(n_clusters=1, n_init=5, random_state=0).fit(A[:min(len(A), 5000)])
        return km.cluster_centers_[0]

    cL = cluster_center(left_pts)
    cR = cluster_center(right_pts)

    # Ensure cL.x < cR.x (swap if needed)
    if cL[0] > cR[0]:
        cL, cR = cR, cL

    return cL, cR

def inward_offset(point, direction_axis=0, offset=0.002):
    """
    Move a source slightly inward along -X (left) or +X (right) by 'offset' meters.
    """
    p = point.copy()
    p[direction_axis] += offset  # caller can pass ±offset
    return p

def find_package_paths():
    """
    Locate Mesh2HRTF install root and its Mesh2Input subfolders (EvaluationGrids, Materials).
    """
    root = Path(m2h.__file__).resolve().parent
    mg = None
    mats = None
    for p in [root] + list(root.rglob("*")):
        if p.name.lower() == "evaluationgrids" and p.is_dir():
            mg = p
        if p.name.lower() == "materials" and p.is_dir():
            mats = p
    return root, mg, mats

# ------------------- pipeline -------------------

def build_project_from_ply(ply_path, out_dir, numcalc_dir=None,
                           target_head_width_m=0.155, source_area_m2=3.5e-5,
                           max_freq=6000.0, f_step=100.0):
    ply_path = Path(ply_path).resolve()
    out_dir  = Path(out_dir).resolve()
    ensure_empty_dir(out_dir)

    # 1) Load mesh
    mesh = trimesh.load(ply_path, process=False)
    V = np.asarray(mesh.vertices)
    print(f"Loaded mesh: {ply_path.name}, verts={len(V)}, faces={len(mesh.faces)}")

    # 2) Align by PCA
    V_aligned, R = pca_align(V)

    # 3) Scale to meters
    s = estimate_scale_m(V_aligned, target_head_width_m=target_head_width_m)
    V_m = V_aligned * s

    # 4) Update mesh and write to project root as clean_model.ply
    mesh_aligned = trimesh.Trimesh(vertices=V_m, faces=mesh.faces, process=False)
    mesh_path = out_dir / "clean_model.ply"
    mesh_aligned.export(mesh_path)
    print(f"Saved aligned+scaled mesh → {mesh_path}")

    # 5) Ear centers & sources
    cL, cR = find_ear_centers(V_m)
    # Slightly push inward (+X for left to go towards head center? Our X increases left->right; inward from left ear is +offset, from right ear is -offset)
    srcL = inward_offset(cL, direction_axis=0, offset=+0.002)
    srcR = inward_offset(cR, direction_axis=0, offset=-0.002)

    # 6) Find package paths for grids/materials
    pkg_root, eval_grids_dir, materials_dir = find_package_paths()
    if eval_grids_dir is None:
        raise RuntimeError("Could not locate 'EvaluationGrids' inside the installed mesh2hrtf package.")
    eval_grid_name = "FourPointHorPlane_r100cm"  # common default
    # The exporter normally copies grid files into the project. Here we reference by name; mesh2hrtf will look up by search paths.

    # 7) Build parameters.json (minimal & robust)
    freqs = list(np.arange(f_step, max_freq + 1e-6, f_step, dtype=float))
    params = {
        "projectTitle": "Auto-HRTF",
        "Mesh2HRTF_Path": str(pkg_root),
        "Mesh2HRTF_Version": "auto",
        "BEM_Type": "ML-FMM BEM",
        "exportPictures": False,
        "speedOfSound": 343.0,
        "densityOfMedium": 1.21,
        "3D_SceneUnit": "m",  # we scaled into meters
        "evaluationGrids": [eval_grid_name],
        "materialSearchPaths": str(materials_dir) if materials_dir else "",
        # Leave 'materials' empty; without Blender segmentation we treat whole surface as one material
        "materials": {},
        "sourceType": "Both ears",
        "numSources": 2,
        "sourceCenter": [srcL.tolist(), srcR.tolist()],
        "sourceArea": [float(source_area_m2), float(source_area_m2)],
        "reference": True,
        "computeHRIRs": True,
        "numFrequencies": len(freqs),
        "frequencyStepSize": float(f_step),
        "minFrequency": freqs[0],
        "maxFrequency": float(max_freq),
        "frequencies": freqs,
        # tell downstream where our mesh is
        "object_mesh": "clean_model.ply",
    }

    with open(out_dir / "parameters.json", "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)
    print(f"Wrote parameters.json → {out_dir/'parameters.json'}")

    # 8) (Optional) Put NumCalc_WindowsExe inside project, else pass numcalc_path to manage_numcalc.
    template_numcalc = r"./TEMPLATE_PROJECT/NumCalc"  # <-- path to a project that has case_0, case_1, ...
    dest_numcalc = os.path.join(out_dir, "NumCalc")

    if os.path.isdir(template_numcalc):
        if os.path.isdir(dest_numcalc):
            shutil.rmtree(dest_numcalc)
        shutil.copytree(template_numcalc, dest_numcalc)
        print(f"Copied NumCalc cases → {dest_numcalc}")
    else:
        print("WARNING: No template NumCalc/ found. Solver will likely fail.")

    print("[*] Running manage_numcalc…")
    if numcalc_dir:
        manage_numcalc(str(out_dir), numcalc_path=str(numcalc_dir))
    else:
        manage_numcalc(str(out_dir))  # will fail if it cannot find NumCalc.exe

    print("[*] Running output2hrtf…")
    output2hrtf(str(out_dir))

    sofa = [p for p in out_dir.glob("*.sofa")]
    if sofa:
        print("[+] SOFA generated:", sofa[0])
    else:
        print("[-] No SOFA found; check logs in the project folder.")

# ------------------- CLI -------------------

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python auto_hrtf_from_ply.py <mesh.ply> <out_project_dir> [numcalc_dir]")
        sys.exit(1)
    ply = sys.argv[1]
    outp = sys.argv[2]
    numcalc = sys.argv[3] if len(sys.argv) >= 4 else None
    build_project_from_ply(ply, outp, numcalc_dir=numcalc)
