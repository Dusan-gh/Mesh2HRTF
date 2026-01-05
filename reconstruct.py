#!/usr/bin/env python3
from __future__ import annotations
import argparse
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# -------------------------- helpers --------------------------

def which_or_die(bin_name: str):
    """Like shutil.which but exits if not found."""
    p = Path(bin_name)
    if p.exists():
        return str(p)
    path = shutil.which(str(bin_name))
    if not path:
        sys.exit(f"[FATAL] '{bin_name}' not found…")
    return path


def run(cmd: list[str], log_file: Path | None = None, env: dict | None = None):
    """Run a command, stream output, raise if non-zero."""
    print("\n$", " ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    log_fh = None
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(log_file, "a", encoding="utf-8")
    try:
        assert proc.stdout is not None
        for line in iter(proc.stdout.readline, b""):
            if not line:
                break
            text = line.decode(errors="replace")
            print(text, end="")
            if log_fh:
                log_fh.write(text)
        ret = proc.wait()
        if log_fh:
            log_fh.flush()
        if ret != 0:
            raise subprocess.CalledProcessError(ret, cmd)
    finally:
        if log_fh:
            log_fh.close()


# -------------------------- pipeline --------------------------

def main():
    p = argparse.ArgumentParser(description="Reconstruct a scene with COLMAP CLI (GUI-equivalent pipeline)")

    # Paths
    p.add_argument("--images", required=True, help="Folder with input images")
    p.add_argument("--workspace", required=True, help="Workspace (will create database/sparse/dense logs)")
    p.add_argument("--database", default=None, help="Optional custom database path; default: <workspace>/database.db")
    p.add_argument("--mask-path", default=None, help="Directory containing binary masks (same basenames as images)")
    p.add_argument("--colmap-bin", default="C:\\Users\\capta\\OneDrive\\Desktop\\colmap\\bin\\colmap.exe", help="Path to colmap executable (use colmap.exe on Windows to avoid .bat parsing)")

    # ImageReader / camera
    p.add_argument("--camera-model", default="SIMPLE_RADIAL", help="Camera model (e.g., PINHOLE, SIMPLE_PINHOLE, OPENCV, etc.)")
    p.add_argument("--camera-params", default=None, help="Comma-separated camera params if known (e.g., fx,fy,cx,cy[,k1,k2,k3,p1,p2...])")
    p.add_argument("--single-camera", type=int, default=1, help="1: treat all images as same intrinsics (GUI: single camera)")
    p.add_argument("--default-focal-length", type=float, default=0.0, help="Fallback focal length (0 to disable)")

    # SIFT extraction
    p.add_argument("--use-gpu", type=int, default=1, help="Use GPU for SIFT/matching when available")
    p.add_argument("--sift-max-features", type=int, default=8192)
    p.add_argument("--sift-peak-threshold", type=float, default=0.006)
    p.add_argument("--sift-edge-threshold", type=float, default=10)
    p.add_argument("--sift-first-octave", type=int, default=-1)

    # Matching
    p.add_argument("--matcher", choices=["exhaustive", "sequential", "vocab_tree"], default="exhaustive")
    p.add_argument("--seq-overlap", type=int, default=5, help="Sequential matcher overlap (if matcher=sequential)")
    p.add_argument("--vocab-tree-path", default=None, help="Path to vocabulary tree (if matcher=vocab_tree)")
    p.add_argument("--cross-check", type=int, default=1, help="SiftMatching.cross_check")

    # Mapper (incremental)
    p.add_argument("--min-num-matches", type=int, default=15)
    p.add_argument("--ba-refine-pp", type=int, default=0, help="Bundle adjust: refine principal point")

    # MVS (PatchMatch + Fusion)
    p.add_argument("--geom-consistency", type=int, default=1, help="PatchMatchStereo.geom_consistency")
    p.add_argument("--pm-window-radius", type=int, default=5)
    p.add_argument("--pm-num-samples", type=int, default=15)
    p.add_argument("--pm-num-iterations", type=int, default=5)

    # Meshing
    p.add_argument("--mesh", choices=["none", "poisson", "delaunay"], default="delaunay")

    # Expert passthroughs (GUI flags you want to mirror exactly)
    p.add_argument("--extra-reader", default=None, help="Additional ImageReader.* options, comma-separated: key=val,key=val")
    p.add_argument("--extra-sift", default="max_image_size=3200", help="Additional SiftExtraction.* options, comma-separated")
    p.add_argument("--extra-match", default="guided_matching=1,max_num_matches=32768", help="Additional SiftMatching.* options, comma-separated")
    p.add_argument("--extra-mapper", default="ba_local_max_num_iterations=30,ba_global_max_num_iterations=50,tri_min_angle=1.5,init_min_num_inliers=100,abs_pose_min_num_inliers=30,min_model_size=50", help="Additional Mapper.* options, comma-separated")
    p.add_argument("--extra-pm", default="max_image_size=3200,filter=1,", help="Additional PatchMatchStereo.* options, comma-separated")

    args = p.parse_args()

    # Resolve paths
    images = Path(args.images).resolve()
    ws = Path(args.workspace).resolve()
    db = Path(args.database).resolve() if args.database else (ws / "database.db")
    sparse = ws / "sparse"
    dense = ws / "dense"
    logs = ws / "logs"
    colmap_bin = str(Path(args.colmap_bin))
    print(colmap_bin)
    ws.mkdir(parents=True, exist_ok=True)
    sparse.mkdir(exist_ok=True)
    dense.mkdir(exist_ok=True)
    logs.mkdir(exist_ok=True)

    # Verify binaries exist early
    which_or_die(colmap_bin)

    # For deterministic logs per run
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # ---------------- feature_extractor ----------------
    if db.exists():
        print(f"[i] Removing existing database: {db}")
        db.unlink()

    feat_cmd = [
        colmap_bin, "feature_extractor",
        "--database_path", str(db),
        "--image_path", str(images),
        f"--ImageReader.camera_model={args.camera_model}",
        f"--ImageReader.single_camera={args.single_camera}",
        f"--SiftExtraction.use_gpu={args.use_gpu}",
        f"--SiftExtraction.max_num_features={args.sift_max_features}",
        f"--SiftExtraction.peak_threshold={args.sift_peak_threshold}",
        f"--SiftExtraction.edge_threshold={args.sift_edge_threshold}",
        f"--SiftExtraction.first_octave={args.sift_first_octave}",
    ]

    if args.camera_params:
        feat_cmd.append(f"--ImageReader.camera_params={args.camera_params}")
    if args.default_focal_length and args.default_focal_length > 0:
        feat_cmd.append(f"--ImageReader.default_focal_length={args.default_focal_length}")
    if args.mask_path:
        feat_cmd.append(f"--ImageReader.mask_path={Path(args.mask_path).resolve()}")
    if args.extra_reader:
        for kv in args.extra_reader.split(","):
            if kv.strip():
                feat_cmd.append(f"--ImageReader.{kv.strip()}")
    if args.extra_sift:
        for kv in args.extra_sift.split(","):
            if kv.strip():
                feat_cmd.append(f"--SiftExtraction.{kv.strip()}")

    run(feat_cmd, logs / f"01_feature_extractor_{stamp}.log")

    # ---------------- matcher ----------------
    if args.matcher == "exhaustive":
        match_cmd = [
            colmap_bin, "exhaustive_matcher",
            "--database_path", str(db),
            f"--SiftMatching.use_gpu={args.use_gpu}",
            f"--SiftMatching.cross_check={args.cross_check}",
        ]
    elif args.matcher == "sequential":
        match_cmd = [
            colmap_bin, "sequential_matcher",
            "--database_path", str(db),
            f"--SiftMatching.use_gpu={args.use_gpu}",
            f"--SiftMatching.cross_check={args.cross_check}",
            f"--SequentialMatching.overlap={args.seq_overlap}",
        ]
    else:  # vocab_tree
        if not args.vocab_tree_path:
            sys.exit("--vocab-tree-path is required when --matcher vocab_tree")
        match_cmd = [
            colmap_bin, "vocab_tree_matcher",
            "--database_path", str(db),
            f"--SiftMatching.use_gpu={args.use_gpu}",
            f"--SiftMatching.cross_check={args.cross_check}",
            f"--VocabTreeMatching.vocab_tree_path={Path(args.vocab_tree_path).resolve()}",
        ]

    if args.extra_match:
        for kv in args.extra_match.split(","):
            if kv.strip():
                match_cmd.append(f"--SiftMatching.{kv.strip()}")

    run(match_cmd, logs / f"02_{args.matcher}_matcher_{stamp}.log")

    # ---------------- mapper (incremental) ----------------
    mapper_cmd = [
        colmap_bin, "mapper",
        "--database_path", str(db),
        "--image_path", str(images),
        "--output_path", str(sparse),
        f"--Mapper.min_num_matches={args.min_num_matches}",
        f"--Mapper.ba_refine_principal_point={args.ba_refine_pp}",
    ]
    if args.extra_mapper:
        for kv in args.extra_mapper.split(","):
            if kv.strip():
                mapper_cmd.append(f"--Mapper.{kv.strip()}")

    run(mapper_cmd, logs / f"03_mapper_{stamp}.log")

    # (COLMAP writes sparse/0, sparse/1)
    sparse_models = sorted([d for d in sparse.iterdir() if d.is_dir()])
    if not sparse_models:
        sys.exit("[FATAL] No sparse models produced. Check logs.")
    # Heuristic: pick the model folder with the most files
    best_sparse = max(sparse_models, key=lambda d: len(list(d.glob("*"))))
    print(f"[i] Using sparse model: {best_sparse}")

    # ---------------- undistort (prep for MVS) ----------------
    undist_cmd = [
        colmap_bin, "image_undistorter",
        "--image_path", str(images),
        "--input_path", str(best_sparse),
        "--output_path", str(dense),
        "--output_type", "COLMAP",
    ]
    run(undist_cmd, logs / f"04_image_undistorter_{stamp}.log")

    # ---------------- PatchMatchStereo ----------------
    pm_cmd = [
        colmap_bin, "patch_match_stereo",
        "--workspace_path", str(dense),
        "--workspace_format", "COLMAP",
        f"--PatchMatchStereo.geom_consistency={args.geom_consistency}",
        f"--PatchMatchStereo.window_radius={args.pm_window_radius}",
        f"--PatchMatchStereo.num_samples={args.pm_num_samples}",
        f"--PatchMatchStereo.num_iterations={args.pm_num_iterations}",
    ]
    if args.extra_pm:
        for kv in args.extra_pm.split(","):
            if kv.strip():
                pm_cmd.append(f"--PatchMatchStereo.{kv.strip()}")

    run(pm_cmd, logs / f"05_patch_match_stereo_{stamp}.log")

    # ---------------- stereo_fusion ----------------
    fused = dense / "fused.ply"
    fusion_cmd = [
        colmap_bin, "stereo_fusion",
        "--workspace_path", str(dense),
        "--workspace_format", "COLMAP",
        "--input_type", "geometric",
        "--output_path", str(fused),
    ]
    run(fusion_cmd, logs / f"06_stereo_fusion_{stamp}.log")

    # ---------------- meshing  ----------------
    if args.mesh == "poisson":
        # Prefer poisson_mesher if available, else fall back to dense_mesher on sparse
        if shutil.which("poisson_mesher"):
            mesh_out = dense / "poisson_mesh.ply"
            run(["poisson_mesher", "--input", str(fused), "--output", str(mesh_out)],
                logs / f"07_poisson_mesher_{stamp}.log")
        else:
            # COLMAP's dense_mesher sparse model and depth maps
            mesh_out = dense / "dense_mesh.ply"
            run([colmap_bin, "dense_mesher", "--input_path", str(dense), "--output_path", str(mesh_out)],
                logs / f"07_dense_mesher_{stamp}.log")
    elif args.mesh == "delaunay":
        mesh_out = dense / "delaunay_mesh.ply"
        run([colmap_bin, "delaunay_mesher", "--input_path", str(dense), "--output_path", str(mesh_out)],
            logs / f"07_delaunay_mesher_{stamp}.log")

    print("\n Reconstruction complete.")
    print(f"Database : {db}")
    print(f"Sparse   : {best_sparse}")
    print(f"Dense    : {dense}")
    if (dense / "fused.ply").exists():
        print(f"Fused PLY: {dense / 'fused.ply'}")


if __name__ == "__main__":
    main()