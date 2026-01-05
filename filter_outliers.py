#!/usr/bin/env python3
import numpy as np
import open3d as o3d
from sklearn.neighbors import NearestNeighbors
import argparse

def filter_by_local_plane(mesh_path, out_path,
                          k=20,
                          dist_threshold=0.005,
                          iterations=3,
                          alpha=0.5,
                          max_move=0.01,
                          smooth_iterations=5):
    """
    Iteratively project outlier vertices onto their local neighbor plane,
    moving only a fraction (alpha) of the distance to avoid overshooting,
    capping per-iteration movement to max_move, then apply Laplacian smoothing
    to remove residual spikes.
    """
    # DIDN'T loose my mind here 

    # Load mesh and vertices
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    pts  = np.asarray(mesh.vertices)

    # Iterative plane projection
    for it in range(iterations):
        print(f"Iteration {it+1}/{iterations}")
        nbrs = NearestNeighbors(n_neighbors=k+1, algorithm='auto')
        nbrs.fit(pts)
        _, idxs = nbrs.kneighbors(pts)

        new_pts = pts.copy()
        for i in range(len(pts)):
            neigh_idxs = idxs[i, 1:]
            neigh_pts  = pts[neigh_idxs]
            centroid   = neigh_pts.mean(axis=0)
            cov        = (neigh_pts - centroid).T @ (neigh_pts - centroid)
            eigvals, eigvecs = np.linalg.eigh(cov)
            normal     = eigvecs[:, 0]

            v    = pts[i] - centroid
            dist = abs(v.dot(normal))
            if dist > dist_threshold:
                proj = pts[i] - (v.dot(normal)) * normal
                move_vec = proj - pts[i]
                move_len = np.linalg.norm(move_vec)
                if move_len > 0:
                    move_vec = move_vec / move_len * min(move_len, max_move) * alpha
                    new_pts[i] = pts[i] + move_vec
        pts = new_pts

    # Update mesh vertices
    mesh.vertices = o3d.utility.Vector3dVector(pts)

    # Laplacian smoothing to remove spikes
    if smooth_iterations > 0:
        print(f"Applying Laplacian smoothing ({smooth_iterations} iter)")
        mesh = mesh.filter_smooth_laplacian(number_of_iterations=smooth_iterations)
        mesh.compute_vertex_normals()

    # Save corrected mesh
    o3d.io.write_triangle_mesh(out_path, mesh)
    print(f"Filtered and smoothed mesh → {out_path}")

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Iteratively project outlier vertices onto their local neighbor plane with smoothing"
    )
    p.add_argument("input_mesh", help="PLY/OBJ with fused point cloud or mesh")
    p.add_argument("output_mesh", help="where to write the corrected mesh")
    p.add_argument("--k",                 type=int,   default=20,
                   help="neighbors for local plane fitting")
    p.add_argument("--dist_threshold",    type=float, default=0.005,
                   help="max dist (mesh units) before projecting")
    p.add_argument("--iterations",        type=int,   default=3,
                   help="number of filtering iterations")
    p.add_argument("--alpha",             type=float, default=0.5,
                   help="fraction of projection to apply each iteration (0-1)")
    p.add_argument("--max_move",          type=float, default=0.01,
                   help="cap on per-iteration vertex movement")
    p.add_argument("--smooth_iterations", type=int,   default=5,
                   help="iterations of Laplacian smoothing after filtering")
    args = p.parse_args()

    filter_by_local_plane(
        args.input_mesh,
        args.output_mesh,
        k=args.k,
        dist_threshold=args.dist_threshold,
        iterations=args.iterations,
        alpha=args.alpha,
        max_move=args.max_move,
        smooth_iterations=args.smooth_iterations
    )
