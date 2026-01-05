#!/usr/bin/env python3
import argparse
import numpy as np
import open3d as o3d
import trimesh

def remove_large_triangles(input_mesh: str,
                           output_mesh: str,
                           max_tri_area: float = 0.0005):
    """Remove overly large triangles from a mesh and fill holes."""
    # Load mesh in Open3D
    mesh_o3d = o3d.io.read_triangle_mesh(input_mesh)
    mesh_o3d.compute_triangle_normals()

    # Compute triangle areas
    tris = np.asarray(mesh_o3d.triangles)
    verts = np.asarray(mesh_o3d.vertices)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)

    #Remove large triangles
    remove_mask = areas > max_tri_area
    print(f"Removing {remove_mask.sum()}/{len(areas)} triangles with area > {max_tri_area}")
    mesh_o3d.remove_triangles_by_mask(remove_mask)
    mesh_o3d.remove_unreferenced_vertices()

    # Keep only the largest connected component
    labels, _, _ = mesh_o3d.cluster_connected_triangles()
    labels = np.asarray(labels)
    unique, counts = np.unique(labels, return_counts=True)
    largest_label = unique[np.argmax(counts)]
    comp_remove = labels != largest_label
    mesh_o3d.remove_triangles_by_mask(comp_remove)
    mesh_o3d.remove_unreferenced_vertices()
    print(f"Kept component with {counts.max()} triangles")

    # Convert to Trimesh for hole filling
    verts = np.asarray(mesh_o3d.vertices)
    faces = np.asarray(mesh_o3d.triangles)
    mesh_tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)

    # Fill holes
    num_filled = mesh_tm.fill_holes()
    print(f"Filled {num_filled} hole loop(s)")

    # Final cleanup
    mesh_tm.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(mesh_tm)

    # Export
    mesh_tm.export(output_mesh)
    print(f"Saved cleaned mesh to {output_mesh}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Remove overly large flat glitches from a mesh and cap holes"
    )
    parser.add_argument("input_mesh", help="meshed-delaunay.ply")
    parser.add_argument("output_mesh", help="cleaned output PLY")
    parser.add_argument(
        "--max_tri_area",
        type=float,
        default=0.0005,
        help="Drop any triangle whose area exceeds this (mesh units)"
    )
    args = parser.parse_args()
    remove_large_triangles(
        args.input_mesh,
        args.output_mesh,
        max_tri_area=args.max_tri_area
    )
