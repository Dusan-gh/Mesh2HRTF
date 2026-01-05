# ply_to_stl.py
import sys
import trimesh
import numpy as np

def ply_to_stl(input_path, output_path):
    mesh = trimesh.load(input_path, process=True)  # basic repair on load

    # Drop any NaN/Inf vertices
    bad_v = ~np.isfinite(mesh.vertices).all(axis=1)
    if bad_v.any():
        mesh.update_vertices(~bad_v)  # keep only good vertices
        mesh.remove_unreferenced_vertices()

    # Remove bad faces & tidy
    mesh.remove_degenerate_faces()
    mesh.remove_duplicate_faces()
    mesh.remove_infinite_values()
    mesh.remove_unreferenced_vertices()

    # Recompute normals safely
    mesh.rezero()                 # recenter (optional)
    _ = mesh.face_normals         # forces recompute
    _ = mesh.vertex_normals       # forces recompute

    # If still not watertight, try to fill small holes
    try:
        import trimesh.repair as tr
        tr.fill_holes(mesh)
        tr.fix_normals(mesh)
    except Exception:
        pass

    mesh.export(output_path)      # binary STL

# keep the CLI usage if you still want to run it from terminal
if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python ply_to_stl.py <mesh.ply> <output.stl>")
        sys.exit(1)

    input_path = sys.argv[1]
    out_path = sys.argv[2]
    ply_to_stl(input_path, out_path)
