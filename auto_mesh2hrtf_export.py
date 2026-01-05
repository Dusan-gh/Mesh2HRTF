# auto_mesh2hrtf_export.py
import bpy
import os
import sys
import json
from mathutils import Vector

# ---------- parse command line arguments ----------
argv = sys.argv
if "--" in argv:
    argv = argv[argv.index("--") + 1:]
else:
    argv = []

def get_arg(name, default=None):
    for a in argv:
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return default

GRADING_DIR    = get_arg("--grading-dir")
EXPORT_PATH    = get_arg("--export-path")
MESH2HRTF_PATH = get_arg("--mesh2hrtf-path")
EAR_JSON       = get_arg("--ear-json")

# ---------- import graded meshes ----------
left_ply  = os.path.join(GRADING_DIR, "3Dmesh_graded_left.ply")
right_ply = os.path.join(GRADING_DIR, "3Dmesh_graded_right.ply")

bpy.ops.wm.ply_import(filepath=left_ply)
bpy.ops.wm.ply_import(filepath=right_ply)

# rename so we know the object names
left_obj  = bpy.context.selected_objects[0]
left_obj.name = "3Dmesh_graded_left"

bpy.ops.object.select_all(action='DESELECT')
bpy.ops.wm.ply_import(filepath=right_ply)
right_obj = bpy.context.selected_objects[0]
right_obj.name = "3Dmesh_graded_right"

# ---------- ensure materials ----------
def ensure_material(name):
    mat = bpy.data.materials.get(name)
    if not mat:
        mat = bpy.data.materials.new(name=name)
    return mat

skin_mat  = ensure_material("Skin")
left_mat  = ensure_material("Left ear")
right_mat = ensure_material("Right ear")

def assign_skin(obj):
    me = obj.data
    me.materials.clear()
    me.materials.append(skin_mat)
    me.materials.append(left_mat)
    me.materials.append(right_mat)

    skin_idx = me.materials.find("Skin")
    for poly in me.polygons:
        poly.material_index = skin_idx

assign_skin(left_obj)
assign_skin(right_obj)

# ---------- load ear positions (saved from original mesh) ----------
with open(EAR_JSON, "r") as f:
    ear_data = json.load(f)
    print("Loaded ear data:", ear_data)

left_ear_pos  = Vector(ear_data["left_ear"])
right_ear_pos = Vector(ear_data["right_ear"])

def mark_closest_face(obj, target_pos, mat_name):
    me = obj.data
    mat_idx = me.materials.find(mat_name)
    best_index = None
    best_dist = 1e18

    for poly in me.polygons:
        center = Vector((0.0, 0.0, 0.0))
        for vid in poly.vertices:
            center += me.vertices[vid].co
        center /= len(poly.vertices)
        d = (center - target_pos).length
        if d < best_dist:
            best_dist = d
            best_index = poly.index

    if best_index is not None:
        me.polygons[best_index].material_index = mat_idx

# left graded mesh: only left ear
mark_closest_face(left_obj, left_ear_pos, "Left ear")

# right graded mesh: only right ear
mark_closest_face(right_obj, right_ear_pos, "Right ear")

# ---------- make mesh2input operator available ----------
# If the mesh2input add-on is installed, enable it:
try:
    bpy.ops.wm.addon_enable(module="mesh2input")
except Exception:
    # or if mesh2input.py is in this folder:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.append(script_dir)
    import mesh2input
    mesh2input.register()

# ---------- helper: export one ear ----------
def export_ear(mesh_obj, ear_name, project_folder_name):
    # remove any old "Reference"
    for obj in list(bpy.data.objects):
        if obj.type == 'MESH' and obj.name == "Reference":
            bpy.data.objects.remove(obj, do_unlink=True)

    # duplicate graded mesh as "Reference"
    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.view_layer.objects.active = mesh_obj
    mesh_obj.select_set(True)
    bpy.ops.object.duplicate(linked=False)
    ref_obj = bpy.context.selected_objects[0]
    ref_obj.name = "Reference"

    # export Mesh2HRTF project
    bpy.ops.mesh2input.inp(
        filepath=os.path.join(EXPORT_PATH, project_folder_name),
        programPath=MESH2HRTF_PATH,
        sourceType=ear_name,          # 'Left ear' or 'Right ear'
        minFrequency=0,
        maxFrequency=24000,
        frequencyVectorType='Step size',
        frequencyVectorValue=150,
        evaluationGrids='Default; ARI',
        materialSearchPaths='None',
        pictures=False,
        reference=True,
        computeHRIRs=True,
        method='ML-FMM BEM',
        unit='mm',
        speedOfSound='343',
        densityOfMedium='1.1839')

# ---------- actually export both projects ----------
export_ear(left_obj,  "Left ear",  "myHRTF_project_L")
export_ear(right_obj, "Right ear", "myHRTF_project_R")
