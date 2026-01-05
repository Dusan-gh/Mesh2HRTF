import os     # __This script automatically exports both LEFT and RIGHT ear projects using vibrating element source.__
import bpy    # to be executed in Blender Only. Uses "exportMesh2HRTF.py".   (First version made by S.D. in 2022-03)

# Modify the paths and names!
mesh_Names = ['3Dmesh_graded_left', '3Dmesh_graded_right']  # the Left and Right Blender objects to export
exportNewFolder_Names = ['myHRTF_project_L', 'myHRTF_project_R']  # your desired Project Folder names
export_Path = r'C:\Users\capta\OneDrive\Desktop\Diploma\thesis\im_gon_make_it\mesh2hrtf-tools-code'  # warning, do not include "\" character in the end of a path!
mesh2hrtf_Path = r'C:\Users\capta\OneDrive\Desktop\Diploma\thesis\im_gon_make_it\Mesh2HRTF\mesh2hrtf'  # warning, do not include "\" character in the end of a path!
ears_list = ['Left ear', 'Right ear']  # all Vibrating elements (nothing to change)
###  (note some project export settings are adjusted at the end of this script). 

# --------------------------------------- DATA CHECKS --------------------------------------------------
# making sure that project folders do not already exist
if os.path.isdir(os.path.join(export_Path, exportNewFolder_Names[0])) or os.path.isdir(os.path.join(export_Path, exportNewFolder_Names[1])):
    ears_list = []  # the only way to stop Blender from executing everything
    raise ValueError("Project folder " + os.path.join(export_Path, exportNewFolder_Names[0]) + " already exists. - Choose another folder or delete files.")

# making sure that the objects-to-export were not duplicated previously and left un-renamed.
for obj in bpy.context.scene.objects[:]:
    if obj.type == 'MESH' and (obj.name == (mesh_Names[0]+'.001') or obj.name == (mesh_Names[1]+'.001')):
        ears_list = []
        raise ValueError('You Have-to rename the objects "' + mesh_Names[0]+'.001" and "' + mesh_Names[1] + '.001" to some other names to continue.')



# ------------------------------------ MAIN EXPORTING CODE -----------------------------------------------
for e_nr in range(len(ears_list)):  # loop for both ears
    try:  # Switch to object mode to avoid export errors
        bpy.ops.object.mode_set(mode='OBJECT', toggle=False)
    except:
        pass  # the command crashes if the 3D view was never selected in Blender - not a problem
    #
    # check if 'Reference' object exists and RENAME it to preserve it as backup.
    bpy.ops.object.select_all(action='DESELECT')  # de-select all objects
    for obj in bpy.context.scene.objects[:]:
        if obj.type == 'MESH' and obj.name == 'Reference':
            bpy.data.objects['Reference'].select_set(True)  # select 'Reference'
            obj.name = 'bckp_Reference_' + ears_list[e_nr]  # rename the object for backup
            break
    #
    # select, activate, duplicate & rename the object to export
    bpy.ops.object.select_all(action='DESELECT')  # de-select all objects
    bpy.context.view_layer.objects.active = bpy.data.objects[mesh_Names[e_nr]]   # activate
    bpy.context.object.hide_set(False)  # un-hide if object was hidden (necessary for duplicating)
    bpy.data.objects[mesh_Names[e_nr]].select_set(True)  # select
    bpy.ops.object.duplicate(linked=False)  # duplicate
    bpy.context.selected_objects[0].name = 'Reference'  # rename the object for backup
    #
    # save Mesh2HRTF project ----------------------------------
    bpy.ops.mesh2input.inp(
        filepath=os.path.join(export_Path, exportNewFolder_Names[e_nr]),
        programPath=mesh2hrtf_Path,
        sourceType=ears_list[e_nr],
        minFrequency=0,
        maxFrequency=24000,
        frequencyVectorType='Step size',
        frequencyVectorValue=150,         # <== consider adjusting ("The frequency settings" tutorial)
        evaluationGrids='Default; ARI',   # <== consider adjusting ("Evaluation Grids" tutorial)
        materialSearchPaths='None',
        pictures=False,
        reference=True,
        computeHRIRs=True,
        method='ML-FMM BEM',
        unit='mm',
        speedOfSound='343',
        densityOfMedium='1.1839')
# now Hit Enter, two times!   :)