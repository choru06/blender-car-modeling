"""Prepare a demonstration viewport and render from an already verified live assembly."""

import bpy, sys
from mathutils import Vector
from pathlib import Path

out = Path(sys.argv[-1])
out.mkdir()
assert bpy.app.background and bpy.data.filepath
s = bpy.context.scene
panel = s.objects["Panels"]
ctrl = s.objects["Panel Controls"]
master = s.objects["Shallow Crown"]
root = s.objects["Vehicle"]
center = Vector((0.5, 0.2, 0.711))
eye = Vector((-0.24, -1.1, 0.92))
rot = eye.to_track_quat("Z", "Y")
for ob in list(s.objects):
    ob.select_set(False)
ctrl.select_set(True)
bpy.context.view_layer.objects.active = ctrl
ctrl.empty_display_size = 0.014
for area in bpy.context.screen.areas:
    if area.type == "VIEW_3D":
        space = area.spaces.active
        space.region_3d.view_location = center
        space.region_3d.view_distance = 1.33
        space.region_3d.view_perspective = "ORTHO"
        space.region_3d.view_rotation = rot
        space.overlay.show_overlays = False
        space.shading.type = "SOLID"
        space.shading.light = "MATCAP"
        space.shading.studio_light = "metal_carpaint.exr"
        space.clip_start = 0.0001
        space.clip_end = 150
    if area.type == "PROPERTIES":
        try:
            area.spaces.active.context = "OBJECT"
        except TypeError:
            pass
guide = s.objects["Rail"]
guide.show_in_front = True
s.unit_settings.system = "METRIC"
s.unit_settings.length_unit = "MILLIMETERS"
s.render.filepath = "//"
bpy.ops.wm.save_as_mainfile(filepath=str((out / "PanelDemo.blend").resolve()))


# Illustration only, intentionally added after saving to keep the working file clean.
def paint(name, color, metal, rough):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    a = m.node_tree.nodes["Principled BSDF"].inputs
    a["Base Color"].default_value = (*color, 1)
    a["Metallic"].default_value = metal
    a["Roughness"].default_value = rough
    return m


m = paint("Cobalt", (0.038, 0.20, 0.325), 0.66, 0.25)
master.data.materials.append(m)
panel.data.materials.append(m)
bpy.ops.mesh.primitive_plane_add(size=100, location=(0.5, 0.2, 0.697))
bpy.context.object.data.materials.append(paint("Ground", (0.029, 0.041, 0.060), 0, 0.72))
s.world = bpy.data.worlds.new("Studio")
s.world.color = (0.20, 0.26, 0.34)
s.render.engine = "CYCLES"
s.cycles.samples = 8
s.cycles.use_denoising = True
s.render.resolution_x = 1380
s.render.resolution_y = 740
s.render.resolution_percentage = 100
for pos, u, v, power in [
    ((-0.35, 0.47, 0.55), 0.18, 1.2, 29),
    ((0.7, 0.52, 0.4), 1.2, 0.04, 29),
    ((0.02, -0.5, 0.8), 0.95, 0.45, 11),
]:
    bpy.ops.object.light_add(type="AREA", location=Vector(pos) + center)
    o = bpy.context.object
    o.data.shape = "RECTANGLE"
    o.data.size = u
    o.data.size_y = v
    o.data.energy = power
    o.rotation_euler = (-Vector(pos)).to_track_quat("-Z", "Y").to_euler()
bpy.ops.object.camera_add(location=center + eye)
cam = s.camera = bpy.context.object
cam.rotation_euler = rot.to_euler()
cam.data.type = "ORTHO"
cam.data.ortho_scale = 1.21
cam.data.clip_start = 0.001
s.render.filepath = str((out / "PanelDemo.png").resolve())
bpy.ops.render.render(write_still=True)
