"""Pictures of the car from the solved cameras of the photos, with nothing behind it"""

import json
import math
import sys
from pathlib import Path
import bpy
from mathutils import Matrix, Vector

src, req, out = sys.argv[sys.argv.index("--") + 1 :][:3]
D = json.loads(Path(req).read_text(encoding="utf8"))
bpy.ops.wm.open_mainfile(filepath=src)
S = bpy.context.scene
for n in ("Lines", "Lines mirrored", "Details", "Helper lines"):
    if n in bpy.data.collections:
        bpy.data.collections[n].hide_render = True
for o in [o for o in bpy.data.objects if o.type in ("LIGHT", "CAMERA")]:
    bpy.data.objects.remove(o)
w = bpy.data.worlds.new("sky")
S.world = w
w.use_nodes = True
n = w.node_tree
tc, sp, mr, cr = (n.nodes.new("ShaderNode" + k) for k in ("TexCoord", "SeparateXYZ", "MapRange", "ValToRGB"))
mr.inputs[1].default_value = -1
n.links.new(tc.outputs["Generated"], sp.inputs[0])
n.links.new(sp.outputs[2], mr.inputs[0])
n.links.new(mr.outputs[0], cr.inputs[0])
n.links.new(cr.outputs[0], next(x for x in n.nodes if x.type == "BACKGROUND").inputs[0])
e = cr.color_ramp.elements
e[0].position, e[0].color = 0.42, (0.16, 0.16, 0.16, 1)
# An even sky hides every crease that faces it. This one is bright in a ring halfway up and darker overhead, as between houses or in a studio, so a hood shows its lines from above too
e[1].position, e[1].color = 1.0, ((0.30, 0.32, 0.35, 1) if D.get("floor") else (1.0, 1.0, 1.0, 1))
for p, c in ((0.495, (0.10, 0.10, 0.11, 1)), (0.53, (0.42, 0.44, 0.47, 1)), (0.68, (0.85, 0.89, 0.95, 1)), *(((0.78, (1.0, 1.0, 1.0, 1)), (0.86, (0.62, 0.65, 0.70, 1)), (0.93, (0.36, 0.38, 0.42, 1))) if D.get("floor") else ())):
    e.new(p).color = c
if D.get("scene") == "road":  # as most photos are taken: a grey sky, a low dark row of trees, a field and the road. The trees are one thin line, dead straight: where it wriggles on the metal, the metal does
    while len(e) > 2:
        e.remove(e[1])
    # a share of the way from straight down to straight up: 0.5 is the horizon, 0.51 is a bit more than a degree
    e[0].position, e[0].color = 0.0, (0.15, 0.15, 0.155, 1)
    e[1].position, e[1].color = 1.0, (0.62, 0.66, 0.72, 1)
    for p, c in ((0.470, (0.15, 0.15, 0.155, 1)), (0.474, (0.05, 0.052, 0.035, 1)), (0.499, (0.05, 0.055, 0.035, 1)), (0.5005, (0.012, 0.015, 0.012, 1)), (0.511, (0.012, 0.015, 0.012, 1)), (0.513, (0.50, 0.56, 0.64, 1)), (0.60, (0.72, 0.77, 0.84, 1)), (0.75, (0.85, 0.89, 0.95, 1))):
        e.new(p).color = c
sun = bpy.data.lights.new("sun", "SUN")
sun.energy, sun.angle = 1.6, 0.35
so = bpy.data.objects.new("sun", sun)
so.rotation_euler = (0.5, 0.35, 0.4)
S.collection.objects.link(so)
so.visible_glossy = not D.get("floor") and D.get("scene") != "road"  # a white spot in the middle of a pane hides what is to be looked at
S.render.engine, S.render.film_transparent = "CYCLES", True
S.cycles.samples, S.cycles.use_denoising, S.cycles.max_bounces = int(D.get("samples", 12)), True, 5
S.view_settings.view_transform = "Standard"
S.render.use_persistent_data = True  # the car stays loaded from picture to picture
for m in bpy.data.materials:
    p = m.node_tree.nodes.get("Principled BSDF") if m.use_nodes else None
    if p and D.get("paint") and m.name.lower().startswith("paint"):
        p.inputs["Base Color"].default_value = (*D["paint"], 1)
        p.inputs["Metallic"].default_value, p.inputs["Roughness"].default_value = 0.75, 0.28
        p.inputs["Coat Weight"].default_value, p.inputs["Coat Roughness"].default_value = 1, 0.03
for m in bpy.data.materials if D.get("floor") else ():
    p = m.node_tree.nodes.get("Principled BSDF") if m.use_nodes else None
    if p and any(k in m.name.lower() for k in ("glass", "privacy")) and "gloss" not in m.name.lower():  # no cabin stands behind the panes yet. Clear glass would show the sky through the car
        p.inputs["Base Color"].default_value = (0.012, 0.014, 0.016, 1)
        p.inputs["Metallic"].default_value, p.inputs["Roughness"].default_value = 0, 0.06
        p.inputs["Transmission Weight"].default_value, p.inputs["Alpha"].default_value = 0, 1
if D.get("floor"):  # the road is dark below the car and shows in its flanks
    low = lambda o: min((o.matrix_world @ Vector(b)).z for b in o.bound_box)
    feet = sorted((sum((o.matrix_world @ Vector(b)).x for b in o.bound_box) / 8, low(o)) for o in S.objects if o.type == "MESH" and "tyre" in o.name.lower())
    lean = math.atan2(feet[-1][1] - feet[0][1], feet[-1][0] - feet[0][0]) if len(feet) > 1 and feet[-1][0] - feet[0][0] > 1 else 0.0  # the road lies under all four wheels
    at = (feet[0][0], 0, feet[0][1]) if feet else (0, 0, min(0.02, min(low(o) for o in S.objects if o.type == "MESH" and not o.hide_render)))
    bpy.ops.mesh.primitive_plane_add(size=80, location=at, rotation=(0, -lean, 0))
    road, road.visible_camera = bpy.context.object, False
    m = bpy.data.materials.new("road")
    m.use_nodes = True
    p = m.node_tree.nodes.get("Principled BSDF")
    p.inputs["Base Color"].default_value, p.inputs["Roughness"].default_value = ((0.17, 0.17, 0.175, 1) if D.get("scene") == "road" else (0.045, 0.045, 0.047, 1)), 0.9
    road.data.materials.append(m)
for v, c in D["cameras"].items():
    d = bpy.data.cameras.new(v)
    o = bpy.data.objects.new(v, d)
    S.collection.objects.link(o)
    W, H = c["width"], c["height"]
    L = max(W, H)
    o.matrix_world = Matrix(c["matrix_world"])
    d.sensor_fit = "HORIZONTAL" if W >= H else "VERTICAL"
    d.sensor_width = d.sensor_height = 36
    d.lens = c["f_px"] / L * 36
    p = [t + 0.5 / c["k"] for t in c.get("principal", [W / 2, H / 2])]  # these tools count a pixel at its middle, Blender at its corner. Half a pixel is 1.5 mm on a small photo
    d.shift_x, d.shift_y = -(p[0] - W / 2) / L, (p[1] - H / 2) / L
    # only the part of the picture where the car is
    S.render.resolution_x, S.render.resolution_y, S.render.resolution_percentage = int(W * c["k"]), int(H * c["k"]), 100
    x0, y0, x1, y1 = c["box"]
    S.render.use_border, S.render.use_crop_to_border = True, bool(c.get("cut"))
    S.render.border_min_x, S.render.border_max_x = max(0, x0 / W), min(1, x1 / W)
    S.render.border_min_y, S.render.border_max_y = max(0, 1 - y1 / H), min(1, 1 - y0 / H)
    S.camera, S.render.filepath = o, str(Path(out) / f"model-{v}.png")
    S.render.image_settings.color_mode = "RGBA"
    bpy.ops.render.render(write_still=True)
