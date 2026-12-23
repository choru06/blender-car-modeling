"""Pictures of the car from the solved cameras of the photos, with nothing behind it"""

import json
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
e[1].position, e[1].color = 1.0, (1.0, 1.0, 1.0, 1)
for p, c in ((0.495, (0.10, 0.10, 0.11, 1)), (0.53, (0.42, 0.44, 0.47, 1)), (0.68, (0.85, 0.89, 0.95, 1))):
    e.new(p).color = c
sun = bpy.data.lights.new("sun", "SUN")
sun.energy, sun.angle = 1.6, 0.35
so = bpy.data.objects.new("sun", sun)
so.rotation_euler = (0.5, 0.35, 0.4)
S.collection.objects.link(so)
S.render.engine, S.render.film_transparent = "CYCLES", True
S.cycles.samples, S.cycles.use_denoising, S.cycles.max_bounces = int(D.get("samples", 12)), True, 5
S.view_settings.view_transform = "Standard"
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
    p = c.get("principal", [W / 2, H / 2])
    d.shift_x, d.shift_y = -(p[0] - W / 2) / L, (p[1] - H / 2) / L
    # only the part of the picture where the car is
    S.render.resolution_x, S.render.resolution_y, S.render.resolution_percentage = int(W * c["k"]), int(H * c["k"]), 100
    x0, y0, x1, y1 = c["box"]
    S.render.use_border, S.render.use_crop_to_border = True, False
    S.render.border_min_x, S.render.border_max_x = max(0, x0 / W), min(1, x1 / W)
    S.render.border_min_y, S.render.border_max_y = max(0, 1 - y1 / H), min(1, 1 - y0 / H)
    S.camera, S.render.filepath = o, str(Path(out) / f"model-{v}.png")
    S.render.image_settings.color_mode = "RGBA"
    bpy.ops.render.render(write_still=True)
