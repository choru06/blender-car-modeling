"""Open an optional reference in a background process and save separate editable proposals."""

import json
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

dst = Path(sys.argv[sys.argv.index("--") + 1])
if not bpy.app.background:
    raise RuntimeError("Use a separate background process for proposals")
if not bpy.data.filepath:
    bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = "METRIC"
collection = bpy.data.collections.new("Inferred geometry - verify before fitting")
scene.collection.children.link(collection)
report = json.loads((dst / "report.json").read_text(encoding="utf8"))
proposals = json.loads((dst / "proposals.json").read_text(encoding="utf8"))
for ob in list(bpy.context.selected_objects):
    ob.select_set(False)


def link(name, data, kind):
    obj = bpy.data.objects.new(name, data)
    collection.objects.link(obj)
    obj["basis"] = "estimated"
    obj["role"] = kind
    obj.color = (0.01, 0.54, 0.38, 1) if kind == "guide" else (0.88, 0.31, 0.045, 1)
    obj.show_in_front = True
    obj.hide_render = True
    return obj


for name, points in proposals.items():
    data = bpy.data.curves.new("Estimate " + name, "CURVE")
    data.dimensions = "3D"
    data.bevel_depth = 0.0013
    data.bevel_resolution = 1
    line = data.splines.new("POLY")
    P = np.asarray(points, float) / 1000
    line.use_cyclic_u = bool(len(P) > 2 and np.linalg.norm(P[0] - P[-1]) < 1e-7)
    if line.use_cyclic_u:
        P = P[:-1]
    line.points.add(len(P) - 1)
    line.points.foreach_set("co", np.c_[P, np.ones(len(P))].astype(np.float32).ravel())
    link("Estimate " + name, data, "guide")

for name, row in report["inferred"].items():
    if not row.get("file"):
        continue
    with np.load(dst / row["file"]) as net:
        mesh = bpy.data.meshes.new(name + " loops")
        mesh.from_pydata((net["control"] / 1000).tolist(), [], net["quads"].tolist())
    mesh.update()
    ob = link(name + " loops", mesh, "quad strip")
    ob.display_type = "WIRE"
    ob.show_all_edges = ob.show_wire = True
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
if proposals:
    for name in ("Lines", "Lines mirrored", "Details", "Helper lines"):
        layer = bpy.context.view_layer.layer_collection.children.get(name)
        if layer:
            layer.hide_viewport = True
    points = np.vstack(list(proposals.values())) / 1000
    centre = Vector((points.min(0) + points.max(0)) / 2)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                view = area.spaces.active
                view.shading.type = "SOLID"
                view.shading.color_type = "OBJECT"
                view.overlay.show_floor = view.overlay.show_axis_x = view.overlay.show_axis_y = False
                state = view.region_3d
                state.view_location = centre
                state.view_distance = float(np.linalg.norm(np.ptp(points, axis=0))) * 1.15 + 0.1
                state.view_perspective = "ORTHO"
                state.view_rotation = Vector((0.23, -1, -0.18)).to_track_quat("-Z", "Y")
check = bpy.ops.wm.save_as_mainfile(filepath=str(dst / "Proposals.blend"), copy=True)
if "FINISHED" not in check:
    raise RuntimeError("Could not save proposal copy")
