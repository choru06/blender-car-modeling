"""Render no pixels. Inspect proposed metric controls in a new, separate Blender file."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bpy
import numpy as np
from rails import strip, bezier, add_cameras, preview
from qa_native import coords, ordered_boundary
from curve_math import bezier_samples, closest
from quality import check, read, write, summary
from hierarchy import Vehicle


def build(report, dest):
    check(
        bpy.app.background and not bpy.data.filepath and not dest.exists(),
        "Use a fresh standalone preview",
    )
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    rig = Vehicle("Seam review")
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    points = []
    checks = {}
    colors = {}
    for k, rgba in (("Input", (0.92, 0.22, 0.035, 1)), ("Proposal", (0.03, 0.52, 0.92, 1))):
        m = bpy.data.materials.new(k)
        m.diffuse_color = rgba
        colors[k] = m
    qa = []
    for row in report["paths"]:
        for rev, key in (("Input", "before_mm"), ("Proposal", "proposed_mm")):
            for sign in [1, -1] if row["mirror"] else [1]:
                label = row["id"] + (" direct" if sign == 1 else " opposite")
                tag = rev + " " + label
                check(len(tag.encode()) <= 63, "Use an ID of at most 40 characters")
                ctrl = np.array(row[key], float) * [0.001, 0.001 * sign, 0.001]
                closed = row["closed"]
                ob = bezier(tag, ctrl, closed, colors[rev], rig.bucket("guides"))
                ob.parent = rig.root
                ob["approval"] = "REVIEW"
                ob["source"] = row["source"]
                ob["local_fit"] = row["local_status"]
                ob.data.bevel_depth = 0.0014 if rev == "Input" else 0.0017
                points.extend(ctrl)
                ribbon = (
                    strip("Check " + label, ctrl, closed, rig.bucket("qa")) if rev == "Proposal" else None
                )
                if ribbon:
                    ribbon.parent = rig.root
                    qa.append((ribbon, ob))
    check(qa, "Missing candidate")
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    for ribbon, ob in qa:
        abc, closed = coords(ob)
        limit = bezier_samples(*abc, closed, 64)
        rim = ordered_boundary(ribbon, limit, closed, dg)
        a = closest(limit, rim)[0] * 1000
        b = closest(rim, limit)[0] * 1000
        checks[ob.name] = dict(native_to_bezier_mm=summary(a), bezier_to_native_mm=summary(b))
    rig.assign([p[0] for p in qa], "qa")
    add_cameras(scene, report)
    preview(scene, np.asarray(points))
    rig.assign([o for o in scene.objects if o.type == "CAMERA"], "cameras")
    rig.root["status"] = "REVIEW only. Orange input and blue proposal. No panel cutting."
    checks["organization"] = rig.audit()
    scene.render.image_settings.file_format = "PNG"
    bpy.ops.wm.save_as_mainfile(filepath=str(dest), compress=True)
    # The serialized guide is what users edit. Read it back before reporting success.
    bpy.ops.wm.open_mainfile(filepath=str(dest), load_ui=False)
    for name in checks:
        if name != "organization":
            check(bpy.context.scene.objects[name].type == "CURVE", "Serialized editable guide missing")
    write(dest.with_suffix(".json"), checks)


if __name__ == "__main__":
    src, dest = map(Path, sys.argv[sys.argv.index("--") + 1 :])
    build(read(src), dest)
