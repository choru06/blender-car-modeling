"""Build an explicitly unapproved line-only scene. No skin or cuts."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bpy
import numpy as np
from quality import check, read, write
from rails import bezier, add_cameras, preview
from hierarchy import Vehicle


def build(inp, dest):
    check(
        bpy.app.background and not bpy.data.filepath and not dest.exists(),
        "Use an empty background scene",
    )
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rig = Vehicle("Line draft")
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1
    rig.root["review_state"] = "DRAFT. Not approved for skinning."
    mats = {}
    colors = {
        "shut": (0.1, 0.75, 0.48),
        "assembly": (0.95, 0.5, 0.13),
        "opening": (0.91, 0.23, 0.16),
        "hard_edge": (0.89, 0.77, 0.09),
        "soft_roll": (0.6, 0.4, 0.87),
        "section": (0.06, 0.52, 0.93),
        "glass": (0.05, 0.68, 0.91),
    }
    points = []
    for item in inp["curves"]:
        prop = item["role"]
        if prop not in mats:
            m = bpy.data.materials.new("Draft | " + prop)
            m.diffuse_color = (*colors.get(prop, (0.85, 0.26, 0.47)), 1)
            mats[prop] = m
        p = np.asarray(item["cage_mm"]) * 0.001
        ob = bezier(item["name"], p, item["closed"], mats[prop], rig.bucket("guides"))
        ob.parent = rig.root
        ob.data.bevel_depth = 0.0012
        ob["role"] = "candidate"
        ob["feature_type"] = prop
        ob["approval"] = "DRAFT"
        ob["evidence"] = item["confidence"]
        points.extend(p)
    check(points, "No reconstructible spatial guide")
    add_cameras(scene, inp)
    preview(scene, np.array(points))
    rig.assign([obj for obj in scene.objects if obj.type == "CAMERA"], "cameras")
    bpy.ops.wm.save_as_mainfile(filepath=str(dest), compress=True)
    write(dest.with_suffix(".json"), rig.audit())


if __name__ == "__main__":
    src, dest = map(Path, sys.argv[sys.argv.index("--") + 1 :])
    build(read(src), dest)
