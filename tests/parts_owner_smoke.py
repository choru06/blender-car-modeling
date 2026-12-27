"""Run with python -B tests/parts_owner_smoke.py. One offline Blender process, no retained files."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "blender-car-modeling" / "scripts"
sys.path.insert(0, str(SCRIPTS))
import parts
from quality import read, write


SETUP = """
import bpy, sys
sys.dont_write_bytecode = True
bpy.context.preferences.filepaths.file_preview_type = "NONE"
bpy.data.objects["Cube"].name = "Body"
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-3], compress=True)
"""

READBACK = """
import bpy, sys
from io import BytesIO
import numpy as np
import shape_scene

bpy.ops.wm.open_mainfile(filepath=sys.argv[-1])
objects = bpy.context.scene.objects
expected = {"Inner": "front_door", "Frame": "fixed", "Badge": "tailgate", "Trim": "Trim"}
unlabeled = ("Body", "Legacy", "Blank", "PanelArray")
for name, owner in expected.items():
    ob = objects[name]
    assert ob.type == "MESH" and ob.get("owner") == owner, (name, ob.get("owner"), owner)
for name in unlabeled:
    assert "owner" not in objects[name], name
assert all("role" not in ob for ob in objects if ob.type == "MESH")
for name in ("Inner", "Frame"):
    ob = objects[name]
    assert ob.users_collection[0].name == "Structure"
    assert ob.modifiers[0].type == "MIRROR"
    evaluated = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    assert sorted(np.sign(f.center.y) for f in evaluated.data.polygons) == [-1, 1], name
assert not objects["Badge"].modifiers
buffer = BytesIO()
shape_scene.capture({}, buffer)
buffer.seek(0)
with np.load(buffer) as data:
    owners = dict(zip(data["names"], data["owners"]))
    assert all(owners[k] == v for k, v in expected.items()), owners
    assert all(owners[k] == "body" for k in unlabeled), owners
print("PARTS OWNER PASS", expected)
"""


def background(script, files, scene):
    # Legacy rows, blank labels and per-face panel arrays are not object owners.
    data = read(files[1])
    legacy = dict(data["parts"][0], name="Legacy")
    del legacy["owner"]
    data["parts"].extend([legacy, dict(legacy, name="Blank", owner="  "), dict(legacy, name="PanelArray", owner=["Side"])])
    files[1].write_text(json.dumps(data), encoding="utf8")
    result = subprocess.run(
        [os.environ.get("BLENDER_EXE", "blender"), "-b", "--factory-startup", "--offline-mode",
         "--disable-autoexec", "--python-exit-code", "1", "--python-expr", SETUP,
         "-P", SCRIPTS / script, "--python-expr", READBACK, "--", *files],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", timeout=60,
    )
    print(result.stdout, end="")
    if result.returncode or "PARTS OWNER PASS" not in result.stdout:
        raise RuntimeError(f"Blender owner readback failed (exit {result.returncode})")


def smoke(root):
    points = [[0, 100, 0], [10, 100, 0], [10, 110, 0], [0, 110, 0]]
    faces = [[0, 1, 2, 3]]
    np.savez(root / "skin.npz", points=points, tri=[[0, 1, 2], [0, 2, 3]])
    np.savez(root / "plan.npz", control=points, quads=faces, owner=["Side"],
             sharp=[], strength=[], pin=[], pin_steps=[])
    layer = dict(points=points, faces=faces, mirror=True, material="rubber")
    inner = root / "inner"
    inner.mkdir()
    write(inner / "report.json", dict(issues=[]))
    write(inner / "inner.json", [dict(layer, name="Inner", part="front_door"), dict(layer, name="Frame", part="")])
    structure = {"type": "structure", "name": "Structure", "from": "inner"}
    box = dict(type="box", material="chrome", mirror=False, size_mm=[20, 10, 5], bevel_mm=0)
    badge = dict(box, name="Badge", owner="tailgate", centre_mm=[0, 0, 10])
    trim = dict(box, name="Trim", centre_mm=[0, 0, 20])
    write(root / "parts.json", dict(body=".", parts=[structure, badge, trim]))
    report = parts.run(root / "parts.json", root, background)
    assert report["status"] == "PASS", report


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        smoke(Path(tmp))
