"""Load a saved fixture in background Blender. Never save test mutations."""

from pathlib import Path
import sys
import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"))
from qa_native import verify
from quality import read, write

src, out = map(Path, sys.argv[sys.argv.index("--") + 1 :])
assert bpy.app.background and bpy.data.filepath and not out.exists()
spec = read(src)
checks = {}


def test(label, expect):
    r = verify(spec)
    codes = sorted(set(i["code"] for i in r["issues"]))
    checks[label] = dict(status=r["status"], codes=codes)
    assert set(expect) <= set(codes), (label, expect, codes)
    if not expect:
        assert r["status"] == "PASS", r["issues"][:1]


test("as_saved", [])
hood = bpy.data.objects["hood.Yn"]
k = hood.data.splines[0].bezier_points[0]
handle = k.handle_right.copy()
k.handle_right.z += 0.052
test("between_anchors_handle", ["STALE_CAGE", "ASYMMETRY_EDIT", "PROBE_MOVED"])
k.handle_right = handle
hood.location.y += 0.022
test("one_side_shift", ["NATIVE_PROJECTION", "ASYMMETRY_EDIT", "JUNCTION_GAP"])
hood.location.y = 0
cam = bpy.data.objects["Camera ForeP"].data
old = cam.lens
cam.lens *= 1.015
test("lens_shift", ["CAMERA_CHANGED"])
cam.lens = old
strip = bpy.data.objects["QA hood.Yp"]
strip.modifiers[0].levels = 2
test("preview_level", ["RAIL_STRUCTURE"])
strip.modifiers[0].levels = 4
old = strip.data.vertices[0].co.copy()
strip.data.vertices[0].co.y += 0.028
strip.data.update()
test("strip_shift", ["STALE_CAGE"])
strip.data.vertices[0].co = old
strip.data.update()
test("restored", [])
hood.name = "missing"
test("missing_curve", ["RAIL_MISSING"])
write(out, checks)
print(checks)
