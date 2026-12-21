from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"))
import bpy, numpy as np
from quality import write
from late_cut import run

out = Path(sys.argv[-1])
out.mkdir()
assert bpy.app.background and bpy.data.filepath
s = bpy.context.scene
master = s.objects["Shallow Crown"]
c = bpy.data.curves.new("Door", "CURVE")
c.dimensions = "3D"
c.bevel_depth = 0.001
sp = c.splines.new("BEZIER")
sp.bezier_points.add(3)
for i, p in enumerate(sp.bezier_points):
    p.co = (-0.05 + 1.10 * i / 3, 0.201, 0.711)
    p.handle_left_type = p.handle_right_type = "AUTO"
o = bpy.data.objects.new("Rail", c)
o["role"] = "parting"
s.collection.objects.link(o)
spec = dict(
    master=master.name,
    output="Panels",
    thickness_mm=2.0,
    bevel_mm=0.4,
    expected_islands=2,
    shape_review="fixture",
    witness_mm=[
        [x, y, 710 + 2.8 * np.sin(x * 0.001 * np.pi) * 4 * (y / 400) * (1 - y / 400)]
        for x in (150, 500, 850)
        for y in (65, 335)
    ],
    witness_tolerance_mm=0.4,
    cuts=[dict(id="door", rail="Rail", gap_mm=4.0, out=[0, 0, 1.0])],
)
write(out / "cut.json", spec)
bpy.ops.wm.save_as_mainfile(filepath=str((out / "uncut.blend").resolve()))
no = run(dict(spec, shape_review="pending"), out / "forbidden.blend")
assert no["status"] == "REVIEW" and not (out / "forbidden.blend").exists()
bad = run(dict(spec, witness_mm=[[10, 50, 723], *spec["witness_mm"][1:]]))
assert bad["status"] == "FAIL"


def check_result(tag, r):
    print(tag, r["status"], r["issues"][:3], r.get("cuts", {}).get("door", {}).get("lip_extent_mm"))
    write(out / (tag + ".json"), r)


def reopen():
    bpy.ops.wm.open_mainfile(filepath=str((out / "live.blend").resolve()))
    return bpy.context.scene.objects["Panel Controls"]


r = run(spec, out / "live.blend")
check_result("first", r)
assert r["status"] == "PASS"
ctrl = reopen()
v = run(spec, recheck=True)
check_result("reopen", v)
assert v["status"] == "PASS" and r["master_signature"] == v["master_signature"]
ctrl["Gap door"] = 6.0
ctrl["Bevel"] = 0.55
ctrl["Segments"] = 4
ctrl["Profile"] = 0.62
ctrl.update_tag()
bpy.context.view_layer.update()
q = run(spec, recheck=True)
check_result("changes", q)
assert q["status"] == "PASS" and q["cuts"]["door"]["gap_error_mm"]["maximum"] < 0.02
ctrl["Bevel"] = 1.1
ctrl.update_tag()
bpy.context.view_layer.update()
assert run(spec, recheck=True)["status"] != "PASS"
print("Late cut suite passed")
