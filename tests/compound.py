"""Two separately controlled cuts on one arched, unbroken master sheet."""

from pathlib import Path
import bpy, sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
from quality import read, write
from late_cut import run

root = Path(sys.argv[-1])
root.mkdir()
s = bpy.context.scene
assert bpy.app.background and bpy.data.filepath
spec = read(Path(__file__).resolve().parents[1] / "blender-car-modeling/references/cut.json")
master = s.objects[spec["master"]]


def z(x, y):
    return 0.710 + 0.068 * (1 - ((x - 0.50) / 0.50) ** 2) + 0.013 * (1 - ((y - 0.20) / 0.20) ** 2)


for v in master.data.vertices:
    x, y, _ = v.co
    v.co.z = z(x, y)
master.data.update()
master.modifiers[0].levels = 3
master.modifiers[0].render_levels = 3
rail = s.objects["Rail"]
pair = rail.copy()
pair.data = rail.data.copy()
pair.name = "Rear path"
s.collection.objects.link(pair)
for c, center in [(rail, 0.274), (pair, 0.726)]:
    sp = c.data.splines[0]
    sp.bezier_points.add(12)
    for i, b in enumerate(sp.bezier_points):
        t = 2 * np.pi * i / 16
        x, y = center + 0.149 * np.cos(t), 0.20 + 0.118 * np.sin(t)
        b.co = (x, y, z(x, y) - 0.0034)
        b.handle_left_type = b.handle_right_type = "AUTO"
    sp.resolution_u = 32
spec["expected_islands"] = 3
spec["bevel_mm"] = 0.38
spec["cuts"] = [
    dict(spec["cuts"][0], id=tag, rail=c.name, gap_mm=gap, pitch_mm=3, samples=121)
    for tag, c, gap in [("forward", rail, 3.8), ("rear", pair, 4.5)]
]
spec["alternate_pitch_mm"] = [{"forward": p, "rear": p} for p in [2, 1.5, 4, 2.5]]
spec["witness_mm"] = [
    [x * 1000, y * 1000, (z(x, y) - 0.0034) * 1000] for x in (0.20, 0.5, 0.80) for y in (0.109, 0.291)
]
spec["witness_tolerance_mm"] = 0.65
bpy.context.view_layer.update()
write(root / "spec.json", spec)
bpy.ops.wm.save_as_mainfile(filepath=str((root / "master.blend").resolve()))
data = run(spec, root / "Trial.blend")
write(root / "report.json", data)
print("compound", data["status"], [(e["code"], e["where"]) for e in data["issues"]][:12], flush=True)
if data["status"] == "PASS":
    bpy.ops.wm.open_mainfile(filepath=str((root / "Trial.blend").resolve()))
    summary = run(spec, recheck=True)
    write(root / "saved.json", summary)
    print("recheck", summary["status"])
    assert summary["status"] == "PASS" and summary["islands_after"] == 3
    assert summary["topology"]["quad_ratio"] == 1
    assert summary["master_signature"] == data["master_signature"]
    assert summary["shading_deg"]["tangent"]["maximum"] < 0.10
    assert all(q["gap_error_mm"]["maximum"] < 0.1 for q in summary["cuts"].values())
    # The cut no longer leaves this fault behind, so the audit gets a made one: every polygon edge
    # is shared by exactly two faces, yet two of them are drawn through the same inner diagonal.
    from late_cut import edges
    from panel_audit import Panel

    a, b, c, d, e = range(5)
    me = bpy.data.meshes.new("Hidden diagonal")
    me.from_pydata(
        [(0, 0, 0), (0.01, -0.01, 0), (0.02, 0, 0), (0.01, 0.01, 0.005), (0.01, 0.01, -0.005)],
        [],
        [(a, b, c, d), (c, b, a, e), (d, c, e, a)],
    )
    ob = bpy.data.objects.new("Hidden diagonal", me)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.update()
    bad = Panel(ob, bpy.context.evaluated_depsgraph_get(), 1000.0)
    assert sum(bad.polygon_edges.values()) == 0
    assert edges(bad.faces)["nonmanifold"] > 0
else:
    raise ValueError("Compound panel did not pass")
