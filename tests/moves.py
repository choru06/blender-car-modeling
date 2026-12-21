"""Blender integration suite: target/guard, shape preservation and edge identity."""

from pathlib import Path
import sys
import numpy as np, bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"))
from quality import read
from place import place
from mesh_tracking import SiteTracker

root = Path(sys.argv[-1])
root.mkdir()
assert bpy.app.background and bpy.data.filepath
source = bpy.data.filepath
spec = read(Path(__file__).resolve().parents[1] / "blender-car-modeling" / "references" / "place.json")


def me():
    return bpy.data.objects["Lower"].data


def state():
    return np.array([v.co[:] for v in me().vertices])


def run(label, data, fail=None, hints=False):
    bpy.ops.wm.open_mainfile(filepath=source)
    saved = state()
    path = root / (label + ".blend")
    res = place(data, root / (label + ".json"), path, root / (label + "-hint.blend") if hints else None)
    assert np.array_equal(state(), saved)
    assert not any(a.name.startswith("_qa_") for a in me().attributes)
    print(label, res["status"], [(i["code"], i.get("mm")) for i in res["issues"][:5]])
    if fail:
        assert not path.exists() and fail in [i["code"] for i in res["issues"]]
    else:
        assert path.exists() and res["status"] == "PASS"
        bpy.ops.wm.open_mainfile(filepath=str(path.resolve()))
        assert not any(a.name.startswith("_qa_") for a in me().attributes)
        assert me().vertices[32].co.z == saved[32, 2]
        assert bpy.data.objects["Lower"].modifiers["SubD"].show_viewport
        if label == "point":
            with SiteTracker(bpy.data.objects["Lower"], 1000, [dict(vertex=40, guard=False)], 2) as t:
                assert abs(t.values(t.p0)[0, 2] - 802) < 0.04
            assert {m["vertex"] for m in res["controls"]} <= {36, 40, 41, 44}
            bpy.ops.wm.open_mainfile(filepath=str((root / "point-hint.blend").resolve()))
            assert np.array_equal(state(), saved) and any(
                o.name.startswith("v40:") for o in bpy.context.scene.objects
            )
    return res


run("point", spec, hints=True)
run("capped", dict(spec, max_move_mm=0.2), "TARGET_MISS")
run("cage", dict(spec, cage_tolerance_mm=0.16), "CAGE_MISS")
run("shape", dict(spec, max_shape_mm=0.2), "BASE_SHAPE")
edge = dict(
    spec, targets=[dict(id="u", edge=[40, 44], t=0.38, target_mm=[19, -2, 800.75], axes="z")], guards=[]
)
run("edge", edge)
pick = dict(
    spec,
    targets=[dict(id="sample", surface_mm=[14, -57, 800], target_mm=[14, -57, 800.8], axes="z")],
    guards=[],
)
run("face", pick)
path = dict(
    spec,
    targets=[],
    guards=[],
    rings=0,
    tolerance_mm=0.16,
    max_shape_mm=2.0,
    chains=[
        dict(
            id="lip",
            axes="z",
            vertices=list(range(32, 49, 4)),
            points_mm=[
                [-100, -2, 800.65],
                [-50, -2, 801],
                [0, -2, 801.12],
                [50, -2, 801],
                [100, -2, 800.65],
            ],
        )
    ],
)
run("chain", path)
run("contradiction", dict(spec, guards=[dict(id="hold", vertex=40)]), "TARGET_MISS")
print("Placement suite finished")
