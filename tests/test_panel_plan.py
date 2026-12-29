"""The parent sheet is replaced. Dials drive both returns, even with scripts disabled."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
from mesh_study import Study
from panel_plan import PanelPlan, seam_check
from split_skin import split_sheet


def fixture(tmp_path):
    ref = tmp_path / "body.json"
    ref.write_text(
        json.dumps(
            dict(
                views={},
                dimensions=dict(
                    length=4200,
                    width=1800,
                    height=1400,
                    front=700,
                    wheelbase=2600,
                    diameter=640,
                    section=210,
                    track=[1500, 1500],
                ),
            )
        )
    )
    s = Study(ref)
    rows = np.array([[[x, 900, z] for x in range(-180, 181, 30)] for z in range(250, 801, 50)], float)
    opts = dict(
        at=[6.0] * len(rows),
        out=[0, 1, 0],
        band=(3, 9),
        spans=(3, 3),
        gap_mm=4.0,
        radius_mm=1.0,
        depth_mm=8.0,
        min_clear_mm=2.8,
        owners=("F", "R"),
    )
    return s, rows, opts


@pytest.mark.parametrize("reverse", [False, True])
def test_split_opens_real_space_in_either_winding(tmp_path, reverse):
    s, rows, opts = fixture(tmp_path)
    if reverse:
        rows = rows[::-1]
    left, right, info = split_sheet(rows, **opts)
    assert left[:, :, 0].max() == -2 and right[:, :, 0].min() == 2
    np.testing.assert_array_equal(left[:, :4], rows[:, :4])
    np.testing.assert_array_equal(right[:, -4:], rows[:, -4:])
    assert left[:, :, 1].max() == 900 and left[:, :, 1].min() == 892
    assert info["clear_mm"] == pytest.approx(4)
    assert min(info["skin_min_corner"], info["min_corner"]) > 0.9
    s.grid(rows, opts["out"], "parent", mirror=True, material="mica")
    t, _ = s.partition("parent", names=("front", "rear"), **opts)
    assert set(s.patches()) == {"parent"} and set(t.patches()) == {"front", "rear"}
    assert set(t._parts) == {"front", "rear", "front~", "rear~"}
    assert t.patches()["front"]["material"] == "mica" and not t.topology()
    assert np.min(np.abs(t._packed()["points"][:, 0])) >= 2


def plan(tmp_path):
    s, rows, opts = fixture(tmp_path)
    s.grid(rows, opts["out"], "side", mirror=True)
    a = dict(opts, name="side", names=["door", "fender"], gap_mm="$Gap", depth_mm="$Depth")
    return PanelPlan(s, [a], {"Gap": [3, 4, 5], "Depth": [6, 8, 10]})


def test_plan_rebuild_changes_both_sides_without_destroying_the_source(tmp_path):
    p = plan(tmp_path)
    base, notes, variations = p.rig()
    assert set(variations["Gap"]) == set(variations["Depth"]) == {"door", "fender"}
    np.testing.assert_allclose(np.array(notes[0]["points_mm"])[:, 0], 0)
    other, _, _ = fixture(tmp_path)
    restored = PanelPlan.restore(other, json.loads(json.dumps(p.recipe())))
    for gap in [3.0, 4.0, 5.0]:
        body, _ = restored.build(Gap=gap)
        assert body.net("door")[0][:, 0].max() == pytest.approx(-gap / 2)
        assert body.net("fender")[0][:, 0].min() == pytest.approx(gap / 2)
    assert not other.patches()
    for bad in [dict(Gap=6), dict(Gap=True), dict(Width=1)]:
        with pytest.raises(ValueError):
            p.build(**bad)


def test_seam_check_keeps_coordinates_and_reports_final_owners(tmp_path):
    _, notes = plan(tmp_path).build()
    n = notes[0]
    n["shift_mm"] = 125.0
    opts = dict(name="Front", gap_range_mm=[3.6, 4.5], max_flush_mm=0.25, max_offset_mm=0.4)
    mark = seam_check(n, panels=["A", "B"], omit_ends=1, **opts)
    assert mark["points_mm"][0] == [125.0, 900.0, 300.0] and n["points_mm"][1][0] == 0.0
    assert mark["a"] == "A" and mark["b"] == "B" and mark["orientation"] == 1
    assert len(mark["out"]) == mark["samples"] == 41
    with pytest.raises(ValueError):
        seam_check(n, omit_ends=6, **opts)


@pytest.mark.parametrize(
    "bad",
    [
        dict(gap_mm=1),
        dict(band=(6, 9)),
        dict(at=[6] * 2),
        dict(depth_mm=0.5),
        dict(spans=(0, 1)),
        dict(owners=["side", "Side"]),
        dict(at=[1, 11] * 6),
        dict(radius_mm=np.nan),
        dict(out=[0, 0, 0]),
    ],
)
def test_invalid_split_cannot_mutate_the_master(tmp_path, bad):
    s, rows, opts = fixture(tmp_path)
    s.grid(rows, opts["out"], "panel")
    before = s.net("panel")[0].copy()
    with pytest.raises(ValueError):
        s.partition("panel", names=["F", "R"], **dict(opts, **bad))
    np.testing.assert_array_equal(s.net("panel")[0], before)


def test_corner_or_closed_topology_needs_a_different_cut(tmp_path):
    s, rows, opts = fixture(tmp_path)
    s.grid(rows, opts["out"], "side")
    pts, q = s.net("side")
    s.add("mixed", pts, q[::-1])
    with pytest.raises(ValueError):
        s.partition("mixed", names=["first", "second"], **opts)
    with pytest.raises(ValueError):
        s.partition("side", names=["first", "second"], **dict(opts, out=[0, -1, 0]))


@pytest.mark.skipif(not shutil.which("blender"), reason="Blender CLI required")
def test_saved_rig_works_offline(tmp_path):
    dest = plan(tmp_path).save_blend(tmp_path / "panels.blend")
    script = tmp_path / "inspect_rig.py"
    script.write_text(
        """
import bpy,json
s=bpy.context.scene
m=s.objects["Panel dimensions"]
recipe=json.loads(bpy.data.texts[m["recipe"]].as_string())
assert len(recipe["masters"])==1 and "side" not in s.objects
for gap,depth in [(3,10),(5,6),(4,8),(4.5,9)]:
    m["Gap"]=float(gap)
    m["Depth"]=float(depth)
    m.update_tag()
    bpy.context.view_layer.update()
    for name,sign in (("door",-1),("fender",1)):
        ob=s.objects[name]
        mesh=ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        assert all(d.driver.is_valid for d in ob.data.shape_keys.animation_data.drivers)
        assert all(len(p.vertices)==4 for p in mesh.polygons)
        assert abs(min(v.co.x*1000*sign for v in mesh.vertices)-gap/2)<.002
        assert abs(min(abs(v.co.y)*1000 for v in mesh.vertices)-(900-depth))<.002
        assert min(v.co.y for v in mesh.vertices)<0<max(v.co.y for v in mesh.vertices)
""",
        encoding="utf8",
    )
    cmd = [
        "blender",
        "-b",
        "--factory-startup",
        "--disable-autoexec",
        "--offline-mode",
        dest,
        "--python-exit-code",
        "1",
        "--python",
        script,
    ]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    assert p.returncode == 0, p.stdout
