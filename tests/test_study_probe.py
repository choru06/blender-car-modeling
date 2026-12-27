"""Guide-only patch trials compared to full projections on the same assembly."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
from mesh_study import Study
from photo_guides import Guides
from quality import write

D = dict(length=4200, width=1800, height=1500, wheelbase=2400, front=800,
         diameter=600, section=200, track=[1500, 1500])
TOP = dict(ortho="top", origin=[160, 100], px_per_m=100, size=[320, 200])


def grid(x, y, z=800):
    a, b = np.meshgrid(x, y)
    return np.stack((a, b, np.full_like(a, z)), axis=-1).astype(float)


def make(tmp_path, view, held=None, **kwargs):
    ref = tmp_path / "ref.json"
    views = dict(plan=view)
    if held:
        views["secret"] = dict(held, use="check", features={"secret": {"invalid": True}})
    write(ref, dict(dimensions=D, views=views))
    return Study(ref, **kwargs)


def standard(model):
    return np.concatenate([np.where(r["ok"], r["hit"][:,r["j"]]-r["marks"][:,r["j"]], np.nan)*1000/r["cam"].size[0]
                           for r in model._measured_rows()])


def test_active_and_stationary_can_exchange_support_and_lose_coverage(tmp_path):
    marks = dict(
        roof=dict(edge="up", mark=[[100,50],[160,50],[240,50]]),
        beam=dict(edge="up", mark=[[150,53]], parts="owner:trim"),
        back=dict(edge="down", mark=[[110,110]], side="left"),
    )
    s = make(tmp_path, dict(TOP, features=marks), dict(TOP, ortho="side"))
    s.grid(grid([-700,0,700],[100,450]), [0,0,1], "Roof", mirror=True)
    s.grid(grid([-400,400],[230,470]), [0,0,1], "Beam", owner="trim")
    p = s.probe("Roof")
    before = p.points.copy()
    assert set(p.marks) == {("plan", name) for name in marks}
    err = p.residuals(before)
    np.testing.assert_allclose(err, standard(s), equal_nan=True)
    assert np.isnan(err[2]) and err[1] == pytest.approx(9.375)
    for a in (80, -40, 200):
        xyz = before + [0,a,0]
        rev, report = p.review(xyz)
        expected = standard(rev)
        np.testing.assert_allclose(p.residuals(xyz), expected, equal_nan=True)
        assert report["after"] == rev.scores() and "check" not in report["after"]
        assert rev._parts["Roof~"].points[0, 1] == -xyz[0, 1]
    changed = before + [350,0,0]
    rev, report = p.review(changed)
    assert report["regressions"] and any("lost" in x for x in report["first"])
    np.testing.assert_allclose(p.residuals(changed), standard(rev), equal_nan=True)
    np.testing.assert_array_equal(s._parts["Roof"].points, before)
    np.testing.assert_array_equal(p.points, before)


def test_perspective_and_bounds_shift_multi_panel_trial(tmp_path):
    m = np.eye(4)
    m[2,3] = 3
    cam = dict(width=320,height=200,principal=[160,100],f_px=200,matrix_world=m.tolist())
    write(tmp_path/"rig.json",cam)
    single = Guides(tmp_path/"rig.json")
    named = Guides({"views":{"plan":{"camera":tmp_path/"rig.json"}}})
    np.testing.assert_allclose(single.P["camera"], named.P["plan"])
    with pytest.raises(ValueError, match="Omit id"):
        Guides({"views":{"plan":{"camera":tmp_path/"rig.json", "id":"other"}}})
    marks = {k:dict(edge=k,mark=[[148,96],[160,107]]) for k in ("left","right","up","down")}
    s = make(tmp_path,dict(camera="rig.json",features=marks),geometry_frame="bounds")
    for name,x,y,z in [("Top",400,500,950),("Centre",450,450,800),("Trim",610,300,750)]:
        s.grid(grid([-x-100,x-100],[-y,y],z),[0,0,1],name)
    trial = s.probe("Trim","Top")
    assert trial.slices == {"Trim":slice(0,4),"Top":slice(4,8)}
    points = trial.points.copy()
    old = standard(s)
    s.grid(grid([-900,900],[-700,700]),[0,0,1],"Later")
    np.testing.assert_allclose(trial.residuals(points),old,atol=1e-9)
    rng = np.random.default_rng(7)
    for _ in range(10):
        q = points + rng.normal(0,48,size=points.shape)
        candidate, note = trial.review(q)
        assert "Later" not in candidate._parts
        assert note["changed"] > 0
        np.testing.assert_allclose(trial.residuals(q),standard(candidate),atol=1.e-9)
        assert not note["folds"]
    import json
    (tmp_path/"rig.json").write_text(json.dumps(dict(cam,f_px=280)))
    with pytest.raises(ValueError,match="changed"):
        trial.review(points)


def test_motion_can_be_invisible_or_supported_by_only_one_camera(tmp_path):
    plan = dict(TOP, features=dict(roof=dict(edge="up", mark=[[160, 52]])))
    secret = dict(TOP, ortho="side")
    s = make(tmp_path, plan, secret)
    s.grid(grid([-500, 500], [100, 450]), [0, 0, 1], "Roof", mirror=True)
    trial = s.probe("Roof")
    _, depth = trial.review(trial.points + [0, 0, 12], limit=0)
    assert depth["max_motion_mm"] == 12 and depth["changed"] == 0
    assert depth["response"] == {"plan": dict(shifted=0, closer=0, farther=0, lost=0, gained=0, peak_per_1000=0)}
    _, wider = trial.review(trial.points + [0, 30, 0])
    assert wider["response"]["plan"] == dict(shifted=1, closer=1, farther=0, lost=0, gained=0, peak_per_1000=9.375)
    _, lost = trial.review(trial.points + [530, 0, 0])
    assert lost["response"]["plan"]["lost"] == 1 and lost["response"]["plan"]["shifted"] == 0
    assert not lost["response"]["plan"]["closer"]


def test_response_counts_an_overshoot_without_claiming_a_gain(tmp_path):
    s = make(tmp_path, dict(TOP, features=dict(roof=dict(edge="up", mark=[[160, 50]]))))
    s.grid(grid([-500, 500], [100, 450]), [0, 0, 1], "Roof", mirror=True)
    p = s.probe("Roof")
    p.points[:, 1] += 100  # editing this working copy should not erase the baseline
    _, review = p.review(p.points)
    assert review["max_motion_mm"] == 100
    assert review["response"]["plan"] == dict(shifted=1, closer=0, farther=0, lost=0, gained=0, peak_per_1000=31.25)


def test_probe_guardrails_and_fold_location(tmp_path):
    s = make(tmp_path,dict(TOP,features=dict(left=dict(edge="up",mark=[[160,130]],side="left"))))
    s.grid(grid([-450,450],[0,300]),[0,0,1],"panel",mirror=True)
    for patches in [(),("panel~",),("bad",),("panel","panel")]:
        with pytest.raises(ValueError):
            s.probe(*patches)
    p = s.probe("panel")
    with pytest.raises(ValueError,match="seam"):
        p.review(p.points + [0,1,0])
    q = p.points.copy()
    q[3,0] = -600
    _,report = p.review(q)
    assert report["folds"] == [dict(part="panel",folded=1,face=0)]
    with pytest.raises(ValueError):
        p.residuals(p.points[:2])
    with pytest.raises(ValueError):
        p.residuals(p.points*np.nan)
    with pytest.raises(ValueError):
        p.review(p.points, limit=-1)


@pytest.fixture
def strip_study(tmp_path):
    return make(tmp_path, dict(TOP, features=dict(rim=dict(edge="down", mark=[[160, 100]]))))


def test_review_finds_reversed_strip_with_unchanged_guide(strip_study):
    strip_study.grid(grid([-450, 450], [0, 5, 10]), [0, 0, 1], "skin")
    p = strip_study.probe("skin")
    q = p.points.copy()
    q[-2:, 1] = 1
    np.testing.assert_array_equal(p.residuals(q), [0.0])
    candidate, report = p.review(q, limit=0)
    assert candidate.topology() == {}  # Both faces still have four right angles.
    assert report["changed"] == report["regressions"] == 0
    assert report["folds"] == [dict(part="skin", folded=1, face=1, neighbor=0, edge=[2, 3])]
    assert not p.review(p.points)[1]["folds"]


def test_review_checks_shared_edge_even_when_neither_face_reverses(strip_study):
    strip_study.grid(grid([-450, 450], [0, 5, 10]), [0, 0, 1], "skin", mirror=True)
    p = strip_study.probe("skin")
    q = p.points.copy()
    q[[0, 1, 4, 5], 2] += 50  # Two ~84 degree turns in opposite directions.
    _, report = p.review(q)
    fold, = report["folds"]
    assert fold["part"] == "skin" and fold["edge"] == [2, 3]
    assert {fold["face"], fold["neighbor"]} == {0, 1}


def test_review_uses_shared_vertex_ids_for_congruent_flaps(strip_study):
    sheet = grid([-450, 0, 450], [0, 5, 10])
    # Adjacent rows are nonconsecutive in the face list. Face 2 has reversed winding.
    strip_study.add("skin", sheet.reshape(-1, 3), [[0, 1, 4, 3], [1, 2, 5, 4], [6, 7, 4, 3], [4, 5, 8, 7]])
    p = strip_study.probe("skin")
    q = p.points.copy()
    q[-3:, 1] = 0
    assert p.review(q)[1]["folds"] == [dict(part="skin", folded=2, face=2, neighbor=0, edge=[3, 4])]


def test_review_distinguishes_isolated_reversal_from_rigid_rotation(strip_study):
    strip_study.grid(grid([-450, 450], [0, 5]), [0, 0, 1], "skin")
    p = strip_study.probe("skin")
    rotated = p.points * [1, -1, -1] + [25, 10, 1600]
    assert not p.review(rotated)[1]["folds"]
    q = p.points.copy()
    q[-2:, 1] = -4
    assert p.review(q)[1]["folds"] == [dict(part="skin", folded=1, face=0)]


def test_review_preserves_authored_crease_and_rigid_turn(strip_study):
    sheet = grid([-450, 450], [0, 5, 1])
    sheet[-1, :, 2] += 1
    strip_study.grid(sheet, [0, 0, 1], "crease")
    p = strip_study.probe("crease")
    q = p.points.copy()
    q[-2:, 2] += 0.2
    assert not p.review(q)[1]["folds"]
    assert not p.review(p.points * [1, -1, -1] + [5, 10, 1600])[1]["folds"]
    q[-2:, 2] = 800  # Closing the remaining gap now makes the strip overlap.
    assert p.review(q)[1]["folds"][0]["edge"] == [2, 3]


def test_small_crease_adjustment_across_cutoff_is_not_a_fold(strip_study):
    sheet = grid([-450, 450], [0, 5, 1])
    sheet[-1, :, 2] += 4 * np.tan(np.deg2rad(31))
    strip_study.grid(sheet, [0, 0, 1], "crease")
    p = strip_study.probe("crease")
    q = p.points.copy()
    q[-2:, 2] = 800 + 4 * np.tan(np.deg2rad(29))
    assert not p.review(q)[1]["folds"]


def test_aliased_holdout_cannot_enter_cache(tmp_path):
    s=make(tmp_path,dict(TOP,features=dict(test=dict(edge="up",mark=[[150,0]]))),TOP)
    s.grid(grid([-90,90],[0,30]),[0,0,1],"sill")
    with pytest.raises(ValueError,match="independent"):
        s.probe("sill")
