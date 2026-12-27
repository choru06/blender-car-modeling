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


def test_aliased_holdout_cannot_enter_cache(tmp_path):
    s=make(tmp_path,dict(TOP,features=dict(test=dict(edge="up",mark=[[150,0]]))),TOP)
    s.grid(grid([-90,90],[0,30]),[0,0,1],"sill")
    with pytest.raises(ValueError,match="independent"):
        s.probe("sill")
