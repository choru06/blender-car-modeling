"""Footprint extrema and a trim veto for local panel trials."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
from mesh_study import Study
from quality import write


D = dict(length=4300, width=1800, height=1510, wheelbase=2450, front=845,
         diameter=650, section=215, track=[1520, 1530])
Q = [[0, 1, 2, 3]]
P = np.array([[-20., -20., 0], [20., -20., 0], [20., 20., 0], [-20., 20., 0]])
Z = [0, 0, 1]


def scene(tmp_path):
    path = tmp_path / "check.json"
    view = dict(size=[320, 200], ortho="top", origin=[160, 100], px_per_m=120,
                features={"roof": dict(edge="up", mark=[[167, 71]])})
    write(path, dict(views={"plan": view}, dimensions=D))
    return Study(path, geometry_frame="bounds")


def test_internal_diagonal_crossing_and_absolute_witness(tmp_path):
    a = P.copy()
    a[[0, 2], 2] = 3
    b = P.copy()
    b[[0, 2], 2] = 4
    b[[1, 3], 2] = 1
    s = scene(tmp_path).add("A", a, Q).add("B", b, Q)
    # All four corresponding vertices have clearance +1 mm. At the centre
    # the extreme triangle pair reveals 2 mm penetration.
    report = s.standoff("A", "B", [0, 0, 5])
    assert report["state"] == "MEASURED"
    assert report["minimum_mm"] == -2
    assert report["maximum_mm"] == 4
    dx = (D["length"] - D["wheelbase"]) / 2 - D["front"]
    assert report["panel_mm"] == [dx, 0, 3]
    assert report["trim_mm"] == [dx, 0, 1]
    assert s.standoff("A", "B", [0, 0, -1])["minimum_mm"] == -4
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("shift,minimum", [
    ((0, 0), 3), ((10, 14), 3), ((40, 0), 3), ((40, 40), 3), ((40.01, 0), None),
])
def test_edges_corners_and_no_coverage(tmp_path, shift, minimum):
    a = P + [0, 80, 0]
    b = a + [*shift, 3]
    s = scene(tmp_path).add("A", a, Q, mirror=True).add("B", b, Q, mirror=True)
    r = s.standoff("A~", "B~", Z)
    assert r["minimum_mm"] == minimum == r["maximum_mm"]
    assert (r["state"] == "NO_FOOTPRINT") == (minimum is None)


def test_oblique_view_agrees_with_independent_convex_hull_linear_program(tmp_path):
    rng = np.random.default_rng(43851)
    s = scene(tmp_path)
    # Every extreme of a linear objective over two quad convex hulls
    # with common X and Y belongs to one of the enumerated triangles.
    for i in range(12):
        u, v = P.copy(), P.copy()
        u[:, 2] = rng.uniform(-4, 3, 4)
        v[:, 2] = rng.uniform(-3, 6, 4)
        theta = rng.uniform(.12, 1.5)
        c, t = np.cos(theta), np.sin(theta)
        v[:, :2] = v[:, :2] @ [[c, -t], [t, c]] + rng.uniform(-32, 32, 2)
        axes = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        a, b = "skin" + str(i), "finish" + str(i)
        s.add(a, u @ axes, Q).add(b, v @ axes, Q)
        r = s.standoff(a, b, axes[2])
        mat = np.vstack((np.c_[u[:, :2].T, -v[:, :2].T],
                         np.repeat(np.eye(2), 4, axis=1)))
        for sign, key in ((1, "minimum_mm"), (-1, "maximum_mm")):
            lp = linprog(sign * np.r_[-u[:, 2], v[:, 2]], A_eq=mat, b_eq=[0, 0, 1, 1])
            assert lp.success and r[key] == pytest.approx(sign * lp.fun, abs=1.e-7)
        np.testing.assert_allclose(np.subtract(r["trim_mm"], r["panel_mm"]), axes[2] * r["minimum_mm"])


def test_projection_requires_valid_patches_and_axis(tmp_path):
    s = scene(tmp_path).add("A", P, Q).add("B", P, Q)
    for key, v in (("A", Z), ("missing", Z), ("B", [0, 0, 0]), ("B", [1, 0, 0])):
        with pytest.raises(ValueError):
            s.standoff("A", key, v)


def test_guard_with_marked_guides_rejects_the_candidate_only(tmp_path):
    y, x = np.indices((7, 9), dtype=float)
    sheet = np.stack((40 * x, 40 * y, x * 0 + 500), -1)
    sheet[3, 4] += [20, 17, 0]
    s = scene(tmp_path).grid(sheet, Z, name="Skin", mirror=True)
    s.add("Badge", P + [180, 130, 502], Q)
    a, r = s.reflow("Skin", max_move_mm=12, clearance=[("Badge", Z, 1.5)])
    assert a is not s and r["clearance"][0]["after"]["minimum_mm"] == pytest.approx(2)
    b, r = s.reflow("Skin", max_move_mm=12, clearance=[("Badge", Z, 3)])
    assert b is s and r["status"] == "REJECTED" and "Badge" in r["reason"]
    assert r["clearance"][0]["before"]["minimum_mm"] == pytest.approx(2)
    s.add("Other", P + [550, 130, 502], Q)
    with pytest.raises(ValueError, match="footprint"):
        s.reflow("Skin", max_move_mm=12, clearance=[("Other", Z, .1)])
    with pytest.raises(ValueError, match="clearance"):
        s.reflow("Skin", max_move_mm=12, clearance=[("Badge", Z, float("nan"))])


def test_guard_rechecks_a_gap_that_becomes_too_small(tmp_path):
    y, x = np.indices((7, 9), dtype=float)
    sheet = np.stack((40*x - 160, 40*y + 60, 800. + 10*np.minimum(0, 4-x)), -1)
    sheet[3, 3] += [20, 17, 0]
    s = scene(tmp_path).grid(sheet, Z, name="Roof")
    s.add("Badge", P + [-80, 140, 802], Q)
    c, r = s.reflow("Roof", max_move_mm=12, clearance=[("Badge", Z, 1.8)])
    item = r["clearance"][0]
    assert item["before"]["minimum_mm"] == pytest.approx(2)
    assert item["after"]["minimum_mm"] < 1.8
    assert c is s and r["status"] == "REJECTED"


@pytest.mark.parametrize("role", ["interior", "mirror", "wheel", "antenna"])
def test_accessory_only_reflow_does_not_require_an_unrelated_body(tmp_path, role):
    y, x = np.indices((7, 9), dtype=float)
    sheet = np.stack((40 * x, 40 * y, x * 0 + 500), -1)
    sheet[3, 4] += [20, 17, 0]
    s = scene(tmp_path).grid(sheet, Z, name="Cover", role=role)
    c, r = s.reflow("Cover", max_move_mm=12)
    assert c is not s and r["status"] == "REVIEW"
