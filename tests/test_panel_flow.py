"""In-memory synthetic cages only."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import panel_flow
from panel_flow import propose


def grid(h=9, w=13):
    y, x = np.indices((h, w), dtype=float)
    z = 25 - .2 * (x - w // 2)**2 - .5 * (y - h // 2)**2
    corners = np.arange(h * w).reshape(h, w)[:-1, :-1].ravel()
    return np.stack((40 * x, 40 * y, z), -1).reshape(-1, 3), corners[:, None] + [0, 1, w+1, w]


def test_local_trial_keeps_stations_and_xyz_rims_including_hole():
    p, q = grid()
    hole = q[25]
    q = np.delete(q, 25, axis=0)
    p[57] += [15, 8, -14]
    p[73] += [-29, 6, 4]
    p[47, 2] += 9
    station = np.arange(4, len(p), 13)
    border = np.arange(len(p)).reshape(9, 13)
    lock = np.r_[border[[0, -1]].ravel(), border[:, [0, -1]].ravel(), hole, station]
    p.flags.writeable = q.flags.writeable = False
    trial, r = propose(p, q, fixed=station, max_move_mm=14)
    assert r["status"] == "REVIEW" and not np.shares_memory(p, trial)
    assert r["free"] == len(p) - len(np.unique(lock))
    np.testing.assert_array_equal(trial[lock], p[lock])
    assert np.linalg.norm(trial - p, axis=1).max() == r["max_move_mm"] <= 14
    for key in ("aspect95", "jump95", "bend95_deg", "bend_max_deg", "twist_mm", "swing_rms"):
        assert r["after"][key] < r["before"][key]
    assert r["after"]["minimum"] > r["before"]["minimum"]
    json.dumps(r, allow_nan=False)


def test_real_crease_keeps_both_support_faces_and_excludes_sharp_hinges():
    p, q = grid(9, 11)
    p[:, 2] = .5 * abs(p[:, 0] - 200)
    p[46] += [11, 10, -20]
    p[74] += [9, -11, 7]
    sharp = np.arange(5, len(p) - 11, 11)[:, None] + [11, 0]
    trial, r = propose(p, q, sharp=sharp, max_move_mm=10)
    support = np.arange(len(p)) % 11
    hold = abs(support - 5) <= 1
    np.testing.assert_array_equal(trial[hold], p[hold])
    assert r["status"] == "REVIEW"
    assert r["after"]["bend_max_deg"] < r["before"]["bend_max_deg"] < 30


def test_pinched_cage_ignores_index_order_orientation_and_world_axes():
    p, q = grid(7, 9)
    p[:, 2] = 0
    p[31] += [20, 17, 0]
    fixed = np.arange(len(p)) % 9 == 2
    trial, r = propose(p, q, max_move_mm=12, fixed=fixed)
    assert r["before"]["pinched"] == 1 and r["after"]["pinched"] == 0
    assert "locked_corner" not in r
    assert r["max_normal_mm"] == 0
    rng = np.random.default_rng(4)
    rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    order = rng.permutation(len(p))
    faces = np.argsort(order)[np.roll(q[::-1, ::-1], 1, axis=1)]
    moved, _ = propose(p[order] @ rotation + 500, faces, fixed=fixed[order], max_move_mm=12)
    np.testing.assert_allclose(moved, trial[order] @ rotation + 500, atol=.005, rtol=0)


def test_unreachable_corner_is_identified_on_a_fixed_boundary():
    p = np.array([[0, 0, 0], [100, 0, 0], [110, 6, 0], [100, 10, 0]], float)
    _, report = propose(p, [[0, 1, 2, 3]], max_move_mm=6)
    assert report["status"] == "UNCHANGED"
    c = report["locked_corner"]
    assert c["vertices"] == [3, 0, 1] and c["face"] == 0
    assert c["ceiling"] == pytest.approx(1 / np.sqrt(101))
    assert c["at_mm"] == [0, 0, 0]


def test_no_free_vertices_or_no_improvement_returns_copy():
    p, q = grid()
    for locks in (range(len(p)), ()):
        trial, r = propose(p, q, max_move_mm=20, fixed=locks)
        assert r["status"] == "UNCHANGED" and not np.shares_memory(p, trial)
        np.testing.assert_array_equal(trial, p)
    p, q = grid(2, 2)
    _, r = propose(p, q, max_move_mm=2)
    assert r["before"]["swing_rms"] is None and r["before"]["jump95"] is None
    json.dumps(r, allow_nan=False)


def test_five_way_pole_needs_no_rectangular_grid():
    i = np.arange(10)
    radius = np.where(i % 2, 58, 40)
    angle = i * np.pi / 5
    rim = np.column_stack((radius * np.cos(angle), radius * np.sin(angle), i * 0))
    p = np.vstack(([8, 1, 6], rim))
    q = [[0, j + 1, j + 2, (j + 2) % 10 + 1] for j in range(0, 10, 2)]
    trial, r = propose(p, q, max_move_mm=10)
    assert r["free"] == 1 and r["after"]["minimum"] > r["before"]["minimum"]
    np.testing.assert_array_equal(trial[1:], rim)


def test_reject_lost_crown_even_if_normals_look_smoother():
    p, q = grid(5, 5)
    p[:, 2] = 30 * np.prod(1 - (p[:, :2] / 80 - 1)**2, axis=1)
    trial, r = propose(p, q, max_move_mm=30)
    assert r["status"] == "REJECTED" and "crown" in r["reason"]
    assert r["trial_crown_ratio"] < .9
    assert r["attempted"]["swing_rms"] < r["before"]["swing_rms"]
    assert r["after"] == r["before"] and r["max_move_mm"] == 0
    np.testing.assert_array_equal(trial, p)


def test_folded_back_strip_with_right_angles_is_unsafe():
    p, q = grid(3, 3)
    p[:, 2] = 0
    p[6:] = p[:3]
    with pytest.raises(ValueError, match="hinge"):
        propose(p, q, max_move_mm=4)


def test_invalid_winding_split_fan_fold_and_bad_indices():
    p, q = grid(3, 3)
    for bad in (q[:, :3], q.astype(float), q - 1, q + 1, q[[0, 3]], np.vstack([q, q[0]]),
                np.vstack([q[0, ::-1], q[1:]]), q[:, [0, 1, 1, 2]]):
        with pytest.raises(ValueError):
            propose(p, bad, max_move_mm=5)
    for options in (dict(fixed=[-1]), dict(fixed=[True]), dict(fixed=[.5]), dict(sharp=[[0, 4]])):
        with pytest.raises(ValueError):
            propose(p, q, max_move_mm=5, **options)
    for cap in (0, -1, np.nan, np.inf, True):
        with pytest.raises(ValueError):
            propose(p, q, max_move_mm=cap)
    p[4] = p[0]
    with pytest.raises(ValueError, match="FOLDED_QUAD"):
        propose(p, q, max_move_mm=5)


def test_analytic_gradient_including_motion_cap(monkeypatch):
    original = panel_flow.minimize

    def checked(fun, start, **kwargs):
        rng = np.random.default_rng(12)
        x, direction = rng.normal(size=(2, len(start)))
        h = 1e-5
        slope = (fun(x + h * direction)[0] - fun(x - h * direction)[0]) / (2*h)
        assert fun(x)[1] @ direction == pytest.approx(slope, rel=1e-6, abs=1e-7)
        return original(fun, start, **kwargs)

    monkeypatch.setattr(panel_flow, "minimize", checked)
    p, q = grid(5, 5)
    p[12] += [25, 5, 8]
    propose(p, q, max_move_mm=2)
