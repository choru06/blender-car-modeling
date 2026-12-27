"""Two separated pinholes, analytic guide marks and signed artist modes in mm."""

from io import BytesIO

import numpy as np
import pytest

from test_rail_residual import RailResidual, camera, view


X = np.arange(-400., 401., 200.)
BASE = np.column_stack((X, X * 0, X * 0))


def guide(cx, y, x=X, **extra):
    # Looking down -Z at a plane one metre away, 1 native pixel per mm.
    marks = [[1000 + a - 1000 * cx, 600 - b] for a, b in zip(x, np.broadcast_to(y, len(x)))]
    return view("up", marks, camera=camera(cx), **extra)


def fit(a, b, **kw):
    return RailResidual(dict(views=dict(A=a, B=b)), "rail", **kw)


def mode(y=10., x=0., z=0.):
    return np.broadcast_to([x, y, z], BASE.shape).copy()


def refused(f, modes, reason):
    base = BASE.tolist()
    points, info = f.propose(base, modes)
    assert points is base and base == BASE.tolist()
    assert not info["accepted"] and reason in info["reason"]


def test_signed_local_shape_recovers_truth_without_touching_other_stations_or_held_marks():
    y = [0, -4, 0, 6, 0]
    views = dict(A=guide(-.25, y), B=guide(.25, y), C=dict(use="held", camera=camera(.1), features=None))
    f = RailResidual(dict(views=views), "rail")
    modes = np.zeros((2, *BASE.shape))
    modes[0, 1, 1] = modes[1, 3, 1] = 8
    base = BASE.copy()
    points, info = f.propose(base, modes)
    assert info["accepted"] and list(info["rms"]) == ["A", "B"]
    np.testing.assert_allclose(info["coefficients"], [-.5, .75])
    np.testing.assert_allclose(points, BASE + np.einsum("k,kij->ij", info["coefficients"], modes))
    np.testing.assert_allclose(points[:, 1], y)
    np.testing.assert_array_equal(points[::2], BASE[::2])
    np.testing.assert_array_equal(base, BASE)
    # A held camera cannot supply a second guide.
    refused(RailResidual(dict(views=views), "rail", ["A", "C"]), modes, "independent")


def test_overlap_is_fitted_jointly_and_disputed_direction_stays_fixed():
    modes = np.zeros((4, *BASE.shape))
    modes[:3, 1:4, 1] = 4 * (np.ones((3, 3)) + np.eye(3))
    modes[3, 0, 1] = 8
    a, b = [5, 3, 3, 3, 0], [-5, 3, 3, 3, 0]
    f = fit(guide(-.25, a), guide(.25, b))
    points, info = f.propose(BASE, modes)
    assert info["accepted"] and info["coefficients"][-1] == 0
    np.testing.assert_allclose(points[:, 1], [0, 3, 3, 3, 0])
    bounded, info = f.propose(BASE, modes, max_move_mm=2)
    assert info["accepted"] and info["peak_mm"] == pytest.approx(2)
    np.testing.assert_allclose(bounded[:, 1], [0, 2, 2, 2, 0])


def test_opposite_screen_shifts_can_support_the_same_depth_change():
    def depth_view(cy):
        # The target is 8 mm closer to both cameras, hence magnification 1000/992.
        g = guide(0., -1000 * cy / .992, X[1:-1])
        g["camera"]["matrix_world"][1][3] = cy
        return g

    f = fit(depth_view(-.25), depth_view(.25))
    points, info = f.propose(BASE, [mode(0, z=10)])
    assert info["accepted"]
    np.testing.assert_allclose(points[:, 2], 8., atol=.1)
    np.testing.assert_array_equal(points[:, :2], BASE[:, :2])


def test_denser_trace_gets_one_vote():
    a = guide(-.25, 3)
    b = guide(.25, 5, np.linspace(-400., 400., 81))
    points, info = fit(a, b).propose(BASE, [mode()])
    assert info["accepted"] and info["peak_mm"] == pytest.approx(4.)
    assert info["cross_rms"] == pytest.approx({"A": 1., "B": 1.})
    np.testing.assert_allclose(points[:, 1], 4.)


def test_two_visible_directions_can_be_indistinguishable_inside_each_guide():
    a, b = guide(-.25, 3, X[1:-1]), guide(.25, 3 - 250, X[1:-1])
    b["camera"]["matrix_world"][1][3] = .25
    refused(fit(a, b), [mode(), mode(z=10)], "Ambiguous")


def test_bound_artist_excursion_and_total_station_motion():
    f = fit(guide(-.25, -20), guide(.25, -20))
    for cap, expected in [(3, -3), (15, -8)]:
        points, info = f.propose(BASE, [mode(8)], max_move_mm=cap)
        assert info["accepted"]
        np.testing.assert_allclose(points[:, 1], expected)


@pytest.mark.parametrize("a,b", [
    (guide(-.25, 5), guide(-.25, 5)),
    (guide(-.25, 5, image="a.jpg"), guide(.25, 5, image="crop/../a.jpg")),
    (guide(-.25, 5, sha256="ab" * 32), guide(.25, 5, sha256="AB" * 32)),
])
def test_guide_alias_is_measurable_but_never_corroboration(a, b):
    f = fit(a, b)
    assert len(f(BASE)) == 10
    refused(f, [mode()], "independent")


def test_renamed_photo_cannot_supply_a_second_vote(monkeypatch):
    monkeypatch.setattr("pathlib.Path.is_file", lambda p: p.suffix == ".jpg")
    monkeypatch.setattr("pathlib.Path.open", lambda *args: BytesIO(b"same bytes"))
    refused(fit(guide(-.25, 5, image="a.jpg"), guide(.25, 5, image="b.jpg")), [mode()], "independent")


def test_weak_baseline_near_null_depth_and_nearly_collinear_controls():
    refused(fit(guide(-.001, 5), guide(.001, 5)), [mode()], "depth")
    f = fit(guide(-.25, 5, X[1:-1]), guide(.25, 5, X[1:-1]))
    refused(f, [mode(.001, z=10)], "Weak")
    second = mode()
    second[2, 1] += .01
    refused(f, [mode(), second], "ill-conditioned")


def test_finite_miss_penalty_cannot_hide_lost_scans_before_or_after_step():
    for left in [-401, -399]:
        x = [left, 0, 200]
        f = fit(guide(-.25, 5, x), guide(.25, 5, x), miss=.001)
        assert np.isfinite(f(BASE)).all()
        refused(f, [mode(x=10)], "Missing")


@pytest.mark.parametrize("a,b", [(5, -3), (3, 7)])
def test_cross_prediction_rejects_sign_conflict_and_incompatible_amplitudes(a, b):
    # Even the pooled 5 mm estimate improves both 3 and 7, but 7 predicts 3 poorly.
    refused(fit(guide(-.25, a), guide(.25, b)), [mode()], "independently")


def test_lower_rms_cannot_hide_a_worse_peak():
    y = [6, 6, 6, 6, -5]
    refused(fit(guide(-.25, y), guide(.25, y)), [mode()], "independently")


def test_improved_scores_cannot_move_a_sample_above_the_photo():
    base = BASE.copy()
    base[:, 1] = 600 - np.array([2, 10, 20, 30, 40])
    y = base[:, 1] + [0, 10, 10, 10, 10]
    f = fit(guide(-.25, y), guide(.25, y), miss=.001)
    # Both fits move 8 mm. The first hit goes from y=2 to -6, still a real intersection.
    np.testing.assert_allclose(f.by_view(base + mode(8))["A"], [-4, 1, 1, 1, 1])
    points, info = f.propose(base, [mode()])
    assert points is base and not info["accepted"] and "outside" in info["reason"]


@pytest.mark.parametrize("x", [1999, 2000])
def test_base_hits_use_the_native_width_for_horizontal_scans(x):
    base = np.column_stack((np.full_like(X, x - 1000), X, X * 0))

    def side(cy):
        cam = camera()
        cam["matrix_world"][1][3] = cy
        return view("right", [[1995, 600 - y + 1000 * cy] for y in X], camera=cam)

    f = fit(side(-.15), side(.15))
    np.testing.assert_allclose(f(base), (x - 1995) / 2)
    points, info = f.propose(base, [mode(0, x=-10)])
    if x == 2000:
        assert points is base and not info["accepted"] and "outside" in info["reason"]
    else:
        assert info["accepted"]
        np.testing.assert_allclose(points[:, 0], 995)


def test_unsampled_ends_may_extend_beyond_the_photo():
    base = BASE.copy()
    base[:, 1] = [700, 600, 500, 400, -800]
    y = base[1:-1, 1] - 5
    f = fit(guide(-.25, y, X[1:-1]), guide(.25, y, X[1:-1]))
    points, info = f.propose(base, [mode()])
    assert info["accepted"]
    np.testing.assert_allclose(points, base + mode(-5))


def test_only_the_other_guides_prediction_leaves_the_photo():
    base = BASE.copy()
    base[:, 1] = [592, 580, 570, 560, 550]
    a = guide(-.25, base[:, 1] + [0, 10, 9, 8, 3])
    b = guide(.25, base[:, 1] + 9 - 10)
    b["camera"]["principal"] = [1000, 610]
    # A's 6 mm and the 7.5 mm median fit in both photos. B's 9 mm misses A's top edge.
    points, info = fit(a, b).propose(base, [mode()])
    assert points is base and not info["accepted"] and "outside" in info["reason"]


@pytest.mark.parametrize("limit", [0, .25, .5, 4])
def test_only_new_per_mark_tolerance_violations_block_a_step(limit):
    y = [1, 10, 10, 10, 10]
    a = guide(-.25, y)
    a["features"]["rail"]["per_1000"] = limit
    f = fit(a, guide(.25, y))
    # The first error moves from +0.5 to -3.6 per 1000. Others start outside all four limits.
    if limit == .5:
        refused(f, [mode()], "per_1000")
    else:
        points, info = f.propose(BASE, [mode()])
        assert info["accepted"]
        np.testing.assert_allclose(points[:, 1], 8.2)


def test_cross_prediction_exceeds_one_marks_budget_while_median_is_safe():
    a = guide(-.25, [0, 10, 9, 8, 3])
    a["features"]["rail"]["per_1000"] = 4
    # Only B's 9 mm prediction crosses the 8 native pixel limit at A's first mark.
    refused(fit(a, guide(.25, 9)), [mode()], "per_1000")


def test_joint_cross_prediction_must_preserve_each_marks_budget():
    a = guide(-.25, [0, 10, 6, 10, 6])
    a["features"]["rail"]["per_1000"] = 4.75
    modes = np.zeros((2, *BASE.shape))
    modes[0, [0, 1, 2], 1] = modes[1, [0, 3, 4], 1] = 10
    # Each mode alone is safe. The joint fits move the shared mark by 8 and 10 mm.
    refused(fit(a, guide(.25, [0, 10, 10, 10, 10])), modes, "per_1000")


def test_median_can_cross_a_budget_even_when_every_joint_prediction_is_safe():
    modes = np.zeros((3, *BASE.shape))
    modes[:, 0, 1] = 1
    modes[:, 1:4, 1] = 10 * np.eye(3)
    # The three joint fits permute (3, 5, 5) mm. Each moves mark 0 by 1.3 px,
    # but their componentwise median (5, 5, 5) moves it by 1.5 px.
    views = {k: guide(cx, [0, *np.roll([3.13, 5.13, 5.13], i), 0])
             for i, (k, cx) in enumerate(zip("ABC", [-.25, 0, .25]))}
    points, info = RailResidual(dict(views=views), "rail").propose(BASE, modes)
    assert info["accepted"] and points[0, 1] == pytest.approx(1.5)
    views["C"]["features"]["rail"]["per_1000"] = .7
    refused(RailResidual(dict(views=views), "rail"), modes, "per_1000")
