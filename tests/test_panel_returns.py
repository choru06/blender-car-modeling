"""Paired open lips and clearance on synthetic, independent mm controls."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"))
from car_tools import grid, stitch
from panel_returns import returns
from study_uv import charts


A = np.array([[0., 50, 0], [0., 50, 12], [0., 50, 50]])
B = A + [4, 0, 0]
OUT = [0, 1, 0]


def pair(a=A, b=B, out=OUT, **changes):
    args = dict(owners=("A", "B"), radius_mm=1., depth_mm=7., segments=4, min_clear_mm=1.)
    return returns(a, b, out, **{**args, **changes})


def test_quarter_circle_wall_and_exact_editable_borders():
    a, b = A.copy(), B.copy()
    first, second, report = pair(a, b)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["owners"] == ["A", "B"]
    assert report["width_mm"] == [4, 4] and report["gap_bound_mm"] == 4
    assert report["clear_mm"] == 2 and report["min_corner"] > .99
    for edge, rows, sign in ((A, first, 1), (B, second, -1)):
        assert rows.shape == (6, len(edge), 3)
        np.testing.assert_array_equal(rows[0], edge)
        offset = rows - edge
        radius = np.linalg.norm(offset[:-1] + OUT, axis=-1)
        np.testing.assert_allclose(radius, 1)
        assert (np.diff(sign * offset[:-1, :, 0], axis=0) > 0).all()
        assert (np.diff(offset[:, :, 1], axis=0) < 0).all()
        np.testing.assert_allclose(offset[-2], np.tile([sign, -1, 0], (len(edge), 1)))
        np.testing.assert_allclose(offset[-1], np.tile([sign, -7, 0], (len(edge), 1)))
    first[0, 0] = 0
    np.testing.assert_array_equal(a, A)
    np.testing.assert_array_equal(b, B)
    np.testing.assert_array_equal(second[0], B)


def test_winding_stitches_only_to_own_skin_and_accepts_charts():
    # Skew the exterior hint. It would flip one deep strip if used for both grid calls.
    a, b, report = pair(out=[.2, 1, 0], depth_mm=15)
    for i, (sheet, sign) in enumerate(((a, 1), (b, -1))):
        p, q = grid(sheet, report["out"][i])
        face = p[q]
        n = np.cross(face[:, 2] - face[:, 0], face[:, 3] - face[:, 1])
        assert (sign * n[:, 0] > 0).all() and (n[:2, 1] > 0).all()
        np.testing.assert_allclose(n[-2:, 1], 0)
        skin = grid([sheet[0] - [30 * sign, 0, 0], sheet[0]], OUT)
        joined = stitch([skin, (p, q)], [(0, [3, 4, 5], 1, [0, 1, 2])], tolerance_mm=0)
        assert len(joined[0]) == len(p) + 3
        for net in ((p, q), joined):
            assert charts(*net).shape == (*net[1].shape, 2)


def test_curved_tapered_pair_preserves_stations_under_rotation():
    t = np.linspace(-.45, .45, 11)
    a = np.column_stack((0 * t, 150 * np.cos(t), 150 * np.sin(t)))
    b = a.copy()
    b[:, 0] = np.linspace(3.6, 4.2, len(t))
    rows = pair(a, b, segments=6)
    assert rows[0].shape == (8, len(t), 3)
    # The centre moves .03 mm across each span of this taper.
    chord = 300 * np.sin(.045)
    expected = np.array([3.6, 4.2]) * chord / np.hypot(chord, .03)
    np.testing.assert_allclose(rows[2]["width_mm"], expected)
    assert 1.5 < rows[2]["clear_mm"] <= 1.6 + 1e-10
    rotation = np.linalg.qr(np.random.default_rng(5).normal(size=(3, 3)))[0]
    shift = [11, -300, 500]
    turned = pair(a @ rotation + shift, b @ rotation + shift, OUT @ rotation, segments=6)
    for side in (0, 1):
        np.testing.assert_allclose(turned[side], rows[side] @ rotation + shift, atol=1e-10)
    assert turned[2]["clear_mm"] == pytest.approx(rows[2]["clear_mm"])


def test_longitudinal_offset_is_not_free_width():
    # A raw point distance of sqrt(17) would incorrectly allow a 2.1 mm throat.
    b = B + [0, 0, 1]
    _, _, info = pair(b=b, min_clear_mm=2.)
    assert info["width_mm"] == [4, 4] and info["clear_mm"] == 2
    assert 14 < info["max_skew_deg"] < 15
    with pytest.raises(ValueError, match="clearance"):
        pair(b=b, min_clear_mm=2.1)


def test_wall_sweep_needs_more_than_station_clearance():
    b = B.copy()
    b[:, 1] += [-.5, .5, -.5]
    assert (np.linalg.norm(b - A, axis=1) > 4).all()
    with pytest.raises(ValueError, match="clearance at spans"):
        pair(b=b, depth_mm=9)
    # Same borders, shallow returns still have a separating plane.
    _, _, info = pair(b=b, depth_mm=2)
    assert 1 < info["clear_mm"] < 2
    assert len(info["spans"]) == 2


def test_depth_can_fold_one_side_even_with_a_wide_gap():
    a = np.array([[0., -.25, 0], [0., 0, 1], [0., -.25, 2]])
    pair(a, a + [4, 0, 0], depth_mm=2)
    with pytest.raises(ValueError, match="[Ff]old"):
        pair(a, a + [4, 0, 0])


def test_wall_edges_pinch_between_well_separated_stations():
    a = np.array([[-2., -.2, 0], [-2., .2, 12]])
    b = a * [-1, -1, 1]
    first, second, info = pair(a, b, depth_mm=2)
    separation = second[-1] - first[-1]
    assert np.linalg.norm(separation, axis=1).min() > 2.015
    assert info["clear_mm"] <= np.linalg.norm(separation.mean(0)) < 2.015
    with pytest.raises(ValueError, match="clearance at spans"):
        pair(a, b, depth_mm=2, min_clear_mm=2.015)


def test_trace_a_local_pinch_on_a_long_run():
    a = np.column_stack((np.zeros((130, 2)), np.arange(130.) * 8))
    b = a + [4, 0, 0]
    b[101, 0] = 3.35
    _, _, info = pair(a, b)
    assert info["clear_mm"] == pytest.approx(1.35)
    assert all(i in (100, 101) for i in info["spans"])
    with pytest.raises(ValueError, match="station 101"):
        pair(a, b, min_clear_mm=1.36)


@pytest.mark.parametrize("a,b", [
    (A, B[::-1]), (A[::-1], B[::-1]), (A, A), (A, B[:2]), (A[:1], B[:1]),
    (A, B[[0, 1, 0]]), (A[[0, 1, 1]], B), (A, B * np.nan), (A, B.astype(str)),
    (A, B + [0, 0, 10]), (A, A + OUT), (A, A + [0, 0, 4]),
    (A * [1, 1, .05], B * [1, 1, .05] + [0, 0, .8]),
    (A, B * [[1, 1, 1], [-1, 1, 1], [1, 1, 1]]),
])
def test_bad_or_unpaired_borders(a, b):
    with pytest.raises(ValueError):
        pair(a, b)


@pytest.mark.parametrize("params", [
    dict(radius_mm=2), dict(radius_mm=0), dict(radius_mm=True), dict(depth_mm=1),
    dict(depth_mm=np.nan), dict(depth_mm=np.inf), dict(depth_mm="7"), dict(min_clear_mm=[1]),
    dict(min_clear_mm=0), dict(min_clear_mm=2.01), dict(segments=2), dict(segments=33),
    dict(segments=4.), dict(owners="AB"), dict(owners=("Door", "door")), dict(owners=("", "B")),
    dict(out=[0, -1, 0]), dict(out=[0, 0, 0]), dict(out=[1, 0, 0]), dict(out=[0, 0, 1]),
    dict(out=[1, 1, 0]), dict(out=[0, 1]), dict(out=[0, np.inf, 0]),
])
def test_invalid_controls_and_axes(params):
    with pytest.raises(ValueError):
        pair(**params)
