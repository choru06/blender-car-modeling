"""Photo mounts on an existing open sheet. No image, Blender or optional packages."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
from photo_guides import Guides


def guides(width=None, tilted=False):
    m = np.eye(4)
    m[2, 3] = 5
    if tilted:
        m[:3, :3] = [[0.8, 0, 0.6], [0, 1, 0], [-0.6, 0, 0.8]]
        m[:3, 3] = [3.1, -0.4, 4.2]
    cam = dict(width=1600, height=1200, f_px=1000, matrix_world=m.tolist())
    if tilted:
        cam["principal"] = [751.2, 603.7]
    return Guides({"A": cam}, width=width)


X, Y = np.meshgrid([-620, -140, 180, 770], [-310, 35, 280])
SHEET = np.stack([X, Y, X * Y / 1300 + 0.16 * X - 0.24 * Y], axis=2)
CENTRE = [[800, 600]]


@pytest.mark.parametrize("flip", [False, True])
def test_warped_cells_both_windings_and_index_space(flip):
    g = guides(tilted=True)
    uv = np.array([[0.84, 0.29], [0.21, 0.75], [0.43, 0.04], [1, 1], [0, 0]])
    x = np.interp(uv[:, 0] * 3, np.arange(4), X[0])
    y = np.interp(uv[:, 1] * 2, np.arange(3), Y[:, 0])
    expected = np.c_[x, y, x * y / 1300 + 0.16 * x - 0.24 * y]
    sheet = SHEET[:, ::-1] if flip else SHEET
    before = sheet.copy()
    picks = g.pick("A", g.pixel("A", expected), sheet)
    if flip:
        uv[:, 0] = 1 - uv[:, 0]
    np.testing.assert_allclose([p for p, _ in picks], expected, atol=1e-8)
    np.testing.assert_allclose([d["uv"] for _, d in picks], uv, atol=1e-10)
    np.testing.assert_array_equal(sheet, before)


def test_display_frame_and_uncertainty_at_an_oblique_point():
    g = guides(tilted=True)
    point = [260, -165, 260 * -165 / 1300 + 0.16 * 260 + 0.24 * 165]
    pixel = g.pixel("A", point)
    scale = 817 / 1600
    xyz, info = guides(817, True).pick("A", [(pixel + 0.5) * scale - 0.5], SHEET, noise_px=scale)[0]
    np.testing.assert_allclose(xyz, point, atol=1e-8)
    h = 1e-4
    plus, minus = (g.pick("A", pixel + sign * np.eye(2) * h, SHEET) for sign in (1, -1))
    derivative = [(a[0] - b[0]) / (2 * h) for a, b in zip(plus, minus)]
    assert info["sigma_mm"] == pytest.approx(np.linalg.norm(derivative, ord=2), rel=1e-6)
    assert 0.1 < info["incidence"] < 1
    assert g.pick("A", [pixel], SHEET, noise_px=2)[0][1]["sigma_mm"] == pytest.approx(2 * info["sigma_mm"])


def test_shared_edges_and_vertices_retain_worst_tangent():
    x, y = np.meshgrid([-500, 0, 400], [-100, 0, 300])
    sheet = np.stack([x, y, 2 * np.maximum(x, 0)], axis=2)
    g = guides()
    points = [[0, 0, 0], [0, 150, 0], [-250, 0, 0]]
    for patch in (sheet, sheet[:, ::-1]):
        picks = g.pick("A", g.pixel("A", points), patch)
        np.testing.assert_allclose([p for p, _ in picks], points, atol=1e-8)
        assert picks[0][1]["uv"] == pytest.approx([0.5, 0.5])
        assert picks[0][1]["sigma_mm"] == pytest.approx(5 * np.sqrt(5))
        assert picks[0][1]["incidence"] == pytest.approx(1 / np.sqrt(5))
        assert picks[2][1]["sigma_mm"] == pytest.approx(5)


def test_missing_samples_stay_in_order_and_outside_clicks_are_not_snapped():
    g = guides()
    sheet = SHEET * [1, 1, 0]
    miss, edge, outside = g.pick("A", [[800, 710], [954, 600], [954.001, 600]], sheet)
    np.testing.assert_allclose(edge[0], [770, 0, 0], atol=1e-8)
    for point, info in (miss, outside):
        assert point is None and "Miss" in info["warning"]
        assert info["uv"] is info["sigma_mm"] is info["incidence"] is None


def test_inside_screen_box_but_just_outside_slanted_edge():
    g = guides()
    u, v = np.meshgrid([0, 1], [0, 1])
    sheet = 1000 * np.stack([u + v, v, 0 * v], axis=2)
    outside, edge = g.pick("A", [[899.99999, 500], [900, 500]], sheet, noise_px=3)
    assert outside[0] is None and "Miss" in outside[1]["warning"]
    assert edge[1]["uv"] == pytest.approx([0, 0.5])


def test_forward_depth_even_when_a_cell_straddles_the_camera():
    g = guides()
    x, y = np.meshgrid([-1000, 1000], [-400, 400])
    sheet = np.stack([x, y, 4000 + 2 * x], axis=2)
    front, behind = g.pick("A", [[800, 600], [-700, 600]], sheet)
    np.testing.assert_allclose(front[0], [0, 0, 4000], atol=1e-8)
    assert behind[0] is None and behind[1]["warning"]
    p, info = g.pick("A", CENTRE, sheet + [0, 0, 4000])[0]
    assert p is None and "behind" in info["warning"]


@pytest.mark.parametrize("separation", [0, 1])
def test_distinct_addresses_and_reversing_shared_edge_are_ambiguous(separation):
    x, y = np.meshgrid([-500, 0, 500], [-300, 300])
    sheet = np.stack([abs(x), y, separation * x], axis=2)
    overlap, fold = guides().pick("A", [[850, 600], [800, 600]], sheet)
    for point, info in (overlap, fold):
        assert point is None and "Ambiguous" in info["warning"]


def test_two_roots_inside_one_warped_cell():
    # The centre ray meets (u,v) = (.2,.8) and (.8,.2) at different depths.
    u, v = np.meshgrid([0, 1], [0, 1])
    sheet = 1000 * np.stack([u + v - 1, u * v - 0.16, u - v], axis=2)
    point, info = guides().pick("A", CENTRE, sheet)[0]
    assert point is None and "Ambiguous" in info["warning"]


def test_single_root_on_a_folded_cell_is_still_unsafe():
    u, v = np.meshgrid([0, 1], [0, 1])
    sheet = 1000 * np.stack([u * (1 - 2 * v), v, 0 * v], axis=2)
    point, info = guides().pick("A", [[850, 550]], sheet)[0]
    assert point is None and "fold" in info["warning"]


def test_degenerate_grazing_and_high_noise():
    g = guides()
    x, y = np.meshgrid([-500, 500], [-300, 300])
    for sheet in (np.zeros((2, 2, 3)), np.stack([0 * x, y, x], axis=2)):
        p, info = g.pick("A", CENTRE, sheet)[0]
        assert p is None and "degenerate" in info["warning"]
    p, info = g.pick("A", CENTRE, np.stack([0.05 * x, y, x], axis=2), noise_px=0.1)[0]
    assert p is None and "Grazing" in info["warning"] and info["incidence"] < 0.1
    p, info = g.pick("A", CENTRE, SHEET, noise_px=30)[0]
    assert p is None and "Unstable" in info["warning"] and info["sigma_mm"] > 100


def test_bad_pixel_grid_and_noise_inputs():
    g = guides()
    for clicks in ([], [800, 600], [[1, 2, 3]], [[1, np.nan]], [[1], [2, 3]]):
        with pytest.raises(ValueError):
            g.pick("A", clicks, SHEET)
    for sheet in (SHEET[0], SHEET[:1], SHEET[:, :1], SHEET[:, :, :2], SHEET + np.inf):
        with pytest.raises(ValueError):
            g.pick("A", CENTRE, sheet)
    for noise in (0, -1, True, np.inf, np.nan):
        with pytest.raises(ValueError):
            g.pick("A", CENTRE, SHEET, noise_px=noise)
