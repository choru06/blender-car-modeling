"""Analytic screen samples for the in-memory guide maps."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
from preview_raster import visible
from review_maps import deltas, raster, seams
from shape_view import Camera, preview


def mesh(points, triangles, parts):
    return dict(
        points=np.asarray(points, float), tri=np.asarray(triangles, np.int32),
        part=np.asarray(parts, np.int32), materials=["glass", "paint"],
    )


def test_optional_buffer_keeps_ties_filter_and_empty_pixels():
    xy = np.tile([[0., 0.], [4., 0.], [0., 4.]], (2, 1))
    z = np.array([0., 4., 0., 2., 2., 2.])
    tri = np.arange(6).reshape(2, 3)
    ids, depth = visible(xy, z, tri, (5, 5), return_depth=True)
    np.testing.assert_array_equal(ids, visible(xy, z, tri, (5, 5)))
    assert ids[1].tolist() == [1, 1, 1, 0, -1]
    assert depth[1].tolist() == [2, 2, 2, 3, -np.inf]
    side = np.repeat([1, -1], 3)
    filtered, depth = visible(xy, z, tri, (5, 5), side, return_depth=True)
    assert filtered[1, 1] == 0 and depth[1, 1] == 1


def test_downscaled_ortho_occupancy_and_clay_match_preview():
    cam = Camera(dict(ortho="top", origin=[0, 0], size=[64, 40], px_per_m=1000), dict(length=100))
    # At half resolution, centres in source pixels are 0.5, 2.5, 4.5, ...
    quad = [(4.25, -2.25), (4.25, -12.25), (16.25, -12.25), (16.25, -2.25)]
    model = mesh(
        [(x, y, z) for z in (7, 3) for x, y in quad],
        [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], [1, 1, 0, 0],
    )
    frame = raster(model, cam, 32)
    clay, ids = preview(model, cam, 32)
    mask = np.zeros((20, 32), bool)
    mask[1:6, 2:8] = True
    assert frame["mask"].dtype == bool and frame["part"].dtype == np.int32
    assert frame["depth"].dtype == np.float32
    assert frame["clay"].dtype == frame["normal"].dtype == np.uint8
    np.testing.assert_array_equal(frame["mask"], mask)
    np.testing.assert_array_equal(frame["mask"], ids >= 0)
    np.testing.assert_array_equal(frame["clay"], clay)
    np.testing.assert_array_equal(frame["part"], np.where(mask, 1, -1))
    assert (frame["depth"][mask] == 7).all() and np.isnan(frame["depth"][~mask]).all()
    assert (frame["normal"][mask] == [255, 128, 128]).all()
    assert not frame["normal"][~mask].any()


def test_side_camera_linear_depth_and_winding_in_camera_axes():
    cam = Camera(dict(ortho="side", origin=[2, 16], size=[20, 20], px_per_m=1000), dict(length=100))
    # World normal (3, -12, 4) / 13 becomes (right, up, toward) = (3, 4, 12) / 13.
    model = mesh([[0, 0, 0], [12, 3, 0], [0, 4, 12]], [[0, 1, 2]], [0])
    frame = raster(model, cam, 20)
    assert frame["depth"][13, 6] == pytest.approx(-2)
    assert frame["normal"][13, 6].tolist() == [245, 167, 157]
    back = raster(dict(model, tri=model["tri"][:, ::-1]), cam, 20)
    assert back["normal"][13, 6].tolist() == [10, 88, 98]


def test_rolled_perspective_resolves_crossing_faces_in_reciprocal_space():
    pose = [[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    lens = dict(width=24, height=20, matrix_world=pose, principal=[2, 2], f_px=16)
    cam = Camera(dict(size=[24, 20], camera=lens), {})
    # Both triangles project to (2,2), (18,2), (2,18). The flat face is 1800 mm away.
    slope = [[0, 0, -1000], [0, 4000, -4000], [1000, 0, -1000]]
    flat = [[0, 0, -1800], [0, 1800, -1800], [1800, 0, -1800]]
    before = raster(mesh(slope, [[0, 2, 1]], [1]), cam, 24)
    model = mesh(slope + flat, [[0, 2, 1], [3, 5, 4]], [1, 0])
    after = raster(model, cam, 24)
    # At x=10, 1/d = 0.5/1000 + 0.5/4000. Linear interpolation would choose the wrong face.
    assert after["depth"][5, 10] == pytest.approx(-1600)
    assert after["normal"][5, 10].tolist() == [230, 128, 204]
    assert after["part"][5, 10] == 1 and after["part"][4, 14] == 0
    assert after["depth"][4, 14] == pytest.approx(-1800)
    assert np.isnan(after["depth"][19, 23])
    diff = deltas(before, after)
    assert diff["peak_xy"] == (18, 2) and diff["peak_mm"] == pytest.approx(2200)
    assert diff["heat"][2, 18].tolist() == [0, 0, 255]


def surface(depth):
    depth = np.asarray(depth, np.float32)
    return dict(mask=np.isfinite(depth), depth=depth)


def test_signed_heat_excludes_occupancy_and_preserves_unclipped_statistics():
    old = surface([[np.nan, 4, 4, 4], [np.nan, 4, 4, np.nan]])
    new = surface([[np.nan, 4, 10, 16], [99, np.nan, -26, np.nan]])
    diff = deltas(old, new)
    assert (diff["overlap"], diff["gained"], diff["lost"]) == (4, 1, 1)
    assert diff["peak_xy"] == (2, 1) and diff["peak_mm"] == 30
    assert diff["p95_mm"] == pytest.approx(27.3)
    assert diff["heat"].dtype == np.uint8
    assert diff["heat"].tolist() == [
        [[0, 0, 0], [32, 32, 32], [16, 16, 144], [0, 0, 255]],
        [[0, 191, 255], [255, 255, 0], [255, 0, 0], [0, 0, 0]],
    ]
    same = deltas(old, old)
    assert same["peak_xy"] == (1, 0) and same["peak_mm"] == same["p95_mm"] == 0


def test_disjoint_frames_have_no_depth_samples():
    old, new = surface([[1, np.nan]]), surface([[np.nan, -3]])
    diff = deltas(old, new)
    assert diff["overlap"] == 0 and diff["gained"] == diff["lost"] == 1
    assert diff["peak_xy"] is diff["peak_mm"] is diff["p95_mm"] is None
    assert diff["heat"].tolist() == [[[255, 255, 0], [0, 191, 255]]]
    with pytest.raises(ValueError, match="resolution"):
        deltas(old, surface([[1]]))


def test_sparse_changes_keep_global_peak_across_bands():
    # A thin strip crosses the 65,536-pixel processing boundary.
    cam = Camera(dict(ortho="top", origin=[0, 0], size=[257, 257], px_per_m=1000), dict(length=100))
    strip = [[2, -253, 4], [2, -256, 4], [12, -256, 4], [12, -253, 4]]
    before = raster(mesh(strip, [[0, 1, 2], [0, 2, 3]], [1, 1]), cam, 257)
    moved = before["depth"].copy()
    moved[253, 3] += 2
    moved[255, 7] -= 6
    moved[256, 4] += 6
    diff = deltas(before, surface(moved), limit_mm=6)
    assert diff["overlap"] == 44 and diff["peak_xy"] == (7, 255)
    assert diff["peak_mm"] == 6 and diff["p95_mm"] == pytest.approx(1.7)
    assert diff["heat"][255, 7].tolist() == [255, 0, 0]
    assert (before["part"][before["mask"]] == 1).all()


def test_seams_keep_strongest_step_and_only_bracketed_distinct_part_slots():
    part = np.array([[-1, 0, 0, 1, 2, 2, -1, -1, 3, -1, 3, -1]], np.int32)
    z = np.array([[np.nan, 90, 2, 2, -50, -50, np.nan, np.nan, 9, np.nan, 9, np.nan]], np.float32)
    image = seams(dict(part=part, depth=z))
    grey = [32, 32, 32]
    assert image.dtype == np.uint8
    assert image[0].tolist() == [
        grey, grey, [0, 255, 255], [0, 0, 255], [0, 0, 255], grey,
        [255, 255, 0], [255, 255, 0], grey, grey, grey, grey,
    ]
    np.testing.assert_array_equal(seams(dict(part=part.T, depth=z.T)), image.transpose(1, 0, 2))


def test_seams_combine_both_axes_and_scale_by_limit():
    part = np.array([[0, 1], [2, 1]], np.int32)
    depth = np.array([[0, 5], [-10, -10]], np.float32)
    image = seams(dict(part=part, depth=depth), limit_mm=10)
    assert image.tolist() == [
        [[0, 0, 255], [0, 128, 255]],
        [[0, 0, 255], [0, 255, 255]],
    ]


def test_slots_use_original_width_in_both_directions_and_leave_ground_clear():
    part = np.full((10, 399), -1, np.int32)
    # Three pixels qualify, four pixels and the wide opening between wheels do not.
    part[1, [0, 4, 9, 340]] = [0, 1, 2, 3]
    part[[0, 4, 9], 398] = [0, 1, 2]
    depth = np.where(part < 0, np.nan, 0).astype(np.float32)
    image = seams(dict(part=part, depth=depth))
    expected = np.full(image.shape, 32, np.uint8)
    expected[1, 1:4] = expected[1:4, 398] = (255, 255, 0)
    np.testing.assert_array_equal(image, expected)
    # A portrait raster with the same runs has a two-pixel cap.
    assert (seams(dict(part=part.T, depth=depth.T)) == 32).all()


@pytest.mark.parametrize("limit", [0, -1, np.nan, np.inf])
def test_invalid_depth_limits(limit):
    frame = dict(surface([[0]]), part=np.array([[0]], np.int32))
    with pytest.raises(ValueError, match="limit"):
        deltas(frame, frame, limit)
    with pytest.raises(ValueError, match="limit"):
        seams(frame, limit)
