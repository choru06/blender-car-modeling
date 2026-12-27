"""Synthetic, native-resolution silhouette guides and preview-space measurements."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
from review_masks import compare, reference


SIZE = (60, 40)
BOX = [8, 5, 52, 35]
POLYGON = [[15, 10], [44, 10], [44, 29], [15, 29]]


def photo():
    image = np.full((40, 60, 3), (12, 24, 50), np.uint8)
    image[10:30, 15:45] = (205, 90, 80)
    return image


def test_manual_mask_resolves_relative_to_base_and_preserves_unknown(tmp_path):
    assert reference(None, None, SIZE, 60, tmp_path) == (None, None, None)
    pixels = np.array([[0, 127, 128, 255], [255, 0, 0, 127]], np.uint8)
    path = tmp_path / "mask.png"
    Image.fromarray(pixels).save(path)
    before = path.read_bytes()
    mask, valid, method = reference("mask.png", None, (4, 2), 8, tmp_path)
    enlarged = pixels.repeat(2, 0).repeat(2, 1)
    assert method == "mask" and mask.dtype == valid.dtype == bool
    np.testing.assert_array_equal(mask, enlarged == 255)
    np.testing.assert_array_equal(valid, (enlarged == 0) | (enlarged == 255))
    assert path.read_bytes() == before


def test_manual_rejects_colour_bad_native_values_and_blank_inputs(tmp_path):
    path = tmp_path / "mask.png"
    for mode in ("RGB", "RGBA", "LA", "P"):
        Image.new(mode, SIZE).save(path)
        with pytest.raises(ValueError, match="single-channel"):
            reference(path.name, None, SIZE, 60, tmp_path)
    for value in (0, 127, 128, 255):
        Image.new("L", SIZE, value).save(path)
        with pytest.raises(ValueError, match="blank"):
            reference(path.name, None, SIZE, 60, tmp_path)
    pixels = np.zeros((40, 60), np.uint8)
    pixels[5:25] = 255
    pixels[0, 0] = 1  # Reject even when this pixel could disappear at the requested width.
    Image.fromarray(pixels).save(path)
    with pytest.raises(ValueError, match="values"):
        reference(path.name, None, SIZE, 17, tmp_path)
    with pytest.raises(ValueError, match="size"):
        reference(path.name, None, (30, 20), 30, tmp_path)
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="read"):
        reference(path.name, None, SIZE, 60, tmp_path)


def test_polygon_and_overlapping_ignores_match_native_mask(tmp_path):
    spec = dict(polygon=POLYGON, ignore=[
        [[0, 0], [20, 0], [20, 20], [0, 20]],
        [[18, 12], [36, 12], [36, 26], [18, 26]],
    ])
    pixels = np.zeros((40, 60), np.uint8)
    pixels[10:30, 15:45] = 255
    pixels[:21, :21] = pixels[12:27, 18:37] = 127
    Image.fromarray(pixels).save(tmp_path / "car.png")
    for width in (60, 41, 103):
        car, valid, method = reference(spec, None, SIZE, width, tmp_path)
        assert method == "polygon" and car.shape == valid.shape == (round(40 * (width / 60)), width)
        assert not car[~valid].any()
        expected = reference("car.png", None, SIZE, width, tmp_path)
        np.testing.assert_array_equal(car, expected[0])
        np.testing.assert_array_equal(valid, expected[1])
    assert not reference(spec, None, SIZE, 60, tmp_path)[1][15, 19]


@pytest.mark.parametrize("spec", [
    "", "  ", {}, [], {"polygon": POLYGON, "box": BOX}, {"polygon": POLYGON, "typo": []},
    {"polygon": []}, {"polygon": [[0, 0], [1, 1], [2, 2]]},
    {"polygon": [[-0.01, 0], *POLYGON]}, {"polygon": [[60, 1], *POLYGON]},
    {"polygon": [[np.nan, 2], *POLYGON]}, {"polygon": [[True, 2], *POLYGON]},
    {"polygon": POLYGON, "ignore": POLYGON}, {"polygon": POLYGON, "ignore": [POLYGON]},
    {"box": [5, 4, 5, 10]}, {"box": [0, 0, 61, 40]}, {"box": [0, 0, 60, 40]},
    {"box": [1, 1, 3, 3]}, {"box": [2, 1, np.inf, 20]}, {"box": BOX, "ignore": []},
    {"box": BOX, "keep": [[7, 20]]}, {"box": BOX, "drop": [[1, 40]]},
    {"box": BOX, "keep": [[15, 20]], "drop": [[15.1, 20]]},
    {"box": BOX, "drop": [[np.nan, 1]]}, {"box": BOX, "keep": [5, 6]},
])
def test_rejects_ambiguous_and_out_of_bounds_inputs(spec, tmp_path):
    with pytest.raises(ValueError):
        reference(spec, photo(), SIZE, 60, tmp_path)


def test_limits_and_photo_contract(tmp_path):
    for size, width in [((0, 1), 1), (SIZE, True), (SIZE, np.inf), (SIZE, 100000), ((30000, 30000), 60)]:
        with pytest.raises(ValueError):
            reference(dict(polygon=POLYGON), None, size, width, tmp_path)
    for invalid in (None, photo()[:, :, 0], photo()[:20], photo().astype(float), np.zeros_like(photo())):
        with pytest.raises(ValueError):
            reference(dict(box=BOX), invalid, SIZE, 60, tmp_path)


@pytest.mark.parametrize("size,work", [
    ((3825, 2869), (900, 675)), ((2928, 1533), (900, 471)), ((2869, 3825), (675, 900)),
])
def test_camera_size_grabcut_maps_pixel_centres_without_large_assets(size, work, monkeypatch, tmp_path):
    w, h = size
    source = np.broadcast_to(np.uint8(0), (h, w, 3))
    spec = dict(box=[101, 79, w - 111, h - 99], keep=[[101, 79], [w - 112, h - 100]],
                drop=[[w // 2, h // 2], [w - 1, h - 1]])
    resize = cv.resize
    calls = []

    def resize_stub(image, target, interpolation):
        if image is source:
            assert target == work and interpolation == cv.INTER_AREA
            return resize(photo(), work, interpolation=cv.INTER_NEAREST)
        assert image.shape == work[::-1] and interpolation == cv.INTER_NEAREST_EXACT
        return resize(image, target, interpolation=interpolation)

    def inspect(image, labels, rect, bg, fg, iterations, mode):
        assert image.shape == (*work[::-1], 3)
        assert mode == cv.GC_INIT_WITH_MASK and rect is None
        (x0, y0), (x1, y1), (x, y) = np.floor(
            (np.array([*spec["keep"], spec["drop"][0]]) + 0.5) * work / np.array(size)
        ).astype(int)
        assert labels[y0, x0] == labels[y1, x1] == cv.GC_FGD
        assert labels[y, x] == cv.GC_BGD and labels[y, x - 1] == cv.GC_PR_FGD
        assert np.count_nonzero(labels) == (x1 - x0 + 1) * (y1 - y0 + 1) - 1
        calls.append(image.shape)

    monkeypatch.setattr(cv, "resize", resize_stub)
    monkeypatch.setattr(cv, "grabCut", inspect)
    mask, valid, method = reference(spec, source, size, 450, tmp_path)
    assert calls == [(*work[::-1], 3)]
    assert method == "grabcut" and mask.shape == (round(h * (450 / w)), 450)
    assert valid.all() and mask.any() and not mask.all()


@pytest.mark.parametrize("seeds,message", [
    (dict(keep=[[201, 100], [202, 100]]), "collapse"),
    (dict(drop=[[201, 100], [202, 100]]), "collapse"),
    (dict(keep=[[201, 100]], drop=[[202, 100]]), "conflict"),
    (dict(keep=[[200, 100]]), "inside"),
    (dict(drop=[[3825, 100]]), "native"),
    (dict(drop=[[np.inf, 100]]), "finite"),
])
def test_grabcut_rejects_invalid_or_collapsed_seeds_before_resize(seeds, message, monkeypatch, tmp_path):
    source = np.broadcast_to(np.uint8(0), (2869, 3825, 3))
    monkeypatch.setattr(cv, "resize", lambda *a, **kw: pytest.fail("unexpected resize"))
    with pytest.raises(ValueError, match=message):
        reference(dict(box=[201, 60, 3000, 2000], **seeds), source, (3825, 2869), 450, tmp_path)


def test_real_grabcut_resizes_labels_back_to_requested_native_width(tmp_path):
    image = np.zeros((96, 1000, 3), np.uint8)
    image[20:76, 210:790] = (4, 134, 198)
    spec = dict(box=[180, 10, 830, 83], keep=[[300, 30]], drop=[[195, 12]])
    mask, valid, method = reference(spec, image, (1000, 96), 1000, tmp_path)
    assert mask.shape == image.shape[:2] and valid.all() and method == "grabcut"
    assert mask[24:72, 220:780].all() and not mask[:, :205].any()


def test_grabcut_never_enlarges_small_inputs_and_preserves_callers_rng(monkeypatch, tmp_path):
    image = photo()
    before = image.copy()
    calls = []
    original = cv.grabCut

    def record(source, *args):
        calls.append(source.shape)
        return original(source, *args)

    def run():
        cv.setRNGSeed(247)
        expected = cv.randu(np.empty(32, np.float32), 0, 1)
        cv.setRNGSeed(247)
        mask, valid, method = reference(dict(box=BOX), image, SIZE, 30, tmp_path)
        np.testing.assert_array_equal(cv.randu(np.empty_like(expected), 0, 1), expected)
        assert method == "grabcut" and valid.all()
        assert mask.shape == (20, 30) and mask[10, 15] and not mask[2, 2]
        again = reference(dict(box=BOX), image, SIZE, 30, tmp_path)
        np.testing.assert_array_equal(mask, again[0])
        seeded, _, _ = reference(dict(box=BOX, keep=[[10, 8]], drop=[[30, 20]]), image, SIZE, 60, tmp_path)
        assert seeded[8, 10] and not seeded[20, 30]

    monkeypatch.setattr(cv, "grabCut", record)
    with ThreadPoolExecutor(max_workers=1) as worker:
        worker.submit(run).result()
    assert calls == [image.shape] * 3
    np.testing.assert_array_equal(image, before)
    assert not list(tmp_path.iterdir())


def test_compare_colours_counts_and_symmetric_boundary_distance():
    car = np.zeros((40, 100), bool)
    car[10:30, 20:60] = True
    model = np.roll(car, 3, axis=1)
    valid = np.ones_like(car)
    valid[0:3] = False
    model[1] = True
    before = model.copy()
    result = compare(car, valid, model)
    assert result["extra"] == result["missing"] == 60
    assert result["iou"] == pytest.approx(37 / 43)
    assert result["p95_per_1000"] == pytest.approx(30)
    x, y = result["peak_xy"]
    assert valid[y, x] and model[y, x] != car[y, x] and x in (20, 62)
    heat, guide = result["heat"], result["reference"]
    assert guide.shape == heat.shape == (40, 100, 3) and guide.dtype == heat.dtype == np.uint8
    assert (guide[~valid] == 128).all() and (heat[~valid] == 128).all()
    assert (guide[car] == 255).all() and (guide[valid & ~car] == 0).all()
    assert tuple(heat[15, 62]) == (0, 160, 255) and tuple(heat[15, 20]) == (255, 210, 0)
    assert np.ptp(heat[15, 30]) == 0 and heat[15, 30, 0] > heat[5, 5, 0]
    np.testing.assert_array_equal(before, model)
    reverse = compare(model, valid, car)
    assert reverse["p95_per_1000"] == result["p95_per_1000"]


def test_unknown_pixels_do_not_create_edges_or_crop_targets():
    car = np.zeros((30, 50), bool)
    car[4:26, 5:45] = True
    valid = np.ones_like(car)
    valid[10:20, 10:40] = False
    result = compare(car, valid, car ^ ~valid)
    assert result["iou"] == 1 and result["p95_per_1000"] == 0 and result["peak_xy"] is None
    assert result["extra"] == result["missing"] == 0
    hidden = compare(car, car, car)
    assert hidden["p95_per_1000"] is None and hidden["peak_xy"] is None
    empty = compare(car, valid, np.zeros_like(car))
    assert empty["iou"] == 0 and empty["p95_per_1000"] is None
    x, y = empty["peak_xy"]
    assert valid[y, x] and car[y, x]


def test_boundary_distance_includes_one_sided_island_in_both_orders():
    car = np.zeros((40, 100), bool)
    car[5:36, 10:31] = True
    model = car.copy()
    model[10:30, 60] = True  # Every point lies 30 pixels from the car's right edge.
    valid = np.ones_like(car)
    for first, second in ((car, model), (model, car)):
        result = compare(first, valid, second)
        assert result["p95_per_1000"] == pytest.approx(300)
        assert result["peak_xy"][0] == 60


def test_peak_targets_distant_extra_and_compare_rejects_invalid_arrays():
    car = np.zeros((24, 60), bool)
    car[3:21, 8:21] = True
    valid = np.ones_like(car)
    model = car.copy()
    model[12, 55] = True
    assert compare(car, valid, model)["peak_xy"] == [55, 12]
    for invalid in (car[:, :-1], car.astype(float), car[..., None], None):
        with pytest.raises(ValueError):
            compare(car, valid, invalid)
    with pytest.raises(ValueError):
        compare(car, ~valid, model)


def test_hidden_counterpart_does_not_match_the_far_end_of_a_panel():
    car = np.zeros((90, 240), bool)
    car[10:61, 12:228] = True
    model = car.copy()
    model[57:61, 40:200] = False
    valid = np.ones_like(car)
    # The true lower edge is hidden. A blind nearest-neighbour query here
    # would walk across the car or to the opposite end of the hidden band.
    valid[59:70, 35:205] = False
    for ref, mesh in ((car, model), (model, car)):
        r = compare(ref, valid, mesh)
        assert r["p95_per_1000"] == 0
        assert r["boundary_unknown"] >= 150 and r["boundary_used"] > 0
        assert r["extra"] + r["missing"] > 0  # Preserve the actual pixel disagreement.
        assert r["peak_per_1000"] is None


def test_unknown_farther_than_correspondence_preserves_measurable_error():
    car = np.zeros((100, 100), bool)
    car[10:76, 10:81] = True
    model = car.copy()
    model[73:76, 10:81] = False
    valid = np.ones_like(car)
    valid[85:] = False
    out = compare(car, valid, model)
    assert out["boundary_unknown"] == 0
    assert out["p95_per_1000"] == pytest.approx(30)
    assert out["peak_per_1000"] == pytest.approx(30)


def test_unseen_edges_at_the_frame_do_not_turn_one_pixel_into_a_distant_match():
    car = np.zeros((200, 320), bool)
    car[25:175, :200] = True
    trimmed = car.copy()
    trimmed[:, 0] = False
    for a, b in ((car, trimmed), (trimmed, car)):
        for k in range(4):
            result = compare(np.rot90(a, k), np.ones_like(np.rot90(b, k)), np.rot90(b, k))
            assert result["p95_per_1000"] == 0.0
            assert result["boundary_unknown"] >= 146
            assert result["extra"] + result["missing"] == 150
            assert result["iou"] == pytest.approx(.995)
