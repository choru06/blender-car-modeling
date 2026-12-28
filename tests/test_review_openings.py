"""Open sky through a wheel tub can dominate distance while barely changing silhouette area."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
from mesh_study import Study
from quality import write
from review_openings import locate


def test_frame_paths_ignore_diagonals_and_cropped_outside():
    parts = np.zeros((40, 50), np.int32)
    parts[0:16, 5] = -1
    parts[16, 6] = -1
    parts[-1, -1] = parts[-2, -2] = -1
    parts[21, -2:] = -1
    result, holes = locate(parts, ["panel"], np.ones(2))
    assert result == {"size": [50, 40], "pixels": 0, "clusters": 0, "largest": []}
    assert not holes.any()


def test_broken_line_preserves_missing_rays_and_names_visible_neighbors():
    p = np.zeros((52, 51), np.int32)
    p[:, 20:] = 1
    p[:4, :] = 2
    p[6:23:2, 20] = -1
    p[25:27, 30:32] = -1
    p[42, 13] = -1
    original = p.copy()
    scale = np.array([0.7, 0.69])
    summary, mask = locate(p, ["left", "right", "other"], scale, limit=1)
    assert np.array_equal(p, original)
    assert np.array_equal(mask != 0, original < 0)
    assert summary["pixels"] == 14 and summary["clusters"] == 3
    (cluster,) = summary["largest"]
    assert cluster["pixels"] == 9 and cluster["box"] == [20, 6, 1, 17]
    assert set(cluster["parts"]) == {"left", "right"}
    assert mask[tuple(cluster["xy"][::-1])]
    assert np.allclose((np.array(cluster["native_xy"]) + 0.5) * scale - 0.5, cluster["xy"], atol=0.0001)
    json.dumps(summary, allow_nan=False)


def test_crescent_label_is_inside_empty_region_and_borders_are_capped():
    part = np.arange(256, dtype=np.int32).reshape(16, 16)
    part[1, 1:15] = part[14, 1:15] = part[1:15, 1] = -1
    summary, _ = locate(part, [f"S{i}" for i in range(part.size)], np.ones(2))
    (item,) = summary["largest"]
    x, y = item["xy"]
    assert part[y, x] == -1 and len(item["parts"]) == 6
    assert item["pixels"] == 40


def make(tmp_path, empty=False, **camera):
    dims = {
        "length": 4600,
        "width": 1800,
        "height": 1420,
        "wheelbase": 2660,
        "front": 860,
        "diameter": 620,
        "section": 225,
        "track": [1460, 1460],
    }
    shot = {"ortho": "top", "size": [320, 201], "origin": [160, 100], "px_per_m": 100}
    shot.update(camera)
    held = dict(shot, ortho="front", use="check", features={"do not read": None})
    write(tmp_path / "s.json", {"dimensions": dims, "views": {"work": shot, "reserve": held}})
    s = Study(tmp_path / "s.json")

    def add(name, x, y):
        u, v = np.meshgrid(x, y)
        grid = np.stack([u + (5000 if empty else 0), v, u * 0 + 500], axis=2)
        s.grid(grid, [0, 0, 1], name)

    add("front", [-900, -250], [-600, 600])
    add("back", [250, 900], [-600, 600])
    add("near", [-250, 250], [-600, -100])
    add("far", [-250, 250], [100, 600])
    return s, add


def test_ring_report_matches_sheet_and_disappears_with_real_backing(tmp_path):
    s, add = make(tmp_path)
    before = s._packed()["points"].copy()
    record = s.openings("work", width=320)
    info = s.review_sheet(tmp_path / "sheet", width=320, cache=False)
    assert record == info["views"]["work"]["openings"]
    (hole,) = record["largest"]
    assert hole["pixels"] == 49 * 19
    assert sorted(hole["parts"]) == ["back", "far", "front", "near"]
    assert np.array_equal(before, s._packed()["points"])
    path = tmp_path / "tub.png"
    assert s.openings("work", path, width=320) == record
    image = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_COLOR)
    assert list(image[hole["xy"][1], hole["xy"][0]]) == [0, 55, 255]
    with pytest.raises(FileExistsError):
        s.openings("work", path, width=320)
    add("liner", [-250, 250], [-100, 100])
    assert s.openings("work", width=320)["pixels"] == 0


@pytest.mark.parametrize(
    "kw",
    [
        {"width": 31},
        {"width": True},
        {"width": 4097},
        {"limit": 0},
        {"limit": 11},
        {"limit": True},
        {"limit": 1.2},
    ],
)
def test_bounds(tmp_path, kw):
    s, _ = make(tmp_path)
    with pytest.raises(ValueError):
        s.openings("work", **kw)


def test_corner_label_never_hides_a_one_pixel_opening(tmp_path):
    s, _ = make(tmp_path, origin=[304, 5], px_per_m=[4, 10])
    path = tmp_path / "single.png"
    report = s.openings("work", path, width=320)
    image = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_COLOR)
    assert report["pixels"] == 1
    x, y = report["largest"][0]["xy"]
    assert image[y, x].tolist() == [0, 55, 255]


def test_no_held_camera_no_outside_model_and_no_file(tmp_path):
    s, _ = make(tmp_path, empty=True)
    for view in ["reserve", "missing", [], "work"]:
        with pytest.raises(ValueError):
            s.openings(view, tmp_path / "result.png")
    assert not (tmp_path / "result.png").exists()
