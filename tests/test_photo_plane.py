"""Registered crops on one author-selected plane, independent of vehicle geometry."""
from pathlib import Path
import json
import sys

import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
from photo_plane import plane
from quality import write
from shape_view import Camera


def marked(xy, **spec):
    return dict(size=[600, 460], features={"trim": dict(edge="up", mark=xy)}, **spec)


def datum(tmp_path, **views):
    path = tmp_path / "shots.json"
    write(path, dict(views=views))
    return path


def perspective(centre, aim):
    z = np.subtract(centre, aim).astype(float)
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    m = np.eye(4)
    m[:3, :3] = np.column_stack((x, np.cross(z, x), z))
    m[:3, 3] = np.asarray(centre) * .001
    return dict(camera=dict(width=600, height=460, principal=[300, 230], f_px=440, matrix_world=m.tolist()))


def test_two_views_give_the_same_point_only_on_the_correct_plane(tmp_path):
    xyz = np.array([[-420., -580., 1200.], [245., -580., 975.]])
    spec = {}
    for k, centre in enumerate(([-4600, -5400, 1180], [3600, -3100, 1910])):
        v = perspective(centre, [0, -580, 1000])
        uv, _ = Camera(dict(v, size=[600, 460]), {}).project(xyz)
        spec[str(k)] = marked(uv.tolist(), **v)
    path = datum(tmp_path, **spec)
    kwargs = dict(x=[-800, 800], z=[700, 1300], width=673, feature="trim")
    a = plane(path, ["0", "1"], y=-580, **kwargs)
    assert a["assumed_mm"] == {"Y": -580.0}
    for name in spec:
        np.testing.assert_allclose(a["views"][name]["trace_mm"], xyz, atol=.001)
    b = plane(path, ["0", "1"], y=-630, **kwargs)
    assert b["views"]["0"]["trace_mm"][0][0] < -440
    assert b["views"]["1"]["trace_mm"][0][0] > -390
    json.dumps(b, allow_nan=False)


@pytest.mark.parametrize(("kind", "point", "axis"), [
    ("side", [40, 36, 50], 1), ("right", [-40, 36, 50], 1),
    ("front", [36, -40, 50], 0), ("rear", [36, 40, 50], 0), ("top", [40, 50, 36], 2),
])
def test_scaling_orientation_and_missing_slots(tmp_path, kind, point, axis):
    view = marked([[380, 180], [33, 12]], ortho=kind, origin=[300, 230], px_per_m=[2000, 1000])
    ref = datum(tmp_path, A=view)
    bounds = dict(x=[-100, 100], y=[-100, 100], z=[-100, 100])
    bounds["xyz"[axis]] = 36
    r = plane(ref, ["A"], feature="trim", **bounds)
    assert r["views"]["A"]["trace_mm"] == [point, None]
    assert r["crop_size"] == [900, 900]


def test_aligned_pixel_and_fresh_output(tmp_path):
    src = np.full((460, 600, 3), 30, np.uint8)
    src[184:192, 366:374] = [20, 220, 100]
    assert cv.imwrite(str(tmp_path / "hood.png"), src)
    view = marked([[370, 188]], ortho="side", origin=[300, 230], px_per_m=1000, image="hood.png")
    path = datum(tmp_path, A=view)
    dst = tmp_path / "check.png"
    opt = dict(x=[-120, 120], y=0, z=[-80, 80], width=241)
    r = plane(path, ["A"], dst, **opt)
    assert r["views"]["A"]["coverage"] == 1
    assert cv.imread(str(dst))[29 + 80 - 42, 61 + 120 + 70, 1] > 200
    with pytest.raises(FileExistsError):
        plane(path, ["A"], dst, **opt)


def test_nonintegral_pixel_pitch_keeps_both_physical_ends(tmp_path):
    view = marked([[300, 230], [300, 30]], ortho="side", origin=[300, 380], px_per_m=250)
    ref = datum(tmp_path, A=view)
    r = plane(ref, ["A"], x=[-740, 1350], y=-640, z=[600, 1400], width=900, feature="trim")
    assert r["views"]["A"]["trace_mm"] == [[0, -640, 600], [0, -640, 1400]]


def test_refuses_held_marks_and_shared_evidence(tmp_path):
    a = marked([[380, 180]], ortho="side", px_per_m=1000)
    path = datum(tmp_path, A=a, H=dict(a, use="check", features={"secret": None}))
    args = dict(x=[0, 600], y=0, z=[0, 300])
    with pytest.raises(ValueError, match="guide"):
        plane(path, ["H"], **args)
    with pytest.raises(ValueError, match="independent"):
        plane(path, ["A"], **args)


def test_grazing_station_or_missing_photo(tmp_path):
    a = marked([[345, 108]], ortho="front", origin=[300, 230], px_per_m=1000)
    path = datum(tmp_path, A=a)
    with pytest.raises(ValueError, match="Grazing"):
        plane(path, ["A"], x=[0, 600], y=100, z=[0, 300])
    with pytest.raises(ValueError, match="photo"):
        plane(path, ["A"], tmp_path / "crop.png", x=0, y=[0, 400], z=[0, 300])


@pytest.mark.parametrize("bounds", [
    dict(x=50, y=300, z=[0, 500]), dict(x=130, y=[5, 2], z=[0, 1000]),
    dict(x=10, y=[1, 1], z=[0, 1000]), dict(x=10, y=[0, 1000], z=[0, 5000]),
    dict(x=10, y=[0, 900], z=[0, 200], width=2500), dict(x=10, y=[0, 900], z=[0, 1]),
])
def test_invalid_ranges(tmp_path, bounds):
    with pytest.raises(ValueError):
        plane(datum(tmp_path, A={}), ["A"], **bounds)
