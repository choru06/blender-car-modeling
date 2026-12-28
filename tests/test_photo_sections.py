"""Pre-mesh bounds on synthetic silhouettes only."""

from pathlib import Path
import sys

import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
from mesh_study import Study
from photo_sections import sections
from quality import write


D = dict(length=4200, width=1800, height=1500, wheelbase=2400, front=800,
         diameter=600, section=200, track=[1500, 1500])
FRONT = dict(ortho="front", size=[241, 201], origin=[120, 160], px_per_m=100)
SIDE = dict(FRONT, ortho="side")
BOX = dict(x=[0], y=[-1000, 1000], z=[0, 1500], margin_px=0)


def rect(l, t, r, b):
    return [[l, t], [r, t], [r, b], [l, b]]


def masks():
    return dict(A=dict(polygon=rect(40, 40, 180, 150)), B=dict(polygon=rect(10, 50, 230, 150)))


def study(folder, a=FRONT, b=SIDE, **others):
    path = folder / "given.json"
    write(path, dict(dimensions=D, views=dict(A=a, B=b, **others)))
    return Study(path)


def test_axes_limit_edges_and_one_fresh_board(tmp_path):
    s = study(tmp_path, C=dict(ortho="top", image="unused.png"))
    out = sections(s, masks(), **BOX)
    assert list(tmp_path.iterdir()) == [tmp_path / "given.json"] and not s.patches()
    assert out["y_min_mm"][0, 50] == -615 and out["y_max_mm"][0, 50] == 815
    assert out["z_max_mm"][0, 100] == 1115
    assert np.isnan(out["z_max_mm"][0, 0])
    assert out["stations"][0]["status"] == "bounded"
    path = tmp_path / "plate.png"
    wider = sections(s, masks(), **dict(BOX, x=[0, 400], margin_px=2), path=path)
    assert wider["y_max_mm"][1, 50] == 835
    assert cv.imread(str(path)).shape == (304, 800, 3)
    with pytest.raises(FileExistsError):
        sections(s, masks(), **BOX, path=path)


def test_perspective_depth_principal_and_bounds_frame(tmp_path):
    # Rear camera faces -X. A 40 px half-width subtends 400 mm then 800 mm.
    m = [[0, 0, 1, 2.9], [1, 0, 0, 0], [0, 1, 0, .5], [0, 0, 0, 1]]
    a = dict(camera=dict(width=241, height=201, principal=[105, 96], f_px=200, matrix_world=m),
             camera_frame="bounds")
    s = study(tmp_path, a, dict(SIDE, px_per_m=[50, 100]))
    spec = dict(masks(), A=dict(polygon=rect(65, 5, 145, 190)))
    out = sections(s, spec, **dict(BOX, x=[1000, -1000], step_mm=5))
    np.testing.assert_allclose(out["y_max_mm"][:, 100], [405, 810], atol=5)
    np.testing.assert_allclose(out["y_min_mm"][:, 100], [-405, -810], atol=5)
    with pytest.raises(ValueError, match="behind"):
        sections(s, spec, **dict(BOX, x=[3001]))


@pytest.mark.parametrize("label", [127, 128, "polygon"])
def test_ignore_outside_known_body_never_selects_an_inner_island(tmp_path, label):
    s = study(tmp_path)
    spec = masks()
    if label == "polygon":
        spec["A"]["ignore"] = [rect(22, 109, 24, 111)]
    else:
        image = np.zeros((201, 241), np.uint8)
        image[40:151, 40:181] = 255
        image[110, 23] = label
        cv.imwrite(str(tmp_path / "mask.png"), image)
        spec["A"] = "mask.png"
    r = sections(s, spec, **BOX)
    assert np.isnan(r["y_max_mm"][0, 50])
    assert r["y_min_mm"][0, 50] == -615
    assert r["stations"][0]["status"] == "partial"


def test_frame_cut_and_ignored_view(tmp_path):
    s = study(tmp_path, dict(FRONT, origin=[86, 160]))
    out = sections(s, masks(), **BOX)
    assert np.isnan(out["y_max_mm"][0, 50])
    assert out["stations"][0]["coverage"]["A"] < 1
    spec = masks()
    spec["B"]["ignore"] = [rect(116, 0, 124, 200)]
    r = sections(s, spec, **BOX)
    assert r["stations"][0]["status"] == "underconstrained"
    assert np.isnan(r["y_min_mm"]).all() and np.isnan(r["z_max_mm"]).all()


def test_empty_and_parallel_views_withhold_limits(tmp_path):
    s = study(tmp_path, b=dict(FRONT, ortho="rear"))
    assert sections(s, masks(), **BOX)["stations"][0]["status"] == "underconstrained"
    spec = dict(masks(), B=dict(polygon=rect(10, 10, 230, 20)))
    assert sections(s, spec, **BOX)["stations"][0]["status"] == "empty"


@pytest.mark.parametrize("opt", [dict(step_mm=0), dict(step_mm=.1), dict(margin_px=-1),
                                  dict(x=[0, 0]), dict(x=[np.nan]), dict(y=[1, -1]),
                                  dict(z=[1, np.inf]), dict(x=list(range(25)))])
def test_bounds_before_work(opt):
    with pytest.raises(ValueError):
        sections(None, masks(), **dict(BOX, **opt))


def test_only_selected_independent_manual_guides(tmp_path):
    s = study(tmp_path, H=dict(FRONT, ortho="top", use="check", features={"bad": None}), C=FRONT)
    spec = masks()
    for candidate in (dict(A=spec["A"]), dict(A=spec["A"], H=spec["B"]),
                      dict(A=spec["A"], C=spec["B"]), dict(spec, A=dict(box=[1, 2, 3, 4]))):
        with pytest.raises(ValueError):
            sections(s, candidate, **BOX)
    assert sections(s, spec, **BOX)["stations"][0]["status"] == "bounded"


def test_reused_held_photo_mask(tmp_path):
    pixels = np.zeros((201, 241), np.uint8)
    pixels[50:100] = 255
    for name in ("held.png", "copy.png"):
        cv.imwrite(str(tmp_path / name), pixels)
    s = study(tmp_path, H=dict(FRONT, ortho="top", use="check", image="held.png"))
    with pytest.raises(ValueError, match="reused"):
        sections(s, dict(masks(), A="copy.png"), **BOX)
