"""Test native measurements, re-use, physical reconstruction and a bounded panel edit."""

import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
from mesh_study import Study
from quality import write


D = dict(length=4300, width=1800, height=1510, wheelbase=2450, front=845,
         diameter=650, section=215, track=[1520, 1530])


def save(root, name, im):
    cv.imencode(".png", im)[1].tofile(root / name)


def setup(root, *, ortho=False, alias=False, same_eye=False):
    views = {}
    for i, (k, x) in enumerate(zip("ABH", [0, 0 if same_eye else .45, 1.2])):
        pose = np.eye(4)
        pose[:3, 3] = [x, 0, 3.6]
        photo = np.full((301, 400), 152 + i, np.uint8)
        j = 200 - round(200*x)
        photo[:142] = 33 + i
        photo[151:, j-1:j+2] = 0
        save(root, k+".png", photo)
        cam = dict(width=400, height=301, principal=[200, 150], f_px=540, matrix_world=pose.tolist())
        v = dict(camera=cam) if not ortho else dict(ortho=["side", "front", "top"][i],
                                                    origin=[200, 950], px_per_m=1000)
        views[k] = dict(v, image=k+".png")
    views["H"].update(use="check", features={"secret": None})
    if alias:
        views["H"]["image"] = "A.png"
    write(root/"study.json", dict(views=views, dimensions=D))
    return Study(root/"study.json")


def test_rail_can_drive_a_real_grid_before_any_mesh_exists(tmp_path):
    s = setup(tmp_path)
    a = s.photo("A").trace([[202, 180], [201, 270]], kind="dark", radius=6)
    b = s.photo("B").trace([[108, 280], [111, 170]], kind="dark", radius=6)
    assert a.ok.all() and b.ok.all()
    assert 2 < a.summary()["median_band_px"] < 4
    rail, info = s.photo_rail(a, b, count=5, max_sigma_mm=50)
    assert info["status"] == "REVIEW"
    # The remap grid is quantized to 1/32 px, or 0.94 mm of depth at this baseline.
    np.testing.assert_allclose(rail[:, 2], 900, atol=1.)
    np.testing.assert_allclose(rail[:, 0], 0, atol=.5)
    assert s.photo_rail(a, b, count=4, max_sigma_mm=1)[0] is None
    s.grid([rail, rail + [50, 0, 0]], [0, 0, 1], "Door")
    assert not s.topology()
    with pytest.raises(ValueError):
        s.photo_rail(a, a, count=5)
    with pytest.raises(ValueError, match="silhouette"):
        s.photo_rail(a, s.photo("B").trace([[100, 140], [320, 140]], radius=4), count=3)


def test_stroke_is_in_native_pixels_and_file_is_decoded_once(tmp_path, monkeypatch):
    s = setup(tmp_path)
    calls = []
    decode = cv.imdecode
    monkeypatch.setattr(cv, "imdecode", lambda *a: calls.append(1) or decode(*a))
    f = s.photo("A", width=197)
    points = f.display([[54, 139], [323, 139]])
    output = tmp_path/"cut.png"
    row = f.trace(points, radius=3, polarity="lighter", path=output)
    assert row.ok.all()
    assert np.allclose(row.points[:, 1], 141.5, atol=.08)
    with pytest.raises(FileExistsError):
        f.trace(points, radius=3, path=output)
    assert not f.trace(points, radius=3, polarity="darker").ok.any()
    assert len(calls) == 1
    assert s.with_contour("roof", "up", row)._views["A"]["features"]["roof"]["mark"] == row.points.tolist()
    assert "features" not in s._views["A"]
    flipped = f.trace(points[::-1], radius=3, polarity="darker")
    assert np.allclose(row.points, flipped.points[::-1])
    save(tmp_path, "A.png", np.full((301, 400), 33, np.uint8))
    with pytest.raises(ValueError, match="changed"):
        s.with_contour("roof", "up", row)


def test_additional_observation_is_a_veto_only(tmp_path):
    setup(tmp_path)
    ref = json.loads((tmp_path / "study.json").read_text())
    view = json.loads(json.dumps(ref["views"]["A"]))
    view["camera"]["matrix_world"][0][3] = -.35
    view["image"] = "C.png"
    ref["views"]["C"] = view
    write(tmp_path / "more.json", ref)
    for i, x in enumerate([270, 279]):
        im = np.full((301, 400), 190, np.uint8)
        im[:, x-1:x+2] = 15
        save(tmp_path, "C.png", im)
        s = Study(tmp_path/"more.json")
        a = s.photo("A").trace([[202, 180], [201, 270]], kind="dark", radius=6)
        b = s.photo("B").trace([[108, 280], [111, 170]], kind="dark", radius=6)
        c = s.photo("C").trace([[x, 195], [x, 250]], kind="dark", radius=6)
        original, _ = s.photo_rail(a, b, count=4, max_sigma_mm=50)
        net, report = s.photo_rail(a, b, c, count=4, max_sigma_mm=50)
        if i:
            assert net is None and report["witnesses"]["C"]["max_px"] > 8
        else:
            assert np.array_equal(net, original)


def test_no_hidden_sources_or_repeated_centres(tmp_path):
    s = setup(tmp_path, same_eye=True)
    with pytest.raises(ValueError):
        s.photo("H")
    a, b = [s.photo(k).trace([[50, 143], [256, 143]], radius=6) for k in "AB"]
    with pytest.raises(ValueError, match="different"):
        s.with_contour("bonnet", "up", a, b)
    sub = tmp_path / "alias"
    sub.mkdir()
    with pytest.raises(ValueError, match="same image|independent"):
        setup(sub, alias=True).photo("A")


def test_holes_and_tied_reflections_never_become_marks(tmp_path):
    s = setup(tmp_path)
    v = np.full((301, 400), 20, np.uint8)
    v[93:108] = 215
    v[:, 80:150] = 20
    save(tmp_path, "A.png", v)
    p = s.photo("A")
    r = p.trace([[22, 100], [360, 100]], radius=12)
    assert not r.ok.any() and "rival" in r.reason and np.isnan(r.points).all()
    row = p.trace([[22, 99], [360, 99]], radius=12, polarity="lighter")
    assert len(row.runs()) == 2 and not row.ok.all()
    with pytest.raises(ValueError):
        row.span(0, len(row.points))
    a, b = row.runs()[1]
    assert row.span(a, b).ok.all()
    assert not p.trace([[15, 20], [265, 20]], radius=7).ok.any()
    with pytest.raises(ValueError):
        s.with_contour("test", "up", r)
    assert not p.trace([[17, 5], [290, 5]], radius=9).ok.any()


def test_physical_strokes_never_bridge_an_occluder(tmp_path):
    s = setup(tmp_path)
    im = cv.imdecode(np.fromfile(tmp_path/"B.png", np.uint8), cv.IMREAD_GRAYSCALE)
    im[195:240, 108:115] = 153
    save(tmp_path, "B.png", im)
    a = s.photo("A").trace([[202, 180], [201, 270]], kind="dark", radius=6)
    b = s.photo("B").trace([[108, 280], [111, 170]], kind="dark", radius=6)
    assert not b.ok.all()
    p, r = s.photo_rail(a, b, count=4)
    assert p is None and r["view"] == "B"
    with pytest.raises(ValueError):
        s.with_contour("door", "left", a)


def test_paired_observations_move_authored_geometry_and_keep_locked_parts(tmp_path):
    s = setup(tmp_path, ortho=True)
    a, b = [s.photo(k).trace([[201, 139], [258, 139]], radius=5) for k in "AB"]
    t = s.with_contour("crown", "up", a, b, parts="roof", per_1000=5)
    p = np.array([[0., 0, 800], [68, 0, 800], [68, 68, 800], [0, 68, 800]])
    t.add("roof", p, [[0, 1, 2, 3]], mirror=True)
    t.add("wheel", p - [0, 0, 50], [[0, 1, 2, 3]], role="wheel")
    c, info = t.try_section("A", "crown", axes="Z", radius=[320]*3, max_mm=11)
    assert info["proposed"], info
    assert c.scores()["guide"]["p95"] < t.scores()["guide"]["p95"]
    assert np.array_equal(c.net("wheel")[0], t.net("wheel")[0])
    assert np.array_equal(t.net("roof")[0], p)
    assert not c.topology()
    json.dumps(a.summary(), allow_nan=False)


@pytest.mark.parametrize("kw", [dict(radius=0), dict(radius=129), dict(radius=True),
                                 dict(radius=3, kind="dark", polarity="lighter"),
                                 dict(radius=4, spacing=.1), dict(radius=4, spacing=float("nan"))])
def test_invalid_band(tmp_path, kw):
    with pytest.raises(ValueError):
        setup(tmp_path).photo("A").trace([[28, 10], [381, 10]], **kw)
