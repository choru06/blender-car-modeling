"""Synthetic in-memory review. No scene, project, real photographs or network."""

from pathlib import Path
import sys

import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import car_tools
from mesh_study import Study
from quality import write


D = dict(length=4200, width=1800, height=1500, wheelbase=2400, front=800,
         diameter=600, section=200, track=[1500, 1500])
TOP = dict(ortho="top", origin=[160, 100], px_per_m=100, size=[320, 200])


def reference(folder, **views):
    path = folder / "ref.json"
    write(path, dict(dimensions=D, views=views))
    return path


def sheet(x, y, z):
    a, b = np.meshgrid(x, y)
    return np.stack((a, b, np.full_like(a, z)), axis=-1).astype(float)


def test_true_pinhole_with_roll_shift_and_original_pixel_scores(tmp_path):
    # Camera right = +Y, camera down = +X. Bounds to axles adds 100 mm once.
    pose = [[0, -1, 0, .04], [1, 0, 0, -.06], [0, 0, 1, 3], [0, 0, 0, 1]]
    cam = dict(width=320, height=200, principal=[147, 89], f_px=200, matrix_world=pose)
    write(tmp_path / "rig.json", dict(cameras=dict(C=cam)))
    photo = np.full((200, 320, 3), [12, 34, 56], np.uint8)
    cv.imencode(".png", photo)[1].tofile(tmp_path / "source.png")
    marks = dict(roof=dict(parts="role:roof", edge="up", mark=[[110, 49], [190, 49]], per_1000=.1))
    guide = dict(camera="rig.json", id="C", camera_frame="bounds", image="source.png", features=marks)
    ref = reference(tmp_path, shot=guide)
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    # At 2 m and 3 m depth, x/y offsets grow proportionally. Exact box [97,197] x [49,129].
    p = np.array([[-260, -560, 1000], [540, -560, 1000], [740, 690, 0], [-460, 690, 0]], float)
    q = np.array([[0, 1, 2, 3]])
    a = Study(ref).add("skin", p, q, role="roof")
    b = Study(ref, geometry_frame="bounds").add("skin", p - [100, 0, 0], q, role="roof")
    for width in (320, 160):
        img = a.overlay("shot", width=width, alpha=0)
        np.testing.assert_array_equal(img, b.overlay("shot", width=width, alpha=0))
        assert img.shape == (width * 5 // 8, width, 3) and img.dtype == np.uint8
        y, x = np.indices(img.shape[:2])
        u, v = ((t + .5) * 320 / width - .5 for t in (x, y))
        hit = ((u >= 97) & (u <= 197) & (v >= 49) & (v <= 129)).astype(np.uint8)
        outline = cv.morphologyEx(hit, cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        np.testing.assert_array_equal(np.all(img == [206, 145, 10], 2), outline)
        assert (img[0, 0] == [12, 34, 56]).all()
    assert a.scores() == b.scores() == dict(guide=dict(
        missing=0, groups=1, outside=0, n=2, p50=0, p95=0, worst=0))
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before
    with pytest.raises(FileExistsError):
        a.overlay("shot", tmp_path / "source.png", width=160)
    assert (tmp_path / "source.png").read_bytes() == before[tmp_path / "source.png"]


def test_visible_quads_only_and_no_split_diagonal(tmp_path):
    ref = reference(tmp_path, plan=TOP)
    near = sheet([-900, 900], [-600, 600], 1000)
    far = sheet([-400, 0, 400], [-300, 300], 0)
    up = [0, 0, 1]
    a = Study(ref).grid(near, up, "cover")
    plain = a.overlay("plan", width=320)
    wire = a.overlay("plan", width=320, wire=True)
    np.testing.assert_array_equal(wire, plain)
    overhead = dict(width=320, azimuth=270, elevation=90, wire=True)
    clay = a.render(**overhead)
    a.grid(far, up, name="hidden")
    np.testing.assert_array_equal(a.overlay("plan", width=320, wire=True), wire)
    np.testing.assert_array_equal(a.render(**overhead)[50:-50, 80:-80], clay[50:-50, 80:-80])
    a.grid(far + [0, 0, 1200], up, "visible")
    shown = a.overlay("plan", width=320, wire=True)
    assert (shown[100, 160] == [38, 48, 52]).all()
    assert (shown[100, 140] != [38, 48, 52]).any()
    assert (a.render(**overhead)[105, 160] == [47, 38, 32]).all()
    assert a.scores() == {}


def test_crossing_quads_use_reciprocal_depth_for_wire(tmp_path):
    m = np.eye(4)
    m[2, 3] = 3
    camera = dict(width=320, height=200, principal=[160, 100], f_px=200, matrix_world=m.tolist())
    ref = reference(tmp_path, shot=dict(camera=camera))
    # Projected ramp x = 60..260, depth 1..3 m. It meets the 1.8 m sheet at
    # x = 193 1/3 by reciprocal interpolation. Linear depth would cross at x = 140.
    ramp = [[-500, -300, 2000], [1500, -900, 0], [1500, 900, 0], [-500, 300, 2000]]
    level = sheet((np.array([80, 175, 215, 240]) - 160) * 9, [-405, 405], 1200)
    s = Study(ref).add("ramp", ramp, [[0, 1, 2, 3]]).grid(level, [0, 0, 1])
    delta = np.any(s.overlay("shot", width=320, wire=True) != s.overlay("shot", width=320), axis=2)
    assert not delta[100, 173:178].any()
    assert delta[100, 213:218].any()
    assert delta[100, 194]


def test_snapshots_mirror_selection_and_fresh_output(tmp_path):
    marks = dict(belt=dict(parts="owner:cabin", side="left", edge="up", mark=[[160, 112]], mm=10))
    ref = reference(tmp_path, plan=dict(TOP, features=marks))
    rows = sheet([-600, 0, 600], [100, 500], 700)
    p, q = car_tools.grid(rows, [0, 0, 1])
    p0, q0 = p.copy(), q.copy()
    single = Study(ref).add("pane", p, q, owner="cabin")
    assert single.scores()["guide"]["missing"] == 1
    missing = single.diagnose(samples=True)
    assert missing["samples"]["plan"]["belt"] == [None]
    assert missing["first"][0]["first_missing"] == 0
    assert "part" not in missing["first"][0]
    s = Study(ref).add("pane", p, q, owner="cabin", material="glass", mirror=True, smooth=False)
    np.testing.assert_array_equal(p, p0)
    np.testing.assert_array_equal(q, q0)
    p[:] = 0
    q[:] = 0
    scores = s.scores()["guide"]
    answer = s.diagnose(samples=True)
    row = answer["first"][0]
    assert answer["scores"]["guide"] == scores
    assert (row["part"], row["owner"]) == ("pane~", "cabin")
    assert row["axis"] == "y" and row["move"] == "down"
    assert row["shift_px"] == 2 and row["shift_per_1000"] == 6.25
    assert all(0 <= i < len(p0) and p0[i, 1] == 100 for i in row["vertices"])
    assert row["vertices"] == [1] and row["weights"] == [1.0]
    assert answer["samples"]["plan"]["belt"][0]["part"] == "pane~"
    assert s.diagnose(0)["first"] == []
    with pytest.raises(ValueError):
        s.diagnose(-1)
    assert (scores["missing"], scores["outside"], scores["worst"]) == (0, 1, 6.25)
    path = tmp_path / "clay.png"
    image = s.render(path, width=240)
    assert image.dtype == np.uint8 and image.shape == (158, 240, 3) and np.ptp(image) > 30
    np.testing.assert_array_equal(image, cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_COLOR))
    image[:] = 0
    np.testing.assert_array_equal(s.render(width=240), cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_COLOR))
    with pytest.raises(FileExistsError):
        s.render(path, width=240, wire=True)
    with pytest.raises(ValueError):
        s.add("pane", p0, q0)
    with pytest.raises(ValueError):
        s.add("invalid", p0, q0.astype(float))
    with pytest.raises(ValueError):
        s.add("invalid", p0 - [0, 300, 0], q0, mirror=True)
    assert set(tmp_path.iterdir()) == {ref, path}


def test_check_is_never_drawn_scored_or_projected(tmp_path):
    guide = dict(TOP, features=dict(edge=dict(edge="up", mark=[[160, 70]])))
    # The panel is behind this held camera. Projecting it would raise.
    cam = dict(width=320, height=200, principal=[160, 100], f_px=180, matrix_world=np.eye(4).tolist())
    held = dict(camera=cam, use="check", features=dict(secret=dict(edge="down", mark=[[1, 2]])))
    ref = reference(tmp_path, a=guide, b=held)
    p = sheet([-400, 400], [-300, 300], 900)
    s = Study(ref).grid(p, [0, 0, 1])
    assert list(s.scores()) == ["guide"] and s.scores()["guide"]["worst"] == 0
    report = s.diagnose(samples=True)
    assert list(report["samples"]) == ["a"]
    assert set(report["samples"]["a"]) == {"edge"}
    assert s.overlay("a", width=160).shape == (100, 160, 3)
    with pytest.raises(ValueError, match="guide"):
        s.overlay("b", tmp_path / "held.png")
    assert not (tmp_path / "held.png").exists()
    write(tmp_path / "alias.json", dict(dimensions=D, views=dict(a=guide, b=dict(TOP, use="check"))))
    alias = Study(tmp_path / "alias.json").grid(p, [0, 0, 1])
    with pytest.raises(ValueError, match="independent"):
        alias.scores()


def test_local_fold_and_skew_hints(tmp_path):
    ref = reference(tmp_path, plan=TOP)
    p = np.array([[0, 0], [10, 0], [10, 10], [0, 10],
                  [20, 0], [30, 0], [22, 2], [20, 10],
                  [30, 0], [40, 0], [49, 1], [39, 1]])
    p = np.column_stack([p, np.full(len(p), 500)])
    q = np.arange(12).reshape(3, 4)
    s = Study(ref, geometry_frame="bounds").add("good", p, q[:1])
    s.add("bad", p, q, mirror=True).add("skew", p, q[2:])
    result = s.topology()
    assert set(result) == {"bad", "skew"}
    bad = result["bad"]
    assert (bad["folded"], bad["poor"], bad["face"], bad["vertices"]) == (1, 1, 1, [4, 5, 6, 7])
    assert bad["at_mm"] == [23, 3, 500] and bad["minimum"] < 0
    assert 0 < result["skew"]["minimum"] < .3
    assert set(s.topology(0)) == {"bad"}
