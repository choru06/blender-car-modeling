"""Working pass reuse must be observationally identical to fresh measurements."""
import os
from pathlib import Path
from fnmatch import fnmatchcase
import sys

import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import body_sketch
import shape_view
from mesh_study import Study
from quality import write


D = dict(length=4300, width=1800, height=1510, wheelbase=2450, front=845,
         diameter=650, section=215, track=[1520, 1530])
Q = [[0, 1, 2, 3]]
P = np.array([[-250, 190, 800], [250, 190, 800], [250, 410, 800], [-250, 410, 800]], float)
TOP = dict(ortho="top", size=[320, 200], origin=[160, 100], px_per_m=100,
           features={"roof": dict(edge="up", mark=[[160, 57]])})


def study(tmp_path, **views):
    write(tmp_path / "input.json", dict(dimensions=D, views=views or {"P": TOP}))
    return Study(tmp_path / "input.json").add("roof", P, Q, mirror=True)


def test_same_assembly_is_measured_once_and_output_cannot_mutate_cache(tmp_path, monkeypatch):
    s = study(tmp_path)
    original, calls = shape_view.evaluate, []

    def count(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(shape_view, "evaluate", count)
    first = s.diagnose(1, samples=True)
    assert first["scores"]["guide"]["worst"] == 6.25
    first["scores"]["guide"]["worst"] = 1000
    first["first"][0]["vertices"].clear()
    first["samples"]["P"]["roof"][0]["near_mm"][0] = 1000
    assert s.scores()["guide"]["worst"] == 6.25
    assert s.diagnose(1)["first"][0]["vertices"]
    p = s.probe("roof")
    assert len(calls) == 1
    s.add("trim", P + [0, 20, 0], Q)
    assert s.scores()["guide"]["worst"] == 0
    assert len(calls) == 2
    assert p.residuals(p.points).tolist() == [6.25]
    cand, info = p.review(p.points + [0, 30, 0])
    assert "trim" not in cand._parts
    assert cand.scores()["guide"]["worst"] == 3.125
    assert info["before"]["guide"]["worst"] == 6.25


def test_replacing_camera_even_without_size_or_time_changes_invalidates_working_read(tmp_path):
    cam = tmp_path / "camera.json"
    M = np.eye(4)
    M[2, 3] = 3
    write(cam, dict(width=320, height=200, matrix_world=M.tolist(), f_px=206, principal=[160, 100]))
    s = study(tmp_path, frame=dict(camera="camera.json", features=TOP["features"]))
    a = s.scores()
    original = cam.stat()
    cam.write_bytes(cam.read_bytes().replace(b"206", b"216"))
    os.utime(cam, ns=(original.st_atime_ns, original.st_mtime_ns))
    assert a != s.scores()


def test_reusing_a_working_photo_for_a_held_slot_invalidates_cached_guide(tmp_path):
    photo = tmp_path / "guide.bmp"
    other = tmp_path / "check.bmp"
    for path, level in [(photo, 40), (other, 180)]:
        assert cv.imwrite(str(path), np.full((200, 320), level, np.uint8))
    s = study(tmp_path, guide=dict(TOP, image=photo.name),
              check=dict(TOP, image=other.name, ortho="front", use="check", features={"secret": None}))
    assert "check" not in s.diagnose()
    original = other.stat()
    other.write_bytes(photo.read_bytes())
    os.utime(other, ns=(original.st_atime_ns, original.st_mtime_ns))
    with pytest.raises(ValueError, match="same image"):
        s.scores()


@pytest.mark.parametrize("patterns", [[], ["*"], ["quarter", "Body~"], ["role:body"], ["mat:Steel"],
                                     ["owner:door"], ["*glass?", "Tail[12]", "A*"], ["Li*~", "role:body"]])
def test_exact_fast_selection_matches_pattern_language(patterns):
    keys = [("quarter~", "body", "Steel", "door"), ("Body", "glass", "Ink", "door"),
            ("Body~", "body", "Skin", "gate"), ("role:body", "glass", "Glass", "Window"),
            ("Light~", "front", "Glass", "Hood"), ("Tail2", "light", "Glass", "gate")]
    data = dict(zip(["names", "roles", "materials", "owners"], map(np.array, zip(*keys))))
    expected = [any(fnmatchcase(k, pattern) for pattern in patterns
                    for k in (n, n.rstrip("~"), "role:"+r, "mat:"+m, "owner:"+o)) for n, r, m, o in keys]
    np.testing.assert_array_equal(body_sketch.select(data, patterns), expected)


def test_corners_are_reused_until_their_patch_changes(tmp_path, monkeypatch):
    import mesh_study

    s = study(tmp_path)
    actual, calls = mesh_study.squareness, []

    def count(*args):
        calls.append(1)
        return actual(*args)

    monkeypatch.setattr(mesh_study, "squareness", count)
    assert not s.topology()
    p, q = s.net("roof")
    p[2] = [-247, 200, 800]
    q[:] = -1
    probe = s.probe("roof")
    c, _ = probe.review(p)
    hints = c.topology()
    assert hints["roof"]["folded"] == 1
    hints["roof"]["folded"] = 0
    assert c.topology(.1)["roof"]["folded"] == 1
    assert s.topology() == {}
    assert len(calls) == 2
    np.testing.assert_array_equal(s.net("roof")[0], P)
    np.testing.assert_array_equal(s.net("roof")[1], Q)


def test_replace_topology_without_losing_metadata_or_invalidating_old_probes(tmp_path):
    from car_tools import rounded_panel

    s = study(tmp_path)
    s.add("Cap", P, Q, material="aluminium", role="trim", owner="tail", smooth=False, mirror=True)
    s.add("Cap tape", P, Q, owner="tail")
    s.add("Seal", P, Q, role="trim")
    assert list(s.patches("owner:tail")) == ["Cap", "Cap tape"]
    assert list(s.patches(["role:trim", "Cap~"])) == ["Cap", "Seal"]
    specs = s.patches("mat:aluminium")
    specs["Cap"]["mirror"] = False
    assert s.patches("Cap~")["Cap"]["mirror"]
    original = s.probe("Cap")
    score = s.scores()
    s.topology()
    before = s.net("Cap")
    p, q, _ = rounded_panel(500, 104, 10)
    p += [0, 410, 800]
    c = s.with_nets({"Cap": (p, q)}, remove=["Cap tape"])
    assert list(c.patches()) == ["roof", "Cap", "Seal"]
    assert c.patches()["Cap"] == s.patches()["Cap"]
    assert c.scores() != score and c._working is not s._working
    assert c._corners["roof"] is s._corners["roof"] and "Cap" not in c._corners
    np.testing.assert_array_equal(c.net("Cap~")[0], p * [1, -1, 1])
    p[:] = 0
    q[:] = 0
    assert not c.topology()
    np.testing.assert_array_equal(original.points, before[0])
    assert s.scores() == score and "Cap tape" in s.patches()
    assert not s.with_nets({}, remove=list(s.patches())).patches()


def test_bad_replacement_never_mutates_source(tmp_path):
    s = study(tmp_path)
    score = s.scores()
    for changes, remove in [({"roof": (P, Q)}, ["roof"]), ({"roof~": (P, Q)}, []),
                            ({"roof": None}, []), ({"roof": (P, [[0, 1, 2, 7]])}, []),
                            ({}, ["unknown"]), ({}, "roof")]:
        with pytest.raises(ValueError):
            s.with_nets(changes, remove=remove)
        assert s.scores() == score


def test_append_scaled_marks_before_geometry_and_keep_old_probe(tmp_path):
    guide = dict(TOP, features={}, size=[320, 201])
    held = dict(guide, ortho="front", use="check", features={"unused": None})
    path = tmp_path / "guides.json"
    write(path, dict(dimensions=D, views=dict(working=guide, check=held)))
    s = Study(path)
    points = np.array([[160, 57], [170, 57]], float)
    scaled = (points + .5) * np.array([153 / 320, 96 / 201]) - .5
    parts = ["roof"]
    assert s.mark("working", "top", "up", scaled, width=153, parts=parts, per_1000=8) is s
    parts.clear()
    scaled[:] = -100
    s.add("roof", P, Q, mirror=True)
    assert s.scores()["guide"]["worst"] == 6.25
    probe = s.probe("roof")
    s.mark("working", "bottom", "down", [[160, 141]])
    assert s.scores()["guide"]["n"] == 3
    untouched, info = probe.review(probe.points)
    assert untouched.scores()["guide"]["n"] == 2 and info["changed"] == 0
    with pytest.raises(ValueError, match="working"):
        s.mark("check", "secret", "up", points)
    with pytest.raises(ValueError, match="new feature"):
        s.mark("working", "top", "up", points)


def test_new_photo_marks_hold_a_digest_even_if_input_had_none(tmp_path):
    path = tmp_path / "side.png"
    assert cv.imwrite(str(path), np.zeros((200, 320), np.uint8))
    s = study(tmp_path, side=dict(TOP, image=path.name, features={}))
    s.mark("side", "roof", "up", [[160, 57]])
    assert cv.imwrite(str(path), np.ones((200, 320), np.uint8))
    with pytest.raises(ValueError, match="photo differs"):
        s.scores()


def test_upsampled_clicks_are_checked_before_clamping_pixel_edges(tmp_path):
    s = study(tmp_path)
    s.mark("P", "left", "left", [[0, 0], [639, 399]], width=640)
    assert s._views["P"]["features"]["left"]["mark"] == [[0., 0.], [319., 199.]]
    for xy in ([640, 100], [-.1, 100], [630, 400]):
        with pytest.raises(ValueError, match="outside"):
            s.mark("P", "outside", "up", [xy], width=640)


def test_top_level_mapping_cannot_alias_a_reserved_mark(tmp_path):
    path = tmp_path / "case.json"
    views = dict(a=TOP, b=dict(TOP, ortho="front", use="check"))
    write(path, dict(dimensions=D, views=views, images={"a": "copy.png", "b": "./copy.png"}))
    with pytest.raises(ValueError, match="same image"):
        Study(path).mark("a", "trim", "up", [[122, 50]])


@pytest.mark.parametrize("kwargs", [dict(width=0), dict(side="near"), dict(omit=[None]),
                                     dict(parts=[]), dict(per_1000=-4), dict(pixels=[[0, -1]])])
def test_bad_marks_leave_measurements_untouched(tmp_path, kwargs):
    s = study(tmp_path)
    before = s.scores()
    with pytest.raises(ValueError):
        s.mark("P", "extra", "left", **dict({"pixels": [[5, 20]]}, **kwargs))
    assert s.scores() == before


def test_reflow_preserves_border_and_guide_context(tmp_path):
    s = study(tmp_path)
    y, x = np.indices((7, 9), dtype=float)
    sheet = np.stack((40 * x - 160, 40 * y + 60, x * 0 + 500), -1)
    sheet[3, 4] += [20, 17, 0]
    s.grid(sheet, [0, 0, 1], name="insert", mirror=True)
    original = s.net("insert")[0]
    c, report = s.reflow("insert", max_move_mm=12)
    assert c is not s
    assert report["status"] == "REVIEW" and report["after"]["pinched"] == 0
    assert report["guides"]["changed"] == 0
    assert "insert" in s.topology() and "insert" not in c.topology()
    np.testing.assert_array_equal(original, s.net("insert")[0])
    np.testing.assert_array_equal(c.net("insert~")[0], c.net("insert")[0] * [1, -1, 1])
    untouched, info = s.reflow("roof", max_move_mm=5)
    assert untouched is s and info["status"] == "UNCHANGED"


def test_panel_flow_cannot_grow_the_vehicle_envelope(tmp_path):
    s = study(tmp_path)
    y, x = np.indices((7, 9), dtype=float)
    p = np.stack((40 * x - 160, 40 * y + 60, 1510. + 10 * np.minimum(0, 4 - x)), -1)
    p[3, 3] += [20, 17, 0]
    s.grid(p, [0, 0, 1], name="Roof")
    c, r = s.reflow("Roof", max_move_mm=12)
    assert c is s and "envelope" in r["reason"]
    assert s.net("Roof")[0][:, 2].max() == D["height"]
