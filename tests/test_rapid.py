"""Compact first measurements, bounded initialization and rejection by the final camera path."""

from pathlib import Path
from copy import deepcopy
import sys
import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"))
from axle_hints import suggest, select, estimate, align
from first_pass import selected
from photo_preflight import normalize
from rig import make


def test_raster_pair_order_and_blank_rejection():
    im = np.full((420, 920, 3), 200, np.uint8)
    assert suggest(im) == []
    for c in [(174, 295), (720, 273)]:
        for axes, color in [((56, 84), 28), ((41, 62), 156), ((34, 53), 41), ((12, 17), 190)]:
            cv.ellipse(im, c, axes, 2, 0, 360, (color,) * 3, -1, cv.LINE_AA)
    result = suggest(im)
    assert (
        result
        and np.max(np.linalg.norm(np.array(result[0]["hints"])[:, :2] - [[174, 295], [720, 273]], axis=1))
        < 4.0
    )


def rough():
    case, _ = make(noise=0.03)
    cameras = {}
    for key in ("ForeP", "AftN"):
        v = case["photos"][key]
        hints = []
        for w in v.pop("wheels"):
            pts = np.asarray(w["rim"])
            radius = np.max(np.linalg.norm(pts - pts.mean(0), axis=1))
            hints.append([*w["hub"], float(radius)])
        order = "right" if hints[0][0] > hints[1][0] else "left"
        v["axle_candidates"] = [dict(hints=sorted(hints))]
        v["axle_pick"] = dict(front=order, pair=1, edge="lip")
        select(v, case["car"])
        cameras[key] = estimate(v, case["car"], lambda xy: xy)
    return case, cameras


def test_pose_never_uses_blind_points():
    case, cams = rough()
    assert all(c["estimate_only"] and c["status"] == "REVIEW" for c in cams.values())
    baseline = align(case["photos"], cams, case["tracks"], case["car"])
    assert baseline
    for track in case["tracks"].values():
        if track["role"] != "tie":
            track["observations"] = {"ForeP": [200, 800], "AftN": [230, 830]}
    changed = align(case["photos"], cams, case["tracks"], case["car"])
    for k, c in changed.items():
        assert np.allclose(c["matrix_world"], baseline[k]["matrix_world"])
        assert all(case["tracks"][n]["role"] == "tie" for n in c["joint_ties"])
    _, issues = normalize(case, Path("."), "photos")
    assert any(i["code"] == "ROUGH_AXLE_PICK" and i["severity"] == "FAIL" for i in issues)


def test_ambiguous_pose_and_wrong_axle_order():
    case, cams = rough()
    rec = case["photos"]["ForeP"]
    with pytest.raises(ValueError):
        estimate(dict(rec, steering="unknown"), case["car"], lambda xy: xy)
    with pytest.raises(ValueError):
        estimate(dict(rec, side=-rec["side"]), case["car"], lambda xy: xy)
    check = deepcopy(rec)
    check.pop("wheel_seeds")
    check["axle_pick"]["pair"] = 0
    with pytest.raises(ValueError):
        select(check, case["car"])


def test_more_compact_survey_preserves_image_and_side():
    case, _ = make()
    extra = dict(
        views={"ForeP": dict(side=1), "AftN": dict(side=-1)},
        paths=[dict(id="A", marks=[{"ForeP": [50, 30], "AftN~": [200, 145]}])],
    )
    cfg = selected(case, extra)
    assert len(cfg["photos"]) == 2
    assert extra["paths"][0]["points"] == ["A.p0"] and cfg["tracks"]["A.p0"]["role"] == "rail"
    assert "AftN~" in cfg["tracks"]["A.p0"]["observations"]
    with pytest.raises(ValueError):
        selected(cfg, dict(views={"AftN": dict(image="substitute.jpg")}))
