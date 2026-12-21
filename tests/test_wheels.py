"""Supplementary view isolation, physical wheel evidence and shared datum diagnostics."""

from copy import deepcopy
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"))

import lens
from rig import make
from calibration import calibrate
from photo_data import prepare
from quality import file_id, projection, project
from rim_samples import measure
from rimdatum import compare
from rimhint import trials


def axial():
    case, truth = make(noise=0.02)
    for k in ("Front", "Rear", "Over"):
        w, h = 1440, 960
        K = np.array([[2400.0, 0, w / 2], [0, 2400.0, h / 2], [0, 0, 1]])
        if k == "Over":
            R = np.diag([1.0, -1.0, -1.0])
            eye = np.array([0.2, 0, 11.0])
        else:
            s = 1.0 if k == "Front" else -1.0
            R = np.array([[0, -s, 0], [0, 0, -1.0], [s, 0, 0]])
            eye = np.array([-5.65 * s, 0, 0.77])
        P = K @ np.c_[R, -R @ eye]
        case["photos"][k] = dict(registration="landmarks", size=[w, h], variant="sedan", frame="full")
        for tag, t in case["tracks"].items():
            if t["role"] in ("tie", "check"):
                t["observations"][k] = project(P, truth[tag]).tolist()
        for tag in ("t0", "t1", "t2", "t3", "t4", "t5"):
            case["tracks"][tag]["observations"][k + "~"] = project(
                P, np.array(truth[tag]) * [1, -1, 1]
            ).tolist()
    return case


def solve(case):
    issues = []
    views, tracks, _ = prepare(deepcopy(case), Path("."), issues)
    pose, P = calibrate(case, views, tracks, issues)
    return pose, P, issues


def test_supplementary():
    case = axial()
    pose, P, issues = solve(case)
    assert not issues, issues
    for name in ("Front", "Rear", "Over"):
        assert abs(pose["cameras"][name]["f_px"] - 2400) < 5.0
        assert np.allclose(projection(pose["cameras"][name]), P[name])
        assert pose["cameras"][name]["validation"]["maximum"] < 0.4


def test_checks_cannot_fit():
    case = axial()
    _, P, _ = solve(case)
    case["tracks"]["c0"]["observations"]["Front"][0] += 27
    pose, Q, issues = solve(case)
    assert "BODY_CHECK" in {x["code"] for x in issues}
    for k in P:
        assert np.allclose(P[k], Q[k], atol=1e-9, rtol=0)
    assert pose["status"] == "FAIL"


def test_no_landmarks():
    case = axial()
    for t in case["tracks"].values():
        for k in ("Front", "Front~"):
            t["observations"].pop(k, None)
    pose, P, issues = solve(case)
    assert "LANDMARK_UNSOLVED" in {x["code"] for x in issues}
    assert "Front" not in P and "Rear" in P and pose["status"] == "FAIL"


def test_overlapping_marks_and_bad_crop():
    case = axial()
    cam = case["photos"]["Rear"]
    cam["frame"] = "unknown"
    cam["checks"] = [[0.2, 0.9, 0.7, *case["tracks"]["t0"]["observations"]["Rear"]]]
    pose, P, issues = solve(case)
    assert {"LANDMARK_REUSED", "CROP_UNKNOWN", "LANDMARK_PROVENANCE"} <= {x["code"] for x in issues}


def test_gradient_samples_and_blank():
    im = np.full((300, 340, 3), 16, np.uint8)
    assert "NO_COHERENT_LIP" in measure(im, [170, 150, 93])["alerts"]
    for color, axes in ((195, (58, 96)), (28, (52, 88))):
        cv.ellipse(im, (181, 149), axes, 21.0, 0, 360, (color,) * 3, -1, cv.LINE_AA)
    cv.ellipse(im, (168, 147), (7, 12), 21.0, 0, 360, (208,) * 3, -1, cv.LINE_AA)
    result = measure(im, [167, 146, 95])
    assert len(result["rim"]) >= 20
    assert abs(result["ring"]["ellipse"][3] - 96) < 2.0
    assert np.linalg.norm(np.asarray(result["hub"]) - [168, 147]) < 1.4
    assert np.linalg.norm(np.asarray(result["hub"]) - result["ring"]["ellipse"][:2]) > 10.0
    cv.rectangle(im, (0, 0), (183, 299), (16,) * 3, -1)
    occlusion = measure(im, [167, 146, 95])
    assert occlusion["alerts"]
    assert all(uv[0] >= 182 for uv in occlusion["rim"])


def test_hints_blocked_before_review(tmp_path):
    case, _ = make(tmp_path)
    raw = case["photos"]["AftP"]
    raw["rim_review"] = dict(status="pending", source_sha256=file_id(tmp_path / raw["image"]))
    issues = []
    prepare(deepcopy(case), tmp_path, issues)
    assert "RIM_UNVERIFIED" in {x["code"] for x in issues}
    raw["rim_review"] = dict(status="verified", source_sha256="wrong")
    issues = []
    prepare(deepcopy(case), tmp_path, issues)
    assert "RIM_SOURCE_CHANGED" in {x["code"] for x in issues}


def test_cone_seeds_and_sensitivity():
    case, _ = make(noise=0.02)
    view = lens.setup(case["car"], case["photos"]["ForeP"], 1440, 960)
    guesses = lens.conic_seeds(view)
    assert guesses
    assert min(np.linalg.norm(lens.error(q, view)) for q in guesses) < 130
    q, _ = lens.solve(case["car"], view, False)
    result = trials(case["car"], view, q)
    assert len(result["tests"]) == 12 and result["corner_max_px"] > 1


@pytest.mark.parametrize("bias", [0, 11])
def test_datum_bias(bias):
    case, _ = make(noise=0.025)
    for raw in case["photos"].values():
        for w in raw["wheels"]:
            w.pop("tyre", None)
    for k in ("front", "rear"):
        case["car"][k]["hub_offset"] = case["car"][k]["face_offset"] + bias
    group = {}
    for key, raw in case["photos"].items():
        view = lens.setup(case["car"], raw, *raw["size"])
        q, _ = lens.solve(case["car"], view, False)
        group[key] = (q, view)
    issues = []
    result = compare(case["car"], group, issues)
    assert len(result["tested"]) == 4 and len(result["leave_one_photo_out"]) == 4
    assert np.max(abs(result["median_mm"][2:] + bias)) < 0.8
    assert bool(issues) == bool(bias)
    assert (
        compare(case["car"], {str(i): next(iter(group.values())) for i in range(5)}, [])["status"]
        == "INSUFFICIENT"
    )
