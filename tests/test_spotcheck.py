"""Known spatial segments and adverse physical-side, identity, pose and sampling tests."""

from pathlib import Path
from copy import deepcopy
import sys
import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"))
from quality import projection, project
from spotcheck import measure
from spatial_checks import contact, audit_joins


CAMERA = dict(width=800, height=600, f_px=700, matrix_world=np.diag([1.0, 1.0, 1.0, 1.0]).tolist())
CAMERA["matrix_world"][2][3] = 5
P = projection(CAMERA)


def fixture(tmp_path):
    cv.imencode(".jpg", np.full((600, 800, 3), 80, np.uint8))[1].tofile(tmp_path / "registered.jpg")
    curves = {
        k: dict(cyclic=False, points_mm=[[-1000, y, 0], [1000, y, 0]])
        for k, y in (("A", 500), ("B", -500))
    }
    geo = dict(issues=[], blend_sha256="synthetic", curves=curves)
    pts = [
        dict(
            id=f"x{i}",
            curve="A",
            side="positive",
            basis="shut",
            pixel=[270 + 10 * i, 230],
            other_curve="B",
        )
        for i in range(24)
    ]
    raw = dict(size=[800, 600], image="registered.jpg", camera=CAMERA, samples=pts)
    return dict(photos={"front": raw}), geo


def audit(tmp_path, case, geo, prev=None):
    return measure(case, tmp_path / "spec.json", tmp_path, geo, prev)


def codes(report):
    return {i["code"] for i in report["issues"]}


def test_spatial_interpolation_perspective_and_station():
    a = np.array([-1000.0, 460.0, 0.0])
    b = np.array([1000.0, 760.0, 1850.0])
    q = 0.6 * a + 0.4 * b
    pos = project(P, q * 0.001)
    r = contact([a, b], P, pos, "positive")
    assert r["station"] == pytest.approx(0.4)
    assert np.allclose(r["xyz_mm"], q)
    assert contact([a, b], P, pos, "positive", [0.7, 0.9])["error_px"] > 30
    assert contact([a, b], P, pos, "positive", [0.0, 0.0])["station"] == 0
    with pytest.raises(ValueError):
        contact([a, b], P, pos, "negative")


def test_clip_world_side_not_screen():
    line = [[300, -600, 100], [300, 600, 100]]
    p = project(P, np.array([0.3, -0.49, 0.1]))
    assert contact(line, P, p, "negative")["error_px"] < 1e-7
    assert contact(line, P, p, "positive")["error_px"] > 69
    assert abs(contact(line, P, p, "center")["xyz_mm"][1]) <= 2.00001


def test_peak_cannot_hide_in_median(tmp_path):
    case, geo = fixture(tmp_path)
    case["photos"]["front"]["samples"][12]["pixel"][1] += 69
    r = audit(tmp_path, case, geo)
    assert r["status"] == "FAIL" and "SPOT_RESIDUAL" in codes(r)
    assert r["views"]["front"]["errors"]["median_px"] < 1e-6
    assert r["brief"]["top"] == [["front/x12", "A", 69.0]]
    assert (tmp_path / "outliers.jpg").stat().st_size > 1400 and not r["ready_for_panel_trial"]


def test_highlight_and_blank_holdout_never_pass(tmp_path):
    case, geo = fixture(tmp_path)
    pts = case["photos"]["front"]["samples"]
    for p in pts:
        p["basis"] = "reflection"
    pts[0].update(basis="shut", occluded=True)
    r = audit(tmp_path, case, geo)
    assert "SPOT_EMPTY" in codes(r) and len(r["skipped"]) == 24 and not r["samples"]


def test_better_opposite_does_not_swap(tmp_path):
    case, geo = fixture(tmp_path)
    pts = case["photos"]["front"]["samples"]
    pts[0]["pixel"][1] = 370
    pts[1]["side"] = "negative"
    pts[2].pop("side")
    r = audit(tmp_path, case, geo)
    assert {"SPOT_SIDE", "SPOT_INPUT"} <= codes(r)
    assert r["samples"]["front/x0"]["error_px"] == pytest.approx(140)
    assert len(r["samples"]) == 22


def test_reclick_and_missing_replay_frozen_metrics(tmp_path):
    case, geo = fixture(tmp_path)
    pts = case["photos"]["front"]["samples"]
    pts[0]["pixel"][1] = 299
    first = audit(tmp_path, deepcopy(case), geo)
    pts[0]["pixel"][1] = 230
    pts.pop()
    r = audit(tmp_path, case, geo, first)
    diff = r["comparison"]
    assert "SPOT_REVISION_REASON" in codes(r) and not diff["same_test"]
    assert diff["dropped"] == ["front/x23"] and diff["improved"] == 0
    assert diff["before"] == diff["after"] and diff["after"]["count"] == 24
    assert diff["revised"]["front/x0"]["previous"]["pixel"] == [270, 299]
    assert r["views"]["front"]["errors"]["max_px"] < 1e-6


def test_changes_in_geometry_detected_both_directions(tmp_path):
    case, geo = fixture(tmp_path)
    prior = audit(tmp_path, case, geo)
    geo["curves"]["A"]["points_mm"] = [[-1000, 600, 0], [1000, 600, 0]]
    new = audit(tmp_path, case, geo, prior)
    assert new["comparison"]["same_test"] and new["brief"]["worse"] == 24
    case["photos"]["front"]["camera"] = dict(CAMERA, f_px=722)
    other = audit(tmp_path, case, geo, new)
    assert other["brief"]["frozen"] == 0 and len(other["comparison"]["uncomparable"]) == 24


def test_pose_uses_only_independent_datums(tmp_path):
    case, geo = fixture(tmp_path)
    raw = case["photos"]["front"]
    raw.pop("camera")
    pts = np.array(
        [[x, y, z] for x in (-1400, 1400) for y in (-840, 840) for z in (120, 1080)]
        + [[0, 0, 0], [400, 800, 350], [-400, -800, 320]]
    )
    rows = np.c_[pts, project(P, pts * 0.001)].tolist()
    raw.update(f_px=700, anchors_mm=rows[:8], pose_checks_mm=rows[8:])
    r = audit(tmp_path, case, geo)
    view = r["views"]["front"]
    assert r["status"] == "REVIEW" and view["pose_checks"]["max_px"] < 1.0e-4
    for sample in raw["samples"]:
        sample["pixel"][1] += 80
    z = audit(tmp_path, case, geo)
    assert np.array_equal(z["views"]["front"]["projection"], view["projection"])
    assert z["status"] == "FAIL"
    raw["pose_checks_mm"][0] = rows[0]
    assert "SPOT_CAMERA" in codes(audit(tmp_path, case, geo))


def test_branch_span_unequal_counts_and_junction_gap():
    curves = {
        k: dict(cyclic=False, points_mm=v)
        for k, v in dict(
            A=[[0, 0, 0], [100, 0, 0], [250, 0, 0]],
            B=[[150, 100, 0], [150, 4, 0]],
            C=[[251, 0, 0], [400, 0, 0]],
        ).items()
    }
    issues = []
    report = audit_joins(
        curves,
        [
            dict(type="branch", a="B:end", b="A", span=[0.5, 0.7]),
            dict(type="tangent", a="A:end", b="C:start"),
        ],
        issues,
    )
    assert len(issues) == 1 and issues[0]["code"] == "JUNCTION_GAP"
    assert report[0]["station"] == pytest.approx(0.6) and report[0]["gap_mm"] == pytest.approx(4)
    assert report[1]["tangent_error_deg"] == pytest.approx(0)


def test_wrong_half_overshoot_and_unique_detail():
    from spatial_checks import audit_shape

    pts = [[0, 420, 0], [30, 240, 0], [40, -7, 0], [70, 50, 0]]
    curves = {k: dict(points_mm=pts, cyclic=False) for k in ("Wing", "Hood", "Badge")}
    issues = []
    audit_shape(
        curves,
        dict(Wing=dict(side="paired"), Hood=dict(side="across"), Badge=dict(side="unique")),
        issues,
    )
    assert [a["where"] for a in issues if a["code"] == "MIRROR_CROSSING"] == ["Wing"]


def test_opposite_join_measured_independently_and_no_double_count():
    curves = {
        name: dict(points_mm=p, cyclic=False)
        for name, p in {
            "A.direct": [[0, 20, 0], [100, 20, 0]],
            "A.opposite": [[0, -20, 0], [100, -20, 0]],
            "B.direct": [[100, 20, 0], [200, 20, 0]],
            "B.opposite": [[106, -20, 0], [200, -20, 0]],
        }.items()
    }
    direct = dict(a="A.direct:end", b="B.direct:start", type="corner")
    opposite = dict(a="A.opposite:end", b="B.opposite:start", type="corner")
    records = audit_joins(curves, [direct], [])
    assert (
        len(records) == 2 and records[0]["inferred_pair"] and records[0]["gap_mm"] == pytest.approx(6.0)
    )
    assert len(audit_joins(curves, [direct, opposite], [])) == 2
    assert len(audit_joins(curves, [dict(direct, single_side=True)], [])) == 1


def test_cross_body_requires_true_transverse_shape():
    with pytest.raises(ValueError):
        contact([[0, 300, 0], [100, 300, 0]], P, [400, 300], "across")
    assert contact([[0, 300, 0], [0, -300, 0]], P, [400, 300], "across")["error_px"] < 1.0e-6


def test_closed_to_open_station_and_self_return():
    from spatial_checks import audit_shape

    c = dict(
        A=dict(cyclic=True, points_mm=[[0, 0, 0], [100, 0, 0], [100, 100, 0], [0, 100, 0], [0, 0, 0]]),
        B=dict(cyclic=False, points_mm=[[100, 30, 0], [150, 30, 0], [101, 30.4, 0]]),
    )
    issues = []
    joins = audit_joins(
        c, [dict(a="A:station", station=0.325, b="B", span=[0, 0.4], type="branch")], issues
    )
    assert joins[0]["gap_mm"] < 1.0e-6
    audit_shape(c, {}, issues)
    assert [i["where"] for i in issues if i["code"] == "DRAFT_SELF_RETURN"] == ["B"]


def test_sparse_corner_cannot_disappear_in_smoothing():
    from corner_watch import candidates

    t = np.linspace(0, np.pi * 0.5, 51)
    curve = np.c_[50 * np.sin(t) - 50, 50 * (1 - np.cos(t)), np.zeros_like(t)]
    observed = [[-50, 0, 0], [0, 0, 0], [0, 50, 0]]
    issues = []
    r = candidates(
        {"L": dict(cyclic=False, points_mm=curve)}, [dict(name="L", observed_mm=observed)], {}, issues
    )
    assert issues[0]["code"] == "DRAFT_ROUNDING" and r[0]["offset_mm"] > 20
    assert r[0]["trigger"] == "missed_mark"
