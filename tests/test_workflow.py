"""The line checkpoint cannot be inferred from a camera pass or a surface request."""

from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"))
from quality import write, file_id
from vehicle_plan import template, inspect_plan, CATALOG, fingerprint
from vehicle_approval import blocked, decision, verify_checkpoint
from feature_turn import audit
from line_gate import check_loop, check_depth


def codes(problems):
    return {p["code"] for p in problems}


def folds(slope=0.3, miss=0.0, confidence=0.1):
    path = np.array([[0.0, 0.0, 0.0], [1000.0, 0.0, 0.0]])
    sections = []
    for t in (0.1, 0.48, 0.92):

        def sample(side):
            return [[t * 1000.0, side * v, miss + slope * v] for v in (5.0, 20.0, 45.0)]

        sections.append(
            dict(
                guide="line",
                t=t,
                a_mm=sample(1),
                b_mm=sample(-1),
                sigma_mm=confidence,
                source="Independent section",
                role="check" if t == 0.48 else "fit",
                views=["A", "B"],
                evidence="registered_section",
            )
        )
    item = dict(id="ridge", type="hard_edge", rails=["line"], stations=sections, views=["A", "B"])
    return item, dict(line=path)


@pytest.mark.parametrize(
    "slope,offset,sigma,code",
    [
        (0.3, 0.0, 0.1, None),
        (0.0, 0.0, 0.05, "FOLD_UNRESOLVED"),
        (0.05, 0.0, 1.5, "FOLD_UNRESOLVED"),
        (0.3, 12.0, 0.1, "EDGE_LOCATION"),
    ],
)
def test_measured_fold(slope, offset, sigma, code):
    rec, p = folds(slope, offset, sigma)
    issues = []
    table = audit(rec, p, {"A", "B"}, issues)
    if code:
        assert code in codes(issues)
    else:
        assert not issues and len(table) == 3
        assert abs(table[1]["turn_deg"] - np.degrees(2 * np.arctan(0.3))) < 0.001


def test_shade_not_geometry():
    item, paths = folds()
    item["stations"][0]["evidence"] = "reflection"
    item["stations"][2]["a_mm"][1][0] += 24.0
    issues = []
    audit(item, paths, {"A", "B"}, issues)
    assert {"FOLD_EVIDENCE", "OFF_STATION"} <= codes(issues)


def test_unseen_not_absent():
    survey = template({})
    del survey["features"]["headlamp"]
    survey["features"]["front_duct"].update(state="absent", reason="obscured")
    issues = []
    rows, instances, claimed = inspect_plan(survey, {"A", "B"}, issues)
    assert rows["headlamp"]["state"] == "unseen"
    assert {"FEATURE_UNSURVEYED", "ABSENCE_UNPROVEN", "ZONE_NOT_REVIEWED"} <= codes(issues)


def test_duplicate_guide_and_missing_opposite():
    survey = template({})
    for name in ("headlamp", "tail_lamp"):
        survey["features"][name].update(
            state="present",
            observed_count=1,
            evidence_views=["A", "B"],
            instances=[
                dict(
                    id=name,
                    type="assembly",
                    side="negative",
                    basis="joint",
                    boundary="loop",
                    views=["A", "B"],
                    description="housing",
                    rails=["same"],
                )
            ],
        )
    issues = []
    inspect_plan(survey, {"A", "B"}, issues)
    assert {"REUSED_TRACE", "MISSING_BANK"} <= codes(issues)


def test_line_topology():
    loop = {
        "lid": np.array([[0.0, 0.0, 0.0], [12.0, 0.0, 0.0], [12.0, 12.0, 0.0]]),
        "lower": np.array([[0.0, 0.0, 0.0], [0.0, 12.0, 0.0], [12.0, 12.0, 0.0]]),
    }
    issues = []
    check_loop("Lamp", dict(rails=list(loop), boundary="loop"), loop, issues)
    assert not issues
    loop["lower"][2, 0] += 6
    check_loop("Lamp", dict(rails=list(loop), boundary="loop"), loop, issues)
    assert "UNFINISHED_PERIMETER" in codes(issues)


def test_duct_recession():
    path = np.array([[0.0, 0.0, 0.0], [90.0, 0.0, 0.0]])
    paths = dict(outer=path, inside=path + [0, 25.0, 0])
    pairs = [
        dict(
            lip_mm=[u, 0, 0],
            throat_mm=[u, 25, 0],
            inward=[0, 1, 0],
            sigma_mm=1.0,
            source="Section gauge",
            views=["A", "B"],
        )
        for u in (5.0, 40.0, 80.0)
    ]
    item = dict(rails=["outer"], views=["A", "B"], inner=dict(rails=["inside"], depth_stations=pairs))
    issues = []
    check_depth("Intake", item, paths, issues)
    assert not issues
    pairs[1]["throat_mm"] = [40.0, 0.0, 0.0]
    check_depth("Intake", item, paths, issues)
    assert {"DUCT_DEPTH_AMBIGUOUS", "DUCT_STATION_MISS"} <= codes(issues)


@pytest.mark.parametrize("action", ["loft", "place", "align", "bodyfit", "cut"])
def test_no_default_permission(tmp_path, action):
    src = tmp_path / "study.json"
    write(
        src,
        dict(
            synthetic=True,
            shape_review="approved",
            ready_for_panel_trial=True,
            study_scope="isolated_nonglobal_fixture",
        ),
    )
    assert blocked(src, action)["status"] == "REVIEW"


@pytest.mark.parametrize(
    "reply",
    [
        "미승인",
        "아니 수정해",
        "승인 보류",
        "다시 확인해",
        "승인?",
        "조금 더 봐줘",
        "승인 안 해",
        "수정하고 진행",
        "Don't proceed",
        "not approved",
        "이전에는 승인했어",
        "승인 문구 준비",
    ],
)
def test_negative_is_not_consent(reply):
    note = dict(origin="user_chat", decision="approve", review_id="testonly", actual_reply=reply)
    with pytest.raises(ValueError):
        decision(note, dict(review_id="testonly"))


@pytest.mark.parametrize(
    "reply",
    [
        "승인",
        "응 진행해",
        "3D 선 검토 1234 승인. 이 버전으로 차체 면 작업을 진행해줘.",
        "이대로 진행해줘",
        "go ahead",
    ],
)
def test_clear_reply(reply):
    decision(
        dict(origin="user_chat", decision="approve", review_id="1234", actual_reply=reply),
        dict(review_id="1234"),
    )


def test_wrong_review_and_changed_source(tmp_path):
    # Validation logic only. No decision or confirmation is written to a real project.
    paths = [tmp_path / n for n in ("mock.lines", "mock.controls")]
    for p in paths:
        p.write_text("mock", encoding="utf8")
    gui = tmp_path / "review.html"
    gui.write_text("mock", encoding="utf8")
    d = dict(
        scope="Vehicle guide checkpoint",
        schema=1,
        status="PASS",
        approval_state="AWAITING_USER",
        groups={k: {} for k in CATALOG},
        verified_rails=["test"],
        bindings={"test": {}},
        issues=[],
        inputs={str(p): file_id(p) for p in paths},
        line_scene=str(paths[0]),
        manifest=str(paths[1]),
    )
    d["review_id"] = fingerprint(d)[:16]
    d["review_sha256"] = file_id(gui)
    out = tmp_path / "report.json"
    write(out, d)
    assert verify_checkpoint(out)["review_id"] == d["review_id"]
    note = dict(origin="user_chat", decision="approve", actual_reply="승인", review_id="other")
    with pytest.raises(ValueError):
        decision(note, d)
    decision(dict(note, review_id=d["review_id"]), d)
    paths[1].write_text("camera changed", encoding="utf8")
    with pytest.raises(ValueError):
        verify_checkpoint(out)
