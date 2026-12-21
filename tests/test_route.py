"""Decision wording, solve budget and click screening for the estimated route."""

from pathlib import Path
import json, sys
import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import budget
from clicks import run as clicks
from vehicle_approval import decision


def note(reply, **kw):
    return dict(dict(origin="user_chat", decision="approve", review_id="r1", actual_reply=reply), **kw)


@pytest.mark.parametrize(
    "reply",
    "승인해줘|승인할게|ㄱㄱ|응 ㄱㄱ|고고|진행시켜|응 해봐|해보자|이어서 만들어줘|면 만들어줘|그래 이대로 가자~|좋아 진행하자".split(
        "|"
    ),
)
def test_everyday_consent(reply):
    decision(note(reply), dict(review_id="r1"))


@pytest.mark.parametrize(
    "reply",
    "이 차 만들어줘|만들어줘|이 차 모델링 해줘|진행하지 마|진행해?|ㄱㄱ?|해보지 마|승인해줘야 해?|다시 만들어줘|램프 고치고 진행해줘|응 근데 뒷문 다시|안 해|면 만들지 마|아직 진행하지 말아줘|추정은 빼고 진행해줘".split(
        "|"
    ),
)
def test_not_consent(reply):
    for r in (dict(review_id="r1"), dict(review_id="r1", basis="estimated", disclosed_id="d")):
        n = note(reply, decision="approve_estimates" if "basis" in r else "approve", disclosed_id="d")
        with pytest.raises(ValueError):
            decision(n, r)


@pytest.mark.parametrize(
    "reply", ["추정 포함 승인", "응 추정 허용하고 진행해줘", "추정 부분 인정하고 면 만들어줘", "ㄱㄱ", "3D 선 검토 r1 추정 포함 승인. 이 버전으로 차체 면 작업을 진행해줘."]
)  # fmt: skip
def test_estimate_consent(reply):
    r = dict(review_id="r1", basis="estimated", disclosed_id="d")
    decision(note(reply, decision="approve_estimates", disclosed_id="d"), r)
    for change in (dict(disclosed_id="x"), dict(decision="approve"), dict(origin="agent")):
        with pytest.raises(ValueError):
            decision(note(reply, **{**dict(decision="approve_estimates", disclosed_id="d"), **change}), r)


def test_solve_budget(tmp_path):
    fail = dict(status="FAIL", stage="camera")
    assert budget.allow(tmp_path, "photos") is None
    budget.note(tmp_path, "photos", dict(status="FAIL", stage="preflight"))
    for _ in range(2):
        assert budget.allow(tmp_path, "photos") is None
        budget.note(tmp_path, "photos", fail)
    held = budget.allow(tmp_path, "photos")
    assert held["issues"][0]["code"] == "DRAFT_FIRST" and held["status"] == "REVIEW"
    budget.note(tmp_path, "photos", held)
    # An empty draft does not unlock more solving. A real one does.
    budget.note(tmp_path, "firstpass", dict(status="REVIEW", brief=dict(curves=0)))
    assert budget.allow(tmp_path, "photos")
    budget.note(tmp_path, "iterate", dict(status="REVIEW", brief=dict(lines=40)))
    for _ in range(2):
        assert budget.allow(tmp_path, "photos") is None
        budget.note(tmp_path, "photos", fail)
    assert budget.allow(tmp_path, "photos")["issues"][0]["code"] == "SOLVE_LIMIT"
    assert budget.allow(tmp_path, "iterate") is None
    assert budget.allow(tmp_path, "photos", "Two new rear photos") is None
    budget.note(tmp_path, "photos", fail)
    assert budget.allow(tmp_path, "photos")
    assert budget.load(tmp_path)["extra"][0]["reason"] == "Two new rear photos"
    (tmp_path / budget.NAME).write_text("damaged")
    assert budget.allow(tmp_path, "photos") is None


def test_overdue_draft(tmp_path):
    budget.note(tmp_path, "start", {})
    data = budget.load(tmp_path)
    data["started"] -= 45 * 60
    budget.save(tmp_path, data)
    assert budget.note(tmp_path, "rimhint", {})["warning"] == "DRAFT_OVERDUE"
    assert "warning" not in budget.note(tmp_path, "firstpass", dict(brief=dict(curves=5)))


def test_flat_click(tmp_path):
    # Shaded door with sensor noise and a real gap at x=500.
    rng = np.random.default_rng(4)
    ramp = np.linspace(110, 150, 1200)[None].repeat(800, 0)
    im = np.clip(ramp + rng.normal(0, 1.2, ramp.shape), 0, 255).astype(np.uint8)
    im = cv.cvtColor(im, cv.COLOR_GRAY2BGR)
    cv.line(im, (500, 0), (500, 799), (40, 40, 40), 3)
    cv.imwrite(str(tmp_path / "a.png"), im)
    spec = dict(
        photos=dict(A=dict(image="a.png", size=[1200, 800], samples=[
            dict(id="soft", pixel=[800, 300], basis="soft_roll"), dict(id="out", pixel=[5000, 1], basis="shut")])),
        tracks=dict(
            gap=dict(observations=dict(A=[501, 300])),
            middle=dict(observations={"A": dict(direct=[501, 500], opposite=[800, 420])}),
        ),
    )  # fmt: skip
    (tmp_path / "case.json").write_text(json.dumps(spec))
    out = tmp_path / "out"
    out.mkdir()
    r = clicks(tmp_path / "case.json", out)
    assert [(i["code"], i["where"]) for i in r["issues"]] == [
        ("CLICK_FLAT", "A/middle.opposite"),
        ("CLICK_INPUT", "A/out"),
    ]
    assert r["brief"]["checked"] == 4 and (out / "clicks-01.jpg").is_file()
