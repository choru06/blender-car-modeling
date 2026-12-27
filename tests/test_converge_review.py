"""Retained evidence, soft timing budgets and compact diagnostics for live model revisions."""

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
from adjust import rebased
import car
import converge
from quality import read, write


def test_plain_net_and_master_rebase(tmp_path):
    before, after = tmp_path / "old", tmp_path / "after"
    before.mkdir()
    after.mkdir()
    for name in ("body2", "master", "donor"):
        (before / name).mkdir()
    source = dict(net=["body2", "donor"], project_gaps=dict(master="master"), notes="body2")
    moved = rebased(source, before, after)
    assert moved["notes"] == source["notes"]
    assert (after / moved["project_gaps"]["master"]).resolve() == before / "master"
    assert [(after / name).resolve() for name in moved["net"]] == [before / x for x in source["net"]]
    assert rebased(dict(net="body2"), before, after)["net"] == "../old/body2"


def test_cannot_win_by_losing_worst_measurement():
    old = dict(fails=0, bad_faces=0, crease_deg=60, opens=True, outline_mm=4)
    assert not converge.judge(dict(old, crease_deg=None, outline_mm=1), old)[0]
    assert not converge.judge(dict(old, opens=None, outline_mm=1), old)[0]
    assert converge.judge(dict(old, crease_deg=20), old)[0]
    zero = dict(old, outline_mm=0, crease_deg=0)
    assert not converge.judge(zero, zero)[0]


@pytest.mark.parametrize("old", [dict(turn_kind="hollow", turn_deg=7), dict(turn_deg=-7), {}])
def test_restored_turn_keeps_sign_and_only_its_own_crease(tmp_path, old):
    write(tmp_path / "curves.json", dict(Channel=[[10, 40, 20], [22, 40, 20]],
                                        Corner=[[10, 800, 20], [22, 800, 20]]))
    plan = dict(lines="curves.json", nodes={})
    guess = dict(turn_kind="ridge", turn_deg=7, radius_mm=6)
    write(tmp_path / "before.json", dict(plan, folds={"C*": old}))
    write(tmp_path / "proposed.json", dict(plan, folds={"C*": guess}))
    result = read(converge.soothe(tmp_path / "proposed.json", tmp_path / "before.json",
                                 [[10, -40, 20]], tmp_path))
    assert result["folds"]["Channel"] == dict(old, radius_mm=6)
    assert result["folds"]["C*"] == guess
    assert "Corner" not in result["folds"]


class Capture:
    def __init__(self, root):
        self.root = root
        self.calls = []
        self.broken = False
        write(root / "baseline.json", {})
        write(root / "pose.json", {"cameras": {}})
        (root / "photo.jpg").write_bytes(b"sample")
        self.spec = dict(rounds=0, pictures=False, images={"P": "photo.jpg"}, moves=[["pull"]])

    def run(self, name, parent=None, **opts):
        terms = {"from": parent} if parent else {"plan": "baseline.json", "cameras": "pose.json"}
        write(self.root / (name + ".json"), {**terms, **self.spec, **opts})
        dest = self.root / name
        dest.mkdir()
        return converge.run(self.root / (name + ".json"), dest, self)

    def __call__(self, kind, _job, out):
        self.calls.append(kind)
        out.mkdir()
        info = dict(issues=[], status="PASS")
        if kind == "live":
            if self.broken:
                info["issues"] = [dict(code="SHEET_HOLLOW", severity="FAIL", where="roof")]
        elif kind == "witness":
            info.update(lines=[], outline=[{"off_mm": 5}])
        else:
            raise AssertionError(kind)
        write(out / "report.json", info)
        return info


@pytest.mark.parametrize("change", ["photo", "pose", "witness", "legacy", "unchanged"])
def test_resume_reuses_only_matching_observations(tmp_path, change):
    shop = Capture(tmp_path)
    shop.run("one")
    if change == "photo":
        (tmp_path / "photo.jpg").write_bytes(b"edited")
    elif change == "pose":
        (tmp_path / "pose.json").write_text(json.dumps({"cameras": {"P": {}}}))
    elif change == "legacy":
        (tmp_path / "one" / "observations.json").rename(tmp_path / "prior.json")
    elif change == "witness":
        shop.spec["witness"] = dict(limit=2)
    report = shop.run("two", "one")
    assert shop.calls.count("live") == 1
    assert shop.calls.count("witness") == (1 if change == "unchanged" else 2)
    assert not report["brief"]["finished"]
    assert read(tmp_path / "two/best.json")["body"] == str(tmp_path / "one/round0/body")
    summary = car.compact(dict(report, tool="converge"))
    assert summary["kept"] == "0" and summary["best"]["outline_mm"] == 5
    assert summary["see"] == "rounds.json" and "pairs.jpg" not in str(summary)


def test_best_can_still_fail(tmp_path):
    shop = Capture(tmp_path)
    shop.broken = True
    report = shop.run("stopped", minutes=0, rounds=2)
    assert shop.calls == ["live", "witness"]
    assert report["status"] == "FAIL"
    assert "BEST_BLOCKED" in {i["code"] for i in report["issues"]}


@pytest.mark.parametrize("action", ["pull", "converge"])
def test_compact_names_unread_lines_without_spilling_history(action):
    lines = [dict(line=f"rim{i}", photos=0, why="unclear", length_mm=1000) for i in range(30)]
    brief = dict(never_read=lines, best=dict(creases_mm=3), first={"details": "x"*5000}, rounds=[])
    if action == "pull":
        brief.pop("first")
    r = car.compact(dict(tool=action, brief=brief, codes=["A", "B", "C", "LINE_LOST"]))
    assert r["unread"] == 30 and r["never_read"][0] == dict(line="rim0", photos=0, why="unclear")
    assert len(r["never_read"]) == 2 and r["codes"][0] == "LINE_LOST"
    assert len(json.dumps(r)) < 500


@pytest.mark.parametrize("values", [dict(rounds=1.5), dict(minutes=-1), dict(minutes=True)])
def test_reject_unbounded_or_truncated_budget(tmp_path, values):
    shop = Capture(tmp_path)
    with pytest.raises(ValueError):
        shop.run("bad", **values)
    assert not shop.calls
