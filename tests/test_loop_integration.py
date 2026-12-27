"""Converge must keep its witnesses, even through a repair or interrupted run."""

from glob import escape
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import converge
from quality import read, write


def measure(root, mm, *, lines=None, outline=None, issues=(), hinges=None, pieces=None, witness_issues=()):
    root.mkdir()
    seen = root / "witness"
    seen.mkdir()
    write(root / "report.json", dict(issues=issues))
    write(seen / "report.json", dict(issues=witness_issues, lines=lines or [],
                                   outline=[dict(photo="P", off_mm=mm)] if outline is None else outline))
    room = strong = None
    if hinges is not None:
        room = root / "structure"
        room.mkdir()
        write(room / "report.json", dict(opens=hinges, issues=[]))
    if pieces is not None:
        strong = root / "strength"
        strong.mkdir()
        write(strong / "turns.json", [dict(line="Belt", crowded=False, pieces=pieces)])
    return converge.measured(root, seen, strong, room)


def joint(n="Door", mm=2):
    return dict(line=n, photos=3, planned_mm=4, says="joint", off_mm=mm)


def crease(*values):
    return dict(line="Belt", photos=4, planned_mm=None, says="no joint", crease_mm=values)


def turn(at, deg):
    return dict(at_mm=at, photos=3, lacks_deg=deg, unsure_deg=1)


@pytest.mark.parametrize("before,after", [
    (dict(lines=[joint(), joint("Hood")]), dict(lines=[joint(), joint("Roof")])),
    (dict(lines=[crease(1, -5, None)]), dict(lines=[crease(1, None, 1)])),
    (dict(pieces=[turn(55, 2), turn(165, 7)]), dict(pieces=[turn(55, 1), turn(275, 1)])),
    (dict(hinges={"hood": {}, "door": {}}), dict(hinges={"hood": {}})),
    (dict(outline=[dict(photo="A", off_mm=5)]), dict(outline=[dict(photo="B", off_mm=1)])),
    (dict(lines=[joint()]), dict(lines=[joint(mm=9)])),
    (dict(lines=[joint()]), dict(lines=[dict(joint(mm=1), photos=1)])),
    (dict(pieces=[turn(55, 3)]), dict(pieces=[dict(turn(55, 1), photos=2)])),
    (dict(lines=[dict(joint(), rows=[dict(photo="A", side="right")])]),
     dict(lines=[dict(joint(), rows=[dict(photo="A", side="left")])])),
    (dict(pieces=[dict(turn(55, 3), views={"A": {}, "B": {}})]),
     dict(pieces=[dict(turn(55, 1), views={"A": {}, "C": {}})])),
    ({}, dict(witness_issues=[dict(code="LINE_LOST", where="Belt", severity="REVIEW")])),
])
def test_lost_or_worse_local_observation_never_wins_on_the_average(tmp_path, before, after):
    old = measure(tmp_path / "old", 30, **before)
    new = measure(tmp_path / "new", 1, **after)
    assert converge.loss(new) < converge.loss(old)
    assert not converge.judge(new, old)[0]


@pytest.mark.parametrize("severity", ["FAIL", "REVIEW"])
def test_failure_cannot_move_to_another_panel(tmp_path, severity):
    issue = dict(code="SHEET_WAVY", severity=severity, where="Roof", at_mm=[10, 2, 3])
    old = measure(tmp_path / "old", 9, issues=[issue])
    new = measure(tmp_path / "new", 1, issues=[dict(issue, where="Door")])
    assert not converge.judge(new, old)[0]
    assert len(converge.sore(tmp_path / "new", tmp_path / "old")) == 1
    same = measure(tmp_path / "same", 1, issues=[dict(issue, at_mm=[12, 2, 3])])
    assert converge.judge(same, old)[0]


def test_more_observations_do_not_manufacture_gain(tmp_path):
    old = measure(tmp_path / "old", 9, lines=[joint(mm=5)])
    new = measure(tmp_path / "new", 9, lines=[joint(mm=5), joint("Fresh", 0)])
    assert not converge.judge(new, old)[0]
    better = measure(tmp_path / "better", 3, lines=[joint("Fresh", 0), joint(mm=4)])
    assert converge.judge(better, old)[0]
    bare = dict(fails=0, bad_faces=0)
    assert not converge.judge(dict(bare, outline_mm=1), bare)[0]
    assert not converge.judge(dict(bare, outline_mm=float("nan")), dict(bare, outline_mm=4))[0]


def test_sifting_does_not_trade_a_joint_for_a_crease_or_release_a_lost_corner(tmp_path):
    write(tmp_path / "lines.json", {n: [[0, 0, 0], [1, 0, 0]] for n in ("Door", "Belt")})
    write(tmp_path / "plan.json", {"lines": "lines.json"})
    old, new = tmp_path / "old", tmp_path / "new"
    measure(old, 5, lines=[joint("Door"), joint("Belt", 8)])
    measure(new, 2, lines=[crease(1, 1)])
    gain, asked = converge.won(dict(witness=new / "witness", plan=tmp_path / "plan.json"), dict(witness=old / "witness"))
    assert not gain and asked == {"Door", "Belt"}


@pytest.mark.parametrize("broken", [dict(bad_faces=float("nan")), dict(fails=float("nan")), dict(opens=0)])
def test_invalid_counters_or_opening_are_not_a_pass(broken):
    old = dict(fails=0, bad_faces=0, opens=True, outline_mm=8)
    assert not converge.judge(dict(old, outline_mm=1, **broken), old)[0]


@pytest.mark.parametrize("goal", [dict(turn_deg=[-2, 4]), dict(turn_deg=[2, 3], turn_kind="hollow")])
def test_sifting_preserves_effective_signed_profile_and_other_rules(tmp_path, goal):
    write(tmp_path / "drawn.json", {"Channel": [[0, 0, 0], [1, 1, 1]]})
    common = dict(lines="drawn.json", panels={}, nodes={})
    old = dict(turn_kind="ridge", turn_deg=2, radius_mm=8)
    write(tmp_path / "before.json", dict(common, folds={"Channel": 2, "C*": old}))
    write(tmp_path / "next.json", dict(common, folds={"C*": goal}))
    out = converge.sifted(tmp_path / "next.json", tmp_path / "before.json", {}, set(), {"Channel"}, tmp_path)
    rules = read(out)["folds"]
    assert list(rules) == ["C*", "Channel"]
    assert rules == {"C*": old, "Channel": dict(goal, radius_mm=8)}


@pytest.mark.parametrize("name", ["Edge[1]", "Edge?", "Edge*", "Edge[]?*", "Edge]"])
@pytest.mark.parametrize("repair", ["soothe", "sifted"])
def test_only_the_literal_fold_changes(tmp_path, name, repair):
    from live import folded

    points = [[0, 30, 40], [30, 30, 40]]
    write(tmp_path / "drawn.json", {name: points, "Edge1": [[0, 800, 40], [30, 800, 40]]})
    base, chosen = tmp_path / "base.json", tmp_path / "chosen.json"
    common = dict(lines="drawn.json", nodes={}, panels={})
    shared = dict(radius_mm=5, turn_kind="ridge", turn_deg=4)
    # The early exact rule is shadowed by a later wildcard and has to move last.
    write(base, dict(common, folds={escape(name): 8, "Edge*": shared}))
    write(chosen, dict(common, folds={"Edge*": 6, escape(name): dict(turn_deg=[-7, -4])}))
    if repair == "soothe":
        path = converge.soothe(base, chosen, [[0, -30, 40]], tmp_path)
    else:
        path = converge.sifted(chosen, base, {}, set(), {name}, tmp_path)
    rules = read(path)["folds"]
    effective = folded(rules, [name, "Edge1", "EdgeExtra"])
    assert effective[name] == dict(radius_mm=5, turn_deg=[-7, -4])
    assert rules["Edge*"] == effective["Edge1"] == effective["EdgeExtra"] == shared


class Loop:
    def __init__(self, root):
        self.root, self.calls = root, []
        write(root / "plan.json", {})
        write(root / "pose.json", {"cameras": {}})
        (root / "photo.jpg").write_bytes(b"test")

    def run(self, name, **extra):
        req = dict(images={"P": "photo.jpg"}, moves=[["pull"]], pictures=False, rounds=0)
        if "from" not in extra:
            req.update(plan="plan.json", cameras="pose.json")
        path = self.root / (name + ".json")
        write(path, dict(req, **extra))
        dest = self.root / name
        dest.mkdir()
        return converge.run(path, dest, self)

    def __call__(self, action, job, folder):
        self.calls.append(action)
        folder.mkdir()
        info = dict(status="PASS", issues=[])
        if action == "witness":
            info.update(lines=[], outline=[dict(photo="P", off_mm=4)])
        elif action == "pull":
            write(folder / "live.json", {})
            write(folder / "cameras.json", {})
            info["brief"] = dict(never_read=[dict(line="Roof")])
        else:
            assert action == "live"
        write(folder / "report.json", info)
        return info


@pytest.mark.parametrize("damage", ["missing", "broken", "changed", "manifest", "new cameras"])
def test_resume_remeasures_stale_artifacts_without_rebuilding(tmp_path, damage):
    loop = Loop(tmp_path)
    loop.run("first")
    opts = {"from": "first"}
    witness = tmp_path / "first/round0/witness/report.json"
    if damage == "missing":
        witness.rename(tmp_path / "saved.json")
    elif damage == "broken":
        witness.write_text("{")
    elif damage == "changed":
        witness.write_text('{"issues":[],"lines":[],"outline":[{"photo":"P","off_mm":0}]}')
    elif damage == "manifest":
        (tmp_path / "first/observations.json").write_text("{")
    else:
        write(tmp_path / "new.json", dict(cameras={"P": {}}))
        opts["cameras"] = "new.json"
    report = loop.run("resumed", **opts)
    assert loop.calls == ["live", "witness", "witness"]
    assert report["brief"]["best"]["outline_mm"] == 4
    assert Path(report["best"]["witness"]).parent == tmp_path / "resumed/round0"
    loop.run("third", **{"from": "resumed"})
    assert loop.calls.count("witness") == 2


def test_budget_excludes_a_sift_after_a_slow_build(tmp_path, monkeypatch):
    loop = Loop(tmp_path)
    monkeypatch.setattr(converge.time, "monotonic", lambda: 61 if loop.calls.count("witness") > 1 else 0)
    monkeypatch.setattr(converge.time, "time", lambda: 0)
    monkeypatch.setattr(converge, "won", lambda *args: pytest.fail("started sifting after timeout"))
    report = loop.run("slow", rounds=2, minutes=1, ridges=False)
    assert loop.calls == ["live", "witness", "pull", "live", "witness"]
    assert report["brief"]["never_read"] == [{"line": "Roof"}]
    assert read(tmp_path / "slow/rounds.json") == report["rounds"]


class Observed(Loop):
    """Tiny renderer, structure and strength artifacts with the actual directory layout."""

    def __call__(self, action, job, folder):
        if action in ("pull", "witness"):
            return super().__call__(action, job, folder)
        self.calls.append(action)
        folder.mkdir()
        info = dict(status="PASS", issues=[])
        if action == "live":
            info["structure"] = dict(roles={"Hood": "hood"})
            (folder / "finished.npz").write_bytes(b"mesh")
        elif action == "structure":
            info["opens"] = {"Hood": dict(least_room_mm=6)}
        elif action == "strength":
            write(folder / "turns.json", [dict(line="Belt", crowded=False, pieces=[turn(55, 5)])])
        elif action == "shots":
            if job.get("whole"):
                write(folder / "shots.json", dict(cameras={"P": {}}))
                (folder / "model-P.png").write_bytes(b"model")
        else:
            raise AssertionError(action)
        write(folder / "report.json", info)
        return info


@pytest.mark.parametrize("broken", ["strength/turns.json", "structure/report.json", "pictures/model-P.png"])
def test_resume_does_not_reuse_an_incomplete_measurement_set(tmp_path, broken):
    loop = Observed(tmp_path)
    opts = dict(moves=[["strength"]], pictures=True)
    loop.run("original", **opts)
    loop.run("ok", **{"from": "original"}, **opts)
    assert loop.calls.count("witness") == 1
    (tmp_path / "original/round0" / broken).rename(tmp_path / "gone")
    report = loop.run("again", **{"from": "ok"}, **opts)
    assert loop.calls.count("live") == 1
    assert loop.calls.count("witness") == loop.calls.count("strength") == loop.calls.count("structure") == 2
    assert report["brief"]["best"]["crease_deg"] == 5
    assert report["brief"]["best"]["opens"] is True


def test_an_untested_hinge_is_not_an_open_door(tmp_path):
    class Untested(Observed):
        def __call__(self, action, job, folder):
            if action != "structure":
                return super().__call__(action, job, folder)
            folder.mkdir()
            info = dict(status="REVIEW", issues=[dict(code="HINGE_UNTESTED", where="Hood", severity="REVIEW")], opens={})
            write(folder / "report.json", info)
            return info

    report = Untested(tmp_path).run("check")
    assert report["brief"]["best"]["opens"] is None
    assert report["status"] == "REVIEW"
    assert report["brief"]["left"][0]["what"] == "HINGE_UNTESTED"


def test_failed_outline_fallback_and_half_retry_retain_diagnostics(tmp_path):
    class Refused(Loop):
        def __call__(self, action, job, folder):
            if action != "pull":
                return super().__call__(action, job, folder)
            self.calls.append(action)
            info = dict(status="FAIL", issues=[])
            if folder.parent.name == "round1" and folder.name == "pull":
                info.update(brief=dict(never_read=[dict(line="Roof")]), issues=[dict(code="NO_HELD_VIEW")])
            return info

    loop = Refused(tmp_path)
    report = loop.run("failed", rounds=1)
    assert loop.calls.count("live") == 1
    assert [r["round"] for r in report["rounds"]] == ["0", "1", "1-half"]
    assert report["brief"]["never_read"] == [dict(line="Roof")]
    assert "NO_HELD_VIEW" in {i["code"] for i in report["issues"]}
