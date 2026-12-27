"""The turn and drawing behind a saved converge score must still be the same."""

import json
from pathlib import Path

import numpy as np
import pytest

from test_loop_integration import Loop, measure, turn
import bite
import cage
import converge
import strength
from quality import read, result, write


def supported(at, deg, pairs=(("A", "B"),)):
    return dict(turn(at, deg), model_deg=6, views={v: {} for v in "ABC"}, view_pairs=pairs)


def test_short_last_section_can_move_but_an_interior_hole_stays_visible(tmp_path):
    def body(name, edge, deg, centres):
        return measure(tmp_path / name, None, lines=[dict(line="Door", edge_mm=edge)],
                       pieces=[supported(x, deg) for x in centres])

    old = body("old", 4, 9, [55, 165, 260])  # 300 mm, last span [220, 300)
    new = body("new", 1, 0, [55, 165, 262])  # 304 mm
    assert [round(converge.loss(m), 3) for m in (old, new)] == [1.125, .188]
    assert converge.judge(new, old)[0]
    hole = body("hole", 1, 0, [55, 275, 385])
    assert not converge.judge(hole, old)[0]


def test_turn_requires_the_same_independent_pair_in_each_section(tmp_path):
    old = measure(tmp_path / "old", 9, pieces=[supported(55, 9), supported(165, 9)])
    swapped = measure(tmp_path / "swapped", 1, pieces=[supported(55, 1), supported(165, 1, [["A", "C"]])])
    reversed_pair = measure(tmp_path / "reversed", 1, pieces=[supported(55, 1), supported(165, 1, [["B", "A"]])])
    assert not converge.judge(swapped, old)[0]
    assert converge.judge(reversed_pair, old)[0]
    assert not converge.calmer({"is": swapped}, {"is": old})
    assert converge.calmer({"is": reversed_pair}, {"is": old}) == {"Belt"}
    # One good section does not lend its support to another one.
    partial = measure(tmp_path / "partial", 1, pieces=[supported(55, 8), supported(165, 0, [])])
    assert partial["crease_deg"] == 8
    assert not converge.judge(partial, old)[0]


class TurnLoop(Loop):
    """Use the real overlap test and fold decision, with a fixed witness edge."""

    def __init__(self, root, overlap):
        super().__init__(root)
        self.overlap = overlap

    def __call__(self, action, job, folder):
        if action not in ("strength", "witness"):
            return super().__call__(action, job, folder)
        self.calls.append(action)
        folder.mkdir()
        issues = []
        info = dict(issues=issues)
        if action == "witness":
            info["lines"] = [dict(line="Door", edge_mm=.5)]
        else:
            first = Path(job["body"]).parent.name == "round0"
            shift = 4 - self.overlap[0 if first else 1]
            stations = np.r_[0:4, shift:shift + 4]
            rays = np.repeat([[1., 0, 0], [0, 1., 0]], 4, axis=0)
            deg = 12 if first else 0
            views, pairs = bite.view_support(np.array(list("AAAABBBB")), stations, rays,
                                            np.ones(8), np.full(8, deg), np.ones(8), np.full(5, 6.))
            assert set(views) == {"A", "B"}
            piece = dict(at_mm=55, photos=2, model_deg=6, lacks_deg=deg, unsure_deg=1,
                         views=views, view_pairs=pairs)
            if job.get("piece_mm") == 90:
                length = 258 if first else 262
                pieces = [dict(piece, at_mm=x) for x in (45, 135, (180 + length) // 2)]
            else:
                length, pieces = 110, [piece]
            row = dict(line="Belt", crowded=False, mm=length, pieces=pieces)
            plan = read(job["plan"]) if "plan" in job else {}
            strength.propose([row], plan, issues)
            write(folder / "turns.json", [row])
            if "plan" in job:
                write(folder / "live.json", plan)
        info["status"] = result(issues)
        write(folder / "report.json", info)
        return info


@pytest.mark.parametrize("overlap", [(3, 3), (4, 3), (4, 4)])
def test_three_shared_stations_cannot_earn_a_round_or_a_pass(tmp_path, overlap):
    loop = TurnLoop(tmp_path, overlap)
    opts = dict(moves=[["strength"]])
    report = loop.run("trial", rounds=1, **opts)
    start, end = report["rounds"]
    if overlap == (4, 4):
        assert end["kept"] and report["status"] == "PASS"
        assert [start["loss"], end["loss"]] == [.594, .094]
        return
    assert not end["kept"] and report["status"] == "REVIEW"
    assert end.get("crease_deg") is None
    if overlap == (3, 3):
        assert start["loss"] == end["loss"]
        assert [row["what"] for row in report["brief"]["left"]] == ["TURN_HELD"]
        resumed = loop.run("again", **{"from": "trial"}, **opts)
        assert resumed["status"] == "REVIEW" and loop.calls.count("witness") == 2


def test_resume_and_new_readings_share_the_configured_section_width(tmp_path):
    loop = TurnLoop(tmp_path, (4, 4))
    opts = dict(moves=[["strength"]], strength=dict(piece_mm=90))
    loop.run("original", **opts)
    report = loop.run("next", rounds=1, **{"from": "original"}, **opts)
    # 219 and 221 straddle a default 110 mm boundary but belong to the same 90 mm section.
    assert report["rounds"][1]["kept"] and loop.calls.count("witness") == 2


class DrawnLoop(Loop):
    def __init__(self, root):
        super().__init__(root)
        write(root / "live.json", dict(lines="lines.json", folds={"Belt": dict(turn_deg=9)}))
        write(root / "lines.json", dict(Belt=[[0, 0, 0], [300, 0, 1]]))

    def __call__(self, action, job, folder):
        self.calls.append(action)
        folder.mkdir()
        info = dict(status="PASS", issues=[])
        if action == "live":
            plan = read(job)
            points = read(job.parent / plan["lines"])["Belt"]
            info["height"] = abs(plan["folds"]["Belt"]["turn_deg"]) + points[-1][-1]
        else:
            assert action == "witness"
            height = read(Path(job["body"]) / "report.json")["height"]
            info.update(lines=[], outline=[dict(photo="P", off_mm=height)])
        write(folder / "report.json", info)
        return info


@pytest.mark.parametrize("change", ["turn", "lines", "replacement", "lines without observations"])
def test_resume_builds_the_edited_plan_even_with_zero_rounds(tmp_path, change):
    loop = DrawnLoop(tmp_path)
    initial = loop.run("first", plan="live.json")
    opts = {"from": "first"}
    if change.startswith("lines"):
        (tmp_path / "lines.json").write_text(json.dumps(dict(Belt=[[0, 0, 0], [300, 0, 7]])))
        if change.endswith("without observations"):
            (tmp_path / "first/observations.json").write_text("{")
    else:
        plan = read(tmp_path / "live.json")
        plan["folds"]["Belt"]["turn_deg"] = -15
        if change == "replacement":
            opts["plan"] = "replacement.json"
        (tmp_path / opts.get("plan", "live.json")).write_text(json.dumps(plan))
    resumed = loop.run("resumed", **opts)
    assert initial["brief"]["best"]["outline_mm"] == 10
    assert resumed["brief"]["best"]["outline_mm"] == 16
    assert "rebuilt" in resumed["rounds"][0]["why"]
    assert Path(resumed["best"]["body"]) == tmp_path / "resumed/round0/body"
    assert read(tmp_path / "first/best/live.json")["folds"]["Belt"]["turn_deg"] == 9
    same = loop.run("same", **{"from": "resumed"})
    assert same["best"]["body"] == resumed["best"]["body"]
    assert loop.calls == ["live", "witness"] * 2


@pytest.mark.parametrize("changed", ["net.npz", "rim.json", "photo.jpg"])
def test_shared_inputs_hashed_once_per_run_and_rechecked_on_resume(tmp_path, monkeypatch, changed):
    loop = TurnLoop(tmp_path, (4, 4))
    donor = tmp_path / "donor"
    donor.mkdir()
    (donor / "net.npz").write_bytes(b"net")
    write(donor / "rim.json", [])
    write(donor / "photos.json", dict(images={"P": "../photo.jpg"}))
    write(tmp_path / "live.json", dict(net=[donor], surface=dict(rim=donor / "rim.json"),
                                       paint=dict(images=donor / "photos.json")))
    hashed, real = [], converge.file_id

    def count(path):
        hashed.append(Path(path))
        return real(path)

    monkeypatch.setattr(converge, "file_id", count)
    opts = dict(moves=[["strength"]])
    trial = loop.run("trial", plan="live.json", rounds=1, **opts)
    assert trial["rounds"][1]["kept"]
    path = (tmp_path if changed == "photo.jpg" else donor) / changed
    assert hashed.count(path) == 1
    path.write_bytes(b"[0]")
    again = loop.run("again", **{"from": "trial"}, **opts)
    assert hashed.count(path) == 2
    assert Path(again["best"]["body"]) == tmp_path / "again/round0/body"


def test_unverified_old_plan_cannot_certify_the_retained_body(tmp_path):
    loop = Loop(tmp_path)
    loop.run("first")
    path = tmp_path / "first/best.json"
    saved = read(path)
    saved.pop("plan_sources")
    path.write_text(json.dumps(saved))
    loop.run("resumed", **{"from": "first"})
    assert loop.calls == ["live", "witness"] * 2


@pytest.mark.parametrize("action, source", [("live", "lines.json"), ("witness", "live.json"),
                                            ("witness", "photo.jpg"), ("witness", "pose.json")])
def test_mid_build_change_cannot_certify_a_different_plan(tmp_path, action, source):
    class Changing(DrawnLoop):
        def __call__(self, stage, job, folder):
            report = super().__call__(stage, job, folder)
            if stage == action:
                path = self.root / source
                if source == "lines.json":
                    path.write_text(json.dumps(dict(Belt=[[0, 0, 0], [300, 0, 7]])))
                else:
                    path.write_bytes(path.read_bytes() + b" ")
            return report

    with pytest.raises(ValueError, match="changed"):
        Changing(tmp_path).run("during", plan="live.json")
    assert not (tmp_path / "during/best.json").exists()
    assert not (tmp_path / "during/report.json").exists()


@pytest.mark.parametrize("layout", ["custom.json", "plain", "hatch"])
def test_export_and_reopen_layout(tmp_path, layout):
    loop = DrawnLoop(tmp_path)
    plan = dict(read(tmp_path / "live.json"), layout=layout)
    if layout != "hatch":
        write(tmp_path / layout, dict(nodes={"Left": [10, 20, 30]}, panels={"Side": []}))
    (tmp_path / "live.json").write_text(json.dumps(plan))
    first = loop.run("first", plan="live.json")
    moved = Path(first["best"]["plan"])
    actual = cage.merge(read(moved), moved.parent)
    original = cage.merge(plan, tmp_path)
    assert (actual["nodes"], actual["panels"]) == (original["nodes"], original["panels"])
    if layout == "hatch":
        assert read(moved)["layout"] == layout
    again = loop.run("again", **{"from": "first"}, plan=str(moved))
    assert again["brief"]["best"] == first["brief"]["best"]
    assert loop.calls == ["live", "witness"] * 2


def test_an_edited_trial_cannot_replace_the_earlier_checkpoint(tmp_path):
    class Changing(TurnLoop):
        def __call__(self, stage, job, folder):
            result = super().__call__(stage, job, folder)
            if stage == "live" and folder.parent.name == "round1":
                job.write_bytes(job.read_bytes() + b" ")
            return result

    loop = Changing(tmp_path, (4, 4))
    result = loop.run("guard", rounds=1, moves=[["strength"]])
    assert not result["rounds"][1]["kept"] and "changed" in result["rounds"][1]["why"]
    assert result["status"] != "PASS"
    assert Path(read(tmp_path / "guard/best.json")["body"]) == tmp_path / "guard/round0/body"
