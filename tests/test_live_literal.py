"""Fold patterns are resolved once, even for line names that look like globs."""
from glob import escape
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import live
import sheets
import strength
from quality import write


def edge_book(names, folds):
    model = dict(on_line={(0, 1): {names[0]}, (2, 3): {names[1]}}, roll=([], [], [], None))
    pairs = [(2 * i + t, n, t) for i, n in enumerate(names) for t in (0, 1)]
    return live.edge_book(model, pairs=pairs, folds=folds)


@pytest.mark.parametrize("name", ["Door[1]", "Door?", "Door*", "DoorPanel"])
def test_measured_profile_stays_on_its_own_edge(name):
    names = [name, "Door1"]
    views = {v: dict(lacks_deg=12., unsure_deg=1.) for v in "AB"}
    piece = dict(at_mm=300, model_deg=6., lacks_deg=12., unsure_deg=1., photos=2, views=views)
    row = dict(line=name, mm=600, crowded=False, pieces=[piece])
    plan, issues = {}, []
    strength.propose([row], plan, issues)
    assert not issues
    resolved = live.folded(plan["folds"], names)
    assert set(resolved) == {name}
    for rules in (plan["folds"], resolved, live.finish_folds(resolved, {})):
        book = edge_book(names, rules)
        np.testing.assert_array_equal(book["turn_edge"], [[0, 1]])
        np.testing.assert_allclose(book["turn_deg"], [[14.5, 14.5]])
        np.testing.assert_array_equal(book["turn_sign"], [1])


def test_raw_bracket_pattern_still_selects_the_plain_name():
    names = ["Door1", "Door[1]"]
    raw = {"Door*": dict(turn_deg=[4, 8]), "Door[1]": dict(turn_kind="hollow", turn_deg=7)}
    for rules in (raw, live.folded(raw, names)):
        book = edge_book(names, rules)
        np.testing.assert_array_equal(book["turn_edge"], [[0, 1], [2, 3]])
        np.testing.assert_allclose(book["turn_deg"], [[-7, -7], [4, 8]])


def test_one_sheet_correction_cannot_override_another_named_direction():
    names = ["Door*", "Door1"]
    named = dict(turn_kind="hollow", turn_deg=17)
    rules = live.folded({escape(names[0]): dict(turn_deg=-10), "Door1": named}, names)
    model = SimpleNamespace(turns=lambda: dict.fromkeys(range(4), 30.),
                            real={v: {names[v // 2]} for v in range(4)},
                            bend={v: (0, 0, 0, 0, 0, [-10, -17][v // 2]) for v in range(4)})
    patterns = rules.patterns()
    corrections = sheets.Sheets.right_way(model, patterns)
    assert corrections == {"Door*": 30.}
    assert patterns[escape("Door*")]["turn_deg"] == 10. and "Door*" not in patterns
    assert patterns["Door1"] == named
    assert model.turn_conflicts == {"Door1": [-17., 30.]}


def test_joint_check_matches_resolved_lines_literally():
    lines = {"Door[1]": np.linspace([0, 800, 900], [300, 800, 900], 21),
             "Door1": np.linspace([0, 700, 900], [300, 700, 900], 21),
             "Quarter": np.linspace([304, 800, 900], [600, 800, 900], 21)}
    resolved = live.folded({escape("Door[1]"): dict(turn_kind="hollow", turn_deg=[4, 12]),
                            "Quarter": dict(turn_deg=12)}, lines)
    joint, = live.turn_breaks(lines, resolved)
    assert joint["lines"] == ["Door[1]", "Quarter"] and joint["deg"] == [-12, 12]


def test_ridge_layout_keeps_a_literal_fold_separate_from_an_authored_glob(tmp_path):
    points = dict(a=[-400, 0, 1200], b=[400, 0, 1200], c=[400, 600, 1180], d=[-400, 600, 1180])
    paths = dict(Mid="ab", Back="bc", Door1="dc", Front="ad")
    write(tmp_path / "lines.json", {n: np.linspace(points[a], points[b], 21) for n, (a, b) in paths.items()})
    ridge = dict(panel="Roof", points_mm=np.linspace([0, 50, 1210], [0, 550, 1192], 15).tolist())
    rule = dict(turn_kind="ridge", turn_deg=[2, 8])
    spec = dict(lines="lines.json", nodes=points, rules=False,
                panels=dict(Roof=["Mid: a > b", "Back: b > c", "Door1: c > d", "Front: d > a"]),
                ridges={"Door[1]": ridge}, folds={"Door[1]": "firm", escape("Door[1]"): rule})
    state = live.prepare(spec, tmp_path)
    resolved = live.folded(state["spec"]["folds"], state["C"])
    assert resolved["Door1"] == dict(radius_mm=10)
    assert resolved["Door[1]"] == dict(rule, radius_mm=40)


@pytest.mark.parametrize("name", ["Door[1]", "DoorPanel"])
def test_sheet_correction_and_saved_plan_agree_on_the_line(tmp_path, name):
    points = dict(a=[-500, 0, 1300], b=[500, 0, 1300], c=[500, 600, 1200], d=[-500, 600, 1200],
                  e=[500, 800, 600], f=[-500, 800, 600])
    paths = {"Roof": "ab", "Rear1": "bc", name: "dc", "Front1": "ad", "Rear2": "ce", "Door1": "fe", "Front2": "df"}
    write(tmp_path / "lines.json", {n: np.linspace(points[a], points[b], 21) for n, (a, b) in paths.items()})
    panels = dict(Top=["Roof: a > b", "Rear1: b > c", f"{name}: c > d", "Front1: d > a"],
                  Side=[f"{name}: d > c", "Rear2: c > e", "Door1: e > f", "Front2: f > d"])
    spec = dict(lines="lines.json", nodes=points, panels=panels, even_mm=100, rules=False,
                surface=dict(sheets={"Top": ["Top"], "Side": ["Side"]}, finer=0),
                folds={escape(name): dict(turn_deg=-10, radius_mm=6)})
    report = live.run(tmp_path / "input.json", tmp_path, None, spec=spec, cage_only=True)
    assert [i["where"] for i in report["issues"] if i["code"] == "TURN_WRITTEN_WRONG_WAY"] == [name]
    with np.load(tmp_path / "plan.npz") as saved:
        own = {(a, b) for a, b, k in saved["on_edge"] if saved["on_name"][k] == name}
        assert own and set(map(tuple, saved["turn_edge"])) == own
        np.testing.assert_allclose(saved["turn_deg"], 10.)
    assert spec["folds"][escape(name)]["turn_deg"] == -10
