"""Direction is the same in the sheet solve, the edge plan and the finished metal."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import direct
import finish
import form
import live
import sheets
import turn_check
import turn_profile
from quality import write
from test_finish import plan, sheet
from test_form import side
from test_rules import corner_body


def edge_plan(slope, folds):
    P, Q, i = sheet(z=lambda x, y: 850. - slope * np.abs(y - 160))
    edges = [(i(a, 3), i(a + 1, 3)) for a in range(8)]
    line = np.stack([np.linspace(0, 320, 90), np.full(90, 160.), np.full(90, 850.)], 1)
    m = dict(points=P, quads=Q, on_line={e: ["Edge"] for e in edges},
             roll=(np.array(edges), np.ones(8), np.full(8, 6.), None))
    control = plan(P, Q, ["Side"] * len(Q), roll=edges, lines={"Edge": (edges, line)})
    control.update(live.edge_book(m, pairs=[(i(a, 3), "Edge", a / 8) for a in range(9)], folds=folds))
    return control, line


@pytest.mark.parametrize("slope,rule,sign", [
    (.025, dict(turn_deg=-8), -1), (-.025, dict(turn_deg=8), 1),
    (.025, dict(turn_kind="hollow", turn_deg=8), -1), (-.025, dict(turn_kind="ridge", turn_deg=8), 1),
    (-.025, dict(turn_kind="auto", turn_deg=8), -1), (.025, dict(turn_kind="auto", turn_deg=8), 1),
])
def test_signed_finish_and_audit(slope, rule, sign):
    control, line = edge_plan(slope, {"Edge": "soft", "E*": rule})
    np.testing.assert_allclose(control["turn_deg"], 8. * sign)
    surface = finish.skin(control, {"Edge": line}, [["*", "paint"]], 3)
    curves = {"Edge": surface["told"]["lines"].get("Edge", line)}
    issues = []
    audit = turn_check.inspect(surface, curves, {"Edge": dict(turn_deg=sign * 8)}, issues)
    assert not issues and audit[0]["status"] == "PASS" and sign * audit[0]["median_deg"] > 4
    turn_check.inspect(surface, curves, {"Edge": dict(turn_deg=-sign * 8)}, issues)
    assert issues[0]["code"] == "TURN_REVERSED"


def test_auto_is_independent_of_traversal_and_mirrored_winding():
    P, Q, i = sheet(z=lambda x, y: .12 * np.abs(y - 160))
    edges = [(i(a, 3), i(a + 1, 3)) for a in range(8)]
    rule = dict(turn_kind="auto", turn_deg=[0, 9, 0], radius_mm=8)
    for X, q in ((P, Q), (P * [1, -1, 1], Q[:, ::-1])):
        for run in (edges, [(b, a) for a, b in reversed(edges)]):
            assert turn_profile.automatic(rule, X, q, run) == dict(turn_deg=[0, -9, 0], radius_mm=8)
    assert rule["turn_deg"] == [0, 9, 0] and rule["turn_kind"] == "auto"


def test_a_native_inflection_is_checked_at_each_station():
    goal = [-12, -10, 0, 10, 12]
    control, line = edge_plan(0., {"Edge": dict(turn_deg=goal)})
    surface = finish.skin(control, {"Edge": line}, [["*", "paint"]], 3)
    curves = {"Edge": surface["told"]["lines"].get("Edge", line)}
    issues = []
    row = turn_check.inspect(surface, curves, {"Edge": dict(turn_deg=goal)}, issues)[0]
    assert row["kind"] == "mixed" and row["status"] == "PASS" and row["matching"] == row["samples"]
    assert not issues
    turn_check.inspect(surface, curves, {"Edge": dict(turn_deg=[-d for d in goal])}, issues)
    assert issues[0]["code"] == "TURN_REVERSED"


def test_mirrored_chain_does_not_consume_the_first_half_of_a_profile():
    P, _, Q, owner, on, _ = corner_body()
    P = np.c_[-P[:, 1], P[:, 0] + 900, P[:, 2]]
    normals = np.cross(P[Q[:, 2]] - P[Q[:, 0]], P[Q[:, 3]] - P[Q[:, 1]])
    n = len(P)
    model = SimpleNamespace(P0=np.vstack([P, P * [1, -1, 1]]), quads=Q, belongs=owner)
    seq = on["Edge"]
    joined = [i + n for i in seq[:0:-1]] + seq
    goals = sheets.Sheets.asked(model, {"Edge": joined}, {"Edge": dict(turn_deg=[-8, 8])}, normals)
    assert goals[seq[1]][-1] < -6 and goals[seq[-2]][-1] > 6


def test_weak_named_goal_still_requires_review():
    P, Q, _ = sheet()
    surface = dict(points=P, quads=Q, kind=np.zeros(len(Q), int))
    issues = []
    rows = turn_check.inspect(surface, {}, {"Edge": dict(turn_deg=0, turn_kind="hollow")}, issues)
    assert rows[0]["kind"] == "hollow" and issues[0]["code"] == "TURN_UNCONFIRMED"


@pytest.mark.parametrize("native,named", [(-8, 9), ([-8, 0], [0, 9])])
def test_native_and_named_requests_on_the_same_edge_cannot_disagree(native, named):
    m = dict(on_line={(0, 1): {"Side", "Edge"}}, roll=([], [], [], None))
    pairs = [(v, n, v) for n in ("Side", "Edge") for v in (0, 1)]
    with pytest.raises(ValueError, match="Opposite signed creases"):
        live.edge_book(m, pairs=pairs, folds=dict(Side=dict(turn_deg=native), Edge=dict(turn_kind="ridge", turn_deg=named)))


@pytest.mark.parametrize("kind, expected", [("ridge", 1), ("hollow", -1)])
def test_opposing_sheet_evidence_is_reported_without_changing_the_request(kind, expected):
    P, _, Q, owner, on, W = corner_body()
    if expected < 0:
        Q = Q[:, ::-1]
    folds = {"E*": dict(turn_kind=kind, turn_deg=[0, 12, 0], radius_mm=7)}
    model = sheets.Sheets(P, Q, owner, on, W, folds, set(), (), dict(sheets={"Top": ["Top"], "Side": ["Side"]}))
    saved, model.bend = model.bend, {}
    model.fit()
    model.bend = saved
    assert not model.right_way(folds)
    assert set(folds) == {"E*"} and folds["E*"]["turn_deg"] == [0, 12, 0]
    assert all(entry[-1] * expected > 0 for entry in model.bend.values())
    issues = []
    live.turn_issues(dict(turn_conflicts=model.turn_conflicts), issues)
    assert len(issues) == 1 and issues[0]["code"] == "TURN_DIRECTION_CONFLICT"
    assert issues[0]["asked_deg"] * expected > 0 and issues[0]["metal_deg"] * expected < 0
    pairs = [(v, n, u) for n, run in on.items() for v, u in zip(run, np.linspace(0, 1, len(run)))]
    turned = direct.Turned(P, Q, pairs, np.ones(len(P)), folds, model, set())
    assert turned.report["Edge"]["asked_deg"] == [0, expected * 12, 0]


@pytest.mark.parametrize("chart", ["flat", "side"])
def test_form_uses_outward_normal_and_last_matched_rule(chart):
    P, Q, on, W, _ = side(bend=.15)
    for q in (Q, Q[:, ::-1]):
        folds = {"Mid": dict(turn_deg=7), "M*": dict(turn_kind="hollow", turn_deg=7)}
        model = form.Mold(P, q, ["Door"] * len(q), on, W, {"Side": dict(over=chart, panels=["Door"])}, folds, set())
        f = model.made["Side"]
        normals = np.cross(P[q[:, 2]] - P[q[:, 0]], P[q[:, 3]] - P[q[:, 1]])
        outward = np.sign(normals.sum(0) @ f.chart.R[2])
        assert model.data["Side"]["said"][0][f.n0] * outward == pytest.approx(np.tan(np.radians(7)))


@pytest.mark.parametrize("rule,code,target,sign", [
    (dict(turn_deg=10, turn_kind="hollow"), "TURN_DIRECTION_CONFLICT", -10., -1),
    (dict(turn_deg=-10), "TURN_WRITTEN_WRONG_WAY", 10., 0),
])
def test_live_cage_reports_the_actual_decision(tmp_path, rule, code, target, sign):
    points = dict(a=[-500, 0, 1300], b=[500, 0, 1300], c=[500, 600, 1200], d=[-500, 600, 1200],
                  e=[500, 800, 600], f=[-500, 800, 600])
    paths = dict(Roof="ab", Rear1="bc", Edge="dc", Front1="ad", Rear2="ce", Low="fe", Front2="df")
    write(tmp_path / "lines.json", {n: np.linspace(points[a], points[b], 21) for n, (a, b) in paths.items()})
    panels = dict(Top=["Roof: a > b", "Rear1: b > c", "Edge: c > d", "Front1: d > a"],
                  Side=["Edge: d > c", "Rear2: c > e", "Low: e > f", "Front2: f > d"])
    spec = dict(lines="lines.json", nodes=points, panels=panels, even_mm=100, rules=False,
                surface=dict(sheets={"Top": ["Top"], "Side": ["Side"]}, finer=0),
                folds={"Edge": dict(rule, radius_mm=6)})
    report = live.run(tmp_path / "input.json", tmp_path, None, spec=spec, cage_only=True)
    assert {issue["code"] for issue in report["issues"] if issue["code"].startswith("TURN_")} == {code}
    assert spec["folds"]["Edge"] == dict(rule, radius_mm=6)
    with np.load(tmp_path / "plan.npz") as data:
        assert len(data["turn_deg"]) > 0 and (data["turn_sign"] == sign).all()
        np.testing.assert_allclose(data["turn_deg"], target)
