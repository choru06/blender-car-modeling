"""Signed character lines through ridge layout, kept nets and mirror finishing."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import finish
import live
import sheets
from quality import write
from test_finish import plan, sheet


def test_ridge_keeps_its_signed_profile_and_crown_on_a_saved_net(tmp_path):
    points = dict(a=[-400, 0, 1200], b=[400, 0, 1200], c=[400, 600, 1180], d=[-400, 600, 1180])
    paths = dict(Mid="ab", Back="bc", Rail="dc", Front="ad")
    write(tmp_path / "lines.json", {n: np.linspace(points[a], points[b], 21) for n, (a, b) in paths.items()})
    ridge = dict(panel="Roof", points_mm=np.linspace([0, 50, 1210], [0, 550, 1192], 15).tolist())
    rule = dict(turn_kind="ridge", turn_deg=[2, 8], radius_mm=12)
    spec = dict(lines="lines.json", nodes=points, rules=False, even_mm=100, surface=dict(crown=["Roof"], finer=0),
                panels=dict(Roof=["Mid: a > b", "Back: b > c", "Rail: c > d", "Front: d > a"]),
                ridges=dict(Press=ridge), folds=dict(Press=rule))
    first = live.run(tmp_path / "input.json", tmp_path, None, spec=spec, cage_only=True)
    assert first["ridges"][0]["panels"] == ["Roof", "Roof_Press"]
    assert set(spec["panels"]) == {"Roof"}
    smooth = live.prepare(dict(spec, folds={}, surface=dict(bowls=["Roof"])), tmp_path)
    assert smooth["spec"]["folds"]["Press"] == {"radius_mm": 40.0}
    assert set(smooth["spec"]["surface"]["bowls"]) == {"Roof", "Roof_Press"}
    changed = dict(rule, turn_kind="hollow")
    state = live.prepare(dict(spec, net="net.npz", folds={"Press": changed}), tmp_path)
    assert set(state["spec"]["surface"]["crown"]) == {"Roof", "Roof_Press"}
    model, _ = live.shape(state)
    assert model["nets_told"][0]["stayed"]
    assert model["resolved_folds"]["Press"] == changed
    pairs, _ = live.bind(model, state["C"])
    book = live.edge_book(model, pairs=pairs, folds=model["resolved_folds"])
    assert len(book["turn_sign"]) and (book["turn_sign"] == -1).all()
    assert (book["turn_deg"] < 0).all()
    with np.load(tmp_path / "plan.npz") as saved:
        np.testing.assert_array_equal(model["quads"], saved["quads"])
        assert len(saved["turn_sign"]) and (saved["turn_sign"] == 1).all()
        np.testing.assert_allclose(np.sort(saved["turn_deg"].ravel())[[0, -1]], [2, 8], atol=.1)


def test_finish_preserves_endpoints_when_mirroring_and_sorting(monkeypatch):
    P, Q, i = sheet(nx=7, ny=5, y0=0)
    # The centre id sorts after its neighbour but before the mirrored neighbour.
    order = np.arange(len(P))
    order[[i(3, 0), i(3, 1)]] = order[[i(3, 1), i(3, 0)]]
    P, Q = P[order], order[Q]
    edge = (order[i(3, 0)], order[i(3, 1)])
    line = P[list(edge)]
    control = plan(P, Q, ["Roof"] * len(Q), roll=[edge], lines={"Press": ([edge], line)})
    model = dict(on_line={edge: {"Press"}}, roll=([edge], [1.], [6.], None))
    pairs = [(v, "Press", t) for t, v in enumerate(edge)]
    control.update(live.edge_book(model, pairs=pairs, folds={"Press": dict(turn_kind="hollow", turn_deg=[3, 9])}))
    seen = []
    beside_lines = finish.beside_lines

    def capture(X, *args):
        rows = beside_lines(X, *args)
        for v, _, _, degrees, _, sign in rows:
            seen.append((X[v, 1], degrees, sign))
        return rows

    monkeypatch.setattr(finish, "beside_lines", capture)
    finish.skin(control, {"Press": line}, [["*", "paint"]], level=2)
    y, degrees, sign = seen[0]
    assert y.min() < 0 < y.max() and (sign == -1).all()
    np.testing.assert_allclose(degrees[np.abs(y) < 1e-6], [-3., -3.])
    np.testing.assert_allclose(degrees[[np.argmin(y), np.argmax(y)]], [-9., -9.])


def test_fade_starts_at_the_centre_on_both_sides_and_survives_finishing():
    P, Q, i = sheet(nx=7, ny=6, y0=0)
    centre = set(np.flatnonzero(P[:, 1] == 0))
    twin = np.arange(len(P))
    right = P[:, 1] > 0
    twin[right] = len(P) + np.arange(right.sum())
    P = np.vstack([P, P[right] * [1, -1, 1]])
    Q = np.vstack([Q, twin[Q[:, ::-1]]])
    owner = np.where(P[Q, 0].mean(1) < 120, "Front", "Back")
    seq = [i(3, k) for k in range(6)]
    run = [v for k in seq for v in sorted({k, twin[k]})]
    on = live.strands(P, {"Press": run}, np.sign(P[:, 1]), centre)
    folds = {"Press": dict(turn_deg=8, turn_kind="hollow", fade_mm=[80, 0])}
    model = sheets.Sheets(P, Q, owner, on, {}, folds, centre, spec=dict(sheets={"Front": ["Front"], "Back": ["Back"]}))
    np.testing.assert_allclose([model.bend[v][-1] for v in seq[:-1]], [0, -4, -8, -8, -8])
    np.testing.assert_allclose([model.edge[v] for v in on["Press"]], [1, 1, 1, 1, .5, 0, .5, 1, 1, 1, 1])
    rules = live.finish_folds(folds, {"Press": P[seq]})
    m = dict(on_line={e: {"Press"} for e in zip(seq, seq[1:])}, roll=([], [], [], None))
    book = live.edge_book(m, pairs=[(v, "Press", k / 5) for k, v in enumerate(seq)], folds=rules)
    np.testing.assert_allclose(book["turn_deg"][:3], [[0, -4], [-4, -8], [-8, -8]])
    assert folds["Press"]["turn_deg"] == 8
    folds["Press"]["turn_deg"] = [3, 9]
    assert live.finish_folds(folds, {"Press": P[seq]}) == folds


def test_joint_check_uses_signed_endpoints_even_when_the_second_line_runs_backwards():
    lines = dict(Door=np.linspace([0, 800, 900], [300, 800, 900], 21),
                 Quarter=np.linspace([600, 800, 900], [304, 800, 900], 21))
    rules = dict(Door=dict(turn_kind="hollow", turn_deg=[4, 12]), Quarter=dict(turn_deg=[2, -12]))
    assert not live.turn_breaks(lines, rules)
    rules["Quarter"] = dict(turn_kind="ridge", turn_deg=[2, 12])
    assert live.turn_breaks(lines, rules)[0]["deg"] == [-12, 12]
