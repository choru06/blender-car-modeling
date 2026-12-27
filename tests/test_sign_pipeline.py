"""Regressions from the v2.27 review. No camera downloads or Blender state."""
from pathlib import Path
import json
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import adjust
import asset
import contact
import finish
import live
import preview_cache
import pull
import strength
import swing
import turn_check
from test_finish import plan, sheet


def dump(p, value):
    p.write_text(json.dumps(value), encoding="utf8")


def reading(a=-38., b=-38., model=1.5, unsure=1.):
    views = {k: dict(lacks_deg=v, unsure_deg=unsure) for k, v in zip("AB", (a, b)) if v is not None}
    return dict(line="Edge", mm=600, crowded=False, pieces=[
        dict(at_mm=300, model_deg=model, lacks_deg=a, unsure_deg=unsure, photos=len(views), views=views)
    ])


@pytest.mark.parametrize("kind, original, change", [("hollow", 1.5, -38.), ("ridge", -1.5, 38.)])
def test_direction_after_finishing(kind, original, change):
    data = dict(folds={"Edge": 2, "E*": 6})
    issues = []
    strength.propose([reading(change, change, original)], data, issues)
    assert not issues
    rule = live.folded(data["folds"], ["Edge"])["Edge"]
    assert rule["turn_kind"] == kind and rule["radius_mm"] == 6
    assert np.allclose(rule["turn_deg"], 7.1)
    slope = np.tan(np.radians(original / 2))
    P, Q, i = sheet(z=lambda x, y: 850. - slope * np.abs(y - 160))
    ed = [(i(a, 3), i(a + 1, 3)) for a in range(8)]
    L = np.stack([np.linspace(0, 320, 90), np.full(90, 160.), np.full(90, 850.)], 1)
    p = plan(P, Q, ["Side"] * len(Q), roll=ed, lines={"Edge": (ed, L)}, turn=7.1)
    m = dict(roll=(np.array(ed), np.ones(len(ed)), np.full(len(ed), 6.), None), on_line={e: ["Edge"] for e in ed})
    p.update(live.edge_book(m, pairs=[(i(a, 3), "Edge", a / 8) for a in range(9)], folds=data["folds"]))
    surface = finish.skin(p, dict(Edge=L), [["*", "paint"]], 3)
    curves = dict(Edge=surface["told"]["lines"].get("Edge", L))
    rows = turn_check.inspect(surface, curves, {"Edge": rule}, issues)
    assert not issues and rows[0]["status"] == "PASS"
    assert rows[0]["median_deg"] * np.sign(change) > 4.
    inverse = "ridge" if kind == "hollow" else "hollow"
    turn_check.inspect(surface, curves, {"Edge": dict(rule, turn_kind=inverse)}, issues)
    assert issues[0]["code"] == "TURN_REVERSED" and issues[0]["severity"] == "FAIL"


@pytest.mark.parametrize("row", [reading(b=38), reading(b=None), reading(unsure=40), dict(reading(), crowded=True), reading(a=0, b=0, model=0)])
def test_ambiguous(row):
    issues, spec = [], {"folds": {"E*": 14}}
    strength.propose([row], spec, issues)
    assert spec["folds"] == {"E*": 14} and issues[0]["code"] == "TURN_HELD"


@pytest.mark.parametrize("rule", [dict(turn_deg=6, turn_kind="ridge"), dict(step_mm=4, step_side="A")])
def test_preserve_explicit(rule):
    issues, spec = [], {"folds": {"E*": rule}}
    strength.propose([reading()], spec, issues)
    assert spec["folds"] == {"E*": rule} and issues


def test_view_aliases(tmp_path):
    cams, images = {}, {}
    for name, (x, data) in zip("ABCD", [(1, b"first"), (2, b"first"), (1, b"second"), (3, b"third")]):
        m = np.eye(4)
        m[0, 3] = x
        cams[name] = dict(matrix_world=m)
        images[name] = name + ".jpg"
        (tmp_path / images[name]).write_bytes(data)
    assert strength.distinct("AABCD", cams, images, tmp_path) == ["A", "D"]


def test_final_rail_preserves_junctions_and_cap():
    from master_fit import track_cuts

    class Plane:
        axes = (0, 2, 1)

        def project(self, uv, partial):
            assert partial
            y = np.full(len(uv), 850.)
            y[uv[:, 0] < 0] = np.nan
            return np.column_stack([uv[:, 0], y, uv[:, 1]])

    line = np.column_stack([np.arange(9) * 32., np.full(9, 849.), np.full(9, 600.)])
    original = line.copy()
    links = [("border", 0, "cut", .5)]
    curves = {"border": line[4:6].copy(), "cut": line}
    result = track_cuts(Plane(), curves, ["cut"], .5, links)
    assert not result["cut"]["applied"] and np.array_equal(line, original)
    result = track_cuts(Plane(), curves, ["cut"], 1., links)
    assert result["cut"]["applied"] and np.all(line[[1, 2, 6, 7], 1] == 850.)
    assert np.array_equal(line[[0, 3, 4, 5, 8]], original[[0, 3, 4, 5, 8]])
    assert np.array_equal(line[:, ::2], original[:, ::2])
    line[1, 0] = -1
    line[2, 1] -= .8
    saved = line.copy()
    result = track_cuts(Plane(), curves, ["cut"], 3.)
    assert result["cut"]["missed"] == 1 and np.array_equal(saved, line)


def test_turn_syntax():
    for signed in (-2, [-5, 0, 3], [0, -8, 0]):
        assert live.folded({"E": dict(turn_deg=signed)}, ["E"])["E"]["turn_deg"] == signed
    for kind in ("ridge", "hollow", "auto"):
        assert live.folded({"E": dict(turn_kind=kind, turn_deg=[0, 3])}, ["E"])["E"]["turn_kind"] == kind
        for negative in (-2, [1, -2]):
            with pytest.raises(ValueError):
                live.folded({"E": dict(turn_kind=kind, turn_deg=negative)}, ["E"])
    for bad in [dict(turn_kind="other", turn_deg=2), dict(turn_kind="ridge"), dict(turn_deg=[float("nan")]), dict(turn_deg=[], turn_kind="auto")]:
        with pytest.raises(ValueError):
            live.folded({"E": bad}, ["E"])


def test_strict_crossing():
    base = np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]])
    pierce = np.array([[[.1, .1, 1], [.1, .1, -1], [1., 1., 1.]]])
    assert contact.through(pierce, base)[0]
    assert not contact.through(pierce + [0, 0, 1], base)[0]
    assert not contact.through(base, base)[0]
    assert not contact.through(pierce * [1, 1, 1.e-7], base)[0]


def test_follows():
    roles = {"Hatch": "gate", "Glass": "rear_glass", "Roof": "roof"}
    touch = [["Glass", "Roof", "fixed", 700], ["Glass", "Hatch", "fixed", 20]]
    assert swing.groups(roles, touch)["gate"] == {"Hatch"}
    assert swing.groups(roles, touch, {"Glass": "gate"})["gate"] == {"Hatch", "Glass"}
    assert swing.groups(roles, touch[1:], {"Glass": "fixed"})["gate"] == {"Hatch"}
    for wrong in ({"Unknown": "gate"}, {"Glass": "bonnet"}, {"Hatch": "fixed"}):
        with pytest.raises(ValueError):
            swing.groups(roles, touch, wrong)


def test_asset_holds_assembly(tmp_path):
    dst = tmp_path / "out"
    dst.mkdir()
    (tmp_path / "Car.blend").write_bytes(b"")
    dump(tmp_path / "asset.json", dict(car="Car.blend"))
    for code in ("CANNOT_OPEN", "SHEET_CROSS", "TURN_REVERSED"):
        d = dst / code
        d.mkdir()
        dump(tmp_path / "report.json", dict(issues=[dict(code=code, severity="FAIL", where="p", action="fix")]))
        report = asset.run(tmp_path / "asset.json", d, None)
        assert not report["files"] and report["status"] == "FAIL" and report["issues"][0]["code"] == code


def test_external_inputs(tmp_path):
    dst = tmp_path / "cache"
    dst.mkdir()
    dump(tmp_path / "lines.json", {})
    master = tmp_path / "master"
    master.mkdir()
    (master / "skin.npz").write_bytes(b"geometry")
    spec = dict(lines="lines.json", surface={}, project_gaps=dict(master="master"))
    for k in ("certain", "rim", "metal"):
        f = tmp_path / (k + ".json")
        dump(f, {})
        spec["surface"][k] = f.name
        inp = tmp_path / "live.json"
        dump(inp, spec)
        key = preview_cache.key(inp)
        dump(f, {"a": 1})
        assert key and preview_cache.key(inp) != key
    moved = adjust.rebased(spec, tmp_path, dst)
    assert (dst / moved["project_gaps"]["master"]).resolve() == master


def test_preflight(tmp_path, monkeypatch):
    p = tmp_path / "live.json"
    dump(p, {})
    points = np.array([[0, 0, 0], [60, 0, 0], [60, 80, 0], [0, 80, 0]], float)
    lines = {f"L{i}": points[[i, (i+1) % 4]].copy() for i in range(4)}
    spec = dict(nodes=dict(zip("abcd", points.tolist())), panels={"Plate": [f"L{i}: {a} > {b}" for i, (a, b) in enumerate(zip("abcd", "bcda"))]})
    monkeypatch.setattr(live, "prepare", lambda *args: dict(spec=spec, C=lines))
    issues = []
    assert pull.preflight(p, issues) and not issues
    lines["L1"][:, 0] += 6
    assert not pull.preflight(p, issues)
    assert issues[0]["code"] == "PULL_LAYOUT" and "6 mm" in issues[0]["action"]
