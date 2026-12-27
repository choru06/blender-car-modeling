"""Few clicks give a whole line, and line commands leave nothing loose."""

from pathlib import Path
import json, sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import edit, live, wire
from quality import project, projection
from test_trace import CORNERS, studio  # noqa: F401


def plate(y=855.0):
    """A present body that is a little wrong in depth"""
    x, z = np.meshgrid(np.linspace(-1000, 1000, 41), np.linspace(200, 1100, 31))
    P = np.c_[x.ravel(), np.full(x.size, y), z.ravel()]
    i = np.arange(x.size).reshape(x.shape)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    return P, np.vstack([np.c_[a, c, b], np.c_[a, d, c]])


def off(X, truth):
    return np.array([edit.near(np.asarray(truth, float), p)[1] for p in X])


def go(root, cams, name, **spec):
    P, tri = plate()
    np.savez(root / "skin.npz", points=P, tri=tri)
    (root / "cams.json").write_text(json.dumps(dict(cameras=cams)))
    (root / f"{name}.json").write_text(json.dumps(dict(cameras="cams.json", images={n: n + ".png" for n in cams}, body="skin.npz", **spec)))
    (root / name).mkdir()
    r = wire.run(root / f"{name}.json", root / name)
    return r, {k: np.array(v) for k, v in json.loads((root / name / "lines.json").read_text()).items()}


def test_four_clicks_give_a_rounded_opening(studio):  # noqa: F811
    root, truth, bar, _, cams = studio
    rng = np.random.default_rng(4)
    see = lambda n, X: (project(projection(cams[n]), np.asarray(X, float) / 1000) + rng.normal(0, 1.0, (len(X), 2))).tolist()
    mid = np.array([(np.array(CORNERS[i]) + CORNERS[(i + 1) % 4]) / 2 for i in range(4)])
    r, L = go(root, cams, "a", wires={"Opening": dict(photo="B", clicks=see("B", np.vstack([[mid[i], truth[np.linalg.norm(truth - CORNERS[(i + 1) % 4], axis=1).argmin()]] for i in range(4)])), closed=True),
                                      "Bar": dict(photo="B", edge="gap", clicks=see("B", [[-850, 840, 1000], [850, 840, 1000]]))})  # fmt: skip
    row = {w["line"]: w for w in r["wires"]}
    assert len(row["Opening"]["agrees"]) >= 2
    e = off(L["Opening"], truth)
    assert np.median(e) < 6 and e.max() < 22, (np.median(e), e.max())
    e = np.abs(L["Bar"][:, 1:] - [840, 1000])
    assert np.median(e[:, 0]) < 5 and np.median(e[:, 1]) < 3
    turn = np.diff(L["Bar"], axis=0)
    turn /= np.linalg.norm(turn, axis=1)[:, None]
    assert (turn[1:] * turn[:-1]).sum(1).min() > 0.999, "A traced line never shakes"


def test_the_same_part_clicked_twice_finds_its_depth_behind_a_lens(studio):  # noqa: F811
    root, _, bar, _, cams = studio
    see = lambda n, X: project(projection(cams[n]), np.asarray(X, float) / 1000).tolist()
    _, L = go(root, cams, "b", wires={"Bar": dict(photo="A", edge="gap", clicks=see("A", [[-800, 840, 1000], [800, 840, 1000]]), also={"D": see("D", [[-800, 840, 1000], [800, 840, 1000]])})})
    assert abs(np.median(L["Bar"][:, 1]) - 840) < 4


def test_search_proposes_only_what_is_not_drawn(studio):  # noqa: F811
    root, truth, bar, post, cams = studio
    (root / "have.json").write_text(json.dumps({"Opening": truth.tolist()}))
    r, L = go(root, cams, "c", lines="have.json", find=dict(views=3, min_mm=200))
    assert any(np.median(off(X, bar)) < 25 for X in L.values()) and any(np.median(off(X, post)) < 25 for X in L.values())
    assert all(np.median(off(X, truth)) > 9 for X in L.values())


def arc(a, b, lift=0.0, n=40):
    t = np.linspace(0, 1, n)[:, None]
    return np.array(a, float) + (np.array(b, float) - a) * t + np.array([0, 0, 4 * lift]) * t * (1 - t)


def test_commands_connect_and_take_neighbours_along():
    C = dict(Belt=arc([0, 800, 900], [1000, 800, 900], 10), Door=arc([500, 800, 910], [500, 820, 300]), Crease=arc([100, 810, 600], [430, 812, 600], 5))
    assert [r["end"] for r in edit.loose(C, {"Belt@*": "test", "Door@end": "test"})] == ["Crease@end", "Crease@start"]
    rows = edit.apply(C, [dict(op="connect", line="Crease@end", to="Door"), dict(op="move", line="Belt", by_mm=[0, 0, 20])])
    assert rows[0]["how"] == "extend" and edit.near(C["Door"], C["Crease"][-1])[1] < 0.5
    d = np.diff(C["Crease"], axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    assert (d[1:] * d[:-1]).sum(1).min() > 0.98, "An extension goes on without a kink"
    assert rows[1]["took_along"] == ["Door"] and edit.near(C["Belt"], C["Door"][0])[1] < 0.5
    assert [r["end"] for r in edit.loose(C, {"Belt@*": "test", "Door@end": "test", "Crease@start": "test"})] == []


def test_commands_refuse_nonsense():
    C = dict(A=arc([0, 800, 900], [500, 800, 900]), B=arc([0, 800, 300], [500, 800, 300]))
    for bad in (dict(op="connect", line="A@end", to="B"), dict(op="connect", line="A", to="B"), dict(op="drag", line="A"), dict(op="move", line="A", by=[1, 0, 0])):
        with pytest.raises(ValueError):
            edit.apply(C, [bad])


def test_a_one_sided_line_reaches_the_mirrored_neighbour():
    C = dict(Edge=arc([1900, 200, 400], [1900, 500, 420]), Cover=arc([1900, -350, 520], [1900, -350, 430]))
    edit.apply(C, [dict(op="connect", line="Cover@end", to="Edge")])
    assert C["Cover"][-1, 1] < -340 and abs(C["Cover"][-1, 2] - 410) < 3



def test_a_face_seen_only_from_behind_lies_on_one_form():
    """No photo from behind knows how deep the ledge of a tailgate stands. A photo from the side knows its outline, and the rest is one calm face"""
    x = lambda y, z: 1975 - 14 * (y / 600) ** 2 - 20 * (y / 600) ** 4 - 0.0003 * (z - 880) ** 2
    y, z = np.linspace(0, 540, 60), np.linspace(1120, 760, 60)
    line = lambda y, z, off=0: np.c_[x(y, z) + off, y, z]
    C = {"Top": line(y, 0 * y + 1120), "Ledge": line(y, 0 * y + 870, 6 * y / 540), "Low": line(y, 0 * y + 760, -9 * (1 - y / 540)), "Side": line(0 * z + 540, z, 3)}
    known = line(np.full(7, 535.0), np.linspace(1000, 760, 7)).tolist() + line(np.zeros(4), np.linspace(1000, 760, 4)).tolist()
    edit.apply(C, [dict(op="form", lines=["Ledge", "Low", "Side"], trust=["Top"], seen_along=[1, 0, 0], points_mm=known, bends=4)])
    for n in ("Ledge", "Low", "Side"):
        low = C[n][:, 2] < 1000  # its upper end stays on the line that is trusted
        assert np.abs(C[n][:, 0] - x(C[n][:, 1], C[n][:, 2]))[low].max() < 1.6, n
        assert np.abs(C[n][:, 2] - {"Ledge": 870, "Low": 760}.get(n, C[n][:, 2])).max() < 1e-6, "in the photo from behind it stays where it was"


def test_a_pressed_face_never_bends_back():
    """The ledge was read 6 mm too far out, as nothing seen from behind forbids it. A form that may follow turns up again above it, one_way does not"""
    x = lambda y, z: 1975 - 14 * (y / 600) ** 2 - 0.0004 * np.maximum(z - 870, 0) ** 2
    y, z = np.linspace(0, 540, 60), np.linspace(1120, 760, 60)
    line = lambda y, z, off=0: np.c_[x(y, z) + off, y, z]
    turns = {}
    for one_way in (False, True):
        C = {"Top": line(y, 0 * y + 1120), "Ledge": line(y, 0 * y + 870, 6), "Low": line(y, 0 * y + 760, 9), "Side": line(0 * z + 540, z)}
        C.update({f"T{k}": line(y, 0 * y + k) for k in (1060, 1000, 940)})
        edit.apply(C, [dict(op="form", lines=["T*", "Ledge", "Low", "Side"], trust=["Top"], seen_along=[1, 0, 0], bends=4, one_way=one_way)])
        out = [C[n][5, 0] for n in ("Top", "T1060", "T1000", "T940", "Ledge")]
        fall = np.diff(out) / [60, 60, 60, 70]  # mm outwards for every mm down
        turns[one_way] = float(np.diff(fall).max())
    assert turns[True] < 0.004 and turns[True] < turns[False]


def test_a_form_does_not_reach_beyond_its_lines():
    """The windows end, the edge of the roof goes on. What holds for the glass says nothing about the pillar behind it"""
    x = np.linspace(0, 1000, 60)
    lean = lambda z: 0.35 * (1500 - z)
    glass = lambda x: 600 + 8 * (x / 1000) ** 3
    line = lambda x, y, z: np.stack([x, y, np.full_like(x, z)], 1)
    long = np.linspace(0, 1400, 120)
    drawn = 610 - 45 * np.clip((long - 900) / 500, 0, 1) ** 2
    C = dict(Top=line(x, glass(x), 1500.0), Mid=line(x, glass(x) + lean(1350), 1350.0), Low=line(x, glass(x) + lean(1200), 1200.0), Roof=line(long, drawn, 1540.0))
    edit.apply(C, [dict(op="form", lines=["Top", "Mid", "Low", "Roof"], trust=["Top", "Mid"])])
    y = lambda x: np.interp(x, C["Roof"][:, 0], C["Roof"][:, 1])
    assert abs(y(500) - (glass(500) + lean(1540))) < 2.5, "above the glass it lies in the form"
    behind = y(np.linspace(1060, 1400, 30))
    assert (np.diff(behind) < 0.3).all(), "behind the glass it runs in as it was drawn"
    assert abs(behind[-1] - 565) < 6



def test_a_plan_can_say_that_lines_lie_on_one_face(tmp_path):
    y = np.linspace(0, 540, 60)
    x = lambda y, z: 1975 - 34 * (y / 600) ** 2 - 0.0003 * (z - 880) ** 2
    row = lambda z, off=0.0: np.c_[x(y, z) + off * np.sin(y / 540 * 2 * np.pi), y, 0 * y + z]
    side = np.linspace(1120, 760, 40)
    lines = {"Top": row(1120), "Ledge": row(870, 5), "Low": row(760, -5), "Mid": np.c_[x(0, side), 0 * side, side], "Side": np.c_[x(540, side), 0 * side + 540, side]}
    nodes = dict(a=lines["Top"][0], b=lines["Top"][-1], c=lines["Low"][0], d=lines["Low"][-1])
    (tmp_path / "lines.json").write_text(json.dumps({n: X.tolist() for n, X in lines.items()}))
    plan = dict(lines="lines.json", nodes={k: X.tolist() for k, X in nodes.items()}, panels={"Gate": ["Top: a > b", "Side: b > d", "Low: d > c", "Mid: c > a"]}, rules=False,
                faces={"Gate": dict(lines=["Ledge", "Low"], trust=["Top", "Mid", "Side"], seen_along=[1, 0, 0])})  # fmt: skip
    state = live.prepare(plan, tmp_path)
    for n, z in (("Ledge", 870), ("Low", 760)):
        X = state["C"][n]
        assert np.abs(X[:, 0] - x(X[:, 1], z)).max() < 1.5, n
    assert set(state["told"]["faces"]["Gate"]) == {"Ledge", "Low"}
