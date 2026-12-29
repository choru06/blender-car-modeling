"""Rows that only pass through go all the way round, and nothing else changes."""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(next(p for p in (HERE / "scripts", HERE / "blender-car-modeling" / "scripts") if p.exists())))
import fewer, weave  # noqa: E402


def sheet(x0, x1, nx, ny, name, y0=100.0, high=600.0):
    """A flat panel with a line along each of its four sides"""
    X, Z = np.meshgrid(np.linspace(x0, x1, nx + 1), np.linspace(0, high, ny + 1), indexing="ij")
    P = np.c_[X.ravel(), np.full(X.size, y0), Z.ravel()]
    at = np.arange(X.size).reshape(X.shape)
    Q = np.stack([at[:-1, :-1], at[1:, :-1], at[1:, 1:], at[:-1, 1:]], -1).reshape(-1, 4)
    on = {}
    for ids, n in ((at[:, 0], f"{name}Low"), (at[:, -1], f"{name}Up"), (at[0], f"X{x0:.0f}"), (at[-1], f"X{x1:.0f}")):
        for a, b in zip(ids[:-1], ids[1:]):
            on[weave.key(int(a), int(b))] = {n}
    C = {f"{name}Low": P[at[:, 0]], f"{name}Up": P[at[:, -1]], f"X{x0:.0f}": P[at[0]], f"X{x1:.0f}": P[at[-1]]}
    return P, Q, [name] * len(Q), on, C


def part(*a, size=100.0, **k):
    P, Q, owner, on, C = sheet(*a, **k)
    return fewer.Part(P, Q, owner, on, size, C, (), {})


def across(W, line):
    return sum(line in n for n in W.line.values())


def test_a_row_goes_on_both_sides_of_a_gap():
    parts = [part(0, 600, 6, 12, "A"), part(600, 1200, 6, 12, "B")]
    parts, told = fewer.taken(parts, [0, 0])
    assert across(parts[0], "X600") == across(parts[1], "X600") <= 7, "twelve rows of 50 mm where 100 are asked for"
    assert across(parts[0], "ALow") == 6, "the other way they were as wide as they should be"
    assert all(t["parts"] == 2 for t in told)
    for W in parts:
        X, Q, _, _ = W.table()
        assert weave.squareness(X, Q).min() > 0.95


def test_what_is_wide_enough_stays():
    parts, told = fewer.taken([part(0, 600, 6, 6, "A"), part(600, 1200, 6, 6, "B")], [0, 0])
    assert not told and sum(len(W.Q) for W in parts) == 72


def test_two_lines_never_come_down_on_each_other():
    W = part(0, 600, 6, 1, "Slim", high=12.0)
    assert not W.may_go(*next(iter(e for e in W.by if len(W.by[e]) == 2))), "one row between two edges is the strip itself"
    parts, _ = fewer.taken([W], [0])
    assert across(parts[0], "X0") == 1


def test_a_panel_that_only_has_one_row_keeps_it():
    """Two panels side by side in one sheet, the upper one a single row high"""
    P, Q, owner, on, C = sheet(0, 600, 6, 8, "A", high=320.0)
    top = P[Q].mean(1)[:, 2] > 280
    owner = ["Top" if t else "A" for t in top]
    ids = [i for i, p in enumerate(P) if abs(p[2] - 280) < 1]
    for a, b in zip(ids[:-1], ids[1:]):
        on[weave.key(a, b)] = {"Fold"}
    W = fewer.Part(P, Q, owner, on, 100.0, {**C, "Fold": P[ids]}, (), {})
    parts, told = fewer.taken([W], [0])
    assert told and {"Top", "A"} == set(parts[0].owner)
    assert sum(o == "Top" for o in parts[0].owner) == across(parts[0], "Fold")


def test_points_of_a_line_do_not_crowd_into_its_corner():
    W = part(0, 600, 6, 6, "A")
    ids = sorted({v for e, n in W.line.items() if "ALow" in n for v in e}, key=lambda v: W.P[v][0])
    W.P[ids[1]] = W.P[ids[0]] + [0.2, 0, 0]
    W.spaced()
    steps = np.diff([W.P[v][0] for v in ids])
    assert steps.min() > 30 and abs(steps.sum() - 600) < 1e-6


def test_packed_nets_come_back_whole():
    """Both halves, the lines, the creases, and the same words the next body looks for"""
    P, Q, owner, on, C = sheet(0, 600, 6, 12, "A")
    n = len(P)
    P2, Q2 = np.vstack([P, P * [1, -1, 1]]), np.vstack([Q, Q[:, ::-1] + n])
    lines = {**on, **{(a + n, b + n): x for (a, b), x in on.items()}}
    names = sorted(C)
    said = dict(key="k", names=names, on=[sorted(x) for x in lines.values()], owner=owner + [o + "~" for o in owner], apart=[], counts={}, faults=[], made=names, woven={}, lids=[])
    z = dict(said=np.array(json.dumps(said)), points=P2, quads=Q2, edges=np.array(list(lines)), sharp=np.zeros((0, 2), int), line=np.vstack([C[k] for k in names]), of=np.concatenate([np.full(len(C[k]), i) for i, k in enumerate(names)]))
    (new,), told = fewer.run([z], [100.0], {"ALow"})
    read = json.loads(str(new["said"]))
    assert told and len(new["quads"]) == len(read["owner"]) < len(Q2) and read["key"] == "k"
    assert len(read["on"]) == len(new["edges"]) and not len(new["sharp"]), "an outer edge is no crease"
    X = new["points"]
    assert np.allclose(np.sort(X[X[:, 1] > 0][:, 0]), np.sort(X[X[:, 1] < 0][:, 0]))
    again, more = fewer.run([new], [100.0], set())
    assert not more and again[0]["points"] is new["points"], "a net is asked once"
