"""The net a modeller would draw: rows end where nobody needs them, a lid sits in the grid, parts are apart where a gap is. No Blender, no real car."""

from collections import Counter, defaultdict
from types import SimpleNamespace
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import cage, direct, edit, fairing, flow, sheets, stay, weave
import shell_net as net


def grid(xs, zs, y=lambda x, z: 0 * x):
    X, Z = np.meshgrid(xs, zs)
    P = np.stack([X.ravel(), y(X, Z).ravel() + 600.0, Z.ravel()], 1)
    i = np.arange(len(P)).reshape(X.shape)
    Q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    return P, Q, i


def named(ids, name, on=None):
    on = defaultdict(set) if on is None else on
    for a, b in zip(ids[:-1], ids[1:]):
        on[weave.key(int(a), int(b))].add(name)
    return on


def sound(Q, whole=True):
    """All quads, no edge with three faces, one piece"""
    assert all(len(set(q)) == 4 for q in np.asarray(Q).tolist())
    count = Counter(weave.key(int(q[k]), int(q[(k + 1) % 4])) for q in np.asarray(Q) for k in range(4))
    assert max(count.values()) == 2
    return {e for e, k in count.items() if k == 1}


def outline(i, on, C, P):
    for name, ids in dict(Low=i[0], High=i[-1], Front=i[:, 0], Rear=i[:, -1]).items():
        named(ids, name, on)
        C[name] = P[ids]
    return on, C


def test_thin():
    """Rows that crowd together run on as one, and what they do not touch keeps its lines"""
    xs = np.r_[np.arange(0, 500, 60), 520, 530, 540, 550, 560, 570, np.arange(620, 1000, 60)]
    P, Q, i = grid(xs.astype(float), np.arange(0, 700, 60.0), lambda x, z: -((x - 500) ** 2) / 9000)
    on, C = outline(i, defaultdict(set), {}, P)
    named(i[5], "Crease", on)
    C["Crease"] = P[i[5]]
    X, q, own, lines, told = weave.weave(P, Q, ["Door"] * len(Q), on, C, 60.0)
    rim = sound(q)
    assert len(q) < 0.8 * len(Q) and told["after"]["jump_p95"] < told["before"]["jump_p95"] and told["after"]["square_mean"] > 0.95
    chain = [e for e, n in lines.items() if "Crease" in n]
    ends = Counter(v for e in chain for v in e)
    assert sorted(ends.values()).count(1) == 2 and abs(X[list(ends)][:, 2] - 300).max() < 1, "the crease is still one line from end to end"
    assert {e for e, n in lines.items() if n & {"Low", "High", "Front", "Rear"}} == rim


def test_carve():
    """A round lid takes the place of a block of squares and has as many points as the block has around it"""
    P, Q, i = grid(np.arange(0, 900, 60.0), np.arange(0, 700, 60.0))
    on, C = outline(i, defaultdict(set), {}, P)
    a = np.linspace(0, 2 * np.pi, 121)
    ring = np.stack([430 + 65 * np.cos(a), 600 + 0 * a, 310 + 65 * np.sin(a)], 1)
    for k in range(4):
        C[f"Lid_{k}"] = ring[30 * k : 30 * k + 31]
    X, q, own, lines, told = weave.weave(P, Q, ["Wing"] * len(Q), on, C, 60.0, [("Lid", "Wing", [C[f"Lid_{k}"] for k in range(4)])])
    sound(q)
    lid = {e for e, n in lines.items() if any(k.startswith("Lid") for k in n)}
    v = sorted({x for e in lid for x in e})
    assert not told["left_out"] and len(lid) == len(v) >= 10 and own.count("Lid") >= 6
    away = np.linalg.norm(X[v] - [430, 600, 310], axis=1)
    step = np.array([np.linalg.norm(X[a] - X[b]) for a, b in lid])
    assert abs(away - 65).max() < 1.5 and step.max() / step.min() < 1.25 and told["after"]["folded"] == 0
    val = Counter(x for e in {weave.key(int(f[k]), int(f[(k + 1) % 4])) for f in q for k in range(4)} for x in e)
    assert max(val.values()) <= 5


def test_relax():
    """Leaning squares stand up, points on a line stay on it and a tight corner keeps its points"""
    P, Q, i = grid(np.arange(0, 700, 60.0), np.arange(0, 400, 60.0))
    P0 = P.copy()
    P[:, 0] = P0[:, 0] + 25 * np.sin(P0[:, 2] / 60) * (P0[:, 0] > 1) * (P0[:, 0] < 599)
    on, C = outline(i, defaultdict(set), {}, P0)
    X = weave.relax(P, Q, on, C, set(), 60)
    assert weave.squareness(X, Q).mean() > weave.squareness(P, Q).mean() + 0.02
    assert abs(X[i[0], 2]).max() < 1e-6 and np.allclose(X[i[[0, 0, -1, -1], [0, -1, 0, -1]]], P[i[[0, 0, -1, -1], [0, -1, 0, -1]]])


def path(name, *pts):
    return dict(path=net.Path(name, np.array(pts, float)), a=0.0, b=1.0, bridge=False, free=False)


def test_corners():
    """An L is two panels, a needle gets a tip, and a pole stands where the rows around it are equally long"""
    pts = [(0, 600, 0), (400, 600, 0), (400, 600, 150), (150, 600, 150), (150, 600, 400), (0, 600, 400)]
    sides = [[path(f"s{k}", pts[k], pts[(k + 1) % 6])] for k in range(6)]
    p = dict(id="L", sides=[sides[0], sides[1], [*sides[2], *sides[3], *sides[4]], sides[5]])
    out, _ = cage.true_corners([p], (), True)
    assert len(out) == 2 and all(len(x["sides"]) == 4 for x in out)
    s, f = cage.shares([300, 200, 260, 220, 180])
    e = [s[k - 1] + s[(k + 1) % 5] for k in range(5)]
    assert np.allclose(e, [300, 200, 260, 220, 180]) and ((f > 0) & (f < 1)).all()
    tip = [(0, 600, 0), (600, 600, 0), (600, 600, 260)]
    ring, more = cage.tips(dict(id="T", sides=[[path("a", tip[0], tip[1])], [path("b", tip[1], tip[2])], [path("c", tip[2], tip[0])]]))
    assert len(more) == 1 and sum(m for _, _, m in ring) == 4


def test_a_corner_cut_off():
    """Five corners, two of them 10 mm apart: that is one corner with its tip taken off. Halved, the short side would fall into its own ends"""
    P = dict(a=(0, 0), b=(300, 0), c=(300, 190), d=(293, 197), e=(0, 200))
    at = {k: np.array([x, 0.0, z]) for k, (x, z) in P.items()}
    ring = ["a", "b", "c", "d", "e"]
    side = lambda s, t: path(s + t, at[s], at[t])
    p = dict(id="Low", sides=[[side(s, t)] for s, t in zip(ring, ring[1:] + ring[:1])])
    out, _ = cage.corners_of([p], (), 2)
    assert len(out) == 1 and len(out[0]["sides"]) == 4, [len(q["sides"]) for q in out]
    at["c"], at["d"] = np.array([300.0, 0, 120]), np.array([230.0, 0, 200])  # a side of its own
    p = dict(id="Low", sides=[[side(s, t)] for s, t in zip(ring, ring[1:] + ring[:1])])
    assert len(cage.corners_of([p], (), 2)[0]) == 5


def test_two_lines_that_leave_a_corner_close_together():
    """A third line ends on the one, 10 mm from the corner, and the other passes 4 mm beside that place. It is not cut there, or both would begin with the same piece"""
    Up, Rise = path("Up", (0, 600, 0), (0, 600, 300)), path("Rise", (0, 600, 0), (120, 600, 300))
    Foot, Top = path("Foot", (0, 600, 0), (400, 600, 0)), path("Top", (0, 600, 300), (400, 600, 300))
    End, Bar = path("End", (400, 600, 0), (400, 600, 300)), path("Bar", (0, 600, 10), (-300, 600, 10))
    Roof, Back = path("Roof", (-300, 600, 300), (0, 600, 300)), path("Back", (-300, 600, 10), (-300, 600, 300))
    t = 10 / 300
    lens = dict(id="Lens", sides=[[dict(Up, a=t, b=0.0)], [dict(Rise)], [dict(Top, a=0.3, b=0.0)], [dict(Up, a=1.0, b=t)]])
    field = dict(id="Field", sides=[[dict(Foot)], [dict(End)], [dict(Top, a=1.0, b=0.3)], [dict(Rise, a=1.0, b=0.0)]])
    left = dict(id="Left", sides=[[dict(Bar, a=1.0, b=0.0)], [dict(Up, a=t, b=1.0)], [dict(Roof, a=1.0, b=0.0)], [dict(Back, a=1.0, b=0.0)]])
    patches = [lens, field, left]
    net.split(patches, 5)
    rows = net.edges(patches, 5)
    assert sum("Rise" in r["names"] for r in rows) == 1 and sum("Up" in r["names"] for r in rows) == 2


def test_detach():
    """Where a shut line divides two parts each has a net of its own, and their points still stand face to face"""
    a = [(0, 600, 0), (600, 600, 0), (600, 600, 500), (0, 600, 500)]
    b = [(600, 600, 0), (1000, 600, 0), (1000, 600, 500), (600, 600, 500)]
    cut = path("Shut", a[1], a[2])
    A = dict(id="Door", sides=[[path("SillA", a[0], a[1])], [dict(cut)], [path("BeltA", a[2], a[3])], [path("Post", a[3], a[0])]])
    B = dict(id="Wing", sides=[[path("SillB", b[0], b[1])], [path("Arch", b[1], b[2])], [path("BeltB", b[2], b[3])], [dict(cut, a=1.0, b=0.0)]])
    patches = [A, B]
    for p in patches:
        net.orient(p, 5)
    corners = net.split(patches, 5)
    rows = net.edges(patches, 5)
    part, twins = cage.detach(patches, rows, ["Shut"])
    assert len(set(part.values())) == 2 and len(twins) == 1
    counts = cage.allocate(patches, rows, None, 60.0, {}, twins)
    assert counts[twins[0][0]] == counts[twins[0][1]]
    rhythm = cage.spacing(rows, counts, None, 60.0)
    pts, quads, chain, owner = net.mesh(patches, rows, counts, corners, rhythm)
    curves = {r["path"].name: r["path"].p for r in rows}
    P, Q, own, on, told = cage.weave_parts(pts, quads, owner, chain, rows, part, curves, 60.0, [], ("Shut",), 3.0, {}, [500, 250])
    sound(Q)
    mine = {k: {int(v) for q, o in zip(Q, own) if o == k for v in q} for k in ("Door", "Wing")}
    assert not mine["Door"] & mine["Wing"] and len(told["parts"]) == 2
    seam = {k: P[sorted({v for e, n in on.items() if "Shut" in n for v in e} & mine[k])] for k in mine}
    seam = {k: X[np.argsort(X[:, 2])] for k, X in seam.items()}
    assert np.allclose(seam["Door"], seam["Wing"], atol=0.05), "same points on both sides of the gap"


def test_calm_way():
    """What sheets pull a line by may bend it once in 120 mm. A short line stays straight"""
    t = np.linspace(0, 40, 14)
    pull = np.stack([6 * np.sin(t / 40 * 2 * np.pi) + t / 10, 0 * t, 0 * t], 1)
    assert np.allclose(direct.calm_way(t, pull, []), np.stack([t / 10, 0 * t, 0 * t], 1), atol=1e-6)
    t = np.linspace(0, 1200, 200)
    pull = np.stack([5 * np.sin(np.pi * t / 600), np.sin(np.pi * t / 20), 0 * t], 1)
    got = direct.calm_way(t, pull, [])
    assert abs(got[:, 0] - pull[:, 0]).max() < 0.3 and abs(got[:, 1]).max() < 0.2


def test_beside():
    """A part that comes later takes its steps from the one that is finished, and where one has a step more all the others still meet"""
    a, b = np.linspace(0, 600, 11), np.linspace(0, 600, 12)
    none = np.zeros(20, bool)
    got = weave.pair_up(a, b, none, none)
    assert got[0][:2] == (0, 0) and got[-1][:2] == (10, 11) and len(got) == 11
    assert len(weave.pair_up(np.linspace(0, 400, 5), np.linspace(0, 400, 9), none, none)) == 5  # two steps against one: every second point meets
    P, Q, i = grid(np.arange(0, 660, 60.0), np.arange(0, 300, 60.0))
    on, C = outline(i, defaultdict(set), {}, P)
    rim = next(n for n in C if np.ptp(np.asarray(C[n])[:, 0]) > 500)
    X = np.asarray(C[rim], float)
    x = np.sort(np.r_[0, np.random.default_rng(3).uniform(-14, 14, 9) + np.arange(60, 600, 60), 600])
    there = np.stack([x, 0 * x + X[0, 1], 0 * x + X[0, 2]], 1)
    edges = [[[*p, False], [*q, False]] for p, q in zip(there[:-1], there[1:])]
    out, told = weave.match([(P, Q, ["Door"] * len(Q), on, dict(done=[]))], C, (), 1.0, {rim: edges})
    mine = out[0][0][sorted({v for e, n in on.items() if rim in n for v in e})]
    assert told["points"] == told["face_to_face"] == 9 and np.allclose(np.sort(mine[:, 0]), x, atol=0.05), told


def test_pace():
    """Points share a line by length and by bend: close in the corner, wide on the straight"""
    a = np.linspace(0, np.pi / 2, 40)
    X = np.vstack([np.c_[np.linspace(0, 400, 80), np.zeros(80), np.zeros(80)], np.c_[400 + 40 * np.sin(a[1:]), 0 * a[1:], 40 - 40 * np.cos(a[1:])], np.c_[np.full(80, 440.0), np.zeros(80), np.linspace(42, 440, 80)]])
    p = weave.Pace([X, X + [0, 900, 0]], 60.0)
    k = np.array([0, 1])
    mid = p.half(k, np.zeros(2), p.last)
    assert np.allclose(mid, p.last / 2, atol=3) and np.allclose(p.place(k, mid)[0][1] - p.place(k, mid)[0][0], [0, 900, 0], atol=1e-6)
    u = np.linspace(0, p.last[0], 14)
    for _ in range(400):
        u[1:-1] = p.half(np.zeros(12, int), u[:-2], u[2:])
    step, bend = np.diff(u), np.abs((u[1:] + u[:-1]) / 2 - p.last[0] / 2) < 25
    assert step[bend].max() < 0.7 * step[~bend].min() and abs(p.find(0, p.place(k[:1], u[5:6])[0][0]) - u[5]) < 0.01


def test_lay_even():
    """The skin comes to its sheet and its edge to its line, and the cage itself stays a clean net"""
    x = np.r_[0, 60, 130, 175, 260, 310, 400.0]
    P, Q, i = grid(x, np.r_[0, 70, 110, 190, 250.0])
    bow = lambda X: np.stack([X[:, 0], 600 - ((X[:, 0] - 200) / 60) ** 2, X[:, 2]], 1)
    T = bow(P)
    on, C = outline(i, defaultdict(set), {}, P)
    C = {n: bow(np.stack([np.interp(np.linspace(0, 1, 60), np.linspace(0, 1, len(X)), c) for c in np.asarray(X, float).T], 1)) for n, X in C.items()}

    def onto(X, of):
        Y = bow(X)
        N = np.stack([(X[:, 0] - 200) / 1800, np.ones(len(X)), 0 * X[:, 0]], 1)
        return Y, N / np.linalg.norm(N, axis=1)[:, None]

    corner = {(int(i[a, b]),): 4.0 for a in (0, -1) for b in (0, -1)}
    V = fairing.lay_even(T, Q, (corner, set()), onto, on, C, set())
    S = fairing.skin(V, Q, (corner, set()))
    assert abs(S - bow(S))[:, 1].max() < 0.15, abs(S - bow(S))[:, 1].max()
    assert weave.squareness(V, Q).min() > 0.95 and np.linalg.norm(V - T, axis=1).max() < 12, (weave.squareness(V, Q).min(), np.linalg.norm(V - T, axis=1).max())


def test_choose():
    """Every way to divide a panel is laid, and each panel keeps the cheapest. Two parts with a gap between them do not wait for each other: one likes no pole, the other its four sides"""
    calls = []

    def laid(plain=(), ways=None):
        w = {k: "plain" if k in plain else (ways or {}).get(k, 2) for k in "AB"}
        calls.append(w)
        P, Q, own, n, far = [], [], [], 0, dict(A=0, B=500.0)
        for k, good in (("A", 0), ("B", "plain")):
            X, q, _ = grid(np.arange(0, 301, 60.0) + far[k], np.arange(0, 301, 60.0 if w[k] == good else 12.0 if w[k] == 2 else 20.0))
            P.append(X), Q.append(q + n)
            own += [k] * len(q)
            n += len(X)
        parts = [dict(part=[k], left_out=[]) for k in "AB"]
        return dict(patches=[dict(id=k if v == "plain" else f"{k}.{v}", sides=[[], [], [], []]) for k, v in w.items()], plain=set(), pts=np.vstack(P), quads=np.vstack(Q), owner=own, woven=dict(left_out=[], parts=parts, lids={}), way=w, on_line={})

    got = cage.choose(laid(), laid, {"A", "B"}, 60.0, {})
    assert got["way"] == dict(A=0, B="plain") and got["woven"]["divided"] == {"A": "0", "B": "plain"} and len(calls) == 4


def test_a_drawn_line_keeps_its_points():
    """A crease with one edge three times as long as the others costs both panels beside it. The same edge amid a panel does not"""
    x = np.r_[0:200:5j, 350, 400]
    P, Q, i = grid(x, np.arange(0, 201, 50.0))
    on = named(i[2], "Crease")
    own = ["A"] * 12 + ["B"] * 12
    cost, free = (weave.price(P, Q, own, 50.0, o, {"Crease": P[i[2]]}) for o in (on, {}))
    assert cost["A"] - free["A"] > 2 and np.isclose(cost["A"] - free["A"], cost["B"] - free["B"])
    P, Q, i = grid(np.arange(0, 401, 50.0), np.arange(0, 201, 50.0))
    assert np.isclose(sum(weave.price(P, Q, ["A"] * len(Q), 50.0, named(i[2], "Crease"), {"Crease": P[i[2]]}).values()), sum(weave.price(P, Q, ["A"] * len(Q), 50.0).values()))


def test_flow():
    """The cage is shown with its gaps open: two parts, real width, a point without a partner is found"""
    x = np.arange(0, 601, 100.0)
    P, Q, i = grid(x, np.arange(0, 301, 100.0))
    part = [(int(i[k, 3]), int(i[k + 1, 3])) for k in range(3)]
    c = flow.opened(P, Q, ["Door" if x < 300 else "Wing" for x in P[Q].mean(1)[:, 0]], part, [4.0] * 3, [12.0] * 3)
    near_ = c["points"][: len(c["skin"])]
    lip = [near_[v] for v in {v for e in c["rim"] for v in e}]
    a, b = [[p[0] for p in lip if (p[0] < 300) == s] for s in (True, False)]
    assert len(a) == len(b) == 4 and np.allclose(a, 298, atol=0.1) and np.allclose(b, 302, atol=0.1), (a, b)
    assert flow.across(c)[1] == 1.0 and len(np.unique(flow.parts_in(c["net"], len(c["skin"])))) == 2
    c["skin"] = c["skin"].copy()
    v = next(v for v in {v for e in c["rim"] for v in e} if 50 < c["skin"][v, 2] < 150 and c["net"][(c["net"] == v).any(1)][:, 0].size)
    c["skin"][v, 2] += 40
    assert flow.across(c)[1] < 1


def test_the_net_stays_when_a_line_moves():
    """Two panels with a line between them and rows that are not even. The middle line goes up by 9 mm and bows, one corner slides along the lower edge. Every point keeps its place on
    its line, the squares between follow, both halves of the car alike, and nothing is divided anew"""
    xs, zs = np.r_[0:200:7j, 230:600:9j], np.r_[500:700:6j, 725:900:6j]
    P, Q, i = grid(xs, zs)
    on, C = outline(i, defaultdict(set), {}, P)
    named(i[5], "Mid", on)
    C["Mid"] = P[i[5]]
    n = len(P)
    P2, Q2 = np.vstack([P, P * [1, -1, 1]]), np.vstack([Q, Q[:, ::-1] + n])
    on.update({(a + n, b + n): set(x) for (a, b), x in list(on.items())})
    new = {k: X.copy() for k, X in C.items()}
    new["Mid"][:, 2] += 9 + 5 * np.sin(np.pi * new["Mid"][:, 0] / 600)
    new["Low"] = np.c_[np.linspace(0, 612, 40), np.full(40, 600.0), np.full(40, 500.0)]
    new["Rear"] = np.c_[np.linspace(612, 600, 30), np.full(30, 600.0), np.linspace(500, 900, 30)]
    new["Mid"][-1] = [612 - 12 * (new["Mid"][-1, 2] - 500) / 400, 600, new["Mid"][-1, 2]]
    X, why = stay.moved(P2, Q2, on, C, new)
    assert why is None and np.allclose(X[n:], X[:n] * [1, -1, 1])
    for name, ids in dict(Mid=i[5], Low=i[0], Rear=i[:, -1]).items():
        assert max(direct.edit.near(new[name], X[v])[1] for v in ids) < 0.05, name
    assert np.linalg.norm(X[i[0, -1]] - [612, 600, 500]) < 0.05 and np.allclose(X[i[-1]], P[i[-1]], atol=0.05)
    free = X[i[1:5, 1:-1]] - P[i[1:5, 1:-1]]
    assert (np.diff(free[..., 2], axis=0) > 0).all() and 0 < free[..., 2].min() and free[..., 2].max() < 14.1, "between the lines it goes along by degrees"
    assert weave.squareness(X, Q2).min() > 0.9
    new["Mid"][:, 2] += 170  # that is no small move
    new["Mid"][:, 0] = np.linspace(0, 1, len(new["Mid"])) ** 3 * 600
    new["Rear"][:, 0] -= 520
    assert stay.moved(P2, Q2, on, C, new)[0] is None


def test_one_leaning_square_does_not_cost_the_whole_net(monkeypatch):
    P, Q, i = grid(np.linspace(0, 1200, 27), np.linspace(500, 900, 21))
    on, C = outline(i, defaultdict(set), {}, P)
    n = len(P)
    P2, Q2 = np.vstack([P, P * [1, -1, 1]]), np.vstack([Q, Q[:, ::-1] + n])
    on.update({(a + n, b + n): set(x) for (a, b), x in list(on.items())})
    for bad, stays in (([0.18], True), ([0.18, 0.15], True), ([0.02], False), ([0.18] * 3, False)):
        calls = iter([np.full(len(Q2), 0.67), np.r_[bad, np.full(len(Q2) - len(bad), 0.67)]])
        monkeypatch.setattr(stay.weave, "squareness", lambda *_: next(calls))
        X, why = stay.moved(P2, Q2, on, C, {k: X.copy() for k, X in C.items()})
        assert (X is not None) == stays, (bad, why)


def test_a_folded_square_is_freed():
    """Rows that run into a slanted line: one point hangs over its neighbours, another on the line sits past the next one. Both find their place, the corners and the line stay, both halves alike"""
    xs, zs = np.linspace(0, 600, 11), np.linspace(500, 900, 8)
    P, Q, i = grid(xs, zs)
    on, C = outline(i, defaultdict(set), {}, P)
    named(i[4], "Mid", on)
    C["Mid"] = P[i[4]].copy()
    good = P.copy()
    P[i[2, 5]] = P[i[3, 6]] + [25, 0, 20]
    P[i[4, 3], 0] = P[i[4, 4], 0] + 12
    n = len(P)
    P2, Q2 = np.vstack([P, P * [1, -1, 1]]), np.vstack([Q, Q[:, ::-1] + n])
    on.update({(a + n, b + n): set(x) for (a, b), x in list(on.items())})
    X, freed = stay.uncrushed(dict(points=P2, quads=Q2, on_line=on), C)
    assert freed >= 2 and weave.squareness(P2, Q2).min() < 0 < 0.4 < weave.squareness(X, Q2).min()
    assert np.allclose(X[n:], X[:n] * [1, -1, 1]) and np.allclose(X[i[4]][:, 2], good[i[4]][:, 2]) and np.allclose(X[i[[0, -1]]], good[i[[0, -1]]])
    same, none = stay.uncrushed(dict(points=np.vstack([good, good * [1, -1, 1]]), quads=Q2, on_line=on), C)
    assert none == 0 and np.allclose(same[:n], good)


def test_one_part_anew_and_the_others_keep_their_net():
    """A door and a wing with a shut line between them. The wing is planned otherwise: the door keeps every point, the wing alone is laid anew and sees the steps of the door.
    With no shut line there the two are one sheet, and neither can stay without the other"""
    P, Q, i = grid(np.linspace(0, 600, 9), np.linspace(500, 900, 7))
    W, q, j = grid(np.linspace(-500, 0, 7), np.linspace(500, 900, 7))
    n, on, C = len(P), defaultdict(set), {}
    for ids, X, by in ((i, P, 0), (j, W, n)):
        for name, e in dict(Low=ids[0], High=ids[-1]).items():
            named(e + by, name, on)
            C[name] = np.vstack([X[e], C[name]]) if name in C else X[e]
    C["Shut"] = P[i[:, 0]]
    named(i[:, 0], "Shut", on), named(j[:, -1] + n, "Shut", on)
    plan = dict(panels=dict(Door=["Low: a > b", "b > c", "High: c > d", "Shut: d > a"], Wing=["Low: e > a", "Shut: a > d", "High: d > f", "f > e"]), even_mm=60.0)
    said = lambda p, gaps=("Shut",): stay.key(p, {}, gaps)
    lines = SimpleNamespace(curves={k: SimpleNamespace(p=X) for k, X in C.items()})
    part = lambda name: dict(part=[name], left_out=[], done=[], after={})
    net_ = dict(points=np.vstack([P, W]), quads=np.vstack([Q, q + n]), owner=["Door"] * len(Q) + ["Wing"] * len(q), on_line=on, sharp=[], names={"Low", "High", "Shut"}, faults=[], counted={"Door": [8, 6], "Wing": [6, 6]},
                woven=dict(lids={}, parts=[part("Door"), part("Wing")], left_out=[], matched=dict(points=5, face_to_face=5, not_matched=[])))  # fmt: skip
    kept = [stay.pack(net_, lines, said(plan))]
    m, anew, why = stay.follow(kept, said(plan), lines, {}, 20.0)
    assert not anew and why is None and len(m["quads"]) == len(Q) + len(q) and m["counted"]["Wing"] == [6, 6]
    other = dict(plan, panels=dict(plan["panels"], Wing=["Low: e > a", "Shut: a > d", "High: d > g", ["g > f", "f > e"]]))
    m, anew, why = stay.follow(kept, said(other), lines, {}, 20.0)
    assert anew == {"Wing"} and why and set(m["owner"]) == {"Door"} and np.allclose(m["points"], P)
    assert len(stay.edges_beside(m)["Shut"]) == 6, "what the wing takes its steps from"
    wing = dict(net_, points=W, quads=q, owner=["Wing"] * len(q), on_line=defaultdict(set, {(a - n, b - n): x for (a, b), x in on.items() if a >= n}), strength=[], radius=[], counted={"Wing": [6, 6]}, woven=dict(net_["woven"], parts=[part("Wing")]))
    assert stay.slit(m, wing, ["Shut"]) is None and stay.slit(m, wing, []) == "Shut"
    both = stay.together([m, wing])
    assert len(both["points"]) == n + len(W) and len(sound(both["quads"])) == 2 * (8 + 6) + 2 * (6 + 6) and both["woven"]["after"]["square_mean"] == 1
    assert stay.follow([dict(kept[0], folded=["Door"])], said(plan), lines, {}, 20.0)[1] == {"Door"}, "a net that had folded is not kept"
    assert not stay.follow([dict(kept[0], folded=["Door"]), kept[0]], said(plan), lines, {}, 20.0)[1], "but the one of the body before it may do"
    twice = [dict(kept[0], folded=["Door"])] * 2 + [kept[0]]
    assert stay.follow(twice, said(plan), lines, {}, 20.0)[1] == {"Door"}, "squares that folded in two bodies fold in the third one too"
    bad = P.copy()
    bad[i[3, 4]] = P[i[5, 6]] + [30, 0, 40]  # one point has jumped over its neighbours, as a crowded corner does it
    ill = stay.together([m, wing])
    ill["points"] = np.vstack([bad, W])
    was = stay.crushed(ill["points"], ill["quads"])
    asked = []

    def lay(names, rest, free, stretch):
        """Only the second try, without the steps of the neighbour, comes out clean"""
        asked.append((sorted(names), sorted(set(rest["owner"])), free))
        if stretch == 0.9:
            raise ValueError("no room for so few rows")
        return dict(m, points=P if free else bad)

    well, told = stay.untangle(ill, lines, said(plan), {}, 20.0, lay, (), ["Shut"])
    assert was > 0.5 and stay.crushed(well["points"], well["quads"]) == 0 and len(well["quads"]) == len(ill["quads"])
    assert [r["panels"] for r in told] == [["Door"]] and told[0]["free"] and all(a[:2] == (["Door"], ["Wing"]) for a in asked), "the wing is left alone"
    assert np.allclose(np.asarray(well["points"])[: len(W)], W)
    sick = stay.together([m, wing])
    worse = W.copy()
    worse[j[3, 3]] = W[j[5, 5]] + [30, 0, 40]
    sick["points"] = np.vstack([bad, worse])
    healed, told = stay.untangle(sick, lines, said(plan), {}, 20.0, lambda names, rest, free, stretch: dict(m) if names == {"Door"} else dict(wing), (), ["Shut"])
    assert sorted(r["panels"][0] for r in told) == ["Door", "Wing"] and stay.crushed(healed["points"], healed["quads"]) == 0 and len(healed["quads"]) == len(ill["quads"])
    before = stay.pack(dict(net_, on_line=on), lines, said(plan))
    well, told = stay.untangle(ill, lines, said(plan), {}, 20.0, lay, (), ["Shut"], former=[dict(before, folded=["Door"])])
    assert told[0].get("former") and stay.crushed(well["points"], well["quads"]) == 0, "a net that made a nick once is better than one that is worse"
    again = stay.untangle(ill, lines, said(plan), {}, 20.0, lay, (), ["Shut"], former=[dict(before, folded=["Door"])] * 2)[1]
    assert not again[0].get("former"), "but not if it made it in two bodies"
    assert stay.untangle(both, lines, said(plan), {}, 20.0, lay)[1] == [] and stay.untangle(ill, lines, said(plan), {}, 20.0, lambda *a, **k: dict(m, points=bad), (), ["Shut"])[1] == []
    to = np.r_[np.arange(n), [i[k, 0] if c == 6 else n + j[k, c] for k in range(7) for c in range(7)]]
    one = dict(net_, quads=to[net_["quads"]], on_line=defaultdict(set, {weave.key(int(to[a]), int(to[b])): x for (a, b), x in on.items()}))
    whole = [stay.pack(one, lines, said(plan, ()))]
    assert stay.follow(whole, said(other, ()), lines, {}, 20.0)[0] is None


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
    print("Net passed")


def test_what_ends_in_the_middle_goes_level_over_it():
    """A roof edge is pulled up more and more towards the middle. It must not come to a point there"""
    y = np.linspace(0, 600, 121)
    X = np.stack([np.full(121, -300.0), y, np.full(121, 1500.0)], 1)
    pull = np.stack([0 * y, 0 * y, 12 * np.exp(-y / 150)], 1)
    t = edit.measure(X)
    ends = direct.crosses(X)
    assert ends == (True, False) and direct.crosses(X * [1, 0, 1]) == (False, False)
    got = direct.calm_way(t, pull, [0.0, 600.0], ends=ends)
    slope = lambda d: abs(np.degrees(np.arctan2(d[2, 2] - d[0, 2], y[2] - y[0])))
    assert slope(got) < 0.6 < slope(direct.calm_way(t, pull, [0.0, 600.0])) and np.abs(got - pull)[20:, 2].max() < 3
    s, d, n = direct.doubled(t, pull, t[-1], ends)
    assert n == 120 and np.allclose(s[:n], -s[-1:n:-1]) and np.allclose(d[n + 5], d[n - 5] * [1, -1, 1])


def test_a_look_touches_the_metal_where_it_happens_to():
    """The outline of a nose from the side. The draft touched that look 500 mm from the middle. The sheet is bowed more and does so at 200"""

    class Bow:
        off = staticmethod(lambda P: P[:, 0] - 2000 + (P[:, 1] / 1000) ** 2 * 500)
        slope = staticmethod(lambda P: np.stack([1 + 0 * P[:, 0], P[:, 1] / 1000, 0 * P[:, 0]], 1))
        stands = staticmethod(lambda P: (P[:, 0] - 2000 + (P[:, 1] / 1000) ** 2 * 500, np.stack([1 + 0 * P[:, 0], P[:, 1] / 1000, 0 * P[:, 0]], 1)))

    way = np.array([0.2, -1.0, 0.0]) / np.hypot(0.2, 1)
    at = np.array([1950.0, 500.0, 700.0])
    row = dict(at=at, out=np.array([1.0, 0.2, 0]) / np.hypot(1, 0.2), along=at + np.arange(-300, 501, 20.0)[:, None] * way)
    sheets.Sheets.touch(Bow, [row])
    assert abs(row["at"][1] - 200) < 12
    row["along"] = row["along"][:2]
    was = row["at"].copy()
    sheets.Sheets.touch(Bow, [row])  # too little of it to say anything
    assert (row["at"] == was).all()

