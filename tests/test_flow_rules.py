"""The house rules for squares: one size for the whole car, rows along the edges, one width beside an edge, no triangles, guides that are not on the car, parting lines that part. No Blender, no real car."""

from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(next(p for p in (HERE / "scripts", HERE / "blender-car-modeling" / "scripts") if p.exists())))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import along, cage, dense, edit, guide, live, stay, weave  # noqa: E402
import shell_net as net  # noqa: E402
from test_net import grid, outline, sound  # noqa: E402


def sheared(by, n=9, step=60.0):
    """A plain sheet whose inner points lean over by so many mm per mm"""
    P, Q, i = grid(np.arange(n) * step, np.arange(n) * step)
    on, C = outline(i, defaultdict(set), {}, P)
    X = P.copy()
    inner = i[1:-1, 1:-1].ravel()
    t = (X[inner, 2] - X[:, 2].min()) / np.ptp(X[:, 2])
    X[inner, 0] += by * np.sin(np.pi * t) * step
    return X, P, Q, i, on, C


def test_field_follows_the_edges():
    """On a sheet that narrows, the rows turn over slowly from one edge to the other, whatever the squares do now"""
    P, Q, i = grid(np.arange(9) * 50.0, np.arange(9) * 50.0)
    s = P[:, 0] / 400
    P[:, 2] = 200 + (P[:, 2] - 200) * (1 - 0.6 * s)  # a wedge
    F, sure = along.field(P, Q)
    C = P[Q].mean(1)
    lean = np.degrees(np.arctan2(*(along.nearest(np.tile([1.0, 0, 0], (len(Q), 1)), np.tile([0, 1.0, 0], (len(Q), 1)), F)[:, [2, 0]]).T))
    top, low = C[:, 2] > C[:, 2].max() - 60, C[:, 2] < C[:, 2].min() + 60
    slope = np.degrees(np.arctan(0.6 * 200 / 400))
    mid = (C[:, 0] > 100) & (C[:, 0] < 300)
    assert abs(np.median(lean[top & mid]) + slope) < 5 and abs(np.median(lean[low & mid]) - slope) < 5
    assert abs(np.median(lean[(np.abs(C[:, 2] - 200) < 30) & mid])) < 3 and sure.min() > 0.3


def test_rows_against_the_edges_are_named():
    X, P, Q, i, on, C = sheared(0)
    own = ["Door"] * len(Q)
    want = np.full(len(Q), 60.0)
    assert along.report(P, Q, own, on, want)["against"] == []
    a = np.radians(38)
    inner = i[2:-2, 2:-2].ravel()
    c = P[inner].mean(0)
    d = P[inner] - c
    Y = P.copy()
    Y[inner] = c + np.stack([d[:, 0] * np.cos(a) - d[:, 2] * np.sin(a), 0 * a * d[:, 0], d[:, 0] * np.sin(a) + d[:, 2] * np.cos(a)], 1) * 0.8
    told = along.report(Y, Q, own, on, want)
    assert told["against"] and told["against"][0]["panel"] == "Door" and told["against"][0]["degrees"] > 25


def test_long_rows_are_set_upright():
    """A strip whose two edges slipped against each other is put straight by one shift of the whole row"""
    X, P, Q, i, on, C = sheared(1.6)
    was = weave.squareness(X, Q)
    Y = weave.relax(X, Q, on, C, set(), 14, size=60.0)
    now = weave.squareness(Y, Q)
    assert was.min() < 0.8 and now.min() > 0.93
    assert along.off(Y, Q, along.field(Y, Q, on)[0]).max() < 12


def test_first_row_keeps_one_width():
    X, P, Q, i, on, C = sheared(0)
    X[i[1, 1:-1], 2] += np.array([0, 0, 26, 26, 0, 0, 0])  # the second row of points swings away and back
    f, off = along.uneven(X, Q, on)
    assert off.max() > 0.15
    Y = weave.relax(X, Q, on, C, set(), 14, size=60.0)
    f, off = along.uneven(Y, Q, on)
    assert off.max() < 0.08


def test_a_slim_strip_is_shared_evenly():
    """Two rows between two edges, as on a window frame: neither is squeezed to a sliver"""
    P, Q, i = grid(np.arange(13) * 60.0, np.array([0.0, 32.0, 40.0]))
    on, C = outline(i, defaultdict(set), {}, P)
    Y = weave.relax(P, Q, on, C, set(), 14, size=60.0)
    assert np.abs(Y[i[1, 1:-1], 2] - 20).max() < 3


def test_a_crease_says_how_close_its_row_stands():
    P, Q, i = grid(np.arange(11) * 60.0, np.arange(7) * 60.0)
    on, C = outline(i, defaultdict(set), {}, P)
    for a, b in zip(i[3, :-1], i[3, 1:]):
        on[weave.key(int(a), int(b))].add("Edge")
    C["Edge"] = P[i[3]]
    want = lambda p: 60.0
    sharp = along.by_crease(P, on, C, {"Edge": {"radius_mm": 4}}, want)
    soft = along.by_crease(P, on, C, {"Edge": {"radius_mm": 30}}, want)
    dying = along.by_crease(P, on, C, {"Edge": {"radius_mm": 4, "fade_mm": [0, 240]}}, want)
    assert max(sharp.values()) < 0.5 * min(soft.values())
    row = [dying[weave.key(int(a), int(b))] for a, b in zip(i[3, :-1], i[3, 1:])]
    assert row[0] == min(row) and row[-1] > 0.85 * 60 and all(b >= a - 1e-6 for a, b in zip(row, row[1:]))
    Y = weave.relax(P, Q, on, C, set(), 14, size=dense.Wide(60.0, P, np.full(len(P), 60.0)), creases={"Edge": {"radius_mm": 4}})
    gap = lambda k: np.abs(Y[i[k, 2:-2], 2] - Y[i[3, 2:-2], 2]).mean()
    assert gap(2) < 0.85 * 60 and gap(4) < 0.85 * 60 and np.ptp(np.abs(Y[i[2, 2:-2], 2] - 180)) < 3


def test_no_row_ends_beside_an_edge_or_a_crease():
    xs = np.r_[np.arange(0, 500, 60), 520, 530, 540, 550, 560, 570, np.arange(620, 1000, 60)].astype(float)
    P, Q, i = grid(xs, np.arange(0, 700, 60.0))
    on, C = outline(i, defaultdict(set), {}, P)
    for a, b in zip(i[5, :-1], i[5, 1:]):
        on[weave.key(int(a), int(b))].add("Edge")
    C["Edge"] = P[i[5]]
    X, q, own, lines, told = weave.weave(P, Q, ["Door"] * len(Q), on, C, 60.0, creases={"Edge": {}})
    rim = {v for e in sound(q) for v in e} | {v for e, n in lines.items() if "Edge" in n for v in e}
    many = np.bincount(np.array([v for e in {weave.key(int(f[k]), int(f[(k + 1) % 4])) for f in q for k in range(4)} for v in e]), minlength=len(X))
    poles = [v for v in np.flatnonzero((many != 4) & (many > 0)) if v not in rim]
    beside = {int(v) for f in q if set(map(int, f)) & rim for v in f}
    assert not set(map(int, poles)) & beside


def test_triangles_to_the_eye():
    P, Q, i = grid(np.arange(6) * 50.0, np.arange(6) * 50.0)
    assert not along.three_sided(P, Q)[0].any()
    X = P.copy()
    X[i[2, 2]] = (P[i[2, 1]] + P[i[1, 2]]) / 2  # that corner of the square below it is flat now
    out, at_edge = along.three_sided(X, Q)
    assert out.sum() == 1 and not at_edge.any()
    X = P.copy()
    X[i[1, 1]] = (P[i[0, 1]] + P[i[1, 0]]) / 2 + 0.4
    out, at_edge = along.three_sided(X, Q)
    assert at_edge.sum() == 1


def test_one_size_for_the_whole_car():
    """Two plain faces share their size although one of them holds a small detail. Beside it, and only there, the squares are small"""
    P, Q, _ = grid(np.arange(0, 1210, 30.0), np.arange(0, 610, 30.0))
    own = np.where(P[Q].mean(1)[:, 0] < 600, "Front", "Rear")
    t = np.linspace(0, 2 * np.pi, 40)
    lid = np.stack([300 + 60 * np.cos(t), np.full(40, 600.0), 300 + 60 * np.sin(t)], 1)
    w = dense.field([(P, Q, own)], 90.0, lids=[lid])
    at = lambda x, z: float(w.at(np.array([[x, 600.0, z]]))[0])
    assert at(360, 300) < 45 and at(900, 300) > 88 and at(520, 300) > 85  # 160 mm from the lid the common size is back
    c = P[Q].mean(1)
    share = np.mean(w.at(c) > 0.85 * 90)
    assert share > 0.8


def test_a_thin_lip_gets_small_squares_where_it_bends():
    """The lip of a spoiler, 30 mm wide: large squares where it runs straight, small ones round its corner. A face as wide as a door with the same rim is left alone"""
    a = np.linspace(0, np.pi / 2, 9)
    run = np.vstack([np.stack([np.arange(-600, 0, 50.0), np.zeros(12)], 1), np.stack([150 * np.sin(a), 150 * np.cos(a) - 150], 1), np.stack([np.full(12, 150.0), -150 - np.arange(50, 650, 50.0)], 1)])
    def strip(wide):
        P = np.vstack([np.c_[run, np.full(len(run), z)] for z in np.linspace(0, wide, 3)])
        i = np.arange(len(P)).reshape(3, -1)
        return P, np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    sizes = {}
    for wide in (30.0, 600.0):
        P, Q = strip(wide)
        w = dense.field([(P, Q, ["Lip"] * len(Q))], 90.0, sag=50.0)
        sizes[wide] = [float(w.at(np.array([[x, y, 0.0]]))[0]) for x, y in ((-500, 0), (150 * np.sin(0.8), 150 * np.cos(0.8) - 150))]
    assert sizes[30.0][1] < 45 and sizes[30.0][0] > 60 and min(sizes[600.0]) > 85


def wing():
    """A wing round a wheel arch: tall in front, a narrow tail behind"""
    t = np.linspace(0, 1, 60)
    arch = np.stack([np.full(60, 0.0), np.full(60, 0.0), np.full(60, 0.0)], 1)
    a = np.pi * t
    arch = np.stack([500 - 330 * np.cos(a), np.full(60, 800.0), 330 * np.sin(a)], 1)
    line = lambda p, q: np.linspace(p, q, 40)
    A, B, D, E = [120.0, 800, 0], [120.0, 800, 520], [900.0, 800, 620], [900.0, 800, 0]
    C = {"Front": line(A, B), "Top": line(B, D), "Gap": line(D, E), "SillF": line(E, arch[-1]), "Arch": arch[::-1], "SillA": line(arch[0], A)}
    saved = {f"{n}.direct": dict(points_mm=X.tolist(), cyclic=False) for n, X in C.items()}
    return C, cage.Lines(saved, {}), dict(a=A, b=B, d=D, e=E, f=arch[-1].tolist(), g=arch[0].tolist())


def test_the_net_finds_its_own_guide():
    C, lines, nodes = wing()
    spec = dict(nodes=nodes, panels={"Wing": ["Top: b > d", "Gap: d > e", ["SillF: e > f", "Arch: f > g", "SillA: g > a"], "Front: a > b"]}, even_mm=70, weave=True, snap_mm=3, part_of_car=[500, 300])
    told, share = {}, {}
    for name, extra in dict(own={}, off=dict(guides=False), hand=dict(guides={"Wing": [["f", [900, 800, 330]]]})).items():
        got = cage.build(dict(spec, **extra), lines, 6.0)
        told[name] = got["woven"]["guides"]
        P, Q = got["points"], got["quads"]
        share[name] = along.report(P, Q, got["owner"], [e for e in got["on_line"]], np.full(len(Q), 70.0))["against_share"]
        assert {str(o).split("~")[0].split(".")[0] for o in got["owner"]} == {"Wing"}, "a guide makes no panel of its own"
        assert not any("guide" in n for found in got["on_line"].values() for n in found), "and it is no line of the car"
    assert told["off"] == [] and told["hand"][0]["by"] == "plan" and told["hand"][0]["used"]
    assert told["own"] and told["own"][0]["by"] == "net"
    assert share["own"] <= share["off"] + 0.01


def test_a_guide_outside_the_panel_is_refused():
    C, lines, nodes = wing()
    spec = dict(nodes=nodes, panels={"Wing": ["Top: b > d", "Gap: d > e", ["SillF: e > f", "Arch: f > g", "SillA: g > a"], "Front: a > b"]}, even_mm=70, weave=True, snap_mm=3, part_of_car=[500, 300], guides={"Wing": [["f", [2000, 800, 330]]]})
    try:
        cage.build(spec, lines, 6.0)
    except ValueError as error:
        assert "guides" in str(error)
    else:
        raise AssertionError("a guide far outside was taken")


def test_parting_lines_go_on_into_each_other():
    C = {"A": np.array([[0, 700, 0], [500.0, 700, 0]]), "B": np.array([[200.0, 700, 500], [200, 700, 6.0]]), "F_help": np.array([[200.0, 700, 5], [300, 700, 5]])}
    told = edit.joined(C, ["A", "B"])
    assert [t["end"] for t in told if t["to"] == "A"] == ["B@end"] and np.allclose(C["B"][-1], [200, 700, 0])
    P, Q, i = grid(np.arange(6) * 50.0, np.arange(6) * 50.0)
    run = lambda ids: {weave.key(int(a), int(b)): {"Cut"} for a, b in zip(ids[:-1], ids[1:])}
    through, short = run(i[:, 2]), run(i[:4, 2])
    assert live.open_shuts(P, Q, list(through), through) == []
    left = live.open_shuts(P, Q, list(short), short)
    assert len(left) == 1 and left[0]["line"] == "Cut" and np.allclose(left[0]["xyz_mm"], P[i[3, 2]], atol=0.1)


def test_one_side_of_a_parting_line_is_laid_again():
    """Asked for the rear part only, the front part keeps every square, even with another size in the plan"""
    line = lambda p, q: np.linspace(p, q, 40)
    at = lambda x, z: [float(x), 700.0, float(z)]
    C = {"TopF": line(at(0, 500), at(400, 500)), "TopR": line(at(400, 500), at(900, 500)), "LowF": line(at(0, 0), at(400, 0)), "LowR": line(at(400, 0), at(900, 0)), "Shut": line(at(400, 0), at(400, 500)), "Front": line(at(0, 0), at(0, 500)), "Rear": line(at(900, 0), at(900, 500))}
    lines = cage.Lines({f"{n}.direct": dict(points_mm=X.tolist(), cyclic=False) for n, X in C.items()}, {})
    nodes = dict(a=at(0, 0), b=at(400, 0), c=at(900, 0), d=at(900, 500), e=at(400, 500), f=at(0, 500))
    panels = {"Door": ["TopF: f > e", "Shut: e > b", "LowF: b > a", "Front: a > f"], "Wing": ["TopR: e > d", "Rear: d > c", "LowR: c > b", "Shut: b > e"]}
    spec = dict(nodes=nodes, panels=panels, even_mm=60, weave=True, snap_mm=3, part_of_car=[450, 250], detach=["Shut*"])
    n = cage.build(spec, lines, 6.0)
    z = stay.pack(n, lines, stay.key(spec, {}, ["Shut*"]))
    coarse = stay.key(dict(spec, even_mm=90), {}, ["Shut*"])
    kept, anew, why = stay.follow([z], coarse, lines, {}, 8.0)
    assert kept is None and anew == {"Door", "Wing"}
    kept, anew, why = stay.follow([z], coarse, lines, {}, 8.0, ["Win*"])
    assert anew == {"Wing"} and {str(o).split("~")[0].split(".")[0] for o in kept["owner"]} == {"Door"} and why == "it was asked for"
    door = np.array([str(o).startswith("Door") for o in n["owner"]])
    assert len(kept["quads"]) == door.sum()
    old = {tuple(p) for p in np.round(n["points"][np.unique(n["quads"][door])], 3).tolist()}
    assert {tuple(p) for p in np.round(kept["points"], 3).tolist()} == old


def test_guide_cut_keeps_the_area():
    C, lines, nodes = wing()
    p = net.resolve(cage.layout(dict(nodes=nodes, panels={"Wing": ["Top: b > d", "Gap: d > e", ["SillF: e > f", "Arch: f > g", "SillA: g > a"], "Front: a > b"]}), lines)[0], lines.curves)[0]
    net.orient(p, 5.0)
    given = {n: c.p for n, c in lines.curves.items()}
    parts, told = guide.find(p, 70.0, given)
    area = lambda got: np.linalg.norm(np.cross(got[0][got[1][:, 2]] - got[0][got[1][:, 0]], got[0][got[1][:, 3]] - got[0][got[1][:, 1]]), axis=1).sum()
    X = np.vstack([q["path"].at(np.linspace(q["a"], q["b"], 60))[:-1] for q, _ in guide.ring(p)])
    whole = abs(np.sum(X[:, 0] * np.roll(X[:, 2], -1) - np.roll(X[:, 0], -1) * X[:, 2]))
    assert len(parts) == 2 and told["guides"] == 1 and told["after"] < guide.BETTER * told["cost"]
    assert abs(area(guide.lay(parts, 70.0, given)) / whole - 1) < 0.06


def frame(round_=0.0):
    """A window frame: a rail 50 mm high above a pillar 60 mm wide, cut on the slant where they meet. round_: radius of the outer corner"""
    at = lambda x, z: [float(x), 700.0, float(z)]
    line = lambda p, q: np.linspace(p, q, 40)
    o, g = at(600, 500), at(540, 450)
    C = {"Rail": line(at(0, 500), at(1200, 500)), "Shut": line(o, at(600, 0)), "InTop": line(at(0, 450), g), "InSide": line(g, at(540, 0))}
    if round_:
        a = np.linspace(np.pi / 2, 0, 20)
        arc = np.stack([600 - round_ + round_ * np.cos(a), np.full(20, 700.0), 500 - round_ + round_ * np.sin(a)], 1)
        m = arc[10]
        C["Rail"], C["Shut"], o = np.vstack([line(at(0, 500), arc[0]), arc[1:11]]), np.vstack([arc[10:], line(arc[-1], at(600, 0))[1:]]), m.tolist()
    lines = cage.Lines({f"{n}.direct": dict(points_mm=X.tolist(), cyclic=False) for n, X in C.items()}, {})
    nodes = dict(a=at(0, 500), o=o, z=at(600, 0), b=at(0, 450), g=g, y=at(540, 0))
    panels = {"Top": ["Rail: a > o", "o > g", "InTop: g > b", "b > a"], "Side": ["Shut: o > z", "z > y", "InSide: y > g", "g > o"]}
    return lines, dict(nodes=nodes, panels=panels, even_mm=50, weave=True, snap_mm=3, part_of_car=[300, 0])


def test_a_pillar_stands_square_below_its_rail():
    """No slanted cut like in a picture frame: the rail runs through, the pillar begins below it, and all squares are upright"""
    lines, spec = frame()
    got = cage.build(spec, lines, 6.0)
    told = got["woven"]["square_corners"]
    assert len(told) == 1 and told[0]["through"] == "Top" and abs(told[0]["degrees"] - 90) < 2
    slant = cage.build(dict(spec, guides=False), lines, 6.0)
    square = lambda n: weave.squareness(n["points"], n["quads"]).min()
    assert square(got) > 0.97 and square(slant) < 0.85 and slant["woven"]["square_corners"] == []
    P, Q = got["points"], got["quads"]
    area = np.linalg.norm(np.cross(P[Q[:, 2]] - P[Q[:, 0]], P[Q[:, 3]] - P[Q[:, 1]]), axis=1).sum() / 2
    assert abs(area - 2 * (600 * 50 + 60 * 450)) < 50


def test_a_round_corner_keeps_its_rows_going_round():
    lines, spec = frame(round_=48.0)
    assert cage.build(spec, lines, 6.0)["woven"]["square_corners"] == []


def test_every_part_takes_the_body_on_which_it_came_out_calmest():
    P, Q, i = grid(np.arange(0, 601, 60.0), np.arange(0, 301, 60.0))
    owner = ["Door" if x < 300 else "Wing" for x in P[Q].mean(1)[:, 0]]
    at = lambda x, z: [float(x), 700.0, float(z)]
    line = lambda p, q: np.linspace(p, q, 30)
    C = {"TopF": line(at(0, 300), at(300, 300)), "TopR": line(at(300, 300), at(600, 300)), "LowF": line(at(0, 0), at(300, 0)), "LowR": line(at(300, 0), at(600, 0)), "Shut": line(at(300, 0), at(300, 300)), "Front": line(at(0, 0), at(0, 300)), "Rear": line(at(600, 0), at(600, 300))}
    lines = cage.Lines({f"{n}.direct": dict(points_mm=X.tolist(), cyclic=False) for n, X in C.items()}, {})
    nodes = dict(a=at(0, 0), b=at(300, 0), c=at(600, 0), d=at(600, 300), e=at(300, 300), f=at(0, 300))
    panels = {"Door": ["TopF: f > e", "Shut: e > b", "LowF: b > a", "Front: a > f"], "Wing": ["TopR: e > d", "Rear: d > c", "LowR: c > b", "Shut: b > e"]}
    spec = dict(nodes=nodes, panels=panels, even_mm=60, weave=True, snap_mm=3, part_of_car=[300, 150], detach=["Shut*"])
    what = stay.key(spec, {}, ["Shut*"])
    first, second = (dict(stay.pack(cage.build(dict(spec, even_mm=mm), lines, 6.0), lines, what), folded=[], hurt=h) for mm, h in ((60, {"Door": 12.0}), (45, {"Wing": 7.0})))
    kept, anew, _ = stay.follow([first, second], what, lines, {}, 8.0)
    count = lambda n, p: sum(str(o).startswith(p) for o in n)
    owners = lambda z: __import__("json").loads(str(z["said"]))["owner"]
    assert not anew and count(kept["owner"], "Door") == count(owners(second), "Door") and count(kept["owner"], "Wing") == count(owners(first), "Wing")
    sore = [dict(z, hurt={"Door": 90.0 + k, "Wing": 7.0}) for k, z in enumerate((first, second))]  # hurt: what came out badly on every body so far is laid once more, the rest stays
    kept, anew, why = stay.follow(sore, what, lines, {}, 8.0, "hurt")
    assert anew == {"Door"} and {str(o).rstrip("~").split(".")[0] for o in kept["owner"]} == {"Wing"} and "90 degrees" in why


def test_a_strip_that_fades_into_a_needle_is_opened():
    """Two character lines run together and fade. The plan says so with the edit that helps, and the edit moves nothing where the lines are seen"""
    x = np.linspace(0, 700, 120)
    up, low = (np.stack([x, 800 + 0 * x, 900 + d * (5 + 95 * (x / 700) ** 1.5)], 1) for d in (0.5, -0.5))
    C = {"Up": up, "Low": low, "Rear": np.linspace(up[-1], low[-1], 20)}
    nodes = dict(a=up[0].tolist(), b=up[-1].tolist(), c=low[-1].tolist(), d=low[0].tolist())
    plan = dict(nodes=nodes, panels={"Haunch": ["Up: a > b", "Rear: b > c", "Low: c > d", "d > a"]}, stage="surface", snap_mm=5)
    lines = lambda C: cage.Lines({n: dict(points_mm=X.tolist(), cyclic=False) for n, X in C.items()}, {})
    folds = {"Up": dict(radius_mm=10, fade_mm=[200, 0]), "Low": dict(radius_mm=10, fade_mm=[200, 0])}
    (r,) = live.slivers(plan, lines(C), folds, 80.0)
    assert r["panel"] == "Haunch" and r["wide_mm"] < 7 and r["edit"]["op"] == "open"
    assert not live.slivers(plan, lines(C), {"Up": dict(radius_mm=10), "Low": dict(radius_mm=10)}, 80.0)  # still an edge there: the needle is the design
    edit.apply(C, [r["edit"]], nodes)
    assert not live.slivers(plan, lines(C), folds, 80.0)
    gap = np.linalg.norm(C["Up"] - C["Low"], axis=1)
    assert gap[:40].min() > 0.95 * r["edit"]["to_mm"] and np.abs(C["Up"] - up)[x > 480].max() < 0.6
    assert np.abs(np.diff(C["Up"][:, 2], 2)).max() < 0.05 and np.allclose(nodes["a"], C["Up"][0], atol=0.1)  # calm all the way, and its corner came along


def test_a_row_does_not_start_beside_a_corner_as_a_wedge():
    """A column whose point on the rim stands 3 mm beside the corner slides along the line until it begins as wide as it goes on"""
    P, Q, i = grid(np.arange(6) * 60.0, np.arange(4) * 60.0)
    on, C = outline(i, defaultdict(set), {}, P)
    X = P.copy()
    v, w = i[1, 0], i[0, 0]
    X[v] = X[w] + 0.05 * (P[v] - P[w])
    Y, count = stay.unpinched(dict(points=X, quads=Q, on_line=on), C)
    assert count == 1 and np.linalg.norm(Y[v] - Y[w]) > 20 and (np.delete(Y, v, 0) == np.delete(X, v, 0)).all()
    assert stay.unpinched(dict(points=P, quads=Q, on_line=on), C)[1] == 0


def test_rows_that_cross_their_edges_are_not_taken_for_fewer_poles():
    """leans says how badly rows cross the edges, and a former net that is otherwise as good may not bring them back"""
    X, P, Q, i, on, C = sheared(0)
    own = np.array(["Lamp"] * len(Q), object)
    a, inner = np.radians(35), i[1:-1, 1:-1].ravel()
    d = P[inner] - P[inner].mean(0)
    Y = P.copy()
    Y[inner] = P[inner].mean(0) + 0.8 * np.stack([d[:, 0] * np.cos(a) - d[:, 2] * np.sin(a), 0 * d[:, 0], d[:, 0] * np.sin(a) + d[:, 2] * np.cos(a)], 1)
    good, bad = (dict(points=x, quads=Q, owner=own, on_line=on) for x in (P, Y))
    assert sum(live.leans(good, 60.0)) < 0.05 and live.leans(bad, 60.0)[0] > 0.2
    asked = []
    was = stay.follow
    try:  # an earlier body offers the crooked net, with a better mark for everything but its rows
        stay.follow = lambda kept, *more: (bad, set(), None)
        dear = stay.poles
        stay.poles = lambda q: 99 if len(asked) == 0 and not asked.append(1) else 0
        n, told = stay.untangle(good, None, "", {}, 8.0, None, former=[dict(folded=[])], flow=lambda x: sum(live.leans(x, 60.0)))
    finally:
        stay.follow, stay.poles = was, dear
    assert n is good and not told
