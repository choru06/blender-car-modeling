"""Lines drawn on photos of a car that is known, laid on a neutral car that is another one. No Blender, no real car"""

from pathlib import Path
import json
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import draw, edit, fill, fit, outline, seed
from test_fill import closed
from test_rules import camera
from test_seed import EYES, other_car

SIZE = (1600, 900)
EYE = {**EYES, "left": [-0.4, -11.0, 1.3]}


def shot(v):
    return camera(EYE[v], [0.1, 0.0, 0.75], f=2100.0, size=SIZE)


@pytest.fixture(scope="module")
def draft(tmp_path_factory):
    """The neutral car with the main sizes of the other one, and cameras that are right"""
    at = tmp_path_factory.mktemp("draft")
    (at / "seed.json").write_text(json.dumps(dict(kind="suv", length=4385, width=1810, height=1555, wheelbase=2620)))
    seed.run(at / "seed.json", at / "s")
    for v in EYE:
        cv2.imwrite(str(at / f"{v}.png"), np.full((SIZE[1], SIZE[0]), 128, np.uint8))
    (at / "request.json").write_text(json.dumps(dict(cameras={v: shot(v) for v in EYE}, images={v: f"{v}.png" for v in EYE})))
    return at


def clicks(X, v, count=7, noise=1.0, seed_=0):
    s = 1 if EYE[v][1] > 0 else -1
    uv = fit.shoot(fit.from_world(shot(v)), fill.even(X, edit.measure(X)[-1] / (count - 1))[0] * [1, s, 1], SIZE)
    return (uv + np.random.default_rng(seed_).normal(0, noise, uv.shape)).round(1).tolist()


def drawn(at, name, lines, **more):
    (at / f"{name}.json").write_text(json.dumps(dict(plan="s/live.json", cameras="request.json", images="request.json", lines=lines, **more)))
    r = draw.run(at / f"{name}.json", at / name)
    plan = json.loads((at / name / "live.json").read_text())
    return r, plan, {n: np.array(X) for n, X in json.loads((at / name / "lines.json").read_text()).items()}


def off(X, truth):
    """How far the drawn line lies beside the true one, away from its ends"""
    s = edit.measure(X)
    return np.array([edit.near(truth, p)[1] for p in X[(s > 40) & (s < s[-1] - 40)]])


def test_two_photos_place_a_line(draft):
    _, L, _ = other_car()
    names = ("Belt", "Shoulder", "ScreenSide")
    r, plan, C = drawn(draft, "two", {n: dict(corner=clicks(L[n], "corner"), side=clicks(L[n], "side", seed_=1), kind="crease" if n == "Shoulder" else "edge") for n in names})
    for n in names:
        e = off(C[n], L[n])
        assert np.median(e) < 12 and np.percentile(e, 90) < 25, (n, np.median(e), np.percentile(e, 90))
    assert "Shoulder" in plan["folds"] and "Belt" not in plan["folds"] and "Belt" in plan["surface"]["cuts"]
    assert {"Belt", "Shoulder", "ScreenSide"} <= set(plan["rules"]["leave"])
    closed(plan["panels"], C, plan["nodes"])
    assert not [i for i in r["issues"] if i["code"] in ("END_HANGS", "LINE_PARTS_NOTHING")], r["issues"]
    for f in ("cells.jpg", "side.jpg", "corner.jpg", "metal.json"):
        assert (draft / "two" / f).exists()


def test_one_photo_is_enough_for_a_start(draft):
    """Seen from one place only: it lies in the photo where it was drawn, and in depth on the skin of the draft"""
    _, L, _ = other_car()
    r, plan, C = drawn(draft, "one", dict(Shoulder=dict(side=clicks(L["Shoulder"], "side"), kind="crease", radius_mm=14)))
    assert r["brief"]["one_photo_only"] == ["Shoulder"] and plan["folds"]["Shoulder"] == dict(radius_mm=14)
    uv = fit.shoot(fit.from_world(shot("side")), C["Shoulder"], SIZE)
    true = fit.shoot(fit.from_world(shot("side")), L["Shoulder"], SIZE)
    assert np.median([edit.near(true, p)[1] for p in uv[10:-10]]) < 3
    assert np.median(off(C["Shoulder"], L["Shoulder"])) < 45


def test_the_other_half_comes_over(draft):
    """A photo of the left side draws the right half too"""
    _, L, _ = other_car()
    _, _, C = drawn(draft, "half", dict(Shoulder=dict(left=clicks(L["Shoulder"], "left"), other=clicks(L["Shoulder"], "other"), kind="crease")))
    assert C["Shoulder"][:, 1].min() > 300 and np.median(off(C["Shoulder"], L["Shoulder"])) < 20


def test_a_line_nobody_had(draft):
    """A crease of this car alone, across both doors: it parts their panels, and every panel still closes"""
    _, L, _ = other_car()
    low = L["Shoulder"] * [1, 1, 1] - [0, 0, 190.0]
    low = low[(low[:, 0] > L["DoorF"][:, 0].max() + 90) & (low[:, 0] < 800)]
    r, plan, C = drawn(draft, "own", dict(Swage=dict(side=clicks(low, "side"), corner=clicks(low, "corner", seed_=3), kind="crease", radius_mm=9, fade_mm=[80, 80])))
    assert plan["folds"]["Swage"] == dict(radius_mm=9, fade_mm=[80, 80])
    assert sum("Swage" in fill.lines_of(s) for s in plan["panels"].values()) >= 2 and r["brief"]["new"]
    closed(plan["panels"], C, plan["nodes"])


def test_two_photos_that_show_different_lines(draft):
    """Somebody follows the belt in one photo and the shoulder in the other under one name. That is said"""
    _, L, _ = other_car()
    r, *_ = drawn(draft, "mixed", dict(Belt=dict(side=clicks(L["Belt"], "side"), left=clicks(L["Shoulder"], "left"), corner=clicks(L["Belt"], "corner"), other=clicks(L["Shoulder"], "other"), kind="edge")))
    assert any(i["code"] == "PHOTOS_DISAGREE" and i["where"] == "Belt" for i in r["issues"])


def test_bent_keeps_the_middle():
    """What ends on the middle of the car stays there, however far the rest of it is moved"""
    X = np.stack([np.linspace(0, 10, 60), np.linspace(700, 0, 60), np.full(60, 500.0)], 1)
    Y = draw.bent(X, [(edit.measure(X)[-1] - 100, np.array([5.0, 9.0, 7.0]))])
    assert abs(Y[-1, 1]) < 1e-9 and np.linalg.norm(Y[0] - X[0]) < 1e-9
    assert np.abs(np.diff(Y, axis=0)).max() < 30


def test_ends_a_finger_apart_are_one_corner():
    a = np.stack([np.linspace(0, 600, 61), np.full(61, 800.0), np.full(61, 500.0)], 1)
    b = np.stack([np.full(61, 607.0), np.full(61, 802.0), np.linspace(505, 1100, 61)], 1)
    c = np.stack([np.full(61, 300.0), np.full(61, 800.0), np.linspace(512, 1000, 61)], 1)
    C = dict(A=a, B=b, C=c)
    draw.one_corner(C, [])
    assert np.linalg.norm(C["A"][-1] - C["B"][0]) < 0.6  # two ends
    assert edit.near(C["A"], C["C"][0])[1] < 0.6  # and one that stopped short of a line


def test_a_corner_in_two_photos_is_a_place(draft):
    """Lamp edges that end on one pixel in two photos meet where the looks cross, whatever skin the draft has there"""
    _, L, N = other_car()
    ends = {n: X for n, X in L.items() if n in ("TailTop", "TailOut")}
    a, b = min(((i, j) for i in (0, -1) for j in (0, -1)), key=lambda k: np.linalg.norm(ends["TailTop"][k[0]] - ends["TailOut"][k[1]]))
    true = ends["TailTop"][a]
    lines = {n: dict(side=clicks(X, "side", noise=0.4), back=clicks(X, "back", noise=0.4, seed_=5), kind="edge") for n, X in ends.items()}
    _, plan, C = drawn(draft, "corner_place", lines)
    got = min((C[n][e] for n in ends for e in (0, -1)), key=lambda p: np.linalg.norm(p - true))
    assert np.linalg.norm(got - true) < 25
    assert min(np.linalg.norm(C["TailTop"][i] - C["TailOut"][j]) for i in (0, -1) for j in (0, -1)) < 0.7


def test_doors_are_one_sheet_and_a_crease_parts_two(draft):
    """A car is pressed first and cut afterwards"""
    _, L, _ = other_car()
    _, plan, C = drawn(draft, "sheets", dict(Shoulder=dict(side=clicks(L["Shoulder"], "side"), corner=clicks(L["Shoulder"], "corner", seed_=2), kind="crease", turn_deg=12)))
    of = {p: g for g, ps in plan["surface"]["sheets"].items() for p in ps}
    assert set(of) == set(plan["panels"])
    assert of["DoorF2"] == of["DoorR2"] and of["DoorF1"] == of["DoorR1"] and of["DoorF1"] != of["DoorF2"]
    assert plan["folds"]["Shoulder"]["turn_deg"] == 12
    metal = json.loads((draft / "sheets/metal.json").read_text())
    assert len(metal["DoorF2"]) > 10


def test_a_crease_that_ends_nowhere_dies_away(draft):
    """It fades where it ends amid metal, not where another crease goes on, and not where somebody said how"""
    _, L, _ = other_car()
    X = L["Shoulder"] - [0, 0, 200.0]
    X = X[(X[:, 0] > -500) & (X[:, 0] < 0)]
    said = dict(side=clicks(X, "side"), corner=clicks(X, "corner", seed_=2), kind="crease", radius_mm=9)
    _, plan, _ = drawn(draft, "fades", dict(Swage=said))
    assert all(60 < f <= draw.FADE for f in plan["folds"]["Swage"]["fade_mm"])
    _, plan, _ = drawn(draft, "told", dict(Swage={**said, "fade_mm": [30, 0]}))
    assert plan["folds"]["Swage"]["fade_mm"] == [30, 0]


def test_every_line_says_how_well_it_is_known(draft):
    """Well across the look, poorly along it"""
    _, L, _ = other_car()
    _, plan, C = drawn(draft, "sure", dict(Shoulder=dict(side=clicks(L["Shoulder"], "side"), kind="crease")))
    rows = np.array(json.loads((draft / "sure/certain.json").read_text())["Shoulder"])
    sd = np.sqrt(rows[:, 1:4]).mean(0)  # seen from the side only: x and z are known, y is not
    assert sd[1] > 12 and sd[1] > 1.8 * max(sd[0], sd[2])


def test_the_point_of_a_hollow_is_led_on():
    """A ridge below and a hollow above that meet in a point amid a door: above and below the metal faces two ways"""
    x = np.linspace(-400, 400, 81)
    at = lambda z: np.stack([x, np.full(81, 850.0), z], 1)
    C = dict(Low=at(300 + 0 * x), Up=at(300 + 60 * (1 - (x / 400) ** 2)), Front=np.stack([np.full(41, -600.0), np.full(41, 850.0), np.linspace(100, 700, 41)], 1), Back=np.stack([np.full(41, 620.0), np.full(41, 850.0), np.linspace(100, 700, 41)], 1))
    u, v = np.meshgrid(np.linspace(-700, 700, 30), np.linspace(50, 750, 16), indexing="ij")
    P = np.stack([u, np.full_like(u, 850.0), v], 2)
    T = np.concatenate([np.stack([P[:-1, :-1], P[1:, :-1], P[1:, 1:]], 2).reshape(-1, 3, 3), np.stack([P[:-1, :-1], P[1:, 1:], P[:-1, 1:]], 2).reshape(-1, 3, 3)])
    names = draw.tongues(C, {"Low": 0, "Up": 0}, dict(Low=dict(turn_deg=18), Up=dict(turn_deg=-6)), T)
    assert len(names) == 2 and all(n.startswith("F_") for n in names)
    assert {round(float(C[n][-1][0]) / 10) for n in names} == {-60, 62}
    C2 = {n: X for n, X in C.items() if not n.startswith("F_")}
    assert draw.tongues(C2, {"Low": 0, "Up": 0}, dict(Low=dict(turn_deg=25), Up=dict(turn_deg=25)), T) == []  # two ridges with a trough between them


def test_a_line_clicked_on_the_side_of_another():
    q = lambda *p: np.array(p, float)
    seen = dict(A=[("P", None, q([0, 0], [500, 0]))], B=[("P", None, q([0, 9], [500, 60]))], C=[("P", None, q([100, 0.5], [100, -300]))])
    ends = {"P": [(n, e, seen[n][0][2][e], q(1, 0)) for n in seen for e in (0, -1)]}
    assert draw.rests_on(ends, {n: {} for n in seen}, seen, {"P": (1600, 900)})["C", 0] == "A"


def sky_line(T, v, lo, hi, step=14):
    """The upper edge of a car against the sky, as somebody would click it"""
    both = np.concatenate([T, T * [1, -1, 1]])
    m = outline.paint(both.reshape(-1, 3), np.arange(3 * len(both)).reshape(-1, 3), fit.from_world(shot(v)), SIZE)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return [[float(x), float(np.flatnonzero(m[:, x])[0])] for x in range(lo, hi, step)]


def test_the_outline_bends_the_draft(draft):
    """The draft knows its edges, and the pane bulges between them by 60 mm too little. Only the outline shows it. The edges stay"""
    plan = json.loads((draft / "s/live.json").read_text())
    C = {n: np.array(X, float) for n, X in json.loads((draft / "s/lines.json").read_text()).items() if len(X) > 1}
    nodes = {k: np.array(p, float) for k, p in plan["nodes"].items() if not isinstance(p, str)}
    metal = (plan.get("surface") or {}).get("metal") or {}
    metal = json.loads((draft / "s" / metal).read_text()) if isinstance(metal, str) else metal
    T = draw.skin_of(plan, C, nodes, metal)
    more = lambda X: np.stack([0 * X[..., 0], 0 * X[..., 0], 60 * np.exp(-(((X[..., 0] + 200) / 420) ** 2) - (X[..., 1] / 330) ** 2)], -1)
    true = T + more(T)
    marks = {"side": [sky_line(true, "side", 560, 980)]}
    cams, sizes = {"side": fit.from_world(shot("side"))}, {"side": SIZE}
    held, sure = draw.anchors(C, None, draft)
    now, first = held.copy(), outline.touched(T, marks, cams, sizes)
    assert np.median([abs(r["mm"]) for r in first]) > 8
    for _ in range(5):
        move = outline.pulled(outline.touched(T, marks, cams, sizes), held, now, sure)
        now, T = move(now), move(T)
    assert np.median([abs(r["mm"]) for r in outline.touched(T, marks, cams, sizes)]) < 2
    assert np.median(np.linalg.norm(now - held, axis=1)) < 6
    side = dict(side=clicks(C["Shoulder"], "side"), corner=clicks(C["Shoulder"], "corner", seed_=2), kind="crease")
    r, plan, _ = drawn(draft, "outlined", dict(Shoulder=side), outline=marks)
    a, b = r["brief"]["outline_mm"]["side"]
    assert b < 2 < a
    rim = plan["surface"]["rim"]
    assert len(rim) > 10 and {x["panel"] for x in rim} <= set(plan["panels"]) and all(x["round"] for x in rim)


def test_two_photos_need_no_draft():
    """The skin lies 90 mm too deep and leans. Two looks from different sides cross where the line is, all the same"""
    s = np.linspace(-500, 500, 80)
    X = np.stack([s, 850 - 40 * (s / 500) ** 2, 700 + 170 * np.sin(s / 260)], 1)
    a, b = np.meshgrid(np.linspace(-1500, 1500, 24), np.linspace(200, 1500, 12), indexing="ij")
    P = np.stack([a, 760 + 0.09 * a, b], 2)
    T = np.concatenate([np.stack([P[:-1, :-1], P[1:, :-1], P[1:, 1:]], 2).reshape(-1, 3, 3), np.stack([P[:-1, :-1], P[1:, 1:], P[:-1, 1:]], 2).reshape(-1, 3, 3)])
    cams = {v: fit.from_world(shot(v)) for v in ("side", "corner")}
    q = lambda v: draw.reading(clicks(X, v, count=11, noise=0.5), None, "crease", 0)
    Y, sure, miss, _ = draw.laid([(v, None, q(v)) for v in cams], cams, dict.fromkeys(cams, SIZE), T)
    e = np.array([edit.near(X, p)[1] for p in Y[4:-4]])
    assert np.median(e) < 6 and np.percentile(e, 90) < 40 and miss < 1.5  # where it runs level at its ends the photos say less


def test_a_level_line_does_not_jump_to_its_upright_end():
    """A brow: level first, then down. The looks along its level part miss it in the other photo by a hair and meet the upright part instead"""
    a = np.linspace(0, 1, 40)[:, None]
    X = np.vstack([np.array([-2000, 420.0, 760]) + a * [150, 330, 6], np.array([-1850, 750.0, 766]) + a[1:] * [30, 25, -260]])
    from_front, from_corner = (camera(e, [0.1, 0.0, 0.75], f=2600.0, size=SIZE) for e in ([-13.0, -0.4, 1.2], [-9.0, 6.0, 0.9]))
    cams = dict(front=fit.from_world(from_front), corner=fit.from_world(from_corner))
    u, v = np.meshgrid(np.linspace(0, 1000, 24), np.linspace(300, 1000, 12), indexing="ij")
    P = np.stack([-2080 + 0.0004 * u**2, u, v], 2)
    T = np.concatenate([np.stack([P[:-1, :-1], P[1:, :-1], P[1:, 1:]], 2).reshape(-1, 3, 3), np.stack([P[:-1, :-1], P[1:, 1:], P[:-1, 1:]], 2).reshape(-1, 3, 3)])
    uv = {k: fit.shoot(c, X, SIZE) for k, c in cams.items()}
    uv["corner"][:, 1] += 2.5  # no camera is found to the pixel
    Y, *_ = draw.laid([(k, 1.0, draw.reading(uv[k][::6], None, "crease", 0)) for k in cams], cams, dict.fromkeys(cams, SIZE), T)
    assert np.abs(np.diff(Y[:, 0])).max() < 40 and np.percentile([edit.near(X, p)[1] for p in Y], 90) < 70


def test_beside_and_bolted_on(draft):
    """The roof ends under a spoiler, where no photo looks. That is said in mm beside the edge everybody sees, and the edge itself is no metal of the body"""
    _, L, _ = other_car()
    Z = L["RoofRear"]
    edge = {**{v: clicks(Z, v, noise=0.3, seed_=i) for i, v in enumerate(("back", "side"))}, "kind": "part"}
    r, plan, C = drawn(draft, "wing", dict(WingEdge=edge, RoofRear=dict(beside="WingEdge", mm=[[0, 0, 0], [-60, 0, 5], [-60, 0, 5]], kind="crease")))
    lone = json.loads((draft / "wing/part_lines.json").read_text())
    assert "WingEdge" in lone and "WingEdge" not in C and not any("WingEdge" in json.dumps(s) for s in plan["panels"].values())
    X, Y = np.array(lone["WingEdge"]), C["RoofRear"]
    X, Y = (A if A[0, 1] < A[-1, 1] else A[::-1] for A in (X, Y))  # it was clicked from the middle outwards
    assert -85 < Y[-1, 0] - X[-1, 0] < -30 and abs(Y[0, 0] - X[0, 0]) < 15


def test_corners_that_are_two_corners(draft):
    """Lamp edges end on one corner in this photo and on another one in that"""
    _, L, _ = other_car()
    lines = {n: dict(side=clicks(L[n], "side", noise=0.3), back=clicks(L[n], "back", noise=0.3), kind="edge") for n in ("TailTop", "TailOut")}
    k = min(((i, j) for i in (0, -1) for j in (0, -1)), key=lambda k: np.linalg.norm(L["TailTop"][k[0]] - L["TailOut"][k[1]]))
    p = lines["TailTop"]["back"][k[0]]
    lines["TailTop"]["back"][k[0]] = lines["TailOut"]["back"][k[1]] = [p[0], p[1] + 14]
    r, *_ = drawn(draft, "astray", lines)
    assert any(i["code"] == "CORNERS_DISAGREE" and "TailTop" in i["where"] for i in r["issues"])


def test_a_line_goes_along_as_a_whole():
    """The outline had a bump of 9 mm where a roof rail stood before the sky, and the whole roof came up by 20"""
    x = np.linspace(0, 1500, 151)
    X = np.stack([x, 0 * x + 600, 1500 - ((x - 750) / 750) ** 2 * 40], 1)
    Y = X + np.stack([0 * x, 0 * x, 20 + 9 * np.exp(-(((x - 500) / 60) ** 2))], 1)
    Z = draw.along(X, Y)
    up = (Z - X)[:, 2]
    assert abs(up.mean() - 20.7) < 0.5 and np.ptp(up) < 4 and np.abs(np.diff(up, 2)).max() < 0.02
    assert np.allclose(draw.along(X * [1, 0, 1], Y * [1, 0, 1])[:, 1], 0)


def test_what_only_a_helper_parts_is_one_sheet():
    """A lamp in the corner of a bumper: the ring around it is in several pieces in the plan and in one on the car. The lamp lies in it"""
    line = lambda *P: fill.even(np.array([[x, 800.0, z] for x, z in P]), 5.0)[0]
    C = dict(Front=line((0, 200), (0, 1000)), Rear=line((1400, 200), (1400, 1000)), Low=line((0, 200), (1400, 200)), Top=line((0, 1000), (1400, 1000)))
    C |= dict(LampUp=line((500, 600), (600, 730), (860, 730), (900, 600)), LampLow=line((500, 600), (640, 480), (800, 480), (900, 600)))
    x, z = np.meshgrid(np.linspace(0, 1400, 57), np.linspace(200, 1000, 33))
    P = np.stack([x, 0 * x + 800, z], -1)
    a, b, c, d = P[:-1, :-1].reshape(-1, 3), P[:-1, 1:].reshape(-1, 3), P[1:, 1:].reshape(-1, 3), P[1:, :-1].reshape(-1, 3)
    T = np.vstack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    panels, at, *_ = fill.panels_of(C, {}, body=P.reshape(-1, 3))
    lamp = next(p for p, s in panels.items() if set(fill.lines_of(s)) == {"LampUp", "LampLow"})
    assert len(panels) > 2
    assert len(draw.pressed(panels, at, C, T, set(), [[lamp, "lamp"]])) == 1
    parted = draw.pressed(panels, at, C, T, {"Lamp*"}, [[lamp, "lamp"]])  # drawn as a step it is no longer flush
    assert [lamp] in parted and len(parted) == 2


def nose(front, corner, X, wrong=2.0):
    """A line across the nose, clicked in two photos of which one has its camera off by a little, on a skin that is wrong"""
    cams = dict(front=fit.from_world(front), corner=fit.from_world(corner))
    u, v = np.meshgrid(np.linspace(-1000, 1000, 48), np.linspace(200, 1000, 12), indexing="ij")
    P = np.stack([-2060 + 0.0002 * u**2 + 12 * np.sin(u / 90), u, v], 2)
    T = np.concatenate([np.stack([P[:-1, :-1], P[1:, :-1], P[1:, 1:]], 2).reshape(-1, 3, 3), np.stack([P[:-1, :-1], P[1:, 1:], P[:-1, 1:]], 2).reshape(-1, 3, 3)])
    uv = {k: fit.shoot(c, X, SIZE) for k, c in cams.items()}
    uv["corner"][:, 1] += wrong * np.sin(np.arange(len(X)) / 3.0)
    return draw.laid([(k, 1.0, draw.reading(uv[k][::4], None, "crease", 0)) for k in cams], cams, dict.fromkeys(cams, SIZE), T[(T[:, :, 1] > -5).all(1)], spine=[np.array([[X[0, 0], 0, 250], [X[0, 0], 0, 500.0]])])


def test_a_line_across_the_nose_is_one_bow():
    """Two pixels of error are 40 mm more depth here and 40 less there. No car has a nose that goes in and out"""
    y = np.linspace(0, 640, 60)
    X = np.stack([-2150 + 60 * (y / 640) ** 2 + 90 * (y / 640) ** 6, y, 366 + 0 * y], 1)
    front, corner = (camera(e, [0.1, 0.0, 0.75], f=2600.0, size=SIZE) for e in ([-13.0, -0.4, 1.2], [-9.0, 6.0, 0.9]))
    Y, _, _, lead = nose(front, corner, X)
    Y = Y if Y[0, 1] < Y[-1, 1] else Y[::-1]
    grow = np.diff(np.interp(np.linspace(20, 590, 15), Y[:, 1], Y[:, 0]))
    assert (grow > -1).all() and (np.diff(grow) > -2).all(), grow.round(1)  # always farther back, and ever faster
    off = Y[:, 0] - np.interp(Y[:, 1], X[:, 1], X[:, 0])
    assert np.ptp(off) < 60, off.round()
    p = fit.shoot(fit.from_world(dict(front=front, corner=corner)[lead["photo"]]), Y * lead["flip"], SIZE)  # and it has not left its place in the photo that leads
    assert max(edit.near(lead["q"], a)[1] for a in p[2:-2]) < 0.7


def test_the_view_from_the_side_says_how_deep_the_middle_lies():
    eye, d = np.array([-9000.0, 10.0, 1200.0]), np.array([0.99, 0.0, -0.1])
    spine = [np.array([[-2100.0, 0, 300], [-2160, 0, 500], [-2100, 0, 900]])]
    at = draw.met_in_the_middle(eye, d / np.linalg.norm(d), 6950.0, spine)
    assert at is not None and abs(at[1]) < 1e-9 and edit.near(spine[0], at)[1] < 1
    assert draw.met_in_the_middle(eye + [0, 5000, 0], d / np.linalg.norm(d), 6950.0, spine) is None  # that look crosses the middle by itself


def test_a_corner_in_the_middle_of_a_line_is_named(draft):
    _, L, _ = other_car()
    a, b = clicks(L["Belt"], "side", noise=0.0), clicks(L["DoorF"], "side", noise=0.0)
    k = min(((i, j) for i in (0, -1) for j in (0, -1)), key=lambda k: np.linalg.norm(np.subtract(a[k[0]], b[k[1]])))
    both = [*(a if k[0] else a[::-1])[:-1], *(b if k[1] == 0 else b[::-1])]
    r, *_ = drawn(draft, "bend", dict(Frame=dict(side=both, kind="edge")))
    assert [i for i in r["issues"] if i["code"] == "CORNER_IN_LINE" and i["where"] == "Frame"]


def test_a_corner_keeps_its_place_in_a_short_line_too():
    """One photo looks along its fold, so there the two lines run on into each other. A line made simple bent away from the corner by the width of a hand"""
    knee, corner, door = np.array([[-1118, 776, 1060], [-1012, 726, 1102], [-804, 773, 1119.0]])
    up, side = (np.linspace(a, b, 14) for a, b in ((knee, corner), (corner, door)))
    up[4:10, 1] -= 9  # what two photos make of the depth in between
    cams = {v: fit.from_world(shot(v)) for v in ("side", "corner")}
    sizes = {v: SIZE for v in cams}
    curves = {n: {v: fit.shoot(cams[v], X * [1, np.sign(EYE[v][1]), 1], SIZE) for v in cams} for n, X in dict(Up=up, Side=side).items()}
    lines = {n: dict(kind="gap", **{v: q[[0, 6, -1]].tolist() for v, q in r.items()}) for n, r in curves.items()}
    ends = draw.ends_of(lines, cams)
    tips = draw.tips_of(lines, ends, sizes)
    a, b, c, d = np.array([[-2000, 800, 300], [100, 800, 300], [100, 780, 1600], [-2000, 780, 1600.0]])
    T = np.array([[a, b, c], [a, c, d]])
    first = {}
    for n, r in curves.items():
        X, sure, _, lead = draw.laid([(v, None, q) for v, q in r.items()], cams, sizes, T, tips=tips[n])
        lead["ends"] = {e: (X[e], float(sure[e])) for e in (0, -1)}
        first[n] = [lead, *lead["others"]]
    pins = draw.places(ends, tips, first, cams, sizes)
    for n, e in (("Up", -1), ("Side", 0)):
        X, *_ = draw.laid([(v, None, q) for v, q in curves[n].items()], cams, sizes, T, tips=tips[n], pins=pins[n])
        assert pins[n] and np.linalg.norm(X[e] - corner) < 9, (n, X[e])


def test_an_opening_that_no_longer_closes_is_named(draft):
    """The window frame of the draft runs from corner to corner. A drawing may take one of them away, and that is said instead of falling over it later"""
    _, L, _ = other_car()
    far = L["Belt"][len(L["Belt"]) // 5 :]
    r, plan, C = drawn(draft, "open", dict(Belt=dict(side=clicks(far, "side"), corner=clicks(far, "corner", seed_=1), kind="edge")))
    for f in (plan.get("frames") or {}).values():
        assert all(k.strip() in plan["nodes"] for side in f["around"] for k in side.split(":")[1].split(">"))


def test_where_two_lines_cross_is_a_place():
    """Two photos hardly say how deep a level line lies. The gap of a door that crosses it is known well, and there both are one place"""
    z = np.linspace(400, 1000, 40)
    gap = np.stack([0 * z + 280, 880 - ((z - 500) / 500) ** 2 * 30, z], 1)
    x = np.linspace(-500, 800, 60)
    swage = np.stack([x, 878 - ((x - 280) / 800) ** 2 * 12, 0 * x + 570], 1)
    cams = {v: fit.from_world(shot(v)) for v in ("side", "corner")}
    sizes = {v: SIZE for v in cams}
    curves = {n: {v: fit.shoot(cams[v], X * [1, np.sign(EYE[v][1]), 1], SIZE) for v in cams} for n, X in dict(Gap=gap, Swage=swage).items()}
    lines = {n: {v: q[::6].tolist() for v, q in r.items()} for n, r in curves.items()}
    a, b, c, d = np.array([[-2000, 835, 200], [2000, 835, 200], [2000, 835, 1300], [-2000, 835, 1300.0]])  # the draft lies 4 cm too deep
    T = np.array([[a, b, c], [a, c, d]])
    seen = {n: [(v, None, q) for v, q in r.items()] for n, r in curves.items()}
    first = {n: draw.read_first(r, cams, sizes, T, None, {}, ()) for n, r in seen.items()}
    ends = draw.ends_of(lines, cams)
    pins = draw.corners_first(ends, {n: {} for n in lines}, seen, first, cams, sizes, lines=lines)
    assert all(len(pins[n]["side", "in"]) == 1 for n in lines)
    truth = np.array([280, 878, 570.0])
    for n in lines:
        X, *_ = draw.laid(seen[n], cams, sizes, T, pins=pins[n])
        assert edit.near(X, truth)[1] < 7, (n, edit.near(X, truth))  # of 40
    assert draw.same_places(pins["Gap"], pins["Gap"]) and not draw.same_places(pins["Gap"], {})


def test_a_line_that_was_pulled_along_another_one_ends_where_it_touches_it():
    x = np.linspace(0, 400, 81)
    pillar = np.stack([x, 0 * x, 0 * x], 1)
    seam = np.vstack([np.stack([0 * x[:60] + 200, 300 - x[:60], 0 * x[:60]], 1), [[210, 1.0, 0], [225, 0.5, 0], [240, 0, 0]]])
    C = dict(Pillar=pillar, Seam=seam)
    draw.unhooked(C, ["Seam"])
    assert abs(C["Seam"][-1][0] - 200) < 14 and edit.near(pillar, C["Seam"][-1])[1] < 0.01 and np.allclose(C["Seam"][0], seam[0])
    tip = dict(Up=np.stack([x, x * 0.02, 0 * x], 1), Low=np.stack([x, -x * 0.02, 0 * x], 1))  # two lines that run together to a point stay as they are
    draw.unhooked(tip, ["Up", "Low"])
    assert len(tip["Up"]) == 81 and len(tip["Low"]) == 81


def test_a_guessed_click_is_named(draft):
    """The top of a door gap drowns in the glare of one photo and was clicked where it would run straight on. In space it then passes far beside the edge of the windows"""
    _, L, _ = other_car()
    gap = L["DoorM"] if L["DoorM"][0][2] > L["DoorM"][-1][2] else L["DoorM"][::-1]
    top = lambda v: fit.shoot(fit.from_world(shot(v)), gap[:1] * [1, 1 if EYE[v][1] > 0 else -1, 1], SIZE)[0]
    lines = {n: dict(side=clicks(X, "side", noise=0.2), corner=clicks(X, "corner", noise=0.2), kind="gap" if n == "DoorM" else "edge") for n, X in dict(Belt=L["Belt"], DoorM=gap).items()}
    for wrong in (0, 28):
        lines["DoorM"]["corner"][0] = (top("corner") + [wrong, 0]).round(1).tolist()
        r, *_ = drawn(draft, f"guessed{wrong}", lines)
        assert any(i["code"] == "PASSES_BEHIND" and "DoorM" in i["where"] for i in r["issues"]) == bool(wrong), (wrong, r["issues"])
