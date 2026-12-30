"""Lines in, panels out. The neutral car is the known answer: its panels were written by hand"""

from pathlib import Path
import json
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import edit, fill, seed


def car(kind="suv"):
    d = seed.plan(dict(kind=kind))
    L, N, panels, look = seed.draw(d)
    spec = json.loads(json.dumps(seed.live_of(d, L, N, panels, look), default=lambda x: np.asarray(x).tolist()))
    return spec, {n: np.array(X, float) for n, X in L.items()}, {k: np.array(p, float) for k, p in N.items()}


def closed(panels, C, nodes, slack=3.0):
    """Every panel goes once around and every side of it runs along its line"""
    for p, sides in panels.items():
        loop = []
        for x in (x for s in sides for x in (s if isinstance(s, list) else [s])):
            n, _, ab = x.rpartition(":")
            stops = [k.strip() for k in ab.split(">")]
            loop += list(zip(stops[:-1], stops[1:]))
            for k in stops if n.strip() else ():
                assert edit.near(C[n.strip()], np.asarray(nodes[k]))[1] < slack, (p, k, n)
        assert all(a[1] == b[0] for a, b in zip(loop, loop[1:] + loop[:1])), (p, sides)


def across(C, panel, nodes, a=0.5, b=0.5):
    """A line through a panel from the middle of one side to the middle of the one across"""
    ends = []
    for side, t in ((panel[0], a), (panel[2], b)):
        X = fill.outline_of([side], C, nodes)
        ends.append(fill.place(X, t * edit.measure(X)[-1]))
    return fill.even(np.array(ends), 15.0)[0]


@pytest.mark.parametrize("kind", ("suv", "hatch", "wagon"))
def test_the_neutral_car_comes_back(kind):
    """With nothing but its lines every panel is found again, under its own name"""
    spec, C, N = car(kind)
    out, tidy, issues, helpers = fill.filled(spec, C, N)
    assert not issues and not helpers
    assert set(out["panels"]) == set(spec["panels"])
    for p, sides in spec["panels"].items():
        assert {n for n in fill.lines_of(out["panels"][p]) if not n.startswith("C_mid")} == fill.lines_of(sides), p
    mid = [X for n, X in tidy.items() if n.startswith("C_mid")]  # what was an edge without a line on the middle of the car has one now, or its corners would be free to leave the middle
    assert all(np.abs(X[:, 1]).max() == 0 for X in mid)
    closed(out["panels"], tidy, out["nodes"])
    assert out["look"] == spec["look"]


def test_a_new_line_makes_two_panels_of_one():
    spec, C, N = car()
    C["Swage"] = across(C, spec["panels"]["DoorF2"], N)
    out, tidy, issues, _ = fill.filled(spec, C, N)
    new = set(out["panels"]) - set(spec["panels"])
    assert not issues and new == {"DoorF2_1"} and set(spec["panels"]) <= set(out["panels"])
    assert all("Swage" in fill.lines_of(out["panels"][p]) for p in ("DoorF2", "DoorF2_1"))
    closed(out["panels"], tidy, out["nodes"])
    assert fill.material(out["look"], "DoorF2") and (fill.material(out["look"], "DoorF2_1") or fill.material(out["look"], "DoorF2"))[1:] == fill.material(out["look"], "DoorF2")[1:]


def test_a_crease_that_ends_in_the_metal_is_led_on():
    """A crease may fade away in the middle of a door. The squares still need a way on"""
    spec, C, N = car()
    X = across(C, spec["panels"]["DoorF2"], N)
    C["Swage"] = X[: len(X) // 2]
    out, tidy, issues, helpers = fill.filled(spec, C, N)
    assert not issues and len(helpers) == 1 and "DoorF2_1" in out["panels"]
    closed(out["panels"], tidy, out["nodes"])


def test_an_island_is_tied_to_the_shore():
    """A lamp in the middle of a panel touches nothing. Helpers part the ring around it"""
    spec, C, N = car()
    X = fill.outline_of(spec["panels"]["DoorF2"], C, N)
    m = fill.heart(X)[0]
    a = np.linspace(0, 2 * np.pi, 73)
    y = lambda q: q[1]
    for i in range(4):
        t = a[18 * i : 18 * i + 19]
        C[f"Lid_{i}"] = np.stack([m[0] + 90 * np.cos(t), np.full(19, y(m)), m[2] + 90 * np.sin(t)], 1)
    out, tidy, issues, helpers = fill.filled(spec, C, N, inside_={"Lid_*": "glass"})
    lids = [p for p, s in out["panels"].items() if all(n.startswith("Lid_") for n in fill.lines_of(s))]
    assert not issues and helpers and len(lids) == 1
    assert fill.material(out["look"], lids[0])[1] == "glass"
    closed(out["panels"], tidy, out["nodes"])


def test_a_line_that_parts_nothing_is_named():
    """It stops short of the edge and has another one running along: no helper can guess what was meant"""
    spec, C, N = car()
    X = across(C, spec["panels"]["DoorF2"], N)
    C["Swage"] = X[4:-4]
    before = len(fill.filled(spec, {n: Y for n, Y in C.items() if n != "Swage"}, N)[0]["panels"])
    out, tidy, issues, helpers = fill.filled(spec, C, N)
    assert (len(out["panels"]) == before + 1 and helpers) or any(i["where"] == "Swage" for i in issues)


def test_run(tmp_path):
    spec, C, N = car()
    C["Swage"] = across(C, spec["panels"]["DoorF2"], N)
    (tmp_path / "a").mkdir()
    (tmp_path / "a/lines.json").write_text(json.dumps({n: X.tolist() for n, X in C.items()}))
    (tmp_path / "a/live.json").write_text(json.dumps({**spec, "lines": "lines.json"}))
    (tmp_path / "fill.json").write_text(json.dumps(dict(plan="a/live.json")))
    r = fill.run(tmp_path / "fill.json", tmp_path / "out")
    assert r["status"] == "PASS" and r["brief"]["new"] == ["DoorF2_1"] and not r["brief"]["gone"]
    assert (tmp_path / "out/cells.jpg").exists()
    plan = json.loads((tmp_path / "out/live.json").read_text())
    closed(plan["panels"], {n: np.array(X) for n, X in json.loads((tmp_path / "out/lines.json").read_text()).items()}, plan["nodes"])


def test_the_end_of_a_spoiler():
    """Five edges leave a corner that points into the air, in all directions. The order they are walked in is found by trying"""
    spec, C, N = car()
    tip = min((C["GlassSide"][e] for e in (0, -1)), key=lambda p: -p[2])
    y = np.linspace(tip[1], 0, 40)
    k = 1 - (y / tip[1]) ** 4
    C["SpoilLow"] = np.stack([tip[0] + 90 * k, y, tip[2] - 5 * k], 1)
    C["GlassTop"] = np.stack([tip[0] + 60 * k, y, tip[2] - 70 * k], 1)
    out, tidy, issues, _ = fill.filled(spec, C, N, inside_={"RoofRear SpoilLow": "gloss black"})
    assert not issues, issues
    assert len(out["panels"]) == len(spec["panels"]) + 2
    face = next(p for p, s in out["panels"].items() if {n for n in fill.lines_of(s) if n[:2] != "C_"} == {"RoofRear", "SpoilLow"})
    assert fill.material(out["look"], face)[1] == "gloss black"


def test_a_name_that_is_not_there_is_no_reason_to_stop():
    spec, C, N = car()
    out, _, issues, _ = fill.filled(spec, C, N, look={"Roof": "gloss black", "Wing7": "paint"})
    assert fill.material(out["look"], "Roof")[1] == "gloss black" and [i["code"] for i in issues] == ["NO_SUCH_PANEL"]


def test_a_helper_side_by_side_with_a_line():
    """It leaves its corner at 5 degrees to a drawn line. No square fits between the two"""
    x = np.linspace(0, 600, 61)
    fine = {"Low": np.stack([x, np.full(61, 800.0), np.full(61, 300.0)], 1)}
    a = np.array([0.0, 800.0, 300.0])
    assert fill.grazes(a, np.array([600.0, 800.0, 350.0]), fine)
    assert not fill.grazes(a, np.array([500.0, 800.0, 700.0]), fine) and not fill.grazes(a, np.array([90.0, 800.0, 305.0]), fine)


def test_two_lines_that_leave_a_corner_side_by_side():
    """They cross once more 8 mm on. It is one corner, not two"""
    s = np.linspace(0, 400, 201)
    A = np.stack([s, np.full(201, 800.0), 500 + 0.02 * s], 1)
    B = np.stack([s, np.full(201, 800.0), 500 + 0.9 * np.maximum(s - 9, 0) ** 1.02 + 0.02 * np.minimum(s, 9)], 1)
    G = fill.Graph({"A": A, "B": B}, {"old": np.array([8.0, 800.0, 500.16])}, centre=False)
    assert len([k for k, p in G.at.items() if p[0] < 20]) == 1


def test_nobody_needs_a_fifth_way_out_of_a_corner():
    """A helper that somebody wrote for the old car hangs at a corner where a new line has come in. Four lines leave from there already"""
    ray = lambda deg: np.stack([np.linspace(0, 400, 81) * np.cos(np.radians(deg)), np.full(81, 800.0), 500 + np.linspace(0, 400, 81) * np.sin(np.radians(deg))], 1)
    fine = {"Through": np.vstack([ray(180)[:0:-1], ray(0)]), "Up": ray(90), "Down": ray(-90)}
    a, b = np.array([0.0, 800.0, 500.0]), ray(45)[-1]
    assert fill.grazes(a, b, fine, new={"Down"}) and not fill.grazes(a, b, fine)
    fine.pop("Down")
    assert not fill.grazes(a, b, fine, new={"Up"})


def test_what_ends_in_the_middle_is_in_the_middle():
    """The place it takes over from the old line lay 4 mm beside it, and the half of a car would have had a slot there"""
    y = np.linspace(0, 700, 141)
    G = fill.Graph({"Low": np.stack([0 * y - 2100, y, 0 * y + 300], 1)}, {"nose": np.array([-2101.0, 3.9, 301.0])}, centre=False)
    assert G.at["nose"][1] == 0


def test_two_lines_from_one_place_to_the_other():
    """A window edge leaves the belt 7 mm behind the door gap. Both lines run from the one place to the other: that is one corner, and no side of a panel"""
    x = np.linspace(0, 600, 121)
    Belt = np.stack([x, 0 * x + 780, 0 * x + 1120], 1)
    Door = np.stack([0 * x + 200, 0 * x + 780, 1120 - x], 1)
    Top = np.stack([200 + x, 0 * x + 780, 1120 + 1.3 * np.maximum(x - 7, 0)], 1)
    G = fill.Graph({"Belt": Belt, "Door": Door, "Top": Top}, {}, centre=False)
    assert len([k for k, p in G.at.items() if np.linalg.norm(p - [203, 780, 1120]) < 15]) == 1


def test_a_strip_is_cut_off_the_face_it_opens_into():
    """The band above a grille is 24 mm high and runs into a wide field. A modeller puts a cut at the inner corner. And both sides of it stay one part"""
    pt = lambda *P: even(np.array([[x, 800.0, z] for x, z in P]))
    even = lambda X: fill.even(X, 6.0)[0]
    C = dict(Front=pt((0, 400), (0, 424)), Top=pt((0, 424), (420, 424)), Brow=pt((420, 424), (800, 460)), Low=pt((0, 400), (430, 400)), Side=pt((430, 400), (520, 100)), Foot=pt((520, 100), (800, 100)), Rear=pt((800, 100), (800, 460)))
    C |= dict(Under=pt((0, 100), (520, 100)), Left=pt((0, 100), (0, 400)))
    body = np.array([[x, 800.0, z] for x in np.linspace(0, 800, 41) for z in np.linspace(100, 460, 19)])
    same, at, *_ = fill.panels_of(C, {}, body=body)
    assert len(same) == 2  # nobody has touched a line, so nobody cuts anything
    moved = {n: X + [0, 0, 12] for n, X in C.items()}
    parts, at, from_, faults, helpers, tidy = fill.panels_of(C, {}, old=same, old_C=moved, old_nodes={k: p + [0, 0, 12] for k, p in at.items()}, body=body)
    assert len(parts) == 3 and len(helpers) == 1 and not faults
    a, b = sorted(helpers[0], key=lambda p: p[2])
    assert np.linalg.norm(a - [430, 800, 400]) < 14 and np.linalg.norm(b - [420, 800, 424]) < 14
    strip, field = (next(p for p, s in parts.items() if n in fill.lines_of(s)) for n in ("Top", "Brow"))
    assert from_[strip] == from_[field] and strip.startswith(field)

