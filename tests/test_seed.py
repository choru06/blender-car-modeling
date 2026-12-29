"""The neutral car, and a car of another shape found from clicks in photos. The right answer is known, no Blender, no real car"""

from pathlib import Path
import json
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import casing, edit, fit, live, rules, seed, sheets
from test_rules import camera

KINDS = ("suv", "hatch", "wagon")
EYES = {"front": [-9.0, 0.6, 1.5], "corner": [-7.0, 5.5, 1.3], "side": [0.3, 11.0, 1.2], "back": [7.5, 5.0, 1.5], "tail": [10.0, -0.8, 1.6], "other": [-6.0, -7.0, 1.9]}


@pytest.mark.parametrize("kind", KINDS)
def test_neutral(kind):
    """Every panel closes, every side runs along its line, no line sways, wheel openings are round"""
    d = seed.plan(dict(kind=kind))
    L, N, panels, _ = seed.draw(d)
    for p, sides in panels.items():
        loop = []
        for s in sides:
            for x in s if isinstance(s, list) else [s]:
                n, _, ab = x.rpartition(":")
                a, b = (q.strip() for q in ab.split(">"))
                loop.append((a, b))
                for q in (a, b) if n.strip() else ():
                    assert edit.near(L[n.strip()], N[q])[1] < 1.5, f"{p}: {q} lies beside {n}"
        assert all(a[1] == b[0] for a, b in zip(loop, loop[1:] + loop[:1])), p
    for n, X in L.items():
        if n.startswith("Arch"):
            hub = N["sf" if n[4] == "F" else "sr"][0] * 0 + (-1 if n[4] == "F" else 1) * d["wheelbase"] / 2
            r = np.hypot(X[:, 0] - hub, X[:, 2] - d["tyre"] / 2)
            assert np.ptp(r) < 0.5
        assert np.abs(X[:, 1]).max() <= d["width"] / 2 + 30
    P = np.vstack(list(L.values()))
    assert abs(np.ptp(P[:, 0]) - d["length"]) < 0.012 * d["length"]


def other_car():
    """A car nobody drew: longer behind, lower, with another belt, face and tail"""
    d = seed.plan(dict(kind="suv", length=4350, width=1810, height=1610, wheelbase=2620))
    L, N, panels, _ = seed.draw(d)
    axle, hub = d["wheelbase"] / 2, d["width"] / 2 - 35
    N = {**N, "wf": np.array([-axle, hub, d["tyre"] / 2]), "wr": np.array([axle, hub, d["tyre"] / 2])}

    def bent(X):
        X = np.array(X, float)
        x, y, z = X.T
        up = np.clip((z - 700) / 900, 0, 1)
        nose, tail = np.clip((-x - axle) / 700, 0, 1), np.clip((x - axle) / 700, 0, 1)
        return np.stack([x + 45 * up * tail - 30 * nose * up + 35 * tail, y * (1 - 0.03 * up), z - 55 * up**2 + 30 * tail * up + 25 * np.sin(x / 900) * up * (1 - up) * 4], 1)

    return d, {n: bent(X) for n, X in L.items()}, {n: bent(p[None])[0] for n, p in N.items()}


def photos(tmp, N, L, noise=1.5, lines=False):
    rng = np.random.default_rng(1)
    out = {}
    for v, at in EYES.items():
        c = camera(at, [0.1, 0.0, 0.75], f=2100.0, size=(1600, 900))
        cam, side = fit.from_world(c), "right" if at[1] > 0 else "left"
        cv2.imwrite(str(tmp / f"{v}.png"), np.full((900, 1600), 128, np.uint8))
        marks, runs = {}, {}
        s = 1 if side == "right" else -1
        for n, p in N.items():
            q = p * [1, s, 1]
            out_ = np.array([0.35 * np.sign(p[0]) * (abs(p[0]) > 1500), s * (abs(p[1]) > 350), 0.6 * (p[2] > 1000)])
            if n not in fit.HELP and out_ @ (np.array(at) * 1000 - q) > 900 and not n[-1].isdigit():
                uv = fit.shoot(cam, q[None], (1600, 900))[0]
                if (uv > 5).all() and uv[0] < 1595 and uv[1] < 895:
                    marks[n] = (uv + rng.normal(0, noise, 2)).round(1).tolist()
        if lines and v in ("side", "corner", "back"):
            for n in ("ArchF", "ArchR", "Shoulder", "Belt"):
                uv = fit.shoot(cam, L[n][8:-8:12] * [1, s, 1], (1600, 900))
                runs[n] = (uv + rng.normal(0, noise, uv.shape)).round(1).tolist()
        out[v] = dict(image=f"{v}.png", side=side, marks=marks, lines=runs)
    return out


def test_fit(tmp_path):
    """Clicks with an unsteady hand give cameras and the whole car to about a centimetre"""
    d, L, N = other_car()
    ph = photos(tmp_path, N, L, lines=True)
    assert all(6 < len(p["marks"]) < 60 for p in ph.values())
    spec = dict(seed=dict(kind="suv", length=4385, width=1810, height=1555, wheelbase=2620), photos=ph, edges=False)
    (tmp_path / "fit.json").write_text(json.dumps(spec))
    r = fit.run(tmp_path / "fit.json", tmp_path / "out")
    got = {n: np.array(p) for n, p in json.loads((tmp_path / "out/live.json").read_text())["nodes"].items()}
    saved = json.loads((tmp_path / "out/request.json").read_text())["cameras"]
    landmarks = json.loads((tmp_path / "out/landmarks.json").read_text())
    for view, c in saved.items():
        assert round(c["f_px"]) == r["brief"]["photos"][view]["lens_px"]
        assert r["brief"]["photos"][view]["p95_px"] >= r["brief"]["photos"][view]["px"]
    assert {"wf", "wr"} <= set(landmarks)
    assert all(np.array_equal(value, landmarks[k]) for k, value in got.items())
    lines = {n: np.array(X) for n, X in json.loads((tmp_path / "out/lines.json").read_text()).items()}
    seen = {n for p in ph.values() for n in p["marks"]} & set(got)
    e = {n: np.linalg.norm(got[n] - N[n]) for n in seen if n not in ("fba", "aq", "dra", "qga")}  # those may slide along the opening
    assert np.median(list(e.values())) < 12, sorted(e.items(), key=lambda x: -x[1])[:8]
    assert max(p["px"] for p in r["brief"]["photos"].values()) < 4
    off = np.concatenate([[edit.near(L[n], p)[1] for p in lines[n][::10]] for n in ("ArchF", "ArchR", "Belt", "Shoulder", "ScreenSide", "HoodSide")])
    assert np.median(off) < 10 and np.percentile(off, 95) < 35
    # a wheel opening stays round and its trim keeps one width
    for n, inner in (("ArchF", "ArchFIn"), ("ArchR", "ArchRIn")):
        w = np.array([gap for _, gap, at in (edit.near(lines[n], p) for p in lines[inner]) if 1 < at < len(lines[n]) - 2])  # the inner edge runs on below the end of the outer one
        assert len(w) > 0.7 * len(lines[inner])
        assert np.ptp(w) < 0.14 * np.median(w)
    # corners lie on all their lines
    plan = json.loads((tmp_path / "out/live.json").read_text())
    for sides in plan["panels"].values():
        for x in (x for s in sides for x in (s if isinstance(s, list) else [s]) if ":" in x):
            n, ab = x.split(":")
            for q in ab.split(">"):
                assert edit.near(lines[n.strip()], got[q.strip()])[1] < 2.5
    assert r["brief"]["click_next"] is not None


def test_wrong_click(tmp_path):
    """One click on another corner is found and named, and does not pull the car"""
    d, L, N = other_car()
    ph = photos(tmp_path, N, L, noise=0.5)
    ph["side"]["marks"]["br"][0] += 90
    (tmp_path / "fit.json").write_text(json.dumps(dict(seed=dict(kind="suv", length=4385, height=1555, wheelbase=2620), photos=ph, edges=False)))
    r = fit.run(tmp_path / "fit.json", tmp_path / "out")
    assert "br@side" in r["brief"]["contradicts"]
    got = np.array(json.loads((tmp_path / "out/live.json").read_text())["nodes"]["br"])
    assert np.linalg.norm(got - N["br"]) < 30


def test_a_wheel_opening_stays_round(tmp_path):
    """The lamp of this car ends a hand higher above the wheel. That is no reason for the opening below it to follow"""
    d, L, N = other_car()
    ph = photos(tmp_path, N, L, noise=0.5)
    shot = lambda v, p: fit.shoot(fit.from_world(camera(EYES[v], [0.1, 0.0, 0.75], f=2100.0, size=(1600, 900))), np.array(p)[None], (1600, 900))[0].tolist()
    for v in ("side", "corner", "front"):
        ph[v]["marks"]["l3"] = shot(v, N["l3"] + [0, 0, 130.0])
    for p in ph.values():
        p["marks"] = {n: uv for n, uv in p["marks"].items() if n not in ("fba", "aq", "dra", "qga")}
    for told in (False, True):
        if told:  # and where somebody clicks its highest point it goes there
            top = L["ArchF"][L["ArchF"][:, 2].argmax()]
            ph["side"]["marks"]["awf"] = shot("side", top)
        (tmp_path / "fit.json").write_text(json.dumps(dict(seed=dict(kind="suv", length=4385, width=1810, height=1555, wheelbase=2620), photos=ph, edges=False)))
        fit.run(tmp_path / "fit.json", tmp_path / f"out{told}")
        X = np.array(json.loads((tmp_path / f"out{told}/lines.json").read_text())["ArchF"])
        nodes = json.loads((tmp_path / f"out{told}/live.json").read_text())["nodes"]
        assert "awf" not in nodes and "wf" not in nodes
        r = np.linalg.norm((X - N["wf"])[:, [0, 2]], axis=1)
        assert np.ptp(r) < 0.08 * r.mean(), (told, r.min(), r.max())
        assert abs(X[:, 2].max() - L["ArchF"][:, 2].max()) < (12 if told else 30)


def test_lines_on_both_sides_of_a_panel_never_cross():
    """An intake that sits lower than the neutral one runs into the edge below it. That edge gives way, and calmly, and it is said"""
    x = np.linspace(0, 1000, 101)
    row = lambda z: np.stack([x, 0 * x + 800, 0 * x + z], 1)
    L = dict(Up=row(500.0), Low=row(400.0))
    C = dict(Up=row(500.0) - [0, 0, 1] * (110 * np.exp(-(((x - 500) / 150) ** 2)))[:, None], Low=row(400.0))
    nodes = {k: X[e] for k, X, e in (("a", C["Up"], 0), ("b", C["Up"], -1), ("c", C["Low"], -1), ("d", C["Low"], 0))}
    panels = dict(Chin=["Up: a > b", "b > c", "Low: c > d", "d > a"])
    up = C["Up"].copy()
    told = fit.apart(C, L, nodes, panels, {}, {"a", "b"})
    np.testing.assert_allclose(C["Up"], up)  # the one that somebody clicked stays
    assert min(edit.near(C["Low"], p)[1] for p in up) > 0.8 * fit.LEAST and (up[:, 2] - C["Low"][:, 2]).min() > 0.8 * fit.LEAST
    assert np.abs(np.diff(C["Low"][:, 2], 2)).max() < 1.2 * np.abs(np.diff(up[:, 2], 2)).max()  # it bends as the other one does, with no step and no corner of its own
    assert [r["panel"] for r in told] == ["Chin"] and told[0]["mm"] < 0 and told[0]["moved"] == "Low"
    assert fit.apart(C, L, nodes, panels, {}, {"a", "b"}) == [] or fit.apart(C, L, nodes, panels, {}, {"a", "b"})[0]["mm"] > 15


def test_one_owner():
    """Two lines never lie on the same edge of a photo"""
    x = np.linspace(100, 500, 20)
    row = lambda name, was, found: (np.zeros((20, 3, 3)), np.zeros((20, 3)), np.ones(20), np.c_[x, np.full(20, found)], np.zeros((20, 2)), np.ones(20), name, 1.0, np.c_[x, np.full(20, was)])
    kept = fit.one_owner([row("GlassLow", 200.0, 203.0), row("GateFold", 230.0, 204.0)], 10)
    assert [o[6] for o in kept] == ["GlassLow"]
    kept = fit.one_owner([row("A", 200.0, 203.0), row("B", 230.0, 233.0)], 10)
    assert len(kept) == 2


def test_cut():
    """A cut says nothing about the shape of the metal, a line that shapes it does"""
    on = {"Fog_0": [1, 2, 3], "Fog_0~": [11, 12, 13], "Crease": [3, 4, 5]}
    assert sheets.cut_points(on, ["Fog_*"]) == {1, 2, 11, 12, 13}
    assert sheets.cut_points(on, []) == set()


def test_corner_follows():
    """However far a line has moved, the corner on it moves along"""
    old = {"Gate": np.c_[np.full(60, 1950.0), np.linspace(600, 0, 60), np.full(60, 748.0)], "Side": np.c_[np.full(20, 1950.0), np.full(20, 600.0), np.linspace(748, 1000, 20)]}
    C = {n: X + [110.0, 0, 0] for n, X in old.items()}
    nodes = live.follow({"end": [1950.0, 0, 748.0], "corner": [1950.0, 600.0, 748.0]}, old, C, {"Gate", "Side"})
    assert np.allclose(nodes["end"], [2060, 0, 748], atol=0.5) and np.allclose(nodes["corner"], [2060, 600, 748], atol=0.5)


def test_casing():
    """A window frame has one width all round, given once"""
    d = seed.plan(dict(kind="suv"))
    L, N, panels, look = seed.draw(d)
    spec = seed.live_of(d, L, N, panels, look)
    C = {n: X.copy() for n, X in L.items()}
    casing.framed(spec, C, lambda k: np.asarray(spec["nodes"][k], float))
    rim = np.vstack([X for n, X in C.items() if n.startswith("GlassR_")])
    around = [C[n] for n in ("DoorMU", "DoorTop", "CPillar")]
    w = np.array([min(edit.near(X, p)[1] for X in around) for p in rim if p[2] > N["bb"][2] + 90])
    assert abs(np.median(w) - 42) < 3 and np.percentile(np.abs(w - 42), 90) < 5
