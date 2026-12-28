"""A dark window with round corners in a flat side, photographed by four cameras. The drawing has it a few mm off, one line of it swaying. What comes back are straight sides and one radius"""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parents[1]
SCRIPTS = next(p for p in (HERE / "scripts", HERE / "blender-car-modeling" / "scripts") if p.exists())
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench  # noqa: E402
import edit  # noqa: E402
import form  # noqa: E402
import law  # noqa: E402
import live  # noqa: E402
import loops  # noqa: E402
import sheets  # noqa: E402
from test_witness import SIZE, camera  # noqa: E402

TRUE = np.array([[-400, 330], [420, 300], [350, 690], [-300, 700]], float)  # corners on the drawing board, x and z
ROUND = 45.0


def rounded(C, r, step=2.0):
    """A closed outline with straight sides and one radius"""
    out = []
    for i in range(len(C)):
        a, b, c = C[i - 1], C[i], C[(i + 1) % len(C)]
        u, v = (a - b) / np.linalg.norm(a - b), (c - b) / np.linalg.norm(c - b)
        half = np.arccos(np.clip(u @ v, -1, 1)) / 2
        m = b + (u + v) / np.linalg.norm(u + v) * r / np.sin(half)
        p, q = b + u * r / np.tan(half), b + v * r / np.tan(half)
        t = np.linspace(0, 1, 24)[:, None]
        w = (p - m) * (1 - t) + (q - m) * t
        out.append(m + w / np.linalg.norm(w, axis=1)[:, None] * r)
    P = np.vstack(out)
    P = np.vstack([P, P[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    t = np.arange(0, s[-1], step)
    return np.stack([np.interp(t, s, P[:, k]) for k in (0, 1)], 1)


def picture(cam, outline):
    """The side with its window, sharp only as far as pixels go"""
    k = 4
    M = np.array(cam["matrix_world"])
    X = np.c_[outline[:, 0], np.full(len(outline), 800.0), outline[:, 1]] / 1000
    q = (X - M[:3, 3]) @ M[:3, :3]
    uv = np.stack([SIZE[0] / 2 + cam["f_px"] * q[:, 0] / -q[:, 2], SIZE[1] / 2 - cam["f_px"] * q[:, 1] / -q[:, 2]], 1)
    big = np.full((SIZE[1] * k, SIZE[0] * k), 0.45, np.float32)
    cv.fillPoly(big, [np.round((uv + 0.5) * k * 16).astype(np.int32)], 0.03, cv.LINE_AA, 4)
    lin = cv.GaussianBlur(cv.resize(big, SIZE, interpolation=cv.INTER_AREA), (0, 0), 0.6) + np.random.default_rng(5).normal(0, 0.004, SIZE[::-1])
    g = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.maximum(lin, 1e-6) ** (1 / 2.4) - 0.055)
    return np.repeat((np.clip(g, 0, 1) * 255).round().astype(np.uint8)[..., None], 3, 2)


def cut(outline, corners):
    """The outline in four lines, each from one corner to the next"""
    at = [int(np.linalg.norm(outline - c, axis=1).argmin()) for c in corners]
    n = len(outline)
    return {f"Win_{i}": np.stack([(lambda P: np.c_[P[:, 0], np.full(len(P), 800.0), P[:, 1]])(outline[np.arange(at[i], at[i] + (at[(i + 1) % 4] - at[i]) % n + 1) % n])])[0] for i in range(4)}


def world(folder):
    body = folder / "body"
    body.mkdir()
    n = 81
    x, z = np.meshgrid(np.linspace(-1000, 1000, n), np.linspace(0, 1000, n))
    P = np.c_[x.ravel(), np.full(n * n, 800.0), z.ravel()]
    i = np.arange(n * n).reshape(n, n)
    q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    drawn = rounded(TRUE + [[5, -4], [-6, 3], [4, 5], [-3, -6]], 20.0)
    inside = np.array([cv.pointPolygonTest(drawn.astype(np.float32), (float(a), float(b)), False) >= 0 for a, b in P[q].mean(1)[:, [0, 2]]])
    np.savez(body / "finished.npz", points=P, quads=q, kind=np.zeros(len(q), np.int8), panel=np.where(inside, "Pane", "Side"))
    C = cut(drawn, TRUE)
    s = edit.measure(C["Win_1"])
    C["Win_1"][:, 0] += 3.0 * np.sin(s / s[-1] * np.pi) * np.sin(s / 45.0)  # read point by point it sways
    lines = {n: X.tolist() for n, X in C.items()}
    (body / "lines.json").write_text(json.dumps(lines))
    cams = {"P1": camera(0, 700, 2400), "P2": camera(-1500, 1300, 2300), "P3": camera(1600, 400, 2300), "P4": camera(500, 1500, 2300)}
    true = rounded(TRUE, ROUND)
    for v, c in cams.items():
        cv.imwrite(str(folder / f"{v}.png"), picture(c, true))
        cv.imwrite(str(folder / f"m{v}.png"), picture(c, drawn))
    (folder / "request.json").write_text(json.dumps({"cameras": cams, "images": {v: f"{v}.png" for v in cams}}))
    (folder / "drawn.json").write_text(json.dumps(lines))
    nodes = {f"w{k}": lines[f"Win_{k}"][0] for k in range(4)}
    ring = [f"Win_{k}: w{k} > w{(k + 1) % 4}" for k in range(4)]
    plan = {"lines": "drawn.json", "cameras": "request.json", "nodes": nodes, "panels": {"Pane": ring, "Side": ring[::-1]}, "look": [["Pane", "glass"], ["*", "paint"]], "gaps": {}, "edits": []}
    (folder / "live.json").write_text(json.dumps(plan))
    (folder / "loops.json").write_text(json.dumps({"plan": "live.json", "body": "body", "cameras": "request.json", "images": "request.json", "model": {v: f"m{v}.png" for v in cams}}))
    return true


class Window(unittest.TestCase):
    def test_straight_sides_and_one_radius_come_back(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            true = world(folder)
            (folder / "out").mkdir()
            r = loops.run(folder / "loops.json", folder / "out")
            L = {n: np.array(X) for n, X in json.loads((folder / "out" / "lines.json").read_text()).items()}
            p = json.loads((folder / "out" / "live.json").read_text())
            self.assertTrue((folder / "out" / "loops.jpg").exists())
        row = r["lines"][0]
        self.assertEqual((row["name"], row["taken"]), ("Win", "few numbers"))
        self.assertLess(row["held_out_mm"]["few numbers"][0], 0.5 * row["held_out_mm"]["as drawn"][0])
        X = np.vstack(list(L.values()))[:, [0, 2]]
        off = np.abs([cv.pointPolygonTest(true.astype(np.float32), (float(a), float(b)), True) for a, b in X])
        self.assertLess(np.median(off), 0.8)
        self.assertLess(np.percentile(off, 95), 2.5)
        for c in row["corners"]:
            self.assertLess(np.linalg.norm(TRUE - np.array(c["corner"])[[0, 2]], axis=1).min(), 7.0)  # a side drawn swaying may keep a little bow
            self.assertLess(abs(c["radius_mm"] - ROUND), 15)
        for k in range(4):  # and every line still ends in its corner
            self.assertLess(np.linalg.norm(L[f"Win_{k}"][0] - p["nodes"][f"w{k}"]), 0.1)
            self.assertLess(np.linalg.norm(L[f"Win_{k}"][-1] - p["nodes"][f"w{(k + 1) % 4}"]), 0.1)


    def test_a_line_is_not_bent_for_a_neighbour_that_never_met_it(self):
        """The tip of an opening that ends well before a crease was drawn on that crease. The photos say where it ends, the wish to meet says nothing, and no wish makes a corner rounder"""
        import witness

        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            world(folder)
            cams = json.loads((folder / "request.json").read_text())["cameras"]
            C = {n: np.array(X) for n, X in json.loads((folder / "drawn.json").read_text()).items()}
            photos, model = ({v: folder / f"{k}{v}.png" for v in cams} for k in ("", "m"))
            eyes = loops.Eyes(folder / "body", cams, photos, model)
            self.assertTrue(witness.tones)
            lines, closed = loops.strung(list(C), C)
            chain, own = loops.Chain("Win", lines, C, closed), loops.Carried("Win", lines, C, closed)
            x = loops.drawn(chain, eyes, False, own)[0]
            c = np.array(chain.radii(x)[1]["corner"])
            tip = chain.draw(x)[0]
            tip = tip[np.linalg.norm(tip - c, axis=1).argmin()]
            crease = lambda off: tip + [0, off, 0] + np.linspace(-200, 200, 201)[:, None] * [0, 0, 1.0]
            again = lambda **how: loops.fit(chain, eyes, False, own, rounds=4, x=x, **how)[0]
            base = again(meets=[(tip, crease(60.0), 0.7)])  # out of sight
            gone = lambda y: np.linalg.norm(chain.draw_at(y, x) - chain.draw_at(base, x), axis=1).max()
            near, far = gone(again(meets=[(tip, crease(3.0), 0.7)])), gone(again(meets=[(tip, crease(40.0), 0.7)]))
            self.assertLess(far, 1.0)
            self.assertGreater(near, 0.2)
            lies = [(1.0, lambda P: (P[:, 1] - 803.0, np.tile([0, 1.0, 0], (len(P), 1))), chain.draw(x)[0])]
            for a_, b_ in zip(chain.radii(x), chain.radii(again(lies=lies))):
                self.assertLess(abs(a_["radius_mm"] - b_["radius_mm"]), 3.0)


class Pieces(unittest.TestCase):
    def line(self, *P):
        return edit.even(np.array(P, float), 60) if hasattr(edit, "even") else loops.evenly(np.array(P, float), 5.0)

    def test_what_is_a_crease(self):
        plan = {"panels": {"A": ["Fold: a > b"], "B": ["Fold: b > a", "Rim: c > d", "Shut: e > f"], "G": ["Rim: d > c"], "D": ["Shut: f > e"]}, "look": [["G", "glass"], ["*", "paint"]], "gaps": {"Shut": 4}}
        self.assertEqual(loops.creases(plan), {"Fold"})

    def test_chains_by_name_and_by_ends(self):
        seg = lambda a, b: loops.evenly(np.array([a, b], float), 5.0)
        C = {"X_0": seg([0, 0, 0], [100, 0, 0]), "X_1": seg([100, 0, 0], [100, 0, 100]), "Top": seg([0, 0, 200], [100, 0, 200]), "Side": seg([100, 0, 200], [120, 0, 300]), "Low": seg([120, 0, 300], [0, 0, 310]), "Far": seg([500, 0, 0], [600, 0, 0])}
        got = loops.found(C)
        self.assertEqual(got["X"], ["X_0", "X_1"])
        self.assertEqual(sorted(sum((v for k, v in got.items() if k != "X"), [])), ["Low", "Side", "Top"])

    def test_a_line_with_a_corner_inside_is_no_side(self):
        t = np.linspace(0, 1, 80)[:, None]
        self.assertFalse(loops.hooked(np.array([0, 0, 0]) + t * [600, 0, 0] + np.sin(np.pi * t) * [0, 0, 60]))
        self.assertTrue(loops.hooked(np.vstack([np.array([0, 0, 0]) + t * [300, 0, 0], np.array([300, 0, 0]) + t[1:] * [0, 0, 300]])))

    def test_a_corner_is_where_curves_cross(self):
        a, b = loops.evenly(np.array([[0, 0, 0], [200, 0, 0]], float)), loops.evenly(np.array([[90, 0, -100], [110, 0, 100]], float))
        X = loops.crossing([80, 3, 20], [(a, 1.0), (b, 1.0)])
        self.assertLess(np.linalg.norm(X - [100, 0, 0]), 0.6)
        Y = loops.between(a, X, np.array([200.0, 0, 0]))
        self.assertLess(abs(Y[0, 0] - 100), 1)
        self.assertGreater(Y[-1, 0], 199)

    def test_the_miss_between_two_lines_does_not_count_the_way_along(self):
        a, b = loops.evenly(np.array([[0, 0, 0], [200, 0, 0]], float)), loops.evenly(np.array([[210, 4, -100], [210, 4, -8]], float))
        k, n, mm = loops.passing(a, b, np.array([205.0, 0, -4]))
        self.assertAlmostEqual(abs(mm), 4.0, places=1)
        self.assertGreater(abs(n[1]), 0.99)

    def test_edges_of_one_small_face(self):
        u = np.linspace(-150, 150, 30)
        bow = lambda x: -(x**2) / 1600.0
        rim = [np.c_[u, bow(u), np.full(30, z)] for z in (-60.0, 60.0)] + [np.c_[np.full(12, x), np.full(12, bow(x)), np.linspace(-60, 60, 12)] for x in (-150.0, 150.0)]
        off, left = loops.sheet_of(np.vstack(rim))
        self.assertLess(left, 0.6)  # it bends one way: nothing to say
        bad = [X.copy() for X in rim]
        bad[1][:, 1] += 6 * np.sin(np.pi * (u + 150) / 300)  # a line that bulges by itself stands off the sheet the other three lie on
        off, left = loops.sheet_of(np.vstack(bad))
        self.assertGreater(left, 1.0)

    def test_a_line_that_no_longer_meets_goes_back(self):
        seg = lambda a, b: loops.evenly(np.array([a, b], float), 5.0)
        C = {"A": seg([0, 800, 0], [300, 800, 0]), "B": seg([300, 800, 0], [300, 800, 300])}
        plan = {"nodes": {"k": [300.0, 800.0, 0.0]}, "panels": {"P": ["A: j > k", "B: k > l"]}}
        off = {"A": C["A"] + [0, 30, 0]}
        whole = {"A": (off["A"], False)}
        out, nodes, told, back = loops.agreed(off, C, plan, whole, {"B"}, set(), {}, {"A": 2.0, "B": 0.5}, {"A": 10.0})
        self.assertIn("A", back)
        np.testing.assert_allclose(out["A"], C["A"], atol=1e-6)


class Plain(unittest.TestCase):
    """Two edges and what hangs between them is a sheet, not a cushion"""

    def test_a_pillow_costs_more_than_a_bend(self):
        x, z = np.meshgrid(np.linspace(-180, 180, 13), np.linspace(-70, 70, 7))
        X = np.c_[x.ravel(), np.full(x.size, 800.0), z.ravel()]
        rim = X[(np.abs(X[:, 0]) > 179) | (np.abs(X[:, 2]) > 69)]
        rim[:, 1] -= rim[:, 0] ** 2 / 2000
        chart = form.Flat(P=X)
        f = form.Form(chart, chart(X)[0], [], (170.0, 90.0), None)
        K, share = sheets.plain(f, X, np.full(len(X), 360 * 140 / len(X)), rim)
        self.assertGreater(share, 0.9)
        uv = chart(X)[0]
        R = f.rows(uv)
        way = lambda h: np.linalg.lstsq(R, h, rcond=None)[0]
        long_, short = (0, 1) if np.ptp(uv[:, 0]) > np.ptp(uv[:, 1]) else (1, 0)
        bend, pillow = way(uv[:, long_] ** 2 / 2000), way(uv[:, short] ** 2 / 2000)
        self.assertGreater(pillow @ K @ pillow, 5 * (bend @ K @ bend))

    def test_a_large_sheet_is_left_alone(self):
        x, z = np.meshgrid(np.linspace(-500, 500, 9), np.linspace(-300, 300, 9))
        X = np.c_[x.ravel(), np.full(x.size, 800.0), z.ravel()]
        chart = form.Flat(P=X)
        f = form.Form(chart, chart(X)[0], [], (300.0, 300.0), None)
        self.assertIsNone(sheets.plain(f, X, np.ones(len(X)), X[:20]))


class Carried(unittest.TestCase):
    """The drawing keeps its form when the metal moves it"""

    def line(self):
        t = np.linspace(0, 1, 121)[:, None]
        return np.array([-300.0, 800, 600]) + t * [600, 0, 0] + 4 * t * (1 - t) * [0, 0, 25]

    def bend(self, X):
        return np.degrees(np.abs(np.diff(np.unwrap(np.arctan2(*np.diff(X[::5], axis=0)[:, [2, 0]].T))))).max()

    def test_noise_of_the_net_does_not_get_into_a_line(self):
        X = self.line()
        t = np.linspace(0, 1, len(X))
        moved = X + np.c_[0 * t, 3 + 2 * t, 0.7 * np.sin(t * 60)]
        Y = law.carried(X, moved, 1.0)
        self.assertGreater(self.bend(moved), 4 * self.bend(X))
        self.assertLess(self.bend(Y), 1.6 * self.bend(X))
        self.assertLess(np.abs(Y[:, 1] - moved[:, 1]).max(), 0.3)
        np.testing.assert_allclose(Y[[0, -1]], moved[[0, -1]], atol=1e-6)

    def test_what_was_laid_anew_stays(self):
        X = self.line()
        moved = X.copy()
        moved[50:60, 2] += 12
        self.assertIsNone(law.carried(X, moved, 1.0))

    def test_over_the_middle_it_stays_level(self):
        t = np.linspace(0, 1, 101)[:, None]
        X = np.array([-2000.0, 0, 700]) + t * [0, 500, 0] + t**2 * [90, 0, 0]
        Y = law.carried(X, X + np.c_[2 + 0 * t, 0 * t, 1.5 * t**2 + 0.4 * np.sin(40 * t)], 1.0)
        self.assertLess(abs(Y[1, 2] - Y[0, 2]) / 5.0, 0.02)
        self.assertEqual(Y[0, 1], 0)

    def test_a_width_that_was_only_found_is_a_wish(self):
        A = self.line()
        t = np.linspace(0, 1, len(A))
        B = A + np.c_[0 * t, 0 * t, 40 + 0.8 * np.sin(5 * t)]
        A = A + np.c_[0 * t, 0 * t, 0.6 * np.sin(t * 60)]
        C = {"A": A, "B": B.copy()}
        live.banded(C, {"B": {"beside": "A", "mm": 40, "fade_mm": 60, "found": True}})
        self.assertLess(self.bend(C["B"]), 1.6 * self.bend(B))
        C = {"A": A, "B": B + [0, 0, 25]}
        live.banded(C, {"B": {"beside": "A", "mm": 40, "fade_mm": 60, "found": True}})
        np.testing.assert_allclose(C["B"], B + [0, 0, 25])


    def test_a_line_runs_into_the_point_of_a_wedge_without_a_hook(self):
        a = np.radians(np.linspace(-90, 25, 12))
        arm = np.c_[0 * np.arange(40), np.linspace(-60, 0, 40), np.zeros(40)]
        Y = np.vstack([arm[:-1], np.c_[0 * a, 4 * np.cos(a), 4 + 4 * np.sin(a)]])  # comes straight, then round the tip and back
        for e, X in ((-1, Y), (0, Y[::-1])):
            P = loops.pointed(X, e)
            np.testing.assert_allclose(P[e], X[e])
            np.testing.assert_allclose(P[0 if e else -1], X[0 if e else -1])
            self.assertLess(P[:, 1].max(), X[e][1] + 0.3)  # it no longer overshoots
            t = np.diff(P, axis=0)
            t /= np.linalg.norm(t, axis=1)[:, None]
            self.assertGreater((t[1:] * t[:-1]).sum(1).min(), 0.97)
            self.assertLess(max(loops.edit.near(Y, p)[1] for p in P), 4.0)  # the radius of the tip


class Bench(unittest.TestCase):
    panels = {"A": ["L: a > b", "b > c", "M: c > a"], "B": ["L: b > a", "N: a > d", "d > b"], "C": ["N: d > a", "K: a > e", "e > d"], "D": ["L: b > z", "Q: z > y", "y > b"]}

    def plan(self):
        return {"panels": self.panels, "rows": {"A": 2, "C": 1}, "gaps": {"L": 4, "K": {"mm": 4, "edge": "C"}}, "bands": {"K": {"beside": "N", "mm": 9}, "L": {"beside": "M", "mm": 9}}, "sweeps": {"x": 1}, "surface": {"fixed": ["M"]}}

    def test_what_is_wanted_and_what_touches_it(self):
        out, core = bench.alone(self.plan(), ["A"], 1)
        self.assertEqual(core, {"A"})
        self.assertEqual(set(out["panels"]), {"A", "B", "D"})  # B along L, D in the corner where L goes on
        self.assertNotIn("sweeps", out)
        self.assertEqual(out["rows"], {"A": 2})
        self.assertNotIn("K", out["gaps"])
        self.assertEqual(set(out["bands"]), {"L"})
        self.assertIn("N", out["surface"]["fixed"])  # it lost C on its other side
        self.assertEqual(self.plan()["surface"], {"fixed": ["M"]})

    def test_alone_is_alone(self):
        out, _ = bench.alone(self.plan(), ["A"], 0)
        self.assertEqual(set(out["panels"]), {"A"})

    def test_the_worst_place_comes_first(self):
        fail = lambda where, code="SHEET_CRUMPLED": dict(severity="FAIL", where=where, code=code)
        got = bench.where_next([fail("C"), fail("A~"), fail("B.a / A"), fail("L", "LINE_WOBBLES"), dict(severity="REVIEW", where="C", code="X")], {**self.panels, "Far": ["Z: p > q", "q > p"]})
        self.assertEqual(got[0]["only"], ["A", "B", "C", "D"])
        self.assertEqual(got[0]["fails"], 4)


if __name__ == "__main__":
    unittest.main()
