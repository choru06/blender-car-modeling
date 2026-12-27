"""A panel nobody can argue about: a flat side with one dark joint, photographed by three cameras. The plan draws the joint in the wrong place"""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import cv2 as cv
import numpy as np
from scipy.special import erf

HERE = Path(__file__).resolve().parents[1]
SCRIPTS = next(p for p in (HERE / "scripts", HERE / "blender-car-modeling" / "scripts") if p.exists())
sys.path.insert(0, str(SCRIPTS))

import brink  # noqa: E402
import cage  # noqa: E402
import pull  # noqa: E402
import witness  # noqa: E402

SIZE = (1200, 800)


def camera(x, z, away, aim=(0.0, 500.0), f=1500.0):
    """Stands beside the car at +y and looks at the panel"""
    eye, to = np.array([x, 800 + away, z]) / 1000, np.array([aim[0], 800, aim[1]]) / 1000
    back = (eye - to) / np.linalg.norm(eye - to)
    right = np.cross([0, 0, 1], back)
    right /= np.linalg.norm(right)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = right, np.cross(back, right), back, eye
    return dict(width=SIZE[0], height=SIZE[1], f_px=f, principal=[SIZE[0] / 2, SIZE[1] / 2], matrix_world=M.tolist())


def true_joint(x):
    return 500 + 6 + 5 * np.sin(x / 400)


def width_at(x, second):
    return np.where(x < 250, 8.0, second)


def true_ledge(x):
    return 750 + 8 + 3 * np.cos(x / 300)


def photo(cam, second=8.0, ledge=False):
    """What this camera sees of the panel: light metal, a dark joint, sharp only as far as pixels go. ledge: above it the metal looks to the sky"""
    k = 4
    M = np.array(cam["matrix_world"])
    u, v = np.meshgrid((np.arange(SIZE[0] * k) + 0.5) / k - 0.5, (np.arange(SIZE[1] * k) + 0.5) / k - 0.5)
    d = np.stack([(u - SIZE[0] / 2) / cam["f_px"], -(v - SIZE[1] / 2) / cam["f_px"], -np.ones_like(u)], -1) @ M[:3, :3].T
    t = (0.8 - M[1, 3]) / d[..., 1]
    x, z = (M[0, 3] + t * d[..., 0]) * 1000, (M[2, 3] + t * d[..., 2]) * 1000
    lin = 0.35 + 0.1 * z / 1000
    lin = np.where(ledge & (z > true_ledge(x)), 1.6 * lin, lin)
    lin = np.where(np.abs(z - true_joint(x)) < width_at(x, second) / 2, 0.035, lin)
    lin = np.where((np.abs(x) < 1000) & (z > 0) & (z < 1000), lin, 0.15)
    lin = cv.GaussianBlur(cv.resize(lin.astype(np.float32), SIZE, interpolation=cv.INTER_AREA), (0, 0), 0.6)
    lin += np.random.default_rng(3).normal(0, 0.004, lin.shape)
    g = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.maximum(lin, 1e-6) ** (1 / 2.4) - 0.055)
    return np.repeat((np.clip(g, 0, 1) * 255).round().astype(np.uint8)[..., None], 3, 2)


def world(folder, second=8.0, planned=4.0, ledge=False):
    """A finished body with one line, drawn straight and in the wrong place, and its photos"""
    body = folder / "body"
    body.mkdir()
    n = 41
    x, z = np.meshgrid(np.linspace(-1000, 1000, n), np.linspace(0, 1000, n))
    P = np.c_[x.ravel(), np.full(n * n, 800.0), z.ravel()]
    i = np.arange(n * n).reshape(n, n)
    q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)  # looks to +y
    panel = np.where(P[q].mean(1)[:, 2] < 500, "Low", "High")
    panel = np.where(ledge & (P[q].mean(1)[:, 2] > 750), "Top", panel)
    np.savez(body / "finished.npz", points=P, quads=q, kind=np.zeros(len(q), np.int8), panel=panel)
    line = [[float(t), 800.0, 500.0] for t in np.linspace(-700, 700, 60)]
    lines = {"Gap": line, **({"Ledge": [[p[0], 800.0, 750.0] for p in line]} if ledge else {})}
    (body / "lines.json").write_text(json.dumps(lines))
    (body / "gaps.json").write_text(json.dumps([{"line": "Gap", "mm": planned}]))
    nodes = {"a": line[0], "b": line[-1], **({"c": lines["Ledge"][0], "d": lines["Ledge"][-1]} if ledge else {})}
    (body / "nodes.json").write_text(json.dumps(nodes))
    (body / "report.json").write_text(json.dumps({"character_lines": [{"line": "Ledge", "asked_radius_mm": 4, "turn_deg": 30}]}))
    cams = {"P1": camera(0, 700, 2400), "P2": camera(-1500, 1300, 2300), "P3": camera(1600, 400, 2300), "P4": camera(500, 1500, 2300)}
    for v, c in cams.items():
        cv.imwrite(str(folder / f"{v}.png"), photo(c, second, ledge))
    (folder / "request.json").write_text(json.dumps({"cameras": cams, "images": {v: f"{v}.png" for v in cams}}))
    (folder / "drawn.json").write_text(json.dumps(lines))
    plan = {"lines": "drawn.json", "cameras": "request.json", "nodes": nodes, "panels": {"Low": ["Gap: a > b"], "High": ["Gap: b > a"]}, "look": [["*", "paint"]], "gaps": {"Gap": planned}, "edits": []}
    if ledge:
        plan["panels"] = {"Low": ["Gap: a > b"], "High": ["Gap: b > a", "Ledge: c > d"], "Top": ["Ledge: d > c"]}
        plan["folds"] = {"Ledge": {"radius_mm": 4}}
    (folder / "live.json").write_text(json.dumps(plan))
    (folder / "witness.json").write_text(json.dumps({"body": "body", "cameras": "request.json", "images": "request.json"}))
    (folder / "w").mkdir()
    return witness.run(folder / "witness.json", folder / "w")


class Borrowed(unittest.TestCase):
    """Above a chrome strip dark glass hides the joint, below it the joint is clear"""

    def rows(self, off):
        row = lambda n, mm: dict(line=n, planned_mm=3.0, says="joint", photos=5, off_mm=mm, at_mm=[0, 800, 500], edge_mm=None, gap_mm=3.0, share=1.0)
        return [row("Above", off), row("Below", 1.0)]

    def lines(self, wide):
        x = np.linspace(-500, 500, 101)
        return {"Above": np.c_[x, 0 * x + 800, 0 * x + 500 + wide], "Below": np.c_[x, 0 * x + 800, 0 * x + 500]}

    def test_a_reading_that_is_the_neighbours_is_given_back(self):
        rows, issues = self.rows(12.0), []
        witness.borrowed(rows, self.lines(13.0))
        self.assertEqual([(r["says"], r.get("belongs_to")) for r in rows], [("joint of another", "Below"), ("joint", None)])
        for r in rows:
            witness.told(r, issues)
        self.assertEqual([i["code"] for i in issues], ["JOINT_OF_ANOTHER"])

    def test_a_line_drawn_beside_its_place_keeps_its_reading(self):
        rows = self.rows(12.0)
        witness.borrowed(rows, self.lines(40.0))
        self.assertEqual([r["says"] for r in rows], ["joint", "joint"])
        rows = self.rows(3.0)
        witness.borrowed(rows, self.lines(4.0))
        self.assertEqual([r["says"] for r in rows], ["joint", "joint"], "small errors are nobody else's joint")


class Eased(unittest.TestCase):
    """The calmest line that the photos cannot tell from the one that was drawn"""

    def line(self, high):
        x = np.linspace(-700, 700, 176)
        return np.c_[x, 0 * x + 800, 500 - x * x / 14000 + high * np.exp(-(((x - 100) / 45) ** 2))]

    def ask(self, high, real, noise=0.5):
        """The line has a bump of `high` mm, the car one of `real` mm"""
        X, rng = self.line(high), np.random.default_rng(4)
        k, up = np.arange(len(X)), np.tile([0, 0, 1.0], (len(X), 1))
        obs = [dict(line="Belt", photo=v, k=k, px=(self.line(real) - X)[:, 2] / 3 + rng.normal(0, noise / 3, len(X)), Jb=np.full(len(X), 1 / 3), Jn=np.zeros(len(X)), cam=np.zeros((len(X), 7)), w=np.ones(len(X)), across=up, deep=np.roll(up, 1, 1)) for v in range(3)]
        out, told = pull.eased({"Belt": X}, obs, None, np.zeros((3, 7)), {"Belt": X})
        return X, out["Belt"], told

    def test_a_bump_nobody_sees_goes(self):
        X, Y, told = self.ask(2.0, 0.0)
        self.assertLess(np.abs(Y - self.line(0.0))[:, 2].max(), 0.5)
        self.assertEqual([t["line"] for t in told], ["Belt"])
        np.testing.assert_allclose(Y[[0, -1]], X[[0, -1]])

    def test_a_bump_every_photo_shows_stays(self):
        X, Y, told = self.ask(3.5, 3.5, noise=0.3)
        self.assertLess(np.abs(Y - X).max(), 1.2)

    def test_a_line_that_no_photo_reads_loses_only_little(self):
        for high, left in ((1.0, 0.4), (3.5, 3.0)):
            X = self.line(high)
            Y = pull.eased({"Belt": X}, [], None, None, {})[0]["Belt"]
            (self.assertLess if high < 2 else self.assertGreater)(np.abs(Y - self.line(0.0))[:, 2].max(), left)

    def test_over_the_middle_it_runs_into_its_mirror_image(self):
        y = np.linspace(0, 700, 90)
        X = np.c_[1900 - y * y / 9000 + 1.2 * np.exp(-((y / 40) ** 2)), y, 0 * y + 900]
        Y = pull.eased({"Gate": X}, [], None, None, {})[0]["Gate"]
        self.assertEqual(Y[0, 1], 0.0)
        self.assertLess(abs(Y[0, 0] - 1900), 0.6, "a tip in the middle of the car is a bump, too")


class Edge(unittest.TestCase):
    """A bumper step in the photo, from top to bottom: dark paint, a bright roll, a dark line, the bright edge of the next part, darker metal below"""

    u = np.arange(-42, 42.01, 0.5)

    def strip(self, at):
        """at: where the lowest of the four edges lies. It is the line. The uppermost one jumps far more"""
        edge = lambda x: 0.5 * (1 + erf((self.u - at - x) / (np.sqrt(2) * 1.5)))
        row = 0.1 + 0.6 * edge(-14) - 0.45 * edge(-9) + 0.2 * edge(-5) - 0.25 * edge(0)
        return np.tile(row, (50, 1)).astype(np.float32)

    def test_the_edge_that_jumps_the_right_way(self):
        mm, clear, way = witness.jump(self.strip(1.0), self.u, 2.0)
        self.assertGreater(mm, 8)
        self.assertEqual(way, 1)
        mm, clear, way = witness.jump(self.strip(1.0), self.u, 2.0, like=-1)
        self.assertLess(mm, 2.0)
        self.assertGreater(clear, 0.12)

    def test_a_faint_one_is_not_taken(self):
        weak = 0.3 + 0.4 / (1 + np.exp(-(self.u - 6))) - 0.02 / (1 + np.exp(-self.u))
        mm, _, way = witness.jump(np.tile(weak, (50, 1)).astype(np.float32), self.u, 2.0, like=-1)
        self.assertEqual(way, 1)
        self.assertAlmostEqual(mm, 6.0, delta=1.0)


class Sprung(unittest.TestCase):
    """The metal takes a held line 3 mm to itself every time. The next drawing is 3 mm wrong the other way"""

    def test_it_comes_to_lie_where_it_belongs(self):
        x = np.linspace(0, 600, 61)
        truth = np.c_[x, 0 * x + 700, 500 + 20 * np.sin(x / 300)]
        press_ = lambda X: X + np.c_[0 * x, 0 * x, -3 * np.sin(np.pi * x / 600) ** 0.3]
        drawn, left = truth.copy(), []
        for _ in range(4):
            laid = press_(drawn)
            left.append(np.abs(laid - truth)[8:-8, 2].mean())
            drawn = pull.sprung(truth, drawn, laid[::-1])
        self.assertGreater(left[0], 2.5)
        self.assertLess(left[-1], 0.5)
        np.testing.assert_allclose(drawn[[0, -1]], truth[[0, -1]])

    def test_it_is_not_driven_off_without_end(self):
        y = np.linspace(0, 600, 61)
        truth = np.c_[0 * y + 1950, y, 0 * y + 750]
        drawn = truth.copy()
        for _ in range(12):  # a sheet that never comes along
            drawn = pull.sprung(truth, drawn, truth - [4, 0, 0])
        self.assertLessEqual(np.abs(drawn - truth).max(), 6.01)
        self.assertGreater(drawn[0, 0] - 1950, 5, "over the middle of the car it goes on, there is no end")
        self.assertEqual(drawn[0, 1], 0)


class Snug(unittest.TestCase):
    def test_two_lines_that_cross_meet_again(self):
        """A flange runs on over a joint. Readings have moved the two 6 mm apart at the corner where they cross. Neither ends there"""
        t = np.linspace(-1, 1, 81)
        joint = np.c_[300 * t, 0 * t + 700, 0 * t + 500.0]
        flange = np.c_[40 * t, 0 * t + 694, 500 + 250 * t]
        lines = dict(Joint=joint.copy(), Flange=flange.copy())
        panels = dict(A=["Joint: a > x", "Flange: x > c", "c > a"], B=["Joint: x > b", "b > c", "Flange: c > x"], C=["Flange: d > x", "Joint: x > b", "b > d"])
        nodes = dict(x=[0, 697, 500], a=joint[0], b=joint[-1], c=flange[-1], d=flange[0])
        there, told = pull.snug(lines, nodes, panels)
        self.assertEqual([r["crossing"] for r in told if "crossing" in r], [["Flange", "Joint"]])
        for n in lines:
            self.assertLess(pull.edit.near(lines[n], np.asarray(there["x"]))[1], 0.1, n)
        np.testing.assert_allclose(lines["Joint"][[0, -1]], joint[[0, -1]])
        self.assertLess(np.abs(np.diff(lines["Flange"][:, 1], 2)).max(), 0.05, "it gives way softly")


class SnugNearTheEnd(unittest.TestCase):
    def test_a_line_that_ends_12_mm_farther_on(self):
        """The seam passes the first corner and ends in the second, 12 mm on. The flange that starts at the first one has been moved 7 mm off it"""
        x = np.linspace(0, 300, 61)
        lines = dict(Seam=np.c_[x, 0 * x + 570, 0 * x + 1510], Flange=np.c_[0 * x[:31] + 288, np.linspace(577, 640, 31), np.linspace(1510, 1300, 31)])
        panels = dict(A=["Seam: a > b", "Flange: b > d", "d > a"], B=["Seam: b > c", "c > d", "Flange: d > b"])
        there, _ = pull.snug(lines, dict(a=[0, 570, 1510], b=[288, 577, 1510], c=[300, 570, 1510], d=lines["Flange"][-1].tolist()), panels)
        for n in lines:
            self.assertLess(pull.edit.near(lines[n], np.asarray(there["b"]))[1], 0.1, n)
        np.testing.assert_allclose(lines["Seam"][-1], [300, 570, 1510])


class Hollow(unittest.TestCase):
    """The lower edge of a tailgate: beside the bumper it is a joint of 5 mm, over the place for the number plate the dark goes on for 26 mm"""

    v = np.arange(-22, 22.01, 0.5)

    def strips(self, off, lit_below=0.35, blur=2.0):
        """off: how far the real line lies beside the place looked at, one for every 60 mm. The first four are a joint"""
        edge = lambda x: 0.5 * (1 + erf(x / (np.sqrt(2) * blur)))
        return np.array([0.5 * (1 - edge(self.v - x + 2.5)) + lit_below * edge(self.v - x - (2.5 if i < 4 else 23.5)) + 0.01 for i, x in enumerate(off)])

    def test_the_line_is_the_edge_that_goes_on(self):
        off = np.r_[0.0, 0.5, 0.2, -0.5, -2.0, -4.0, -5.0, -4.0, -2.0]
        more = witness.opens(self.v, self.strips(off), np.zeros(9))
        np.testing.assert_array_equal(more[:4], 0)
        np.testing.assert_allclose(more[4:], off[4:], atol=1.0)
        turned = witness.opens(self.v, self.strips(off)[:, ::-1], np.zeros(9))
        np.testing.assert_allclose(turned, -more, atol=1e-6)

    def test_dark_all_the_way_down(self):
        off = np.r_[np.zeros(4), -np.arange(5.0)]
        np.testing.assert_allclose(witness.opens(self.v[:70], self.strips(off)[:, :70], np.zeros(9))[4:], off[4:], atol=1.0)

    def test_a_photo_that_would_take_the_other_edge_is_told(self):
        off = np.r_[np.zeros(4), np.full(5, -14.0)]  # the drawn line runs away from the real one, and the other edge is nearer to where the joint was
        F, said = self.strips(off), []
        free = witness.opens(self.v, F, np.zeros(9), None, said)
        np.testing.assert_array_equal(free, 0, "it does not guess")
        self.assertEqual(len(said), 1)
        self.assertGreater(said[0][1], said[0][0])
        np.testing.assert_allclose(witness.opens(self.v, F, np.zeros(9), 0)[4:], -14.0, atol=1.0)

    def test_a_joint_of_one_width_stays_as_it_is(self):
        off = np.zeros(9)
        F = self.strips(off)
        F[4:] = F[0]
        np.testing.assert_array_equal(witness.opens(self.v, F, off), 0)
        np.testing.assert_array_equal(witness.opens(self.v, self.strips(off)[4:], np.zeros(5)), 0, "wide from end to end: which edge it is, nobody can tell")
        one = self.strips(off)
        one[5:] = one[0]
        np.testing.assert_array_equal(witness.opens(self.v, one, off), 0, "one shadow is no hollow")


class Plain(unittest.TestCase):
    """The lower edge of a tailgate: photos from behind tell its height well and its depth badly"""

    def edge(self, deep=0.0, high=0.0):
        y = np.linspace(0, 610, 120)
        return np.c_[1966 - 6 * (y / 610) ** 2 - 30 * (y / 610) ** 8 + deep * np.sin(y / 75), y, 764 - 20 * (y / 610) ** 2 + high * np.exp(-(((y - 300) / 60) ** 2))]

    def ask(self, X, real, steep=(0.05, 0.09, -0.02), skip=()):
        rng, n = np.random.default_rng(2), len(X)
        side, back = np.tile([0, 0, 1.0], (n, 1)), np.tile([1.0, 0, 0], (n, 1))
        obs = []
        for v, t in enumerate(steep):
            D = real - X
            obs.append(dict(line="GateLow", photo=v, k=np.arange(n), px=(D[:, 2] + t * D[:, 0]) / 3 + rng.normal(0, 0.1, n), Jb=np.full(n, 1 / 3), Jn=np.full(n, t / 3), cam=np.zeros((n, 7)), w=np.ones(n), across=side, deep=back))
        return pull.plain({"GateLow": X}, dict(gc=X[-1].copy(), far=np.array([0, 0, 0.0]), by="GateLow@0.5"), obs, None, np.zeros((3, 7)), {"GateLow": X}, skip)

    def test_depth_that_wanders_unseen_becomes_one_sweep(self):
        X = self.edge(deep=6.0)
        out, there, told = self.ask(X, X)
        Y = out["GateLow"]
        self.assertEqual([t["line"] for t in told], ["GateLow"])
        bend = np.diff(Y[:, 0], 2)
        self.assertLess(np.count_nonzero(np.diff(np.sign(bend[np.abs(bend) > 1e-4]))), 2, "it no longer goes up and down")
        self.assertLess(np.abs(Y[:, 2] - X[:, 2]).max(), 1.5)
        np.testing.assert_allclose(there["gc"], Y[-1], err_msg="its corner goes along")
        self.assertEqual((there["by"], there["far"].tolist()), ("GateLow@0.5", [0, 0, 0]))

    def test_its_corner_does_not_run_away(self):
        """The end lies 15 mm too deep, and no photo says so. Two other lines end there: it may not leave them"""
        X = self.edge()
        X[:, 0] -= 15 * (X[:, 1] / 610) ** 3 * np.sin(X[:, 1] / 610 * np.pi / 2) - 7 * np.sin(X[:, 1] / 75)
        out, there, told = self.ask(X, X)
        self.assertLessEqual(np.linalg.norm(there["gc"] - X[-1]), 5.01)
        self.assertEqual(len(told), 1)

    def test_what_the_photos_show_stays(self):
        X = self.edge(high=6.0)
        out, there, told = self.ask(X, X)
        self.assertEqual(told, [])
        np.testing.assert_array_equal(out["GateLow"], X)
        X = self.edge(deep=6.0)
        self.assertEqual(self.ask(X, X, skip={"GateLow"})[2], [])
        self.assertEqual(self.ask(X, X, steep=(0.9, 0.7, -0.8))[2], [], "photos from the side see how deep it lies")


class Weigh(unittest.TestCase):
    def test_width_below_a_pixel(self):
        u = np.arange(-20, 20.01, 0.5)
        fine = np.arange(-30, 30, 0.05)
        for w in (2.0, 4.0, 7.0):
            for a, b in ((0.5, 0.5), (0.5, 0.25)):
                f = np.where(fine < -w / 2, a, np.where(fine > w / 2, b, 0.1 * min(a, b)))
                mm = 3.0  # mm in one pixel: the gap is hardly wider than that, or less
                g = cv.GaussianBlur(f.reshape(1, -1), (0, 0), 0.8 * mm / 0.05)[0]
                got = witness.weigh(u, np.interp(u, fine, g), mm)[0]["mm"]
                self.assertLess(abs(got - w), 0.8, f"{w} mm between {a} and {b} came out as {got}")

    def test_no_joint_no_width(self):
        u = np.arange(-20, 20.01, 0.5)
        flat = witness.weigh(u, np.full(len(u), 0.4) + 0.001 * np.sin(u), 3.0)[0]
        self.assertLess(flat["mm"], 0.5)
        step = cv.GaussianBlur(np.where(u < 0, 0.5, 0.2).reshape(1, -1), (0, 0), 5)[0]
        self.assertLess(witness.weigh(u, step, 3.0)[0]["mm"], 0.8)


class Joint(unittest.TestCase):
    def test_seen_measured_and_beside(self):
        with tempfile.TemporaryDirectory() as t:
            r = world(Path(t))
            line = r["lines"][0]
            self.assertEqual(line["says"], "joint")
            self.assertLess(abs(line["seen_mm"] - 8.0), 1.2)
            self.assertGreater(line["off_mm"], 3.5)
            codes = {i["code"] for i in r["issues"]}
            self.assertIn("LINE_BESIDE_ITSELF", codes)
            self.assertIn("GAP_NOT_LIKE_PHOTO", codes)
            self.assertNotIn("JOINT_CHANGES", codes)
            self.assertTrue((Path(t) / "w" / "strips.jpg").exists())

    def test_one_line_two_joints(self):
        with tempfile.TemporaryDirectory() as t:
            r = world(Path(t), second=1.5)
            c = r["lines"][0]["changes"]
            self.assertIsNotNone(c)
            self.assertLess(abs(c[0] - 950), 130)  # the joint gets narrow at x = 250, 950 mm from the start
            self.assertGreater(c[1], 2 * c[2])


class Pull(unittest.TestCase):
    def test_line_goes_to_the_joint(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            world(t)
            (t / "pull.json").write_text(json.dumps({"plan": "live.json", "witness": "w", "unseen": 2, "cameras_stay": True}))
            (t / "p").mkdir()
            r = pull.run(t / "pull.json", t / "p")
            self.assertEqual(r["status"], "PASS")
            P = np.array(json.loads((t / "p" / "lines.json").read_text())["Gap"])
            off = np.abs(P[:, 2] - true_joint(P[:, 0]))
            self.assertLess(np.median(off), 1.0)
            self.assertLess(off.max(), 2.5)
            self.assertLess(np.abs(P[:, 1] - 800).max(), 2.5)
            self.assertLess(r["brief"]["joints_after"]["mm"], 0.25 * r["brief"]["joints_before"]["mm"])
            self.assertTrue(all(u["after"]["mm"] < u["before"]["mm"] for u in r["brief"]["unseen"]))
            plan = json.loads((t / "p" / "live.json").read_text())
            self.assertLess(np.linalg.norm(np.array(plan["nodes"]["a"]) - P[0]), 0.01)
            self.assertTrue((t / "p" / plan["cameras"]).exists())


    def test_a_sharp_edge_goes_to_where_the_light_jumps(self):
        """No joint and no other material, only metal that turns on a tight radius. The same edge drawn as a soft crease goes with its neighbours"""
        for radius in (4, 30):
            with tempfile.TemporaryDirectory() as t:
                t = Path(t)
                row = next(r for r in world(t, ledge=True)["lines"] if r["line"] == "Ledge")
                self.assertLess(abs(row["edge_mm"] - np.mean(true_ledge(np.linspace(-700, 700, 99)) - 750)), 1.0)
                plan = json.loads((t / "live.json").read_text())
                plan["folds"]["Ledge"]["radius_mm"] = radius
                (t / "live.json").write_text(json.dumps(plan))
                (t / "pull.json").write_text(json.dumps({"plan": "live.json", "witness": "w", "unseen": 1, "cameras_stay": True}))
                (t / "p").mkdir()
                r = pull.run(t / "pull.json", t / "p")
                P = np.array(json.loads((t / "p" / "lines.json").read_text())["Ledge"])
                off = np.abs(P[:, 2] - true_ledge(P[:, 0]))
                self.assertEqual(r["lines"]["Ledge"]["kind"], "step" if radius == 4 else None)
                if radius == 4:
                    self.assertLess(np.median(off), 1.2)
                    self.assertLess(off.max(), 3.0)


class Rules(unittest.TestCase):
    def test_two_lines_do_not_fall_for_one_edge(self):
        x = np.arange(0, 400, 4.0)
        flat = lambda z: np.c_[x, 0 * x + 800, 0 * x + z]
        before = {"A": flat(500), "B": flat(510), "Far": flat(700)}
        spots = np.array([[1e9] * 3])
        self.assertEqual(pull.crowded(before, {**before, "B": flat(504)}, spots), [("A", "B")])
        self.assertEqual(pull.crowded(before, {**before, "A": flat(503), "B": flat(513)}, spots), [])

    def test_what_is_pulled(self):
        plan = {"panels": {"Door": ["Gap: a > b", "Trim: b > c"], "Strip": ["Trim: c > b"], "Roof": ["Slot: a > c", "Crease: c > d"]}, "look": [["Strip", "chrome"], ["*", "paint"]], "gaps": {"Gap": 4, "Slot": {"mm": 8, "edge": "Roof"}}}
        seen = [dict(line="Gap", planned_mm=4, says="joint", gap_mm=5.0), dict(line="Trim", planned_mm=None, says="border"), dict(line="Slot", planned_mm=8, says="joint", gap_mm=7.0), dict(line="Crease", planned_mm=None, says="no joint")]
        self.assertEqual(pull.kinds_of(plan, seen), {"Gap": "dark", "Trim": "step"})
        askew = [dict(line="Gap", planned_mm=4, says="unclear", gap_mm=None, share=0.57, photos=6, seen_mm=10.4)]
        self.assertEqual(pull.kinds_of(plan, askew), {"Gap": "dark"})
        edge = [dict(line="Crease", planned_mm=None, says="no joint", share=0.0, photos=5)]
        for fold, kind in (({"radius_mm": 5}, "step"), ({"radius_mm": 14}, None), ({"radius_mm": 5, "turn_deg": [2, 3]}, None), ({"radius_mm": 5, "step_mm": 6}, None)):
            self.assertEqual(pull.kinds_of({**plan, "folds": {"Crease": fold}}, edge).get("Crease"), kind, fold)

    def test_corner_lies_on_the_line_that_runs_through(self):
        x = np.linspace(0, 400, 101)
        lines = {"Long": np.c_[x, 0 * x, 0 * x], "Short": np.c_[0 * x + 200, 0 * x, np.linspace(6, 200, 101)]}
        place, on = pull.corners(lines, {"k": [201.0, 0.0, 3.0]}, {"P": ["Long: a > k", "Short: k > b"]})["k"]
        self.assertLess(abs(place[2]), 1e-6)
        self.assertEqual({n for n, _ in on}, {"Long", "Short"})

    def test_a_joint_slides_along_the_line_it_ends_on(self):
        i = np.linspace(-1, 1, 41)
        gx, gz = np.meshgrid(500 * i, 500 * i)
        C, N = np.c_[gx.ravel(), 0 * gx.ravel() + 800, gz.ravel()], np.tile([0.0, 1.0, 0.0], (gx.size, 1))
        x = np.linspace(-300, 300, 151)
        lines = {"Long": np.c_[x, 0 * x + 800, 0 * x], "Short": np.c_[0 * x[:51], 0 * x[:51] + 800, np.linspace(0, 200, 51)]}
        meet = pull.corners(lines, {"k": [0.0, 800.0, 0.0]}, {"P": ["Long: a > k", "Short: k > b"]})
        k = np.arange(51)
        askew = 9.0 - 14.0 * k / 50  # the photo sees it 9 mm to one side at the corner, 5 mm to the other at its far end
        reading = dict(line="Short", side=1, k=k, Jb=np.full(51, 0.4), Jn=np.zeros(51), px=0.4 * askew, w=np.ones(51), much=np.ones(51), at=askew, cam=np.zeros((51, 7)))
        obs = [dict(reading, photo=j) for j in range(3)]
        move, cam, _ = pull.settle(obs, lines, meet, C, N, 3, {"Short": "dark"}, cameras=False)
        self.assertLess(np.abs(move["Short"]["own"][:, 0] - askew).max(), 1.0)
        self.assertLess(np.abs(move["Long"]["xyz"][:, 2]).max(), 0.3)
        new, there = pull.placed(lines, lines, move, meet)
        self.assertGreater(abs(there["k"][0]), 8.0)
        self.assertLess(abs(there["k"][2]), 0.3)
        self.assertLess(np.linalg.norm(new["Short"][0] - there["k"]), 0.01)

    def test_a_line_gets_no_steps_from_its_own_ruler(self):
        x = np.linspace(0, 400, 101)
        ruler = {"A": np.c_[x, 0 * x + 800, 0 * x]}
        way = {"A": dict(xyz=np.c_[0 * x, 0 * x, 0.06 * x])}
        P = np.c_[np.linspace(0, 400, 173), np.full(173, 800.0), np.zeros(173)]
        Q = pull.shift(P, ruler, way, "A")
        self.assertLess(np.abs(np.diff(Q[:, 2], 2)).max(), 1e-6)

    def test_the_floor_of_a_pocket_does_not_sink_twice(self):
        plan = {"panels": {"Plate": ["Brim: a > b", "Floor: b > a"], "Wall": ["Floor: a > b", "Brim: b > c"], "Gate": ["Brim: a > c"]}, "pockets": {"Plate": {"deep_mm": 20, "walls": ["Wall"]}}}
        self.assertEqual(pull.sunk(plan), {"Floor"})

    def test_corners_that_come_near_each_other_get_their_room_back(self):
        x = np.linspace(0, 400, 101)
        lines = {"Side": np.c_[x, 0 * x, 0 * x]}
        meet = {"a": (np.array([200.0, 0, 0]), [("Side", 50.0)]), "b": (np.array([205.0, 0, 0]), [("Side", 51.25)])}
        got = pull.spaced(meet, lines, {"a": [195.0, 0, 0], "b": [212.0, 0, 0]})
        self.assertGreater(got["b"][0][0] - got["a"][0][0], 15.0)

    def test_corners_named_by_their_line(self):
        x = np.linspace(0, 400, 101)
        at = cage.places({"a": "Side@start", "b": "Side@0.25", "c": [1, 2, 3], "d": "Gone@end"}, {"Side": np.c_[x, 0 * x, 0 * x]})
        self.assertEqual(set(at), {"a", "b", "c"})
        self.assertLess(np.linalg.norm(at["b"] - [100, 0, 0]), 1.0)


def ball(r):
    """A round roof: half a ball of radius r, its top at z = 500 + r"""
    a, b = np.meshgrid(np.linspace(0.02, np.pi - 0.02, 60), np.linspace(0, 2 * np.pi, 121))
    P = np.c_[(np.sin(a) * np.cos(b)).ravel(), (np.sin(a) * np.sin(b)).ravel(), np.cos(a).ravel()] * r + [0, 0, 500]
    i = np.arange(121 * 60).reshape(121, 60)
    q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    return P, q


def before(cam, r):
    """The ball in front of the sky"""
    P, _ = ball(r)
    M = np.array(cam["matrix_world"])
    u, v = np.meshgrid(np.arange(SIZE[0]) + 0.0, np.arange(SIZE[1]) + 0.0)
    d = np.stack([(u - SIZE[0] / 2) / cam["f_px"], -(v - SIZE[1] / 2) / cam["f_px"], -np.ones_like(u)], -1) @ M[:3, :3].T
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    o = M[:3, 3] * 1000 - [0, 0, 500]
    near = np.sqrt(np.maximum(o @ o - np.square(d @ o), 0))
    g = np.where(near < r, 90, 210).astype(np.float32)
    return np.repeat(cv.GaussianBlur(g, (0, 0), 0.7).round().astype(np.uint8)[..., None], 3, 2)


def around(turn, away=3000.0):
    eye = np.array([away * np.sin(turn), away * np.cos(turn), 700]) / 1000
    back = (eye - [0, 0, 0.5]) / np.linalg.norm(eye - [0, 0, 0.5])
    right = np.cross([0, 0, 1], back)
    right /= np.linalg.norm(right)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = right, np.cross(back, right), back, eye
    return dict(width=SIZE[0], height=SIZE[1], f_px=1500.0, principal=[SIZE[0] / 2, SIZE[1] / 2], matrix_world=M.tolist())


class Slot(unittest.TestCase):
    def test_black_glass_does_not_pull_the_joint_over(self):
        """A joint 6 mm wide between paint and black glass. The darkest line leans over to the glass, the joint does not"""
        u = np.arange(-34, 34.25, witness.STEP)
        x = 100 * np.sin(np.arange(60) / 30) / 40  # the drawn line lies up to 2.5 mm beside it
        edge = lambda at: 0.5 * (1 + erf((u[None] - at[:, None]) / (np.sqrt(2) * 1.8)))
        lin = 0.42 * (1 - edge(x - 3)) + 0.055 * edge(x + 3) + 0.004
        I = (lin + np.random.default_rng(2).normal(0, 0.002, lin.shape)).astype(np.float32)
        darkest = u[np.argmin(cv.GaussianBlur(I, (0, 0), 1.5)[:, 40:-40], 1) + 40]
        at = x + 2.0  # as far off as the strongest contrast lets it be
        self.assertLess(np.abs(at + pull.slot(I, at, u, 2.5)[0] - x).mean(), 0.6)
        self.assertLess(np.abs(np.median(darkest - x)), 3.0)
        both = 0.42 * (1 - edge(x - 3)) + 0.40 * edge(x + 3) + 0.004
        self.assertLess(np.abs(pull.slot(both.astype(np.float32), x, u, 2.5)[0]).mean(), 0.3, "between two lit sheets it was right before")


class Brink(unittest.TestCase):
    def looks(self, r, seen, turns=(-0.5, 0.0, 0.5)):
        X, q = ball(r)
        owner = np.full(len(q), "Roof")
        return [witness.Look(f"P{i}", around(t), before(around(t), seen), X, q, owner) for i, t in enumerate(turns)]

    def test_a_body_too_small_is_told_in_mm(self):
        eyes = self.looks(400.0, 409.0)
        rows = brink.run(eyes, {}, 500.0)[0]
        self.assertTrue(all(abs(r["off_mm"] - 9) < 1.5 for r in rows), [r["off_mm"] for r in rows])
        issues = []
        brink.told(rows, issues)
        self.assertEqual([i["code"] for i in issues], ["OUTLINE_NOT_LIKE_PHOTO"])
        self.assertIsNotNone(brink.picture(eyes, {e.name: before(e.e.cam, 409.0) for e in eyes}, rows))

    def test_a_body_that_fits_is_left_alone(self):
        rows = brink.run(self.looks(400.0, 400.0), {}, 500.0)[0]
        self.assertFalse([p for r in rows for p in r["places"]])

    def test_where_another_part_stands_nothing_is_said(self):
        eyes = self.looks(400.0, 409.0)
        rail = {e.name: witness.light(before(e.e.cam, 409.0)) for e in eyes}  # the picture of the model ends there as well, so something stands before the sheet
        self.assertFalse([p for r in brink.run(eyes, rail, 500.0)[0] for p in r["places"]])

    def test_the_last_edge_counts_not_the_strongest(self):
        """The end of the car is a thin bright edge before a grey sky, and beside it lies black rubber: the strongest contrast is inside, 6 mm before the end. Behind it all stands a hedge"""
        eyes = self.looks(400.0, 409.0)
        rng = np.random.default_rng(4)
        for e in eyes:
            cam = e.e.cam
            g = np.full((SIZE[1], SIZE[0]), 150.0, np.float32) + cv.GaussianBlur(rng.normal(0, 260, (SIZE[1], SIZE[0])).astype(np.float32), (0, 0), 4)
            for r, tone in ((409.0, 235), (403.0, 8), (396.0, 90)):
                g = np.where(before(cam, r)[..., 0] < 150, tone, g).astype(np.float32)
            e.tones = witness.tones(np.repeat(np.clip(cv.GaussianBlur(g, (0, 0), 0.7), 0, 255).astype(np.uint8)[..., None], 3, 2))
        rows = brink.run(eyes, {}, 500.0)[0]
        self.assertTrue(all(abs(r["off_mm"] - 9) < 1.5 for r in rows), [r["off_mm"] for r in rows])

    def test_a_red_lamp_before_a_grey_wall_of_the_same_brightness(self):
        """In grey there is nothing to see, the colour changes all the same"""
        eyes = self.looks(400.0, 409.0)
        lamp, wall = np.array([40, 40, 200.0]), None
        for v in np.arange(40, 200, 0.5):
            if witness.light(np.full((1, 1, 3), v, np.uint8))[0, 0] >= witness.light(lamp.astype(np.uint8)[None, None])[0, 0]:
                wall = np.full(3, v)
                break
        for e in eyes:
            on = (before(e.e.cam, 409.0)[..., :1] < 150).astype(np.float32)
            p = np.clip(cv.GaussianBlur((on * lamp + (1 - on) * wall).astype(np.float32), (0, 0), 0.7), 0, 255).astype(np.uint8)
            e.lin, e.tones = witness.light(p), witness.tones(p)
        rows = brink.run(eyes, {}, 500.0)[0]
        self.assertTrue(all(r["off_mm"] is not None and abs(r["off_mm"] - 9) < 1.5 for r in rows), [r["off_mm"] for r in rows])

    def pod(self, tree=False):
        """A lamp stands 14 mm out of a flat side: four photos end the car there. tree: one of them sees something else"""
        from tracer import pack, shoot

        t = np.linspace(-1, 1, 61)
        at = np.c_[60 * t, 800 + 0 * t, 500 + 150 * t]
        real = at + np.c_[0 * t, 14 * np.ones(61), 0 * t]
        g = np.stack(np.meshgrid(np.arange(-400, 401, 10.0), np.arange(0, 1001, 10.0), indexing="ij"), -1).reshape(-1, 2)
        skin = (np.c_[g[:, 0], np.full(len(g), 800.0), g[:, 1]], np.tile([0, 1.0, 0], (len(g), 1)), np.full(len(g), "Lamp"))
        eyes, looks = [], []
        for i, (x, z) in enumerate([(-2600, 500), (-2400, 1500), (2600, 700), (2300, 1600)]):
            cam = camera(x, z, 900.0)
            a, b = (shoot(pack(cam), SIZE, X) for X in (at, real))
            if tree and i == 0:
                b = b + (b - a) * 1.5
            n = (b - a) / np.linalg.norm(b - a, axis=1)[:, None]
            mm = np.linalg.norm(at - np.array(cam["matrix_world"])[:3, 3] * 1000, axis=1) / cam["f_px"]
            eyes.append(SimpleNamespace(name=f"P{i}", e=SimpleNamespace(cam=cam)))
            looks.append([(dict(at=at, p=a, n=n, mm=mm), np.linalg.norm(b - a, axis=1) * mm, np.ones(61))])
        return brink.crossed(eyes, looks, skin), real

    def test_outlines_that_cross_beside_the_model_are_a_shape(self):
        stands, real = self.pod()
        self.assertEqual((len(stands), stands[0]["panels"], len(stands[0]["photos"])), (1, ["Lamp"], 4))
        self.assertAlmostEqual(stands[0]["mm"], 14, delta=0.7)
        self.assertLess(np.median(np.linalg.norm(np.array(stands[0]["points_mm"])[:, None] - real[None], axis=2).min(1)), 1.5)
        issues = []
        brink.told([], issues, stands)
        self.assertEqual([(i["code"], i["where"]) for i in issues], [("STANDS_PROUD", "Lamp")])

    def test_one_photo_that_sees_something_else_is_left_out(self):
        stands, _ = self.pod(tree=True)
        self.assertEqual([x["photos"] for x in stands], [["P1", "P2", "P3"]])
        self.assertAlmostEqual(stands[0]["mm"], 14, delta=1.0)

    def test_what_stands_out_silences_the_single_readings_around_it(self):
        stands, _ = self.pod()
        found = [dict(at=[0.0, -800, 500], panel="Lamp", mm=-3.0), dict(at=[0.0, 800, 900], panel="Lamp", mm=1.0), dict(at=[0.0, 800, 500], panel="Door", mm=2.0)]
        out = brink.given(found, stands)
        self.assertEqual([f for f in out if "photo" not in f], found[1:])
        self.assertTrue(all(f["panel"] == "Lamp" and abs(f["mm"] - 14) < 1.5 for f in out if "photo" in f))
        self.assertIs(brink.given(found, []), found)

    def test_a_picture_without_a_background_knows_where_the_model_ends(self):
        """The model ends 1.5 mm outside its own sheet on one side of the picture, and a rail stands on the other. Neither can be seen in a dark picture before a dark wall, both are in the mask"""
        eyes = self.looks(400.0, 409.0)
        with tempfile.TemporaryDirectory() as tmp:
            twins = {}
            for e in eyes:
                own = np.where(np.arange(SIZE[0])[None, :, None] < SIZE[0] / 2, before(e.e.cam, 401.5), before(e.e.cam, 420.0))
                rgba = np.dstack([np.full(own.shape, 30, np.uint8), np.where(own[..., 0] < 150, 255, 0).astype(np.uint8)])
                f = Path(tmp) / f"{e.name}.png"
                cv.imwrite(str(f), rgba)
                shown, twins[e.name] = witness.twin(f)
                self.assertEqual(shown.shape, (SIZE[1], SIZE[0], 3))
            rows = brink.run(eyes, twins, 500.0)[0]
        for r in rows:
            self.assertLess(abs(r["off_mm"] - 7.5), 1.5, "measured from where the model really ends")
            self.assertTrue(all(max(p["px"][0][0][0], p["px"][0][-1][0]) < SIZE[0] / 2 + 12 for p in r["places"]), "and not a word about the side with the rail")

    def test_photos_agree_and_one_tree_does_not_count(self):
        eyes = self.looks(400.0, 409.0)
        x = np.linspace(-400, 400, 101)
        lines = {"Mid": np.c_[x, 0 * x, 500 + np.sqrt(np.maximum(400.0**2 - x**2, 0))]}
        rims = brink.readings(eyes, {}, 600.0, lines, {"Roof": ["Mid"]})
        self.assertTrue(rims)
        none = np.zeros((3, 7))
        good, told = brink.agreed(rims, none, ["P0", "P1", "P2"])
        self.assertEqual(told["contradicted"], 0)
        self.assertLess(abs(np.median([r["mm"] for r in good]) - 9), 1.5)
        at = np.array([r["at"] for r in good]) + np.array([r["out"] for r in good]) * np.array([r["mm"] for r in good])[:, None]
        self.assertLess(abs(np.median(np.linalg.norm(at - [0, 0, 500], axis=1)) - 409), 1.5)
        middle = np.array([o["at"].mean(0) for o in rims])
        i = int(np.argmin([np.sort(np.linalg.norm(middle - m, axis=1))[2] for m in middle]))
        wrong = [dict(o, off=o["off"] - 16) if j == i else o for j, o in enumerate(rims)]
        self.assertGreaterEqual(brink.agreed(wrong, none, ["P0", "P1", "P2"])[1]["contradicted"], 1)

    def test_a_rail_in_front_of_the_roof_is_not_the_roof(self):
        """Five photos see a roof that is 4 mm too low in front and 6 mm too high behind. Two of them end at a rail for a hand's breadth, 18 mm above, and agree with each other"""
        rng, rims = np.random.default_rng(3), []
        for photo, x in enumerate((-100.0, 0.0, 200.0, 500.0, 700.0)):
            for left in (1, -1):
                y = np.linspace(20, 480, 24) * left
                at = np.c_[x + 0.2 * np.abs(y), y, 1600 - y**2 / 6000]
                off = np.interp(at[:, 0], [-100, 700], [4, -6]) + rng.normal(0, 0.6, len(y))
                if photo in (1, 2) and left > 0:
                    off[12:18] = 18
                rims.append(dict(photo=photo, at=at, off=off, cam=np.zeros((24, 7)), panel=["RoofC.1"] * 24, w=np.ones(24)))
        keep = brink.one_sheet(rims, np.zeros((5, 7)))
        self.assertEqual([int((~k).sum()) for k in keep], [0, 0, 6, 0, 6, 0, 0, 0, 0, 0])
        self.assertFalse(keep[2][12:18].any())

    def test_the_pillar_answers_for_the_pane(self):
        """A photo shows the car 9 mm further out than the glass ends. Glass lies in its frame, so it is the pillar beside it that is too flat"""
        eye = SimpleNamespace(e=SimpleNamespace(eye=np.array([0.0, 0, 4000.0])))
        at = np.array([[x, 700.0, 1300.0] for x in np.linspace(-200, 200, 9)])
        way, off = np.tile([0.0, 1, 0], (9, 1)), np.full(9, 9.0)
        mid = np.array([[x, 703.0, 1290.0] for x in np.linspace(-250, 250, 11)] + [[x, 200.0, 1290.0] for x in np.linspace(-250, 250, 11)])
        skin = mid, np.tile([0.0, 1, 0], (22, 1)), np.array(["Pillar"] * 11 + ["Hood"] * 11)
        got = brink.instead(eye, at, way, off, np.array(["Glass"] * 9), {"Glass": {"Pillar"}}, skin)
        self.assertEqual(set(got[3]), {"Pillar"})
        self.assertTrue(np.allclose(got[2], 8.35, atol=0.1), got[2])  # from its own edge to the line of sight
        self.assertIsNone(brink.instead(eye, at, way, -off, np.array(["Glass"] * 9), {"Glass": {"Pillar"}}, skin), "inside the glass is the glass itself")
        self.assertIsNone(brink.instead(eye, at, way, off, np.array(["Hood"] * 9), {"Glass": {"Pillar"}}, skin))


if __name__ == "__main__":
    unittest.main()
