"""The last hand on the body: finish.py and iron.py, without Blender"""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"))
import direct  # noqa: E402
import edit  # noqa: E402
import finish  # noqa: E402
import hollow  # noqa: E402
import iron  # noqa: E402
import law  # noqa: E402
import strength  # noqa: E402


def sheet(nx=9, ny=7, step=40.0, z=lambda x, y: 0 * x, y0=40.0):
    """A cage of squares over the right half of a car, seen from above"""
    x, y = np.meshgrid(np.arange(nx) * step, y0 + np.arange(ny) * step, indexing="ij")
    P = np.stack([x.ravel(), y.ravel(), z(x, y).ravel()], 1)
    i = lambda a, b: a * ny + b
    Q = np.array([[i(a, b), i(a + 1, b), i(a + 1, b + 1), i(a, b + 1)] for a in range(nx - 1) for b in range(ny - 1)])
    return P, Q, i


def plan(P, Q, owner, part=(), roll=(), lines=None, gap=4.0, radius=6.0, turn=None):
    """What live.py writes for a small body"""
    names = sorted(lines or {})
    pairs = [tuple(sorted(e)) for e in part] + [tuple(sorted(e)) for e in roll]
    where = {tuple(sorted(e)): names.index(n) for n, (edges, _) in (lines or {}).items() for e in edges}
    n = len(pairs)
    d = dict(points=P, control=P, quads=Q, owner=np.array(owner), sharp=np.array(pairs, int).reshape(-1, 2), strength=np.full(n, np.sqrt(0.6)), pin=np.zeros(0, int), pin_steps=np.zeros(0),
             part=np.array([tuple(sorted(e)) for e in part], int).reshape(-1, 2), part_mm=np.full(len(part), gap), part_deep=np.full(len(part), 9.0), joint_way=np.tile([0.0, 0, 1], (len(P), 1)),
             on_edge=np.array([(*e, i) for e, i in where.items()], int).reshape(-1, 3), on_name=np.array(names or [""]), roll_edge=np.array([tuple(sorted(e)) for e in roll], int).reshape(-1, 2), roll_mm=np.full(len(roll), radius), roll_share=np.ones(len(roll)))  # fmt: skip
    if turn is not None:
        d |= dict(turn_edge=d["roll_edge"], turn_deg=np.full((len(roll), 2), float(turn)))
    return d


class Finish(unittest.TestCase):
    def door(self, wobble=0.0):
        """Two panels with a shut line between them along x = 160"""
        P, Q, i = sheet()
        cut = [(i(4, b), i(4, b + 1)) for b in range(6)]
        if wobble:
            rng = np.random.default_rng(3)
            for b in range(1, 6):
                P[i(4, b), 0] += rng.uniform(-wobble, wobble)
        line = np.stack([np.full(80, 160.0), np.linspace(40, 280, 80), np.zeros(80)], 1)
        owner = ["Front" if q[0] < i(4, 0) else "Rear" for q in Q]
        return plan(P, Q, owner, part=cut, lines={"Shut": (cut, line)}), {"Shut": line}

    def test_one_gap_one_width(self):
        """The net beside the line may wobble, the gap does not"""
        d, lines = self.door(wobble=1.5)
        r = finish.skin(d, lines, [["*", "paint"]], 3)
        rim = r["points"][(r["points"][:, 2] > -1e-3) & (np.abs(r["points"][:, 0] - 160) < 6) & (r["points"][:, 1] > 60) & (r["points"][:, 1] < 260)]
        left, right = rim[rim[:, 0] < 160, 0], rim[rim[:, 0] > 160, 0]
        self.assertGreater(len(left), 20)
        np.testing.assert_allclose(left.max(), 160 - 2 - finish.LIP, atol=0.03)
        np.testing.assert_allclose(right.min(), 160 + 2 + finish.LIP, atol=0.03)
        self.assertLess(np.ptp(left[left > 156]), 0.05)

    def test_panels_have_lips_flanges_and_a_dark_bottom(self):
        d, lines = self.door()
        r = finish.skin(d, lines, [["*", "paint"]], 3)
        self.assertEqual(set(r["kind"].tolist()), {0, 1, 2, 3})
        self.assertLess(r["points"][:, 2].min(), -8)
        self.assertEqual(int(iron.folded(r["points"], r["quads"][r["kind"] == 0]).sum()), 0)

    def test_a_lid_on_one_side_only(self):
        """A fuel door opens on the left. The right side stays whole, and the two halves are one along the middle"""
        P, Q, i = sheet(y0=0.0)
        n = len(P)
        far = np.where(P[:, 1] == 0, np.arange(n), n + np.arange(n))
        whole = np.vstack([P, P * [1, -1, 1]])
        quads = np.vstack([Q, far[Q][:, ::-1]])
        cut = [(i(4, b), i(4, b + 1)) for b in range(2, 5)]
        line = np.stack([np.full(80, 160.0), np.linspace(80, 200, 80), np.zeros(80)], 1)
        d = plan(whole, quads, ["Side"] * len(quads), part=[(far[a], far[b]) for a, b in cut], lines={"Lid": (cut + [(far[a], far[b]) for a, b in cut], line)})
        r = finish.skin(d, {"Lid": line}, [["*", "paint"]], 2)
        deep = r["points"][r["points"][:, 2] < -3]
        self.assertGreater(len(deep), 10)
        self.assertLess(deep[:, 1].max(), 0)
        Q_ = r["quads"][r["kind"] == 0]
        e = np.unique(np.sort(np.vstack([Q_[:, [k, (k + 1) % 4]] for k in range(4)]), 1), axis=0, return_counts=True)
        rim = r["points"][e[0][e[1] == 1]].mean(1)
        self.assertGreater(np.abs(rim[:, 1]).min(), 4)

    def test_both_halves_are_the_same(self):
        d, lines = self.door()
        P = finish.skin(d, lines, [["*", "paint"]], 2)["points"]
        a = P[np.lexsort(P.round(6).T)]
        b = P * [1, -1, 1]
        np.testing.assert_allclose(a, b[np.lexsort(b.round(6).T)], atol=1e-5)

    def ridge(self, deg, turn=None, radius=6.0):
        """A roof with its ridge along x, every side leaning by half of deg"""
        k = np.tan(np.radians(deg / 2))
        P, Q, i = sheet(z=lambda x, y: -k * np.abs(y - 160))
        edges = [(i(a, 3), i(a + 1, 3)) for a in range(8)]
        line = np.stack([np.linspace(0, 320, 90), np.full(90, 160.0), np.zeros(90)], 1)
        return finish.skin(plan(P, Q, ["Side"] * len(Q), roll=edges, lines={"Edge": (edges, line)}, turn=turn, radius=radius), {"Edge": line}, [["*", "paint"]], 3)

    def top(self, r):
        P = r["points"]
        return P[(np.abs(P[:, 0] - 160) < 25) & (P[:, 1] > 100) & (P[:, 1] < 220)]

    def two_doors(self, turn, pressed):
        """A side with a character line that runs over the gap between two doors, each with a net of its own. The line asks for more turn than the sheets have"""
        k = np.tan(np.radians(5.0))
        P, Q, i = sheet(nx=13, z=lambda x, y: -k * np.abs(y - 160))
        rear = Q[:, 0] >= i(6, 0)
        own = np.unique(Q[rear])
        twin = np.arange(len(P))
        seam = np.array([i(6, b) for b in range(7)])
        twin[seam] = len(P) + np.arange(7)
        P = np.vstack([P, P[seam]])
        Q = np.where(rear[:, None], twin[Q], Q)
        self.assertTrue(set(seam) <= set(own))
        sides = [(i(6, b), i(6, b + 1)) for b in range(6)]
        cut = sides + [(int(twin[a]), int(twin[b])) for a, b in sides]
        edge = [(i(a, 3), i(a + 1, 3)) for a in range(6)] + [(int(twin[i(a, 3)]), i(a + 1, 3)) for a in range(6, 12)]
        gap = np.stack([np.full(80, 240.0), np.linspace(40, 280, 80), -k * np.abs(np.linspace(40, 280, 80) - 160)], 1)
        line = np.stack([np.linspace(0, 480, 120), np.full(120, 160.0), np.zeros(120)], 1)
        d = plan(P, Q, ["Rear" if r else "Front" for r in rear], part=cut, roll=edge, lines={"Shut": (cut, gap), "Edge": (edge, line)}, turn=turn)
        if pressed:
            d["pressed"] = np.array(["Shut"])
        r = finish.skin(d, {"Shut": gap, "Edge": line}, [["*", "paint"]], 3)
        X = r["points"][r["kind"][:, None].repeat(4, 1).ravel() == 0] if len(r["kind"]) * 4 == len(r["points"]) else r["points"][np.unique(r["quads"][r["kind"] == 0])]
        top = lambda x: X[(np.abs(X[:, 0] - x) < 9) & (np.abs(X[:, 1] - 160) < 12), 2].max()
        return r, top(230) - top(140), top(250) - top(340)

    def test_a_character_line_runs_over_a_door_gap_as_if_it_were_not_there(self):
        r, front, rear = self.two_doors(18, True)
        self.assertEqual(r["told"]["sewn"], 6)
        self.assertLess(max(abs(front), abs(rear)), 0.25)
        gaps = r["points"][np.unique(r["quads"][r["kind"] == 0])]
        self.assertFalse(((np.abs(gaps[:, 0] - 240) < 1.5) & (gaps[:, 1] > 60) & (gaps[:, 1] < 260)).any(), "it is still cut open")
        r, front, rear = self.two_doors(18, False)
        self.assertEqual(r["told"]["sewn"], 0)
        self.assertGreater(max(front, rear), 0.4, "each door by itself ends in a free edge, and there the line stands out")

    def test_a_slit_that_cannot_be_sewn_has_corners_at_its_ends(self):
        """Beside the gap one part has three edges and the other two: the middle ones do not match"""
        y = [0.0, 40, 80, 120, 160]
        P = np.array([[x, b, 0] for x in (0.0, 40) for b in y] + [[x, b, 0] for x in (40.0, 80) for b in (0, 40, 120, 160)])
        Q = np.array([[i, i + 5, i + 6, i + 1] for i in range(4)] + [[10 + i, 14 + i, 15 + i, 11 + i] for i in range(3)])
        rim = [(5, 6), (6, 7), (7, 8), (8, 9), (10, 11), (11, 12), (12, 13)]
        d = plan(P, Q, ["A"] * 4 + ["B"] * 3, part=rim, lines={"Shut": (rim, None)})
        same, sewn = finish.shut(d, [["*", "paint"]])
        self.assertEqual((sewn, same is d), (0, True))
        d["pressed"] = np.array(["Shut"])
        out, sewn = finish.shut(d, [["*", "paint"]])
        self.assertEqual(sewn, 2)
        self.assertEqual(out["pin"].tolist(), [6, 8])
        self.assertEqual(len(np.unique(out["quads"])), 14)
        self.assertEqual(finish.shut(d, [["A", "glass"], ["*", "paint"]])[1], 0, "glass is no part of the metal")

    def test_a_calm_sheet_does_not_curl_towards_the_ledge_below_it(self):
        z, y = np.meshgrid(np.arange(0, 121, 40.0), np.arange(0, 121, 40.0), indexing="ij")
        X = np.stack([0 * z.ravel(), y.ravel(), z.ravel()], 1)
        i = lambda a, b: 4 * a + b
        Q = np.array([[i(a, b), i(a, b + 1), i(a + 1, b + 1), i(a + 1, b)] for a in range(3) for b in range(3)])
        net = finish.Net(Q, X, {}).finer()
        own = np.array(["Low", "Low", "Low", "Gate", "Gate", "Gate", "Top", "Top", "Top"])
        for row_ in (1, 2):  # the ledge below the gate, the fold above it
            e = (i(row_, 1), i(row_, 2))
            for still in ({"Gate"}, set()):
                (v, one, two, _deg, _mm, _way, *side), = finish.beside_lines(net.X, net.g, Q, None, {e: (20.0, 20.0)}, own, still)
                above = net.X[one[0], 2] > net.X[v[0], 2]
                if row_ == 1 and still:  # only the face below the ledge leans
                    self.assertEqual(side[0][:, 0].tolist(), [0, 1] if above else [1, 0])
                else:
                    self.assertEqual(side, [])

    def test_a_sheet_that_bends_one_way_does_not_fall_away_from_its_ledge(self):
        """A face over a ledge that is asked to turn by 20 degrees more than the two sheets do. Bent alike on both sides the big face comes down 100 mm above the ledge and rises again to meet it"""
        from types import SimpleNamespace

        y, z = np.meshgrid(np.arange(0, 401, 40.0), np.arange(0, 281, 40.0), indexing="ij")
        P = np.stack([0 * y.ravel(), y.ravel() + 100, z.ravel()], 1)
        i = lambda a, b: 8 * a + b
        Q = np.array([[i(a, b), i(a + 1, b), i(a + 1, b + 1), i(a, b + 1)] for a in range(10) for b in range(7)])
        own = np.where(P[Q].mean(1)[:, 2] > 80, "Gate", "Ledge")
        pairs, side = [(i(a, 2), "Edge", a / 10) for a in range(11)], np.ones(len(P))
        flat = SimpleNamespace(slope=lambda p: np.tile([1.0, 0, 0], (len(p), 1)))
        made = SimpleNamespace(made={"A": flat}, belongs=np.array(["A"] * len(Q)), beside={}, spec={"bowls": ["Gate"]})
        lean = lambda who: direct.Turned(P, Q, pairs, side, {"Edge": {"turn_deg": 20, "turn_kind": "ridge"}}, made, set(), own=who).corners(P)[:, 0]
        both, one = lean(None).reshape(11, 8)[5], lean(own).reshape(11, 8)[5]
        above, below = slice(3, 7), slice(0, 2)
        self.assertGreater(np.abs(both[above]).max(), 1.0)
        np.testing.assert_allclose(one[above], 0, atol=1e-9)
        np.testing.assert_allclose(one[below], both[below], atol=1e-9)

    def test_metal_does_not_turn_at_a_gap(self):
        x, y = np.meshgrid(np.arange(-150, 151, 6.0), np.arange(0, 401, 10.0), indexing="ij")
        i = lambda a, b: a * x.shape[1] + b
        Q = np.array([[i(a, b), i(a + 1, b), i(a + 1, b + 1), i(a, b + 1)] for a in range(50) for b in range(40)])
        own = np.where(Q[:, 0] < i(25, 0), "Front", "Rear")
        line = {"Shut": np.stack([0 * np.linspace(0, 400, 50), np.linspace(0, 400, 50), 0 * np.linspace(0, 400, 50)], 1)}
        for z, want in ((-(x**2) / 1600, 0.0), (np.abs(x) * np.tan(np.radians(2.0)) - x**2 / 1600, -4.0), (-np.abs(x) * np.tan(np.radians(2.0)), 4.0)):
            r, = hollow.seams(np.stack([x.ravel(), y.ravel(), z.ravel()], 1), Q, own, line, ["Shut"])
            self.assertAlmostEqual(r["deg"], want, delta=0.3)

    def test_character_line_is_rolled_with_its_radius(self):
        """The top of a rolled edge lies r (1 / cos(t/2) - 1) below the sharp one"""
        for radius in (5.0, 12.0):
            P = self.top(self.ridge(40, radius=radius))
            deep = -P[np.abs(P[:, 1] - 160) < 0.5, 2].max()
            self.assertAlmostEqual(deep, radius * (1 / np.cos(np.radians(20)) - 1), delta=0.25 * radius * 0.0642 + 0.08)

    def test_a_line_that_has_faded_leaves_the_squares_alone(self):
        """It ends on another line, so no loose end opens the rows. Where nothing is left of it they lie as they did"""
        P, Q, i = sheet(z=lambda x, y: -0.2 * np.abs(y - 160))
        edges = [(i(a, 3), i(a + 1, 3)) for a in range(8)]
        X, g = finish.grids(Q, len(P), {tuple(sorted(e)): 9.0 for e in edges}, P, 3)
        end = i(8, 3)
        new, _ = finish.roll(X, g, Q, edges, np.full(8, 6.0), np.linspace(1, 0, 8), stops={end, i(0, 3)})
        went = np.linalg.norm(new - X, axis=1)
        near = lambda x: went[(np.abs(X[:, 0] - x) < 6) & (np.abs(X[:, 1] - 160) < 30)].max()
        self.assertGreater(near(40), 1.0)
        self.assertLess(near(320), 0.15)

    def test_line_gets_the_strength_that_was_asked_for(self):
        """Near the line the sheets lean in, some cm away they lie where they were"""
        for want in (16.0, 40.0):
            r = self.ridge(26, turn=want)
            told = np.concatenate(r["told"]["turns"]["after"])
            off = np.abs(np.abs(told) - want)  # only where it ends on a rim the rim, which may not kink, has a say too
            self.assertLess(np.percentile(off, 75), 1.5)
            self.assertLess(off.max(), 5.0)
            P = r["points"][r["points"][:, 1] > 270]
            self.assertLess(np.abs(P[:, 2] + np.tan(np.radians(13)) * np.abs(P[:, 1] - 160)).max(), 2.0)


class Iron(unittest.TestCase):
    def net(self, z, n=33, step=10.0):
        x, y = np.meshgrid(np.arange(n) * step, np.arange(n) * step, indexing="ij")
        X = np.stack([x.ravel(), y.ravel(), z(x, y).ravel()], 1)
        q = np.array([[a * n + b, (a + 1) * n + b, (a + 1) * n + b + 1, a * n + b + 1] for a in range(n - 1) for b in range(n - 1)])
        cut = np.zeros(n * n, bool)
        cut.reshape(n, n)[[0, -1]] = cut.reshape(n, n)[:, [0, -1]] = True
        return X, q, cut

    def test_ripple_goes_and_crown_stays(self):
        crown = lambda x, y: -((x - 160) ** 2) / 1600 - (y - 160) ** 2 / 2400
        ripple = lambda x, y: 0.5 * np.sin(2 * np.pi * x / 90) * np.sin(2 * np.pi * y / 90)
        X, q, cut = self.net(lambda x, y: crown(x, y) + ripple(x, y))
        firm = np.where(cut, 1e4, 0.0)
        Y, move, _ = iron.press(X, q, cut, firm=firm)
        inner = (np.abs(X[:, :2] - 160) < 100).all(1)
        left = Y[inner, 2] - crown(Y[inner, 0], Y[inner, 1])
        self.assertLess(left.std(), 0.12 * 0.25)
        self.assertLess(np.percentile(iron.waves(Y, q, cut)[inner], 90), 0.2 * np.percentile(iron.waves(X, q, cut)[inner], 90))

    def test_the_end_of_a_crease_is_no_wave(self):
        """A crease that dies out inside the sheet: around its end both sides are one sheet, but neither side is wavy"""
        nx, ny = 61, 41
        x, y = np.meshgrid(np.arange(nx) * 8.0, (np.arange(ny) - 20) * 8.0, indexing="ij")
        X = np.stack([x, y, np.maximum(y, 0) * np.tan(np.radians(22 * np.clip(1 - x / 400, 0, 1)))], -1).reshape(-1, 3)
        q = np.array([[a * ny + b, (a + 1) * ny + b, (a + 1) * ny + b + 1, a * ny + b + 1] for a in range(nx - 1) for b in range(ny - 1)])
        cut = np.zeros(len(X), bool)
        cut[np.arange(48) * ny + 20] = True
        w = iron.waves(X, q, cut)
        beside = ~cut & (np.abs(X[:, 1]) < 40) & (X[:, 0] < 360) & (X[:, 0] > 40)
        self.assertLess(w[beside].max(), 1.0)
        bump = X.copy()
        near = np.hypot(X[:, 0] - 200, X[:, 1] + 40)
        bump[:, 2] += 4.0 * np.exp(-((near / 14) ** 2))
        self.assertGreater(iron.waves(bump, q, cut)[~cut & (near < 30)].max(), 4.0)  # a real dent right beside it is still seen

    def creased(self, turn=30):
        """A sheet with a rolled crease along x: two narrow rows on each side of it, as roll makes them"""
        y = np.array([-60.0, -50, -40, -30, -20, -10, -2, -1, 0, 1, 2, 10, 20, 30, 40, 50, 60])
        x = np.arange(41) * 6.0
        nx, ny = len(x), len(y)
        half = np.tan(np.radians(turn / 2))
        z = -half * np.where(np.abs(y) > 2, np.abs(y), 1 + y**2 / 4)
        X = np.stack([np.repeat(x, ny), np.tile(y, nx), np.tile(z, nx)], 1)
        q = np.array([[a * ny + b, (a + 1) * ny + b, (a + 1) * ny + b + 1, a * ny + b + 1] for a in range(nx - 1) for b in range(ny - 1)])
        line = np.zeros(len(X), bool)
        line[np.arange(nx) * ny + 8] = True
        return X, q, line, ny

    def test_a_crease_is_no_nick(self):
        for turn in (20, 60, 100):
            X, q, line, _ = self.creased(turn)
            self.assertEqual((iron.nicks(X, q, line, iron.seams(q)) > 0).sum(), 0, turn)

    def test_a_nick_beside_a_crease_is_found_and_healed(self):
        """Three points of the narrow row were pushed over the row behind them"""
        X, q, line, ny = self.creased()
        bad = X.copy()
        for a in (19, 20, 21):
            bad[a * ny + 10] += [0, 14, -3.5]
        S = iron.seams(q)
        now = iron.nicks(bad, q, line, S)
        found = iron.nicked(bad, q, now, S)
        self.assertEqual(len(found), 1)
        self.assertLess(np.linalg.norm(np.array(found[0]["at_mm"])[:2] - [120, 8]), 12)
        rim = (X[:, 0] < 1) | (X[:, 0] > 239) | (np.abs(X[:, 1]) > 59)
        Y, left, _, told = iron.heal(bad, q, rim | line, line)
        self.assertLess(left.sum(), 0.2 * now.sum(), told)
        np.testing.assert_allclose(Y[line | rim], bad[line | rim])  # the crease itself and the rim stay
        far = np.abs(X[:, 0] - 120) > 75
        np.testing.assert_allclose(Y[far], bad[far])

    def test_healing_a_nick_leaves_the_good_sheet_beside_it(self):
        """A try that takes the nick away but turns the sheet beside it is told from one that does not. Metal that lies back over itself is to go in any case"""
        X, q, line, ny = self.creased()
        S, bad = iron.seams(q), X.copy()
        bad[20 * ny + 12] += [0, 0, 3.0]
        turn = iron.nicks(bad, q, line, S).max()
        self.assertTrue(25 < turn < 90, turn)
        self.assertLess(iron.swayed(bad, X, q, line, S), 1.0)
        crumpled = X.copy()
        crumpled[:, 2] += np.where(X[:, 1] > 8, 1.5 * np.sin(X[:, 0] / 5) * np.exp(-(((X[:, 0] - 120) / 40) ** 2)), 0)
        self.assertGreater(iron.swayed(bad, crumpled, q, line, S), iron.SWAY)
        bad[20 * ny + 12] += [0, 14, 0]
        self.assertGreater(iron.nicks(bad, q, line, S).max(), 90)
        self.assertEqual(iron.swayed(bad, crumpled, q, line, S), 0.0)

    def test_where_creases_crowd_into_a_corner_they_melt(self):
        """Two creases cross, and the points around the crossing have been pushed over each other. A crossing does not slide, so moving what lies beside it does not help.
        Over a few rows the creases give up their roll there. The rim stays"""
        X, q, line, ny = self.creased(50)
        line[20 * ny + np.arange(ny)] = True
        bad = X.copy()
        for a, by in ((19, [16, 9, -5.4]), (20, [-16, -9, 5.4]), (21, [7, 16, -7])):
            for b in (6, 7, 8, 9, 10):
                bad[a * ny + b] += by
        S = iron.seams(q)
        before = iron.nicks(bad, q, line, S).sum()
        rim = (X[:, 0] < 1) | (X[:, 0] > 239) | (np.abs(X[:, 1]) > 59)
        _, stays, _, _ = iron.heal(bad, q, rim | line, line)
        Y, left, _, told = iron.heal(bad, q, rim | line, line, rim=rim)
        self.assertGreater(stays.sum(), 0.4 * before, "the case is one that healing alone cannot do")
        self.assertLess(left.sum(), 0.05 * before, told)
        np.testing.assert_allclose(Y[rim], bad[rim])
        far = np.abs(X[:, 0] - 120) > 75
        np.testing.assert_allclose(Y[far], bad[far])

    def test_ball_and_cylinder_have_no_waves(self):
        for z in (lambda x, y: np.sqrt(900.0**2 - (x - 160) ** 2) - 900, lambda x, y: np.sqrt(900.0**2 - (x - 160) ** 2 - (y - 160) ** 2) - 900):
            X, q, cut = self.net(z)
            self.assertLess(iron.waves(X, q, cut)[~cut].max(), 0.15)
            Y, move, _ = iron.press(X, q, cut)
            self.assertLess(np.abs(move).max(), 0.05)

    def test_a_long_hollow_in_a_roof_is_found(self):
        """Half a roof with a crown of 40 mm. Two humps of 15 mm leave a dip of 5 mm along the middle. On 30 mm that turns the light by hardly more than the crown does"""
        x, y = np.linspace(-600, 600, 61), np.linspace(0, 500, 26)
        X, Y = np.meshgrid(x, y)
        i = np.arange(X.size).reshape(X.shape)
        q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
        for hump in (0.0, 15.0):
            Z = 1600 - Y**2 / 6000 - X**2 / 20000 + hump * np.exp(-(((Y - 240) / 90) ** 2) - (X / 200) ** 2)
            r = iron.hollows(np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1), q, ["RoofC"] * len(q), ["RoofC", "Screen"])
            if not hump:
                self.assertLess(sum(x["mm"] for x in r), 0.3)
        self.assertEqual([x["panel"] for x in r], ["RoofC"])
        self.assertTrue(4 < r[0]["mm"] < 7, r)
        self.assertLess(abs(r[0]["at_mm"][1]), 150)

    def test_line_with_a_wrong_depth_gives_way(self):
        """A shut line drawn 3 mm too deep pulls a groove into the sheet. The sheet says so, and the line comes back most of the way"""
        X, q, cut = self.net(lambda x, y: 0 * x)
        cut[:] = False
        line = np.zeros(len(X), bool)
        line.reshape(33, 33)[16, :] = True
        X[:, 2] -= 3.0 * np.sin(np.pi * X[:, 1] / 320) * np.exp(-(((X[:, 0] - 160) / 25) ** 2))
        Y, move, _ = iron.press(X, q, cut, firm=np.where(line, 30.0, 0.0), runs=[(np.flatnonzero(line), 1.0)])
        inner = (np.abs(X[:, :2] - 160) < 100).all(1)
        self.assertLess(np.percentile(iron.waves(Y, q, cut)[inner], 95), 0.25 * np.percentile(iron.waves(X, q, cut)[inner], 95))

    def test_knot_is_untied(self):
        X, q, cut = self.net(lambda x, y: 0 * x)
        X[16 * 33 + 16, :2] += [14, 13]  # one point beyond its neighbours
        self.assertGreater(iron.folded(X, q, 0.5).sum(), 0)
        Y, told = iron.untangle(X, q, cut)
        self.assertEqual(told[1], 0)

    def test_big_systems_are_solved_right(self):
        X, q, cut = self.net(lambda x, y: 0 * x)
        e, A = iron.graph(q, len(X))
        from scipy.sparse import diags

        L = diags(np.asarray(A.sum(1)).ravel() + 0.1) - A
        y = np.random.default_rng(0).normal(size=len(X))
        np.testing.assert_allclose(L @ iron.solve(L, y, X), y, atol=1e-8)


class Lines(unittest.TestCase):
    def bow(self):
        t = np.linspace(0, 1, 120)[:, None]
        return np.array([0.0, 700, 900]) * (1 - t) + np.array([900.0, 760, 960]) * t + np.array([0, 60.0, 25]) * 4 * t * (1 - t)

    def test_small_kink_goes_and_the_line_stays(self):
        """A nick of half a millimetre turns the light by several degrees. No photo shows it, no press makes it"""
        X = self.bow()
        X[60:63, 2] += [0.6, 1.0, 0.5]
        self.assertGreater(law.kink(X)[0], 4)
        Y = law.fair(X)
        self.assertLess(law.kink(Y)[0], 1.5)
        self.assertLess(np.linalg.norm(Y - X, axis=1).max(), 0.9)
        np.testing.assert_allclose(Y[[0, -1]], X[[0, -1]], atol=1e-9)

    def test_corner_stays_and_calm_line_does_not_move(self):
        X = self.bow()
        self.assertLess(np.linalg.norm(law.fair(X) - X, axis=1).max(), 0.05)
        t = np.linspace(0, 200, 60)
        L = np.vstack([np.c_[t, 0 * t + 700, 0 * t], np.c_[0 * t + 200, 0 * t + 700, t][1:]])
        self.assertLess(np.linalg.norm(law.fair(L) - L, axis=1).max(), 0.9)
        self.assertGreater(law.kink(law.fair(L))[0], 25)

    def test_line_over_the_middle_has_no_ridge_there(self):
        """Its mirror image goes on from it, so at the middle it runs square across"""
        y = np.linspace(0, 500, 100)
        X = np.c_[1000 - (y / 100) ** 2, y, 0.5 * np.exp(-y / 8)]
        Y = law.fair(X)
        self.assertLess(abs(np.diff(Y[:2, 2])[0] / np.diff(Y[:2, 1])[0]), 0.02)


class Net(unittest.TestCase):
    def test_row_that_slipped_over_a_corner_comes_back(self):
        """A corner of glass points into the sheet. The first row beside it was laid across the corner, turned over as a whole"""
        P, Q, i = sheet(nx=13, ny=9, step=10.0)
        hole = {tuple(sorted((i(a, b), i(a + 1, b), i(a + 1, b + 1), i(a, b + 1)))) for a in range(6) for b in range(4)}
        Q = np.array([q for q in Q if tuple(sorted(q.tolist())) not in hole])
        rim = np.zeros(len(P), bool)
        rim[[i(a, b) for a in range(13) for b in (0, 8)] + [i(a, b) for a in (0, 12) for b in range(9)] + [i(a, 4) for a in range(7)] + [i(6, b) for b in range(5)]] = True
        X = P.copy()
        X[i(7, 5)] += [-14, -14, 0]
        X[i(7, 4)] += [-13, 0, 0]
        N = np.tile([0, 0, 1.0], (len(X), 1)) * np.sign(iron.lean(X, Q)[i(10, 6), 2])
        self.assertLess(iron.corner_sines(X, Q, N).min(), 0)
        Y, told = iron.straighten(X, Q, rim)
        self.assertGreater(iron.corner_sines(Y, Q, N).min(), 0.4)
        self.assertEqual(told[1], 0)
        np.testing.assert_allclose(Y[rim], X[rim])

    def test_strip_between_two_edges_lies_flat(self):
        """The same bend all over costs nothing, so without a say of its own a strip of 16 mm curls up like a gutter"""
        P, Q, i = sheet(nx=20, ny=5, step=4.0, z=lambda x, y: -0.09 * (y - 48) ** 2 / 4)
        cut = np.zeros(len(P), bool)
        cut[[i(a, b) for a in range(20) for b in (0, 4)]] = True
        self.assertAlmostEqual(iron.width(P, cut)[i(9, 2)], 16.0, delta=0.6)
        bow = lambda X: abs(X[i(9, 2), 2] - (X[i(9, 0), 2] + X[i(9, 4), 2]) / 2)
        Y = iron.press(P, Q, cut, firm=np.where(cut, 1e4, 0))[0]
        self.assertLess(bow(Y), 0.4 * bow(P))


class NoWobble(unittest.TestCase):
    def test_wavy_sheet_is_drawn_again_until_it_is_calm(self):
        """Lines that disagree in depth by many mm crumple the sheet between them. What comes out is below the limit all the same"""
        rng = np.random.default_rng(4)
        P, Q, i = sheet()
        P[:, 2] += rng.uniform(-14, 14, len(P))
        r = finish.skin(plan(P, Q, ["Side"] * len(Q)), {}, [["*", "paint"]], 3)
        self.assertGreater(r["told"]["waves_deg"]["before"][2], finish.WAVY)
        self.assertLess(max([w["deg"] for w in r["told"]["wavy"]], default=0), finish.WAVY)

    def test_coarser_model_uses_the_same_points(self):
        """Every field knows its rows and columns, so leaving out every other row gives whole squares and no holes"""
        P, Q, i = sheet()
        r = finish.skin(plan(P, Q, ["Side"] * len(Q)), {}, [["*", "paint"]], 3)
        a, b = r["cell"] % 64, r["cell"] // 64
        for step in (2, 4, 8):
            key, count = np.unique(np.stack([r["field"], a // step, b // step], 1), axis=0, return_counts=True)
            sheet_ = np.isin(key[:, 0], np.unique(r["field"][r["kind"] == 0]))
            self.assertTrue((count[sheet_] == step * step).all())


class Seats(unittest.TestCase):
    """A pane is one bowl behind its mouldings, however their lines rise and turn"""

    def pane(self):
        x, y = np.meshgrid(np.linspace(-300, 300, 41), np.linspace(-600, 600, 81), indexing="ij")
        bowl = -((y / 600) ** 2) * 90 - (x / 300) ** 2 * 8
        # the lines of the mouldings lift the lower corners by 14 mm and pull the upper ones 6 mm down
        lifted = 14 * np.exp(-(((x - 300) / 120) ** 2 + ((abs(y) - 600) / 160) ** 2)) - 6 * np.exp(-(((x + 300) / 80) ** 2 + ((abs(y) - 600) / 160) ** 2))
        d = np.minimum(300 - abs(x), 600 - abs(y)).ravel()
        return np.stack([x, y, bowl + lifted], -1).reshape(-1, 3), bowl.ravel(), d

    def test_the_glass_does_not_follow_a_line_that_rises(self):
        P, bowl, d = self.pane()
        back, told = finish.seat(P, np.tile([0, 0, 1.0], (len(P), 1)), d < 1, 20.0)
        Z = (P[:, 2] - back).reshape(41, 81)
        self.assertLess(np.abs(Z.ravel() - bowl)[d > 150].max(), 1.5, "the middle stays where the photos put it")
        self.assertGreater(back.reshape(41, 81)[-1, 0], 8)
        self.assertGreater(back[d < 1].min(), -0.1, "no glass in front of its moulding")
        self.assertLess(max(np.diff(Z, 2, axis=0).max(), np.diff(Z, 2, axis=1).max()), 0.01, "round everywhere, hollow nowhere")

    def test_it_lies_no_deeper_than_allowed(self):
        P, bowl, d = self.pane()
        back, told = finish.seat(P, np.tile([0, 0, 1.0], (len(P), 1)), d < 1, 6.0)
        self.assertLess(back[d < 1].max(), 6.3)

    def test_the_moulding_reaches_down_to_the_glass(self):
        P, Q, i = sheet(nx=17, ny=13, step=40.0, z=lambda x, y: -(((x - 320) / 320) ** 2) * 12 - ((y - 280) / 240) ** 2 * 10)
        lift = np.exp(-(((P[:, 0] - 120) / 90) ** 2 + ((P[:, 1] - 120) / 90) ** 2)) * 12
        P[:, 2] += lift
        inside = lambda q: all(80 <= P[v, 0] <= 560 and 80 <= P[v, 1] <= 480 for v in q)
        owner = ["Pane" if inside(q) else "Frame" for q in Q.tolist()]
        cut = [(i(a, b), i(a + 1, b)) for a in range(2, 14) for b in (1, 11)] + [(i(a, b), i(a, b + 1)) for a in (2, 14) for b in range(1, 11)]
        lines = {}
        for n, E in dict(Low=cut[0:24:2], High=cut[1:24:2], Left=cut[24:34], Right=cut[34:]).items():
            X = P[[E[0][0], *(e[1] for e in E)]]
            lines[n] = (E, np.stack([np.interp(np.linspace(0, 1, 80), np.linspace(0, 1, len(X)), c) for c in X.T], 1))
        look, curves = [["Pane", "glass"], ["*", "paint"]], {n: X for n, (_, X) in lines.items()}
        d = plan(P, Q, owner, part=cut, lines=lines)
        flat, r = (finish.skin(d, curves, look, 3, seats=s) for s in (None, {"Pane": 20.0}))
        self.assertGreater(r["told"]["seats"]["Pane"]["behind_mm"][2], 3)
        low = lambda z, who, kind: z["points"][np.unique(z["quads"][(np.array([str(p) for p in z["panel"]]) == who) & np.isin(z["kind"], kind)])]
        near = lambda X: X[(np.linalg.norm(X[:, :2] - [100, 100], axis=1) < 60)]
        glass, wall = near(low(r, "Pane", [0])), near(low(r, "Frame", [1, 2]))
        self.assertLess(wall[:, 2].min(), glass[:, 2].min(), "one looks at the wall of the moulding, not into the car")
        frame = lambda z: near(low(z, "Frame", [0]))
        np.testing.assert_allclose(np.sort(frame(r)[:, 2]), np.sort(frame(flat)[:, 2]), atol=1e-4)  # one solve for all edges leaves some millionths


class Pane(unittest.TestCase):
    def test_a_folded_corner_grows_no_horn(self):
        """One point of a pane faces sideways, as in a corner where the net had folded. It goes back into the bowl like the others"""
        x, y = np.meshgrid(np.linspace(-300, 300, 25), np.linspace(-200, 200, 17))
        P = np.stack([x.ravel(), y.ravel() + 700, -(x.ravel() ** 2) / 4000 - y.ravel() ** 2 / 3000], 1)
        rim = (np.abs(P[:, 0]) > 299) | (np.abs(P[:, 1] - 700) > 199)
        P[rim, 2] += 3
        N = np.tile([0.0, 0, 1], (len(P), 1))
        N[0], N[-1] = [0.995, 0, 0.1], [0, -0.6, -0.8]
        back, _ = finish.seat(P, N, rim, 12.0)
        self.assertLess(np.abs(back).max(), 25)
        self.assertGreater(back[rim].min(), -1)


class Strength(unittest.TestCase):
    def piece(self, **k):
        return dict(dict(at_mm=50, model_deg=10.0, lacks_deg=0.0, unsure_deg=2.0, photos=5), **k)

    def test_sure_photos_move_the_line_and_unsure_ones_do_not(self):
        self.assertGreater(strength.believed(self.piece(lacks_deg=8.0)), 16)
        self.assertLess(strength.believed(self.piece(lacks_deg=8.0, unsure_deg=20.0)), 12)
        self.assertLess(strength.believed(self.piece(lacks_deg=90.0)), 23)

    def test_line_grows_and_dies_along_its_way(self):
        row = dict(mm=1100, pieces=[self.piece(at_mm=55 + 110 * i, model_deg=v) for i, v in enumerate([1, 4, 10, 16, 20, 20, 16, 10, 4, 1])])
        t, sign = strength.along(row)
        self.assertEqual(sign, 1)
        self.assertLess(t[0], 6)
        self.assertGreater(max(t[3:6]), 14)
        self.assertLess(t[-1], 6)


def field(n=41, size=400.0):
    """A bowed sheet of n by n points, its quads and its rim"""
    x, y = np.meshgrid(np.linspace(-size / 2, size / 2, n), np.linspace(-size / 2, size / 2, n), indexing="ij")
    ids = np.arange(n * n).reshape(n, n)
    q = np.stack([ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]], -1).reshape(-1, 4)
    return x.ravel(), y.ravel(), q


class Blotches(unittest.TestCase):
    def test_a_crown_has_no_ring_and_a_dent_has_one(self):
        x, y, q = field()
        cut = np.zeros(len(x), bool)
        crown = -(x**2) / 3000 - y**2 / 9000
        saddle = -(x**2) / 3000 + y**2 / 5000
        for shape in (crown, saddle, x * 0.0):
            self.assertEqual(iron.rings(np.c_[x, y, shape], q, cut).max(), 0)
        dent = crown - 1.2 * np.exp(-((x - 30) ** 2 + (y + 20) ** 2) / (2 * 32**2))
        d = iron.rings(np.c_[x, y, dent], q, cut)
        self.assertGreater(d.max(), 0.5)
        worst = np.c_[x, y][d > 0.8 * d.max()]
        self.assertLess(np.linalg.norm(worst - [30, -20], axis=1).min(), 60)

    def test_a_shape_that_runs_through_is_no_ring(self):
        x, y, q = field()
        ridge = 4 * np.exp(-(x**2) / (2 * 40**2))
        self.assertEqual(iron.rings(np.c_[x, y, ridge], q, np.zeros(len(x), bool)).max(), 0)


class Edges(unittest.TestCase):
    """A panel edge lies on its sheet"""

    def setUp(self):
        self.x, self.y, self.q = field()
        self.crown = -(self.x**2) / 3000 - self.y**2 / 6000
        self.rim = self.x > 199
        self.near = np.exp(-((200 - self.x) / 6.0) ** 2)  # how far the metal follows its edge

    def test_a_bump_in_the_depth_of_an_edge_goes(self):
        bump = 2.0 * np.exp(-(self.y**2) / (2 * 30**2)) * self.near
        X, went = iron.trim(np.c_[self.x, self.y, self.crown + bump], self.q, self.rim, self.rim)
        self.assertLess(np.abs(X[self.rim, 2] - self.crown[self.rim]).max(), 0.3)
        self.assertEqual(np.abs(went[self.x < 170]).max(), 0)

    def test_what_is_right_stays_and_what_is_far_off_is_a_shape(self):
        good = np.c_[self.x, self.y, self.crown]
        self.assertLess(np.abs(iron.trim(good, self.q, self.rim, self.rim)[1]).max(), 0.25)  # a crown of 1.5 m radius
        flange = np.c_[self.x, self.y, self.crown - 9 * self.near]
        self.assertLess(np.abs(iron.trim(flange, self.q, self.rim, self.rim)[1]).max(), 0.25)

    def test_a_narrow_strip_is_left_alone(self):
        bump = 2.0 * np.exp(-(self.y**2) / (2 * 30**2)) * self.near
        X = np.c_[self.x, self.y, self.crown + bump]
        both = self.rim | (np.abs(self.x - 140) < 1)
        self.assertEqual(np.abs(iron.trim(X, self.q, both, self.rim)[1]).max(), 0)


class Joints(unittest.TestCase):
    """Two lines read each for itself and pulled to one point that lies wrong"""

    def lines(self, off):
        t = np.linspace(0, 1, 60)[:, None]
        p = np.array([0.0, 500, 800])
        a = np.array([-300.0, 500, 800]) * (1 - t) + p * t
        b = p * (1 - t) + np.array([290.0, 580, 800]) * t
        there = p + [0, 0, off]
        return dict(A=edit.pull(a, -1, there, 30), B=edit.pull(b, 0, there, 30), T=np.array([there, there + [0, 0, 50], there + [0, 0, 200.0]]))

    def test_the_hook_goes_and_the_lines_stay(self):
        C = self.lines(5.0)
        old = {n: X.copy() for n, X in C.items()}
        told = law.run_on(C, list(C))
        self.assertEqual(len(told), 1)
        self.assertGreater(told[0]["swerve"], 25)
        self.assertLess(told[0]["left"], 4)
        self.assertLess(told[0]["moved_mm"], 9)
        np.testing.assert_allclose(C["A"][-1], C["B"][0], atol=1e-9)
        np.testing.assert_allclose(C["T"][0], C["A"][-1], atol=1e-9)  # what else ended there comes along
        for n, e in (("A", 0), ("B", -1)):
            np.testing.assert_allclose(C[n][e], old[n][e])
        self.assertLess(law.run_on(C, list(C))[0]["swerve"], 5)

    def test_a_calm_joint_and_a_corner_are_left_alone(self):
        C = self.lines(0.0)
        old = {n: X.copy() for n, X in C.items()}
        law.run_on(C, list(C))
        for n in C:
            np.testing.assert_array_equal(C[n], old[n])
        t = np.linspace(0, 1, 40)[:, None]
        C = dict(A=np.array([-200.0, 500, 800]) * (1 - t) + np.array([0, 500.0, 800]) * t, B=np.array([0, 500.0, 800]) * (1 - t) + np.array([0, 500.0, 600]) * t)
        self.assertEqual(law.run_on(C, list(C)), [])


if __name__ == "__main__":
    unittest.main()
