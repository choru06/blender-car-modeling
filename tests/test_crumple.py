"""What the eye calls wavy, crumpled or dented fails, and what a press makes passes."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import cage
import crumple
import finish
import iron
import law


def sheet(z, wide=400, high=300, step=6.0):
    """An upright face of squares, bowed outwards, z(y, x) mm farther out"""
    x, y = np.arange(0, wide + 1, step), np.arange(0, high + 1, step)
    gx, gy = np.meshgrid(x, y)
    out = 40 - ((gx - wide / 2) ** 2 + (gy - high / 2) ** 2) / 4000 + z(gx, gy)
    P = np.stack([gx.ravel(), out.ravel() + 700, gy.ravel()], 1)
    n = len(x)
    q = np.array([[j * n + i, (j + 1) * n + i, (j + 1) * n + i + 1, j * n + i + 1] for j in range(len(y) - 1) for i in range(n - 1)])
    return P, q, np.array(["Door"] * len(q))


bump = lambda x, y, h, r: h * np.exp(-((x - 200) ** 2 + (y - 150) ** 2) / r**2)


class Faces(unittest.TestCase):
    def test_a_pressed_face_passes(self):
        self.assertEqual(crumple.faces(*sheet(lambda x, y: 0 * x)), [])
        calm = crumple.faces(*sheet(lambda x, y: 6 * np.sin((y - 150) / 95)))  # one long S from a waist to a sill
        self.assertFalse([r for r in calm if r["kind"] == "wave" and r["deg"] > crumple.WAVE], calm)

    def test_a_wave_of_a_mm_fails(self):
        found = crumple.faces(*sheet(lambda x, y: 0.9 * np.sin(x / 12) * np.exp(-(((x - 200) / 60) ** 2 + ((y - 150) / 40) ** 2))))
        self.assertEqual(found[0]["kind"], "wave")
        self.assertGreater(found[0]["deg"], crumple.WAVE)
        self.assertLess(np.linalg.norm(np.array(found[0]["at_mm"])[[0, 2]] - [200, 150]), 60)

    def test_a_dent_fails_and_the_same_bend_on_a_crease_does_not(self):
        P, q, name = sheet(lambda x, y: -bump(x, y, 4.0, 35))
        self.assertTrue([r for r in crumple.faces(P, q, name) if r["deg"] > crumple.DENT])
        P, q, name = sheet(lambda x, y: -4.0 * np.exp(-(((y - 150) / 12) ** 2)))  # a groove that somebody drew
        line = np.stack([np.arange(0, 401, 6.0), np.full(67, 736.0), np.full(67, 150.0)], 1)
        self.assertTrue([r for r in crumple.faces(P, q, name) if r["deg"] > crumple.DENT])
        self.assertEqual([r for r in crumple.faces(P, q, name, [(line, 26.0)]) if r["deg"] > crumple.WAVE], [])

    def test_streaks_beside_a_crease_fail(self):
        ridge = lambda x, y: -0.35 * np.abs(y - 150)
        line = np.stack([np.arange(0, 401, 6.0), 740 - (np.arange(0, 401, 6.0) - 200) ** 2 / 4000, np.full(67, 150.0)], 1)
        self.assertEqual([r for r in crumple.faces(*sheet(ridge), [(line, 5.0)]) if r.get("beside")], [])
        streaks = lambda x, y: ridge(x, y) + 1.2 * np.sin(x / 5) * np.exp(-(((x - 200) / 25) ** 2 + ((y - 162) / 7) ** 2))
        found = [r for r in crumple.faces(*sheet(streaks, step=3.0), [(line, 5.0)]) if r.get("beside")]
        self.assertTrue(found)

    def test_a_shallow_dent_fails_and_what_nobody_sees_passes(self):
        bad = lambda h, r: [k for k in crumple.faces(*sheet(lambda x, y: -bump(x, y, h, r))) if crumple.fails(k)]
        self.assertTrue(bad(1.2, 35))  # 1.2 mm deep and as wide as a palm
        self.assertFalse(bad(0.3, 35))
        self.assertFalse(bad(1.0, 60))


def light_net(z, wide=1600, high=240, dx=80.0, dy=12.0):
    """A net with few points, as it is handed over, and the way light sees each corner of its squares"""
    x, y = np.arange(0, wide + 1, dx), np.arange(0, high + 1, dy)
    gx, gy = np.meshgrid(x, y)
    out = lambda a, b: 740 - (a - wide / 2) ** 2 / 40000 - (b - high / 2) ** 2 / 4000 + z(a, b)
    e = 1e-3
    N = np.stack([(out(gx - e, gy) - out(gx + e, gy)) / 2 / e, np.ones(gx.shape), (out(gx, gy - e) - out(gx, gy + e)) / 2 / e], 2).reshape(-1, 3)
    N /= np.linalg.norm(N, axis=1)[:, None]
    n = len(x)
    q = np.array([[j * n + i, (j + 1) * n + i, (j + 1) * n + i + 1, j * n + i + 1] for j in range(len(y) - 1) for i in range(n - 1)])
    return np.stack([gx.ravel(), out(gx, gy).ravel(), gy.ravel()], 1), q, np.array(["Roof"] * len(q)), N[q]


class HandedOver(unittest.TestCase):
    def bad(self, z, **k):
        P, q, name, looks = light_net(z, **k)
        return [r for r in crumple.faces(P, q, name, looks=looks) if crumple.fails(r)]

    def test_long_thin_squares_raise_no_alarm(self):
        self.assertEqual(self.bad(lambda x, y: 0 * x), [])
        self.assertEqual(self.bad(lambda x, y: 0 * x, dx=160.0, dy=8.0), [])

    def test_a_gutter_runs_on_to_the_ends_and_a_long_dent_does_not(self):
        across = lambda y: -3 * np.exp(-(((y - 120) / 25) ** 2))
        self.assertEqual(self.bad(lambda x, y: across(y)), [])
        for half in (150, 400):  # a foot long, a yard long: it stops in the middle of the metal
            found = self.bad(lambda x, y: across(y) * np.exp(-(((x - 800) / half) ** 2)))
            self.assertTrue(found, half)
            self.assertLess(abs(found[0]["at_mm"][0] - 800), half)

    def test_it_reads_what_light_sees_and_not_the_flat_squares(self):
        P, q, name, looks = light_net(lambda x, y: 0 * x)
        mid = P[q]
        lean = np.zeros_like(looks)
        lean[..., 2] = 0.09 * np.sin((mid[..., 2] - 120) / 12) * np.exp(-(((mid[..., 0] - 800) / 200) ** 2))
        self.assertFalse(crumple.faces(P, q, name))
        self.assertTrue([r for r in crumple.faces(P, q, name, looks=looks + lean) if crumple.fails(r)])


class Taut(unittest.TestCase):
    def test_a_shaky_line_goes_straight_and_nothing_real_is_lost(self):
        x = np.linspace(0, 900, 151)
        bow = np.stack([x, 800 + 0 * x, 700 - ((x - 450) / 450) ** 2 * 30], 1)
        shaky = bow + np.stack([0 * x, 0.5 * np.sin(x / 25), 0.7 * np.sin(x / 33 + 1)], 1)
        self.assertGreater(law.sways(shaky)[0], 1.0)
        Y = law.taut(shaky, 1.0)
        self.assertLess(law.sways(Y)[0], 0.4)
        self.assertLess(np.abs(Y - bow).max(), 1.3)
        np.testing.assert_allclose(Y[[0, -1]], shaky[[0, -1]], atol=1e-6)
        corner = np.vstack([np.stack([np.linspace(0, 300, 61), np.zeros(61), np.zeros(61)], 1), np.stack([300 + 30 * np.sin(np.linspace(0, np.pi / 2, 20)), np.zeros(20), 30 - 30 * np.cos(np.linspace(0, np.pi / 2, 20))], 1)[1:],
                            np.stack([np.full(40, 330.0), np.zeros(40), np.linspace(30, 230, 40)], 1)[1:]])
        self.assertLess(np.linalg.norm(law.taut(corner, 1.0) - corner, axis=1).max(), 1.3)  # a round corner is no wriggle

    def test_two_lines_that_go_on_into_each_other_are_one_string(self):
        x = np.linspace(0, 400, 81)
        z = lambda x: 20 - (x - 400) ** 2 / 8000 + 0.6 * np.sin(x / 21)
        C = dict(A=np.stack([x, 0 * x + 9, z(x)], 1), B=np.stack([x + 400, 0 * x + 9, z(x + 400)], 1), Up=np.stack([np.full(41, 200.0), np.full(41, 9.0), z(200) + np.linspace(0, 200, 41)], 1))
        told = law.strung(C, ["A", "B", "Up"], 1.0)
        np.testing.assert_allclose(C["A"][-1], C["B"][0], atol=1e-6)
        way = C["A"][-1] - C["A"][-4], C["B"][3] - C["B"][0]
        self.assertGreater(way[0] @ way[1] / np.linalg.norm(way[0]) / np.linalg.norm(way[1]), np.cos(np.radians(0.6)))
        self.assertLess(np.linalg.norm(C["A"] - C["Up"][0], axis=1).min(), 2.6)  # what ended on it ends on it
        self.assertLess(max(b for _, b in told.values()), 0.5)
        C = dict(A=np.stack([x, 0 * x + 9, z(x)], 1), B=np.stack([x + 400, 0 * x + 9, z(x + 400)], 1))
        place = C["A"][-1] + [1.5, 0, 0.8]
        law.strung(C, ["A", "B"], 1.0, pins=[place, place + [50.0, 0, 0]])
        np.testing.assert_allclose((C["A"][-1], C["B"][0]), (place, place), atol=1e-6)  # a corner that is told by a number stays there


class Fade(unittest.TestCase):
    def test_a_crease_dies_at_the_end_that_was_named_whichever_way_it_was_drawn(self):
        X = np.array([[750.0, 850, 1000], [-830, 850, 960]])  # from the rear door to the front
        rule = dict(radius_mm=6, fade_mm=[300, 0])
        for line, said in ((X, [0, 300]), (X[::-1], [300, 0])):
            self.assertEqual(cage.from_the_front(rule, line)["fade_mm"], said)
            lines = cage.Lines({"Shoulder": dict(points_mm=line.tolist(), cyclic=False)}, {})
            pts = np.array([[x, 850.0, 1000 + (x - 750) * 40 / 1580] for x in (740, 700, 0, -40, -780, -820)])
            much, _ = cage.temper([(0, 1), (2, 3), (4, 5)], {e: {"Shoulder"} for e in ((0, 1), (2, 3), (4, 5))}, {"Shoulder": cage.from_the_front(rule, line)}, lines, pts, 6.0)
            self.assertLess(much[0] if line[0, 0] > 0 else much[2], 0.1)  # at its start it is gone
            self.assertGreater(much[2] if line[0, 0] > 0 else much[0], 0.99)
        self.assertEqual(cage.from_the_front(dict(fade_mm=80), X), dict(fade_mm=80))


class Sits(unittest.TestCase):
    def test_a_gap_stays_on_its_line_however_far_the_finer_net_shrank_away(self):
        z = np.arange(5) * 60.0
        V = np.array([[x, 0.0, k] for x in (-90.0, 0.0, 12.0) for k in z])  # wide squares on one side of the line, narrow ones on the other
        quads = np.array([[5 * i + k, 5 * i + 5 + k, 5 * i + 6 + k, 5 * i + 1 + k] for i in range(2) for k in range(4)])
        net = finish.Net(quads, V, {})
        for _ in range(3):
            net.finer()
        line = {"Gap": finish.Line(np.stack([0 * z, 0 * z, z], 1))}
        on = {(5 + k, 6 + k): ["Gap"] for k in range(4)}
        row = lambda X: X[np.unique(np.concatenate([finish.row(net.g, [f], [1], 0)[0] for f in range(4)]))]
        self.assertGreater(np.abs(row(net.X)[:, 0]).max(), 8.0)
        self.assertLess(np.abs(row(finish.on_the_lines(net.X, net.g, quads, on, line, net=V))[:, 0]).max(), 0.5)
        far = V + [30.0, 0, 0]  # an edge that only passes the line is left alone
        np.testing.assert_allclose(finish.on_the_lines(net.X + [30.0, 0, 0], net.g, quads, on, line, net=far), net.X + [30.0, 0, 0])


class Crest(unittest.TestCase):
    def test_a_gap_that_opens_does_not_push_the_crease_beside_it_aside(self):
        x, z = np.r_[np.arange(0, 16, 2.0), 16 + np.arange(0, 30, 3.0)], np.arange(0, 120, 6.0)
        n, m = len(z), len(x)
        X = np.array([[a, -0.25 * max(a - 16, 0), b] for a in x for b in z])  # a rim at 0, a crease at 16, beyond it the sheet falls away
        q = np.array([[i * n + k, i * n + n + k, i * n + n + k + 1, i * n + k + 1] for i in range(m - 1) for k in range(n - 1)])
        rim, line = np.arange(n), 8 * n + np.arange(n)
        way = np.zeros_like(X)
        way[line] = [0, 0, 1.0]
        moved = (rim, np.tile([6.0, 0, 0], (n, 1)), None)
        self.assertGreater(finish.follow(X, q, [moved])[line, 0].max(), 1.0)
        D = finish.follow(X, q, [moved, finish.crests(X, line, way, moved)])
        self.assertLess(np.abs(D[line, :2]).max(), 0.02)
        self.assertGreater(np.diff((X + D)[:, 0].reshape(m, n)[:9, 5]).min(), 0.5)  # the rows between share the room that is left
        near = (rim, np.tile([14.0, 0, 0], (n, 1)), None)
        self.assertEqual(len(finish.crests(X, line, way, near)[0]), 0)  # where the gap reaches the crease it has to give way


class Room(unittest.TestCase):
    def test_the_metal_goes_along_where_an_edge_lies_deeper_and_stays_on_its_form_where_not(self):
        a, z = np.radians(np.arange(0, 60, 2.0)), np.arange(0, 60, 4.0)
        n, m, R = len(z), len(a), 80.0
        X = np.array([[R * np.sin(u), R * np.cos(u), v] for u in a for v in z])
        q = np.array([[i * n + k, i * n + n + k, i * n + n + k + 1, i * n + k + 1] for i in range(m - 1) for k in range(n - 1)])
        rims = np.arange(m * n) < n
        turn = lambda P: np.degrees(np.abs(np.diff(np.arctan2(*np.diff(P.reshape(m, n, 3)[:, 7], axis=0)[:, 1::-1].T))))
        for deeper in (0.0, 1.0):
            u = 5.0 / R
            goal = np.stack([np.full(n, (R - deeper) * np.sin(u)), np.full(n, (R - deeper) * np.cos(u)), z], 1)
            D = finish.follow(X, q, [(np.arange(n), goal - X[:n], None)])
            Y = finish.made_room(X, D, q, rims, np.zeros(m * n, bool))
            np.testing.assert_allclose(Y[:n], goal, atol=0.05)
            self.assertLess(turn(Y).max(), 5.0 if deeper else 2.6)
            if not deeper:
                self.assertLess(np.abs(np.linalg.norm(Y[:, :2], axis=1) - R).max(), 0.03)


class Yields(unittest.TestCase):
    def test_two_versions_of_a_sheet_meet_on_a_slope_and_not_along_a_step(self):
        x = np.arange(0, 200, 5.0)
        X = np.stack([x, 0 * x, 0 * x], 1)
        two = np.array([[50.0, 0, 0], [140, 0, 0]])
        w = finish.yields(X, two, np.array([True, False]))
        self.assertEqual((w[0], w[10], w[28], w[-1]), (1, 1, 0, 0))
        self.assertLess(np.abs(np.diff(w)).max(), 0.16)
        self.assertTrue((np.diff(w[10:29]) <= 0).all())
        np.testing.assert_array_equal(finish.yields(X, two, np.array([True, True])), 1)
        np.testing.assert_array_equal(finish.yields(X, two, np.array([False, False])), 0)


class Glide(unittest.TestCase):
    def test_a_point_that_is_slid_stays_in_the_metal(self):
        a, y = np.linspace(0, 1.6, 13), np.arange(13) * 8.0
        X = np.array([[60 * np.cos(t), v, 60 * np.sin(t)] for t in a for v in y])
        q = np.array([[i * 13 + j, (i + 1) * 13 + j, (i + 1) * 13 + j + 1, i * 13 + j + 1] for i in range(12) for j in range(12)])
        way = np.array([[-np.sin(t), 0, np.cos(t)] for t in a for _ in y])
        go = np.zeros(len(X))
        inner = [i * 13 + j for i in range(2, 10) for j in range(1, 12)]
        go[inner] = np.random.default_rng(0).uniform(2, 9, len(inner))
        P = X + way * go[:, None]
        off = lambda Z: np.abs(np.hypot(Z[inner, 0], Z[inner, 2]) - 60).max()
        Y = iron.glide(P, X, q, np.zeros(len(q), int), go == 0)
        self.assertGreater(off(P), 0.5)
        self.assertLess(off(Y), 0.01)
        np.testing.assert_allclose(Y[go == 0], X[go == 0])


if __name__ == "__main__":
    unittest.main()
