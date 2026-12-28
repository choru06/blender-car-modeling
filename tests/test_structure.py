"""How the parts of a car meet, open and close: anatomy.py, swing.py, inner.py and what finish.py does with it. Without Blender"""

from collections import defaultdict
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"))
import anatomy  # noqa: E402
import finish  # noqa: E402
import inner  # noqa: E402
import iron  # noqa: E402
import live  # noqa: E402
import swing  # noqa: E402


def side_of_car(front=lambda z: 0 * z, nx=17, nz=13, step=60.0):
    """A flat flank, 960 x 720 mm, with a door in the middle of it. front: how far the front edge of the door is bent forward at each height"""
    x, z = np.meshgrid(np.arange(nx) * step, 300 + np.arange(nz) * step, indexing="ij")
    P = np.stack([x, np.full_like(x, 800.0), z], -1).reshape(-1, 3)
    i = lambda a, b: a * nz + b
    a0, a1, b0, b1 = 5, 12, 2, 10
    near = np.clip(1 - np.abs(np.arange(nx) - a0) / 4, 0, 1)
    P[:, 0] -= (near[:, None] * front(z[0])[None]).ravel()
    Q = np.array([[i(a, b), i(a, b + 1), i(a + 1, b + 1), i(a + 1, b)] for a in range(nx - 1) for b in range(nz - 1)])
    door = lambda a, b: a0 <= a < a1 and b0 <= b < b1
    owner = ["Door" if door(a, b) else "Fender" if a < a0 else "Side" for a in range(nx - 1) for b in range(nz - 1)]
    lines = dict(DoorF=[(i(a0, b), i(a0, b + 1)) for b in range(b0, b1)], DoorR=[(i(a1, b), i(a1, b + 1)) for b in range(b0, b1)],
                 DoorT=[(i(a, b1), i(a + 1, b1)) for a in range(a0, a1)], DoorB=[(i(a, b0), i(a + 1, b0)) for a in range(a0, a1)])  # fmt: skip
    m = dict(points=P, quads=Q, owner=owner, on_line={e: {n} for n, E in lines.items() for e in E}, rim=[])
    return m, lines


ROLE = dict(Door="front_door", Fender="fender", Side="side")


def finished(m, lines, wide=3.5, stays=(), rounds=(), proud=None):
    """The same body with its gaps open, as live makes it. stays: (line, panel whose edge lies on it)"""
    part = {tuple(sorted(e)): 3.5 for E in lines.values() for e in E}
    part, deep, lips, joints, touch = anatomy.shape(m, part, dict.fromkeys(part, 99.0), ROLE, set())
    lips = live.proud(dict(proud=proud or {}), m, lips)
    P, names, E = m["points"], sorted(lines), list(part)
    where = {tuple(sorted(e)): names.index(n) for n, es in lines.items() for e in es}
    curve = {}
    for n, es in lines.items():
        ids = [es[0][0], *(b for _, b in es)]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[ids], axis=0), axis=1))]
        u = np.linspace(0, s[-1], 60)
        curve[n] = np.stack([np.interp(u, s, P[ids, k]) for k in range(3)], 1)
    d = dict(points=P, control=P, quads=m["quads"], owner=np.array(m["owner"]), sharp=np.array(E, int), strength=np.full(len(E), np.sqrt(0.6)), pin=np.zeros(0, int), pin_steps=np.zeros(0),
             part=np.array(E, int), part_mm=np.array([part[e] for e in E]), part_deep=np.array([deep[e] for e in E]), joint_way=np.tile([0.0, 1, 0], (len(P), 1)), on_edge=np.array([(*e, k) for e, k in where.items()], int),
             on_name=np.array(names), roll_edge=np.zeros((0, 2), int), roll_mm=np.zeros(0), roll_share=np.zeros(0), lip_edge=np.array([r[0] for r in lips], int), lip_panel=np.array([r[1] for r in lips]),
             lip_mm=np.array([r[2] for r in lips]), lip_up=np.array([r[3] for r in lips]), lip_kind=np.array([r[4] for r in lips]))  # fmt: skip
    if stays:
        given = [(tuple(sorted(e)), p, p == panel) for n, panel in stays for e in lines[n] for p in ("Door", "Side", "Fender")]
        d.update(keep_edge=np.array([r[0] for r in given]), keep_panel=np.array([r[1] for r in given]), keep_stays=np.array([r[2] for r in given]))
        d["part_mm"] = np.array([wide if any(e == r[0] for r in given) else part[e] for e in E])
    r = finish.skin(d, curve, [["*", "paint"]], 3, rounds=rounds)
    body = dict(points=r["points"], quads=r["quads"], kind=r["kind"], panel=np.array(r["panel"]), field=r["field"], cell=r["cell"], normal=r["normal"])
    return body, joints, touch


def edge_of(body, panel, near, axis, reach=30.0):
    """Points of the outer edge of a panel close to a place, right half"""
    P = body["points"]
    own = np.array([str(o).split("~")[0].split(".")[0] for o in body["panel"]])
    lip = np.unique(body["quads"][(own == panel) & (body["kind"] == 1)])
    top = np.unique(body["quads"][(own == panel) & (body["kind"] == 0)])
    X = P[np.intersect1d(lip, top)]
    return X[(X[:, 1] > 0) & (np.abs(X[:, axis] - near[axis]) < reach)]


class Edges(unittest.TestCase):
    def test_one_side_keeps_its_edge(self):
        """The roof edge goes on where the door ends: the whole width of the joint lies on the side of the door"""
        m, lines = side_of_car()
        top = 300 + 10 * 60.0
        mid = [600.0, 800.0, top]
        for stays, low, high in (((), 0, 0), ((("DoorT", "Side"),), 8.0, 0.5)):
            body, *_ = finished(m, lines, 8.5, stays) if stays else finished(m, lines)
            door, side = edge_of(body, "Door", mid, 0), edge_of(body, "Side", mid, 0)
            below, above = top - door[:, 2].max(), side[side[:, 2] > top - 1][:, 2].min() - top
            if stays:
                self.assertAlmostEqual(below - 1.2, low, delta=0.6)  # the lip rolls in with its own radius beyond that
                self.assertAlmostEqual(above - 1.8, high, delta=0.6)
            else:
                self.assertLess(abs((below - 1.1) - (above - 1.8)), 0.5)

    def test_round_corner(self):
        """A corner with a radius of its own: the door leaves the point of the corner, the side follows with the gap between them"""
        m, lines = side_of_car()
        corner = np.array([5 * 60.0, 800.0, 300 + 10 * 60.0])
        far = []
        for rounds in ((), ((corner, 30.0),)):
            body, *_ = finished(m, lines, rounds=rounds)
            X = {p: edge_of(body, p, corner, 0, 60) - corner for p in ("Door", "Side", "Fender")}
            d = {p: (v := x[np.linalg.norm(x, axis=1).argmin()], np.linalg.norm(v) * np.sign(v @ X["Door"].mean(0)))[1] for p, x in X.items()}  # into the door +, the side may still lie beyond the drawn corner
            far.append((d["Door"], min(d["Side"], d["Fender"])))
        self.assertGreater(far[1][0], far[0][0] + 4)
        self.assertLess(abs((far[1][0] - far[1][1]) - (far[0][0] - far[0][1])), 1.5)  # and the joint is as wide there as before


class Proud(unittest.TestCase):
    def test_a_lens_stands_out_at_one_edge_and_not_at_the_other(self):
        m, lines = side_of_car()
        flat, _, _ = finished(m, lines)
        body, _, _ = finished(m, lines, proud=dict(Door=dict(DoorT=8.0, DoorB=0.0, DoorF=4.0, DoorR=4.0)))
        y = lambda b, z0, z1, who="Door": np.array([p[1] for p in b["points"][np.unique(b["quads"][(b["kind"] == 0) & (np.array([str(o).split("~")[0].split(".")[0] for o in b["panel"]]) == who)])] if p[1] > 0 and z0 < p[2] < z1])
        P = m["points"]
        low, high = (P[[v for e in lines[n] for v in e], 2].mean() for n in ("DoorB", "DoorT"))
        rise = [np.median(y(body, a, b)) - np.median(y(flat, a, b)) for a, b in ((high - 60, high), (low, low + 60))]
        self.assertGreater(rise[0], 5.0)
        self.assertLess(rise[1], 2.5)
        self.assertAlmostEqual(np.median(y(body, -1e9, 1e9, "Side")), np.median(y(flat, -1e9, 1e9, "Side")), delta=0.05, msg="what it stands in stays")

    def test_nonsense_is_refused(self):
        m, lines = side_of_car()
        for how in (dict(Roof=5), dict(Door=40), dict(Door=dict(Nowhere=3))):
            with self.assertRaises(ValueError):
                finished(m, lines, proud=how)


class Joints(unittest.TestCase):
    def test_every_pair_reads_the_same_both_ways(self):
        for a in anatomy.ROLES:
            for b in anatomy.ROLES:
                x, y = anatomy.joint(a, b), anatomy.joint(b, a)
                self.assertEqual((x["gap_mm"], x["kind"], x["over"], x["lips"]), (y["gap_mm"], y["kind"], y["over"], y["lips"][::-1]), (a, b))
                self.assertAlmostEqual(x["up_mm"], -y["up_mm"] if a != b else x["up_mm"])
                self.assertLessEqual(x["usual"][0], x["gap_mm"], (a, b))
                self.assertLessEqual(x["gap_mm"], x["usual"][1], (a, b))

    def test_roles_from_names_and_from_the_plan(self):
        roles, mute = anatomy.roles_of(["HoodL", "DoorF2", "DoorR1~2", "Xy.3", "Lid"], {"Lid": "gate"})
        self.assertEqual(roles, dict(HoodL="hood", DoorF2="front_door", DoorR1="rear_door", Lid="gate"))
        self.assertEqual(mute, ["Xy"])
        with self.assertRaises(Exception):
            anatomy.roles_of(["A"], {"A": "wheelbarrow"})

    def test_a_door_keeps_its_gap_and_cladding_lies_on(self):
        self.assertEqual(anatomy.joint("front_door", "fender")["kind"], "open")
        j = anatomy.joint("cladding", "side")
        self.assertEqual((j["kind"], j["over"], j["lips"][1]), ("laid", "cladding", 0.0))
        self.assertGreater(anatomy.joint("rear_door", "door_glass")["up_mm"], 2)  # glass lies below its frame
        self.assertLess(anatomy.joint("front_bumper", "fender")["gap_mm"], anatomy.joint("hood", "fender")["gap_mm"])

    def test_one_line_is_one_joint(self):
        """The line passes a door and then a fixed panel. It is a door gap all the way"""
        m, _ = side_of_car()
        row = [(a * 13 + 6, (a + 1) * 13 + 6) for a in range(16)]
        m["owner"] = ["Clad" if q[0] % 13 < 6 else "Door" if 5 <= q[0] // 13 < 12 else "Side" for q in m["quads"]]
        m["on_line"] = {e: {"Low"} for e in row}
        part, _, lips, _, _ = anatomy.shape(m, dict.fromkeys(row, 3.5), dict.fromkeys(row, 99.0), dict(Clad="cladding", Door="front_door", Side="side"), set())
        self.assertEqual(len(set(part.values())), 1)
        self.assertEqual(part[row[0]], anatomy.joint("front_door", "cladding")["gap_mm"])
        self.assertNotIn("under", {r[4] for r in lips})

    def test_what_cannot_be_is_told(self):
        m, lines = side_of_car()
        part = {tuple(sorted(e)): 4.0 for n in ("DoorF", "DoorT", "DoorB") for e in lines[n]}
        codes = [r[0] for r in anatomy.audit(m, ROLE, ["Thing"], part, {}, ("hood", "front_door"))]
        self.assertIn("PARTS_GROWN_TOGETHER", codes)  # no gap behind the door
        self.assertIn("ROLE_UNKNOWN", codes)
        self.assertEqual([r[1] for r in anatomy.audit(m, ROLE, [], part, {}, ("hood", "front_door")) if r[0] == "PART_MISSING"], ["hood"])
        one = anatomy.audit(m, dict(ROLE, Door="side"), [], {tuple(sorted(e)): 4.0 for E in lines.values() for e in E}, {}, ())
        self.assertIn("SPLIT_IN_ONE_PRESSING", [r[0] for r in one])
        wide = anatomy.audit(m, ROLE, [], part, {("fender", "front_door"): dict(usual=(3.0, 5.0), given_mm=9.0, gap_mm=4.0)}, ())
        self.assertIn("GAP_UNUSUAL", [r[0] for r in wide])


class Borders(unittest.TestCase):
    def test_two_parts_get_a_line_between_them(self):
        C = dict(Up=np.array([[0.0, 700, z] for z in range(900, 1001, 10)]), Along=np.array([[x, 700.0, 1000] for x in range(0, 101, 10)]), Far=np.array([[100.0, 700 - k, 1000 - 3 * k] for k in range(0, 40, 4)]))
        panels = dict(Roof=["Along: a > b", "b > c", ["c > d"]], Side=["b > a", "c > b"], Other=["c > d"])
        roles = dict(Roof="roof", Side="side", Other="roof")
        places = dict(a=[0, 700, 1000], b=[100.0, 700, 1000], c=[100.0, 600, 1010], d=[0, 600.0, 1010])
        out, new = anatomy.borders(panels, roles, places, C)
        self.assertEqual(set(new), {"Border_b_c"})  # a-b has its line, c-d lies between two pieces of one roof
        self.assertEqual(out["Roof"], ["Along: a > b", "Border_b_c: b > c", ["c > d"]])
        self.assertEqual(out["Side"], ["b > a", "Border_b_c: c > b"])
        np.testing.assert_allclose(new["Border_b_c"][[0, -1]], [places["b"], places["c"]], atol=1e-9)
        self.assertLess(np.linalg.norm(np.diff(new["Border_b_c"], axis=0), axis=1).max(), 8)

    def test_an_outline_is_split_at_its_corners(self):
        """The corners of the panel around it look somewhere beside the corners of the outline. A split there would leave hooks"""
        side = lambda a, b: np.linspace(a, b, 20)[:-1]
        c = np.array([[0.0, 0, 0], [200, 0, 0], [230, 0, 40], [30, 0, 40]])
        X = np.vstack([side(c[k], c[(k + 1) % 4]) for k in range(4)])
        self.assertEqual(live.at_corners(X, [2, 17, 40, 55]), [0, 19, 38, 57])
        t = np.linspace(0, 2 * np.pi, 80, endpoint=False)
        self.assertEqual(live.at_corners(np.stack([90 * np.cos(t), 0 * t, 90 * np.sin(t)], 1), [3, 22, 41, 60]), [3, 22, 41, 60])  # a round lid has none


class Pressings(unittest.TestCase):
    def test_a_known_height_spreads_calmly(self):
        P, Q = np.stack(np.meshgrid(np.arange(21) * 10.0, np.arange(11) * 10.0, [0.0], indexing="ij"), -1).reshape(-1, 3), []
        Q = np.array([[a * 11 + b, (a + 1) * 11 + b, (a + 1) * 11 + b + 1, a * 11 + b + 1] for a in range(20) for b in range(10)])
        ids = np.r_[np.arange(11), 20 * 11 + np.arange(11)]
        v = iron.spread_out(P, Q, ids, np.r_[np.zeros(11), np.full(11, 2.0)]).reshape(21, 11)
        self.assertLess(np.ptp(v, axis=1).max(), 0.05)
        self.assertTrue((np.diff(v[:, 5]) > -1e-6).all())
        self.assertLess(np.abs(v[[0, -1]] - [[0.0], [2.0]]).max(), 0.02)

    def test_a_pocket_goes_in_as_it_stands(self):
        n = 9
        P = np.stack(np.meshgrid(np.arange(n) * 20.0, 40 + np.arange(n) * 20.0, [0.0], indexing="ij"), -1).reshape(-1, 3)
        Q = np.array([[a * n + b, (a + 1) * n + b, (a + 1) * n + b + 1, a * n + b + 1] for a in range(n - 1) for b in range(n - 1)])
        ring = lambda q: min(q[0] // n, 7 - q[0] // n, q[0] % n, 7 - q[0] % n)
        own = ["Floor" if ring(q) >= 2 else "Wall" if ring(q) == 1 else "Skin" for q in Q]
        g = np.stack([np.stack([Q[:, 0], Q[:, 1]], 1), np.stack([Q[:, 3], Q[:, 2]], 1)], 1)
        go, took = finish.pocketed(P, g, Q, own, {"Floor": dict(deep_mm=15, walls=["Wall"])})
        floor = np.unique(Q[[o == "Floor" for o in own]])
        skin = np.unique(Q[[o == "Skin" for o in own]])
        np.testing.assert_allclose(np.abs(go[floor, 2]), 15, atol=0.05)
        np.testing.assert_allclose(go[skin], 0, atol=0.01)
        self.assertEqual(took.sum(), sum(o != "Skin" for o in own))

    def test_what_lies_beyond_a_gap_does_not_hold_the_wall(self):
        """The place for the plate ends at the tailgate. Along that gap the wall slopes from its outer corner down to the floor"""
        n, m = 13, 9
        P = np.stack(np.meshgrid(np.arange(n) * 20.0, 40 + np.arange(m) * 20.0, [0.0], indexing="ij"), -1).reshape(-1, 3)
        Q = np.array([[a * m + b, (a + 1) * m + b, (a + 1) * m + b + 1, a * m + b + 1] for a in range(n - 1) for b in range(m - 1)])
        own = []
        for q in Q:
            a, b = divmod(int(q[0]), m)
            own.append("Gate" if b < 2 else "Floor" if 4 <= a < 8 and b < 5 else "Wall" if 1 <= a < 11 and b < 7 else "Skin")
        g = np.stack([np.stack([Q[:, 0], Q[:, 1]], 1), np.stack([Q[:, 3], Q[:, 2]], 1)], 1)
        gap, how = {(a * m + 2, (a + 1) * m + 2) for a in range(n - 1)}, {"Floor": dict(deep_mm=15, walls=["Wall"])}
        down = np.abs(finish.pocketed(P, g, Q, own, how, gap)[0][[a * m + 2 for a in range(6)], 2])
        np.testing.assert_allclose(down[[0, 1, 4, 5]], [0, 0, 15, 15], atol=0.05)
        self.assertTrue(3 < down[2] < 7 and 8 < down[3] < 12, down)


class Opening(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body, cls.joints, cls.touch = finished(*side_of_car())
        cls.own = np.array([anatomy.base(p) for p in cls.body["panel"]])

    def test_the_door_has_its_gap(self):
        P, Q, s = self.body["points"], self.body["quads"], self.body["kind"] < 2
        X = {n: P[np.unique(Q[s & (self.own == n)])] for n in ("Door", "Fender")}
        mid = {n: x[(np.abs(x[:, 2] - 650) < 60) & (np.abs(x[:, 1] - 800) < 3) & (x[:, 0] > 200) & (x[:, 0] < 400)] for n, x in X.items()}
        self.assertAlmostEqual(mid["Door"][:, 0].min() - mid["Fender"][:, 0].max(), anatomy.joint("fender", "front_door")["gap_mm"], delta=0.25)

    def test_a_hem_is_folded_back_and_a_pressing_goes_on(self):
        P, Q, k = self.body["points"], self.body["quads"], self.body["kind"]
        at = lambda n, kinds: P[np.unique(Q[(self.own == n) & np.isin(k, kinds)])]
        door, fender = at("Door", (1, 2)), at("Fender", (1,))
        low = door[(door[:, 0] < 420) & (np.abs(door[:, 2] - 650) < 60)]
        self.assertGreater(np.ptp(low[:, 0][low[:, 1] < 797.5]), 1.0)  # behind the thin edge the wall steps back
        self.assertGreater(np.ptp(fender[(fender[:, 0] > 280) & (np.abs(fender[:, 2] - 650) < 60)][:, 1]), 6.0)

    def test_a_door_opens_and_one_without_room_does_not(self):
        r = swing.run(self.body, ROLE, self.touch)["front_door"]
        self.assertGreater(r["least_room_mm"], 1.5)
        self.assertEqual(r["panels"], ["Door"])
        self.assertGreater(r["opens_deg"], 60)
        # the same car with a strip on the side panel that leans over the rear edge of the door
        z, n = np.arange(480, 841, 6.0), len(self.body["points"])
        strip = np.stack([np.stack([np.full_like(z, x), np.full_like(z, 804.0), z], 1) for x in np.arange(708, 735, 6.0)])
        rows, m = strip.shape[:2]
        Q = np.array([[n + a * m + b, n + a * m + b + 1, n + (a + 1) * m + b + 1, n + (a + 1) * m + b] for a in range(rows - 1) for b in range(m - 1)])
        b = self.body
        body = dict(points=np.vstack([b["points"], strip.reshape(-1, 3)]), quads=np.vstack([b["quads"], Q]), kind=np.r_[b["kind"], np.zeros(len(Q), int)], panel=np.r_[b["panel"], np.full(len(Q), "Side")])
        self.assertLess(swing.run(body, ROLE, self.touch)["front_door"]["least_room_mm"], 1.0)

    def test_a_bowed_edge_keeps_its_gap(self):
        """The front edge runs forward by 100 mm in the middle. Its gap is as wide there as at its ends, and the door still opens"""
        body, _, touch = finished(*side_of_car(front=lambda z: 100 * np.sin(np.clip((z - 420) / 480, 0, 1) * np.pi)))
        self.assertGreater(swing.run(body, ROLE, touch)["front_door"]["least_room_mm"], 1.5)

    def test_pieces_side_by_side_overlap(self):
        P = np.array([[0.0, 0, 0], [20, 0, 0], [20, 20, 0], [0, 20, 0], [0, 24, 0], [20, 24, 0], [20, 44, 0], [0, 44, 0]])
        X = inner.spread(P, np.array([[0, 1, 2, 3], [4, 5, 6, 7]]), 5.0)
        self.assertGreater(X[2, 1], X[5, 1])  # there was a slit of 4 mm
        self.assertAlmostEqual(np.abs(X[:, 2]).max(), 0)

    def test_what_belongs_to_a_door_goes_with_it(self):
        roles = dict(Door="front_door", Glass="door_glass", Win="frame", Strip="trim", Side="side", Roof="roof")
        touch = [["Door", "Glass", "seal", 600], ["Glass", "Win", "seal", 900], ["Door", "Win", "fit", 200], ["Roof", "Win", "open", 900], ["Door", "Strip", "laid", 100], ["Side", "Strip", "laid", 700]]
        self.assertEqual(swing.groups(roles, touch)["front_door"], {"Door", "Glass", "Win"})  # this strip sits on the pillar

    def test_the_inside_closes_and_faces_the_right_way(self):
        sets = swing.groups(ROLE, self.touch)
        pieces, missed = inner.build(self.body, ROLE, sets)
        self.assertFalse(missed)
        names = {p["name"] for p in pieces}
        self.assertLessEqual({"front door shut face", "front door frame", "front door inner panel", "front door seal"}, names)
        for p in pieces:
            X, Q = p["mesh"]
            self.assertTrue(np.isfinite(X).all())
            self.assertLess(X[:, 1].max(), 801.0)  # nothing comes out through the skin
            use = defaultdict(int)
            for q in Q.tolist():
                for i in range(4):
                    use[q[i], q[(i + 1) % 4]] += 1
            self.assertLessEqual(max(use.values()), 1, p["name"])  # all squares of a piece run round the same way
        card = next(p["mesh"] for p in pieces if p["name"] == "front door inner panel")
        n = np.cross(card[0][card[1][:, 2]] - card[0][card[1][:, 0]], card[0][card[1][:, 3]] - card[0][card[1][:, 1]])
        self.assertLess(np.median(n[:, 1]), 0)  # the inner panel looks into the car


if __name__ == "__main__":
    unittest.main()
