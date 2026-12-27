"""A pillar that lies flat between its two edges gets a line along its crown: ridge.py, without Blender"""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"))
import anatomy  # noqa: E402
import live  # noqa: E402
import ridge  # noqa: E402


def pillar():
    """A strip 80 wide and 800 long between a pane and a window, a roof above it, a trim below"""
    t = np.linspace(0, 1, 161)[:, None]
    seg = lambda a, b: np.array(a, float) + t * (np.array(b, float) - a)
    C = dict(Pane=seg([0, 600, 1000], [800, 600, 1500]), Door=seg([0, 680, 980], [800, 680, 1480]), Sill=seg([0, 500, 1025], [0, 780, 955]))
    spec = dict(nodes=dict(a=[0, 600, 1000], b=[800, 600, 1500], c=[800, 680, 1480], d=[0, 680, 980], e=[0, 500, 1025], f=[0, 780, 955], g=[-60, 500, 1000], h=[-60, 780, 930], r=[1500, 600, 1520], s=[1500, 680, 1500]),
                panels=dict(PillarA=["Pane: a > b", "b > c", "Door: c > d", "Sill: d > a"], Roof=["r > b", "b > c", "c > s", "s > r"], Trim=[["Sill: e > a", "Sill: a > d", "Sill: d > f"], "f > h", "h > g", "g > e"]),
                look=[["Trim", "chrome"], ["PillarA", "gloss"], ["*", "paint"]], anatomy=dict(PillarA="pillar" if "pillar" in anatomy.ROLES else "side", Roof="roof", Trim="trim"), gaps=dict(Pane=dict(edge="PillarA"), Door=dict(edge="PillarA")), folds={}, surface={}, calm={"PillarA": 3.0})  # fmt: skip
    crown = seg([80, 640, 1040 + 12], [720, 640, 1440 + 12])[::8]
    return spec, C, crown


def place(k, spec, C):
    return np.asarray(spec["nodes"][k], float)


class Ridges(unittest.TestCase):
    def laid(self, **how):
        spec, C, crown = pillar()
        spec["ridges"] = dict(Crown=dict(panel="PillarA", points_mm=crown.tolist(), **how))
        told = ridge.laid(spec, C, place, lambda s: anatomy.roles_of(s["panels"], s["anatomy"])[0])
        return spec, C, crown, told[0]

    def test_one_panel_becomes_two_and_the_neighbours_know(self):
        spec, C, crown, told = self.laid()
        self.assertEqual(told["panels"], ["PillarA", "PillarA_Crown"])
        low, high = "Crown_0", "Crown_1"
        for p in told["panels"]:
            steps = ridge._pieces(spec["panels"][p])
            self.assertEqual([x[2] for x in steps], [x[1] for x in steps[1:]] + [steps[0][1]], f"{p} is one closed loop")
            self.assertIn("Crown", [x[0] for x in steps])
        self.assertEqual({x[0] for p in told["panels"] for x in ridge._pieces(spec["panels"][p])}, {"Pane", "Door", "Sill", "Crown", "Border_b_c"})
        self.assertIn(("Sill", "a", low), ridge._pieces(spec["panels"]["Trim"]))
        self.assertIn(("Border_b_c", "b", high), ridge._pieces(spec["panels"]["Roof"]))
        self.assertLess(np.linalg.norm(C["Sill"] - spec["nodes"][low], axis=1).min(), 1.0, "a drawn edge stays where it was drawn")
        border = C["Border_b_c"]
        self.assertGreater(np.interp(640, border[:, 1], border[:, 2]) - 1490, 7, "an edge nobody drew rises with the crown")
        self.assertLess(np.abs(np.diff(border, 2, axis=0)).max(), 0.5)

    def test_the_line_runs_where_the_photos_say(self):
        spec, C, crown, told = self.laid()
        d = np.array([np.linalg.norm(C["Crown"] - p, axis=1).min() for p in crown[2:-2]])
        self.assertLess(d.max(), 4.0)
        np.testing.assert_allclose(C["Crown"][0], spec["nodes"]["Crown_0"])
        self.assertEqual(spec["surface"]["sure"], dict(Crown=2.0))
        self.assertEqual(spec["folds"]["Crown"], dict(radius_mm=40.0))

    def test_the_new_half_is_the_same_part(self):
        spec, C, crown, told = self.laid()
        roles = anatomy.roles_of(spec["panels"], spec["anatomy"])[0]
        self.assertEqual(roles["PillarA"], roles["PillarA_Crown"])
        self.assertEqual(live.material("PillarA_Crown", spec["look"]), "gloss")
        self.assertEqual(spec["calm"]["PillarA_Crown"], 3.0)
        self.assertEqual(spec["gaps"]["Pane"]["edge"], "PillarA_Crown" if "Pane" in str(spec["panels"]["PillarA_Crown"]) else "PillarA")
        self.assertEqual(spec["gaps"]["Door"]["edge"], "PillarA_Crown" if "Door" in str(spec["panels"]["PillarA_Crown"]) else "PillarA")
        self.assertNotEqual(spec["gaps"]["Pane"], spec["gaps"]["Door"])

    def test_nonsense_is_refused(self):
        for how in (dict(panel="Hood", points_mm=[[0, 0, 0]] * 3), dict(panel="PillarA", points_mm=[[0, 0, 0]]), dict(panel="PillarA")):
            spec, C, _ = pillar()
            spec["ridges"] = dict(Crown=how)
            with self.assertRaises(ValueError):
                ridge.laid(spec, C, place, lambda s: {})

    def test_a_corner_is_not_cut_off(self):
        """From the long edge to the short one beside it: that leaves a triangle, and the car would not be built at all"""
        spec, C, _ = pillar()
        t = np.linspace(0, 1, 12)[:, None]
        spec["ridges"] = dict(Crown=dict(panel="PillarA", points_mm=(np.array([300, 602, 1190.0]) + t * [470, 36, 288]).tolist()))
        with self.assertRaisesRegex(ValueError, "cut a corner off PillarA"):
            ridge.laid(spec, C, place, lambda s: {})

    def test_witness_gives_what_runs_along_one_panel(self):
        _, _, crown = pillar()
        one = dict(points_mm=crown.tolist(), on_mm=(crown - [0, 0, 12.0]).tolist(), owner=["PillarA"] * len(crown), photos=["P1", "P2", "P3"], mm=12.0, out=[[0, 0, 1.0]] * len(crown), each_mm=[12.0] * len(crown))
        spec, C, _ = pillar()
        found = ridge.proposed([one, dict(one, photos=["P1", "P2"]), dict(one, mm=3.0), dict(one, owner=["Sky"] * len(crown))], spec["panels"], C)
        self.assertEqual([(n, h["panel"]) for n, h in found.items()], [("CrownPillarA", "PillarA")])
        low = crown[:, 2] - np.array(found["CrownPillarA"]["points_mm"])[:, 2]
        self.assertTrue((3 < low).all() and (low < 7).all(), "where sights cross before a round crown is air")
        wide = {**C, "Door": C["Door"] + [0, 200, 0]}
        self.assertEqual(ridge.proposed([one], spec["panels"], wide), {}, "a wide sheet bends by itself")


    def test_the_next_look_moves_the_ridge(self):
        """Laid 5 mm too high in its lower half, right in the upper one. One reading of another panel says nothing"""
        spec, C, crown, _ = self.laid()
        X = C["Crown"]
        at = X[10:-10:4]
        found = [dict(at=p.tolist(), out=[0, 0, 1.0], mm=-5.0 if p[0] < 400 else 0.0, sure=0.25, panel="PillarA" if k % 2 else "PillarA_Crown") for k, p in enumerate(at)]
        found.append(dict(at=X[60].tolist(), out=[0, 0, 1.0], mm=30.0, sure=0.25, panel="Roof"))
        how = ridge.nearer(spec["ridges"], found, C)["Crown"]
        Y = np.array(how["points_mm"])
        up = Y[:, 2] - np.interp(Y[:, 0], X[:, 0], X[:, 2])
        self.assertLess(abs(np.median(up[(Y[:, 0] > 80) & (Y[:, 0] < 300)]) + 5), 1.2)
        self.assertLess(np.abs(up[Y[:, 0] > 560]).max(), 1.0)
        self.assertEqual(how["panel"], "PillarA")
        ends = [dict(at=p.tolist(), out=[0, 0, 1.0], mm=6.0, sure=0.25, panel="PillarA") for p in np.r_[X[:12:3], X[-12::3]]]
        Y = np.array(ridge.nearer(spec["ridges"], ends, C)["Crown"]["points_mm"])
        up = Y[:, 2] - np.array(spec["ridges"]["Crown"]["points_mm"])[:, 2]
        self.assertGreater(up[0], 3)
        self.assertLess(np.ptp(up), 2.0, "no hump between the two ends")
        u = np.linspace(0, 1500, 60)
        for t, most in ((np.arange(0.0, 460, 15), 3.3), (np.r_[np.arange(0.0, 460, 15), np.arange(1240.0, 1500, 15)], 3.3)):  # read at one end, and at both
            m = ridge.swell(u, t, np.full(len(t), 3.0), np.ones(len(t)))
            self.assertTrue((m[u < 300] > 2.3).all() and m.max() < most)
            self.assertLess(np.abs(np.diff(m)).max() / (u[1] - u[0]) * 100, 0.6, "a move of 3 mm that stops within 100 mm is a hump in the roof")
        self.assertLess(abs(ridge.swell(u, np.arange(0.0, 460, 15), np.full(31, 3.0), np.ones(31))[u > 1100]).max(), 1.0, "nobody has looked there")
        inside = {"Crown": X - [0, 0, 8.0]}  # on the metal the crown is rounded and lies inside of its drawing. Where nothing is asked for the drawing stays
        still = [dict(f, at=(np.array(f["at"]) - [0, 0, 8.0]).tolist(), mm=0.0) for f in found[:-1]]
        np.testing.assert_allclose(np.array(ridge.nearer(spec["ridges"], still, inside)["Crown"]["points_mm"]), np.array(spec["ridges"]["Crown"]["points_mm"]), atol=0.1)
        self.assertIs(ridge.nearer(spec["ridges"], found[-1:], C)["Crown"], spec["ridges"]["Crown"])


if __name__ == "__main__":
    unittest.main()
