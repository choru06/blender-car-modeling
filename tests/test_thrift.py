"""Many squares where the metal bends, few where it is plain, and a net without holes all the same"""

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

import finish  # noqa: E402
import sight  # noqa: E402
import thrift  # noqa: E402
from test_finish import plan, sheet  # noqa: E402


def body(z, folder):
    """Two panels with a gap at x = 160, finished and saved as live.py does it"""
    P, Q, i = sheet(z=z)
    cut = [(i(4, b), i(4, b + 1)) for b in range(6)]
    X = P[[i(4, b) for b in range(7)]]
    line = np.stack([np.interp(np.linspace(0, 6, 80), range(7), c) for c in X.T], 1)
    d = plan(P, Q, ["Front" if q[0] < i(4, 0) else "Rear" for q in Q], part=cut, lines={"Shut": (cut, line)})
    r = finish.skin(d, {"Shut": line}, [["*", "paint"]], 3)
    finish.save(folder / "finished.npz", r, [["*", "paint"]])
    with np.load(folder / "finished.npz") as f:
        return {k: f[k] for k in f.files}


def edges(q):
    E = np.sort(np.concatenate([q[:, [k, (k + 1) % 4]] for k in range(4)]), axis=1)
    return np.unique(E, axis=0, return_counts=True)


class Thrift(unittest.TestCase):
    def setUp(self):
        self.at = tempfile.TemporaryDirectory()
        self.folder = Path(self.at.name)

    def tearDown(self):
        self.at.cleanup()

    def test_a_flat_sheet_keeps_its_cage_only(self):
        z = body(lambda x, y: 0 * x, self.folder)
        light, told = thrift.light(z)
        k = light["kind"] == 0
        far = np.abs(light["points"][light["quads"][k]].mean(1)[:, 0] - 160) > 45  # beside the gap the metal rolls over
        self.assertLess(np.bincount(light["field"][k][far]).max(), 5)
        self.assertLess(told["light"], told["finished"] / 6)

    def test_squares_go_where_it_bends(self):
        """The front bends along x like a wing, the rear is plain"""
        wing = lambda x, y: np.where(x < 160, -60 * (1 - np.cos((160 - np.minimum(x, 160)) / 160 * 1.4)), 0.0)
        light, _ = thrift.light(body(wing, self.folder))
        k = light["kind"] == 0
        x, y = np.abs(light["points"][light["quads"][k]].mean(1)[:, :2]).T
        inside = lambda a, b: ((x > a) & (x < b) & (y > 82) & (y < 238)).sum()  # away from the edges, which are rolled over
        self.assertGreaterEqual(inside(41, 119), 2 * inside(201, 279))

    def test_no_holes_and_both_sides_of_a_gap_alike(self):
        wing = lambda x, y: -((x - 160) ** 2) / 900 - (y - 40) ** 2 / 1500
        z = body(wing, self.folder)
        light, _ = thrift.light(z)
        whole, count = edges(light["quads"])
        self.assertLessEqual(count.max(), 2)
        rim = lambda q, P: np.linalg.norm(np.diff(P[edges(q)[0][edges(q)[1] == 1]], axis=1)[:, 0], axis=1).sum()
        self.assertAlmostEqual(rim(light["quads"], light["points"]), rim(z["quads"], z["points"]), delta=0.01 * rim(z["quads"], z["points"]))  # as much open edge as before
        E, P = whole[count == 2], light["points"]
        top = {p: np.unique(np.round(P[np.unique(light["quads"][(np.array([str(o) for o in light["panel"]]) == p) & (light["kind"] == 0)])], 3), axis=0) for p in ("Front", "Rear")}
        beside = {p: np.sort(X[(np.abs(X[:, 0] - 160) < 4) & (X[:, 1] > 0)][:, 1]) for p, X in top.items()}
        self.assertEqual(len(beside["Front"]), len(beside["Rear"]))
        np.testing.assert_allclose(beside["Front"], beside["Rear"], atol=1.0)
        self.assertGreater(len(E), 10)

    def test_no_point_moves_and_the_metal_stays(self):
        wing = lambda x, y: -((x - 160) ** 2) / 900 - (y - 40) ** 2 / 1500
        z = body(wing, self.folder)
        told = thrift.write(self.folder)
        with np.load(self.folder / "light.npz") as f:
            light = {k: f[k] for k in f.files}
        old = {tuple(p) for p in np.round(z["points"], 6).tolist()}
        self.assertTrue(all(tuple(p) in old for p in np.round(light["points"], 6).tolist()))
        self.assertLess(told["leaves_mm"][1], 2 * thrift.LEVELS[0][0])
        self.assertGreater(told["light"], told["rougher"][0])
        self.assertGreaterEqual(told["rougher"][0], told["rougher"][1])
        for n in (1, 0):  # a rougher model leaves out more of the same rows, never others
            self.assertTrue(((light[f"rows{n}"] & light[f"rows{n}"][:]) == light[f"rows{n}"]).all())
        self.assertTrue(((light["rows0"] & light["rows1"]) == light["rows0"]).all())
        sight.net(light, self.folder / "net.jpg", size=(300, 200))
        self.assertIsNotNone(cv.imread(str(self.folder / "net.jpg")))

    def test_what_was_cut_is_left_alone(self):
        z = body(lambda x, y: 0 * x, self.folder)
        z = {k: (v[5:] if len(v) == len(z["quads"]) else v) for k, v in z.items()}
        self.assertIsNone(thrift.light(z))

    def test_small_squares_stay_where_a_part_is_let_in(self):
        """A dish in the middle of a plain door: every small square round it is there, none far away, and the net has no more open edges than before"""
        z = body(lambda x, y: 0 * x, self.folder)
        few = thrift.light(z)[0]
        P = z["points"][z["quads"][z["kind"] == 0]].mean(1)
        c = np.median(P[P[:, 0] < 100], axis=0)
        c = P[np.linalg.norm(P - c, axis=1).argmin()]
        flat = np.ptp(z["points"], axis=0).argmin()
        u, v = (np.eye(3)[k] for k in range(3) if k != flat)
        k = np.linspace(0, 2 * np.pi, 24, endpoint=False)[:, None]
        dish = np.vstack([c + 15 * np.cos(k) * u + 9 * np.sin(k) * v, c]), [[24, j, (j + 1) % 24] for j in range(24)]
        fields = thrift.beside(z, [dish])
        self.assertTrue(0 < len(fields) < 0.5 * len(np.unique(z["field"])))
        got, told = thrift.light(z, whole=fields)
        C, D = got["points"][got["quads"]].mean(1), z["points"][z["quads"]].mean(1)
        near = lambda X: int((np.linalg.norm(X - c, axis=1) < 20).sum())
        self.assertEqual(near(C), near(D))
        self.assertLess(told["light"], 0.75 * len(z["quads"]))
        rim = lambda q: sum(np.linalg.norm(q["points"][a] - q["points"][b]) for (a, b), n in zip(*edges(q["quads"])) if n == 1)
        self.assertAlmostEqual(rim(got), rim(few), delta=0.5)
        self.assertEqual(edges(got["quads"])[1].max(), 2)


if __name__ == "__main__":
    unittest.main()
