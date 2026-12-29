"""Wheels that stand where the photos show them, with spokes read off a photo. No Blender, no body"""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

HERE = Path(__file__).resolve().parents[1]
SCRIPTS = next(p for p in (HERE / "scripts", HERE / "blender-car-modeling" / "scripts") if p.exists())
sys.path.insert(0, str(SCRIPTS))

import parts  # noqa: E402


def camera(eye, to, f=1400.0, size=(1200, 800)):
    eye, to = np.array(eye, float) / 1000, np.array(to, float) / 1000
    z = (eye - to) / np.linalg.norm(eye - to)
    x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x)
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = np.stack([x, np.cross(z, x), z], 1), eye
    return dict(matrix_world=M.tolist(), f_px=f, width=size[0], height=size[1])


def click(cam, X):
    M = np.array(cam["matrix_world"])
    p = M[:3, :3].T @ (np.array(X, float) / 1000 - M[:3, 3])
    return [cam["width"] / 2 - cam["f_px"] * p[0] / p[2], cam["height"] / 2 + cam["f_px"] * p[1] / p[2]]


class Wheels(unittest.TestCase):
    def setUp(self):
        self.cap = np.array([-1290.0, 870, 370])
        near = self.cap * [1, -1, 1]  # both photos show the left side, the parts are made on the right
        self.cams = dict(P1=camera([-1200, -6000, 900], [0, 0, 700]), P2=camera([-4500, -4200, 1500], [-900, 0, 600]))
        self.clicks = {v: click(c, near) for v, c in self.cams.items()}
        self.car = SimpleNamespace(cameras=self.cams, told=[])
        self.car.seen = lambda *a: parts.Car.seen(self.car, *a)

    def test_the_cap_in_two_photos_says_where_the_wheel_stands(self):
        X, miss = self.car.seen(self.clicks)
        self.assertLess(np.linalg.norm(X - self.cap), 0.5)
        self.assertLess(miss, 0.5)
        X, _ = self.car.seen(dict(P1=self.clicks["P1"]), 870.0)
        self.assertLess(np.linalg.norm(X - self.cap), 0.5, "one photo does when it is known how far out the cap is")
        with self.assertRaises(ValueError):
            self.car.seen(dict(P1=self.clicks["P1"]))

    def test_a_wheel_drawn_too_low_goes_to_its_place(self):
        """A wheel 40 mm too low looks like a car on stilts, and nobody finds the reason in the body"""
        face = 0.88
        y = 870 - 215 / 2 * face - 13
        arm = dict(r=[0.2, 0.5, 0.985], left=[-0.13, -0.16, -0.36], right=[0.13, 0.15, 0.27], fork=0.7)
        made = {m.name: np.vstack(m.v) for m in parts.wheel(self.car, dict(name="W", centre_mm=[-1290, y, 330], tyre="215/45R18", face=face, hub=self.clicks, arm=arm, turn_deg=90))}
        tyre, spokes = made["W tyre"], made["W spokes"]
        self.assertLess(np.abs((tyre.min(0) + tyre.max(0)) / 2 - [-1290, y, 370]).max(), 1.0)
        self.assertAlmostEqual(self.car.told[0]["moved_mm"], 40, delta=1)
        up = spokes[(np.abs(spokes[:, 0] + 1290) < 110) & (spokes[:, 2] > 370 + 0.9 * 228.6)]  # the spoke that points up, at the rim
        self.assertAlmostEqual(up[:, 0].max() + 1290, 0.36 * 228.6, delta=8)
        self.assertAlmostEqual(-1290 - up[:, 0].min(), 0.27 * 228.6, delta=8)

    def test_clicks_that_mean_different_things_are_refused(self):
        self.clicks["P2"][0] += 60
        with self.assertRaises(ValueError):
            parts.wheel(self.car, dict(name="W", centre_mm=[-1290, 760, 330], tyre="215/45R18", hub=self.clicks))


class Wiper(unittest.TestCase):
    def test_a_line_set_down_on_wide_squares_runs_calm(self):
        """Points 22 mm apart on a bent pane. A wiper on it follows the glass, not the points"""
        u, v = np.meshgrid(np.arange(-300, 301, 22.0), np.arange(-300, 301, 22.0), indexing="ij")
        R = 1800.0
        high = lambda x, y: np.sqrt(R**2 - x**2 - y**2) - R + 900
        car = parts.Car.__new__(parts.Car)
        car.X = np.c_[u.ravel(), v.ravel(), high(u, v).ravel()]
        car.N = (car.X - [0, 0, 900 - R]) / R
        car.tree = parts.cKDTree(car.X)
        t = np.linspace(-1, 1, 24)[:, None]
        L = car.on(t * [150.0, 47.0, 0] + [7.0, 3.0, 890.0])
        self.assertLess(np.abs(L[:, 2] - high(L[:, 0], L[:, 1])).max(), 0.2)
        side = L[:, :2] @ [-0.299, 0.954]
        self.assertLess(np.abs(np.diff(side, 2)).max(), 0.1)
        self.assertLess(np.abs(np.diff(L[:, 2], 2)).max(), 0.25)


if __name__ == "__main__":
    unittest.main()
