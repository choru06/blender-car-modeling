"""A bowed door mirrors the horizon. The lines around it do not say how it bows, the horizon in its paint does"""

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

import mirror  # noqa: E402
import sheets  # noqa: E402
from test_witness import SIZE, camera  # noqa: E402

ROUND = 1500.0  # mm, how the real door bows
CAM = camera(300, 1400, 4000, aim=(0, 600), f=4000.0)


def bowed(z):
    return 800 - (z - 600) ** 2 / (2 * ROUND)


def seen(cam):
    """Height over the horizon of what every pixel mirrors, nan beside the door"""
    M = np.array(cam["matrix_world"])
    x, y = np.meshgrid(np.arange(SIZE[0]), np.arange(SIZE[1]))
    d = np.stack([(x - SIZE[0] / 2) / cam["f_px"], -(y - SIZE[1] / 2) / cam["f_px"], -np.ones(x.shape)], -1) @ M[:3, :3].T
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    eye = M[:3, 3] * 1000
    t = (800 - eye[1]) / d[..., 1]
    for _ in range(20):
        t = (bowed(eye[2] + t * d[..., 2]) - eye[1]) / d[..., 1]
    X = eye + t[..., None] * d
    n = np.stack([0 * t, 0 * t + 1, (X[..., 2] - 600) / ROUND], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    up = mirror.lifted(d.reshape(-1, 3), n.reshape(-1, 3))[0].reshape(t.shape)
    return np.where((np.abs(X[..., 0]) < 500) & (np.abs(X[..., 2] - 600) < 300), np.degrees(np.arcsin(up)), np.nan)


def door(n=11):
    """A flat net, as nobody knows better yet"""
    x, z = np.meshgrid(np.linspace(-500, 500, n), np.linspace(300, 900, n))
    P = np.c_[x.ravel(), np.full(n * n, 800.0), z.ravel()]
    i = np.arange(n * n).reshape(n, n)
    q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    return P, q, i


class Mirror(unittest.TestCase):
    def test_how_the_ray_follows_the_metal(self):
        rng = np.random.default_rng(3)
        d, n = (v / np.linalg.norm(v, axis=1)[:, None] for v in rng.normal(size=(2, 20, 3)))
        z, J = mirror.lifted(d, n)
        for k in range(3):
            e = np.eye(3)[k] * 1e-6
            np.testing.assert_allclose((mirror.lifted(d, n + e)[0] - z) / 1e-6, J[:, k], atol=1e-4)

    def test_the_horizon_is_found_in_the_paint(self):
        up = seen(CAM)
        im = np.where(np.isnan(up), 90, np.where(up > 0, 170, 45)).astype(np.uint8)
        im = cv.GaussianBlur(im, (0, 0), 0.8)
        P, q, i = door(41)
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            (t / "body").mkdir(), (t / "out").mkdir()
            np.savez(t / "body" / "finished.npz", points=P, quads=q, panel=np.full(len(q), "Door"), point_normal=np.tile([0.0, 1, 0], (len(P), 1)))
            (t / "body" / "lines.json").write_text(json.dumps({"Top": P[i[-1]].tolist(), "Low": P[i[0]].tolist()}))
            cv.imwrite(str(t / "P1.png"), np.repeat(im[..., None], 3, 2))
            (t / "m.json").write_text(json.dumps({"body": "body", "cameras": "c.json", "images": {"P1": "P1.png"}, "faces": {"door": ["Door"]}}))
            (t / "c.json").write_text(json.dumps({"cameras": {"P1": CAM}}))
            r = mirror.run(t / "m.json", t / "out")
            self.assertTrue((t / "out" / "mirrors.jpg").exists())
        self.assertGreaterEqual(len(r["curves"]), 1)
        best = r["curves"][0]
        self.assertIn("skyline", best["may_be"])
        self.assertGreater(best["long_mm"], 700)
        for x, y in best["px"]:
            column = up[:, int(round(x))]
            true = np.flatnonzero(np.diff(np.sign(np.nan_to_num(column, nan=1.0))) < 0)
            self.assertLess(np.abs(true - y).min(), 2.0)

    def sheet(self, spec):
        P, q, i = door()
        top, low, ends = i[-1], i[0], (i[:, 0], i[:, -1])
        for v in (*top, *low):
            P[v, 1] = bowed(900.0)
        on = {"Top": top.tolist(), "Low": low.tolist(), "Fore": ends[0].tolist(), "Aft": ends[1].tolist()}
        W = {int(v): np.diag([1.0, 1 / 1.0**2 if v in {*top, *low} else 1 / 40.0**2, 1.0]) for n in on.values() for v in n}
        made = sheets.Sheets(P, q, np.full(len(q), "Door"), on, W, {}, set(), (), spec)
        made.along([], np.ones(len(P)), {})
        made.fit()
        for _ in range(6):
            if not made.finer():
                break
            made.fit()
        return made

    def test_the_horizon_says_how_the_door_bows(self):
        up = seen(CAM)
        px = [[x, int(np.flatnonzero(np.diff(np.sign(np.nan_to_num(up[:, x], nan=1.0))) < 0)[0])] for x in range(400, 800, 80) if np.isfinite(up[:, x]).any()]
        ask = lambda **r: mirror.asked({"horizon": dict(photo="P1", panels=["Door"], px=px, sure_deg=0.3, **r)}, {"P1": CAM})
        made = self.sheet({"mirror": ask()})
        asked, got = made.mirrors_say()["horizon"]
        self.assertEqual(asked, 0)
        self.assertLess(max(abs(g) for g in got), 0.8)
        n = made.made["Door"].slope(np.array([[0.0, 795, 749]]))[0]
        self.assertLess(abs(np.degrees(np.arctan2(abs(n[2]), abs(n[1]))) - np.degrees(0.0995)), 0.6)  # as the real one leans there. Nothing else says so
        n = self.sheet({}).made["Door"].slope(np.array([[0.0, 795, 749]]))[0]
        self.assertGreater(abs(np.degrees(np.arctan2(abs(n[2]), abs(n[1]))) - np.degrees(0.0995)), 1.0)  # its edges alone get it wrong
        rows = [r for v in made.mirrors.values() for r in v]
        self.assertLess(max(abs(r["at"][2] - (600 + 0.0995 * ROUND)) for r in rows), 40)

    def test_a_bound_that_is_met_says_nothing(self):
        up = seen(CAM)
        px = [[500, int(np.flatnonzero(up[:, 500] < -8)[0])], [700, int(np.flatnonzero(up[:, 700] < -8)[0])]]
        free = self.sheet({})
        bound = self.sheet({"mirror": mirror.asked({"road": dict(photo="P1", panels=["Door"], px=px, up_deg=20, side="under")}, {"P1": CAM})})
        np.testing.assert_allclose(free.c, bound.c, atol=1e-3)

    def test_what_is_wrong_is_said(self):
        for r in (dict(photo="P9", panels=["Door"], px=[[1, 2]]), dict(photo="P1", panels=["Door"], px=[[1, 2]], side="beside"), dict(photo="P1", panels=["Door"], px=[[1, 2]], up_deg=None, side="over"), dict(photo="P1", px=[[1, 2]])):
            with self.assertRaises(ValueError):
                mirror.asked({"a": r}, {"P1": CAM})


if __name__ == "__main__":
    unittest.main()
