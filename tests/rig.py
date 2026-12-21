"""Synthetic independent automotive metrology fixture. Dimensions in mm, coordinates in m."""

import numpy as np
import cv2 as cv
from pathlib import Path
import json


def make(out=None, noise=0.18, seed=37, style="sedan"):
    rng = np.random.default_rng(seed)
    w, h = 1440, 960
    c = dict(
        length=4680,
        width=1880,
        height=1420,
        wheelbase=2760,
        front_overhang=980,
        source="Synthetic rig " + style,
        box_policy="body excluding mirrors and aerial",
        front=dict(
            track=1590, tyre=[225, 45, 18], face_offset=94, lip=11, deflection=9, basis="measured"
        ),
        rear=dict(
            track=1608, tyre=[255, 40, 18], face_offset=111, lip=12, deflection=10, basis="measured"
        ),
    )
    if style == "compact":
        c.update(length=3800, width=1710, height=1530, wheelbase=2450, front_overhang=710)
        c["front"].update(track=1470, tyre=[195, 55, 16], face_offset=80)
        c["rear"].update(track=1460, tyre=[195, 55, 16], face_offset=80)
    if style == "van":
        c.update(length=5530, width=2110, height=2110, wheelbase=3430, front_overhang=1090)
        c["front"].update(track=1790, tyre=[235, 65, 17])
        c["rear"].update(track=1770, tyre=[265, 60, 17])
    factor = np.array([c["length"] / 4680, c["width"] / 1880, c["height"] / 1420])
    cfg = dict(
        synthetic=True,
        car=c,
        photos={},
        tracks={},
        rails=[],
        limits=dict(noise_px=0.4, check_px=3.0, worst_px=7.0, max_point_mm=4.0),
    )
    truth = {}
    cameras = {}
    # The camera construction and landmark projections are independent of the solver.
    for i, (label, eye, f) in enumerate(
        [
            ("ForeP", [-5.0, 5.4, 2.45], 1690),
            ("AftP", [4.6, 6.2, 2.8], 1700),
            ("ForeN", [-4.8, -5.9, 3.1], 1660),
            ("AftN", [5.4, -5.6, 2.45], 1730),
        ]
    ):
        side = int(np.sign(eye[1]))
        eye = np.array(eye) * factor[0]
        z = np.array([0.0, 0.0, 0.71 * factor[2]]) - eye
        z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1])
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.stack((x, y, z))
        kk = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
        P = kk @ np.column_stack((R, -R @ eye))
        cameras[label] = P
        truth[label] = dict(eye=eye.tolist(), f=f)

        def px(v):
            p = P @ np.r_[v, 1]
            return (p[:2] / p[2] + rng.normal(0, noise, 2)).tolist()

        view = dict(
            side=side,
            size=[w, h],
            variant=style,
            frame="full",
            steering="straight",
            wheels=[],
            conditions=dict(
                paint=["black", "silver", "blue", "red"][i],
                place=["garage", "road", "studio", "track"][i],
                weather=["dry", "wet", "indoor", "overcast"][i],
                time=["dawn", "noon", "night", "dusk"][i],
            ),
        )
        for j, k in enumerate(("front", "rear")):
            spec = c[k]
            width, ratio, inch = spec["tyre"]
            radius = (12.7 * inch + width * ratio / 100) / 1000
            loc = np.array(
                [
                    (c["front_overhang"] + j * c["wheelbase"] - c["length"] / 2) / 1000,
                    side * spec["track"] / 2000,
                    radius - spec["deflection"] / 1000,
                ]
            )
            hub = loc + [0, side * spec["face_offset"] / 1000, 0]
            rim = (12.7 * inch + spec["lip"]) / 1000
            view["wheels"].append(
                dict(
                    axle=k,
                    hub=px(hub),
                    rim=[
                        px(hub + rim * np.array([np.cos(t), 0, np.sin(t)]))
                        for t in np.arange(12) * np.pi / 6
                    ],
                    tyre=[
                        px(loc + [radius * np.cos(t), side * 0.00044 * width, radius * np.sin(t)])
                        for t in np.linspace(-0.22, 3.3, 8)
                    ],
                )
            )
        cfg["photos"][label] = view

    def obs(p, mirror=False):
        signs = [1, -1] if mirror else [1]
        result = {}
        for k, P in cameras.items():
            for sign in signs:
                t = P @ np.r_[p * [1, sign, 1], 1.0]
                result[k + ("~" if sign < 0 else "")] = (t[:2] / t[2] + rng.normal(0, noise, 2)).tolist()
        return result

    def register(key, p, role, sym=False):
        p = np.array(p) * factor
        truth[key] = p.tolist()
        cfg["tracks"][key] = dict(role=role, observations=obs(p, sym))

    for j, p in enumerate(
        [
            [-2.04, 0.48, 0.62],
            [1.95, -0.6, 0.82],
            [0.4, 0.55, 1.37],
            [-0.9, -0.64, 1.09],
            [-0.24, 0.85, 0.33],
            [1.31, -0.68, 0.53],
        ]
    ):
        register(f"t{j}", p, "tie")
    for j, p in enumerate(
        [
            [-2.14, -0.62, 0.46],
            [2.03, 0.57, 0.69],
            [0.02, 0.46, 1.411],
            [1.2, -0.76, 0.31],
            [-1.32, 0.68, 0.88],
            [0.6, -0.48, 1.21],
        ]
    ):
        register(f"c{j}", p, "check")

    def hood(t):
        return [
            -2.04 + 1.46 * t,
            0.51 + 0.155 * t + 0.024 * np.sin(t * np.pi),
            0.60 + 0.344 * t + 0.053 * np.sin(t * np.pi),
        ]

    def cowl(t):
        return [
            -0.58 - 0.035 * np.sin(t * np.pi / 2),
            0.665 * (1 - t),
            0.944 + 0.052 * np.sin(t * np.pi / 2),
        ]

    def side(t):
        return [-0.58 + 0.94 * t, 0.665 + 0.108 * t, 0.944 + 0.031 * t - 0.017 * np.sin(t * np.pi)]

    curves = {"hood": hood, "cowl": cowl, "belt": side}
    for k, fun in curves.items():
        path = []
        probes = []
        for j, t in enumerate(np.linspace(0, 1, 13)):
            name = k + str(j)
            if k != "hood" and j == 0:
                name = "hood12"
            if name not in cfg["tracks"]:
                register(name, fun(t), "probe" if j % 2 else "rail", True)
            (path if not j % 2 else probes).append(name)
        cfg["rails"].append(
            dict(
                id=k,
                kind="parting" if k != "belt" else "panel",
                mirror=True,
                points=path,
                probes=probes,
                provenance="physical seam" if k != "belt" else "trim edge",
            )
        )
    cfg["joints"] = [
        dict(a="hood:end", b="cowl:start", type="corner"),
        dict(a="hood:end", b="belt:start", type="corner"),
    ]
    if out:
        root = Path(out)
        root.mkdir(exist_ok=True, parents=True)
        for name, P in cameras.items():
            img = np.full(
                (h, w, 3),
                [(39, 38, 36), (192, 190, 180), (159, 104, 36), (35, 27, 197)][
                    list(cameras).index(name)
                ],
                dtype=np.uint8,
            )
            for fun in curves.values():
                for sign in (1, -1):
                    points = np.array([fun(t) for t in np.linspace(0, 1, 200)]) * factor * [1, sign, 1]
                    sv = points @ P[:, :3].T + P[:, 3]
                    xy = np.rint(sv[:, :2] / sv[:, 2:]).astype("int32")
                    cv.polylines(img, [xy], False, (10, 11, 12), 2, cv.LINE_AA)
            for wh in cfg["photos"][name]["wheels"]:
                cv.ellipse(img, cv.fitEllipse(np.float32(wh["rim"])), (74, 81, 85), 2, cv.LINE_AA)
            cv.imwrite(str(root / (name + ".png")), img)
            cfg["photos"][name]["image"] = name + ".png"
        (root / "case.json").write_text(json.dumps(cfg, indent=2))
        (root / "truth.json").write_text(json.dumps(truth, indent=2))
    return cfg, truth


if __name__ == "__main__":
    import sys

    make(sys.argv[1])
