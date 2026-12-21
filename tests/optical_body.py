"""Analytic perspective tangencies measured independently of the Blender mesh."""

from pathlib import Path
import json
import numpy as np
import sys

from test_wheels import axial
from rig import make


def surface_pixel(P, n):
    # Tangent plane through the optical center, found as a root of the support function.
    center = np.array([0.0, 0.0, 0.706])
    axes = np.array([2.175, 0.910, 0.5515])
    lo, hi = -10000, 10000
    for _ in range(65):
        d = (lo + hi) * 0.5
        g = n @ P[:2] - d * P[2]
        if g[:3] @ center + g[3] + np.linalg.norm(axes * g[:3]) > 0:
            lo = d
        else:
            hi = d
    X = center + g[:3] * axes * axes / np.linalg.norm(axes * g[:3])
    y = P[:, :3] @ X + P[:, 3]
    return (y[:2] / y[2]).tolist()


def captures():
    case = axial()
    _, truth = make(noise=0.02)
    cameras = {}
    for name, v in case["photos"].items():
        if name in ("Front", "Rear"):
            sign = 1.0 if name == "Front" else -1.0
            R = np.array([[0, -sign, 0], [0, 0, -1.0], [sign, 0, 0]])
            eye = np.array([-5.65 * sign, 0, 0.77])
            f = 2400.0
        elif name == "Over":
            R = np.diag([1.0, -1.0, -1.0])
            eye = np.array([0.2, 0, 11.0])
            f = 2400.0
        else:
            eye = np.asarray(truth[name]["eye"])
            z = np.array([0.0, 0.0, 0.71]) - eye
            z /= np.linalg.norm(z)
            x = np.cross(z, [0, 0, 1.0])
            x /= np.linalg.norm(x)
            R = np.stack([x, np.cross(z, x), z])
            f = truth[name]["f"]
        K = np.array([[f, 0.0, 720], [0.0, f, 480], [0, 0, 1.0]])
        cameras[name] = K @ np.c_[R, -R @ eye]
    case["tracks"] = {k: v for k, v in case["tracks"].items() if v["role"] in ("tie", "check")}
    case["rails"] = []
    case.pop("joints", None)
    return case, cameras


def prepare(master_config, folder):
    case, cameras = captures()
    spec = json.loads(master_config.read_text())
    del spec["probes"]
    spec.update(
        source="Analytic silhouette measurements. Independent synthetic camera fixture.",
        registration=dict(audit="registration/audit.json", project="case.json"),
        contacts=[],
    )
    views = {
        "Front": [0, 5, 180, 175, 268, 269, 270, 271, 272],
        "Over": [90, 270],
        "Rear": [0, 180, 178, 267, 270, 273],
        "AftN": [267, 270, 273],
        "ForeP": [268, 270, 272],
    }
    for k, angles in views.items():
        role = "fit" if k in ("Front", "Over", "ForeP") else "check"
        for deg in angles:
            a = np.radians(deg)
            n = np.array([np.cos(a), np.sin(a)])
            spec["contacts"].append(
                dict(
                    id=k + str(deg),
                    role=role,
                    mode="support",
                    camera=k,
                    evidence="outer_skin",
                    out=n.tolist(),
                    pixel=surface_pixel(cameras[k], n),
                    limit_px=2.5,
                    base_limit_px=6.0,
                )
            )
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "case.json").write_text(json.dumps(case, indent=2))
    (folder / "optical.json").write_text(json.dumps(spec, indent=2))


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
