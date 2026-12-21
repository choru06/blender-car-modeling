"""Independent synthetic optical test. All surfaces and controls exist in 3D first."""

from pathlib import Path
import sys, json
import cv2 as cv
import numpy as np
from scipy.interpolate import BSpline
from rig import make


def experiment(mode="gap", dest=None):
    case, truth = make(noise=0.03)
    case["tracks"] = {k: v for k, v in case["tracks"].items() if v["role"] in ("tie", "check")}
    case["rails"] = []
    case.pop("joints", None)
    gt = np.array(
        [
            [-426, 854, 279],
            [-454, 868, 410],
            [-464, 886, 531],
            [-475, 895, 651],
            [-482, 881, 793],
            [-438, 849, 928],
            [-349, 807, 1038],
        ],
        float,
    )
    prior = gt.copy()
    prior[1:-1, 0] += [7, 13, 15, 11, 6]
    prior[1:-1, 1] += [-5, -9, -10, -7, -4]
    request = dict(
        id="Door",
        kind="parting",
        source="Analytic visible gap between two prescribed banks",
        evidence="physical",
        mirror=True,
        cage_mm=prior.tolist(),
        search_mm=25,
        fit={"ForeP": [0, 1], "AftP": [0, 1], "ForeN~": [0, 1]},
        hold={"AftN~": [0, 1], "AftN": [0, 1]},
    )
    ctrl = np.vstack([2 * gt[0] - gt[1], gt, 2 * gt[-1] - gt[-2]])
    xyz = BSpline(np.arange(len(ctrl) + 4) - 3, ctrl, 3)(np.linspace(0, len(gt) - 1, 400)) * 0.001
    projections = {}
    frames = {}
    for i, (k, raw) in enumerate(case["photos"].items()):
        w, h = raw["size"]
        eye = np.asarray(truth[k]["eye"])
        z = np.array([0.0, 0.0, 0.71]) - eye
        z /= np.linalg.norm(z)
        x = np.cross(z, [0.0, 0.0, 1.0])
        x /= np.linalg.norm(x)
        R = np.array([x, np.cross(z, x), z])
        f = truth[k]["f"]
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
        P = K @ np.c_[R, -R @ eye]
        image = np.full((h, w), [109, 204, 155, 178][i], np.float32)
        for side in [1, -1] if k == "AftN" else [raw["side"]]:
            name = k + ("~" if side == -1 else "")
            projections[name] = P @ np.diag([1, side, 1, 1])
            proj = xyz @ projections[name][:, :3].T + projections[name][:, 3]
            xy = proj[:, :2] / proj[:, 2:] - 0.5
            # Simulate a subpixel-width gap after antialiasing. No 2D paths are returned.
            lo, hi = np.floor(xy.min(0) - 35).astype(int), np.ceil(xy.max(0) + 35).astype(int)
            yy, xx = np.mgrid[lo[1] : hi[1], lo[0] : hi[0]]
            line = xx - np.interp(yy, xy[::-1, 1], xy[::-1, 0])
            profile = image[yy, xx]
            if mode not in ("glare", "empty", "dark", "twin") and (mode != "missing" or i != 2):
                d = 5 if mode == "bad_hold" and i == 3 else 0
                profile *= 1.0 - 0.77 * np.exp(-0.5 * ((line - d) / 0.84) ** 2)
            drift = [-5, 3.8, 5, -2.9][i] + 0.065 * (yy - yy.mean())
            if mode in ("gap", "glare", "bad_hold"):
                profile += 51 * np.exp(-0.5 * ((line - drift) / 1.2) ** 2)
            if mode == "dark":
                profile *= 1 - 0.72 * np.exp(-0.5 * ((line - drift) / 1.1) ** 2)
            if mode == "twin":
                for sign in [-1, 1]:
                    X = xyz + [0.015 * sign, 0, 0]
                    q = X @ projections[name][:, :3].T + projections[name][:, 3]
                    u = q[:, :2] / q[:, 2:] - 0.5
                    off = xx - np.interp(yy, u[::-1, 1], u[::-1, 0])
                    profile *= 1 - 0.70 * np.exp(-0.5 * (off / 0.72) ** 2)
            image[yy, xx] = profile
        frames[k] = np.uint8(np.clip(image, 0, 255))
        if dest:
            raw["image"] = k + ".png"
            cv.imwrite(str(dest / raw["image"]), frames[k])
    if dest:
        (dest / "case.json").write_text(json.dumps(case, indent=2))
        (dest / "request.json").write_text(json.dumps(dict(paths=[request]), indent=2))
    return request, projections, frames, gt


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.mkdir(parents=True, exist_ok=False)
    experiment(dest=dest)
