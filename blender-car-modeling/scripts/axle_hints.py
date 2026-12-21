"""Rank paired near-wheel search seeds. Never promotes a circle to a measured hub or a body line."""

import cv2 as cv
import numpy as np
from rim_samples import _ellipse, _axes


def rings(gray):
    h, w = gray.shape
    minimum = max(12, min(w, h) * 0.02)
    maximum = min(w * 0.22, h * 0.31)
    found = []
    smooth = cv.GaussianBlur(gray, (5, 5), 0.9)
    for low, high in [(11, 35), (4, 16), (39, 100)]:
        edges = cv.Canny(smooth, low, high, L2gradient=True)
        for pts in cv.findContours(edges, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)[0]:
            if len(pts) < minimum * 1.5:
                continue
            _, y, bw, bh = cv.boundingRect(pts)
            if y + bh < h * 0.27 or max(bw, bh) < minimum or max(bw, bh) > maximum * 2.3:
                continue
            e = _ellipse(pts)
            if e is None:
                continue
            u, v, a, b, t = e
            if not (
                minimum <= b <= maximum
                and 0.22 * b <= a <= b
                and len(pts) >= b * 1.2
                and a * 0.85 < u < w - a * 0.85
                and h * 0.2 < v < h - 0.75 * b
            ):
                continue
            if min(abs(t), abs(t - 180)) > 49 and a / b < 0.8:
                continue
            rad = np.radians(t)
            q = (pts[:, 0] - [u, v]) @ np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]])
            residual = abs(np.linalg.norm(q / [a, b], axis=1) - 1.0)
            if np.median(residual) > 0.07 or np.mean(residual > 0.17) > 0.28:
                continue
            found.append((len(pts) / b, e))
    keep = []
    for _, e in sorted(found, key=lambda pair: -pair[0]):
        if len(keep) >= 90:
            break
        if not any(np.max(abs(e[:4] - p[:4])) < max(1.25, e[3] * 0.04) for p in keep):
            keep.append(e)
    return keep


def grade(gray, seeds):
    if not seeds:
        return []
    out = []
    for e in seeds:
        for scale in (1.0, 0.73, 1.09):
            box = e.copy()
            box[2:4] *= scale
            if box[3] < 10:
                continue
            edge, normal = _axes(box, 72)
            # Compare an annulus with its immediate outside and look for a dark shoulder.
            distance = np.array([-0.11, -0.05, -0.022, 0, 0.022, 0.05, 0.11]) * box[3]
            points = edge[:, None] + normal[:, None] * distance[None, :, None]
            pix = cv.remap(
                gray, points.astype("f"), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
            ).astype(float)
            slopes = np.diff(pix, axis=1)
            strength = np.max(np.abs(slopes[:, 1:-1]), axis=1)
            coherence = np.mean(strength >= 7)
            if coherence < 0.26:
                continue
            boundary = np.mean(
                np.maximum(0, np.minimum(1, (pix[:, :2].mean(axis=1) - pix[:, -2:].mean(axis=1)) / 28))
            )
            dark = np.mean(pix[:, -1] < 96)
            inner = np.mean(np.maximum(0, np.minimum(1, (strength - 4) / 18)))
            score = 0.4 * coherence + 0.22 * boundary + 0.23 * dark + 0.15 * inner
            if score >= 0.35:
                out.append((score, box))
    return sorted(out, key=lambda r: -r[0])[:80]


def suggest(im, region=None):
    h, w = im.shape[:2]
    l, t, r, b = region["xyxy"] if region else [0, 0, w, h]
    gray = cv.cvtColor(im[t:b, l:r], cv.COLOR_BGR2GRAY)
    scale = min(1.0, 1600 / max(gray.shape))
    if scale < 1:
        gray = cv.resize(gray, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    rows = grade(gray, rings(gray))
    pairs = []
    for i, (qa, a) in enumerate(rows):
        for qb, b in rows[:i]:
            d = np.linalg.norm(a[:2] - b[:2])
            distance = d / np.sqrt(a[3] * b[3])
            if not (
                2.6 < distance < 16
                and 0.50 < a[3] / b[3] < 2
                and abs(a[1] - b[1]) < 0.655 * d
                and d > gray.shape[1] * 0.12
            ):
                continue
            aspect = 0.5 * (a[2] / a[3] + b[2] / b[3])
            if abs(a[2] / a[3] - b[2] / b[3]) > 0.38:
                continue
            expected = 11.0 * aspect
            vector = (a[:2] - b[:2]) / d
            alignment = np.mean(
                [
                    abs(vector @ np.array([np.cos(np.radians(e[4])), np.sin(np.radians(e[4]))]))
                    if e[2] / e[3] < 0.83
                    else 1.0
                    for e in (a, b)
                ]
            )
            if alignment < 0.57:
                continue
            score = (
                (qa + qb) * 0.5 - 0.11 * min(abs(distance - expected) / 4.0, 1.0) - 0.11 * (1 - alignment)
            )
            if score < 0.45:
                continue
            x, y = sorted([a, b], key=lambda e: e[0])
            pairs.append((score, x, y))
    out = []
    for score, x, y in sorted(pairs, key=lambda row: -row[0]):
        hints = [
            np.round(np.r_[(e[:2] + 0.5) / scale + [l, t], e[3] / scale], 2).tolist() for e in (x, y)
        ]
        if any(
            all(
                np.linalg.norm(np.subtract(p[:2], q[:2])) < 0.3 * p[2]
                for p, q in zip(hints, old["hints"])
            )
            for old in out
        ):
            continue
        out.append(dict(hints=hints, rank=round(float(score), 3)))
        if len(out) >= 3:
            break
    return out


def panels(im, tag, pairs):
    """Small diagnostic crops. The marked radius may be a tire, lip, shadow or inner ring."""
    tiles = []
    for index, p in enumerate(pairs[:2], 1):
        for which, (x, y, r) in enumerate(p["hints"]):
            q = min(3.0, 53.0 / r)
            M = np.array([[q, 0, 92.0 - q * x], [0, q, 92.0 - q * y]])
            tile = cv.warpAffine(im, M, (184, 184), borderValue=(31, 32, 38))
            cv.drawMarker(tile, (92, 92), (172, 253, 98), cv.MARKER_CROSS, 11, 1, cv.LINE_AA)
            for u in [0, 90, 180, 270]:
                cv.ellipse(
                    tile, (92, 92), (round(q * r), round(q * r)), u, 0, 17, (86, 231, 253), 1, cv.LINE_AA
                )
            tile = cv.copyMakeBorder(tile, 0, 24, 0, 0, cv.BORDER_CONSTANT, value=(37, 42, 46))
            cv.putText(
                tile,
                f"{tag}  {index}{'LR'[which]}  r{round(r)}?",
                (7, 201),
                0,
                0.47,
                (231, 232, 234),
                1,
                cv.LINE_AA,
            )
            tiles.append(tile)
    return tiles


def select(photo, car):
    """Use a reviewed pair for a provisional solve only. Axle order and ring identity are explicit."""
    from quality import check

    pick = photo["axle_pick"]
    choice = pick["pair"]
    check(
        type(choice) is int and 1 <= choice <= len(photo["axle_candidates"]),
        "Choose an available axle candidate pair starting at 1",
    )
    check(pick["front"] in ("left", "right"), "Identify the front wheel in the image")
    check(
        not photo.get("wheels") and not photo.get("wheel_seeds"),
        "Supply measured wheel seeds or a reviewed candidate pair",
    )
    options = photo["axle_candidates"][choice - 1]["hints"]
    check(len(options) == 2, "Incomplete axle hints")
    seeds = {}
    for key, (x, y, r) in zip(("front", "rear"), options if pick["front"] == "left" else options[::-1]):
        wheel = car[key]
        name = pick["edge"] if isinstance(pick["edge"], str) else pick["edge"][key]
        check(name in ("tyre", "lip"), "Identify the visible ring per axle")
        if name == "tyre":
            width, aspect, inch = wheel["tyre"]
            r = r * (12.7 * inch + wheel["lip"]) / (12.7 * inch + width * aspect / 100.0)
        seeds[key] = dict(hint=[x, y, r], polarity=0)
    photo["wheel_seeds"] = seeds


def estimate(raw, car, correct):
    """Bounded two-axle initialization for a draft. Observations are center and size hints only."""
    import lens
    from quality import check
    from scipy.optimize import least_squares

    check(raw.get("steering") == "straight", "A rough pair requires identified straight steering")
    w, h = raw["size"]
    f = raw.get("f_px", 1.65 * w)
    view = dict(
        side=raw["side"],
        width=w,
        height=h,
        principal=np.array(raw.get("principal", [w * 0.5, h * 0.5]), float),
        near=[],
    )
    if "f_px" in raw:
        view["fixed_f"] = f
    body = lens.corners(car)
    for axle in ("front", "rear"):
        x, y, r = raw["wheel_seeds"][axle]["hint"]
        data = lens.wheel_frame(car, dict(axle=axle), view["side"])
        data.update(hub_px=np.array(correct([x, y])), radius=r, ring=lens.ring(data, "rim", 32))
        view["near"].append(data)
    a, b = view["near"]
    sizes = [r["radius"] / r["rim"][1] for r in view["near"]]
    distance = np.linalg.norm(a["hub_px"] - b["hub_px"])
    cosine = distance / (car["wheelbase"] * 0.001 * np.sqrt(np.prod(sizes)))
    check(
        0.14 < cosine < 1.28 and (a["hub_px"][0] - b["hub_px"][0]) * view["side"] > 0,
        "Axle order, near side or wheel scale inconsistent",
    )
    tilt = np.degrees(np.arccos(np.clip(cosine, 0.16, 0.998)))
    angle = tilt * (1 if sizes[0] >= sizes[1] else -1)
    if raw["axle_pick"].get("facing") in ("front", "rear"):
        angle = tilt * (1 if raw["axle_pick"]["facing"] == "front" else -1)
    init = lens.start_pose(car, view, f, angle)

    def residual(x):
        q = lens.full(x, view)
        M = lens.matrix(q, view)
        d = body @ M[2, :3] + M[2, 3]
        error = []
        for entry in view["near"]:
            # Radius along the projected major diameter and visible center. A cap is uncertain.
            radius = entry["radius"]
            error.extend((lens.pixel(M, entry["hub"]) - entry["hub_px"]) / max(2.0, radius * 0.075))
            ring = lens.pixel(M, entry["ring"])
            est = np.linalg.norm(ring[:16] - ring[16:], axis=1).max() * 0.5
            error.append((est - radius) / max(1.5, radius * 0.065))
        if "fixed_f" not in view:
            error.append((q[6] - init[6]) / 0.78)
        error.extend((q[:3] - init[:3]) / 0.32)
        if raw.get("body_xyxy"):
            xy = lens.pixel(M, body)
            rect = np.r_[xy.min(0), xy.max(0)]
            error.extend(np.maximum(0, (rect - raw["body_xyxy"]) * [1, 1, -1, -1]) / max(3.0, w * 0.01))
        return np.r_[error, 1000.0 * np.minimum(0, d - 0.1)]

    res = least_squares(
        residual,
        lens.free(init, view),
        bounds=lens.bounds(view),
        max_nfev=55,
        x_scale="jac",
        loss="soft_l1",
    )
    camera = lens.camera(lens.full(res.x, view), view)
    eye = np.asarray(camera["matrix_world"])[:3, 3]
    check(
        res.success
        and max(abs(res.fun[:6])) < 3
        and eye[1] * view["side"] > 0
        and eye[2] > 0.01
        and min(res.fun[-8:]) >= -0.001,
        "Unsupported axle initialization. Use another shot or measured rims.",
    )
    return dict(
        camera,
        status="REVIEW",
        estimate_only=True,
        axle_hypothesis=True,
        basis="Nominal wheel proportions. Never use as calibration.",
        unknown_focal="fixed_f" not in view,
        axle_observations=[[float(v) for v in (*e["hub_px"], e["radius"])] for e in view["near"]],
    )


def align(photos, cameras, tracks, car):
    """Quick bundle limited to provisional axle views and shared ties. Held points never enter."""
    import lens
    from joint_fit import bundle
    from photo_data import base, fold
    from quality import intersect

    views, initial = {}, {}
    for name, cam in cameras.items():
        if not cam.get("axle_hypothesis"):
            continue
        w = cam["width"]
        extrinsics = np.diag([1.0, -1.0, -1.0, 1.0]) @ np.linalg.inv(np.array(cam["matrix_world"]))
        seed = np.r_[
            cv.Rodrigues(extrinsics[:3, :3])[0].ravel(), extrinsics[:3, 3], np.log(cam["f_px"] / w)
        ]
        initial[name] = seed
        v = dict(width=w, height=cam["height"], principal=cam["principal"], seed=seed, near=[])
        if not cam["unknown_focal"]:
            v["fixed_f"] = cam["f_px"]
        for key, mark in zip(("front", "rear"), cam["axle_observations"]):
            wheel = lens.wheel_frame(car, dict(axle=key), photos[name]["side"])
            v["near"].append(
                dict(
                    hub=wheel["hub"],
                    xy=np.array(mark[:2]),
                    radius=mark[2],
                    ring=lens.ring(wheel, "rim", 32),
                )
            )
        views[name] = v
    if len(views) < 2:
        return {}
    p = fold({k: lens.matrix(v, views[k]) for k, v in initial.items()})
    selected = {}
    for tid, row in tracks.items():
        if row["role"] != "tie":
            continue
        obs = {k: v for k, v in row["observations"].items() if k in p}
        if len({base(k) for k in obs}) < 2:
            continue
        try:
            xyz, info = intersect(p, obs)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if info["angle_deg"] >= 5 and max(info["errors_px"].values()) < 70 and max(abs(xyz)) < 8:
            selected[tid] = dict(role="tie", observations=obs)
    if len(selected) < 6:
        return {}
    selected = dict(sorted(selected.items(), key=lambda pair: -len(pair[1]["observations"]))[:24])
    corners = lens.corners(car)

    def local_error(q, v):
        M = lens.matrix(q, v)
        err = []
        for wheel in v["near"]:
            err.extend((lens.pixel(M, wheel["hub"]) - wheel["xy"]) * 0.8)
            uv = lens.pixel(M, wheel["ring"])
            size = np.linalg.norm(uv[:16] - uv[16:], axis=1).max() * 0.5
            err.append(size - wheel["radius"])
        err.extend((q[:3] - v["seed"][:3]) * 20.0)
        err.append((q[6] - v["seed"][6]) * 4.0)
        return np.r_[err, 1.0e3 * np.minimum(0, corners @ M[2, :3] + M[2, 3] - 0.1)]

    poses, stats = bundle(views, initial, selected, 1.5, camera_error=local_error, max_iterations=90)
    if not stats["converged"]:
        return {}
    result = {}
    for name, q in poses.items():
        v = views[name]
        new = lens.camera(q, v)
        eye = np.array(new["matrix_world"])[:3, 3]
        err = local_error(q, v)
        if (
            max(abs(err[:6])) > max(8, 0.01 * v["width"])
            or min(err[-8:]) < -0.001
            or eye[1] * photos[name]["side"] <= 0
            or eye[2] <= 0
        ):
            return {}
        result[name] = dict(cameras[name], **new, joint_ties=list(selected))
    return result
