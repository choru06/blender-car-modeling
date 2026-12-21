"""Wheel-based pinhole fit. With -X forward and +Z up the vehicle's left is -Y."""

import math
import numpy as np
import cv2 as cv
from scipy.optimize import least_squares

from quality import check, array, summary, flag, rms


def validate_car(c):
    for key in ("length", "width", "height", "front_overhang", "wheelbase"):
        check(0 < float(c[key]) < 100000, f"Invalid {key}, use millimeters")
    check(
        c["wheelbase"] + c["front_overhang"] < c["length"],
        "Rear overhang must be positive",
    )
    for k in ("front", "rear"):
        a = c[k]
        w, ratio, inch = array(a["tyre"], (3,), k + ".tyre")
        check(
            w > 0 and 0 < ratio <= 130 and 0 < inch < 100 and 0 < a["track"] < c["width"] * 1.3,
            f"Check {k} tyre/track",
        )
        check(
            0 <= a["lip"] < w * ratio / 100
            and 0 <= a["face_offset"] <= w
            and 0 <= a["deflection"] < w * ratio / 100,
            f"Check {k} deflection, lip and face offset",
        )
    return c


def size(car):
    return np.array([car["length"], car["width"], car["height"]], float) / 1000


def corners(car):
    return np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (0, 1)]) * size(car)


def rot(q):
    return cv.Rodrigues(np.array(q[:3], float))[0]


def K(q, view):
    u, v = view["principal"]
    f = view["width"] * np.exp(q[6])
    return np.array([[f, 0, u], [0, f, v], [0, 0, 1.0]])


def matrix(q, v):
    return K(q, v) @ np.column_stack((rot(q), q[3:6]))


def camera(q, v):
    R = rot(q)
    M = np.eye(4)
    M[:3, :3] = R.T @ np.diag([1, -1, -1])
    M[:3, 3] = -R.T @ q[3:6]
    f = K(q, v)[0, 0]
    u = v["principal"][0]
    w = v["width"]
    return dict(
        matrix_world=M.tolist(),
        f_px=float(f),
        width=w,
        height=v["height"],
        principal=v["principal"],
        hfov_deg=math.degrees(math.atan(u / f) + math.atan((w - u) / f)),
    )


def pixel(P, X):
    y = X @ P[:, :3].T + P[:, 3]
    return y[..., :2] / np.maximum(y[..., 2:], 1.0e-5)


def wheel_frame(car, obs, side):
    key = obs["axle"]
    a = car[key]
    bw, aspect, rim = a["tyre"]
    tire = rim * 12.7 + bw * aspect / 100
    steer, camber = np.radians([obs.get("steer_deg", 0.0), obs.get("camber_deg", 0.0)])
    sy = int(obs.get("side", side))
    check(sy in (-1, 1), "Wheel side must be +/-1")
    c = (
        np.array(
            [
                car["front_overhang"] + (key == "rear") * car["wheelbase"] - car["length"] / 2,
                sy * a["track"] / 2,
                a.get("loaded_radius", tire - a["deflection"]),
            ]
        )
        / 1000
    )
    R = cv.Rodrigues(np.array([0.0, 0.0, steer]))[0] @ cv.Rodrigues(np.array([sy * camber, 0.0, 0.0]))[0]
    face = lambda mm: c + R[:, 1] * sy * mm * 0.001
    return dict(
        center=c,
        normal=R[:, 1] * sy,
        axes=R[:, [0, 2]],
        hub=face(a.get("hub_offset", a["face_offset"])),
        rim=(face(a["face_offset"]), (rim * 12.7 + a["lip"]) / 1000),
        tyre=(face(a.get("shoulder_offset", bw * 0.44)), tire / 1000),
    )


def setup(car, obs, w, h):
    side = obs["side"]
    check(side in (-1, 1), "side must be +1 or -1")
    pp = array(obs.get("principal", [w * 0.5, h * 0.5]), (2,), "principal")
    v = dict(
        width=w,
        height=h,
        side=side,
        principal=pp.tolist(),
        wheels=[],
        corners=corners(car),
    )
    if "f_px" in obs:
        v["fixed_f"] = float(obs["f_px"])
        check(0.25 * w < v["fixed_f"] < 12 * w, "Implausible calibrated focal length")
    wheels = obs["wheels"]
    check(2 <= len(wheels) <= 4, "Two to four visible wheels required for wheel fit")
    seen = set()
    for i, raw in enumerate(wheels):
        if "axle" not in raw:
            check(i < 2, "Specify axle for far wheels")
            raw = dict(raw, axle=("front", "rear")[i])
        key = (raw["axle"], raw.get("side", side))
        check(
            key not in seen and key[0] in ("front", "rear"),
            "Check duplicate wheel or axle",
        )
        seen.add(key)
        wheel = wheel_frame(car, raw, side)
        wheel.update(
            id=key[0] + ("+" if key[1] == 1 else "-"),
            hub_px=array(raw["hub"], (2,), "hub"),
        )
        for label in ("rim", "tyre"):
            q = array(raw[label], (None, 2), label) if len(raw.get(label, [])) else np.empty((0, 2))
            wheel[label + "_px"] = q
        v["wheels"].append(wheel)
    check(
        all((key, side) in seen for key in ("front", "rear")),
        "Both near hubs required, use alternate evidence if hidden",
    )
    near = [
        next(e for e in v["wheels"] if e["id"] == k + ("+" if side > 0 else "-"))
        for k in ("front", "rear")
    ]
    v["near"] = near
    for a in ("anchors", "checks"):
        v[a] = array(obs[a], (None, 5), a) if obs.get(a) else np.empty((0, 5))
    if "body_xyxy" in obs:
        rect = array(obs["body_xyxy"], (4,), "body_xyxy")
        check(np.all(rect[2:] > rect[:2]), "Inverted bounding box")
        v["box"] = rect
    return v


def conic_distance(P, axes, c, r, samples):
    # Project the wheel plane circle as a conic. First-order signed pixel distance.
    if not len(samples):
        return np.empty(0)
    H = np.column_stack((P[:, :3] @ axes * r, P[:, :3] @ c + P[:, 3]))
    try:
        inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return np.full(len(samples), 1e5)
    C = inv.T @ np.diag([1.0, 1.0, -1.0]) @ inv
    a = samples @ C[:2] + C[2]
    return ((a[:, :2] * samples).sum(1) + a[:, 2]) / np.maximum(
        2 * np.linalg.norm(a[:, :2], axis=1), 1.0e-15
    )


def ring(wheel, kind, n=160):
    c, r = wheel[kind]
    t = np.arange(n) * 2 * np.pi / n
    return c + r * np.column_stack((np.cos(t), np.sin(t))) @ wheel["axes"].T


def error(q, v, body=True):
    P = matrix(q, v)
    res = []
    for e in v["wheels"]:
        res.extend((pixel(P, e["hub"]) - e["hub_px"]) * 1.5)
        for k, confidence in (("rim", 1.0), ("tyre", 0.38)):
            res.extend(confidence * conic_distance(P, e["axes"], *e[k], e[k + "_px"]))
    depth = v["corners"] @ P[2, :3] + P[2, 3]
    res.extend(1000 * np.minimum(0, depth - 0.05))
    if body:
        a = v["anchors"]
        res.extend((pixel(P, a[:, :3]) - a[:, 3:]).ravel())
        if "box" in v:
            xy = pixel(P, v["corners"])
            rect = np.r_[xy.min(0), xy.max(0)]
            res.extend(np.maximum(0, (rect - v["box"]) * [1, 1, -1, -1]))
    return np.array(res)


def start_pose(car, v, f, az):
    # Resolve left/right and fore/aft from near hub order and relative image size.
    w, _h = v["width"], v["height"]
    side = v["side"]
    a = np.radians(az)
    eye = np.array([-np.sin(a), side * np.cos(a), 0.19])
    eye /= np.linalg.norm(eye)
    x = np.cross([0, 0, 1], eye)
    x /= np.linalg.norm(x)
    R = np.array([x, np.cross(x, eye), -eye])
    first, last = v["near"]
    span = max(0.04 * w, np.linalg.norm(first["hub_px"] - last["hub_px"]))
    d = max(size(car)[0] * 0.55, f * car["wheelbase"] * 0.001 * abs(math.cos(a)) / span)
    mid = (first["hub_px"] + last["hub_px"]) / 2
    world = (first["hub"] + last["hub"]) / 2
    ray = np.r_[(mid - v["principal"]) / f, 1.0]
    return np.r_[cv.Rodrigues(R)[0].ravel(), d * ray - R @ world, np.log(f / w)]


def _circle_branches(wheel, intrinsics):
    """Intersect the fitted optical cone with either circular section of known radius.

    This gives seeds only. A projected ellipse center is generally neither the projected
    rim center nor the cap. Use both signs and solve against the measured pixels.
    """
    data = wheel["rim_px"]
    if len(data) < 6:
        return []
    try:
        (x, y), (a, b), theta = cv.fitEllipse(np.asarray(data, dtype=np.float32))
    except cv.error:
        return []
    if min(a, b) < 3 or not np.isfinite([x, y, a, b, theta]).all():
        return []
    c, s = np.cos(np.deg2rad(theta)), np.sin(np.deg2rad(theta))
    M = (
        np.array(
            [
                [2 * c / a, 2 * s / a, -2 * (c * x + s * y) / a],
                [-2 * s / b, 2 * c / b, 2 * (s * x - c * y) / b],
                [0, 0, 1],
            ]
        )
        @ intrinsics
    )
    Q = M.T @ np.diag([1.0, 1.0, -1.0]) @ M
    vals, V = np.linalg.eigh(Q)
    d, e, g = vals
    if not d < 0 < e <= g:
        return []
    h = wheel["rim"][1] * e / np.sqrt(-g * d)
    out = []
    for sign in (-1, 1):
        n = np.sqrt((g - e) / (g - d)) * V[:, 2] + sign * np.sqrt((e - d) / (g - d)) * V[:, 0]
        direction = np.linalg.solve(Q, n)
        center = -h * direction / np.dot(n, direction)
        if center[2] < 0:
            center, n = -center, -n
        if np.isfinite(center).all() and center[2] > wheel["rim"][1]:
            out.append((center, n))
    return out


def conic_seeds(v):
    """Recover both wheel center rays and apparent wheel-plane normals, including camera roll."""
    if len(v["near"]) != 2:
        return []
    a, b = v["near"]
    p, r = a["rim"][0], b["rim"][0]
    u, v0 = v["principal"]
    w = v["width"]
    guesses = [v["fixed_f"]] if "fixed_f" in v else w * np.geomspace(0.38, 6.0, 17)
    ranked = []
    for f in guesses:
        intrinsics = np.array([[f, 0, u], [0, f, v0], [0, 0, 1.0]], float)
        try:
            front, back = (_circle_branches(wheel, intrinsics) for wheel in (a, b))
        except np.linalg.LinAlgError:
            continue
        for c, n in front:
            for d, m in back:
                delta = d - c
                if np.linalg.norm(delta) < 0.1:
                    continue
                # Least-squares rigid rotation from measured metric baseline and both known axle normals.
                A = np.array([(r - p) / np.linalg.norm(r - p), a["normal"], b["normal"]])
                B = np.array([delta / np.linalg.norm(delta), n, m])
                U, _, V = np.linalg.svd(B.T @ A)
                R = U @ np.diag([1.0, 1.0, np.linalg.det(U @ V)]) @ V
                q = np.r_[cv.Rodrigues(R)[0].ravel(), (c + d - R @ (p + r)) * 0.5, np.log(f / w)]
                val = error(q, v, False)
                ranked.append((np.linalg.norm(val), q))
    seeds = []
    for _, q in sorted(ranked, key=lambda pair: pair[0]):
        if not any(abs(t[6] - q[6]) < 0.28 and np.linalg.norm(rot(t) - rot(q)) < 0.15 for t in seeds):
            seeds.append(q)
        if len(seeds) >= 3:
            break
    return seeds


def free(q, v):
    return q[:6] if "fixed_f" in v else q


def full(x, v):
    return np.r_[x[:6], np.log(v["fixed_f"] / v["width"])] if "fixed_f" in v else x[:7]


def bounds(v):
    return (
        free(np.r_[[-np.inf] * 6, np.log(0.3)], v),
        free(np.r_[[np.inf] * 6, np.log(8.0)], v),
    )


def solve(car, v, body=True, initial=None):
    initi = []
    if initial is None:
        initi.extend(conic_seeds(v))
        w = v["width"]
        for f in [v["fixed_f"]] if "fixed_f" in v else [0.72 * w, 1.65 * w, 3.4 * w]:
            for az in (-57, 7, 57):
                initi.append(start_pose(car, v, f, az))
    else:
        initi = [initial]
    candidates = []
    for q0 in initi:
        sol = least_squares(
            lambda x: error(full(x, v), v, body),
            free(q0, v),
            bounds=bounds(v),
            loss="soft_l1",
            f_scale=max(1.0, 0.0018 * v["width"]),
            x_scale="jac",
            max_nfev=145,
        )
        q = full(sol.x, v)
        P = matrix(q, v)
        center = -rot(q).T @ q[3:6]
        if (
            np.min(v["corners"] @ P[2, :3] + P[2, 3]) > 0.04
            and center[1] * v["side"] > 0
            and np.isfinite(sol.cost)
        ):
            candidates.append((sol.cost, q, sol.success))
    check(
        candidates,
        "No valid front-facing solution. Verify side, image mirroring, wheel centers and units.",
    )
    candidates.sort(key=lambda p: p[0])
    best, q, ok = candidates[0]
    plausible = [pose for cost, pose, _ in candidates if cost <= best * 1.1 + 1.0]
    span = max(
        np.linalg.norm(
            pixel(matrix(k, v), v["corners"]) - pixel(matrix(q, v), v["corners"]),
            axis=1,
        ).max()
        for k in plausible
    )
    return q, dict(
        converged=ok,
        starts=len(initi),
        plausible=len(plausible),
        box_spread_px=float(span),
    )


def inspect(name, v, q, issues, limits):
    P = matrix(q, v)
    w = v["width"]
    cam = camera(q, v)
    wheels = {}
    for e in v["wheels"]:
        loc = name + "/" + e["id"]
        hub = float(np.linalg.norm(pixel(P, e["hub"]) - e["hub_px"]))
        metrics = dict(hub_px=hub)
        if hub > limits["wheel_px"]:
            flag(
                issues,
                "HUB_MISS",
                loc,
                "Inspect the cap center, axle, face offset and crop.",
                px=hub,
            )
        for k in ("rim", "tyre"):
            pts = e[k + "_px"]
            if not len(pts):
                continue
            err = abs(conic_distance(P, e["axes"], *e[k], pts))
            metrics[k] = summary(err)
            if err.max() > limits["wheel_px"] * (2 if k == "rim" else 4) or rms(err) > limits[
                "wheel_px"
            ] * (1 if k == "rim" else 2):
                flag(
                    issues,
                    "WHEEL_CONTOUR",
                    loc,
                    "Check rim lip, steering and the tire shoulder. Exclude ground compression.",
                    part=k,
                    values=metrics[k],
                )
        if any(e is a for a in v["near"]):
            arc = e["rim_px"] - e["hub_px"]
            angles = np.sort(np.arctan2(arc[:, 1], arc[:, 0]))
            coverage = (
                360 - np.degrees(np.max(np.diff(np.r_[angles, angles[:1] + 2 * np.pi])))
                if len(angles)
                else 0.0
            )
            metrics["rim_coverage_deg"] = coverage
            if len(np.unique(arc, axis=0)) < 5 or coverage < 150:
                flag(
                    issues,
                    "SHORT_RIM_ARC",
                    loc,
                    "Mark widely separated points on the visible rim or use a more side-on photo.",
                    "REVIEW",
                )
            eye = np.array(cam["matrix_world"])[:3, 3] - e["rim"][0]
            incidence = float(e["normal"] @ eye / np.linalg.norm(eye))
            metrics["incidence"] = incidence
            if incidence < 0.13:
                flag(
                    issues,
                    "RIM_EDGE_ON",
                    loc,
                    "Rim ellipse is nearly invisible. Choose a more side-on photo.",
                    "REVIEW",
                )
        wheels[e["id"]] = metrics
    if "fixed_f" not in v and (cam["f_px"] < 0.31 * w or cam["f_px"] > 7.9 * w):
        flag(
            issues,
            "FOCAL_LIMIT",
            name,
            "Lens hit the search boundary. Supply intrinsics or replace the photo.",
        )
    if np.min(v["corners"] @ P[2, :3] + P[2, 3]) <= 0:
        flag(
            issues,
            "BEHIND_CAMERA",
            name,
            "Confirm the axes and pose before using this camera.",
        )
    for key in ("anchors", "checks"):
        a = v[key]
        if not len(a):
            continue
        d = np.linalg.norm(pixel(P, a[:, :3]) - a[:, 3:], axis=1)
        cam[key + "_px"] = summary(d)
        if rms(d) > limits["check_px"] or d.max() > limits["worst_px"]:
            flag(
                issues,
                "BODY_CHECK" if key == "checks" else "BODY_ANCHOR",
                name,
                "Inspect the reported landmark and variant. Do not move the shell to fit a bad camera.",
                errors_px=d.tolist(),
            )
    if "box" in v:
        pred = pixel(P, v["corners"])
        violation = np.maximum(0, (np.r_[pred.min(0), pred.max(0)] - v["box"]) * [1, 1, -1, -1])
        cam["box_violation_px"] = violation
        if violation.max() > limits["worst_px"]:
            flag(
                issues,
                "BOX_CONTAINMENT",
                name,
                "Verify the accessory policy and body extents.",
                px=violation,
            )
    cam["wheel_metrics"] = wheels
    return cam
