"""Interior lens/pose path. Registered fixed landmarks only. No wheel or shell symmetry assumptions."""

import copy
import cv2 as cv
import numpy as np
from scipy.optimize import least_squares

from quality import array, check, summary, flag, valid_name, result, project
from photo_data import load_image, lens_correction, base, fold
from calibration import policy, quality_point
import lens

DATUMS = {
    "pillar",
    "opening",
    "windscreen",
    "roof",
    "floor",
    "rail_mount",
    "bulkhead",
    "sill",
    "fixed_trim",
}
SOURCES = {"measured", "manufacturer", "verified_shell"}
PERMITTED_STATES = {"wheel", "driver_seat", "passenger_seat", "rear_seat", "display"}


def initialize(car, raw, name, issues):
    check(car["drive"] in ("LHD", "RHD"), "Specify LHD or RHD")
    for key in ["drive", "variant"]:
        if not raw.get(key) or raw[key] != car[key]:
            flag(
                issues,
                "CABIN_VARIANT",
                name,
                "Separate trim variants and left/right-hand-drive configurations.",
                property=key,
            )
    if raw.get("frame") not in ("full", "calibrated") or (
        raw.get("frame") == "calibrated" and "principal" not in raw
    ):
        flag(
            issues,
            "CROP_UNKNOWN",
            name,
            "Use original framing or supply the post-crop principal point.",
            "REVIEW",
        )
    if raw.get("mirrored", False):
        flag(
            issues,
            "MIRRORED_INPUT",
            name,
            "Restore the correct driving side and unflip the source.",
        )
    if not raw.get("lens_model") in ("pinhole", "opencv", "fit_k1"):
        flag(
            issues,
            "LENS_UNKNOWN",
            name,
            "Identify lens distortion. Use a calibrated pinhole conversion for fisheye or panoramas.",
            "REVIEW",
        )
    if raw.get("lens_model") == "opencv":
        check(
            "distortion" in raw and "f_px" in raw and "principal" in raw,
            "Calibrated OpenCV view requires f_px, principal and distortion",
        )
    elif "distortion" in raw:
        raise ValueError("Set lens_model=opencv for a supplied distortion calibration.")


def camera_fit(measurements, raw, w, h, issues, key, limits):
    # Dependent points never participate. solvePnP only seeds the nonlinear fit.
    fixed = raw.get("f_px")
    estimate = raw["lens_model"] == "fit_k1"
    check(not (fixed and estimate), "Provide either a calibrated lens or fit_k1")
    view = dict(width=w, height=h, principal=raw.get("principal", [w * 0.5, h * 0.5]), wheels=[])
    array(view["principal"], (2,), key + " principal")
    X = np.ascontiguousarray(measurements[:, :3])
    pixels = np.ascontiguousarray(measurements[:, 3:])
    if len(X) < (10 if estimate else 7):
        flag(
            issues,
            "CABIN_TOO_FEW_ANCHORS",
            key,
            "Add more physical landmarks including the far seat row and roof.",
            "REVIEW",
        )
    check(
        len(X) >= 6,
        "A minimum of six spatial anchors is needed to initialize an interior view",
    )
    s = np.linalg.svd(X - X.mean(0), compute_uv=False)
    check(
        s[-1] > 0.001,
        "Planar landmarks do not constrain the interior depth. Add points outside the plane.",
    )
    if s[-1] < 0.07 * s[0] or np.ptp(pixels[:, 0]) < 0.4 * w or np.ptp(pixels[:, 1]) < 0.28 * h:
        flag(
            issues,
            "CABIN_WEAK_BASELINE",
            key,
            "Spread anchors over depth, height and width.",
            "REVIEW",
        )
    if estimate and np.max(np.linalg.norm(pixels - view["principal"], axis=1)) < 0.4 * w:
        flag(
            issues,
            "LENS_NO_CORNER_DATA",
            key,
            "Add points toward the image edges or provide known distortion.",
            "REVIEW",
        )
    first = np.empty(0)

    def decode(x):
        q = x[:7] if fixed is None else np.r_[x[:6], np.log(fixed / w)]
        return q, (x[-1] if estimate else 0.0)

    def residual(x):
        q, k1 = decode(x)
        R = lens.rot(q)
        z = X @ R[2] + q[5]
        uv = cv.projectPoints(X, q[:3], q[3:6], lens.K(q, view), np.array([k1, 0.0, 0.0, 0.0, 0.0]))[0][
            :, 0, :
        ]
        return np.r_[(uv - pixels).ravel(), np.minimum(0.0, z - 0.035) * w]

    starts = []
    for f in [float(fixed)] if fixed else np.geomspace(0.30 * w, 2.9 * w, 5):
        check(0.15 * w < f < 8 * w, "Check interior focal length in pixels")
        K = lens.K(np.r_[np.zeros(6), np.log(f / w)], view)
        for d0 in [-0.10, 0.0] if estimate else [0.0]:
            try:
                ok, r, t = cv.solvePnP(
                    np.ascontiguousarray(X),
                    np.ascontiguousarray(pixels),
                    K,
                    np.array([d0, 0.0, 0.0, 0.0, 0.0]),
                    flags=cv.SOLVEPNP_SQPNP,
                )
            except cv.error:
                continue
            if not ok:
                continue
            x = np.r_[
                r.ravel(),
                t.ravel(),
                np.log(f / w) if fixed is None else first,
                d0 if estimate else first,
            ]
            lo = np.r_[
                [-np.inf] * 6,
                np.log(0.22) if fixed is None else first,
                -0.42 if estimate else first,
            ]
            hi = np.r_[
                [np.inf] * 6,
                np.log(4.0) if fixed is None else first,
                0.34 if estimate else first,
            ]
            sol = least_squares(
                residual,
                x,
                bounds=(lo, hi),
                x_scale="jac",
                loss="soft_l1",
                f_scale=2.0,
                max_nfev=240,
            )
            q, k1 = decode(sol.x)
            if sol.success and min(X @ lens.rot(q)[2] + q[5]) > 0.035:
                starts.append((sol.cost, q, k1, sol))
    check(starts, key + ": could not find a forward-facing solution")
    starts.sort(key=lambda x: x[0])
    best, q, k1, sol = starts[0]
    f = w * np.exp(q[6])
    plausible = [s for s in starts if s[0] <= best * 1.1 + 2.0]
    spread = np.ptp([np.exp(s[1][6]) for s in plausible]) / np.exp(q[6])
    _, sing, vt = np.linalg.svd(sol.jac, full_matrices=False)
    check(sing[-1] > sing[0] * 1.0e-10, "Indeterminate interior calibration")
    noise = max(limits["noise_px"], float(np.median(abs(sol.fun[: len(X) * 2])) / 0.67449))
    sigma = np.linalg.norm(vt.T / sing, axis=1) * noise
    uncertainty = float(sigma[6]) if fixed is None else 0.0
    if (
        uncertainty > limits["max_focal_fraction"]
        or spread > limits["max_focal_fraction"]
        or (not fixed and (f / w < 0.23 or f / w > 3.95))
    ):
        flag(
            issues,
            "FOCAL_UNCERTAIN",
            key,
            "Use measured intrinsics or wider coverage in depth.",
            "REVIEW",
            spread=spread,
            sigma=uncertainty,
        )
    if estimate:
        u, v = view["principal"]
        rmax = np.hypot(max(u, w - u), max(v, h - v)) / f
        if 1 + 3 * k1 * rmax * rmax < 0.18 or sigma[-1] > 0.04 or k1 < -0.415 or k1 > 0.335:
            flag(
                issues,
                "CABIN_DISTORTION_UNSTABLE",
                key,
                "Use measured lens coefficients. The edge correction is underdetermined.",
                "REVIEW",
            )
    return (
        view,
        q,
        dict(
            solutions=len(starts),
            plausible=len(plausible),
            focal_fraction=uncertainty,
            focal_spread=spread,
            f_px=f,
            k1=k1,
        ),
    )


def straight_edges(raw, fix, q, view, issues, key):
    R = lens.rot(q)
    K = lens.K(q, view)
    records = []
    for item in raw.get("axis_lines", []):
        uv = np.array(fix(item["pixels"]))
        check(len(uv) >= 2, "Mark two or more points on a known straight line.")
        x = uv - uv.mean(0)
        _, s, vt = np.linalg.svd(x, full_matrices=False)
        check(s[0] > 10, "Direction line too short")
        a, b = vt[0]
        n = np.array([-b, a])
        vp = K @ R[:, "xyz".index(item["axis"])]
        at = vp[:2] - vp[2] * uv.mean(0)
        cs = abs(n @ at) / max(1.0e-8, np.linalg.norm(at))
        degrees = float(np.degrees(np.arcsin(min(1.0, cs))))
        straightness = float(max(abs(x @ n)))
        if degrees > 2 or straightness > 3.0:
            flag(
                issues,
                "VANISHING_DIRECTION",
                key,
                "Confirm this is a straight, axis-aligned feature and recheck distortion.",
                "REVIEW",
                angle_deg=degrees,
                straightness_px=straightness,
            )
        records.append(
            dict(
                axis=item["axis"],
                direction_error_deg=degrees,
                straightness_px=straightness,
            )
        )
    return records


def assess(case, root, issues):
    limits = policy(case.get("limits", {}))
    car = case["cabin"]
    coords = {}
    fit_ids = set()
    check_ids = set()
    for key, r in car["datums"].items():
        valid_name(key)
        check(r["role"] in ("anchor", "check"), "Mark each datum anchor or check")
        check(
            r["class"] in DATUMS,
            "Do not calibrate against a seat, steering wheel or other moving part: " + key,
        )
        coords[key] = array(r["xyz_mm"], (3,), key) / 1000
        (fit_ids if r["role"] == "anchor" else check_ids).add(key)
        if r.get("source") not in SOURCES:
            flag(
                issues,
                "UNCONFIRMED_DATUM",
                key,
                "Replace estimated coordinates with a measured fixed point.",
                "REVIEW",
            )
    for a in check_ids:
        if any(np.linalg.norm(coords[a] - coords[b]) < 0.001 for b in fit_ids):
            flag(issues, "REUSED_BODY_CHECK", a, "An anchor cannot be a holdout.")
    witnesses = car.get("length_checks", [])
    if not witnesses:
        flag(
            issues,
            "SCALE_NOT_OBSERVED",
            "cabin",
            "Supply a measured length between fixed features and its provenance.",
            "REVIEW",
        )
    for length in witnesses:
        actual = float(np.linalg.norm(coords[length["a"]] - coords[length["b"]]) * 1000)
        ref = float(length["mm"])
        check(ref > 0 and 0 < length["tolerance_mm"] < ref, "Invalid length reference")
        if length.get("source") not in SOURCES or abs(actual - ref) > length["tolerance_mm"]:
            flag(
                issues,
                "CABIN_SCALE",
                "cabin",
                "Reconcile external datums and the independent measured baseline.",
                actual_mm=actual,
                target_mm=ref,
            )
    views = {}
    images = {}
    cameras = {}
    corrections = {}
    matrices = {}
    angles = set()
    for name, raw in case["photos"].items():
        valid_name(name)
        initialize(car, raw, name, issues)
        angles.add(raw.get("position"))
        img, w, h = load_image(raw, root)
        if img is None and not case.get("synthetic"):
            flag(
                issues,
                "PIXELS_UNAVAILABLE",
                name,
                "Supply the original camera frame.",
                "REVIEW",
            )
        if raw.get("lens_model") == "fit_k1":
            identity = lambda pts: np.array(pts).tolist()
            undistort = identity
        else:
            img, undistort = lens_correction(raw, img, w, h)

        def get(ids, correct, item=raw):
            pts = [[*coords[k], *correct(uv)] for k, uv in item["datums"].items() if k in ids]
            return np.array(pts, float).reshape(-1, 5)

        check(not set(raw["datums"]) - set(coords), "Unknown datum in " + name)
        training = get(fit_ids, undistort)
        v, q, stats = camera_fit(training, raw, w, h, issues, name, limits)
        if raw.get("lens_model") == "fit_k1":
            lens_config = dict(
                f_px=stats["f_px"],
                principal=v["principal"],
                distortion=[stats["k1"], 0, 0, 0, 0],
            )
            img, undistort = lens_correction(lens_config, img, w, h)
        if img is not None:
            images[name] = img
        corrections[name] = undistort
        v.update(anchors=get(fit_ids, undistort), checks=get(check_ids, undistort))
        views[name] = v
        P = lens.matrix(q, v)
        matrices[name] = P
        cam = lens.camera(q, v)
        cam.update(
            estimate=stats,
            lens_model=raw.get("lens_model"),
            input_distortion=raw.get("distortion"),
            wheel_metrics={},
            directions=straight_edges(raw, undistort, q, v, issues, name),
        )
        if len(v["checks"]) < limits["min_checks"]:
            flag(
                issues,
                "CHECK_COVERAGE",
                name,
                "Add independent fixed checks, including edge points.",
                "REVIEW",
            )
        for key, target in [("anchors", "training"), ("checks", "validation")]:
            data = v[key]
            if not len(data):
                continue
            e = np.linalg.norm(project(P, data[:, :3]) - data[:, 3:], axis=1)
            info = summary(e)
            cam[target] = info
            if info["rms"] > limits["check_px"] or info["maximum"] > limits["worst_px"]:
                flag(
                    issues,
                    "CABIN_PROJECTION",
                    name,
                    "Check trim, point identity, lens distortion and camera pose.",
                    set=key,
                    errors=info,
                )
        cameras[name] = cam
    if not {"driver", "passenger", "rear"} <= angles:
        flag(
            issues,
            "CABIN_VIEWPOINTS",
            "cabin",
            "Confirm from driver, passenger and rear positions.",
            "REVIEW",
        )
    P = fold(matrices)
    tracks = copy.deepcopy(case.get("tracks", {}))
    points = {}
    for name, tr in tracks.items():
        valid_name(name)
        part = tr.get("moving_part")
        if part:
            check(part in PERMITTED_STATES, "Unknown moving part " + part)
            check(tr["role"] != "tie", "Moving parts cannot be calibration ties")
            states = [case["photos"][base(v)].get("state", {}).get(part) for v in tr["observations"]]
            if not all(states) or any(s != states[0] for s in states):
                flag(
                    issues,
                    "ADJUSTMENT_CHANGED",
                    name,
                    "Separate the seat, backrest, display or steering adjustments. Never average them.",
                )
        for oid, uv in tr["observations"].items():
            check(
                not oid.endswith("~") or tr.get("symmetric", False),
                "Cabin reflection requires explicit symmetry",
            )
            tr["observations"][oid] = corrections[base(oid)](uv)
        info = quality_point(name, tr["observations"], P, limits, issues)
        if info:
            points[name] = info
    for rail in case.get("rails", []):
        check(
            not rail.get("mirror") or all(tracks[t].get("symmetric", False) for t in rail["points"]),
            "Never infer a symmetric dash or controls",
        )
    measurements = {}
    for d in car.get("components", []):
        key = d["id"]
        a = points[d["a"]]["xyz"]
        b = points[d["b"]]["xyz"]
        delta = (b - a) * 1000
        length = float(np.linalg.norm(delta))
        rec = dict(mm=length, delta_mm=delta, basis=d.get("source", "estimated"))
        if d.get("source") in SOURCES:
            rec["error_mm"] = length - d["mm"]
            if abs(rec["error_mm"]) > d["tolerance_mm"]:
                flag(
                    issues,
                    "CABIN_PROPORTION",
                    key,
                    "Check depth and assembly state before changing the part.",
                    mm=length,
                    target_mm=d["mm"],
                )
        else:
            flag(
                issues,
                "COMPONENT_ESTIMATE",
                key,
                "Do not use an unverified size to set scale.",
                "REVIEW",
            )
        measurements[key] = rec
    return (
        dict(
            status=result(issues),
            cameras=cameras,
            validation_points=points,
            measurements=measurements,
            limits=limits,
        ),
        P,
        views,
        tracks,
        images,
    )
