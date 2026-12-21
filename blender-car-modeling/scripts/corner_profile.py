"""Compare a sharp intersection, tangent radius and flat chamfer from independent 3D evidence.
The two banks define the virtual vertex. Only observations between them discriminate the models.
"""

import numpy as np
from quality import array, check


def flank(points):
    pts = array(points, (None, 3), "flank points in millimetres")
    check(len(pts) >= 3, "Use at least three points on each flank, ordered outward")
    center = pts.mean(0)
    _, _, axes = np.linalg.svd(pts - center, full_matrices=False)
    u = axes[0]
    if (pts[-1] - pts[0]) @ u < 0:
        u = -u
    proj = (pts - center) @ u
    check(np.min(np.diff(proj)) > 1.0e-4, "Flank is reversed, repeated or folded")
    return pts, center, u, float(np.max(np.linalg.norm(pts - center - proj[:, None] * u, axis=1)))


def frame(row):
    sigma = float(row["sigma_mm"])
    check(0 < sigma < 100, "Supply a measured positive uncertainty in mm")
    a, ca, va, ea = flank(row["a_mm"])
    b, cb, vb, eb = flank(row["b_mm"])
    turn = float(np.arccos(np.clip(-va @ vb, -1, 1)))
    check(2.0 < np.degrees(turn) < 165.0, "No stable intersection. Add a wider independent section.")
    shift = np.linalg.lstsq(np.column_stack((va, -vb)), cb - ca, rcond=None)[0]
    pa, pb = ca + shift[0] * va, cb + shift[1] * vb
    gap = np.linalg.norm(pa - pb)
    check(
        max(ea, eb, gap * 0.5) <= 3 * sigma,
        "Skew or curved flanks. Move closer and verify a common plane.",
    )
    vertex = 0.5 * (pa + pb)
    offset = np.array([(a[0] - vertex) @ va, (b[0] - vertex) @ vb])
    length = np.array([(a[-1] - a[0]) @ va, (b[-1] - b[0]) @ vb])
    check(
        min(offset) > sigma and min(length) > 6 * sigma,
        "Extend and order both flanks from the transition outward",
    )
    check(max(offset / length) < 3.0, "Flank support too remote for a stable extrapolation")
    u = (vb - va) / np.linalg.norm(vb - va)
    v = (vb + va) / np.linalg.norm(vb + va)
    effective = float(np.hypot(max(sigma, ea, eb, gap * 0.5), sigma * max(offset / length)))
    alpha = turn * 0.5
    check(turn > 2 * np.arctan2(effective * 2, min(length)), "Turn below measurement resolution")
    return dict(
        vertex_mm=vertex,
        x_axis=u,
        y_axis=v,
        flank_a=va,
        flank_b=vb,
        turn_deg=np.degrees(turn),
        half_angle=alpha,
        sigma_mm=effective,
        max_half_width_mm=min(offset) * np.cos(alpha),
        support_x_mm=offset * np.cos(alpha),
        skew_mm=gap,
    )


def curve_height(x, halfwidth, angle, model):
    """Symmetric coordinates in the flank bisector plane, x perpendicular to the bisector."""
    x = np.abs(x)
    base = x * np.tan(angle)
    if model == "angular":
        return base
    if model == "chamfer":
        return np.maximum(base, halfwidth * np.tan(angle))
    check(model == "rounded", "Unknown corner model")
    radius = halfwidth / np.sin(angle)
    # Stable at very shallow angles and at the tangencies.
    return np.where(
        x >= halfwidth, base, radius / np.cos(angle) - np.sqrt(np.maximum(0.0, radius**2 - x**2))
    )


def coordinates(f, x, width, model):
    h = curve_height(np.asarray(x), width, f["half_angle"], model)
    return f["vertex_mm"] + np.asarray(x)[..., None] * f["x_axis"] + h[..., None] * f["y_axis"]


def infer(row):
    f = frame(row)
    sigma = f["sigma_mm"]
    through = array(row["through_mm"], (None, 3), "independent through samples in mm")
    check(len(through) >= 5, "Measure the middle and both shoulders, at least five separate samples")
    q = through - f["vertex_mm"]
    x = q @ f["x_axis"]
    y = q @ f["y_axis"]
    normal = np.cross(f["x_axis"], f["y_axis"])
    check(np.max(abs(q @ normal)) <= 3 * sigma, "Through samples leave the local plane")
    check(np.min(np.diff(x)) > 1.0e-5 and x[0] < 0 < x[-1], "Order transition samples from flank A to B")
    check(
        np.all(np.array([-x[0], x[-1]]) < f["support_x_mm"]),
        "Use distinct through samples between the two flanks",
    )
    a = f["half_angle"]
    cap = f["max_half_width_mm"]
    grid = np.linspace(0.0, cap, 401)
    record = dict(f, classification="unresolved", points=len(x), models={})
    # Require the transition width of interest in mm (full chord, not curve length).
    resolution = float(row.get("resolve_width_mm", 5.0))
    check(0 < resolution < 1000, "Set a positive target transition width in mm")
    record["resolve_width_mm"] = resolution
    record["one_sigma_width_mm"] = 2 * sigma / np.tan(0.5 * a)
    residuals = {}

    def fit(model):
        widths = grid if model != "angular" else grid[:1]
        dy = curve_height(x[None, :], widths[:, None], a, model) - y
        # Weight distances by local normal slope to allow uncertainty in both axes.
        slope = np.full_like(dy, np.tan(a))
        if model == "rounded":
            r = widths[:, None] / np.sin(a)
            slope = np.where(
                abs(x) < widths[:, None], abs(x) / np.sqrt(np.maximum(1e-15, r * r - x * x)), slope
            )
        elif model == "chamfer":
            slope = np.where(abs(x) < widths[:, None], 0.0, slope)
        d = abs(dy) / np.sqrt(1 + slope * slope)
        rms = np.sqrt((d * d).mean(axis=1))
        i = int(np.argmin(rms))
        residuals[model] = d[i]
        plausible = (rms <= max(1.75 * sigma, rms[i] + sigma)) & (d.max(axis=1) <= 3.0 * sigma)
        w = widths[i]
        interval = (
            [float(widths[plausible][0] * 2), float(widths[plausible][-1] * 2)]
            if plausible.any()
            else None
        )
        return dict(rms_mm=rms[i], peak_mm=d[i].max(), width_mm=2 * w, compatible_width_mm=interval)

    models = record["models"]
    for model in ("angular", "rounded", "chamfer"):
        models[model] = fit(model)
    record["models"]["rounded"]["radius_mm"] = models["rounded"]["width_mm"] / (2 * np.sin(a))

    def doubt(reason):
        record.update(
            reason=reason,
            next_samples_mm=coordinates(
                f, np.array([-0.35, 0.0, 0.35]) * min(resolution, 2 * cap), 0.0, "angular"
            ),
        )
        return record

    if models["angular"]["peak_mm"] <= 2.5 * sigma:
        limit = max((m["compatible_width_mm"] or [0, 0])[1] for m in models.values())
        if (
            cap * 2 < resolution
            or limit >= resolution
            or min(abs(x)) > resolution * 0.12
            or min(-x[0], x[-1]) < max(resolution * 0.4, 3 * sigma)
            or sum(abs(x) < resolution * 0.5) < 3
            or min(np.count_nonzero(x < 0), np.count_nonzero(x > 0)) < 2
        ):
            return doubt(
                "A round or flat transition at the requested width cannot be excluded. Add closer measurements at the apex."
            )
        record.update(
            classification="angular",
            compatible_width_upper_mm=limit,
            reason="Sharp at the requested scale. Smaller blends remain possible.",
            transition_mm=[f["vertex_mm"]],
        )
        return record
    pick = min(("rounded", "chamfer"), key=lambda k: models[k]["rms_mm"])
    alt = "chamfer" if pick == "rounded" else "rounded"
    rec = models[pick]
    w = rec["width_mm"] * 0.5
    if rec["peak_mm"] > 3 * sigma or rec["rms_mm"] > 1.6 * sigma:
        return doubt(
            "No simple transition fits. Check a variable radius, multiple folds or a mistaken feature."
        )
    # The long straight parts are identical under all hypotheses. Evaluate the
    # competing profiles over their union of supports, without diluting the loss.
    active = abs(x) <= max(w, models[alt]["width_mm"] * 0.5)
    if active.sum() < 5:
        return doubt("Increase transition sampling near the apex and both tangent points.")
    for model, err in residuals.items():
        models[model]["local_rms_mm"] = float(np.sqrt(np.mean(err[active] ** 2)))
    if (
        models[alt]["local_rms_mm"] - rec["local_rms_mm"] < 1.5 * sigma
        or models[alt]["peak_mm"] < 3 * sigma
        or models["angular"]["local_rms_mm"] - rec["local_rms_mm"] < 2 * sigma
    ):
        return doubt(
            "Competing profiles are too close at this resolution. Add shoulder samples or increase magnification."
        )
    if (
        w < 3 * sigma
        or min(abs(x)) > 0.28 * w
        or min(sum((x < 0) & (x >= -w * 1.1)), sum((x > 0) & (x <= w * 1.1))) < 2
    ):
        return doubt("Cover both shoulders and the middle of the transition.")
    if (
        max(x[0], -x[-1]) > -0.72 * w
        or not rec["compatible_width_mm"]
        or rec["compatible_width_mm"][0] <= 0
    ):
        return doubt("Transition bounds are poorly observed. Extend the measurements to the two flanks.")
    record.update(
        classification=pick,
        width_mm=2 * w,
        compatible_width_mm=rec["compatible_width_mm"],
        transition_mm=coordinates(f, np.linspace(-w, w, 13 if pick == "rounded" else 2), w, pick),
        setback_mm=w / np.cos(a),
        relief_mm=float(curve_height(np.array([0.0]), w, a, pick)[0]),
        reason="Consistent with the sampled local profile. Verify another station or view.",
    )
    if pick == "rounded":
        record["radius_mm"] = rec["radius_mm"]
    return record
