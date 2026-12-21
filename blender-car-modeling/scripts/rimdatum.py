"""Detect repeated disagreement between measured dimensions and observed wheel features."""

import copy

import numpy as np
from scipy.optimize import least_squares
import lens
from quality import flag, rms, summary


def _changes(v, mm):
    shifted = copy.deepcopy(v)
    for i, w in enumerate(shifted["wheels"]):
        c, r = w["rim"]
        w["rim"] = (c, r + 0.001 * mm[i])
        w["hub"] += w["normal"] * 0.001 * mm[i + 2]
    return shifted


def _raw_error(q, view):
    return rms(lens.error(q, view, False)[:-8])


def _local(q, v):
    size = len(lens.free(q, v))
    lo, hi = lens.bounds(v)
    limit = np.array([0.012, 0.012, 0.045, 0.045])

    # Relative cap-to-lip depth only. A common shift of both planes is ambiguous
    # when the only observations are two wheels on the same side.
    def loss(x):
        P = lens.matrix(lens.full(x[:size], v), v)
        out = []
        for j, wh in enumerate(v["wheels"]):
            c, b = wh["rim"]
            out.extend(lens.conic_distance(P, wh["axes"], c, b + x[size + j], wh["rim_px"]))
            out.extend(1.5 * (lens.pixel(P, wh["hub"] + x[size + 2 + j] * wh["normal"]) - wh["hub_px"]))
        depth = v["corners"] @ P[2, :3] + P[2, 3]
        out.extend(1000 * np.minimum(0, depth - 0.05))
        return out

    sol = least_squares(
        loss,
        np.r_[lens.free(q, v), np.zeros(4)],
        x_scale="jac",
        loss="soft_l1",
        f_scale=0.5,
        bounds=(np.r_[lo, -limit], np.r_[hi, limit]),
        max_nfev=95,
    )
    if not sol.success or np.any(sol.active_mask) or rms(sol.fun) > 2.5:
        return None
    _, s, vt = np.linalg.svd(sol.jac, full_matrices=False)
    if s[-1] < 1.0e-10 * s[0]:
        return None
    std = np.linalg.norm(vt.T / s, axis=1) * max(0.4, np.median(abs(sol.fun)) / 0.67449)
    return dict(
        delta_mm=sol.x[-4:] * 1000,
        sigma_mm=std[-4:] * 1000,
        base_rms_px=_raw_error(q, v),
        free_rms_px=rms(sol.fun[:-8]),
    )


def compare(car, views, issues):
    labels = [
        "front_lip_radius",
        "rear_lip_radius",
        "front_cap_relative_depth",
        "rear_cap_relative_depth",
    ]
    fitted = {}
    directions = []
    for k, (q, v) in views.items():
        d = -lens.rot(q).T @ q[3:6] - v["corners"].mean(axis=0)
        d /= max(np.linalg.norm(d), 1e-9)
        if any(float(d @ a) > np.cos(np.deg2rad(6)) for a in directions):
            continue
        try:
            item = _local(q, v)
            if item is not None:
                fitted[k] = item
                directions.append(d)
        except (ValueError, np.linalg.LinAlgError):
            continue
    out = dict(
        fields=labels,
        units="mm",
        tested=fitted,
        scope="Diagnostic of apparent lip radius and relative cap depth only. No source dimensions or approved poses changed.",
        repeated=[],
    )
    if len(fitted) < 4:
        out["status"] = "INSUFFICIENT"
        return out
    data = np.vstack([d["delta_mm"] for d in fitted.values()])
    median = np.median(data, axis=0)
    mad = np.median(abs(data - median), axis=0)
    held = {}
    for i, k in enumerate(fitted):
        q, v = views[k]
        alt = np.median(np.delete(data, i, axis=0), axis=0)
        view = _changes(v, alt)
        try:
            u, stats = lens.solve(car, view, False, q)
            if not stats["converged"]:
                continue
            orig = fitted[k]["base_rms_px"]
            score = _raw_error(u, view)
            held[k] = dict(
                other_views_median_mm=alt,
                source_rms_px=orig,
                test_rms_px=score,
                improvement_px=orig - score,
            )
        except (ValueError, np.linalg.LinAlgError):
            continue
    consistent = np.mean(np.sign(data) == np.sign(median), axis=0)
    out.update(leave_one_photo_out=held, median_mm=median, mad_mm=mad, same_sign_fraction=consistent)
    if len(held) < 4:
        out["status"] = "INSUFFICIENT"
        return out
    improvements = np.array([x["improvement_px"] for x in held.values()])
    out["gain_px"] = summary(improvements)
    out["gain_px"]["worst"] = int(improvements.argmin())
    # A repeated mismatch is reason to verify the physical reference plane, never evidence
    # that the specified diameter is wrong. Distortion and curved sidewalls are confounders.
    stable = (abs(median) > np.maximum([1.5, 1.5, 3, 3], 2.5 * mad)) & (consistent >= 0.8)
    if np.mean(improvements > 0.1) >= 0.75 and np.median(improvements) > 0.25:
        out["repeated"] = [k for k, ok in zip(labels, stable) if ok]
    out["status"] = "REVIEW" if out["repeated"] else "NO_REPEAT_DETECTED"
    if out["repeated"]:
        flag(
            issues,
            "WHEEL_DATUM_CONFLICT",
            "project",
            "A common discrepancy recurs on independent photos. Check the visible flange, cap plane, lens and scale against separate measurements before changing any dimension.",
            "REVIEW",
            fields=out["repeated"],
            observed_median_mm=median,
        )
    return out
