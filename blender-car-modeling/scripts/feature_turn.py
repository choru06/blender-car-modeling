"""Test actual change of shape across a declared 3D design edge. No brightness input."""

import numpy as np
from quality import array, check, flag


def station_frame(path, t):
    sample = np.asarray(path, float)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(sample, axis=0), axis=1))]
    check(s[-1] > 1.0e-4, "Degenerate spatial guide")
    s /= s[-1]

    def point(q):
        return np.array([np.interp(q, s, a) for a in sample.T])

    tangent = point(min(1, t + 0.003)) - point(max(t - 0.003, 0))
    check(np.linalg.norm(tangent) > 1e-6, "Reversing fold tangent")
    tangent /= np.linalg.norm(tangent)
    return point(t), tangent


def bank(raw, x, tangent, sigma):
    p = array(raw, (None, 3), "ordered 3D section samples, mm")
    check(len(p) >= 3, "Use at least three independent section measurements per bank")
    check(np.min(np.linalg.norm(np.diff(p, axis=0), axis=1)) > 1.0e-4, "Duplicate section samples")
    offset = p - x
    axial = offset @ tangent
    q = offset - axial[:, None] * tangent
    center = q.mean(0)
    _, s, vt = np.linalg.svd(q - center, full_matrices=False)
    direction = vt[0]
    if direction @ center < 0:
        direction = -direction
    u = q @ direction
    span = float(np.ptp(u))
    check(
        span > 2.0 and np.min(u) > 0 and np.all(np.diff(u) > 0),
        "Order the samples from the feature outward on each side",
    )
    err = q - center - ((q - center) @ direction)[:, None] * direction
    uncertainty = max(sigma, float(np.sqrt(np.mean((err**2).sum(1)))))
    return dict(
        tangent=direction,
        center=center,
        span_mm=span,
        axial_mm=max(abs(axial)),
        rms_mm=uncertainty,
        angular_deg=float(np.degrees(np.arctan2(2 * uncertainty, span))),
        closest_mm=min(u),
        far_mm=max(u),
    )


def evaluate(path, row):
    t = float(row["t"])
    check(0 <= t <= 1, "Invalid station parameter")
    sigma = float(row["sigma_mm"])
    check(0 < sigma < 1000, "Record a positive measured uncertainty")
    x, n = station_frame(path, t)
    a, b = (bank(row[k], x, n, sigma) for k in ("a_mm", "b_mm"))
    va, vb = a["tangent"], b["tangent"]
    turn = float(np.degrees(np.arccos(np.clip(-va @ vb, -1, 1))))
    angle_sigma = a["angular_deg"] + b["angular_deg"]
    start = a["center"]
    M = np.stack([va, -vb], axis=1)
    q, _, rank, _ = np.linalg.lstsq(M, b["center"] - start, rcond=None)
    meet = start + va * q[0] if rank == 2 else None
    # Signed rotation convention follows the ordered 3D rail, not screen left/right.
    cross = float(n @ np.cross(-va, vb))
    return dict(
        t=t,
        xyz_mm=x,
        turn_deg=turn,
        turn_signed_deg=float(np.sign(cross)) * turn,
        angle_margin_deg=turn - angle_sigma,
        meeting_offset_mm=float(np.linalg.norm(meet)) if meet is not None else None,
        bank_a=a,
        bank_b=b,
        plane_wander_mm=max(a["axial_mm"], b["axial_mm"]),
        plane_tolerance_mm=max(2 * sigma, 0.05 * min(a["span_mm"], b["span_mm"])),
        flank_miss_mm=max(a["rms_mm"], b["rms_mm"]),
        role=row["role"],
    )


def check_profile(item, row, paths, test, issues):
    """The extrapolated banks alone cannot distinguish a radius from a sharp turn."""
    from corner_profile import infer
    from curve_math import closest

    key = item["id"]
    t = test["t"]
    if "through_mm" not in row:
        flag(
            issues,
            "CORNER_SAMPLES",
            key,
            "Measure the center and both shoulders within this section. Two remote banks cannot establish a crease.",
            "REVIEW",
            t=t,
        )
        return
    try:
        path = paths[row.get("guide", item["rails"][0])]
        xyz, axis = station_frame(path, t)
        samples = array(row["through_mm"], (None, 3), "transition samples")
        check(
            max(abs((samples - xyz) @ axis), default=0.0) <= test["plane_tolerance_mm"],
            "Transition samples must be in the same normal section",
        )
        p = infer(dict(row, resolve_width_mm=item.get("resolve_width_mm", 5.0)))
    except (ValueError, TypeError, KeyError, np.linalg.LinAlgError) as e:
        flag(issues, "CORNER_SECTION", key, str(e), "REVIEW", t=t)
        return
    test["profile"] = p
    test["through_mm"] = samples
    kind = p["classification"]
    if kind == "unresolved":
        flag(issues, "CORNER_UNRESOLVED", key, p["reason"], "REVIEW", t=t)
    elif kind == "chamfer":
        flag(
            issues,
            "PROFILE_CHAMFER",
            key,
            "Check two physical shoulders and the intervening flat band separately. A single crease loses the width.",
            t=t,
        )
    elif kind != ("angular" if item["type"] == "hard_edge" else "rounded"):
        flag(
            issues,
            "PROFILE_MISMATCH",
            key,
            "Use the independently supported profile. Check a changing radius or a fading edge before changing the whole feature.",
            t=t,
            observed=kind,
        )
    elif kind == "rounded" and len(item["rails"]) >= 2:
        # The two tangent contacts must land on distinct spatial guides.
        pts = p["transition_mm"][[0, -1]]
        nearest = [closest(paths[k], pts)[0] for k in item["rails"] if k in paths]
        error = min(
            (max(a[0], b[1]) for i, a in enumerate(nearest) for j, b in enumerate(nearest) if i != j),
            default=None,
        )
        test["roll_contact_mm"] = error
        if error is None or error > item.get("edge_limit_mm", 4):
            flag(
                issues,
                "ROLL_PLACEMENT",
                key,
                "Move the two transition rails to the measured flank contacts.",
                t=t,
                mm=error,
            )


def audit(item, paths, ids, issues, *, require_profile=False):
    key = item["id"]
    rows = item.get("stations", [])
    findings = []
    marks = []
    if item["type"] == "soft_roll" and len(item["rails"]) < 2:
        flag(
            issues,
            "ROLL_NEEDS_BANKS",
            key,
            "Use separate guide curves at the start and end of the finite-radius transition.",
            "REVIEW",
        )
    for row in rows:
        direct = row.get("guide", item["rails"][0] if item.get("rails") else "")
        supported = set(row.get("views", []))
        if not (
            row.get("source")
            and row.get("evidence") in ("registered_section", "physical_measurement", "drawing_section")
            and len(supported) >= 2
            and supported <= ids
            and supported <= set(item.get("views", []))
        ):
            flag(
                issues,
                "FOLD_EVIDENCE",
                key,
                "Measure both banks in 3D from independent sources. Do not sample the proposed shell itself.",
                "REVIEW",
            )
        if direct not in paths or direct not in item["rails"]:
            flag(
                issues,
                "FOLD_PATH_MISSING",
                key,
                "Bind measured stations to the registered direct rail.",
                "REVIEW",
            )
            continue
        check(row["role"] in ("fit", "check"), "Set fit/check for section evidence")
        try:
            test = evaluate(paths[direct], row)
        except ValueError as exc:
            flag(issues, "FOLD_SECTION", key, str(exc))
            continue
        findings.append(test)
        if require_profile or "through_mm" in row:
            check_profile(item, row, paths, test, issues)
        if any(np.linalg.norm(test["xyz_mm"] - pos) < 1.0 for pos in marks):
            flag(
                issues,
                "REUSED_FOLD_SECTION",
                key,
                "Use physically distinct sections for fitting and checking.",
            )
        marks.append(test["xyz_mm"])
        if test["plane_wander_mm"] > test["plane_tolerance_mm"]:
            flag(
                issues,
                "OFF_STATION",
                key,
                "Re-measure both banks in the same normal section.",
                t=test["t"],
            )
        if test["angle_margin_deg"] < item.get("min_turn_margin_deg", 2.0):
            flag(
                issues,
                "FOLD_UNRESOLVED",
                key,
                "No resolved turn above measurement uncertainty. Keep this a hypothesis.",
                "REVIEW",
                t=test["t"],
                turn_deg=test["turn_deg"],
            )
        if item["type"] == "hard_edge" and (
            test["meeting_offset_mm"] is None or test["meeting_offset_mm"] > item.get("edge_limit_mm", 4)
        ):
            flag(
                issues,
                "EDGE_LOCATION",
                key,
                "Extrapolated bank tangents do not meet near the proposed hard edge. Check for a broad rolled band.",
                t=test["t"],
            )
    if (
        len(findings) < 3
        or not any(d["role"] == "check" for d in findings)
        or np.ptp([d["t"] for d in findings]) < 0.55
    ):
        flag(
            issues,
            "FOLD_COVERAGE",
            key,
            "Use separated sections near both ends and in the middle with a held check.",
            "REVIEW",
        )
    if len({np.sign(d["turn_signed_deg"]) for d in findings if abs(d["turn_signed_deg"]) > 1}) > 1:
        flag(
            issues,
            "FOLD_SIGN_CHANGE",
            key,
            "Check bank labels, fading feature or actual inflection before applying a crease.",
            "REVIEW",
        )
    return findings
