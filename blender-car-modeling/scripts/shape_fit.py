"""Named, bounded design corrections driven by the registered supporting profile.
Check views never enter the normal equations or the line search.
"""

import numpy as np
from body_sketch import vec, select, integer
from quality import check, flag
from shape_view import evaluate, reselect, scores
from shape_change import compare, residuals, warning
from shape_warp import apply, weight


def controls(moves):
    out = []
    check(isinstance(moves, list) and 0 < len(moves) <= 96, "Specify 1..96 local moves")
    for m in moves:
        check(
            set(m) <= {"name", "axis", "at", "radius", "mirror", "max_mm"},
            "Only named controls with at, axis, radius, mirror, max_mm",
        )
        a, r = vec(m["at"]), vec(m["radius"])
        j = m["axis"]
        limit = float(m["max_mm"])
        name = m["name"]
        mirror = m.get("mirror", True)
        check(
            isinstance(name, str) and name.strip() and not any(v["name"] == name for v in out),
            "Use unique control names",
        )
        check(
            j in ("X", "Y", "Z") and np.all(r > 0) and 0 < limit <= 300 and type(mirror) is bool,
            "Use X, Y or Z with positive support radii and a 0..300 mm bound",
        )
        check(not mirror or a[1] >= 0, "Specify mirrored controls on the +Y side")
        out.append(
            dict(
                name=name,
                axis=j,
                at=a.tolist(),
                radius=r.tolist(),
                mirror=mirror,
                max_mm=limit,
                applied_mm=0.0,
            )
        )
    return out


def guide_controls(rows, dimensions, rule):
    """Seed an artist's allowed degrees of freedom on the actual measured surfaces."""
    check(
        isinstance(rule, dict) and set(rule) <= {"from_guides", "max_mm", "radius", "limit", "spacing_mm"},
        "Use from_guides, max_mm and optionally radius, limit, spacing_mm",
    )
    chosen = rule.get("from_guides")
    check(
        isinstance(chosen, dict)
        and chosen
        and all(
            isinstance(name, str)
            and name
            and isinstance(axes, str)
            and axes
            and len(axes) == len(set(axes))
            and set(axes) <= set("XYZ")
            for name, axes in chosen.items()
        ),
        "Map each chosen guide feature to allowed axes such as XZ",
    )
    diameter = dimensions["diameter"]
    radius = vec(rule.get("radius", [1.48 * diameter, 1.15 * diameter, 0.87 * diameter]))
    spacing = float(rule.get("spacing_mm", 0.67 * diameter))
    limit = integer(rule.get("limit", 18), 1, 48)
    cap = float(rule["max_mm"])
    check(
        np.all(radius > 0) and np.isfinite(spacing) and spacing > 0 and 0 < cap <= 300,
        "Check guide move bounds",
    )
    # Ensure each name actually has guide evidence. Held rows never affect support selection or order.
    candidates = []
    seen = set()
    for row in rows:
        info = row["info"]
        name = info["feature"]
        if name not in chosen or info["use"] != "guide":
            continue
        for i, (p, e, s) in enumerate(zip(row["xyz"], row["err"], row["slope"])):
            seen.add(name)
            q = p.copy()
            q[1] = abs(q[1])
            demand = abs(e) * 1000 / row["cam"].size[0] / np.hypot(1.0, s)
            candidates.append((demand * np.sqrt(row["weight"]), name, info["view"], i, q))
    missing = sorted(set(chosen) - seen)
    check(not missing, "No measured guide support for " + ", ".join(missing))
    candidates.sort(key=lambda k: -k[0])
    moves = []
    placed = []
    for _, name, view, i, q in candidates:
        for axis in chosen[name]:
            if axis == "Y" and q[1] < 0.01:
                continue
            if any(a == axis and np.linalg.norm(p - q) < spacing for a, p in placed):
                continue
            moves.append(
                dict(
                    name=f"{len(moves) + 1} {view}/{name} {axis}",
                    at=q.round(4).tolist(),
                    radius=radius.tolist(),
                    axis=axis,
                    max_mm=cap,
                )
            )
            placed.append((axis, q))
            if len(moves) >= limit:
                return moves
    check(moves, "No eligible motion. A symmetric Y move cannot displace the centre line.")
    return moves


def equations(rows, field, robust, base, locked):
    controls = field["controls"]
    values, residuals = [], []
    for row in rows:
        if row["info"]["use"] != "guide" or not len(row["xyz"]):
            continue
        P = row["xyz"]
        cam = row["cam"]
        j = row["j"]
        slope = np.clip(row["slope"], -8.0, 8.0)
        # A moving edge also changes where the fixed scan intersects it.
        uv, _ = cam.project(P)
        g = []
        for axis in np.eye(3):
            shifted, _ = cam.project(P + 0.01 * axis)
            f = (shifted - uv) * 100.0
            g.append(f[:, j] - slope * f[:, 1 - j])
        A = []
        # Use the actual two supporting vertices including protected ends, even on a long cage edge.
        ids = row["ends"].ravel()
        active = ~locked[ids]
        for m in controls:
            k = "XYZ".index(m["axis"])
            weights = weight(base[ids], m["at"], m["radius"], field["dimensions"], k, m["mirror"]) * active
            a, b = weights.reshape(-1, 2).T
            A.append((a + (b - a) * row["fraction"]) * g[k])
        scale = 1000 / cam.size[0]
        e = row["err"] * scale
        w = np.sqrt(row["weight"] / len(row["marks"]) / (1 + (e / robust) ** 2) ** 0.5)
        values.append(np.stack(A, 1) * scale * w[:, None])
        residuals.append(e * w)
    check(values, "No measurable guide edge. Register the camera or define a matching part first.")
    return np.vstack(values), np.concatenate(residuals)


def loss(rows, robust):
    return sum(
        float(
            2
            * robust**2
            * np.sum(np.hypot(1.0, r["err"] * 1000 / r["cam"].size[0] / robust) - 1)
            * r["weight"]
            / len(r["marks"])
        )
        for r in rows
        if r["info"]["use"] == "guide"
    )


def _trial_points(base, field, mask):
    """Reuse stationary weights across line searches. Limit cached coefficients to 32 MiB."""
    controls = field["controls"]
    if len(base) * len(controls) > 4 * 1024**2:
        return lambda: apply(base, field, mask)
    coefficients = []
    for item in controls:
        axis = "XYZ".index(item["axis"])
        w = weight(base, item["at"], item["radius"], field["dimensions"], axis, item["mirror"])
        w[mask] = 0
        coefficients.append((axis, w))

    def trial():
        P = np.array(base, dtype=float, copy=True)
        for item, (axis, w) in zip(controls, coefficients):
            if item["applied_mm"]:
                P[:, axis] += w * item["applied_mm"]
        return P

    return trial


def _blocked(envelope, points, base, controls, increments, dimensions):
    """Hold only the local moves pushing an offending support the wrong way."""
    blocked = set()
    for v, axis, sign, face in envelope.blockers(points):
        for i, (m, step) in enumerate(zip(controls, increments)):
            if not step or "XYZ"[axis] != m["axis"]:
                continue
            w = weight(base[v:v+1], m["at"], m["radius"], dimensions, axis, m["mirror"])[0]
            if step * sign * w > 0:
                blocked.add(i)
                envelope.blocked.setdefault(face, set()).add(m["name"])
    return blocked


def _step_limit(base, current, proposed, distance, cap):
    """First contact with any vertex's motion sphere along this control step."""
    over = distance > cap + 1e-6
    if not over.any():
        return 1.0
    a = current[over] - base[over]
    delta = proposed[over] - current[over]
    # |a + t delta|^2 = cap^2. The current solution is feasible.
    dot = (a * delta).sum(1)
    length2 = (delta * delta).sum(1)
    slack = np.maximum(0.0, cap**2 - (a * a).sum(1))
    t = (np.sqrt(dot**2 + length2 * slack) - dot) / length2
    return float(np.clip(t.min(), 0.0, 1.0))


def _measure_trials(data, guide, controls, cap):
    """Only triangles within reach of Y=0 can switch sides in a bounded step."""
    if not any(m["axis"] == "Y" for m in controls) or not any(getattr(q[4], "sides", {}) for q in guide):
        return lambda p: evaluate(p, guide)
    tri = data["tri"]
    y = data["points"][tri, 1].mean(1)
    near = np.abs(y) <= cap + 1e-6
    boundary, signs = tri[near], np.sign(y[near])

    def measure(p):
        changed = np.any(np.sign(p[boundary, 1].mean(1)) != signs)
        return evaluate(p, reselect(dict(data, points=p), guide) if changed else guide)

    return measure


def correct(data, cases, start, moves, options, issues, dimensions, envelope=None):
    if isinstance(moves, dict):
        moves = guide_controls(start, dimensions, moves)
    check(set(options) <= {"rounds", "damping", "robust", "max_motion_mm", "lock"}, "Unknown fit option")
    rounds = integer(options.get("rounds", 4), 1, 12)
    damp = float(options.get("damping", 0.025))
    robust = float(options.get("robust", 8.0))
    cap = float(options.get("max_motion_mm", 100))
    check(
        np.isfinite([damp, robust, cap]).all() and damp > 0 and robust > 0 and 0 < cap <= 300,
        "Check fit limits",
    )
    locked = options.get("lock", [])
    check(isinstance(locked, list), "lock takes a list of part patterns")
    field = dict(
        schema="shape-moves/1",
        dimensions=dimensions,
        controls=controls(moves),
        lock=["role:wheel", *locked],
        max_motion_mm=cap,
    )
    fixed = select(data, field["lock"])
    mask = np.zeros(len(data["points"]), bool)
    mask[data["tri"][fixed[data["part"]]]] = True
    guide = [q for q in cases if q[3] == "guide"]
    used = [r for r in start if r["info"]["use"] == "guide"]
    base = data["points"]
    expected = np.array([m["max_mm"] for m in field["controls"]])
    offset = np.zeros(len(moves))
    rows = used
    current = base
    value = loss(rows, robust)
    costs = [round(value, 6)]
    final_move = 0.0
    displaced = _trial_points(base, field, mask)
    measure = _measure_trials(data, guide, field["controls"], cap)
    for _ in range(rounds):
        A, e = equations(rows, field, robust, base, mask)
        if len(costs) == 1:
            field["unobserved"] = [
                m["name"] for i, m in enumerate(field["controls"]) if np.linalg.norm(A[:, i]) < 1.0e-9
            ]
        accepted = False
        free = np.ones(len(moves), dtype=bool)
        # Try the full solve first. A protruding plate should not veto a separate
        # roof adjustment. Retry at most twice, retaining every physical bound.
        for _attempt in range(3):
            change = np.zeros_like(offset)
            prior = damp * np.eye(int(free.sum()))
            change[free] = np.linalg.lstsq(np.vstack((A[:, free], prior)), -np.r_[e, damp * offset[free]], rcond=None)[0]
            if np.linalg.norm(change) < 0.005:
                break
            blocked = set()
            for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625):
                trial = np.clip(offset + change * fraction, -expected, expected)
                for item, a in zip(field["controls"], trial):
                    item["applied_mm"] = float(a)
                P = displaced()
                distances = np.linalg.norm(P - base, axis=1)
                limit = _step_limit(base, current, P, distances, cap)
                if limit < 1.0:
                    if not limit:
                        continue
                    # Interpolate the clipped controls, so saved moves exactly replay the accepted step.
                    change = (trial - offset) * (limit / fraction)
                    trial = offset + change * fraction
                    for item, a in zip(field["controls"], trial):
                        item["applied_mm"] = float(a)
                    P = displaced()
                    distances = np.linalg.norm(P - base, axis=1)
                movement = float(distances.max())
                if movement > cap + 1e-6:
                    continue
                if envelope is not None and not envelope.fits(P):
                    if fraction == 0.0625:
                        blocked = _blocked(envelope, P, base, field["controls"], trial - offset, dimensions)
                    continue
                checked = measure(P)
                if any((a["ok"] & ~b["ok"]).any() for a, b in zip(rows, checked)):
                    continue
                candidate = loss(checked, robust)
                if candidate < value - 1.0e-7:
                    accepted = True
                    rows = checked
                    current = P
                    offset = trial
                    final_move = movement
                    value = candidate
                    costs.append(round(value, 6))
                    break
            if accepted or not blocked:
                break
            free[list(blocked)] = False
            if not free.any():
                break
        if not accepted:
            break
    for item, a in zip(field["controls"], offset):
        item["applied_mm"] = float(a)
    field.update(loss=costs, max_motion_observed_mm=round(final_move, 5), locked_points=int(mask.sum()))
    if len(costs) == 1:
        flag(
            issues,
            "FORM_UNCHANGED",
            "moves",
            "No improving step. Check the camera, guide coverage and local supports.",
            "REVIEW",
        )
    if field["unobserved"]:
        flag(
            issues,
            "FORM_UNOBSERVED",
            "moves",
            "Some directions have no support. Keep them free of assumed evidence.",
            "REVIEW",
            controls=field["unobserved"],
        )
    # A held side selection may change even if no guide uses a side filter.
    result = dict(data, points=current)
    lateral = any(m["axis"] == "Y" and m["applied_mm"] for m in field["controls"])
    end = evaluate(current, reselect(result, cases) if lateral else cases)
    for before, after in zip(start, end):
        if before["info"]["use"] != "check":
            continue
        a, b = before["info"], after["info"]
        local = warning(compare(residuals(before), residuals(after), after))
        if (
            local
            or a["missed"] < b["missed"]
            or (a["state"] == "IN_BUDGET" and b["state"] == "OUTSIDE")
            or (b.get("p95", 0) > a.get("p95", 0) + max(1.0, a.get("budget", 0) * 0.25))
        ):
            flag(
                issues,
                "FORM_CHECK_WORSE",
                a["view"] + "/" + a["feature"],
                "The proposal worsened a held observation. Preserve the input and inspect both views.",
                "REVIEW",
                view=a["view"],
                previous=a.get("p95"),
                proposed=b.get("p95"),
                **local,
            )
    field.update(guide_after=scores(rows).get("guide"))
    return result, end, field
