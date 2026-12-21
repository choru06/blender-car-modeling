"""3D cubic B-spline fit, arc diagnostics and native Bezier sampling."""

import numpy as np
from quality import array, check, angle, flag


def basis(n, t, closed=False):
    """Uniform cubic with linear ends for open Catmull-Clark boundary curves."""
    t = np.clip(np.asarray(t, float), 0.0, 1.0)
    v = t * (n if closed else n - 1)
    j = np.minimum(v.astype(int), n - 1 if closed else n - 2)
    a = (v - j)[:, None]
    e = np.eye(n)
    p = np.vstack((e[-1], e, e[:2])) if closed else np.vstack((2 * e[0] - e[1], e, 2 * e[-1] - e[-2]))
    return (
        (1 - a) ** 3 * p[j]
        + (4 - 6 * a * a + 3 * a**3) * p[j + 1]
        + (1 + 3 * a + 3 * a * a - 3 * a**3) * p[j + 2]
        + a**3 * p[j + 3]
    ) / 6


def fit(points, tol, closed=False, maxcv=16, directions=None):
    """Return first sufficiently accurate model. Never change the caller's tolerance."""
    points = array(points, (None, 3), "rail")
    check(len(points) >= (4 if closed else 2), "Too few marks")
    pts = np.vstack((points, points[0])) if closed else points
    lengths = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    check(
        min(lengths) > 1e-6,
        "Adjacent marks coincide. Remove duplicates and do not repeat the closing point.",
    )
    ts = np.r_[0, np.cumsum(lengths)] / sum(lengths)
    low = 4 if closed else min(3, len(pts))
    if directions:
        check(not closed and set(directions) <= {"start", "end"}, "Tangents require open spans")
        low = max(low, 4 if len(directions) > 1 else 3)
    check(
        isinstance(maxcv, int) and low <= maxcv <= 128 and 0 < tol < 1,
        "Invalid control budget or tolerance",
    )
    for n in range(low, min(len(points) * 3, maxcv) + 1):
        B = basis(n, ts, closed)
        D = np.diff(np.eye(n), n=2, axis=0)
        if closed:
            D = np.roll(np.eye(n), -1, 0) + np.roll(np.eye(n), 1, 0) - 2 * np.eye(n)
        A = np.vstack((B, 0.025 * D))
        Y = np.vstack((pts, np.zeros((len(D), 3))))
        if closed:
            c = np.linalg.lstsq(A, Y, rcond=None)[0]
        elif directions:
            # Eliminate endpoint-adjacent variables in the tangent plane. Each
            # constrained handle retains a free positive extent, with no penalty
            # weight competing against the required direction.
            seed = np.zeros((n, 3))
            seed[0], seed[-1] = pts[0], pts[-1]
            free = []
            extents = []
            for k in range(1, n - 1):
                end = (
                    "start"
                    if k == 1 and "start" in directions
                    else "end"
                    if k == n - 2 and "end" in directions
                    else None
                )
                if end:
                    v = array(directions[end], (3,), "tangent")
                    check(abs(np.linalg.norm(v) - 1) < 1.0e-5, "Use unit tangents")
                    seed[k] = seed[0 if end == "start" else -1]
                    extents.append(len(free))
                    free.append((k, v if end == "start" else -v))
                else:
                    free.extend((k, v) for v in np.eye(3))
            design = np.column_stack([(A[:, k, None] * v).ravel() for k, v in free])
            sol = np.linalg.lstsq(design, (Y - A @ seed).ravel(), rcond=None)[0]
            check(np.all(sol[extents] > 0), "Tangent orientation conflicts with measured span")
            c = seed.copy()
            for (k, v), step in zip(free, sol):
                c[k] += v * step
        else:
            c = np.zeros((n, 3))
            c[0] = pts[0]
            c[-1] = pts[-1]
            c[1:-1] = np.linalg.lstsq(A[:, 1:-1], Y - A @ c, rcond=None)[0]
        if max(np.linalg.norm(B @ c - pts, axis=1)) <= tol * 0.93:
            break
    return c, ts[: len(points)]


def bezier_samples(points, left, right, closed, steps=32):
    """points/left/right are evaluated world positions of actual Blender handles."""
    n = len(points) if closed else len(points) - 1
    t = np.arange(steps)[None, :, None] / steps
    a = points[:n, None]
    b = right[:n, None]
    c = np.roll(left, -1, axis=0)[:n, None]
    d = np.roll(points, -1, axis=0)[:n, None]
    xyz = (1 - t) ** 3 * a + 3 * t * (1 - t) ** 2 * b + 3 * (1 - t) * t * t * c + t**3 * d
    return np.vstack((xyz.reshape(-1, 3), d[-1]))


def interp(path, t):
    tau = np.linspace(0.0, 1.0, len(path))
    return np.column_stack([np.interp(t, tau, path[:, k]) for k in range(3)])


def closest(path, points):
    """Point to polyline distance with clamped segment projection."""
    u = path[:-1]
    d = np.diff(path, axis=0)
    den = np.maximum((d * d).sum(1), 1.0e-16)
    dist = []
    foot = []
    idx = []
    for p in points:
        t = np.clip(((p - u) * d).sum(1) / den, 0.0, 1.0)
        q = u + t[:, None] * d
        ds = np.linalg.norm(p - q, axis=1)
        k = int(np.argmin(ds))
        dist.append(ds[k])
        foot.append(q[k])
        idx.append((k + t[k]) / len(d))
    return np.array(dist), np.array(foot), np.array(idx)


def by_length(path, n):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    check(s[-1] > 1e-7, "Collapsed curve")
    return np.column_stack([np.interp(np.linspace(0, s[-1], n), s, path[:, k]) for k in range(3)])


def detect_shape(name, path, ctrl, closed, cfg, issues):
    """Inspect space between marks. Use thresholds for review, never as proof of design intent."""
    path = array(path, (None, 3), name)
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    length = float(np.sum(lengths))
    if length < 1.0e-6 or min(lengths) < 1.0e-9:
        flag(
            issues,
            "COLLAPSED_SPAN",
            name,
            "Separate coincident handles or delete repeated stations.",
        )
        return {}
    p = by_length(path, int(np.clip(length / 0.006, 25, 650)))
    if closed:
        p = np.vstack([p[-2], p, p[1]])
    tangent = np.diff(p, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-12)
    cos = (tangent[1:] * tangent[:-1]).sum(1)
    theta = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    worst = int(np.argmax(theta))
    if theta[worst] > cfg["max_jump_deg"]:
        flag(
            issues,
            "CURVE_KINK",
            name,
            "Review the sharpest turn. Split deliberate corners into distinct rails.",
            "FAIL" if theta[worst] > 65.0 else "REVIEW",
            degrees=theta[worst],
            xyz_m=p[worst + 1],
        )
    # Resolves inflections between anchors without penalizing a smooth, broad change of direction.
    curvature = np.diff(tangent, axis=0)
    k = np.linalg.norm(curvature, axis=1)
    unit = curvature / np.maximum(k[:, None], 1e-12)
    changes = np.where(((unit[:-1] * unit[1:]).sum(1) < -0.45) & (theta[:-1] + theta[1:] > 0.35))[0]
    if len(changes) >= 3:
        flag(
            issues,
            "CURVE_WOBBLE",
            name,
            "Re-space controls and verify curvature reversal against another view.",
            "REVIEW",
            changes=len(changes),
            xyz_m=p[changes[0] + 1],
        )
    # A short bend can loop back near another nonadjacent arc even when endpoints are perfect.
    path2 = path if len(path) < 650 else by_length(path, 650)
    dist = np.linalg.norm(np.diff(path2, axis=0), axis=1)
    s = np.r_[0, np.cumsum(dist)]
    delta = abs(s[:, None] - s)
    if closed:
        delta = np.minimum(delta, s[-1] - delta)
    d2 = np.zeros(delta.shape)
    for col in path2.T:
        d2 += (col[:, None] - col) ** 2
    d2[delta < max(0.008, 0.025 * length)] = np.inf
    i, j = np.unravel_index(np.argmin(d2), d2.shape)
    if d2[i, j] < 0.002**2:
        flag(
            issues,
            "POSSIBLE_LOOP",
            name,
            "Inspect a near self-intersection in 3D. Check ordering and hidden points.",
            "REVIEW",
            xyz_m=path2[i],
            distance_mm=1000 * np.sqrt(d2[i, j]),
        )
    polygon = np.vstack([ctrl, ctrl[0]]) if closed else ctrl
    chord = np.linalg.norm(np.diff(polygon, axis=0), axis=1)
    ratio = max(chord) / max(1e-12, min(chord))
    if ratio > cfg["max_control_ratio"]:
        flag(
            issues,
            "CONTROL_SPACING",
            name,
            "Inspect uneven control spacing and short handles.",
            "REVIEW",
            ratio=ratio,
        )
    return dict(
        length_mm=length * 1000,
        max_turn_deg=max(theta),
        control_ratio=ratio,
        sharp_reversals=len(changes),
    )


def join_check(spec, paths, cfg, issues):
    def segment(text):
        name, where = text.rsplit(":", 1)
        check(where in ("start", "end") and name in paths, "Unknown endpoint " + text)
        return paths[name] if where == "start" else paths[name][::-1]

    a, b = segment(spec["a"]), segment(spec["b"])
    gap = np.linalg.norm(a[0] - b[0]) * 1000
    direction = angle(a[0] - a[1], b[1] - b[0])
    name = spec["a"] + " / " + spec["b"]
    if gap > spec.get("gap_mm", cfg["gap_mm"]):
        flag(
            issues,
            "JUNCTION_GAP",
            name,
            "Use one shared physical endpoint for both paths.",
            mm=gap,
            xyz_m=a[0],
        )
    check(spec["type"] in ("corner", "tangent"), "Expected corner or tangent joint")
    if spec["type"] == "tangent" and direction > spec.get("deg", cfg["tangent_deg"]):
        flag(
            issues,
            "JUNCTION_TANGENT",
            name,
            "Align the first two controls on both sides of the join.",
            degrees=direction,
            xyz_m=a[0],
        )
    return dict(pair=name, gap_mm=gap, tangent_error_deg=direction)
