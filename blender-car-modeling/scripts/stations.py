"""Match open 3D guide networks by ordered events and allocate whole quad spans."""

import numpy as np
from quality import check, array
from curve_math import closest


def cubic(t, data, x):
    """Shape-preserving cubic for a strictly monotone station axis. No extrapolation."""
    y = np.asarray(data, float)
    t = np.asarray(t, float)
    x = np.asarray(x, float)
    check(
        len(t) >= 2 and np.all(np.diff(t) > 1.0e-10) and len(t) == len(y),
        "Station parameters must strictly increase.",
    )
    check(
        x.min() >= t[0] - 1.0e-8 and x.max() <= t[-1] + 1.0e-8,
        "Observation outside guide range",
    )
    shape = y.shape[1:]
    y = y.reshape(len(t), -1)
    h = np.diff(t)
    d = np.diff(y, axis=0) / h[:, None]
    slope = np.zeros_like(y)
    for end, a, b in [(0, 0, 1), (-1, -1, -2)]:
        q = d[a] if len(d) == 1 else ((2 * h[a] + h[b]) * d[a] - h[a] * d[b]) / (h[a] + h[b])
        slope[end] = np.where(q * d[a] <= 0, 0, np.sign(q) * np.minimum(abs(q), 3 * abs(d[a])))
    for j in range(1, len(t) - 1):
        a, b = d[j - 1], d[j]
        w0, w1 = 2 * h[j] + h[j - 1], h[j] + 2 * h[j - 1]
        np.divide((w0 + w1) * a * b, w0 * b + w1 * a, where=a * b > 0, out=slope[j])
    i = np.clip(np.searchsorted(t, x, side="right") - 1, 0, len(t) - 2)
    dx = h[i, None]
    u = (x - t[i])[:, None] / dx
    v = (
        (1 + 2 * u) * (1 - u) ** 2 * y[i]
        + u * (1 - u) ** 2 * dx * slope[i]
        + u * u * (3 - 2 * u) * y[i + 1]
        + u * u * (u - 1) * dx * slope[i + 1]
    )
    return v.reshape((len(x),) + shape)


def prepare_guide(g, points, original_count):
    p = array(points, (None, 3), "3D stations")
    ds = np.linalg.norm(np.diff(p, axis=0), axis=1)
    check(len(p) >= 2 and min(ds) > 1e-6, "Coincident or missing source samples")
    s = np.r_[0, np.cumsum(ds)]
    s /= s[-1]
    anchors = {}
    for name, anchor in g.get("landmarks", {}).items():
        if "index" in anchor:
            idx = anchor["index"]
            check(
                "curve" not in g and isinstance(idx, int) and 0 < idx < len(p) - 1,
                "Use arc fraction or xyz_mm for Blender curves",
            )
            u = s[idx]
        elif "xyz_mm" in anchor:
            v = array(anchor["xyz_mm"], (3,), "landmark")
            dist, q, t = closest(p, [v])
            check(dist[0] <= anchor.get("tol_mm", 1.0), "Landmark off guide: " + name)
            u = np.interp(t[0], np.linspace(0, 1, len(p)), s)
        else:
            u = float(anchor["arc"])
        check(0 < u < 1, "Landmarks must be interior to the open rail")
        anchors[name] = float(u)
    if g.get("reverse", False):
        p = p[::-1]
        s = 1 - s[::-1]
        anchors = {k: 1 - v for k, v in anchors.items()}
    return dict(p=p, s=s, marks=anchors, count=original_count)


def sample(g, u):
    return np.column_stack([np.interp(u, g["s"], x) for x in g["p"].T])


def redistribute(guides, config, cols):
    names = list(config.get("landmark_order", []))
    check(len(names) == len(set(names)), "Duplicate semantic stations")
    knots = []
    scores = []
    revs = []
    for j, g in enumerate(guides):
        check(
            set(names) == set(g["marks"]),
            "Missing or extra shared landmarks on guide " + str(j),
        )
        f = np.array([0.0, *[g["marks"][k] for k in names], 1.0])
        check(
            np.all(np.diff(f) > 1e-6),
            "Reversed or shuffled landmarks. Set reverse on the corresponding guide.",
        )
        knots.append(f)
        span = []
        for a, b in zip(f[:-1], f[1:]):
            p = sample(g, np.linspace(a, b, 101))
            seg = np.diff(p, axis=0)
            lengths = np.linalg.norm(seg, axis=1)
            v = seg / np.maximum(lengths[:, None], 1e-12)
            turn = np.arccos(np.clip(np.sum(v[:-1] * v[1:], axis=1), -1, 1)).sum()
            span.append(float(lengths.sum() * (1 + min(turn, 3.0) * 0.4)))
        scores.append(span)
        if j:
            p0 = guides[j - 1]["p"][[0, -1]]
            p1 = g["p"][[0, -1]]
            direct = np.linalg.norm(p0 - p1, axis=1).sum()
            reverse = np.linalg.norm(p0 - p1[::-1], axis=1).sum()
            if reverse < direct * 0.75:
                revs.append(j)
    check(
        not revs,
        "Likely reversed guide(s) " + str(revs) + ". Verify endpoints before setting reverse.",
    )
    if names:
        check(
            not any("correspondence" in g for g in config["guides"]),
            "Choose landmarks or manual correspondence, not both",
        )
    k = len(names) + 1
    check(cols >= k + 1, "Too few columns for the common stations")
    score = np.max(scores, axis=0)
    count = np.ones(k, int)
    for _ in range(cols - 1 - k):
        count[np.argmax(score / (count + 0.5))] += 1
    events = np.r_[0, np.cumsum(count)]
    uknots = events / (cols - 1)
    canonical = np.median(knots, axis=0)
    # Physical section locations stay fixed as the column budget changes.
    uu = np.linspace(0.0, 1.0, 1025)
    physical = cubic(uknots, canonical, uu)
    lines = []
    for j, g in enumerate(guides):
        if "correspondence" in config["guides"][j]:
            q = array(config["guides"][j]["correspondence"], (None, 2), "correspondence")
            check(
                np.all(np.diff(q, axis=0) > 0) and np.allclose(q[[0, -1]], [[0, 0], [1, 1]]),
                "Nonmonotone correspondence",
            )
            raw = cubic(q[:, 0], q[:, 1], physical)
        else:
            raw = cubic(canonical, knots[j], physical)
        lines.append(sample(g, raw))
    return (
        np.array(lines),
        physical,
        dict(
            source_counts=[g["count"] for g in guides],
            columns=cols,
            edges_per_segment=count,
            landmark_columns=dict(zip(names, events[1:-1])),
            physical_parameters=dict(zip(names, canonical[1:-1])),
            input_arc_positions=knots,
        ),
    )


def boundary_plan(spec):
    """An existing seam must share count and order. Never silently weld unequal boundaries."""
    names = spec["landmark_order"]
    counts = []
    for boundary in spec["boundaries"]:
        n = boundary["vertices"]
        check(
            len(n) == len(set(n)) and len(n) >= 2,
            "Use an ordered open chain of unique vertices",
        )
        marks = boundary["landmarks"]
        check(set(marks) == set(names), "Each boundary must carry the same named events")
        indices = [0, *[n.index(marks[k]) for k in names], len(n) - 1]
        check(min(np.diff(indices)) >= 1, "Anchor order or endpoint is inconsistent")
        counts.append(np.diff(indices))
    target = np.max(counts, axis=0)
    return dict(
        counts=np.array(counts),
        target_edges=target,
        required_splits=target - counts,
        compatible=bool(np.all(target == counts)),
        total_vertices=int(1 + sum(target)),
    )
