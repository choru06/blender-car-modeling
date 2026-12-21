"""Read-only measurements on the saved 3D guide samples (millimetres)."""

import numpy as np
from quality import array, check, flag, project
from curve_math import join_check


def segments(points, span=(0, 1), side=None):
    """Clip the geometry in 3D before projection. Stations are fractions of spatial arc length."""
    p = array(points, (None, 3), "spatial path")
    length = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(length)]
    check(s[-1] > 0.001, "Degenerate 3D path")
    s /= s[-1]
    lo, hi = array(span, (2,), "span")
    check(0 <= lo <= hi <= 1, "Expected an ordered arc interval in [0,1]")
    a, b = s[:-1].copy(), s[1:].copy()
    start, end = np.maximum(a, lo), np.minimum(b, hi)
    delta = np.maximum(b - a, 1e-15)
    if side == "across":
        check(physical_side(p) == "across", "Use across only for a single transverse curve")
    elif side is not None:
        check(
            side in ("positive", "negative", "center"), "Use physical Y side positive, negative or center"
        )
        # Do not infer the intended side from the projected x or from a name suffix.
        y = p[:, 1]
        bounds = {
            "positive": [(1.0, 0.001)],
            "negative": [(-1.0, 0.001)],
            "center": [(-1.0, -2.0), (1.0, -2.0)],
        }
        for sign, threshold in bounds[side]:
            ya = sign * y[:-1] - threshold
            yb = sign * y[1:] - threshold
            cross = a + delta * np.divide(-ya, yb - ya, out=np.zeros_like(ya), where=(yb != ya))
            start = np.where((ya < 0) & (yb >= 0), np.maximum(start, cross), start)
            end = np.where((ya >= 0) & (yb < 0), np.minimum(end, cross), end)
            end[(ya < 0) & (yb < 0)] = -1
    use = (end >= start) & (length > 1e-9)
    check(use.any(), "No geometry within the requested side and span")

    def at(t):
        return p[:-1][use] + ((t - a) / delta)[use, None] * np.diff(p, axis=0)[use]

    return at(start), at(end), start[use], end[use]


def nearest(A, B, q):
    d = B - A
    u = np.clip(((q - A) * d).sum(axis=1) / np.maximum((d * d).sum(axis=1), 1.0e-16), 0, 1)
    gap = np.linalg.norm(A + u[:, None] * d - q, axis=1)
    i = int(gap.argmin())
    return i, u[i], gap[i]


def physical_side(points, tol=2.0):
    y = np.asarray(points)[:, 1]
    pos, neg = y.max() > tol, y.min() < -tol
    return "across" if pos and neg else "positive" if pos else "negative" if neg else "center"


def check_side(name, points, intent, issues, severity="FAIL"):
    side = physical_side(points)
    if intent == "paired" and side in ("across", "center"):
        flag(
            issues,
            "MIRROR_CROSSING",
            name,
            "A mirrored half must stay on one physical side. Check control overshoot or use one unmirrored transverse path.",
            severity,
            min_y_mm=float(min(points[:, 1])),
            max_y_mm=float(max(points[:, 1])),
        )
    elif intent in ("positive", "negative") and side != intent:
        flag(
            issues,
            "GUIDE_WRONG_SIDE",
            name,
            "Check the entire saved 3D curve against the declared Y side.",
            severity,
            expected=intent,
            actual=side,
        )
    return side


def audit_shape(curves, bindings, issues):
    """Uniform spatial sampling makes the diagnostics independent of control counts."""
    from scipy.spatial import cKDTree

    shapes = {}
    for name, r in curves.items():
        p = np.asarray(r["points_mm"], float)
        intent = bindings.get(name, {}).get("side")
        side = check_side(name, p, intent, issues, "REVIEW")
        length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        total = length[-1]
        record = dict(side=side, length_mm=total)
        shapes[name] = record
        if r["cyclic"] and np.linalg.norm(p[0] - p[-1]) > 0.05:
            flag(issues, "DRAFT_LOOP_GAP", name, "Check actual closure in the saved file.", "REVIEW")
        if total < 0.1 or np.min(np.diff(length)) < 1e-6:
            flag(
                issues,
                "DRAFT_COLLAPSE",
                name,
                "Check coincident controls and collapsed handles.",
                "REVIEW",
            )
        if total < 8:
            continue
        samples = np.linspace(
            0.0, total, min(30001, int(np.ceil(total / 0.7)) + 1), endpoint=not r["cyclic"]
        )
        q = np.stack([np.interp(samples, length, coords) for coords in p.T], axis=1)
        # Check non-neighbor spatial returns, including the wrap-around of a genuine loop.
        distance, idx = cKDTree(q).query(q, k=7, distance_upper_bound=1.0)
        i, j = np.where(distance < 1.0)
        other = idx[i, j]
        away = np.abs(samples[other] - samples[i])
        if r["cyclic"]:
            away = np.minimum(away, total - away)
        found = np.flatnonzero(away > 8.0)
        if len(found):
            k = found[np.argmin(distance[i[found], j[found]])]
            record["return_mm"] = float(distance[i[k], j[k]])
            flag(
                issues,
                "DRAFT_SELF_RETURN",
                name,
                "Check folds, reversals or nearly intersecting spans in 3D.",
                "REVIEW",
                stations=[float(samples[t] / total) for t in (i[k], other[k])],
                mm=record["return_mm"],
            )
        step = max(1, int(round(3.0 / samples[1])))
        a = q - np.roll(q, step, axis=0)
        b = np.roll(q, -step, axis=0) - q
        ang = np.degrees(
            np.arccos(
                np.clip(
                    (a * b).sum(axis=1)
                    / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-14),
                    -1,
                    1,
                )
            )
        )
        if not r["cyclic"]:
            ang[:step] = ang[-step:] = 0
        worst = int(np.argmax(ang))
        record["peak_turn_deg"] = float(ang[worst])
        if ang[worst] > 36:
            flag(
                issues,
                "DRAFT_TURN",
                name,
                "Inspect this short turn in 3D. Preserve a measured sharp corner.",
                "REVIEW",
                degrees=record["peak_turn_deg"],
                station=float(samples[worst] / total),
                xyz_mm=q[worst],
            )
    return shapes


def shared_joins(rows):
    """Only identical physical track endpoints imply a join. Never snap arbitrary neighbors."""
    nodes = {}
    for row in rows:
        if row.get("closed") or not row.get("run_ids"):
            continue
        for clone in (False, True) if row.get("mirror") else (False,):
            name = row["id"] + ((".opposite" if clone else ".direct") if row.get("mirror") else "")
            for i, end in [(0, "start"), (-1, "end")]:
                nodes.setdefault((row["run_ids"][i], clone), []).append(name + ":" + end)
    return [dict(a=ends[0], b=other, type="corner") for ends in nodes.values() for other in ends[1:]]


def contact(points, P, pixel, side, span=(0.0, 1.0)):
    """Return an error against the requested physical path, never its closest sibling."""
    check(side is not None, "Specify a physical Y side")
    a, b, s, t = segments(points, span, side)
    A, B = project(P, a * 0.001), project(P, b * 0.001)
    i, v, error = nearest(A, B, array(pixel, (2,), "observed pixel"))
    za, zb = (np.array([a[i], b[i]]) * 0.001) @ P[2, :3] + P[2, 3]
    f = v * za / ((1 - v) * zb + v * za)
    q = A[i] + v * (B[i] - A[i])
    return dict(
        error_px=error,
        projection_px=q,
        delta_px=q - pixel,
        station=s[i] + f * (t[i] - s[i]),
        xyz_mm=a[i] + f * (b[i] - a[i]),
        at_limit=bool(
            abs(s[i] + f * (t[i] - s[i]) - span[0]) < 1e-7
            or abs(s[i] + f * (t[i] - s[i]) - span[1]) < 1e-7
        ),
    )


def paired_joins(curves, joins):
    """Expand explicit paired IDs, never mirror a measurement or infer an asymmetric contact."""

    def other(label):
        name, sep, where = label.partition(":")
        for a, b in ((".direct", ".opposite"), (".Yp", ".Yn")):
            if name.endswith(a) and name[: -len(a)] + b in curves:
                return name[: -len(a)] + b + sep + where
        return None

    claimed = {
        (j.get("a"), j.get("b"))
        for j in joins
        if isinstance(j, dict) and isinstance(j.get("a"), str) and isinstance(j.get("b"), str)
    }
    for j in joins:
        yield j
        if (
            not isinstance(j, dict)
            or j.get("single_side")
            or not all(isinstance(j.get(k), str) for k in ("a", "b"))
        ):
            continue
        a, b = other(j["a"]), other(j["b"])
        if a and not b and j.get("type") == "branch" and j.get("mirror_span") is not None:
            b = j["b"]
        if not a or not b or (a, b) in claimed or (b, a) in claimed:
            continue
        claimed.add((a, b))
        twin = dict(j, a=a, b=b, inferred_pair=True)
        if "mirror_span" in j:
            twin["span"] = j["mirror_span"]
        yield twin


def audit_joins(curves, joins, issues):
    """Inspect declared endpoint pairs and endpoint-to-interior joins on the reopened file."""
    paths = {k: np.asarray(v["points_mm"], float) * 0.001 for k, v in curves.items()}
    records = []
    for j in paired_joins(curves, joins):
        pos = str(j.get("a", "?")) + " / " + str(j.get("b", "?")) if isinstance(j, dict) else "join"
        try:
            checks = []
            limit = float(j.get("gap_mm", 2))
            check(0 < limit < 100, "Invalid join tolerance in mm")
            if j.get("type") == "branch":
                name, which = j["a"].rsplit(":", 1)
                if which == "station":
                    u = float(j["station"])
                    q = segments(curves[name]["points_mm"], [u, u])[0][0]
                else:
                    check(
                        which in ("start", "end") and not curves[name]["cyclic"],
                        "Use a:station and an explicit station value for closed loops",
                    )
                    q = paths[name][0 if which == "start" else -1] * 1000
                a, b, s, t = segments(curves[j["b"]]["points_mm"], j["span"])
                i, f, gap = nearest(a, b, q)
                rec = dict(
                    pair=pos,
                    station=s[i] + f * (t[i] - s[i]),
                    gap_mm=gap,
                    xyz_mm=q,
                    nearest_mm=a[i] + f * (b[i] - a[i]),
                )
                if gap > limit:
                    flag(
                        checks,
                        "JUNCTION_GAP",
                        pos,
                        "Verify the branch against its receiving span in 3D.",
                        mm=gap,
                    )
            else:
                check(
                    not any(curves[j[k].rsplit(":", 1)[0]]["cyclic"] for k in ("a", "b")),
                    "Use a branch span for a closed receiving loop",
                )
                check(0 < float(j.get("deg", 5)) <= 180, "Invalid tangent limit")
                rec = join_check(j, paths, dict(gap_mm=limit, tangent_deg=5), checks)
            for item in checks:
                issues.append(dict(item, severity="REVIEW"))
            records.append(
                dict(
                    rec,
                    type=j["type"],
                    limit_mm=limit,
                    needs_review=bool(checks),
                    inferred_pair=bool(j.get("inferred_pair")),
                )
            )
        except (ValueError, KeyError, TypeError, AttributeError, IndexError) as e:
            flag(
                issues,
                "DRAFT_JUNCTION",
                pos,
                "Check names, endpoints and station range. " + str(e),
                "REVIEW",
            )
    return sorted(records, key=lambda x: -x["gap_mm"])
