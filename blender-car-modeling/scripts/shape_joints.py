"""Read-only checks on declared pairs of ordered body_sketch borders, in mm."""

import numpy as np

from quality import check, flag


def inspect(data, sketch, joints, issues):
    """Measure the final packed points, including any proposed moves or owner overrides."""
    if joints is None or joints == {}:
        return {}
    check(isinstance(joints, dict), "Name each joint in a joints object")
    check(
        isinstance(sketch, dict)
        and "patches" in sketch
        and data is not None
        and {"points", "quads", "quad_part", "names", "owners"} <= set(data),
        "Joints require a body_sketch and its ordered quad pack",
    )
    points, quads, groups, names, owners = (
        data[k] for k in ("points", "quads", "quad_part", "names", "owners")
    )
    parts = {name: i for i, name in enumerate(names)}
    sizes = {}
    for patch in sketch["patches"]:
        name = patch["name"]
        sizes[name] = patch.get("u", 24), patch.get("v", 8)
        if patch.get("mirror", True):
            sizes[name + "~"] = sizes[name]

    def border(ref, smooth):
        check(
            isinstance(ref, list)
            and len(ref) == 2
            and isinstance(ref[0], str)
            and ref[1] in ("bottom", "top", "left", "right"),
            "Use [patch name, bottom/top/left/right] for each joint border",
        )
        name, side = ref
        check(name in sizes and name in parts, "Unknown sketch patch " + name)
        i = parts[name]
        u, v = sizes[name]
        lo, hi = np.searchsorted(groups, [i, i + 1])
        check(hi - lo == u * v, name + ": sketch and packed grid counts differ")
        q = quads[lo:hi]
        start = int(q[0].min())
        ids = np.arange(start, start + (u + 1) * (v + 1)).reshape(v + 1, u + 1)
        flipped = q[0, 0] != start
        check(
            start >= 0
            and ids[-1, -1] < len(points)
            and np.array_equal(
                q[:, ::-1] if flipped else q, ids[:-1, :-1].reshape(-1, 1) + [0, 1, u + 2, u + 1]
            ),
            name + ": expected body_sketch grid order and winding",
        )
        if side in ("left", "right"):
            ids = ids.T
        if side in ("top", "right"):
            ids = ids[::-1]
        p = points[ids[0]]
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        check(np.isfinite(s[-1]) and np.all(np.diff(s) > 1e-9), name + ": collapsed or invalid border")
        s /= s[-1]
        n = None
        if smooth:
            # First inward row and along-border tangent. Respect actual winding even on mirrors.
            n = np.cross(np.gradient(p, s, axis=0), points[ids[1]] - p)
            if flipped != (side in ("top", "left")):
                n = -n
            length = np.linalg.norm(n, axis=1)
            check(np.isfinite(length).all() and np.all(length > 1e-9), name + ": undefined border normal")
            n /= length[:, None]
        return s, p, n, str(owners[i])

    def sample(t, s, xyz):
        return np.column_stack([np.interp(t, s, col) for col in xyz.T])

    report = {}
    for name, spec in joints.items():
        check(
            isinstance(name, str)
            and name.strip()
            and isinstance(spec, dict)
            and {"a", "b", "tol_mm"}
            <= set(spec)
            <= {"a", "b", "tol_mm", "gap_mm", "owners", "max_normal_deg"},
            "Name each joint and provide a, b, tol_mm and optional gap_mm, owners, max_normal_deg",
        )
        a, b = spec["a"], spec["b"]
        tol, gap, rule = spec["tol_mm"], spec.get("gap_mm", 0), spec.get("owners")
        smooth = "max_normal_deg" in spec
        limit = spec.get("max_normal_deg", 0)
        check(
            a != b and rule in (None, "same", "different"),
            name + ": use distinct borders and same/different owners",
        )
        check(
            all(type(x) in (float, int) and 0 <= x < float("inf") for x in (tol, gap, limit))
            and limit <= 180,
            name + ": use finite nonnegative mm and 0..180 degrees",
        )
        check(
            not smooth or (gap == 0 and rule != "different"),
            name + ": compare normals only on continuous skin",
        )
        sa, pa, na, oa = border(a, smooth)
        sb, pb, nb, ob = border(b, smooth)
        reverse = (pa[-1] - pa[0]) @ (pb[-1] - pb[0]) < 0
        if reverse:
            sb, pb = 1 - sb[::-1], pb[::-1]
            if smooth:
                nb = nb[::-1]

        # Between successive knots the relative displacement is linear. Its norm
        # peaks at a knot but can dip below the requested clearance inside a span.
        t = np.union1d(sa, sb)
        x, y = sample(t, sa, pa), sample(t, sb, pb)
        d = x - y
        step = np.diff(d, axis=0)
        f = np.clip(-np.sum(d[:-1] * step, axis=1) / np.maximum(np.sum(step * step, axis=1), 1e-30), 0, 1)
        g = np.linalg.norm(d, axis=1)
        low = np.linalg.norm(d[:-1] + f[:, None] * step, axis=1)
        i, j = int(g.argmax()), int(low.argmin())
        wide = g[i] - gap >= gap - low[j]
        worst = t[i] if wide else t[j] + f[j] * (t[j + 1] - t[j])
        actual = float(g[i] if wide else low[j])
        error = abs(actual - gap)

        def location(s):
            return dict(
                s=round(float(s), 8),
                a_mm=sample([s], sa, pa)[0].round(5).tolist(),
                b_mm=sample([s], sb, pb)[0].round(5).tolist(),
            )

        row = dict(
            a=a,
            b=b,
            reversed=bool(reverse),
            owners=[oa, ob],
            gap_mm=gap,
            tol_mm=tol,
            min_gap_mm=float(low[j]),
            max_gap_mm=float(g[i]),
            max_error_mm=error,
            worst=dict(actual_mm=actual, **location(worst)),
        )
        if rule:
            row["expected_owners"] = rule
            if (oa == ob) != (rule == "same"):
                flag(
                    issues,
                    "FORM_JOINT_OWNER",
                    name,
                    "Check the moving assembly assigned to each patch.",
                    owners=[oa, ob],
                    expected=rule,
                )
        if error > tol + 1e-9:
            flag(
                issues,
                "FORM_JOINT_GAP",
                name,
                "Check matching rail stations and the intended gap at this pair.",
                target_mm=gap,
                max_error_mm=error,
                tol_mm=tol,
                **row["worst"],
            )
        if smooth:
            m, n = sample(t, sa, na), sample(t, sb, nb)
            check(
                np.all(np.linalg.norm(m, axis=1) * np.linalg.norm(n, axis=1) > 1e-9),
                name + ": ambiguous interpolated normal",
            )
            angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(m, n), axis=1), np.sum(m * n, axis=1)))
            k = int(angle.argmax())
            row.update(peak_normal_deg=float(angle[k]), max_normal_deg=limit, normal_at=location(t[k]))
            if angle[k] > limit + 1e-9:
                flag(
                    issues,
                    "FORM_JOINT_NORMAL",
                    name,
                    "Inspect first inner rows and outward winding here.",
                    peak_deg=float(angle[k]),
                    limit_deg=limit,
                    **row["normal_at"],
                )
        report[name] = row
    return report
