"""Independent shape and shading checks before transferring normals from a master sheet."""

from collections import defaultdict
import numpy as np
from quality import check, flag, summary


def predict(center, cloud, face_normal, corners):
    # The inspected point and all its split normals stay out of the quadratic fit.
    # Endpoints use a one-sided neighborhood on the actual connected sheet.
    if len(cloud) < 8:
        return None
    delta = cloud - center
    basis = np.linalg.svd(delta - delta.mean(0), full_matrices=False)[2]
    if basis[2] @ face_normal < 0:
        basis[2] *= -1
    x, y, z = (delta @ basis.T).T
    d = np.hypot(x, y)
    length = np.median(d)
    if length < 1.0e-6:
        return None
    x, y = x / length, y / length
    design = np.column_stack((np.ones(len(z)), x, y, x * x, x * y, y * y))
    weight = (1 + (d / length) ** 2) ** -1
    coef, _, rank, condition = np.linalg.lstsq(design * weight[:, None], z * weight, rcond=None)
    if rank < 6 or condition[0] > 1000 * condition[-1]:
        return None
    predicted = basis[2] - (coef[1] * basis[0] + coef[2] * basis[1]) / length
    predicted /= np.linalg.norm(predicted)
    cosine = float(np.min(corners @ predicted))
    return dict(
        height_mm=float(-coef[0]),
        normal_deg=float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))),
        fit_rms_mm=float(np.sqrt(np.mean((design @ coef - z) ** 2))),
        span_mm=float(np.max(d)),
    )


def audit(master, options, issues):
    """Look for a local dimple or corner-normal pinch even if master and output agree."""
    radii = list(options.get("rings", [3, 5]))
    check(
        len(radii) == 2 and all(isinstance(x, int) for x in radii) and 3 <= radii[0] < radii[1] <= 9,
        "Use two distinct ordered neighborhoods of 3..9 rings",
    )
    limits = {
        "height_mm": float(options.get("height_mm", 0.30)),
        "normal_deg": float(options.get("normal_deg", 1.0)),
    }
    check(all(0 < x < 100 for x in limits.values()), "Invalid normal-flow limits")
    cap = int(options.get("budget", 15000))
    check(16 <= cap <= 250000, "Use a local master or smaller sample budget")
    ts = master.faces
    edges = np.vstack([ts[:, [0, 1]], ts[:, [1, 2]], ts[:, [2, 0]]])
    u, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    rim = set(int(i) for i in np.unique(u[count == 1]))
    graph = defaultdict(set)
    for a, b in master.e:
        graph[int(a)].add(int(b))
        graph[int(b)].add(int(a))
    # A declared fold is a real bend with a radius of its own. The skin on its two sides is judged
    # separately, as at an open edge, so the bend neither hides a dent nor looks like one.
    folded = set()
    if options.get("folds_mm"):
        from mathutils.kdtree import KDTree

        line = np.asarray(options["folds_mm"], float)
        tree = KDTree(len(line))
        for i, q in enumerate(line):
            tree.insert(q, i)
        tree.balance()
        width = float(options.get("fold_band_mm", 5.0))
        folded = {i for i in graph if tree.find(master.p[i])[2] < width}
        edge_of_fold = {b for a in folded for b in graph[a]} - folded
        for a in folded:
            for b in graph.pop(a):
                if b in graph:
                    graph[b].discard(a)
        rim = (rim | edge_of_fold) - folded
    band = rim | {v for k in rim for v in graph[k]}
    zones = {
        "rim": sorted(rim),
        "next": sorted(band - rim),
        "field": sorted(set(graph) - band),
    }
    count = sum(map(len, zones.values()))
    check(count, "Empty surface")
    if count > cap:
        flag(
            issues,
            "FLOW_COVERAGE",
            master.name,
            "Only a subset was inspected. Split into local smooth regions or increase the sample budget.",
            "REVIEW",
            required=count,
            budget=cap,
        )
    # Never use Euclidean neighbors from a returning lip or another panel.
    p = master.p[ts].astype(float)
    normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    ids = ts.ravel()
    order = np.argsort(ids)
    starts = np.searchsorted(ids[order], np.arange(len(master.p) + 1))
    data = dict(limits=limits, rings=radii, vertices=count, fold_vertices=len(folded), zones={})
    for zone, vertices in zones.items():
        if not vertices:
            continue
        n = min(len(vertices), max(1, int(cap * len(vertices) / count)))
        wanted = np.asarray(vertices)[np.linspace(0, len(vertices) - 1, n, dtype=int)]
        rows = []
        missing = []
        for i in wanted:
            i = int(i)
            local = order[starts[i] : starts[i + 1]]
            if not len(local):
                missing.append(i)
                continue
            ref = normal[local // 3].sum(0)
            shade = master.loop_normals.reshape(-1, 3)[local]
            band = {i}
            frontier = band.copy()
            fits = []
            for k in range(1, radii[1] + 1):
                frontier = {b for a in frontier for b in graph[a] if b not in band}
                band.update(frontier)
                if k in radii:
                    if not frontier or len(band) > 1200:
                        break
                    fit = predict(master.p[i], master.p[sorted(band - {i})], ref, shade)
                    if fit is None:
                        break
                    fits.append(fit)
            if len(fits) != 2:
                missing.append(i)
                continue
            rows.append(dict(vertex=i, xyz_m=master.p[i] / 1000, samples=fits))
        item = dict(budget=n, measured=len(rows), available=len(vertices), missing=len(missing))
        data["zones"][zone] = item
        where = master.name + "/" + zone
        if missing:
            flag(
                issues,
                "FLOW_UNRESOLVED",
                where,
                "Insufficient independent neighbors or ill-conditioned fit. Inspect at another density.",
                "REVIEW",
                count=len(missing),
                vertex=missing[0],
                xyz_m=master.p[missing[0]] / 1000,
            )
        if not rows:
            continue
        for key, limit in limits.items():
            err = np.array([[s[key] for s in row["samples"]] for row in rows])
            low = np.abs(err).min(axis=1)
            if key == "height_mm":
                low[err[:, 0] * err[:, 1] < 0] = 0.0
            high = np.abs(err).max(axis=1)
            stable = low > limit
            sensitive = (high > limit) & ~stable
            record = dict(
                confirmed=int(stable.sum()),
                one_scale=int(sensitive.sum()),
                lower=summary(low),
                upper=summary(high),
                strongest=rows[int(np.argmax(low))],
                peak=rows[int(np.argmax(high))],
            )
            item[key] = record
            if stable.any() or sensitive.any():
                chosen = record["strongest" if stable.any() else "peak"]
                flag(
                    issues,
                    "MASTER_PINCH" if stable.any() else "FLOW_SCALE_SENSITIVE",
                    where,
                    "Inspect the source in moving reflections, the cage and a second density. Isolate intended feature breaks.",
                    "REVIEW",
                    metric=key,
                    limit=limit,
                    persistent=int(stable.sum()),
                    single_span=int(sensitive.sum()),
                    **chosen,
                )
    return data
