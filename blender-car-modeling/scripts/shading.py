"""Corner-normal comparisons on skin-facing triangles near a rolled cut or perimeter."""

import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree
from quality import summary, flag, check


def sampled_reference(surface, q):
    hit, normal, j, dist = surface.tree.find_nearest(Vector(q))
    check(j is not None, "No reference triangle")
    a, b, c = surface.p[surface.faces[j]].astype(float)
    u = b - a
    v = c - a
    w = np.array(hit) - a
    aa = u @ u
    bb = v @ v
    ab = u @ v
    det = aa * bb - ab * ab
    if det < 1.0e-15:
        return np.array(normal), np.array(normal), dist
    x = (bb * (w @ u) - ab * (w @ v)) / det
    y = (aa * (w @ v) - ab * (w @ u)) / det
    weights = np.clip([1.0 - x - y, x, y], 0.0, 1.0)
    smooth = weights @ surface.loop_normals[j]
    return np.array(normal), smooth / max(np.linalg.norm(smooth), 1.0e-12), dist


def compare_shading(master, target, spec, issues, cut_points=None):
    settings = spec.get("shading", {})
    limit = float(settings.get("max_deg", 1.0))
    region = float(settings.get("band_mm", 12.0))
    max_distance = float(settings.get("surface_mm", 0.10))
    edges = np.vstack([master.faces[:, [0, 1]], master.faces[:, [1, 2]], master.faces[:, [2, 0]]])
    u, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    check(
        0 < limit < 90 and region > 0 and max_distance > 0,
        "Use finite positive shading tolerances",
    )
    rim_lines = master.p[u[count == 1]]

    def line_samples(edges):
        if not len(edges):
            return []
        # Long sparse boundaries must retain the same QA band between vertices.
        a, b = edges[:, 0], edges[:, 1]
        step = np.maximum(1, np.ceil(np.linalg.norm(b - a, axis=1) * 4.0 / region)).astype(int)
        check(step.sum() < 3000000, "Use local shading checks for this scale")
        i = np.repeat(np.arange(len(a)), step)
        weight = (np.arange(len(i)) - np.repeat(np.cumsum(step) - step, step)) / step[i]
        return np.vstack([a[i] + weight[:, None] * (b - a)[i], b])

    def make_tree(p):
        if not len(p):
            return None
        tree = KDTree(len(p))
        for i, q in enumerate(p):
            tree.insert(Vector(q), i)
        tree.balance()
        return tree

    perimeter = make_tree(line_samples(rim_lines))
    cuts = None
    if cut_points is not None:
        pieces = cut_points if isinstance(cut_points, list) else [cut_points]
        paths = np.vstack([np.stack([x[:-1], x[1:]], axis=1) for x in pieces])
        cuts = make_tree(line_samples(paths))
    groups = {"rim": [], "skin": [], "lip": [], "tangent": []}
    locations = {k: [] for k in groups}
    info = {"triangles_total": len(target.faces)}
    # Inspect the actual split normals. Ignore lip/return faces whose direction
    # intentionally diverges from the master. Do not use shaded normals as the mask.
    p = target.p[target.faces].astype(float)
    ns = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    ns /= np.maximum(np.linalg.norm(ns, axis=1)[:, None], 1e-14)
    selected = np.zeros(len(target.faces), dtype=bool)
    cache = {}
    for i, center in enumerate(p.mean(1)):
        _, n, j, d = master.tree.find_nearest(Vector(center))
        if d > max_distance or n @ Vector(ns[i]) < np.cos(np.radians(3.0)):
            continue
        selected[i] = True
        for k, vi in enumerate(target.faces[i]):
            if vi not in cache:
                q = target.p[vi]
                ref, shade, dist = sampled_reference(master, q)
                section = "skin"
                if perimeter and perimeter.find(Vector(q))[2] < region:
                    section = "rim"
                if cuts and cuts.find(Vector(q))[2] < region:
                    section = "lip"
                cache[vi] = (shade, section, dist)
            shade, section, dist = cache[vi]
            if dist > max_distance:
                continue
            alignment = target.loop_normals[i, k] @ shade
            err = float(np.degrees(np.arccos(np.clip(alignment, -1.0, 1.0))))
            groups[section].append(err)
            locations[section].append((i, int(vi)))
    chosen = int(selected.sum())
    info["outer_triangles"] = chosen
    # A split corner on the rolled side can still bend highlights even if the
    # adjacent skin corner is exact. Look at the opposite loop independently.
    outer = np.zeros(len(target.p), dtype=bool)
    outer[target.faces[selected]] = True
    contact = outer[target.faces] & ~selected[:, None]
    wall = []
    for i, k in zip(*np.where(contact)):
        vi = int(target.faces[i, k])
        shade, section, dist = cache[vi]
        if dist > max_distance:
            continue
        cosine = float(ns[i] @ shade)
        loop = target.loop_normals[i, k]
        if cosine > np.cos(np.radians(46)):
            err = float(np.degrees(np.arccos(np.clip(loop @ shade, -1, 1))))
            groups["tangent"].append(err)
            locations["tangent"].append((int(i), vi))
        elif abs(cosine) < 0.25:
            # A near-perpendicular sheet wall must retain its independent normal.
            wall.append((abs(float(loop @ shade)), vi, int(i)))
    if wall:
        peak, v, face = max(wall)
        info["wall"] = dict(corners=len(wall), max_abs_dot=peak)
        if peak > 0.70:
            flag(
                issues,
                "WALL_NORMAL_BLEED",
                target.name,
                "Separate the shading of the hard wall from the exterior.",
                xyz_m=target.p[v] / 1000,
                vertex=v,
                polygon=int(target.polys[face]),
                max_abs_dot=peak,
            )
    for key, vals in groups.items():
        if not vals:
            if (
                key == "lip"
                and cuts
                or key == "rim"
                and perimeter
                or key == "skin"
                and not chosen
                or key == "tangent"
                and settings.get("require_tangent", False)
            ):
                flag(
                    issues,
                    "NORMAL_COVERAGE",
                    target.name + "/" + key,
                    "No measured outer corners. Check outward normals and region.",
                    "REVIEW",
                )
            continue
        s = summary(vals)
        bad = np.array(vals) > limit
        face, v = locations[key][s["worst"]]
        s.update(
            affected=int(bad.sum()),
            xyz_m=target.p[v] / 1000,
            polygon=int(target.polys[face]),
            vertex=v,
        )
        info[key] = s
        if bad.any():
            flag(
                issues,
                "CORNER_NORMAL_DRIFT",
                target.name + "/" + key,
                "Compare split normals with the original skin. Keep hard side walls out of the top shading.",
                xyz_m=s["xyz_m"],
                maximum_deg=s["maximum"],
                affected=s["affected"],
                polygon=s["polygon"],
                vertex=v,
            )
    return info
