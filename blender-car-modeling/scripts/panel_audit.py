"""Inspect actual evaluated panels, registered stations and panel gaps. No repair."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
import bmesh
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from quality import check, flag, result, read, write, array, summary
from curve_math import by_length, bezier_samples
import envelope


def unit(x):
    n = np.linalg.norm(x)
    check(n > 1.0e-8, "Invalid or collinear direction")
    return np.asarray(x, float) / n


def triangles_mm(me, matrix, mm):
    me.calc_loop_triangles()
    verts = np.empty(len(me.vertices) * 3, "f")
    me.vertices.foreach_get("co", verts)
    points = (verts.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]) * mm
    faces = np.empty(len(me.loop_triangles) * 3, "i")
    me.loop_triangles.foreach_get("vertices", faces)
    return points, faces.reshape(-1, 3)


class Panel:
    def __init__(self, obj, dg, mm):
        ev = obj.evaluated_get(dg)
        me = ev.to_mesh()
        try:
            check(me is not None and len(me.polygons), "Empty evaluated mesh " + obj.name)
            m = np.array(ev.matrix_world)
            self.p, self.faces = triangles_mm(me, m, mm)
            self.e = np.empty(2 * len(me.edges), "i")
            me.edges.foreach_get("vertices", self.e)
            self.e = self.e.reshape(-1, 2)
            link = np.empty(len(me.loops), "i")
            me.loops.foreach_get("edge_index", link)
            self.face_use = np.bincount(link, minlength=len(self.e))
            self.polygon_edges = dict(
                loose=int(np.count_nonzero(self.face_use == 0)),
                boundary=int(np.count_nonzero(self.face_use == 1)),
                nonmanifold=int(np.count_nonzero(self.face_use > 2)),
            )
            loops = np.empty(self.faces.size, dtype="i")
            me.loop_triangles.foreach_get("loops", loops)
            normal = np.empty(3 * len(me.corner_normals), dtype="f")
            me.corner_normals.foreach_get("vector", normal)
            normal = normal.reshape(-1, 3) @ np.linalg.inv(m[:3, :3])
            normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1.0e-15)
            self.loop_normals = normal[loops.reshape(-1, 3)]
            self.polys = np.empty(len(self.faces), dtype="i")
            me.loop_triangles.foreach_get("polygon_index", self.polys)
            self.tree = BVHTree.FromPolygons(self.p.tolist(), self.faces.tolist(), all_triangles=True)
            self.name = obj.name
        finally:
            ev.to_mesh_clear()

    def ray(self, p, v, reach):
        q, n, _, _ = self.tree.ray_cast(Vector(p + v * reach), Vector(-v), 2 * reach)
        if q is None:
            return None
        return np.array(q), np.array(n)

    def cut(self, x):
        # Intersect all evaluated polygon edges; no nearest-vertex substitution.
        a, b = self.p[self.e[:, 0]], self.p[self.e[:, 1]]
        which = ((a[:, 0] <= x) & (x < b[:, 0])) | ((b[:, 0] <= x) & (x < a[:, 0]))
        a, b = a[which], b[which]
        points = a + (b - a) * ((x - a[:, 0]) / (b[:, 0] - a[:, 0]))[:, None]
        return np.vstack([points, self.p[abs(self.p[:, 0] - x) < 1.0e-6]])


def topology(obj, spec, panel, issues):
    from cage_inspect import inspect as inspect_cage

    name = obj.name
    check(obj.type == "MESH", "Topology requires a mesh")
    me = obj.data
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        bm.verts.index_update()
        bad_edges = [e for e in bm.edges if len(e.link_faces) > 2 or not e.link_faces]
        flipped = [e for e in bm.edges if len(e.link_faces) == 2 and not e.is_contiguous]
        boundary = [e for e in bm.edges if e.is_boundary]
        valence = [v for v in bm.verts if len(v.link_edges) != 4 and not v.is_boundary]
        isolated = [v for v in bm.verts if not v.link_faces or not v.is_manifold]
        quads = sum(len(f.verts) == 4 for f in bm.faces)
        degenerates = sum(f.calc_area() <= 1.0e-14 for f in bm.faces)
        zero = sum(e.calc_length() < 1.0e-8 for e in bm.edges)
        metrics = dict(
            cage_vertices=len(me.vertices),
            cage_faces=len(me.polygons),
            quad_ratio=quads / max(1, len(bm.faces)),
            boundary_edges=len(boundary),
            loose_or_multi_edges=len(bad_edges),
            nonmanifold_vertices=len(isolated),
            opposed_winding_edges=len(flipped),
            degenerate_faces=degenerates,
            collapsed_edges=zero,
            interior_poles=len(valence),
            poles=[v.index for v in valence[:60]],
            density=inspect_cage(obj, spec, issues, bpy.context.scene.unit_settings.scale_length * 1000),
        )

        def location(v):
            return list(obj.matrix_world @ v.co)

        if bad_edges or isolated or degenerates or zero:
            location_hint = (
                location(isolated[0])
                if isolated
                else location(bad_edges[0].verts[0])
                if bad_edges
                else None
            )
            flag(
                issues,
                "CAGE_TOPOLOGY",
                name,
                "Inspect loose elements, nonmanifold fans or collapsed faces.",
                xyz_m=location_hint,
                counts=metrics.copy(),
            )
        if flipped:
            flag(
                issues,
                "WINDING",
                name,
                "Check adjacent control face orientation.",
                xyz_m=location(flipped[0].verts[0]),
            )
        if spec.get("closed_cage") and boundary:
            flag(
                issues,
                "OPEN_BOUNDARY",
                name,
                "Check the intended manifold closure. Open sheets need a different policy.",
                xyz_m=location(boundary[0].verts[0]),
            )
        if metrics["quad_ratio"] < spec.get("min_quad_ratio", 0.85):
            flag(
                issues,
                "LOW_QUAD_SHARE",
                name,
                "Inspect non-quad transitions under glossy lighting.",
                "REVIEW",
                ratio=metrics["quad_ratio"],
            )
    finally:
        bm.free()
    metrics["modifiers"] = [
        dict(name=m.name, type=m.type, viewport=m.show_viewport, render=m.show_render)
        for m in obj.modifiers
    ]
    subs = [m for m in obj.modifiers if m.type == "SUBSURF" and m.subdivision_type == "CATMULL_CLARK"]
    if spec.get("require_subd", True) and not any(
        m.show_viewport and m.show_render and min(m.levels, m.render_levels) >= spec.get("min_levels", 1)
        for m in subs
    ):
        flag(
            issues,
            "SUBDIVISION_MISSING",
            name,
            "Enable the expected Catmull-Clark modifier in preview and render.",
        )
    for m in obj.modifiers:
        if m.show_viewport != m.show_render or (m.type == "SUBSURF" and m.levels != m.render_levels):
            flag(
                issues,
                "PREVIEW_MISMATCH",
                name,
                "Measure again at delivery settings.",
                "REVIEW",
                modifier=m.name,
            )
    tris = panel.p[panel.faces]
    collapsed = (
        np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1) < 1.0e-7
    )
    metrics["evaluated_degeneration"] = int(collapsed.sum())
    if collapsed.any():
        flag(
            issues,
            "EVALUATED_COLLAPSE",
            name,
            "Inspect the modifier result at this triangle.",
            xyz_m=tris[collapsed][0, 0] / 1000,
        )
    if spec.get("intersections", True):
        if len(tris) <= spec.get("intersection_budget", 160000):
            hits = panel.tree.overlap(panel.tree)
            clashes = []
            for i, j in hits:
                if i >= j or set(panel.faces[i]) & set(panel.faces[j]):
                    continue
                clashes.append((i, j))
            metrics["possible_intersections"] = len(clashes)
            if clashes:
                flag(
                    issues,
                    "POSSIBLE_INTERSECTION",
                    name,
                    "Inspect nonadjacent triangles. Coincident sheets can also trigger this.",
                    "REVIEW",
                    count=len(clashes),
                    xyz_m=tris[clashes[0][0]].mean(0) / 1000,
                )
        else:
            flag(
                issues,
                "COLLISION_UNTESTED",
                name,
                "Inspect in smaller groups or increase the triangle budget.",
                "REVIEW",
            )
    if "symmetry_mm" in spec:
        limit = spec["symmetry_mm"]
        check(limit > 0, "Positive mirror limit required")
        n = min(len(panel.p), int(spec.get("samples", 6000)))
        check(n > 0, "No symmetry samples requested")
        ix = np.linspace(0, len(panel.p) - 1, n, dtype=int)
        mirrored = panel.p[ix] * [1, -1, 1]
        peer = spec.get("_peer", panel)
        distances = np.array([peer.tree.find_nearest(Vector(q))[3] for q in mirrored])
        metrics["mirror_mm"] = summary(distances)
        if distances.max() > limit:
            flag(
                issues,
                "PANEL_ASYMMETRY",
                name,
                "Locate the projection on the physical opposite panel.",
                xyz_m=panel.p[ix[distances.argmax()]] / 1000,
                mm=metrics["mirror_mm"],
            )
    return metrics


def station(spec, panels, issues):
    x = float(spec["x_mm"])
    name = spec.get("id", str(x))
    p = np.vstack([panels(k).cut(x) for k in spec["objects"]])
    if not len(p):
        flag(issues, "STATION_MISSING", name, "Check station datum and object set.")
        return dict(points=0)
    extrema = dict(
        y_min_mm=p[:, 1].min(),
        y_max_mm=p[:, 1].max(),
        z_min_mm=p[:, 2].min(),
        z_max_mm=p[:, 2].max(),
        width_mm=np.ptp(p[:, 1]),
    )
    errors = {}
    for key, value in spec["targets"].items():
        err = extrema[key] - float(value)
        errors[key] = err
        if abs(err) > spec["tolerance_mm"]:
            k = 1 if key.startswith("y") or key == "width_mm" else 2
            j = p[:, k].argmin() if "min" in key else p[:, k].argmax()
            flag(
                issues,
                "STATION_DRIFT",
                name,
                "Refit this cross section before cutting panels.",
                axis=key,
                delta_mm=err,
                xyz_m=p[j] / 1000,
            )
    if not errors:
        flag(
            issues,
            "STATION_NO_TARGET",
            name,
            "Add measured section dimensions.",
            "REVIEW",
        )
    return dict(id=name, x_mm=x, points=len(p), values=extrema, errors=errors)


def spatial_rail(g, mm):
    if "points_mm" in g:
        p = array(g["points_mm"], (None, 3), "points_mm")
    else:
        from qa_native import coords

        (p0, h1, h2), closed = coords(bpy.context.scene.objects[g["rail"]])
        p = bezier_samples(p0, h1, h2, closed, 48) * mm
    check(len(p) >= 2, "Provide a spatial path, not a singleton")
    n = int(g.get("samples", 61))
    check(5 <= n <= 2000, "Use 5..2000 samples")
    points = by_length(p, n)
    return points


def edge(panel, q, u, out, sign, reach, search, min_cos):
    """Find nearest transition from empty space to outer skin inside a local bracket."""

    def hit(x):
        r = panel.ray(q + x * u, out, reach)
        if r is None or abs(r[1] @ out) < min_cos:
            return None
        return r[0]

    sweep = np.linspace(-search * sign, search * sign, 41)
    values = [hit(t) for t in sweep]
    enters = [i for i in range(1, len(sweep)) if values[i - 1] is None and values[i] is not None]
    if len(enters) != 1 or values[-1] is None or values[0] is not None:
        return None
    idx = enters[0]
    a, b = sweep[idx - 1], sweep[idx]
    p = values[idx]
    for _ in range(14):
        mid = (a + b) / 2
        bound = hit(mid)
        if bound is None:
            a = mid
        else:
            b = mid
            p = bound
    return b, p


def seam_probe(dg, mm, cache):
    """Build extra BVHs only for renderable objects near a measured opening."""

    def objects(layer):
        if layer.exclude or layer.collection.hide_render:
            return
        for obj in layer.collection.objects:
            if obj.hide_render or not obj.visible_camera:
                continue
            if obj.type in {"MESH", "CURVE", "SURFACE", "FONT"}:
                yield obj
        for child in layer.children:
            yield from objects(child)

    targets = []
    boxes = []
    for obj in dict.fromkeys(objects(bpy.context.view_layer.layer_collection)):
        ev = obj.evaluated_get(dg)
        targets.append(ev)
        boxes.append([ev.matrix_world @ Vector(corner) for corner in ev.bound_box])
    boxes = np.asarray(boxes, float).reshape(-1, 8, 3) * mm
    low, high = boxes.min(axis=1), boxes.max(axis=1)
    trees = {}

    def tree(ev):
        if ev.name in cache:
            return cache[ev.name].tree
        if ev.name not in trees:
            me = ev.to_mesh()
            try:
                trees[ev.name] = None
                if me and me.polygons:
                    p, f = triangles_mm(me, np.array(ev.matrix_world), mm)
                    trees[ev.name] = BVHTree.FromPolygons(p.tolist(), f.tolist(), all_triangles=True)
            finally:
                ev.to_mesh_clear()
        return trees[ev.name]

    def probe(left, right, out, reach):
        # Stay inside the lips. Measure from their local chord, even with a flush step.
        eps = 0.001
        start = np.minimum(left, right) + np.minimum(0, reach * out) - eps
        end = np.maximum(left, right) + np.maximum(0, reach * out) + eps
        candidates = np.flatnonzero(((low <= end) & (high >= start)).all(axis=1))
        origins = [Vector(p) for p in np.linspace(left + reach * out, right + reach * out, 17)[1:-1]]
        direction = Vector(-out)
        worst = None
        for j in candidates:
            ev = targets[j]
            bvh = tree(ev)
            if bvh is None:
                continue
            for origin in origins:
                hit, _, _, distance = bvh.ray_cast(origin, direction, reach + 2 * eps)
                if hit is None or distance - reach > eps:
                    continue
                if worst is None or distance - reach < worst["depth_mm"]:
                    worst = dict(object=ev.name, depth_mm=distance - reach, xyz_m=np.array(hit) / 1000)
        return worst

    return probe


def seam(g, panels, mm, issues, probe=None):
    if probe is None:
        probe = seam_probe(bpy.context.evaluated_depsgraph_get(), mm, {})
    name = g["id"]
    pts = spatial_rail(g, mm)
    axes = np.asarray(g["out"], float)
    if axes.shape == (3,):
        axes = np.tile(axes, (len(pts), 1))
    check(axes.shape == pts.shape, "out must be one direction or one direction per sample")
    lo, hi = g["gap_range_mm"]
    search = g.get("search_mm", 12.0)
    reach = g.get("reach_mm", 30.0)
    check(0 <= lo < hi < 2 * search and reach > 0, "Invalid seam search box")
    sign = g.get("orientation", 1)
    check(sign in (-1, 1), "Invalid orientation")
    rows = []
    missing = []
    for i, (q, b) in enumerate(zip(pts, axes)):
        out = unit(b)
        tangent = unit(pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)])
        if abs(out @ tangent) > 0.6:
            missing.append(i)
            continue
        u = unit(np.cross(out, tangent)) * sign
        a, c = [
            edge(
                panels(g[key]),
                q,
                u,
                out,
                s,
                reach,
                search,
                g.get("min_normal_cos", 0.45),
            )
            for key, s in [("a", -1), ("b", 1)]
        ]
        if a is None or c is None:
            missing.append(i)
            continue
        d = c[1] - a[1]
        rows.append(
            dict(
                index=i,
                xyz_m=q / 1000,
                gap_mm=c[0] - a[0],
                flush_mm=float(out @ d),
                offset_mm=(a[0] + c[0]) / 2,
            )
        )
        if c[0] > a[0]:
            hit = probe(a[1], c[1], out, reach)
            if hit:
                rows[-1]["obstruction"] = hit
    if missing:
        flag(
            issues,
            "SEAM_UNMEASURED",
            name,
            "Check direction, object order, returns, occlusion or multiple crossings.",
            "REVIEW",
            missing=missing,
            xyz_m=pts[missing[0]] / 1000,
        )
    if not rows:
        return dict(id=name, coverage=0.0, missing=missing)
    blocked = [r for r in rows if "obstruction" in r]
    if blocked:
        worst = min(blocked, key=lambda r: r["obstruction"]["depth_mm"])
        flag(
            issues,
            "SEAM_OBSTRUCTED",
            name,
            "Inspect geometry at or above the line between the two lips.",
            station=worst["index"],
            affected=len(blocked),
            **worst["obstruction"],
        )
    gap = np.array([r["gap_mm"] for r in rows])
    flush = np.array([abs(r["flush_mm"]) for r in rows])
    center = np.array([abs(r["offset_mm"]) for r in rows])
    for code, excess in [
        ("SEAM_WIDTH", np.maximum(lo - gap, gap - hi)),
        ("SEAM_FLUSH", flush - g["max_flush_mm"]),
        ("SEAM_WANDER", center - g["max_offset_mm"]),
    ]:
        if max(excess) > 0.001:
            bad = rows[int(excess.argmax())]
            flag(
                issues,
                code,
                name,
                "Inspect the two evaluated lips and guide at this station.",
                affected=int((excess > 0.001).sum()),
                xyz_m=bad["xyz_m"],
                station=bad["index"],
                values=bad,
            )
    if gap.min() < -0.01:
        flag(
            issues,
            "PANEL_OVERLAP",
            name,
            "Negative signed opening. Check adjacent geometry and direction.",
            xyz_m=rows[gap.argmin()]["xyz_m"],
            mm=gap.min(),
        )
    variation = float(np.ptp(gap))
    if variation > g.get("max_variation_mm", hi - lo):
        flag(
            issues,
            "SEAM_TAPER",
            name,
            "Inspect changes along the gap even when mean width is acceptable.",
            xyz_m=rows[gap.argmax()]["xyz_m"],
            spread_mm=variation,
        )
    return dict(
        id=name,
        coverage=len(rows) / len(pts),
        width_range_mm=[min(gap), max(gap)],
        missing=missing,
        peak_flush_mm=max(flush),
        peak_offset_mm=max(center),
        samples=rows,
    )


def inspect(cfg):
    scene = bpy.context.scene
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    mm = scene.unit_settings.scale_length * 1000
    issues = []
    cache = {}
    out = dict(issues=issues)

    def panel(key):
        if key not in cache:
            cache[key] = Panel(scene.objects[key], dg, mm)
        return cache[key]

    if "envelope" in cfg:
        out["envelope"] = envelope.audit(cfg["envelope"])
        for label, item in out["envelope"].items():
            policy = item["rule"]
            if "tolerance_mm" not in policy or item["error_mm"] is None:
                flag(
                    issues,
                    "DIMENSION_UNVERIFIED",
                    label,
                    "Record the target and measurement tolerance.",
                    "REVIEW",
                )
            elif abs(item["error_mm"]) > policy["tolerance_mm"]:
                flag(
                    issues,
                    "BOUNDING_DIMENSION",
                    label,
                    "Inspect the extreme objects and accessory policy before scaling.",
                    extremes=item["selected"]["extremes"],
                    error_mm=item["error_mm"],
                )
            if not policy.get("basis"):
                flag(
                    issues,
                    "ACCESSORY_POLICY",
                    label,
                    "Describe which attachments the published value includes.",
                    "REVIEW",
                )
    out["panels"] = {}
    out["flow"] = {}
    for item in cfg.get("flow_checks", []):
        from skin_flow import audit as flow_audit

        key = item["master"]
        check(key not in out["flow"], "Duplicate flow inspection")
        out["flow"][key] = flow_audit(panel(key), item, issues)
    out["shading"] = {}
    for item in cfg.get("shading_checks", []):
        from shading import compare_shading

        check(item["master"] != item["target"], "Do not compare a mesh to itself")
        curves = [spatial_rail({"rail": key, "samples": 401}, mm) for key in item.get("rails", [])]
        out["shading"][item["target"]] = compare_shading(
            panel(item["master"]),
            panel(item["target"]),
            {"shading": item},
            issues,
            curves if curves else None,
        )
    for r in cfg.get("panels", []):
        spec = dict(r)
        if spec.get("mirror_peer"):
            spec["_peer"] = panel(spec["mirror_peer"])
        key = spec["object"]
        out["panels"][key] = topology(scene.objects[key], spec, panel(key), issues)
    out["stations"] = [station(s, panel, issues) for s in cfg.get("stations", [])]
    seams = cfg.get("seams", [])
    probe = seam_probe(dg, mm, cache) if seams else None
    out["seams"] = [seam(s, panel, mm, issues, probe) for s in seams]
    if not any(out.values()):
        raise ValueError("Define at least one named audit")
    out["status"] = result(issues)
    return out


def markers(report, out):
    check(
        bpy.app.background and out.suffix == ".blend" and not out.exists(),
        "New background marker file required",
    )
    col = bpy.data.collections.new("Inspection | candidate defects")
    from hierarchy import Vehicle

    rig = Vehicle()
    rig.bucket("review").children.link(col)
    col.hide_render = True
    for i, f in enumerate(report["issues"]):
        if f.get("xyz_m") is None:
            continue
        m = bpy.data.objects.new(f"{i + 1:02d} {f['code']} | {f['where']}", None)
        col.objects.link(m)
        m.parent = rig.root
        m.matrix_parent_inverse = rig.root.matrix_world.inverted()
        m.empty_display_type = "SPHERE"
        m.empty_display_size = 0.016 / bpy.context.scene.unit_settings.scale_length
        m.location = Vector(f["xyz_m"]) / bpy.context.scene.unit_settings.scale_length
        m.show_in_front = True
        m.show_name = True
        m.hide_render = True
        m["action"] = f["action"]
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            area.spaces.active.overlay.show_overlays = True
            area.spaces.active.overlay.show_extras = True
    bpy.ops.wm.save_as_mainfile(filepath=str(out.resolve()), copy=True)


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1 :]
    check(
        len(args) in (2, 3) and bpy.app.background and bpy.data.filepath,
        "Expected saved file, spec.json report.json [marked.blend]",
    )
    src, out = map(Path, args[:2])
    check(out.suffix == ".json" and not out.exists(), "New JSON required")
    report = inspect(read(src))
    write(out, report)
    if len(args) == 3:
        markers(report, Path(args[2]))
    print(report["status"], len(report["issues"]), "items. Scope: requested tests only.")
