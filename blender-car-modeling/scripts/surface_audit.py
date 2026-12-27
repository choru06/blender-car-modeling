"""One-shot Blender mesh handoff checks. No modifiers applied and no changes saved."""

from pathlib import Path
from fnmatch import fnmatchcase
import sys
import numpy as np

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from quality import check, flag, read, result, squareness, write
from focus_capture import values


EPS = 1e-12
BATCH = 65536


def overlap(t, limit=30000000):
    """Count pairs with positive interior overlap. Caller supplies positively wound UV triangles."""
    if not len(t):
        return 0, None
    a = t.min(1)
    b = t.max(1)
    # Sort by the axis that gives narrower projection on average.
    s = np.argmin(np.mean(b - a, axis=0))
    k = 1 - s
    idx = np.argsort(a[:, s])
    a = a[idx]
    b = b[idx]
    t = t[idx]
    start = np.arange(len(t)) + 1
    counts = np.maximum(0, np.searchsorted(a[:, s], b[:, s] - 1e-10) - start)
    ends = np.cumsum(counts)

    def inside(p, q):
        # UV triangle winding is positive (separately verified).
        for i, j in ((0, 1), (1, 2), (2, 0)):
            e = p[:, j] - p[:, i]
            h = q - p[:, i : i + 1]
            if i == 0:
                test = np.ones(len(p), dtype=bool)
            turn = e[:, None, 0] * h[:, :, 1] - e[:, None, 1] * h[:, :, 0]
            test &= turn.max(1) > EPS
        return test

    pairs = 0
    sample = None
    top = int(ends[-1])
    if top > limit:
        return None, None
    for first in range(0, top, 425000):
        last = min(top, first + 425000)
        which = np.arange(first, last)
        i = np.searchsorted(ends, which, "right")
        j = start[i] + which - (ends[i] - counts[i])
        ok = (b[i, k] > a[j, k] + EPS) & (b[j, k] > a[i, k] + EPS)
        i, j = i[ok], j[ok]
        if not len(i):
            continue
        p, q = t[i], t[j]
        valid = inside(p, q) & inside(q, p)
        pairs += int(valid.sum())
        if np.any(valid):
            sample = [int(idx[i[valid][0]]), int(idx[j[valid][0]])]
    return pairs, sample


def twice_area(t):
    u, v = (t[:, 1:] - t[:, :1]).transpose(1, 0, 2)
    return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]


def check_uv(uv, tri, face, mode, unit_tile):
    """Separate indices, winding and actual 2D intersections. A mirrored island can be deliberate."""
    if not np.isfinite(uv).all():
        return dict(invalid=True)
    t = np.asarray(uv[tri], float)
    twice = twice_area(t)
    area = np.abs(twice)
    mirrored = twice < -EPS
    flat = area <= EPS
    out = dict(triangles=len(t), reversed=int(mirrored.sum()), flat=int(flat.sum()))
    if unit_tile:
        out["outside"] = int(((uv < -0.0001) | (uv > 1.0001)).any(1).sum())
    if mirrored.any():
        out["reversed_face"] = int(face[np.flatnonzero(mirrored)[0]])
    if flat.any():
        out["flat_face"] = int(face[np.flatnonzero(flat)[0]])
    if mode == "unique":
        t[mirrored] = t[mirrored, ::-1]
        count, pair = overlap(t[~flat])
        out["pairs"] = count
        if pair:
            original = np.flatnonzero(~flat)[pair]
            out["overlap_faces"] = face[original].astype(int).tolist()
    return out


def close_pair(p, tolerance):
    """Return the first suspect, not a proposed merge. Costs stay bounded on stacked vertices."""
    if len(p) < 2 or tolerance == 0:
        return None
    from mathutils.kdtree import KDTree

    tree = KDTree(len(p))
    for i, x in enumerate(p):
        tree.insert(x, i)
    tree.balance()
    for i, x in enumerate(p):
        for _, j, _ in tree.find_n(x, 2):
            if i == j:
                continue
            d = np.linalg.norm(p[i] - p[j])
            if d <= tolerance:
                return dict(vertices=[i, j], mm=round(float(d), 7))
    return None


def evaluated_checks(mesh, p):
    """Keep evaluated polygon IDs through filtering, triangulation and batching."""
    starts = values(mesh.polygons, "loop_start", 1, np.int32)
    counts = values(mesh.polygons, "loop_total", 1, np.int32)
    loop = values(mesh.loops, "vertex_index", 1, np.int32)
    out = dict(quads=0, invalid_quads=0)
    for i in range(0, len(counts), BATCH):
        ids = i + np.flatnonzero(counts[i : i + BATCH] == 4)
        if not len(ids):
            continue
        q = loop[starts[ids, None] + np.arange(4)]
        scores = squareness(p, q)
        check(np.isfinite(scores).all(), "Nonfinite evaluated quad score")
        bad = scores <= 0
        out["quads"] += len(ids)
        out["invalid_quads"] += int(bad.sum())
        if bad.any():
            out.setdefault("first_invalid_quad_face", int(ids[bad.argmax()]))
    del starts, counts, loop

    layer = next((uv for uv in mesh.uv_layers if uv.active_render), mesh.uv_layers.active)
    if layer is None or len(layer.data) != len(mesh.loops):
        return dict(out, missing_uv=True)
    uv = values(layer.data, "uv", 2, np.float32)
    tri = values(mesh.loop_triangles, "loops", 3, np.int32)
    out.update(uv_layer=layer.name, uv_triangles=len(tri), collapsed_uv=0, nonfinite_uv=0)
    for i in range(0, len(tri), BATCH):
        with np.errstate(invalid="ignore"):
            area = twice_area(uv[tri[i : i + BATCH]].astype(float))
        for key, bad in (("collapsed_uv", np.abs(area) < 1e-13), ("nonfinite_uv", ~np.isfinite(area))):
            out[key] += int(bad.sum())
            if bad.any() and "first_" + key + "_face" not in out:
                out["first_" + key + "_face"] = int(mesh.loop_triangles[i + int(bad.argmax())].polygon_index)
    return out


def surface(mesh, world, mm, threshold, evaluated=False):
    check(mesh is not None, "Missing evaluated mesh")
    mesh.calc_loop_triangles()
    p = values(mesh.vertices, "co", 3, np.float32)
    check(
        len(p) > 0 and len(mesh.loop_triangles) > 0 and np.isfinite(p).all(),
        "Empty or nonfinite evaluated mesh",
    )
    # Translation cancels in an area and in vertex distances.
    p = p @ world[:3, :3].T * mm
    if evaluated:
        check(np.isfinite(world).all() and np.isfinite(p).all(), "Nonfinite evaluated transform or scale")
    tri = values(mesh.loop_triangles, "vertices", 3, np.int32)
    tiny = 0
    first = None
    for i in range(0, len(tri), BATCH):
        a, b, c = p[tri[i : i + BATCH]].transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1) * 0.5
        ids = np.flatnonzero(area <= threshold)
        if len(ids) and first is None:
            first = int(mesh.loop_triangles[i + int(ids[0])].polygon_index)
        tiny += len(ids)
    row = dict(vertices=len(p), triangles=len(tri), tiny=tiny, first_tiny_face=first)
    if evaluated:
        del tri, a, b, c
        row["evaluated"] = evaluated_checks(mesh, p)
    return row


def run(spec):
    import bpy

    check(bpy.app.background, "Use a disposable Blender background session")
    check(
        set(spec) <= {"objects", "exclude", "near_mm", "area_mm2", "subdivision", "uv", "unit_tile", "evaluated"},
        "audit takes objects, exclude, near_mm, area_mm2, subdivision, uv, unit_tile and evaluated",
    )
    names, skip = spec.get("objects", ["*"]), spec.get("exclude", [])
    check(
        isinstance(names, list)
        and isinstance(skip, list)
        and all(isinstance(x, str) and x for x in names + skip),
        "Use a list of exact object names or patterns",
    )
    mode = spec.get("uv", "skip")
    tile = spec.get("unit_tile", False)
    check(
        mode in ("skip", "shared", "unique") and type(tile) is bool and not (tile and mode == "skip"),
        "uv takes skip, shared or unique. unit_tile requires UV checks",
    )
    evaluated = spec.get("evaluated", False)
    check(type(evaluated) is bool, "evaluated takes true or false")
    sub = spec.get("subdivision", "render" if evaluated else "viewport")
    check(sub in ("viewport", "render"), "subdivision takes viewport or render")
    gap, area = spec.get("near_mm", 0.002), spec.get("area_mm2", 1e-7)
    check(np.isfinite([gap, area]).all() and gap >= 0 and area >= 0, "Use finite nonnegative thresholds")
    chosen = [
        ob
        for ob in bpy.context.view_layer.objects
        if ob.type == "MESH"
        and not ob.hide_render
        and any(fnmatchcase(ob.name, n) for n in names)
        and not any(fnmatchcase(ob.name, n) for n in skip)
    ]
    check(chosen, "No render-enabled meshes in the active layer matched these names")
    visibility = {ob.name for ob in chosen if any(m.show_render != m.show_viewport for m in ob.modifiers)}
    restore = []
    try:
        if sub == "render":
            for ob in chosen:
                for mod in ob.modifiers:
                    if evaluated and mod.show_render != mod.show_viewport:
                        restore.append((mod, "show_viewport", mod.show_viewport))
                        mod.show_viewport = mod.show_render
                    if mod.type == "SUBSURF" and mod.show_viewport and mod.levels != mod.render_levels:
                        restore.append((mod, "levels", mod.levels))
                        mod.levels = mod.render_levels
        return _inspect(chosen, mode, tile, sub, gap, area, evaluated, visibility)
    finally:
        for mod, key, value in reversed(restore):
            setattr(mod, key, value)


def _inspect(chosen, mode, tile, sub, gap, area, evaluated, visibility):
    import bpy

    mm = bpy.context.scene.unit_settings.scale_length * 1000
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    bases, rows, issues = {}, {}, []
    for ob in sorted(chosen, key=lambda o: o.name):
        name = ob.name
        source = ob.data
        ev = ob.evaluated_get(deps)
        key = source.name
        # UV belongs to a data block. Its vertex distances depend on the instance transform.
        if key not in bases:
            info = dict(object=name, faces=len(source.polygons), vertices=len(source.vertices))
            bases[key] = info
            if mode != "skip":
                layer = source.uv_layers.active
                if layer is None:
                    flag(issues, "MISSING_UV", name, "Unwrap before using a mapped material.", "REVIEW")
                else:
                    source.calc_loop_triangles()
                    uv = values(layer.data, "uv", 2, np.float32)
                    tri = values(source.loop_triangles, "loops", 3, np.int32)
                    faces = values(source.loop_triangles, "polygon_index", 1, np.int32)
                    r = check_uv(uv, tri, faces, mode, tile)
                    del uv, tri, faces
                    info.update(uv=r, layer=layer.name)
                    for metric, code, fix, severity in [
                        ("invalid", "INVALID_UV", "Rebuild nonfinite islands.", "FAIL"),
                        ("flat", "FLAT_UV", "Inspect a collapsed island.", "FAIL"),
                        ("outside", "UV_OUTSIDE_TILE", "Check intended tile and packing.", "REVIEW"),
                        (
                            "reversed",
                            "UV_REVERSED",
                            "Check island direction for text or normal maps.",
                            "REVIEW",
                        ),
                        (
                            "pairs",
                            "UV_OVERLAP",
                            "Inspect the two reported face IDs or choose shared UVs deliberately.",
                            "FAIL",
                        ),
                    ]:
                        if r.get(metric):
                            flag(issues, code, name, fix, severity, **r)
                    if mode == "unique" and r.get("pairs", 0) is None:
                        flag(
                            issues,
                            "UV_UNRESOLVED",
                            name,
                            "Too many candidate pairs. Check smaller islands separately.",
                            "REVIEW",
                        )
        row = rows[name] = dict(mesh=key)
        points = values(source.vertices, "co", 3, np.float32) @ np.asarray(ob.matrix_world)[:3, :3].T * mm
        if evaluated and not np.isfinite(points).all():
            flag(issues, "INVALID_CONTROLS", name, "Check nonfinite source vertices and object scale.")
            pair = None
        else:
            pair = close_pair(points, gap)
        del points
        if pair:
            row["near"] = pair
            flag(
                issues,
                "COINCIDENT_CONTROLS",
                name,
                "Inspect the two vertices for a split seam. Keep intentional layers separate.",
                "REVIEW",
                **pair,
            )
        try:
            me = ev.to_mesh(preserve_all_data_layers=True, depsgraph=deps) if evaluated else ev.to_mesh()
            row.update(surface(me, np.asarray(ev.matrix_world), mm, area, evaluated))
        except (ValueError, RuntimeError) as e:
            if isinstance(e, RuntimeError) and not evaluated:
                raise
            flag(issues, "INVALID_EVALUATION", name, str(e))
            continue
        finally:
            ev.to_mesh_clear()
        if evaluated:
            data = row["evaluated"]
            for metric, code, fix in (
                ("invalid_quads", "EVAL_INVALID_QUAD", "Inspect flat or folded corners after modifiers."),
                ("collapsed_uv", "EVAL_COLLAPSED_UV", "Inspect UVs on generated faces and modifier seams."),
                ("nonfinite_uv", "EVAL_NONFINITE_UV", "Repair nonfinite UVs in the evaluated layer."),
            ):
                if data.get(metric):
                    first = "first_invalid_quad_face" if metric == "invalid_quads" else "first_" + metric + "_face"
                    flag(issues, code, name, fix, count=data[metric], face=data[first])
            if data.get("missing_uv"):
                flag(issues, "EVAL_MISSING_UV", name, "Check missing or incomplete evaluated UVs.", "REVIEW")
        if row["tiny"]:
            flag(
                issues,
                "TINY_TRIANGLE",
                name,
                "Inspect evaluated face and bevel, solidify or mirror settings.",
                "FAIL",
                count=row["tiny"],
                face=row["first_tiny_face"],
            )
        if name in visibility:
            flag(
                issues,
                "MODIFIER_VISIBILITY",
                name,
                "Some modifier visibility settings differ at render time.",
                "REVIEW",
            )
    heavy = sorted(rows, key=lambda k: -rows[k].get("triangles", 0))[:5]
    issues.sort(key=lambda i: (i["severity"] != "FAIL", evaluated and not i["code"].startswith("EVAL_")))
    report = dict(
        status=result(issues),
        scope="Original mesh UVs and control distances, active layer viewport evaluation with requested SubD levels.",
        subdivision=sub,
        uv=mode,
        unit_tile=tile,
        near_mm=gap,
        area_mm2=area,
        meshes=bases,
        instances=rows,
        issues=issues,
        heaviest=[dict(name=k, triangles=rows[k].get("triangles")) for k in heavy],
        brief=dict(
            meshes=len(bases),
            instances=len(rows),
            triangles=sum(v.get("triangles", 0) for v in rows.values()),
            first=[i["where"] + " / " + i["code"] for i in issues[:3]],
            look_at="report.json",
        ),
    )
    if evaluated:
        report["evaluated"] = True
        report["scope"] += " Per-instance evaluated quad corners and render UV triangles."
        counts = ("quads", "invalid_quads", "uv_triangles", "collapsed_uv", "nonfinite_uv", "missing_uv")
        summary = {k: sum(row.get("evaluated", {}).get(k, 0) for row in rows.values()) for k in counts}
        summary["invalid_meshes"] = sum("evaluated" not in row for row in rows.values())
        # The compact CLI shows only two examples. Prefer distinct faults over repeated copies.
        examples = {}
        for issue in issues:
            if issue["code"] in examples:
                continue
            label = issue["where"] + " / " + issue["code"]
            if "face" in issue:
                label += " face " + str(issue["face"])
            examples[issue["code"]] = label
            if len(examples) == 3:
                break
        report["brief"].update(topology=summary, first=list(examples.values()))
    return report


if __name__ == "__main__":
    src, target = sys.argv[sys.argv.index("--") + 1 :]
    write(target, run(read(src)))
