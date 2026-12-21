"""Agent placement: measure an inverse response, test a disposable candidate, save only on pass."""

from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from quality import read, write, result, flag, check, summary
from mesh_tracking import SiteTracker, get_targets, positions, triangles


def group(obj, name):
    g = obj.vertex_groups.get(name)
    if not g:
        return set()
    return {
        v.index for v in obj.data.vertices if any(w.group == g.index and w.weight > 0 for w in v.groups)
    }


def inputs(obj, spec, tracker):
    me = obj.data
    edges = [tuple(e.vertices) for e in me.edges]
    neighbors = {i: set() for i in range(len(me.vertices))}
    for a, b in edges:
        neighbors[a].add(b)
        neighbors[b].add(a)
    area = set(tracker.controls)
    rings = spec.get("rings", 1)
    check(isinstance(rings, int) and 0 <= rings <= 6, "Choose 0..6 local rings")
    for _ in range(rings):
        area |= set().union(*(neighbors[k] for k in area))
    if "editable" in spec:
        check(set(spec["editable"]) <= neighbors.keys(), "Bad editable vertex ID")
        area &= set(spec["editable"])
    if "group" in spec:
        check(obj.vertex_groups.get(spec["group"]) is not None, "Unknown editable group")
        area &= group(obj, spec["group"])
    locked = set(spec.get("locked", [])) | group(obj, "FairingLock") | group(obj, "GuideLock")
    check(locked <= neighbors.keys(), "Bad locked ID")
    if not spec.get("allow_features", False):
        for key in ("crease_edge", "sharp_edge", "bevel_weight_edge"):
            a = me.attributes.get(key)
            if a:
                for e in me.edges:
                    if a.data[e.index].value:
                        locked.update(e.vertices)
        a = me.attributes.get("crease_vert")
        if a:
            locked.update(i for i, v in enumerate(a.data) if v.value)
        for e in me.edges:
            if e.use_seam:
                locked.update(e.vertices)
    available = sorted(area - locked)
    check(
        available,
        "No editable vertices. Check the ring, group, feature and lock policies.",
    )
    axes = spec.get("move_axes", "xyz")
    check(
        axes and set(axes) <= set("xyz") and len(set(axes)) == len(axes),
        "Use unique world move axes",
    )
    mirrors = [m for m in obj.modifiers if m.type == "MIRROR" and m.show_viewport]
    dirs = []
    for i in available:
        constraints = []
        for k, c in enumerate("xyz"):
            if c not in axes:
                constraints.append(np.eye(3)[k])
        for m in mirrors:
            mirror = np.array((m.mirror_object or obj).matrix_world.inverted())
            local = mirror @ np.r_[tracker.original[i] / tracker.mm, 1.0]
            for k, enabled in enumerate(m.use_axis):
                if enabled and abs(local[k]) <= max(m.merge_threshold, 1.0e-5):
                    constraints.append(mirror[k, :3])
        if constraints:
            _, s, vh = np.linalg.svd(constraints, full_matrices=True)
            degrees = vh[sum(s > 1.0e-9) :]
        else:
            degrees = np.eye(3)
        for d in degrees:
            dirs.append((i, d))
    check(
        0 < len(dirs) <= 360,
        "Use a smaller group or choose a free axis. Max 360 local DOFs.",
    )
    return dirs, edges, sorted(locked & area)


def face_health(before, after, faces, settings, name, issues):
    def normals(x):
        t = x[faces]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        area = np.linalg.norm(n, axis=1)
        return n / np.maximum(area[:, None], 1.0e-12), area

    na, a = normals(before)
    nb, b = normals(after)
    cosine = np.sum(na * nb, axis=1)
    ratio = b / np.maximum(a, 1.0e-12)
    bad = (
        (cosine < np.cos(np.radians(settings.get("max_turn_deg", 35))))
        | (ratio < 0.25)
        | (ratio > 4.0)
        | (b < 1.0e-8)
    )
    if bad.any():
        j = int(np.where(bad)[0][0])
        flag(
            issues,
            "FOLD_OR_STRETCH",
            name,
            "Split the adjustment or add support loops before moving this point.",
            count=int(bad.sum()),
            xyz_m=after[faces[j]].mean(0) / 1000,
        )
    return dict(
        bad_count=int(bad.sum()),
        min_area_ratio=float(min(ratio)),
        max_turn_deg=float(np.degrees(np.arccos(np.clip(min(cosine), -1, 1)))),
    )


def cage_distance(tracker, high):
    # Turn off only subdivision, leaving Mirror and other permitted construction intact.
    subs = [m for m in tracker.obj.modifiers if m.type == "SUBSURF" and m.show_viewport]
    try:
        for m in subs:
            m.show_viewport = False
        tracker.dg.update()
        ev = tracker.obj.evaluated_get(tracker.dg)
        me = ev.to_mesh()
        try:
            low = positions(me, np.array(ev.matrix_world), tracker.mm)
            lf = triangles(me)
        finally:
            ev.to_mesh_clear()
    finally:
        for m in subs:
            m.show_viewport = True
        tracker.dg.update()

    def directed(p, f, q, g):
        tree = BVHTree.FromPolygons(q.tolist(), g.tolist(), all_triangles=True)
        ix = np.linspace(0, len(p) - 1, min(len(p), 8000), dtype=int)
        j = np.linspace(0, len(f) - 1, min(len(f), 4000), dtype=int)
        sample = np.vstack([p[ix], p[f[j]].mean(1)])
        d = np.array([tree.find_nearest(Vector(v))[3] for v in sample])
        return dict(summary(d), xyz_m=sample[d.argmax()] / 1000)

    a = directed(low, lf, high, tracker.f)
    b = directed(high, tracker.f, low, lf)
    return dict(cage_to_smooth_mm=a, smooth_to_cage_mm=b, max_mm=max(a["maximum"], b["maximum"]))


def solve(tracker, spec):
    ob = tracker.obj
    rows = tracker.rows
    base = tracker.original.copy()
    issues = []
    dirs, edges, locked = inputs(ob, spec, tracker)
    max_move = float(spec["max_move_mm"])
    cage_tol = float(spec["cage_tolerance_mm"])
    max_shape = float(spec["max_shape_mm"])
    check(
        0 < max_move < 1000 and 0 < cage_tol < 1000 and 0 < max_shape < 1000,
        "Positive mm budgets required",
    )
    before = tracker.values(tracker.p0)
    base_before = tracker.values(base, True)
    goal = np.array([p if r["guard"] else r["target_mm"] for p, r in zip(before, rows)])
    active = sorted({i for i, d in dirs})
    index = {i: j for j, i in enumerate(active)}
    W = np.zeros((len(active), 3, len(dirs)))
    for k, (i, d) in enumerate(dirs):
        W[index[i], :, k] = d

    def controls(x):
        p = base.copy()
        p[active] += W @ x
        return p

    components = [(i, j) for i, r in enumerate(rows) for j in r["dimensions"]]

    def flat(v):
        return np.array([v[i, j] for i, j in components])

    scale = np.array([rows[i]["tol"] for i, j in components])
    raw_scale = np.array([rows[i]["tol"] if rows[i]["guard"] else cage_tol for i, j in components])
    raw_goal = np.array([base_before[i] if r["guard"] else goal[i] for i, r in enumerate(rows)])
    shape0 = cage_distance(tracker, tracker.p0)
    regularize = []
    for i, j in edges:
        if i in index or j in index:
            regularize.append((W[index[i]] if i in index else 0) - (W[index[j]] if j in index else 0))
    smooth_weight = float(spec.get("smooth_weight", 0.12))
    check(0 <= smooth_weight <= 10, "smooth_weight must be in 0..10")
    reg = np.vstack([np.eye(len(dirs)) * 0.10, *[r * smooth_weight for r in regularize]]) / max_move
    x = np.zeros(len(dirs))
    step = max(0.15, min(2.0, max_move * 0.5))
    # Measure Blender in this scene, rather than assuming a fixed smoothing stencil.
    # Only Mirror and Catmull-Clark before/after the targets are supported.
    response = []
    raw = []
    for k in range(len(dirs)):
        pulse = np.zeros_like(x)
        pulse[k] = step
        p = controls(pulse)
        tracker.set_world(p)
        measured = tracker.values(tracker.evaluate())
        response.append(flat(measured - before) / step)
        raw.append(flat(tracker.values(p, True) - base_before) / step)
    J = np.stack(response, axis=1)
    B = np.stack(raw, axis=1)
    b = flat(goal - before)
    rb = flat(raw_goal - base_before)

    # Prioritize the smooth shape. Penalize raw errors that threaten the base budget.
    def update(cage_weights):
        A = np.vstack([J / scale[:, None], B * cage_weights[:, None] / raw_scale[:, None], reg])
        y = np.r_[b / scale, rb * cage_weights / raw_scale, np.zeros(len(reg))]
        z = np.linalg.lstsq(A, y, rcond=1.0e-8)[0]
        k = W @ z
        lengths = np.linalg.norm(k, axis=1)
        for col, (i, _) in enumerate(dirs):
            if lengths[index[i]] > max_move:
                z[col] *= (max_move * 0.9998) / lengths[index[i]]
        return z

    candidates = []
    for w in (0.002, 0.04, 0.35, 1.2, 3.0):
        z = update(np.full(len(b), w))
        dz = J @ z - b
        db = B @ z - rb
        score = 0.0
        start = 0
        for r in rows:
            stop = start + len(r["dimensions"])
            score = max(
                score,
                np.linalg.norm(dz[start:stop]) / r["tol"],
                np.linalg.norm(db[start:stop]) / (r["tol"] if r["guard"] else cage_tol),
            )
            start = stop
        candidates.append((score, z))
        if score < 0.6:
            break
    x = min(candidates, key=lambda c: c[0])[1]
    tracker.set_world(controls(x))
    candidate = positions(tracker.me, tracker.world, tracker.mm)
    final = tracker.evaluate(strict=True)
    final_site = tracker.values(final)
    base_after = tracker.values(candidate, True)
    shape1 = cage_distance(tracker, final)
    moves = []
    for i in active:
        d = candidate[i] - base[i]
        if np.linalg.norm(d) < 1.0e-5:
            continue
        moves.append(
            dict(
                vertex=i,
                from_mm=base[i],
                to_mm=candidate[i],
                delta_mm=d,
                distance_mm=np.linalg.norm(d),
                local_blender=tuple(tracker.me.vertices[i].co),
            )
        )
    moves.sort(key=lambda a: -a["distance_mm"])
    if moves and moves[0]["distance_mm"] > max_move + 0.0001:
        flag(
            issues,
            "MOVEMENT_BUDGET",
            ob.name,
            "Reduce displacement or increase the editable support region.",
        )
    if any(not np.array_equal(candidate[i], base[i]) for i in locked):
        flag(
            issues,
            "LOCK_MOVED",
            ob.name,
            "Reject this trial and inspect the lock definition.",
        )
    records = []
    for i, r in enumerate(rows):
        ch = r["dimensions"]

        def distance(p, q, ch=ch):
            return np.linalg.norm((p - q)[ch])

        error = distance(final_site[i], goal[i])
        raw_error = distance(base_after[i], raw_goal[i])
        rec = dict(
            id=r["id"],
            guard=r["guard"],
            axes=r.get("axes", "xyz"),
            goal_mm=goal[i],
            base_goal_mm=raw_goal[i],
            before_mm=before[i],
            after_mm=final_site[i],
            before_error_mm=distance(before[i], goal[i]),
            after_error_mm=error,
            cage_mm=base_after[i],
            cage_error_mm=raw_error,
        )
        records.append(rec)
        if error > r["tol"] + 0.0001:
            flag(
                issues,
                "GUARD_DRIFT" if r["guard"] else "TARGET_MISS",
                r["id"],
                "Widen the allowed control ring, resolve conflicting targets or insert a local support loop.",
                mm=error,
                xyz_m=final_site[i] / 1000,
            )
        if raw_error > (r["tol"] if r["guard"] else cage_tol) + 0.0001:
            flag(
                issues,
                "CAGE_MISS",
                r["id"],
                "Subdivision hides a coarse-cage displacement. Add a supporting control row.",
                mm=raw_error,
                xyz_m=base_after[i] / 1000,
            )
    if shape1["max_mm"] > max_shape:
        flag(
            issues,
            "BASE_SHAPE",
            ob.name,
            "Refine the base cage first. Never rely on subdivision to hide the mismatch.",
            mm=shape1["max_mm"],
            limit_mm=max_shape,
        )
    delta = np.linalg.norm(final - tracker.p0, axis=1)
    if max(delta) > spec.get("max_evaluated_move_mm", max_move) + 0.0005:
        flag(
            issues,
            "EVALUATED_DRIFT",
            ob.name,
            "Reduce the trial movement.",
            mm=max(delta),
            xyz_m=final[delta.argmax()] / 1000,
        )
    safety = dict(
        cage=face_health(base, candidate, tracker.base_faces, spec, "cage", issues),
        smooth=face_health(tracker.p0, final, tracker.f, spec, "subdivision", issues),
    )
    report = dict(
        status=result(issues),
        issues=issues,
        object=ob.name,
        controls=moves,
        targets=records,
        locked=locked,
        degrees_of_freedom=len(dirs),
        response_rank=int(np.linalg.matrix_rank(J)),
        shape_before=shape0,
        shape_after=shape1,
        peak_evaluated_move_mm=float(max(delta)),
        safety=safety,
        estimated_response_error_mm=float(np.max(abs(flat(final_site - before) - J @ x))),
    )
    return (
        report,
        np.array([tuple(v.co) for v in tracker.me.vertices], dtype="f"),
        final,
    )


def annotate(report, dest, mm):
    # Positions are in real scale. No mesh data or modifier stack is changed.
    check(dest.suffix == ".blend" and not dest.exists(), "New hint blend required")
    col = bpy.data.collections.new("3D placement | " + report["status"])
    bpy.context.scene.collection.children.link(col)

    def marker(name, p, style, size):
        obj = bpy.data.objects.new(name, None)
        col.objects.link(obj)
        obj.location = Vector(p) / mm
        obj.empty_display_type = style
        obj.empty_display_size = size / mm
        obj.show_in_front = True
        obj.show_name = True
        obj.hide_render = True
        return obj

    for move in report["controls"]:
        i = move["vertex"]
        d = Vector(move["delta_mm"])
        if d.length < 0.001:
            continue
        name = f"v{i}: ({d.x:+.3f}, {d.y:+.3f}, {d.z:+.3f}) mm"
        obj = marker(name, move["from_mm"], "SINGLE_ARROW", d.length)
        obj.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
        obj["target world mm"] = move["to_mm"].tolist()
    for r in report["targets"]:
        marker(
            ("guard " if r["guard"] else "goal ") + r["id"],
            r["goal_mm"],
            "SPHERE",
            0.45,
        )
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            v = area.spaces.active
            v.overlay.show_overlays = True
            v.overlay.show_extras = True
            v.clip_start = min(v.clip_start, 0.1 / mm)
            p = np.array([r["goal_mm"] for r in report["targets"]])
            v.region_3d.view_location = Vector(p.mean(0)) / mm
            v.region_3d.view_distance = max(120.0, np.ptp(p, axis=0).max() * 1.2) / mm
    bpy.ops.wm.save_as_mainfile(filepath=str(dest.resolve()), copy=True)


def save_trial(obj, report, local, expected, mm, dest):
    check(dest.suffix == ".blend" and not dest.exists(), "Fresh trial filename required")
    obj.data.vertices.foreach_set("co", local.reshape(-1))
    obj.data.update()
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        p = positions(me, np.array(ev.matrix_world), mm)
        check(
            p.shape == expected.shape and np.max(abs(p - expected)) < 0.001,
            "Removing measurement tags changed evaluated geometry",
        )
    finally:
        ev.to_mesh_clear()
    bpy.ops.wm.save_as_mainfile(filepath=str(dest.resolve()), copy=True)
    report["trial"] = dest.name


def place(spec, out, trial=None, hints=None):
    scene = bpy.context.scene
    ob = scene.objects[spec["object"]]
    check(ob.type == "MESH" and ob.mode == "OBJECT", "Specify an Object Mode mesh")
    check(
        ob.data.users == 1 and not ob.library and not ob.data.library and not ob.data.shape_keys,
        "Use an independent local mesh without shape keys",
    )
    enabled = [m for m in ob.modifiers if m.show_viewport]
    check(
        all(m.show_viewport == m.show_render for m in ob.modifiers),
        "Match render and viewport stacks first",
    )
    check(
        all(m.type in ("SUBSURF", "MIRROR") for m in enabled),
        "Use the construction shell with only Mirror and Subdivision enabled. Validate detail modifiers on a separate copy.",
    )
    subs = [m for m in enabled if m.type == "SUBSURF"]
    check(
        len(subs) == 1
        and subs[0].subdivision_type == "CATMULL_CLARK"
        and subs[0].levels == subs[0].render_levels
        and subs[0].levels >= 1,
        "Use one live Catmull-Clark with equal positive preview/render levels",
    )
    check(
        not any(m.type == "MIRROR" and any(m.use_bisect_axis) for m in enabled),
        "Use a pre-cut mirrored shell",
    )
    mm = scene.unit_settings.scale_length * 1000
    rows = get_targets(spec, scene, mm)
    with SiteTracker(ob, mm, rows, spec.get("max_pick_mm", 3.0)) as tracker:
        report, co, expected = solve(tracker, spec)
    report["trial"] = None
    if trial and report["status"] == "PASS":
        original = np.array([tuple(v.co) for v in ob.data.vertices], dtype="f")
        try:
            save_trial(ob, report, co, expected, mm, trial)
        finally:
            ob.data.vertices.foreach_set("co", original.reshape(-1))
            ob.data.update()
            bpy.context.view_layer.update()
    if hints:
        annotate(report, hints, mm)
    write(out, report)
    print(report["status"], len(report["controls"]), "controls", report["trial"])
    for step in report["controls"][:6]:
        print(
            "v",
            step["vertex"],
            "delta mm",
            step["delta_mm"].round(4),
            "to mm",
            step["to_mm"].round(4),
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("spec", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--trial", type=Path)
    p.add_argument("--hints", type=Path)
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    check(
        bpy.app.background and bpy.data.filepath and not a.report.exists() and a.report.suffix == ".json",
        "Fresh report and saved background file required",
    )
    files = [f for f in [a.trial, a.hints] if f]
    check(
        len(set(files)) == len(files) and all(not f.exists() and f.suffix == ".blend" for f in files),
        "Use distinct new .blend paths",
    )
    from vehicle_approval import native_guard

    if not native_guard(a.spec, a.report, "place"):
        sys.exit(0)
    place(read(a.spec), a.report, a.trial, a.hints)
