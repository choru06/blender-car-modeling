"""Build the planned body in Blender, then measure the real Catmull-Clark result."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mesh_tracking import positions, triangles
from quality import check, flag, read, result, summary, write
from sheet import FOLD_MM, hard_edges, least_radius, radius_field, setback
from shell_geometry import connected, extent


def make(name, plan, level, mm, radius=FOLD_MM):
    data = bpy.data.meshes.new(name + " cage")
    data.from_pydata((plan["control"] / mm).tolist(), [], plan["quads"].tolist())
    data.update()
    data.polygons.foreach_set("use_smooth", [True] * len(data.polygons))
    index = {tuple(sorted(e.vertices)): e.index for e in data.edges}
    if len(plan["sharp"]):
        at = data.attributes.new("crease_edge", "FLOAT", "EDGE")
        strength = plan.get("strength", np.ones(len(plan["sharp"])))
        for (a, b), w in zip(plan["sharp"], strength):
            at.data[index[tuple(sorted((int(a), int(b))))]].value = float(w)
    if len(plan["corners"]):
        at = data.attributes.new("crease_vert", "FLOAT", "POINT")
        for v in plan["corners"]:
            at.data[int(v)].value = 1.0
    ids = {k: i for i, k in enumerate(sorted(set(plan["owner"].tolist())))}
    at = data.attributes.new("patch", "INT", "FACE")
    at.data.foreach_set("value", [ids[k] for k in plan["owner"].tolist()])
    ob = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(ob)
    sub = ob.modifiers.new("Design Catmull-Clark", "SUBSURF")
    sub.levels = sub.render_levels = level
    sub.boundary_smooth = "PRESERVE_CORNERS"
    if "rounds" in plan:
        sub.quality = int(plan["rounds"])  # fading and ending folds need more rounds before they settle
    if len(plan["sharp"]):
        bend(ob, plan, index, radius, mm)
    return ob


def bend(ob, plan, index, radius, mm):
    """Give every fold the radius a press can make. The cage keeps its clean single line."""
    data = ob.data
    use = {}
    for poly in data.polygons:
        for key in poly.edge_keys:
            use[tuple(sorted(key))] = use.get(tuple(sorted(key)), 0) + 1
    inner = [k for k in (tuple(sorted((int(a), int(b)))) for a, b in plan["sharp"]) if use.get(k) == 2]
    if not inner:
        return
    weight = data.attributes.new("bevel_weight_edge", "FLOAT", "EDGE")
    for i, k in enumerate(inner):
        weight.data[index[k]].value = i + 1.0  # carried unchanged to the subdivided edges
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    me = ob.evaluated_get(dg).to_mesh()
    tag = np.empty(len(me.edges), "f")
    me.attributes["bevel_weight_edge"].data.foreach_get("value", tag)
    sides = {}
    for poly in me.polygons:
        for key in poly.edge_keys:
            sides.setdefault(tuple(sorted(key)), []).append(poly.normal.copy())
    turns = [[] for _ in inner]
    for e, t in zip(me.edges, tag):
        pair = sides.get(tuple(sorted(e.vertices)), ())
        if t > 0.5 and len(pair) == 2:
            turns[int(round(t)) - 1].append(np.degrees(pair[0].angle(pair[1], 0.0)))
    ob.evaluated_get(dg).to_mesh_clear()
    turn = np.array([np.mean(t) if t else 0.0 for t in turns])
    if "radius" in plan:
        own = {tuple(sorted((int(a), int(b)))): float(r) for (a, b), r in zip(plan["sharp"], plan["radius"])}
        radius = np.array([own[k] for k in inner])
    real = np.maximum(radius, least_radius(turn))
    # Where the line fades out the strip narrows but never stops, or its end would pinch the skin.
    reach = np.maximum(setback(turn, real), 0.4)
    top = max(float(reach.max()), 1e-3)
    for k, r in zip(inner, reach):
        weight.data[index[k]].value = float(r / top)
    mod = ob.modifiers.new("Sheet metal radius", "BEVEL")
    mod.limit_method = "WEIGHT"
    mod.offset_type = "OFFSET"
    mod.width = top / mm
    mod.segments = 4
    mod.use_clamp_overlap = True
    mod.harden_normals = True
    ob["fold_reach_mm"] = top
    ob["fold_turn_deg"] = [float(turn.min()), float(turn.max())]
    ob["fold_radius_mm"] = [float(real[turn > 1].min()), float(real[turn > 1].max())] if (turn > 1).any() else []


def surface(ob, mm):
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        return positions(me, np.array(ev.matrix_world), mm), triangles(me)
    finally:
        ev.to_mesh_clear()


def reach(tree, pts):
    return np.array([tree.find_nearest(Vector(p))[3] for p in pts])


def facing(p, tri):
    n = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]


def settled(a, b):
    """How much the skin still changes when its quads get smaller. Correct vertices prove
    nothing about the surface between them, and a coarse cage bulges exactly there."""
    (p, tri), (q, other) = a, b
    tree = BVHTree.FromPolygons(q.tolist(), other.tolist(), all_triangles=True)
    n, m = facing(p, tri), facing(q, other)
    centre = p[tri].mean(1)
    pick = np.arange(0, len(tri), max(1, len(tri) // 12000))
    hits = [tree.find_nearest(Vector(centre[i])) for i in pick]
    gap = np.array([h[3] for h in hits])
    turn = np.degrees(np.arccos(np.clip([n[i] @ m[h[2]] for i, h in zip(pick, hits)], -1, 1)))
    return dict(gap_p95_mm=float(np.percentile(gap, 95)), turn_p95_deg=float(np.percentile(turn, 95)))


def radius_of(spec):
    return radius_field(spec.get("fold_radius_mm", FOLD_MM), "fold_radius_mm", 1)


def judge(ob, plan, note, samples, spec, mm):
    issues, assumptions = [], []
    name = ob.name
    p, tri = surface(ob, mm)

    def bare(*names):
        mods = [m for m in ob.modifiers if m.type in names]
        for m in mods:
            m.show_viewport = False
        bpy.context.view_layer.update()
        found = surface(ob, mm)
        for m in mods:
            m.show_viewport = True
        bpy.context.view_layer.update()
        return found

    raw, raw_tri = bare("SUBSURF", "BEVEL")
    line = bare("BEVEL")[0] if "fold_reach_mm" in ob else p
    stats = dict(note, dimensions=extent(p))
    # Blender keeps the original vertices first. A changed rule would show up here at once.
    miss = np.linalg.norm(line[: len(plan["target"])] - plan["target"], axis=1)
    stats["limit_mm"] = float(miss.max())
    if miss.max() > 0.5:
        flag(issues, "SUBD_MISMATCH", name, "The subdivided surface left the plan.", mm=float(miss.max()))
    if "fold_reach_mm" in ob:
        stats["folds"] = dict(
            turn_deg=list(ob["fold_turn_deg"]), radius_mm=list(ob["fold_radius_mm"]), reach_mm=ob["fold_reach_mm"]
        )
    edge = hard_edges(p, tri)
    stats["hard_edges"] = edge["count"]
    if edge["count"]:
        flag(issues, "HARD_EDGE", name, "Sheet metal has no edge without a radius. List this line in creases.",
             xyz_mm=edge["xyz_mm"][0], length_mm=edge["length_mm"], turn_deg=float(edge["turn_deg"].max()))  # fmt: skip
    skin = connected(tri)
    stats["topology"] = skin
    if skin["components"] != 1 or note["pieces"] != 1:
        flag(issues, "SEPARATE_SKINS", name, "Connect every patch to its neighbour along a shared curve.")
    if skin["nonmanifold_edges"] or skin["inconsistent_orientation"]:
        flag(issues, "SKIN_TOPOLOGY", name, "Remove overlapping patches.", metrics=skin)
    owner = plan["owner"]
    for key, values, bad, code, action in (
        ("fold", plan["fold"], plan["fold"] < 0.35, "TWISTED_PATCH", "Check side order, spans and corners."),
        ("aspect", plan["aspect"], plan["aspect"] > spec.get("max_aspect", 12), "STRETCHED_QUADS",
         "Split this patch or move its corner."),
    ):  # fmt: skip
        stats[key] = float(values.min() if key == "fold" else values.max())
        if bad.any():
            where = sorted(set(owner[bad].tolist()))
            flag(issues, code, where[0], action, patches=where[:8], quads=int(bad.sum()))
    tree = BVHTree.FromPolygons(p.tolist(), tri.tolist(), all_triangles=True)
    hit = next(((a, b) for a, b in tree.overlap(tree) if a < b and not set(tri[a]) & set(tri[b])), None)
    if hit:
        flag(issues, "SKIN_INTERSECTION", name, "The body passes through itself.", xyz_mm=p[tri[hit[0]][0]])
    drift = {}
    for key, pts in samples.items():
        kind, *rest = key.split("/")
        if kind == "guide":
            curve = "/".join(rest[1:])
            drift[curve] = max(drift.get(curve, 0.0), float(reach(tree, pts).max()))
    worst = sorted(drift.items(), key=lambda e: -e[1])
    limit = float(spec.get("guide_mm", 4))
    stats["guide_mm"] = dict(worst[:6])
    if worst and worst[0][1] > limit:
        flag(issues, "GUIDE_DRIFT", worst[0][0], "Use smaller quads or repair this curve.",
             mm=worst[0][1], limit=limit)  # fmt: skip
    base_tree = BVHTree.FromPolygons(raw.tolist(), raw_tri.tolist(), all_triangles=True)
    base = reach(base_tree, p[:: max(1, len(p) // 20000)])
    stats["base_mm"] = summary(base)
    if stats["base_mm"]["p95"] > float(spec.get("base_p95_mm", 12)):
        flag(issues, "BASE_CAGE", name, "The shape depends too much on subdivision. Use smaller quads.",
             mm=stats["base_mm"]["p95"])  # fmt: skip
    held = {}
    for key, pts in samples.items():
        if key.startswith("check/"):
            held[key[6:]] = summary(reach(tree, pts))
    stats["held"] = held
    bound = float(spec.get("check_mm", 30))
    for key, s in held.items():
        if s["maximum"] > bound:
            flag(issues, "HELD_CURVE_MISS", key, "The body misses a curve it was not shaped by. Add a section.",
                 mm=s["maximum"], median_mm=s["median"])  # fmt: skip
    if spec.get("mirror", True):
        m = reach(tree, p[:: max(1, len(p) // 4000)] * [1, -1, 1])
        stats["mirror_mm"] = float(m.max())
        if m.max() > 0.5:
            flag(issues, "MIRROR_DRIFT", name, "The two halves differ.", mm=float(m.max()))
    if "folds" in stats and "fold_radius_mm" not in spec:
        flag(assumptions, "FOLD_RADIUS_ASSUMED", name,
             "No radius was measured for the fold lines. Read it from a close photo and set fold_radius_mm.",
             "REVIEW", radius_mm=stats["folds"]["radius_mm"])  # fmt: skip
    if "folds" in stats and max(stats["folds"]["radius_mm"], default=0) > radius_of(spec) + 0.01:
        flag(assumptions, "FOLD_AT_LIMIT", name,
             "A flat fold cannot be pressed this sharp. The smallest possible radius is used there.",
             "REVIEW", radius_mm=stats["folds"]["radius_mm"], turn_deg=stats["folds"]["turn_deg"])  # fmt: skip
    if not held:
        flag(assumptions, "SHAPE_UNCHECKED", name, "List independent sections in check.", "REVIEW")
    if note["bridges"]:
        flag(assumptions, "ASSUMED_EDGE", name, "These patches use undrawn boundaries.", "REVIEW",
             patches=note["bridges"])  # fmt: skip
    off = [r for r in note["unlisted"] if r["median_mm"] > 15]
    if off:
        flag(assumptions, "CURVES_OFF_SKIN", off[0]["curve"],
             "Approved curves away from the body. Fit them, or confirm that they are separate parts.",
             "REVIEW", curves=off)  # fmt: skip
    return dict(stats, status=result(issues), issues=issues, assumptions=assumptions)


def run(spec, plan, folder, out, trial):
    scene = bpy.context.scene
    mm = scene.unit_settings.scale_length * 1000
    name = spec["object"]
    check(name not in scene.objects, "Choose another body name")
    level = spec.get("level", 2)
    check(level in (1, 2, 3), "Use level 1..3")
    with np.load(folder / "samples.npz") as f:
        samples = {k: f[k] for k in f.files}
    gap_limit = float(spec.get("settle_mm", 2.0))
    turn_limit = float(spec.get("settle_deg", 3.0))
    attempts, plans, skins, chosen = [], [], [], None

    def drop(ob):
        me = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        bpy.data.meshes.remove(me)

    for i, (file, note) in enumerate(zip(plan["files"], plan["notes"])):
        with np.load(folder / file) as f:
            data = {k: f[k] for k in f.files}
        ob = make(name, data, level, mm, radius_of(spec))
        rec = judge(ob, data, note, samples, spec, mm)
        attempts.append(rec)
        plans.append(data)
        skins.append(surface(ob, mm))
        drop(ob)
        if i and attempts[i - 1]["status"] == "PASS" and rec["status"] == "PASS":
            change = settled(skins[i - 1], skins[i])
            attempts[i - 1]["finer_change"] = change
            if change["gap_p95_mm"] <= gap_limit and change["turn_p95_deg"] <= turn_limit:
                chosen = i - 1
                break
    if chosen is None:
        # Nothing finer agreed with it. Keep the finest valid body and say so.
        chosen = next((i for i in range(len(attempts) - 1, -1, -1) if attempts[i]["status"] == "PASS"), None)
        if chosen is not None:
            flag(attempts[chosen]["assumptions"], "SHAPE_NOT_SETTLED", name,
                 "The skin still changes with quad size. Add a smaller quad_mm or a section.", "REVIEW")  # fmt: skip
    best = attempts[chosen] if chosen is not None else None
    if best:
        best["assumptions"] = plan.get("layout", []) + best["assumptions"]
    ob = make(name, plans[chosen], level, mm, radius_of(spec)) if best else None
    last = best or attempts[-1]
    estimated = scene.get("guide_basis") == "estimated"
    issues = list(last["issues"])
    if best and not estimated:
        # The measured route has no accepted unknowns, so an open question still holds the file.
        issues += last["assumptions"]
    status = "ESTIMATE" if best and estimated else result(issues)
    payload = dict(
        status=status,
        scope="One continuous uncut body. Panel cuts, details and wheels are separate steps.",
        basis="estimated" if estimated else "measured",
        attempts=attempts,
        issues=issues,
        assumptions=last["assumptions"],
        trial=None,
        ready_for_panel_trial=False,
        brief=dict(quads=last["quads"], quad_mm=last["quad_mm"], tried=len(attempts),
                   settled=bool(best) and "finer_change" in last and chosen < len(attempts) - 1,
                   guide_mm=round(max(last["guide_mm"].values(), default=0), 2),
                   base_p95_mm=round(last["base_mm"]["p95"], 2),
                   held_mm={k: round(v["maximum"], 1) for k, v in list(last["held"].items())[:5]}),
    )  # fmt: skip
    if status in ("PASS", "ESTIMATE") and trial:
        check(trial.suffix == ".blend" and not trial.exists(), "Fresh .blend required")
        from hierarchy import Vehicle

        ob["shape_basis"] = payload["basis"]
        rig = Vehicle(spec.get("root", "Vehicle"))
        rig.assign([ob], "master")
        bpy.ops.object.select_all(action="DESELECT")
        ob.select_set(True)
        bpy.context.view_layer.objects.active = ob
        bpy.ops.wm.save_as_mainfile(filepath=str(trial.resolve()), copy=True)
        payload["trial"] = trial.name
    write(out, payload)
    print("Body", status, last["quads"], "quads, attempts", len(attempts))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("spec", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("plan", type=Path)
    p.add_argument("--trial", type=Path)
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    check(bpy.app.background and bpy.data.filepath, "Open the approved guide file in the background")
    from vehicle_approval import native_guard

    if not native_guard(a.spec, a.report, "shell"):
        sys.exit(0)
    plan = read(a.plan)
    check(plan["spec"] == read(a.spec), "The plan belongs to another request")
    run(read(a.spec), plan, a.plan.parent, a.report, a.trial)
