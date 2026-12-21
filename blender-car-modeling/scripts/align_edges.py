"""Plan / test whole quad-strip insertions on existing open edges. Never weld or decimate."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import argparse
import numpy as np
import bpy, bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from stations import boundary_plan
from quality import read, write, check, flag, result, summary
from mesh_tracking import positions, triangles
from place import group


def evaluate(ob, mm):
    bpy.context.view_layer.update()
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    try:
        return positions(me, np.array(ev.matrix_world), mm), triangles(me)
    finally:
        ev.to_mesh_clear()


def surface_distance(source, other):
    points, faces = source
    target, tri = other
    tree = BVHTree.FromPolygons(target.tolist(), tri.tolist(), all_triangles=True)
    samples = np.vstack([points, points[faces].mean(1)])
    check(
        len(samples) <= 400000,
        "Split the evaluated shell into independently audited regions.",
    )
    values = np.array([tree.find_nearest(Vector(x))[3] for x in samples])
    return dict(summary(values), xyz_m=samples[values.argmax()] / 1000)


def find_strip(bm, start, locked, all_edges):
    protected = [bm.edges.layers.float.get(n) for n in ["crease_edge", "bevel_weight_edge"]]
    path = []
    previous = None
    e = start
    while e not in path:
        if e.seam or not e.smooth or any(v in locked for v in e.verts):
            return None
        if any(k and e[k] > 1.0e-7 for k in protected):
            return None
        if e != start and e in all_edges:
            return None
        path.append(e)
        faces = [f for f in e.link_faces if f != previous]
        if not faces:
            return path
        if len(faces) != 1 or len(faces[0].verts) != 4:
            return None
        previous = faces[0]
        e = next(x for x in previous.edges if not set(x.verts) & set(e.verts))
    return None


def trial_insert(obj, bm, cfg, summary_data, issues):
    import uuid

    key = "_align_" + uuid.uuid4().hex[:10]
    layer = bm.verts.layers.int.new(key)
    bm.verts.ensure_lookup_table()
    lookup = list(bm.verts)
    for i, v in enumerate(lookup):
        v[layer] = i + 1
    refs = []
    for b in cfg["boundaries"]:
        ids = b["vertices"]
        check(min(ids) >= 0 and max(ids) < len(lookup), "Invalid mesh vertex ID")
        chain = [lookup[k] for k in ids]
        spans = [0] + [ids.index(b["landmarks"][k]) for k in cfg["landmark_order"]] + [len(chain) - 1]
        refs.append([chain[a : b + 1] for a, b in zip(spans, spans[1:])])
    locked = {lookup[i] for i in group(obj, "FairingLock") | group(obj, "GuideLock")}
    attr = obj.data.attributes.get("crease_vert")
    if attr:
        locked.update(lookup[i] for i, k in enumerate(attr.data) if k.value)

    def edge_for(a, b):
        e = bm.edges.get((a, b))
        check(e and e.is_boundary, "Reference chain is not an open mesh boundary")
        return e

    def all_edges():
        return {edge_for(a, b) for chain in refs for seq in chain for a, b in zip(seq, seq[1:])}

    all_edges()
    history = []
    if np.sum(summary_data["required_splits"]) > cfg.get("max_strips", 20):
        flag(
            issues,
            "STRIP_BUDGET",
            obj.name,
            "Split into smaller events or rebuild the lower-density patch.",
        )
        return history, None
    for side, chain in enumerate(refs):
        for seg, vertices in enumerate(chain):
            for step in range(int(summary_data["required_splits"][side, seg])):
                candidates = []
                ads = all_edges()
                for k, (a, b) in enumerate(zip(vertices, vertices[1:])):
                    start = edge_for(a, b)
                    path = find_strip(bm, start, locked, ads)
                    if path:
                        # Prefer long edges in strips with low dihedral change.
                        turn = max(e.calc_face_angle(0.0) for e in path)
                        length = (obj.matrix_world.to_3x3() @ (a.co - b.co)).length
                        if turn <= np.radians(cfg.get("max_dihedral", 35.0)):
                            candidates.append((length / (1 + 3 * turn), k, path))
                if not candidates:
                    flag(
                        issues,
                        "NO_SAFE_STRIP",
                        obj.name,
                        "The strip reaches a lock, crease, pole, second target or non-quad. Rebuild this band explicitly.",
                        edge_group=side,
                        segment=seg,
                    )
                    return history, None
                _, k, path = max(candidates, key=lambda r: r[0])
                a, b = vertices[k : k + 2]
                midpoint = (a.co + b.co) * 0.5
                ordered = [v[layer] for v in bm.verts]
                ref_ids = [[[v[layer] for v in seq] for seq in side_rows] for side_rows in refs]
                lock_ids = [v[layer] for v in locked]
                old_faces = len(bm.faces)
                data = bmesh.ops.subdivide_edges(bm, edges=path, cuts=1, use_grid_fill=True, smooth=0.0)
                layer = bm.verts.layers.int[key]
                created = [v for v in data["geom_split"] if isinstance(v, bmesh.types.BMVert)]
                for h, v in enumerate(created):
                    v[layer] = len(ordered) + 1 + h
                check(
                    len(created) == len(path) and len(bm.faces) == old_faces + len(path) - 1,
                    f"Unexpected topology change: {len(path)} edges, {len(created)} vertices and {len(bm.faces) - old_faces} faces",
                )
                mapping = {v[layer]: v for v in bm.verts}
                check(len(mapping) == len(bm.verts), "Boundary markers lost")
                for old, ids in zip(refs, ref_ids):
                    for lst, ids0 in zip(old, ids):
                        lst[:] = [mapping[i] for i in ids0]
                locked = {mapping[i] for i in lock_ids}
                middle = min(created, key=lambda v: (v.co - midpoint).length)
                check(
                    (middle.co - midpoint).length < 1.0e-5,
                    "Boundary midpoint not preserved",
                )
                vertices.insert(k + 1, middle)
                history.append(
                    dict(
                        boundary=side,
                        segment=seg,
                        boundary_local_edge=k,
                        split_edges=len(path),
                        location=list(obj.matrix_world @ middle.co),
                    )
                )
    bm.verts.index_update()
    bm.edges.index_update()
    bm.faces.index_update()
    bm.normal_update()
    check(
        all(len(f.verts) == 4 and f.calc_area() > 1.0e-12 for f in bm.faces),
        "Nonquad or collapsed face",
    )
    check(
        all((e.is_boundary or e.is_contiguous) for e in bm.edges),
        "Broken winding or loose geometry",
    )
    output = []
    for chain in refs:
        output.append([v.index for seq in chain for v in seq[:-1]] + [chain[-1][-1].index])
    bm.verts.layers.int.remove(layer)
    return history, output


def run(cfg, trial=None):
    p = boundary_plan(cfg)
    issues = []
    payload = dict(plan=p, issues=issues, trial=None)
    ob = bpy.context.scene.objects[cfg["object"]]
    check(ob.type == "MESH" and ob.mode == "OBJECT", "Need Object Mode mesh")
    check(
        ob.data.users == 1 and not ob.library and not ob.data.library and not ob.data.shape_keys,
        "Use independent local geometry without shape keys",
    )
    check(
        not ob.data.animation_data and not ob.animation_data,
        "Isolate the construction mesh first.",
    )
    check(
        all(m.type in ("SUBSURF", "MIRROR") and m.show_viewport == m.show_render for m in ob.modifiers),
        "Isolate construction modifiers",
    )
    check(
        any(
            m.type == "SUBSURF"
            and m.show_viewport
            and m.levels == m.render_levels
            and m.levels > 0
            and m.subdivision_type == "CATMULL_CLARK"
            for m in ob.modifiers
        ),
        "A matched live Catmull-Clark preview is required",
    )
    mm = bpy.context.scene.unit_settings.scale_length * 1000
    before = evaluate(ob, mm)
    bm = bmesh.new()
    try:
        bm.from_mesh(ob.data)
        check(all(len(f.verts) == 4 for f in bm.faces), "Use an isolated quad region")
        history, output = trial_insert(ob, bm, cfg, p, issues)
        payload.update(operations=history, matched_indices=output)
        if output is not None:
            before_points = positions(ob.data, np.array(ob.matrix_world), mm)
            bm.to_mesh(ob.data)
            ob.data.update()
            current = positions(ob.data, np.array(ob.matrix_world), mm)
            check(
                len(current) >= len(before_points)
                and np.allclose(current[: len(before_points)], before_points, rtol=0, atol=0.001),
                "Existing indices or control coordinates changed",
            )
            after = evaluate(ob, mm)
            delta = [surface_distance(before, after), surface_distance(after, before)]
            payload["surface_mm"] = delta
            worst = max(delta, key=lambda item: item["maximum"])
            check(cfg["max_subd_drift_mm"] > 0, "Positive surface budget required")
            if worst["maximum"] > cfg["max_subd_drift_mm"]:
                flag(
                    issues,
                    "STRIP_MOVES_SURFACE",
                    ob.name,
                    "New edge flow changes the subdivided skin. Fit measured rails or rebuild.",
                    xyz_m=worst["xyz_m"],
                    max_mm=worst["maximum"],
                )
            # Even successful alignment is not a license to fill unknown surface.
            if not issues and trial:
                bpy.ops.wm.save_as_mainfile(filepath=str(trial.resolve()), copy=True)
                payload["trial"] = trial.name
    finally:
        bm.free()
    payload.update(
        status=result(issues),
        scope="Edge correspondence only. No infill, weld or approval of intermediate shape.",
    )
    return payload


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("spec", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--trial", type=Path)
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    check(
        bpy.app.background and bpy.data.filepath and a.report.suffix == ".json" and not a.report.exists(),
        "Fresh report and background input required",
    )
    if a.trial:
        check(a.trial.suffix == ".blend" and not a.trial.exists(), "New file required")
    from vehicle_approval import native_guard

    if not native_guard(a.spec, a.report, "align"):
        sys.exit(0)
    r = run(read(a.spec), a.trial)
    write(a.report, r)
    print(r["status"], len(r["operations"]), "tested strip splits")
