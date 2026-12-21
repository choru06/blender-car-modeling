"""Bounded minimum variation fairing on sparse quad cages. Blender + NumPy."""

import argparse, json, sys
from pathlib import Path
import bpy, bmesh
import numpy as np
from mathutils import Vector


def group(ob, name):
    g = ob.vertex_groups.get(name)
    return {
        v.index
        for v in ob.data.vertices
        if g and any(w.group == g.index and w.weight > 0 for w in v.groups)
    }


def stencils(ob, p):
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.index_update()
    bm.edges.index_update()
    hard = set()
    for key in ("crease_edge", "bevel_weight_edge", "sharp_edge"):
        a = me.attributes.get(key)
        if a and a.domain == "EDGE":
            for e in me.edges:
                if a.data[e.index].value:
                    hard.update(e.vertices)
    a = me.attributes.get("crease_vert")
    if a:
        hard.update(i for i, v in enumerate(a.data) if v.value)
    for e in bm.edges:
        if e.seam or not e.is_contiguous or e.calc_face_angle(0) > 0.61:
            hard.update(v.index for v in e.verts)
    for v in bm.verts:
        if len(v.link_edges) != 4 or not v.is_manifold or any(len(f.verts) != 4 for f in v.link_faces):
            hard.add(v.index)
    rows = []
    for e in bm.edges:
        a, b = e.verts
        if a.index in hard or b.index in hard:
            continue
        ends = []
        for v in (a, b):
            opp = [k for k in v.link_edges if k != e and not set(k.link_faces).intersection(e.link_faces)]
            if len(opp) == 1:
                ends.append(opp[0].other_vert(v).index)
        if len(ends) == 2:
            rows.append([ends[0], a.index, b.index, ends[1]])
    bm.free()
    if not rows:
        raise ValueError("No regular four-point spans")
    ids = np.array(rows)
    h = np.linalg.norm(np.diff(p[ids], axis=1), axis=2)
    ok = (h.min(1) > 1e-5) & (h.max(1) < 3 * h.min(1))
    ids, h = ids[ok], h[ok]
    if not len(h):
        raise ValueError("No well spaced spans")
    t = np.cumsum(np.column_stack((np.zeros(len(h)), h)), axis=1)
    # Third divided difference scaled by mean spacing cubed.
    c = np.array(
        [6 * h.mean(1) ** 3 / np.prod(t[:, k, None] - np.delete(t, k, axis=1), axis=1) for k in range(4)]
    ).T
    return ids, c, hard | group(ob, "FairingLock")


def solve(ob, cap, strength, steps, guides, axis="all"):
    me = ob.data
    if ob.mode != "OBJECT" or ob.type != "MESH":
        raise ValueError("Object Mode mesh required")
    if cap and (ob.library or me.library or me.shape_keys or me.users != 1):
        raise ValueError("Use local single-user cage without shape keys")
    M = ob.matrix_world.copy()
    inv = M.to_3x3().inverted()
    scale = bpy.context.scene.unit_settings.scale_length * 1000
    p = np.array([tuple(M @ v.co) for v in me.vertices]) * scale
    n = np.array([tuple((inv.transposed() @ v.normal).normalized()) for v in me.vertices])
    ids, c, hard = stencils(ob, p)
    zone = group(ob, "FairZone")
    if zone:
        within = np.zeros(len(p), bool)
        within[list(zone)] = True
        keep = within[ids].all(1)
        ids, c = ids[keep], c[keep]
    if axis != "all":
        direction = p[ids[:, 2]] - p[ids[:, 1]]
        keep = abs(direction[:, "xyz".index(axis)]) > 0.8 * np.linalg.norm(direction, axis=1)
        ids, c = ids[keep], c[keep]
    if not len(ids):
        raise ValueError("No complete spans in zone along requested axis")
    free = zone.intersection(ids.flatten()) - hard
    if cap and not free:
        raise ValueError("No eligible FairZone vertices")
    allow = np.zeros(len(p), bool)
    allow[list(free)] = True
    weight = np.zeros(len(p))
    target = np.zeros(len(p))
    for g in guides:
        i = int(g["vertex"])
        if i not in free:
            raise ValueError(f"Guide {i} must be in unlocked FairZone")
        weight[i] = float(g.get("weight", 100))
        target[i] = float(g["offset_mm"])
        if weight[i] <= 0 or not np.isfinite([weight[i], target[i]]).all():
            raise ValueError("Invalid guide")

    def residual(points):
        return np.einsum("ij,ijk->ik", c, points[ids])

    def scatter(x):
        return np.bincount(ids.ravel(), weights=x.ravel(), minlength=len(p))

    bound = 1 + weight + strength * scatter(abs(c) * abs(c).sum(1)[:, None])
    L = bound.max()
    x = np.zeros(len(p))
    y = x.copy()

    def stats(pos):
        r = residual(pos)
        rms = float(np.sqrt(np.mean((r * r).sum(1))))
        return dict(variation_rms_mm=rms)

    for k in range(steps if cap else 0):
        r = residual(p + n * y[:, None])
        grad = y + weight * (y - target) + strength * scatter(c * np.einsum("ik,ijk->ij", r, n[ids]))
        new = np.where(allow, np.clip(y - grad / L, -cap, cap), 0)
        y = new + k / (k + 3) * (new - x)
        x = new
    base = [v.co.copy() for v in me.vertices]
    for i in np.flatnonzero(x):
        i = int(i)
        delta = inv @ Vector(n[i] * x[i] / scale)
        for factor in (1, 0.9999, 0.999, 0.99):
            co = base[i] + delta * factor
            if (M.to_3x3() @ (co - base[i])).length * scale <= cap:
                me.vertices[i].co = co
                break
    if cap:
        me.update()
    shift = np.array([tuple(M.to_3x3() @ (v.co - base[v.index])) for v in me.vertices]) * scale
    dist = np.linalg.norm(shift, axis=1)
    return dict(
        object=ob.name,
        total=len(p),
        protected=len(hard),
        eligible=len(free),
        spans=len(ids),
        moved=int((dist > 0).sum()),
        max_move_mm=float(max(dist)),
        before=stats(p),
        after=stats(p + shift),
        guides=[
            dict(vertex=int(i), error_mm=float(shift[i] @ n[i] - target[i]))
            for i in np.flatnonzero(weight)
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--object", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--guides", type=Path)
    parser.add_argument("--cap", type=float, default=0)
    parser.add_argument("--strength", type=float, default=30)
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--axis", choices=["all", "x", "y", "z"], default="all")
    a = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    if a.report.exists() or a.report.suffix != ".json":
        parser.error("Fresh JSON required")
    if not (0 <= a.cap < 1e5 and 0 < a.strength < 1e6 and 1 <= a.steps <= 5000):
        parser.error("Invalid settings")
    if a.cap and (not a.save or a.save.exists() or a.save.suffix != ".blend"):
        parser.error("Fresh blend required")
    result = solve(
        bpy.context.scene.objects[a.object],
        a.cap,
        a.strength,
        a.steps,
        json.loads(a.guides.read_text(encoding="utf-8-sig")) if a.guides else [],
        a.axis,
    )
    result.update(axis=a.axis, cap_mm=a.cap, strength=a.strength, steps=a.steps)
    if a.cap:
        bpy.ops.wm.save_as_mainfile(filepath=str(a.save.resolve()), copy=True)
    a.report.write_text(json.dumps(result, indent=2))
    print(result)
