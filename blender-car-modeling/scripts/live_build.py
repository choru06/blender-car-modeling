"""A body that follows its lines. A line moves and the skin moves with it, no polygon is touched.

Reads a plan (cage points, quads, which line each edge lies on) and the line drawing, writes one .blend with
the lines as named Bezier curves and a body bound to them by geometry nodes.
"""

import argparse
import json
import sys
from fnmatch import fnmatchcase
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
import numpy as np

LINES, HELP = "Lines", "Helper lines"
ROUNDS = 48


def bezier(P, tol):
    """Fewest cubic pieces that keep a polyline. Few handles are what makes a line easy to move."""
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    P = P[np.r_[True, d > 1e-6]]

    def tangent(i, a, b):
        lo, hi = max(a, i - 2), min(b, i + 2)
        t = P[hi] - P[lo]
        return t / (np.linalg.norm(t) + 1e-12)

    def fit(a, b, ta, tb):
        q = P[a : b + 1]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        u, long = s / s[-1], s[-1]
        for _ in range(6):
            B = np.stack([(1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u * u * (1 - u), u**3], 1)
            A = np.stack([B[:, 1:2] * ta, B[:, 2:3] * -tb], 2).reshape(-1, 2)
            y = (q - (B[:, :2].sum(1)[:, None] * q[0] + B[:, 2:].sum(1)[:, None] * q[-1])).ravel()
            h = np.linalg.lstsq(A, y, rcond=None)[0]
            h = np.where((h > 0.05 * long) & (h < 1.2 * long), h, long / 3)
            c = np.array([q[0], q[0] + ta * h[0], q[-1] - tb * h[1], q[-1]])
            r = B @ c - q
            d1 = 3 * ((1 - u) ** 2)[:, None] * (c[1] - c[0]) + 6 * (u * (1 - u))[:, None] * (c[2] - c[1]) + 3 * (u * u)[:, None] * (c[3] - c[2])
            u = np.clip(u - (r * d1).sum(1) / ((d1 * d1).sum(1) + 1e-9), 0, 1)
        e = np.linalg.norm(r, axis=1)
        return c, float(e.max()), a + int(np.clip(e.argmax(), 2, max(2, len(q) - 3)))

    out, todo = [], [(0, len(P) - 1, tangent(0, 0, len(P) - 1), tangent(len(P) - 1, 0, len(P) - 1))]
    while todo:
        a, b, ta, tb = todo.pop()
        c, e, k = fit(a, b, ta, tb)
        if e <= tol or b - a < 6:
            out.append((a, c))
        else:
            t = tangent(k, a, b)
            todo += [(a, k, ta, t), (k, b, t, tb)]
    return [c for _, c in sorted(out, key=lambda x: x[0])]


def curve(name, P, mm, where, colour):
    c = bezier(P, 0.6)
    data = bpy.data.curves.new(name, "CURVE")
    data.dimensions, data.resolution_u = "3D", 24  # no bevel: a thick curve reaches the nodes as a mesh and cannot be sampled
    sp = data.splines.new("BEZIER")
    sp.bezier_points.add(len(c))
    for i, p in enumerate(sp.bezier_points):
        p.handle_left_type = p.handle_right_type = "ALIGNED" if 0 < i < len(c) else "FREE"
        at = c[i][0] if i < len(c) else c[-1][3]
        right = c[i][1] if i < len(c) else 2 * at - c[-1][2]
        left = c[i - 1][2] if i else 2 * at - c[0][1]
        p.co, p.handle_right, p.handle_left = at / mm, right / mm, left / mm
    ob = bpy.data.objects.new(name, data)
    ob.color, ob.show_in_front = colour, True
    where.objects.link(ob)
    mat = bpy.data.materials.get("Line " + where.name) or bpy.data.materials.new("Line " + where.name)
    mat.diffuse_color = colour
    data.materials.append(mat)
    return ob


def nodes(where):
    """Every point on a line takes the shift of its line. The points between share the shifts of their neighbours."""
    g = bpy.data.node_groups.new("Follow the lines", "GeometryNodeTree")
    g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    s = g.interface.new_socket("Reach", in_out="INPUT", socket_type="NodeSocketInt")
    s.default_value, s.min_value, s.max_value = ROUNDS, 0, 200
    s.description = "How far a moved line carries its neighbourhood along"
    N, L = g.nodes, g.links

    def new(kind, **kw):
        n = N.new(kind)
        for k, v in kw.items():
            setattr(n, k, v)
        return n

    def attr(name, kind):
        n = new("GeometryNodeInputNamedAttribute", data_type=kind)
        n.inputs["Name"].default_value = name
        return n.outputs["Attribute"]

    def vec(op, a, b=None, scale=None):
        n = new("ShaderNodeVectorMath", operation=op)
        L.new(a, n.inputs[0])
        if b is not None:
            L.new(b, n.inputs[1])
        if scale is not None:
            L.new(scale, n.inputs["Scale"])
        return n.outputs["Value" if op == "LENGTH" else "Vector"]

    i, o = new("NodeGroupInput"), new("NodeGroupOutput")
    info = new("GeometryNodeCollectionInfo", transform_space="RELATIVE")
    info.inputs["Collection"].default_value = where
    info.inputs["Separate Children"].default_value = True
    info.inputs["Reset Children"].default_value = False
    real = new("GeometryNodeRealizeInstances")
    L.new(info.outputs[0], real.inputs[0])
    shifts, sizes, hits = [], [], []
    for k in "ab":
        q = new("GeometryNodeSampleCurve", mode="FACTOR", data_type="FLOAT_VECTOR", use_all_curves=False)
        L.new(real.outputs[0], q.inputs["Curves"])
        L.new(attr("line_" + k, "INT"), q.inputs["Curve Index"])
        L.new(attr("at_" + k, "FLOAT"), q.inputs["Factor"])
        keep = new("GeometryNodeStoreNamedAttribute", data_type="FLOAT_VECTOR", domain="POINT")
        keep.inputs["Name"].default_value = "now_" + k
        L.new(q.outputs["Position"], keep.inputs["Value"])
        hits.append(keep)
        d = vec("SUBTRACT", q.outputs["Position"], attr("rest_" + k, "FLOAT_VECTOR"))
        d = vec("SCALE", d, scale=attr("has_" + k, "FLOAT"))
        shifts.append(d)
        sizes.append(vec("LENGTH", d))
    # Two lines meet here: the one that was moved wins, both together share.
    top = vec("ADD", vec("SCALE", shifts[0], scale=sizes[0]), vec("SCALE", shifts[1], scale=sizes[1]))
    add = new("ShaderNodeMath", operation="ADD")
    L.new(sizes[0], add.inputs[0]), L.new(sizes[1], add.inputs[1])
    inv = new("ShaderNodeMath", operation="DIVIDE")
    inv.inputs[0].default_value = 1.0
    low = new("ShaderNodeMath", operation="MAXIMUM")
    low.inputs[1].default_value = 1e-9
    L.new(add.outputs[0], low.inputs[0]), L.new(low.outputs[0], inv.inputs[1])
    flip = new("ShaderNodeCombineXYZ")
    flip.inputs[0].default_value = flip.inputs[2].default_value = 1.0
    L.new(attr("side", "FLOAT"), flip.inputs[1])
    own = vec("MULTIPLY", vec("SCALE", top, scale=inv.outputs[0]), flip.outputs[0])
    first = new("GeometryNodeStoreNamedAttribute", data_type="FLOAT_VECTOR", domain="POINT")
    first.inputs["Name"].default_value = "shift"
    L.new(i.outputs[0], hits[0].inputs["Geometry"])
    L.new(hits[0].outputs[0], hits[1].inputs["Geometry"])
    L.new(hits[1].outputs[0], first.inputs["Geometry"])
    L.new(own, first.inputs["Value"])
    pin = new("GeometryNodeStoreNamedAttribute", data_type="FLOAT_VECTOR", domain="POINT")
    pin.inputs["Name"].default_value = "own"
    L.new(first.outputs[0], pin.inputs["Geometry"]), L.new(attr("shift", "FLOAT_VECTOR"), pin.inputs["Value"])
    a, b = new("GeometryNodeRepeatInput"), new("GeometryNodeRepeatOutput")
    a.pair_with_output(b)
    L.new(i.outputs[1], a.inputs["Iterations"]), L.new(pin.outputs[0], a.inputs["Geometry"])
    blur = new("GeometryNodeBlurAttribute", data_type="FLOAT_VECTOR")
    L.new(attr("shift", "FLOAT_VECTOR"), blur.inputs["Value"])
    pick = new("GeometryNodeSwitch", input_type="VECTOR")
    L.new(attr("on_line", "BOOLEAN"), pick.inputs["Switch"])
    L.new(blur.outputs[0], pick.inputs["False"]), L.new(attr("own", "FLOAT_VECTOR"), pick.inputs["True"])
    put = new("GeometryNodeStoreNamedAttribute", data_type="FLOAT_VECTOR", domain="POINT")
    put.inputs["Name"].default_value = "shift"
    L.new(a.outputs["Geometry"], put.inputs["Geometry"]), L.new(pick.outputs[0], put.inputs["Value"])
    L.new(put.outputs[0], b.inputs["Geometry"])
    move = new("GeometryNodeSetPosition")
    L.new(b.outputs["Geometry"], move.inputs["Geometry"]), L.new(attr("shift", "FLOAT_VECTOR"), move.inputs["Offset"])
    L.new(move.outputs[0], o.inputs[0])
    for k, n in enumerate(N):
        n.location = (220 * (k % 9), -240 * (k // 9))
    return g


def first(pairs):
    out = {}
    for v, line, _ in pairs:
        out.setdefault(v, (line, "a"))
    return out


def evaluated(ob, names):
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    out = {}
    for n in names:
        a = np.empty(len(me.vertices) * 3, "f")
        (me.attributes[n].data if n != "co" else me.vertices).foreach_get("vector" if n != "co" else "co", a)
        out[n] = a.reshape(-1, 3).copy()
    ev.to_mesh_clear()
    return out


LOOK = {  # colour, metal, roughness. A material border is a line, so it has to be visible.
    "paint": ((0.27, 0.30, 0.34), 0.75, 0.24), "glass": ((0.012, 0.014, 0.017), 0, 0.05), "gloss black": ((0.012, 0.012, 0.013), 0, 0.18),
    "plastic": ((0.022, 0.022, 0.023), 0, 0.5), "silver": ((0.5, 0.5, 0.5), 0.85, 0.36), "satin": ((0.13, 0.135, 0.14), 0.85, 0.34), "lamp": ((0.35, 0.38, 0.42), 0.3, 0.08),
    "red": ((0.35, 0.008, 0.008), 0.1, 0.12), "reflector": ((0.42, 0.008, 0.010), 0, 0.16), "mesh": ((0.008, 0.008, 0.008), 0, 0.7), "chrome": ((0.8, 0.8, 0.8), 1, 0.08),
}  # fmt: skip


def paint_of(n):
    mat = bpy.data.materials.new(n)
    mat.use_nodes = True
    colour, metal, rough = LOOK.get(n, LOOK["paint"])
    b = mat.node_tree.nodes["Principled BSDF"].inputs
    b["Base Color"].default_value = (*colour, 1)
    b["Metallic"].default_value, b["Roughness"].default_value = metal, rough
    mat.diffuse_color, mat.metallic, mat.roughness = (*colour, 1), metal, rough
    return mat


def dress(me, owner, look):
    """look: [[panel pattern, material], ...], the first match counts"""
    used = []
    for o in owner:
        o = str(o).split("~")[0].split(".")[0]
        used.append(next((m for p, m in look if fnmatchcase(o, p)), "paint"))
    names = sorted(set(used))
    for n in names:
        me.materials.append(paint_of(n))
    me.polygons.foreach_set("material_index", [names.index(m) for m in used])
    own = [str(o).split("~")[0].split(".")[0] for o in owner]  # every face remembers its panel, so doors and bumpers can be taken apart later
    panels = sorted(set(own))
    me.attributes.new("panel", "INT", "FACE").data.foreach_set("value", [panels.index(o) for o in own])
    me["panels"] = json.dumps(panels)


def body(plan, lines, mm, level, name="Body"):
    """plan: control, quads, owner, sharp, strength, pairs (vertex, line, share of its length), side"""
    scene = bpy.context.scene
    group = bpy.data.collections.new(LINES)
    scene.collection.children.link(group)
    order = sorted(lines, key=lambda n: (n.startswith(("F_", "C_")), n))
    index = {}
    for i, n in enumerate(order):
        helper = n.startswith(("F_", "C_"))
        ob = curve(f"{i:03d} {n}", np.asarray(lines[n], float), mm, group, (0.25, 0.6, 1, 1) if helper else (1, 0.55, 0.05, 1))
        ob["line"], index[n] = n, i
    me = bpy.data.meshes.new(name)
    me.from_pydata((plan["control"] / mm).tolist(), [], plan["quads"].tolist())
    me.update()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    n = len(me.vertices)
    store = {k: np.zeros(n) for k in ("line_a", "line_b", "at_a", "at_b", "has_a", "has_b")}
    seen = np.zeros(n, int)
    for v, line, t in plan["pairs"]:
        if seen[v] < 2:
            k = "ab"[seen[v]]
            store["line_" + k][v], store["at_" + k][v], store["has_" + k][v] = index[line], t, 1
            seen[v] += 1
    for k, a in store.items():
        kind = "INT" if k.startswith("line") else "FLOAT"
        me.attributes.new(k, kind, "POINT").data.foreach_set("value", a.astype(int).tolist() if kind == "INT" else a.tolist())
    me.attributes.new("on_line", "BOOLEAN", "POINT").data.foreach_set("value", (seen > 0).tolist())
    me.attributes.new("side", "FLOAT", "POINT").data.foreach_set("value", np.asarray(plan["side"], float).tolist())
    for k in "ab":
        me.attributes.new("rest_" + k, "FLOAT_VECTOR", "POINT")
    if len(plan["sharp"]):
        ix = {tuple(sorted(e.vertices)): e.index for e in me.edges}
        at = me.attributes.new("crease_edge", "FLOAT", "EDGE")
        for (a, b), w in zip(plan["sharp"], plan["strength"]):
            at.data[ix[tuple(sorted((int(a), int(b))))]].value = float(w)
    if len(plan.get("pin", ())):
        at = me.attributes.new("crease_vert", "FLOAT", "POINT")
        for v, w in zip(plan["pin"], plan["pin_steps"]):
            at.data[int(v)].value = float(np.sqrt(min(w, 10) / 10))
    if len(plan.get("part", ())):
        ix = {tuple(sorted(e.vertices)): e.index for e in me.edges}
        at = me.attributes.new("part_mm", "FLOAT", "EDGE")
        roll = np.zeros(n)
        for (a, b), w in zip(plan["sharp"], plan.get("bevel", ())):
            if w > 0.05:
                roll[int(a)] = roll[int(b)] = 1
        me.attributes.new("roll_at", "FLOAT", "POINT").data.foreach_set("value", roll.tolist())
        flag, wide, deep = np.zeros(n), np.zeros(n), np.full(n, 99.0)
        for (a, b), w, d in zip(plan["part"], plan["part_mm"], plan["part_deep"]):
            at.data[ix[tuple(sorted((int(a), int(b))))]].value = float(w)
            for v in (int(a), int(b)):
                flag[v], wide[v], deep[v] = 1, max(wide[v], w), min(deep[v], d)
        if len(plan.get("joint_way", ())):
            me.attributes.new("joint_way", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", np.asarray(plan["joint_way"], float).ravel().tolist())
        for k, x in (("part_at", flag), ("part_pt", wide), ("part_deep", deep)):
            me.attributes.new(k, "FLOAT", "POINT").data.foreach_set("value", x.tolist())
    ob = bpy.data.objects.new(name, me)
    scene.collection.objects.link(ob)
    mod = ob.modifiers.new("Follow the lines", "NODES")
    mod.node_group = nodes(group)
    now = evaluated(ob, ["now_a", "now_b"])
    for k in "ab":  # the drawing as it is now is the resting state
        me.attributes["rest_" + k].data.foreach_set("vector", now["now_" + k].ravel().tolist())
    gap = [np.linalg.norm(now["now_" + index_of[1]][v] * [1, plan["side"][v], 1] - np.asarray(plan["points"][v]) / mm) for v, index_of in first(plan["pairs"]).items()]
    if np.median(gap) * mm > 2:
        raise RuntimeError(f"The body cannot read its lines, {np.median(gap) * mm:.0f} mm off")
    me.update()
    sub = ob.modifiers.new("Round", "SUBSURF")
    sub.levels = sub.render_levels = level
    sub.boundary_smooth = "PRESERVE_CORNERS"
    if len(plan.get("bevel", ())) and np.max(plan["bevel"]) > 0.05:
        # Real faces, not shading: every character line is planed off to its own width and rolled.
        wide = float(np.max(plan["bevel"]))
        ix = {tuple(sorted(e.vertices)): e.index for e in me.edges}
        at = me.attributes.new("bevel_weight_edge", "FLOAT", "EDGE")
        for (a, b), w in zip(plan["sharp"], plan["bevel"]):
            at.data[ix[tuple(sorted((int(a), int(b))))]].value = float(w / wide)
        roll = ob.modifiers.new("Character lines", "BEVEL")
        roll.limit_method, roll.offset_type, roll.width, roll.segments, roll.profile = "WEIGHT", "OFFSET", wide / mm, 3, 0.5
        roll.harden_normals = True
        roll.use_clamp_overlap = False  # widths are already held within their own row
        roll.miter_outer = "MITER_PATCH"  # a sharp mitre shoots across the whole panel where two lines meet at a few degrees
    if len(plan.get("part", ())):
        cut = ob.modifiers.new("Parting lines", "NODES")
        seams = bpy.data.collections.new("Seams")  # the drawn lines that open, the same objects as in Lines
        for ob_ in group.objects:
            if ob_["line"] in set(map(str, plan.get("part_lines", ()))):
                seams.objects.link(ob_)
        cut.node_group = parting(seams if len(seams.objects) else None, mm=mm)
        cut.show_viewport = False  # measured whole, opened at the end
    return ob, group, index


def seal():
    mat = bpy.data.materials.get("seal") or bpy.data.materials.new("seal")
    mat.use_nodes = True
    b = mat.node_tree.nodes["Principled BSDF"].inputs
    b["Base Color"].default_value, b["Roughness"].default_value = (0.004, 0.004, 0.004, 1), 0.9
    mat.diffuse_color = (0.004, 0.004, 0.004, 1)
    return mat


def sweep(name, r, mm):
    """A rail between two lines: a closed bar with rolled edges, its ends run down onto the base. Mirrored.

    With bar_mm it is a raised rail: a bar of that height with air below, standing on a foot at either end."""
    even = lambda X, n: np.stack([np.interp(np.linspace(0, 1, n), np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))] / np.linalg.norm(np.diff(X, axis=0), axis=1).sum(), c) for c in X.T], 1)
    A, B = np.asarray(r["top"], float), np.asarray(r["base"], float)
    if (A[-1] - A[0]) @ (B[-1] - B[0]) < 0:
        B = B[::-1]
    n = max(12, int(np.linalg.norm(np.diff(A, axis=0), axis=1).sum() / 45))
    bar = r.get("bar_mm")
    if bar:  # closer rows where the foot turns up into the bar
        whole = np.linalg.norm(np.diff(A, axis=0), axis=1).sum()
        feet = np.broadcast_to(np.asarray(r.get("foot_mm", 60.0), float), 2)
        a, b = (np.arange(0, 2.2 * min(f, whole / 5) + 1, 14.0) for f in feet)
        rows = np.r_[a, np.linspace(a[-1], whole - b[-1], n)[1:-1], whole - b[::-1]]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))]
        A, n = np.stack([np.interp(rows, s, c) for c in A.T], 1), len(rows)
    else:
        A = even(A, n)
    lo = np.array([B[np.argmin(np.linalg.norm((B - a)[:, [0]], axis=1))] for a in A])
    t = np.gradient(A, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    up = A - lo
    up[:, :2] = 0
    high = np.maximum(up[:, 2], 12.0)
    end = np.minimum(np.arange(n), np.arange(n)[::-1])
    if bar:
        end = np.minimum(rows / 22.0, (whole - rows) / 22.0)
    high = high * np.clip(0.25 + 0.75 * end / 2.0, 0.25, 1)
    side = np.cross(t, [0, 0, 1.0])
    side /= np.linalg.norm(side, axis=1)[:, None]
    w = r["width_mm"] / 2 * np.clip(0.55 + 0.45 * end / 2.0, 0.55, 1)
    foot = np.c_[A[:, :2], lo[:, 2] - 6]  # stands in the sheet, no slot below it
    if bar:  # from the foot the lower side turns up in a round and stays one bar below the top
        from_end = np.minimum(rows - feet[0], whole - feet[1] - rows)
        lift = np.sqrt(np.clip(1 - (1 - np.clip(from_end / (0.9 * feet.mean()), 0, 1)) ** 2, 0, 1))
        rise = np.maximum(high + 6 - bar, 0) * lift
        foot[:, 2] += rise
        high = high - rise
    V = np.concatenate([np.stack([foot[i] - side[i] * w[i], foot[i] + side[i] * w[i], foot[i] + side[i] * w[i] * 0.82 + [0, 0, high[i] + 6], foot[i] - side[i] * w[i] * 0.82 + [0, 0, high[i] + 6]]) for i in range(n)])
    ring = lambda k0, a, b: [(k0 + 4 * i + k, k0 + 4 * i + (k + 1) % 4, k0 + 4 * i + 4 + (k + 1) % 4, k0 + 4 * i + 4 + k) for i in range(a, b) for k in range(4)] + [(k0 + 4 * a + 3, k0 + 4 * a + 2, k0 + 4 * a + 1, k0 + 4 * a), tuple(k0 + 4 * b + k for k in range(4))]
    F, plate = ring(0, 0, n - 1), 0
    if bar and r.get("web"):  # a black plate stands behind the opening, set back below the bar
        low = lo[:, 2] - 6
        V = np.r_[V, np.concatenate([np.stack([[*(A[i, :2] + side[i, :2] * d), z] for d, z in ((-2, low[i]), (2, low[i]), (2, foot[i, 2] + 5), (-2, foot[i, 2] + 5))]) for i in range(n)])]
        up = np.flatnonzero(rise > 1)
        more = ring(4 * n, max(up[0] - 1, 0), min(up[-1] + 1, n - 1))
        F, plate = F + more, len(more)
    me = bpy.data.meshes.new(name)
    me.from_pydata((V / mm).tolist(), [], F)
    me.update()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    c = me.attributes.new("crease_edge", "FLOAT", "EDGE")
    for e in me.edges:
        if e.vertices[0] % 4 == e.vertices[1] % 4:
            c.data[e.index].value = 0.62
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    m = ob.modifiers.new("Mirror", "MIRROR")
    m.use_axis = (False, True, False)
    sub = ob.modifiers.new("Round", "SUBSURF")
    sub.levels = sub.render_levels = 3
    mat = bpy.data.materials.get(r["material"]) or paint_of(r["material"])
    me.materials.append(mat)
    if plate:
        me.materials.append(bpy.data.materials.get("seal") or paint_of("seal"))
        me.polygons.foreach_set("material_index", [int(i >= len(F) - plate) for i in range(len(F))])
    return ob


def parting(seams=None, gap=3.5, bevel=1.2, depth=28.0, mm=1000.0):
    """Shut lines as a last step of the live body: the sheet opens along marked edges and both lips roll inwards.

    Both lips are measured from the drawn line itself and not from the net beside it, so a gap keeps one width from end to end,
    between two doors as well as between paint and plastic. The body below stays one piece. Switch the modifier off and it is whole again."""
    g = bpy.data.node_groups.new("Vehicle | Parting lines", "GeometryNodeTree")
    g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    for name, value, top, text in (("Gap factor", 1.0, 5.0, "Scales every gap width at once"), ("Bevel mm", bevel, 6.0, "Radius of the rolled lip"), ("Depth mm", depth, 80.0, "How far the flange goes in")):
        s = g.interface.new_socket(name, in_out="INPUT", socket_type="NodeSocketFloat")
        s.default_value, s.min_value, s.max_value, s.description = value, 0.0, top, text
    N, L = g.nodes, g.links

    def new(kind, **kw):
        n = N.new(kind)
        for k, v in kw.items():
            setattr(n, k, v)
        return n

    def put(sock, value):
        if hasattr(value, "is_output"):
            L.new(value, sock)
        else:
            sock.default_value = value

    def attr(name, kind="FLOAT"):
        n = new("GeometryNodeInputNamedAttribute", data_type=kind)
        n.inputs["Name"].default_value = name
        return n.outputs["Attribute"]

    def store(geo, name, value, kind="FLOAT", domain="POINT", sel=None):
        n = new("GeometryNodeStoreNamedAttribute", data_type=kind, domain=domain)
        n.inputs["Name"].default_value = name
        L.new(geo, n.inputs["Geometry"]), L.new(value, n.inputs["Value"])
        if sel is not None:
            L.new(sel, n.inputs["Selection"])
        return n.outputs[0]

    def num(op, *a):
        n = new("ShaderNodeMath", operation=op)
        for i, x in enumerate(a):
            put(n.inputs[i], x)
        return n.outputs[0]

    def vec(op, a, b=None, scale=None):
        n = new("ShaderNodeVectorMath", operation=op)
        put(n.inputs[0], a)
        if b is not None:
            put(n.inputs[1], b)
        if scale is not None:
            put(n.inputs["Scale"], scale)
        return n.outputs["Value" if op in ("LENGTH", "DOT_PRODUCT") else "Vector"]

    def compare(a, b):
        n = new("FunctionNodeCompare", data_type="FLOAT", operation="GREATER_THAN")
        put(n.inputs[0], a), put(n.inputs[1], b)
        return n.outputs[0]

    def on(value, domain, kind="FLOAT_VECTOR"):
        n = new("GeometryNodeFieldOnDomain", data_type=kind, domain=domain)
        L.new(value, n.inputs[0])
        return n.outputs[0]

    i, o = new("NodeGroupInput"), new("NodeGroupOutput")
    factor, r_mm, depth_mm = i.outputs[1], i.outputs[2], i.outputs[3]
    normal, place = new("GeometryNodeInputNormal").outputs[0], new("GeometryNodeInputPosition").outputs[0]
    geo = store(i.outputs[0], "skin_normal", normal, "FLOAT_VECTOR")  # before opening, so both lips still shine as one sheet
    # A bevel that crosses a shut line puts new short edges into it. They lie between two points of the line and belong to it.
    ends = new("GeometryNodeInputMeshEdgeVertices")
    whole = lambda k: new("GeometryNodeFieldAtIndex", data_type="FLOAT", domain="POINT")
    tips = []
    for k in (0, 1):
        n = whole(k)
        L.new(ends.outputs[k], n.inputs["Index"]), L.new(num("MULTIPLY", attr("part_at"), attr("roll_at")), n.inputs["Value"])
        tips.append(n.outputs[0])
    size = vec("LENGTH", vec("SUBTRACT", ends.outputs[3], ends.outputs[2]))
    between = num("MULTIPLY", num("MULTIPLY", compare(num("MINIMUM", *tips), 0.9), num("LESS_THAN", size, 0.012 * 1000 / mm)), attr("part_pt"))
    geo = store(geo, "part_mm", num("MAXIMUM", attr("part_mm"), between), domain="EDGE")
    split = new("GeometryNodeSplitEdges")
    L.new(geo, split.inputs[0]), L.new(compare(attr("part_mm"), 0.01), split.inputs["Selection"])
    # Width at a point is the mean over its marked edges, points without any stay where they are.
    marked = new("GeometryNodeInputNamedAttribute", data_type="FLOAT")
    marked.inputs["Name"].default_value = "part_mm"
    rim = compare(marked.outputs[0], 0.01)
    width = num("DIVIDE", on(marked.outputs[0], "EDGE", "FLOAT"), 1.0)
    counted = num("MULTIPLY", on(num("MULTIPLY", rim, 1.0), "EDGE", "FLOAT"), 1.0)  # share of the marked edges, or the gap comes out a third too narrow
    half = num("DIVIDE", num("DIVIDE", width, num("MAXIMUM", counted, 0.001)), 2.0)
    n0 = attr("skin_normal", "FLOAT_VECTOR")
    shared = attr("joint_way", "FLOAT_VECTOR")
    down = new("GeometryNodeSwitch", input_type="VECTOR")
    L.new(compare(vec("LENGTH", shared), 0.4), down.inputs[0]), L.new(n0, down.inputs[1]), L.new(vec("NORMALIZE", shared), down.inputs[2])
    down = down.outputs[0]
    # The lip steps back square to the line. Towards the middle of its quad it would step askew, and the gap would worm.
    span = vec("SUBTRACT", ends.outputs[3], ends.outputs[2])
    along = span
    if seams is not None:
        # Which way the line runs is asked from the line. An edge of a millimetre, left by a bevel that crosses, points anywhere, and the lip would show a tooth there.
        info = new("GeometryNodeCollectionInfo", transform_space="RELATIVE")
        info.inputs["Collection"].default_value = seams
        real = new("GeometryNodeRealizeInstances")
        L.new(info.outputs[0], real.inputs[0])
        fine = new("GeometryNodeSetSplineResolution")
        L.new(real.outputs[0], fine.inputs["Geometry"])
        fine.inputs["Resolution"].default_value = 96
        wire = new("GeometryNodeCurveToMesh")
        L.new(fine.outputs[0], wire.inputs[0])

        def split_xyz(v):
            n = new("ShaderNodeSeparateXYZ")
            L.new(v, n.inputs[0])
            return n.outputs

        def join_xyz(*c):
            n = new("ShaderNodeCombineXYZ")
            for i_, x in enumerate(c):
                L.new(x, n.inputs[i_])
            return n.outputs[0]

        def on_wire(p):
            """Nearest place on the drawn lines, which exist on one half only"""
            c = split_xyz(p)
            n = new("GeometryNodeProximity", target_element="EDGES")
            L.new(wire.outputs[0], n.inputs[0]), L.new(join_xyz(c[0], num("ABSOLUTE", c[1]), c[2]), n.inputs["Sample Position"])
            q = split_xyz(n.outputs["Position"])
            return join_xyz(q[0], num("MULTIPLY", q[1], num("SIGN", num("ADD", c[1], 1e-7))), q[2]), n.outputs["Distance"]

        mid = vec("SCALE", vec("ADD", ends.outputs[2], ends.outputs[3]), scale=0.5)
        step = vec("SCALE", vec("NORMALIZE", span), scale=1.5 / mm)
        ahead, behind = on_wire(vec("ADD", mid, step))[0], on_wire(vec("SUBTRACT", mid, step))[0]
        line_way = vec("SUBTRACT", ahead, behind)
        close = num("MULTIPLY", num("LESS_THAN", on_wire(mid)[1], 5.0 / mm), num("GREATER_THAN", vec("LENGTH", line_way), 0.4 / mm))
        choose = new("GeometryNodeSwitch", input_type="VECTOR")
        L.new(compare(close, 0.5), choose.inputs[0]), L.new(span, choose.inputs[1]), L.new(line_way, choose.inputs[2])
        along = choose.outputs[0]
    square = vec("NORMALIZE", vec("CROSS_PRODUCT", n0, along))
    centre = vec("SUBTRACT", on(place, "FACE"), vec("SCALE", vec("ADD", ends.outputs[2], ends.outputs[3]), scale=0.5))
    sign = num("SIGN", vec("DOT_PRODUCT", square, centre))
    lone_edge = new("GeometryNodeInputMeshEdgeNeighbors").outputs[0]
    square = vec("SCALE", square, scale=num("MULTIPLY", sign, num("MULTIPLY", rim, num("LESS_THAN", lone_edge, 1.5))))
    # Where two edges of a rim meet at an angle one way back would be too short for both. The point goes where each of them has its full width.
    unit = lambda v, k: num("MULTIPLY", 1.0, part(v)[k])

    def part(v):
        n = new("ShaderNodeSeparateXYZ")
        L.new(v, n.inputs[0])
        return n.outputs

    n0_ = part(n0)
    # A bevel that crosses the line leaves edges of a millimetre in it. They point anywhere, so they have next to no say.
    say = num("MINIMUM", num("POWER", num("MULTIPLY", vec("LENGTH", span), mm / 6.0), 2.0), 1.0)
    rows = []
    for k in range(3):
        c = new("ShaderNodeVectorMath", operation="ADD")
        L.new(on(vec("SCALE", vec("SCALE", square, scale=unit(square, k)), scale=say), "EDGE"), c.inputs[0])
        L.new(vec("SCALE", n0, scale=num("MULTIPLY", 0.3, n0_[k])), c.inputs[1])
        e = new("ShaderNodeVectorMath", operation="ADD")
        L.new(c.outputs[0], e.inputs[0])
        e.inputs[1].default_value = [0.004 if j == k else 0.0 for j in range(3)]
        rows.append(part(e.outputs[0]))
    build = new("FunctionNodeCombineMatrix")
    for c in range(3):
        for r in range(3):
            L.new(rows[c][r], build.inputs[4 * c + r])
    turn_back = new("FunctionNodeInvertMatrix")
    L.new(build.outputs[0], turn_back.inputs[0])

    def meet(v, top):
        t = new("FunctionNodeTransformDirection")
        L.new(v, t.inputs[0]), L.new(turn_back.outputs[0], t.inputs[1])
        long = vec("LENGTH", t.outputs[0])
        return vec("SCALE", t.outputs[0], scale=num("DIVIDE", num("MINIMUM", long, top), num("MAXIMUM", long, 1e-6)))

    inward = meet(on(vec("SCALE", square, scale=say), "EDGE"), 1.7)
    wide = num("ADD", num("MULTIPLY", num("MULTIPLY", marked.outputs[0], 0.5), factor), r_mm)
    away = meet(on(vec("SCALE", square, scale=num("MULTIPLY", wide, say)), "EDGE"), num("MULTIPLY", 1.7, num("ADD", num("MULTIPLY", half, factor), r_mm)))  # mm, both edges with their own width
    aside = None
    if seams is not None:  # and from the line: two nets of different density come a little off it, each in its own way
        nearest, off_line = on_wire(place)
        to_line = vec("SUBTRACT", nearest, place)
        flat = vec("SUBTRACT", to_line, vec("SCALE", n0, scale=vec("DOT_PRODUCT", to_line, n0)))
        aside = vec("SCALE", flat, scale=num("LESS_THAN", off_line, 5.0 / mm))
    geo = split.outputs[0]
    if aside is not None:  # first on to the line, and only then square to it
        lay = new("GeometryNodeSetPosition")
        L.new(geo, lay.inputs["Geometry"]), L.new(compare(counted, 0.001), lay.inputs["Selection"]), L.new(aside, lay.inputs["Offset"])
        geo = lay.outputs[0]
    geo = store(geo, "lip_go", vec("SCALE", away, scale=1.0 / mm), "FLOAT_VECTOR")
    geo = store(geo, "lip_way", inward, "FLOAT_VECTOR")
    geo = store(geo, "lip_mm", half)
    touch = compare(counted, 0.001)
    move = new("GeometryNodeSetPosition")
    L.new(geo, move.inputs["Geometry"]), L.new(touch, move.inputs["Selection"])
    L.new(attr("lip_go", "FLOAT_VECTOR"), move.inputs["Offset"])
    geo = move.outputs[0]
    faces = new("GeometryNodeInputMeshEdgeNeighbors").outputs[0]
    both = new("FunctionNodeBooleanMath", operation="AND")
    lone = new("FunctionNodeCompare", data_type="INT", operation="EQUAL")
    L.new(faces, lone.inputs["A"] if lone.inputs["A"].enabled else lone.inputs[2]), setattr((lone.inputs["B"] if lone.inputs["B"].enabled else lone.inputs[3]), "default_value", 1)
    L.new(rim, both.inputs[0]), L.new(lone.outputs[0], both.inputs[1])
    pick = both.outputs[0]
    last = (0.0, 0.0)
    for k in range(1, 5):
        a = np.pi / 2 * k / 4
        now = (np.sin(a), 1 - np.cos(a))  # towards the gap, below the skin
        dx, dz = now[0] - last[0], now[1] - last[1]
        last = now
        way = vec("SUBTRACT", vec("SCALE", attr("lip_way", "FLOAT_VECTOR"), scale=-float(dx)), vec("SCALE", down, scale=float(dz)))
        ex = new("GeometryNodeExtrudeMesh", mode="EDGES")
        L.new(geo, ex.inputs["Mesh"]), L.new(pick, ex.inputs["Selection"]), L.new(way, ex.inputs["Offset"]), L.new(num("DIVIDE", r_mm, mm), ex.inputs["Offset Scale"])
        geo, pick = ex.outputs["Mesh"], ex.outputs["Top"]
    ex = new("GeometryNodeExtrudeMesh", mode="EDGES")
    # How deep the flange goes: as asked, or by the width of the gap. A tight joint is shallow, or its flange comes out through a thin neighbour
    asked, lip = attr("part_deep"), attr("lip_mm")
    by_width = num("MAXIMUM", num("MULTIPLY", lip, 9.0), num("SUBTRACT", num("MULTIPLY", lip, 23.0), 14.0))
    known = num("LESS_THAN", asked, 98.0)
    goes = num("MINIMUM", depth_mm, num("ADD", num("MULTIPLY", asked, known), num("MULTIPLY", by_width, num("SUBTRACT", 1.0, known))))
    L.new(geo, ex.inputs["Mesh"]), L.new(pick, ex.inputs["Selection"]), L.new(vec("SCALE", down, scale=-1.0), ex.inputs["Offset"]), L.new(num("DIVIDE", goes, mm), ex.inputs["Offset Scale"])
    # A shut line is dark because a black seal closes it below. Both sides carry half of it, as a strip of its own faces.
    deep = new("FunctionNodeBooleanMath", operation="AND")
    L.new(ex.outputs["Top"], deep.inputs[0]), L.new(compare(attr("lip_mm"), 1.0), deep.inputs[1])
    floor = new("GeometryNodeExtrudeMesh", mode="EDGES")
    L.new(ex.outputs["Mesh"], floor.inputs["Mesh"]), L.new(deep.outputs[0], floor.inputs["Selection"]), L.new(vec("SCALE", attr("lip_way", "FLOAT_VECTOR"), scale=-1.0), floor.inputs["Offset"])
    L.new(num("DIVIDE", num("ADD", num("ADD", attr("lip_mm"), 1.4), r_mm), mm), floor.inputs["Offset Scale"])
    dark = new("GeometryNodeSetMaterial")
    dark.inputs["Material"].default_value = seal()
    L.new(floor.outputs["Mesh"], dark.inputs["Geometry"]), L.new(floor.outputs["Side"], dark.inputs["Selection"])
    # An edge with nothing beside it, like a wheel arch, is folded back behind the panel, as sheet metal is hemmed. Seen from below or from the side it has a thickness
    free = new("FunctionNodeBooleanMath", operation="AND")
    shallow = new("FunctionNodeBooleanMath", operation="NOT")
    L.new(compare(lip, 1.0), shallow.inputs[0]), L.new(ex.outputs["Top"], free.inputs[0]), L.new(shallow.outputs[0], free.inputs[1])
    hem = new("GeometryNodeExtrudeMesh", mode="EDGES")
    L.new(dark.outputs[0], hem.inputs["Mesh"]), L.new(free.outputs[0], hem.inputs["Selection"]), L.new(attr("lip_way", "FLOAT_VECTOR"), hem.inputs["Offset"])
    hem.inputs["Offset Scale"].default_value = 6.0 / mm
    smooth = new("GeometryNodeSetShadeSmooth")
    L.new(hem.outputs["Mesh"], smooth.inputs[0])
    L.new(smooth.outputs[0], o.inputs[0])
    for k, n in enumerate(N):
        n.location = (200 * (k % 10), -230 * (k // 10))
    return g


def twin(ob, where):
    """The other half of the car shows the same line. One curve, two places, so both halves cannot drift apart."""
    t = bpy.data.objects.new(ob.name + " mirrored", ob.data)
    t.scale, t.color, t.show_in_front, t.hide_select = (1, -1, 1), ob.color, True, True
    where.objects.link(t)


def show(group, details, mm, body):
    """Lines on both halves, and the details laid onto the rounded skin"""
    from mathutils.bvhtree import BVHTree

    scene = bpy.context.scene.collection
    other = bpy.data.collections.new("Lines mirrored")
    scene.children.link(other)
    for ob in list(group.objects):
        if not ob["line"].startswith(("F_", "C_")):
            twin(ob, other)
    if not details:
        return {}
    extra = bpy.data.collections.new("Details")
    scene.children.link(extra)
    tree, out = BVHTree.FromObject(body, bpy.context.evaluated_depsgraph_get()), {}
    for n, r in details.items():
        P = np.asarray(r["points_mm"], float)
        hit = [tree.find_nearest(p / mm) for p in P]
        gap = np.array([h[3] for h in hit]) * mm
        if np.median(gap) < 25 and not r.get("free"):  # further away it is a part of its own, like a rail, and a light bar lies behind its lens
            P = np.array([np.array(h[0]) * mm if g < 40 else p for h, g, p in zip(hit, gap, P)])
        ob = curve(n, P, mm, extra, (0.15, 0.85, 0.95, 1))
        ob["line"], ob["side"] = n, r["side"]
        if r["side"] == "paired":
            twin(ob, other)
        out[n] = dict(points_mm=np.round(P, 3).tolist(), side=r["side"], off_skin_mm=round(float(np.median(gap)), 1))
    return out


def metal_of(file, mm=1000.0):
    """The body as finish.py made it, quads with their own shading, as a mesh"""
    z = np.load(file, allow_pickle=False)
    P, Q, names = z["points"] / mm, z["quads"], [str(n) for n in z["names"]]
    me = bpy.data.meshes.new("Body")
    me.vertices.add(len(P)), me.loops.add(Q.size), me.polygons.add(len(Q))
    me.vertices.foreach_set("co", P.astype("f").ravel())
    me.loops.foreach_set("vertex_index", Q.astype("i").ravel())
    me.polygons.foreach_set("loop_start", np.arange(0, Q.size, 4, dtype="i"))
    me.update(calc_edges=True)
    for n in names:
        me.materials.append(seal() if n == "seal" else bpy.data.materials.get(n) or paint_of(n))
    me.polygons.foreach_set("material_index", z["mat"][: len(Q)].astype("i"))
    own = [str(p).split(".")[0] for p in z["panel"]]
    panels = sorted(set(own))
    index = {p: i for i, p in enumerate(panels)}
    me.attributes.new("panel", "INT", "FACE").data.foreach_set("value", [index[o] for o in own])
    me["panels"] = json.dumps(panels)
    me.polygons.foreach_set("use_smooth", np.ones(len(Q), bool))
    for n in ("field", "cell", "kind", "span", "rows1", "rows0"):
        if n in z:
            me.attributes.new(n, "INT", "FACE").data.foreach_set("value", z[n].astype("i"))
    if "fold_edge" not in z:
        me.attributes.new("custom_normal", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", z["point_normal"].astype("f").ravel())  # ways of their own that stay true when faces beside them go
        return me
    me.attributes.new("custom_normal", "FLOAT_VECTOR", "CORNER").data.foreach_set("vector", z["corner_normal"].astype("f").ravel())  # at a plain edge the metal has two
    me.attributes.new("own_material", "INT", "FACE").data.foreach_set("value", z["mat"][: len(Q)].astype("i"))
    E = np.empty(2 * len(me.edges), "i")
    me.edges.foreach_get("vertices", E)
    key = lambda e: e.min(1).astype(np.int64) * len(P) + e.max(1)
    have = key(E.reshape(-1, 2))
    o = np.argsort(have)
    at = o[np.searchsorted(have[o], key(z["fold_edge"]))]
    line, reach = np.zeros(len(have), "i"), np.zeros(len(have), "f")
    line[at], reach[at] = z["fold_line"] + 1, z["fold_reach"].mean(1)
    me.attributes.new("fillet_line", "INT", "EDGE").data.foreach_set("value", line)
    me.attributes.new("fillet_reach", "FLOAT", "EDGE").data.foreach_set("value", reach)
    me["fillets"] = json.dumps([[str(n), round(float(r), 2)] for n, r in zip(z["fold_names"], z["fold_radius"])])
    me.materials.append(bpy.data.materials.get("fillet") or bpy.data.materials.new("fillet"))  # the last slot. The bevel marks its faces with it, and Fillet light gives them the material beside them again
    return me


WIDEST_MM = 40.0  # as far from its edge as a roll may reach


def radii(lines):
    """The feature that is changed: one radius in mm for every character line. It says how far the roll of each edge reaches, and Blender's own bevel does the rest"""
    g = bpy.data.node_groups.new("Fillet radii", "GeometryNodeTree")
    g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    every = g.interface.new_socket("All radii x", in_out="INPUT", socket_type="NodeSocketFloat")
    every.default_value, every.min_value, every.max_value = 1.0, 0.0, 4.0
    for n, r in lines:
        s = g.interface.new_socket(n, in_out="INPUT", socket_type="NodeSocketFloat", description="Radius in mm. 0 leaves a sharp edge")
        s.default_value, s.min_value, s.max_value = r, 0.0, 200.0
    new, link = g.nodes.new, g.links.new
    a, z = new("NodeGroupInput"), new("NodeGroupOutput")
    line, reach = new("GeometryNodeInputNamedAttribute"), new("GeometryNodeInputNamedAttribute")
    line.data_type, line.inputs["Name"].default_value = "INT", "fillet_line"
    reach.data_type, reach.inputs["Name"].default_value = "FLOAT", "fillet_reach"
    pick = new("GeometryNodeIndexSwitch")
    pick.data_type = "FLOAT"
    while len(pick.index_switch_items) < len(lines) + 1:
        pick.index_switch_items.new()
    link(line.outputs["Attribute"], pick.inputs["Index"])
    pick.inputs[1].default_value = 0.0
    for i in range(len(lines)):
        link(a.outputs[2 + i], pick.inputs[2 + i])
    much = pick.outputs[0]
    for other in (reach.outputs["Attribute"], a.outputs[1], 1 / WIDEST_MM):
        m = new("ShaderNodeMath")
        m.operation, m.use_clamp = "MULTIPLY", other == 1 / WIDEST_MM
        link(much, m.inputs[0])
        if isinstance(other, float):
            m.inputs[1].default_value = other
        else:
            link(other, m.inputs[1])
        much = m.outputs[0]
    keep = new("GeometryNodeStoreNamedAttribute")
    keep.data_type, keep.domain, keep.inputs["Name"].default_value = "FLOAT", "EDGE", "bevel_weight_edge"
    link(a.outputs[0], keep.inputs["Geometry"]), link(much, keep.inputs["Value"]), link(keep.outputs[0], z.inputs[0])
    return g


def light_on(slot):
    """After the bevel: light runs over a roll from the way of the one sheet to the way of the other. slot: the material the bevel gave its faces, only to know them by"""
    g = bpy.data.node_groups.new("Fillet light", "GeometryNodeTree")
    g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    new, link = g.nodes.new, g.links.new
    a, z = new("NodeGroupInput"), new("NodeGroupOutput")
    ix, own, was, true = new("GeometryNodeInputMaterialIndex"), new("GeometryNodeInputNamedAttribute"), new("GeometryNodeInputNamedAttribute"), new("GeometryNodeInputNormal")
    own.data_type, own.inputs["Name"].default_value = "FLOAT_VECTOR", "custom_normal"
    was.data_type, was.inputs["Name"].default_value = "INT", "own_material"

    def node(kind, how, *ins, out=0, **more):
        n = new(kind)
        if how:
            n.operation = how
        for k, v in more.items():
            setattr(n, k, v)
        open_ = [i for i in n.inputs if i.enabled]  # which sockets a node shows for this kind of number differs from version to version
        for i, x in zip(open_, ins):
            if hasattr(x, "is_output"):
                link(x, i)
            else:
                i.default_value = x
        return n.outputs[out]

    def held(geo, domain, kind, value):
        """A field worked out on one kind of element and kept there"""
        n = new("GeometryNodeCaptureAttribute")
        n.domain = domain
        n.capture_items.new(kind, "x")
        link(geo, n.inputs["Geometry"]), link(value, n.inputs["x"])
        return n.outputs["Geometry"], n.outputs["x"]

    arc = node("FunctionNodeCompare", "", ix.outputs[0], slot, data_type="INT", operation="EQUAL")
    flat = node("ShaderNodeMath", "SUBTRACT", 1.0, arc)
    geo, face = held(a.outputs[0], "FACE", "VECTOR", true.outputs["True Normal"] if "True Normal" in true.outputs else true.outputs[0])
    scaled = lambda v, by: node("ShaderNodeVectorMath", "SCALE", v, by)
    geo, sheet = held(geo, "CORNER", "VECTOR", scaled(own.outputs["Attribute"], flat))
    geo, sheet = held(geo, "POINT", "VECTOR", sheet)  # the mean of what the sheet says at this point
    geo, bend = held(geo, "FACE", "VECTOR", scaled(face, arc))
    geo, bend = held(geo, "POINT", "VECTOR", bend)
    geo, touched = held(geo, "POINT", "FLOAT", arc)
    beside = node("FunctionNodeCompare", "GREATER_THAN", node("ShaderNodeVectorMath", "LENGTH", sheet, out=1), 1e-4)
    way = node("GeometryNodeSwitch", "", beside, bend, sheet, input_type="VECTOR")
    way = node("ShaderNodeVectorMath", "NORMALIZE", way)
    on = node("FunctionNodeCompare", "GREATER_THAN", touched, 1e-4)
    keep = new("GeometryNodeStoreNamedAttribute")
    keep.data_type, keep.domain, keep.inputs["Name"].default_value = "FLOAT_VECTOR", "CORNER", "custom_normal"
    link(geo, keep.inputs["Geometry"]), link(on, keep.inputs["Selection"]), link(way, keep.inputs["Value"])
    back = new("GeometryNodeSetMaterialIndex")
    link(keep.outputs[0], back.inputs["Geometry"]), link(was.outputs["Attribute"], back.inputs["Material Index"]), link(back.outputs[0], z.inputs[0])
    return g


def filleted(ob):
    """Character lines rolled as a CAD program does it: the net has one plain edge for each, the radius is a number in the modifier Fillets, and the roll is made last. Nothing of it is in the mesh"""
    lines = json.loads(ob.data.get("fillets", "[]"))
    if not lines:
        return
    slot = [m.name for m in ob.data.materials].index("fillet")
    m = ob.modifiers.new("Fillets", "NODES")
    m.node_group = radii(lines)
    b = ob.modifiers.new("Fillet roll", "BEVEL")
    b.limit_method, b.offset_type, b.width, b.segments, b.profile = "WEIGHT", "OFFSET", WIDEST_MM / 1000, 4, 0.5
    b.material, b.use_clamp_overlap, b.harden_normals, b.miter_outer, b.loop_slide = slot, False, False, "MITER_PATCH", True
    m = ob.modifiers.new("Fillet light", "NODES")
    m.node_group = light_on(slot)


def radius(ob, line, mm=None):
    """Read or set the radius of one character line on a body that is open in Blender. line: its name, or "All radii x" for a factor on all of them"""
    m = ob.modifiers["Fillets"]
    key = next(i.identifier for i in m.node_group.interface.items_tree if i.name == line)
    new = getattr(getattr(m, "properties", None), "inputs", None)
    if mm is not None:
        if new is not None:
            getattr(new, key).value = float(mm)
        else:
            m[key] = float(mm)
        ob.update_tag()
        bpy.context.view_layer.update()
    return float(getattr(new, key).value if new is not None else m[key])


def rolls(ob):
    """What the modifiers made of the character lines: how many squares, and where a roll has torn or lies over itself, because its radius is wider than the metal beside it"""
    dg = bpy.context.evaluated_depsgraph_get()
    light = ob.modifiers["Fillet light"]
    light.show_viewport = False  # it takes the mark off the rolled faces
    dg.update()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    slot = [m.name for m in ob.data.materials].index("fillet")
    n = len(me.polygons)
    mat, way, mid, area, total, start = np.empty(n, "i"), np.empty(3 * n, "f"), np.empty(3 * n, "f"), np.empty(n, "f"), np.empty(n, "i"), np.empty(n, "i")
    for name, x in (("material_index", mat), ("normal", way), ("center", mid), ("area", area), ("loop_total", total), ("loop_start", start)):
        me.polygons.foreach_get(name, x)
    sheet = np.empty(3 * len(me.loops), "f")
    me.attributes["custom_normal"].data.foreach_get("vector", sheet)
    way, mid, sheet = way.reshape(-1, 3), mid.reshape(-1, 3) * 1000, np.add.reduceat(sheet.reshape(-1, 3), start)
    sheet /= np.linalg.norm(sheet, axis=1)[:, None] + 1e-9
    ev.to_mesh_clear()
    light.show_viewport = True
    dg.update()
    bad = np.flatnonzero((mat == slot) & ((way * sheet).sum(1) < 0.2) & (area * 1e6 > 0.5))
    places = []
    for i in bad[np.argsort(-area[bad])]:
        if all(np.linalg.norm(mid[i] - p["at_mm"]) > 40 for p in places):
            near = bad[np.linalg.norm(mid[bad] - mid[i], axis=1) < 40]
            places.append(dict(at_mm=mid[i].round().astype(int).tolist(), mm2=round(float(area[near].sum() * 1e6), 1)))
    return dict(squares=int(n), rolled=int((mat == slot).sum()), quads_percent=round(100 * float((total == 4).mean()), 2), torn=places[:12])


def eased(ob, rounds=5, near=70.0, least=1.0):
    """Where the metal beside a line is narrower than its roll, in a corner mostly, the radius gives way there and is back a hand's breadth further on, as with a fillet of varying radius in a CAD program.
    -> where, and what is left of the radius there"""
    me, told = ob.data, []
    if "fillet_reach" not in me.attributes or "Fillet roll" not in ob.modifiers:
        return told
    n = len(me.edges)
    reach, ends, P = np.empty(n, "f"), np.empty(2 * n, "i"), np.empty(3 * len(me.vertices), "f")
    me.attributes["fillet_reach"].data.foreach_get("value", reach)
    me.edges.foreach_get("vertices", ends), me.vertices.foreach_get("co", P)
    on = np.flatnonzero(reach > 0)
    if not len(on):
        return told
    mid = P.reshape(-1, 3)[ends.reshape(-1, 2)[on]].mean(1) * 1000
    share = np.ones(len(on))
    for _ in range(rounds):
        spots = [t["at_mm"] for t in rolls(ob)["torn"] if t["mm2"] > least]
        if not spots:
            break
        for p in spots:
            x = np.clip(1 - np.linalg.norm(mid - p, axis=1) / near, 0, 1)
            share *= 1 - 0.45 * np.clip(2.2 * x * x * (3 - 2 * x), 0, 1)
        new = reach.copy()
        new[on] *= share
        me.attributes["fillet_reach"].data.foreach_set("value", new)
        me.update()
        ob.update_tag()
        bpy.context.view_layer.update()
        told += [p for p in spots if all(np.linalg.norm(np.subtract(p, q)) > near for q in told)]
    return [dict(at_mm=p, radius_left=round(float(share[np.linalg.norm(mid - p, axis=1).argmin()]), 2)) for p in told]


def handed(ob, file):
    """The body as it leaves this file, after all its modifiers, with the way light sees each corner. This is what the judges look at: a dent that a modifier made is as much a dent as any other"""
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    n, m = len(me.polygons), len(me.loops)
    P, at, way, start, total, panel, kind = np.empty(3 * len(me.vertices), "f"), np.empty(m, "i"), np.empty(3 * m, "f"), np.empty(n, "i"), np.empty(n, "i"), np.zeros(n, "i"), np.zeros(n, "i")
    me.vertices.foreach_get("co", P), me.loops.foreach_get("vertex_index", at), me.corner_normals.foreach_get("vector", way)
    me.polygons.foreach_get("loop_start", start), me.polygons.foreach_get("loop_total", total)
    for name, x in (("panel", panel), ("kind", kind)):
        if name in me.attributes:
            me.attributes[name].data.foreach_get("value", x)
    corner, face = [np.stack([start + np.minimum(k, total - 1) for k in range(4)], 1)], [np.arange(n)]
    for f in np.flatnonzero(total > 4):  # the rest of a face with more corners, as a fan
        for k in range(3, total[f] - 1):
            corner.append(start[f] + np.array([[0, k, min(k + 1, total[f] - 1), min(k + 1, total[f] - 1)]])), face.append([f])
    corner, face = np.vstack(corner), np.concatenate(face).astype(int)
    np.savez(file, points=P.reshape(-1, 3) * 1000, quads=at[corner], way=way.reshape(-1, 3)[corner], panel=np.array(json.loads(ob.data.get("panels", '[""]')))[panel[face]], kind=kind[face])
    ev.to_mesh_clear()


def finished(file, cage, mm=1000.0):
    """The body as finish.py made it. The cage with its live modifiers stays in the file, hidden, for whoever wants to go on from there"""
    cage.name = cage.data.name = "Cage"
    cage.hide_render = True
    ob = bpy.data.objects.new("Body", metal_of(file, mm))
    bpy.context.scene.collection.objects.link(ob)
    filleted(ob)
    with np.load(file, allow_pickle=False) as z:
        if "main" in z:
            net_over(ob, z["points"] / mm, z["main"])
    return ob


def net_over(ob, P, edges):
    """The lines of the cage as they lie on the finished metal, as an object of their own. With all squares of the skin drawn nobody sees how the net runs"""
    used, e = np.unique(edges, return_inverse=True)
    me = bpy.data.meshes.new("Net")
    me.from_pydata(P[used].tolist(), e.reshape(-1, 2).tolist(), [])
    net = bpy.data.objects.new("Net", me)
    net.display_type, net.show_in_front, net.hide_render, net.hide_select = "WIRE", False, True, True
    ob.show_wire = False
    bpy.context.scene.collection.objects.link(net)
    return net


def measure(ob, lines, mm=1000.0):
    """How far the rounded skin stays from the lines"""
    from mathutils.bvhtree import BVHTree

    tree, rows = BVHTree.FromObject(ob, bpy.context.evaluated_depsgraph_get()), []
    for n, P in lines.items():
        if n.startswith(("F_", "C_")):
            continue
        P = np.asarray(P, float) / mm
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        d = [tree.find_nearest(q)[3] * mm for q in np.stack([np.interp(np.linspace(0, s[-1], 80), s, c) for c in P.T], 1)]
        rows.append((float(np.percentile(d, 90)), float(max(d)), n))
    return dict(median_mm=round(float(np.median([r[0] for r in rows])), 2), max_mm=round(max(r[1] for r in rows), 1),
                off_line=[dict(line=n, mm=round(a, 1)) for a, _, n in sorted(rows, reverse=True) if a > 6])  # fmt: skip


def widths(ob, lines, names, mm=1000.0, metal=None, skin=None, probe=None):
    """metal: the finished body, where ob is only the cage, and skin the same body before it was opened. How wide each gap really is along its line, measured below the rolled lips from wall to wall, and how calm each of its two lips runs"""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    tree, rows = BVHTree.FromObject(metal or ob, dg), []
    ob.modifiers["Parting lines"].show_viewport = False
    dg.update()
    if metal:
        with np.load(skin, allow_pickle=False) as z:
            whole = BVHTree.FromPolygons((z["points"] / mm).tolist(), z["tri"].tolist())
    else:
        whole = BVHTree.FromObject(ob, dg)
    ob.modifiers["Parting lines"].show_viewport = metal is None
    ends = {n: [np.asarray(lines[n][e], float) for e in (0, -1)] for n in lines}
    for n in names:
        if n not in lines or not np.isfinite((probe or {}).get(n, 0.0)):  # what lies on a panel has no gap to measure
            continue
        P = np.asarray(lines[n], float)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        if s[-1] < 45:
            continue
        got = []
        for u in np.arange(14, s[-1] - 13, 2.5):
            at = lambda x: np.array([np.interp(x, s, c) for c in P.T])
            t = at(u + 3) - at(u - 3)
            hit = whole.find_nearest(Vector(at(u) / mm))
            if hit[0] is None or hit[3] * mm > 6:
                continue
            k = np.array(hit[1])
            for _ in range(2):
                b = np.cross(k, t / (np.linalg.norm(t) + 1e-9))
                b /= np.linalg.norm(b) + 1e-9
                k = sum(np.array(whole.find_nearest(Vector((np.array(hit[0]) * mm + b * e) / mm))[1]) for e in (-5.0, 5.0))
                k /= np.linalg.norm(k) + 1e-9
            b = np.cross(k, t / (np.linalg.norm(t) + 1e-9))
            b /= np.linalg.norm(b) + 1e-9
            both, depths = [], (5.0, 3.5)
            if probe:  # one side may lie lower than the other. Both walls are met just below the roll of the lower one
                falls = [tree.ray_cast(Vector((np.array(hit[0]) * mm + b * e + k * 8) / mm), Vector(-k), 0.03) for e in (4.5, -4.5)]
                if any(f[0] is None for f in falls):
                    continue
                lowest = max(f[3] * mm - 8 for f in falls)
                depths = (lowest + 2.0, lowest + 1.85)
            for low in depths:  # a tooth goes down the whole wall. What shows at one depth only is a wall seen askew
                o = Vector((np.array(hit[0]) * mm - k * low) / mm)
                a, c = (tree.ray_cast(o, Vector(b * e), 0.02) for e in (1, -1))
                if a[0] is not None and c[0] is not None:
                    both.append((u, (a[3] + c[3]) * mm, a[3] * mm, c[3] * mm))
            if both:
                got.append(both)
        # Where another shut line runs in, the lip rolls into that one: an opening, no tooth
        fine = np.stack([np.interp(np.linspace(0, s[-1], max(50, int(s[-1] / 3))), s, c) for c in P.T], 1)
        doors = [float(np.linspace(0, s[-1], len(fine))[k]) for m, two in ends.items() if m != n and not m.startswith("C_") for q in two for q in (q, q * [1, -1, 1]) for k in [int(np.linalg.norm(fine - q, axis=1).argmin())] if np.linalg.norm(fine[k] - q) < 6]
        got = [g for g in got if all(abs(g[0][0] - u) > 22 for u in doors)]
        if len(got) >= 8:
            usual = [float(np.median([g[0][i] for g in got])) for i in (2, 3)]
            got = [min(g, key=lambda x: abs(x[2] - usual[0]) + abs(x[3] - usual[1])) for g in got]
            w = np.array([g[1] for g in got])
            mid = float(np.median(w))
            at_, rough = np.array([g[0] for g in got]), np.zeros(len(got))
            for side in (2, 3):  # a lip may lie a little off, but never in teeth: what is left when 30 mm of it are taken as one calm curve
                x = np.array([g[side] for g in got])
                for i, u in enumerate(at_):
                    k = np.abs(at_ - u) < 15
                    if k.sum() >= 6:
                        near = np.polyfit(at_[k] - u, x[k], 2)
                        rough[i] = max(rough[i], abs(near[2] - x[i]))
            teeth = np.flatnonzero(rough > 0.45)
            off = np.abs(w - mid)
            rows.append(dict(line=n, mm=round(mid, 2), least_mm=round(float(np.percentile(w, 4)), 2), most_mm=round(float(np.percentile(w, 96)), 2), even_percent=round(100 * float((off < max(0.3, 0.1 * mid)).mean())), at_mm=np.round([np.interp(got[int(off.argmax())][0], s, c) for c in P.T]).astype(int).tolist(), samples=len(got), teeth=int(len(teeth)), rough_mm=round(float(np.percentile(rough, 98)), 2), teeth_at_mm=np.round([np.interp(at_[int(rough.argmax())], s, c) for c in P.T]).astype(int).tolist()))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("plan"), p.add_argument("lines"), p.add_argument("out"), p.add_argument("--look"), p.add_argument("--details"), p.add_argument("--sweeps"), p.add_argument("--report"), p.add_argument("--skin"), p.add_argument("--finished"), p.add_argument("--light"), p.add_argument("--laid"), p.add_argument("--level", type=int, default=3)
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    z = np.load(a.plan, allow_pickle=False)
    plan = {k: z[k] for k in ("points", "control", "quads", "sharp", "strength", "side", "owner", "part", "part_mm", "part_deep", "pin", "pin_steps", "bevel")}
    plan["joint_way"] = z["joint_way"] if "joint_way" in z.files else []
    plan["part_lines"] = [str(n) for n in z["part_lines"]] if "part_lines" in z.files else []
    plan["probe"] = {k: float(x) for k, x in (str(p).rsplit("|", 1) for p in z["part_probe"] if "|" in str(p))} if "part_probe" in z.files and len(z["lip_edge"]) else {}
    plan["pairs"] = [(int(v), str(n), float(t)) for v, n, t in zip(z["pair_v"], z["pair_line"], z["pair_t"])]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = "METRIC"
    look = json.loads(Path(a.look).read_text(encoding="utf-8")) if a.look else []
    ob, group, _ = body(plan, json.loads(Path(a.lines).read_text(encoding="utf-8")), 1000.0, a.level)
    dress(ob.data, plan["owner"], look)
    now = evaluated(ob, ["co"])  # must open exactly as planned
    found = json.loads(Path(a.details).read_text(encoding="utf-8")) if a.details else {}
    found = show(group, found, 1000.0, ob)
    if a.details:
        Path(a.details).write_text(json.dumps(found), encoding="utf-8")
    for n, r in (json.loads(Path(a.sweeps).read_text(encoding="utf-8")) if a.sweeps else {}).items():
        sweep(n, r, 1000.0)
    opened = ob.modifiers.get("Parting lines")
    shown = finished(a.light or a.finished, ob) if a.finished else None  # what goes into the file has squares where the metal bends. Whatever is measured below is measured on all of them
    if opened:
        opened.show_viewport = not shown
    if shown:
        ob.hide_set(True)
    rolled = dict(eased=eased(shown), **rolls(shown)) if shown and "Fillet light" in shown.modifiers else None
    for m in ob.modifiers:
        if m.type == "SUBSURF":
            m.show_only_control_edges = True
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(a.out).resolve()))
    ob.hide_set(False)
    metal = shown
    if shown and a.report:
        handed(shown, Path(a.report).with_name("handed.npz"))
    if a.light:
        bpy.data.objects.remove(shown)
        metal = finished(a.finished, ob)
    if opened:
        dg = bpy.context.evaluated_depsgraph_get()
        me = (metal or ob).evaluated_get(dg).to_mesh()
        print("PARTED", len(me.vertices), len(me.polygons))
        if a.report:
            Path(a.report).with_name("gaps.json").write_text(json.dumps(widths(ob, json.loads(Path(a.laid if metal else a.lines).read_text(encoding="utf-8")), plan["part_lines"], metal=metal, skin=a.skin, probe=plan["probe"])), encoding="utf-8")
        opened.show_viewport = False
    if a.skin and not metal:  # the rounded skin as triangles, for wire
        dg = bpy.context.evaluated_depsgraph_get()
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        P, T = np.empty(len(me.vertices) * 3, "f"), np.empty(len(me.loop_triangles) * 3, "i")
        me.vertices.foreach_get("co", P), me.loop_triangles.foreach_get("vertices", T)
        M = np.empty(len(me.loop_triangles), "i")
        me.loop_triangles.foreach_get("material_index", M)
        np.savez(a.skin, points=P.reshape(-1, 3).astype(float) * 1000, tri=T.reshape(-1, 3), mat=M, names=np.array([m.name for m in ob.data.materials]))
        ev.to_mesh_clear()
    if a.report:
        report = measure(ob, json.loads(Path(a.lines).read_text(encoding="utf-8")))
        if metal:
            import contact

            report["crossings"] = contact.sheet(metal)
            report["fillets"] = rolled
        Path(a.report).write_text(json.dumps(report), encoding="utf-8")
    print("LIVE", len(ob.data.polygons), "quads", len(group.objects), "lines", len(now["co"]), "points")


if __name__ == "__main__":
    main()
