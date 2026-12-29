"""Runs in Blender. car.blend, ask.json, folder"""

import json
import re
import sys
from fnmatch import fnmatchcase
from pathlib import Path
import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Vector

src, ask, out = sys.argv[sys.argv.index("--") + 1 :][:3]
out = Path(out)
ask = json.loads(Path(ask).read_text(encoding="utf8"))
bpy.ops.wm.open_mainfile(filepath=src)
scene = bpy.context.scene
body = bpy.data.objects["Body"]
panels = json.loads(body.data.get("panels", "[]"))


def like(n, pats):
    return any(fnmatchcase(n.lower(), p.lower()) for p in (pats if isinstance(pats, list) else [pats])) if pats else False


def at_level(k):
    for ob in [body, *parts]:
        for m in ob.modifiers:
            if m.type == "SUBSURF":
                m.levels = min(k, m.render_levels) if ob is not body else k
            elif m.type == "BEVEL" and ob is not body:
                m.show_viewport = k > 0
            elif m.name.startswith("Fillet"):  # a car seen from afar keeps its edges and no roll
                m.show_viewport = k > 1
    cut = body.modifiers.get("Parting lines")
    if cut:
        cut.show_viewport = True
    bpy.context.view_layer.update()


def frozen(ob):
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=bpy.context.evaluated_depsgraph_get())
    me.transform(ob.matrix_world)
    return me


def only(me, keep):
    b = bmesh.new()
    b.from_mesh(me)
    b.faces.ensure_lookup_table()
    bmesh.ops.delete(b, geom=[f for f in b.faces if not keep[f.index]], context="FACES")
    used = {f.material_index for f in b.faces}
    b.to_mesh(me)
    b.free()
    return used


def thin(me):
    """Only the materials that are used, and nothing that helped to build it"""
    if not len(me.polygons):
        return
    ix = np.empty(len(me.polygons), "i")
    me.polygons.foreach_get("material_index", ix)
    ix = np.clip(ix, 0, max(0, len(me.materials) - 1))
    used = sorted(set(ix.tolist()))
    mats = [me.materials[i] for i in used] if len(me.materials) else []
    me.materials.clear()
    for m in mats:
        me.materials.append(m)
    me.polygons.foreach_set("material_index", [used.index(i) for i in ix.tolist()])
    for a in [a.name for a in me.attributes if not a.is_internal and not a.is_required and a.name not in ("sharp_face", "sharp_edge", "material_index", "UVMap", "custom_normal")]:
        if a in me.attributes:
            me.attributes.remove(me.attributes[a])


parts = [o for o in scene.objects if o.type == "MESH" and o is not body and not o.hide_render]
groups, wheels = ask["groups"], ask["wheels"]


def home(name, y):
    for n, g in groups.items():
        if g.get("only") and g["only"] != ("right" if y > 0 else "left"):
            continue
        if like(name, g.get("parts") if isinstance(g.get("parts"), list) else (g.get("parts") or "").split("|") if g.get("parts") else None):
            return (n, ("right" if y > 0 else "left") if g.get("sides") else "")
    for n, p in wheels.items():
        if like(name, p):
            return (n, "right" if y > 0 else "left")
    return ("Body", "")


def rougher(me, level):
    """The body with only those rows of squares that thrift.py left for this level. Many small squares become one where all of them are there"""
    n = len(me.polygons)
    total = np.empty(n, "i")
    me.polygons.foreach_get("loop_total", total)
    if level > 1 or (total != 4).any():
        return me
    get = lambda name: (lambda x: (me.attributes[name].data.foreach_get("value", x), x)[1])(np.empty(n, "i"))
    field, cell, span, rows = get("field"), get("cell"), get("span"), get(f"rows{max(level, 0)}")
    a, b, wa, wb = cell % 64, cell // 64, span % 64, span // 64
    lo, hi, inside = np.zeros((n, 2), "i"), np.full((n, 2), 8, "i"), np.ones(n, bool)
    for k in range(1, 8):  # the rows that stay on both sides of every square
        for d, (at, wide) in enumerate(((a, wa), (b, wb))):
            on = (rows >> (k + 9 * d)) & 1 == 1
            lo[:, d] = np.where(on & (at >= k), k, lo[:, d])
            hi[:, d] = np.where(on & (at + wide <= k), np.minimum(hi[:, d], k), hi[:, d])
            inside &= ~(on & (at < k) & (at + wide > k))
    _, group = np.unique(np.c_[field, lo], axis=0, return_inverse=True)
    group = group.ravel()
    whole = np.bincount(group, wa * wb) == np.bincount(group, (hi - lo).prod(1)) / np.bincount(group)
    whole &= np.bincount(group, ~inside) == 0  # where something was cut out of the body the small squares stay
    corner = lambda x, y: np.flatnonzero(((a == lo[:, 0]) if x else (a + wa == hi[:, 0])) & ((b == lo[:, 1]) if y else (b + wb == hi[:, 1])))
    return merged(me, group, whole, [corner(1, 1), corner(1, 0), corner(0, 0), corner(0, 1)])


def coarser(me, step):
    """The finished body with only every second, fourth or eighth row of its squares. The points that stay do not move and keep their way out, so outline, gaps and light stay the same"""
    n = len(me.polygons)
    total = np.empty(n, "i")
    me.polygons.foreach_get("loop_total", total)
    if step < 2 or "field" not in me.attributes or (total != 4).any():
        return me
    field, cell = np.empty(n, "i"), np.empty(n, "i")
    me.attributes["field"].data.foreach_get("value", field), me.attributes["cell"].data.foreach_get("value", cell)
    a, b = cell % 64, cell // 64
    _, group, count = np.unique(np.stack([field, a // step, b // step], 1), axis=0, return_inverse=True, return_counts=True)
    group = group.ravel()
    lo_a, hi_a, lo_b, hi_b = (np.full(len(count), x) for x in (99, -1, 99, -1))
    np.minimum.at(lo_a, group, a), np.maximum.at(hi_a, group, a), np.minimum.at(lo_b, group, b), np.maximum.at(hi_b, group, b)
    whole = count == (hi_a - lo_a + 1) * (hi_b - lo_b + 1)  # where something was cut out of the body the small squares stay
    return merged(me, group, whole, [np.flatnonzero((a == x[group]) & (b == y[group])) for x, y in ((lo_a, lo_b), (lo_a, hi_b), (hi_a, hi_b), (hi_a, lo_b))])


def merged(me, group, whole, corners):
    """One square for every whole group. corners: the small square in each corner of its group, in the order a square counts its points"""
    n = len(me.polygons)
    Q, own, mat, kind = np.empty(4 * n, "i"), np.empty(n, "i"), np.empty(n, "i"), np.zeros(n, "i")
    me.loops.foreach_get("vertex_index", Q)
    me.attributes["panel"].data.foreach_get("value", own)
    if "kind" in me.attributes:
        me.attributes["kind"].data.foreach_get("value", kind)
    me.polygons.foreach_get("material_index", mat)
    at = me.attributes["custom_normal"]
    P, N = np.empty(3 * len(me.vertices), "f"), np.empty(3 * len(at.data), "f")
    me.vertices.foreach_get("co", P), at.data.foreach_get("vector", N)
    Q, P, N = Q.reshape(-1, 4), P.reshape(-1, 3), N.reshape(-1, 3)
    N = N.reshape(-1, 4, 3) if at.domain == "CORNER" else N[Q]  # at a plain edge each side of it has a way of its own
    new, first, way = np.zeros((len(whole), 4), "i"), np.zeros(len(whole), "i"), np.zeros((len(whole), 4, 3), "f")
    for k, i in enumerate(corners):
        new[group[i], k], way[group[i], k] = Q[i, k], N[i, k]
        first[group[i]] = i
    rest = np.flatnonzero(~whole[group])
    way = np.vstack([way[whole], N[rest]])
    Q, src_ = np.vstack([new[whole], Q[rest]]), np.r_[first[whole], rest]
    used, Q = np.unique(Q, return_inverse=True)
    out = bpy.data.meshes.new(me.name)
    out.vertices.add(len(used)), out.loops.add(Q.size), out.polygons.add(len(src_))
    out.vertices.foreach_set("co", P[used].ravel())
    out.loops.foreach_set("vertex_index", Q.astype("i").ravel())
    out.polygons.foreach_set("loop_start", np.arange(0, Q.size, 4, dtype="i"))
    out.update(calc_edges=True)
    for m in me.materials:
        out.materials.append(m)
    out.polygons.foreach_set("material_index", mat[src_])
    out.polygons.foreach_set("use_smooth", np.ones(len(src_), bool))
    out.attributes.new("panel", "INT", "FACE").data.foreach_set("value", own[src_])
    out.attributes.new("kind", "INT", "FACE").data.foreach_set("value", kind[src_])
    out.attributes.new("custom_normal", "FLOAT_VECTOR", "CORNER").data.foreach_set("vector", way.ravel())
    return out


def build(level):
    """{(group, side): [(mesh, name)]}"""
    at_level(level)
    bags = {}
    me = frozen(body)
    if "span" in me.attributes:
        me = rougher(me, level)
    elif "cell" in me.attributes:  # squares per field of the cage tell how fine the finish was
        cells = np.empty(len(me.polygons), "i")
        me.attributes["cell"].data.foreach_get("value", cells)
        me = coarser(me, max(1, (cells.max() // 64 + 1) >> level))
    at = me.attributes.get("panel")
    own = np.zeros(len(me.polygons), "i")
    if at:
        at.data.foreach_get("value", own)
    own = np.array([panels[i] if 0 <= i < len(panels) else "" for i in own], object)
    y = np.array([p.center.y for p in me.polygons])
    kind = np.empty(len(me.polygons), object)
    for i, n in enumerate(own):
        kind[i] = ("Body", "")
        for g, spec in groups.items():
            if spec.get("only") and (y[i] > 0) == (spec["only"] == "left"):
                continue
            if any(fnmatchcase(n, p) for p in str(spec.get("panels", "")).split()):
                kind[i] = (g, ("right" if y[i] > 0 else "left") if spec.get("sides") else "")
                break
    sort = np.zeros(len(me.polygons), "i")
    if "kind" in me.attributes:
        me.attributes["kind"].data.foreach_get("value", sort)
    whole = {g for g, spec in groups.items() if any(home(ob.name, 0)[0] == g and "shut face" in ob.name for ob in parts)}
    blind = np.array([k[0] in whole for k in kind]) & (sort > 1)  # a door with an inner side of its own needs no blind walls in its gap
    glass = {i for i, m in enumerate(me.materials) if m and re.search("glass|privacy|lamp|red", m.name)}
    mat = np.empty(len(me.polygons), "i")
    me.polygons.foreach_get("material_index", mat)
    for k in sorted(set(kind)):
        for clear in (False, True):  # panes are parts of their own, so they can go down or break
            keep = np.array([q == k for q in kind]) & (np.isin(mat, list(glass)) == clear) & ~blind
            if keep.any():
                m = me.copy()
                only(m, keep)
                bags.setdefault(k, []).append((m, "panes" if clear else "skin"))
    for ob in parts:
        m = frozen(ob)
        if not len(m.polygons):
            continue
        y = np.array([p.center.y for p in m.polygons])
        keys = [home(ob.name, s) for s in (1, -1)]
        if keys[0] == keys[1]:
            bags.setdefault(keys[0], []).append((m, ob.name))
            continue
        for side, k in zip((y > 0, y <= 0), keys):
            if not side.any():
                continue
            c = m.copy()
            only(c, side)
            bags.setdefault(k, []).append((c, ob.name))
    return bags


def box(meshes):
    return np.vstack([np.array([v.co for v in m.vertices]) for m, _ in meshes if len(m.vertices)])


def turned_to(how, side):
    """Local Z of the empty runs along the hinge, so that turning it about its own Z opens the part"""
    if not isinstance(how, dict):
        return np.eye(3)
    z = np.array(how["axis"], float) * ([-1, 1, -1] if side == "left" else [1, 1, 1])
    z /= np.linalg.norm(z)
    x = np.array([1.0, 0, 0]) - z[0] * z
    if np.linalg.norm(x) < 1.e-8:
        x = np.array([0., 1., 0.]) - z[1] * z
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1)


def pivot(P, how, side):
    if isinstance(how, dict):
        how = list(how["at"])
    if isinstance(how, list):
        at = np.array(how, float) / 1000
        if side:
            at[1] = abs(at[1]) * (1 if side == "right" else -1)
        return at
    lo, hi = P.min(0), P.max(0)
    mid = (lo + hi) / 2
    if how == "front":
        q = P[P[:, 0] < lo[0] + 0.04]
        return np.array([lo[0], np.median(q[:, 1]), mid[2]])
    if how == "rear":
        return np.array([hi[0], 0 if not side else mid[1], np.median(P[P[:, 0] > hi[0] - 0.04][:, 2])])
    if how == "top":
        q = P[P[:, 2] > hi[2] - 0.03]
        return np.array([q[:, 0].min(), 0 if not side else mid[1], hi[2]])
    if how == "bottom":
        return np.array([mid[0], mid[1], lo[2]])
    if how == "centre":
        return mid
    return np.zeros(3)


def tidy_name(*w):
    return "_".join(re.sub(r"[^A-Za-z0-9]+", "_", x).strip("_") for x in w if x)


# the size of the data sheet. Wheels move along but stay round
at_level(1)
P0 = box([(frozen(body), "")])
stretch, stretched = np.ones(3), {}
for i, k in enumerate(("length", "width", "height")):
    if ask["true_mm"].get(k):
        was = float(np.ptp(P0[:, i]) if k != "height" else P0[:, 2].max()) * 1000
        stretch[i] = ask["true_mm"][k] / was
        stretched[k] = dict(was_mm=round(was), true_mm=ask["true_mm"][k], by=round(float(stretch[i]), 4))
zero = np.array([(P0[:, 0].min() + P0[:, 0].max()) / 2, 0, 0])


def sized(me):
    if stretched and len(me.vertices):
        P = np.array([v.co for v in me.vertices])
        me.vertices.foreach_set("co", (zero + (P - zero) * stretch).ravel())
        me.update()


made, pivots, densities, spots = [], {}, {}, {}
home_scene = {}
for n, level in enumerate(ask["levels"]):
    bags = build(level)
    for k, meshes in bags.items():
        centre = box(meshes) if k[0] in wheels and stretched else None
        for m, _ in meshes:
            if centre is None:
                sized(m)
            else:  # all pieces of one wheel move by the same way
                c = (centre.min(0) + centre.max(0)) / 2
                m.transform(Matrix.Translation(Vector((c - zero) * (stretch - 1) * [1, 1, 0])))
    col = bpy.data.collections.new(f"{ask['name']}_LOD{n}")
    scene.collection.children.link(col)
    root = bpy.data.objects.new(f"{ask['name']}_LOD{n}", None)
    col.objects.link(root)
    if n == 0:  # a car stands on its wheels. The frame it was drawn in may lean by a degree against the road
        feet = sorted((float(b[:, 0].mean()), float(b[:, 2].min())) for b in (box(m) for k, m in bags.items() if k[0] in wheels))
        stand = Matrix.Identity(4)
        if len(feet) > 1 and feet[-1][0] - feet[0][0] > 1:
            mid = (feet[0][0] + feet[-1][0]) / 2
            (xf, zf), (xr, zr) = (np.mean([f for f in feet if (f[0] < mid) == front], 0) for front in (True, False))
            stand = Matrix.Rotation(float(np.arctan2(zr - zf, xr - xf)), 4, "Y")
            stand = Matrix.Translation((0, 0, -(stand @ Vector((xf, 0, zf))).z)) @ stand
    root.matrix_world = stand
    count = 0
    for k, meshes in sorted(bags.items()):
        if k not in spots:
            how = groups.get(k[0], {}).get("hinge", "centre" if k[0] in wheels else "none")
            spots[k] = pivot(box(meshes), how, k[1])
            if how != "none":
                pivots[tidy_name(*k)] = [round(float(x) * 1000, 1) for x in spots[k]]
        at = spots[k]
        node, face = root, np.eye(3)
        if k[0] != "Body":
            node = bpy.data.objects.new(tidy_name(*k) + (f"_LOD{n}" if n else ""), None)
            node.empty_display_size = 0.1
            how = groups.get(k[0], {}).get("hinge")
            face = turned_to(how, k[1])
            node.matrix_local = Matrix.Translation(Vector(at)) @ Matrix(face.tolist()).to_4x4()
            node.parent = root
            if isinstance(how, dict):
                node["opens_deg"] = float(how.get("opens_deg", 60))
            col.objects.link(node)
        by = {}
        for m, name in meshes:  # one object for each material, so nothing of another colour hangs on to it
            thin(m)
            for i, mat in enumerate(m.materials):
                ix = np.empty(len(m.polygons), "i")
                m.polygons.foreach_get("material_index", ix)
                c = m
                if len(m.materials) > 1:
                    c = m.copy()
                    only(c, ix == i)
                    thin(c)
                if len(c.polygons):
                    by.setdefault(mat.name if mat else "none", []).append(c)
        for mat, ms in sorted(by.items()):
            b = bmesh.new()
            for m in ms:
                m.polygons.foreach_set("material_index", [0] * len(m.polygons))
                b.from_mesh(m)
            bmesh.ops.dissolve_degenerate(b, dist=1e-6, edges=b.edges)
            loose = [v for v in b.verts if not v.link_faces]
            bmesh.ops.delete(b, geom=loose, context="VERTS")
            me = bpy.data.meshes.new(tidy_name(*k, mat) + (f"_LOD{n}" if n else ""))
            b.to_mesh(me)
            over = sum(len(e.link_faces) > 2 for e in b.edges)
            bad = sum(f.calc_area() < 1e-10 for f in b.faces)
            b.free()
            own_way = me.attributes.get("custom_normal")
            ways = np.empty(3 * len(own_way.data), "f") if own_way else None
            if own_way:
                own_way.data.foreach_get("vector", ways)
            me.transform(Matrix(face.T.tolist()).to_4x4() @ Matrix.Translation(-Vector(at)))
            if own_way:  # the way each point faces turns along
                me.attributes["custom_normal"].data.foreach_set("vector", (ways.reshape(-1, 3) @ face).astype("f").ravel())
            me.materials.append(bpy.data.materials.get(mat))
            ob = bpy.data.objects.new(me.name, me)
            ob.parent = node
            col.objects.link(ob)
            quads = sum(len(p.vertices) == 4 for p in me.polygons)
            tri = sum(len(p.vertices) - 2 for p in me.polygons)
            count += tri
            if n == 0:
                made.append(dict(name=ob.name, material=mat, faces=len(me.polygons), quads=quads, triangles=tri, bad_faces=bad, edges_over_two=over, unwrapped=False))
            ob["lod"] = n
    densities[f"LOD{n}"] = dict(triangles=count, subdivision=level)
    home_scene[n] = (col, root)

size = np.ptp(np.vstack([box(v) for v in build(ask["levels"][-1]).values()]), axis=0) * stretch
# what built the car is not part of what is handed over
keep = {o for c, _ in home_scene.values() for o in c.objects}
for o in [o for o in bpy.data.objects if o not in keep]:
    bpy.data.objects.remove(o, do_unlink=True)
for c in [c for c in bpy.data.collections if c not in {c for c, _ in home_scene.values()}]:
    bpy.data.collections.remove(c)
if ask["unwrap"]:
    for ob in [o for o in keep if o.type == "MESH"]:
        for o in bpy.context.selected_objects:
            o.select_set(False)
        bpy.context.view_layer.objects.active = ob
        ob.select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.004, area_weight=0.6)
        bpy.ops.object.mode_set(mode="OBJECT")
        ob.select_set(False)
names = {o.name: o for o in keep if o.type == "MESH"}
for r in made:
    r["unwrapped"] = bool(len(names[r["name"]].data.uv_layers))
for n, (c, _) in home_scene.items():
    lay = bpy.context.view_layer.layer_collection.children.get(c.name)
    if lay:
        lay.exclude = n > 0
bpy.data.orphans_purge(do_recursive=True)
bpy.ops.wm.save_as_mainfile(filepath=str(out / f"{ask['name']}.blend"), compress=True)
files, not_written = [f"{ask['name']}.blend"], {}
for n, (c, root) in home_scene.items():
    for m, (d, _) in home_scene.items():
        lay = bpy.context.view_layer.layer_collection.children.get(d.name)
        lay.exclude = m != n
    bpy.context.view_layer.update()
    for o in bpy.context.view_layer.objects:
        o.select_set(True)
    for f in ask["formats"]:
        file = out / f"{ask['name']}_LOD{n}.{f}"
        try:
            if f == "glb":
                bpy.ops.export_scene.gltf(filepath=str(file), export_format="GLB", use_selection=True, export_apply=False, export_yup=True, export_extras=True)
            elif f == "fbx":
                bpy.ops.export_scene.fbx(filepath=str(file), use_selection=True, object_types={"EMPTY", "MESH"}, mesh_smooth_type="FACE", axis_forward="-Z", axis_up="Y", apply_unit_scale=True, use_custom_props=False)
            else:
                file = file.with_suffix(".usdc")
                bpy.ops.wm.usd_export(filepath=str(file), selected_objects_only=True)
            if file.is_file() and file.stat().st_size > 0:
                files.append(file.name)
            else:
                not_written[file.name] = "The exporter did not write a file"
        except Exception as e:
            not_written[file.name] = str(e)[:200]
json.dump(dict(stretched=stretched, objects=made, pivots=pivots, densities=densities, files=files, not_written=not_written, empty_groups=[g for g in [*groups, *wheels] if not any(k[0] == g for k in spots)], size_mm=[round(float(x) * 1000) for x in size]), open(out / "made.json", "w", encoding="utf8"))
print("ASSET", len(made), "objects")
