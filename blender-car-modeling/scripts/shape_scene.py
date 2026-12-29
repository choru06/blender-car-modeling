"""Capture, edit and check vehicle meshes in a disposable Blender process."""

import bpy
import numpy as np
from fnmatch import fnmatchcase
from hashlib import sha256
from pathlib import Path
import sys, json

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from quality import check, write
from shape_warp import apply


def load(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def match(o, r):
    keys = [o.name, "parent:" + (o.parent.name if o.parent else "")]
    keys.extend("group:" + k.name for k in o.users_collection)
    keys.extend("mat:" + k.name for k in o.data.materials if k)
    return any(fnmatchcase(k, s) for s in r for k in keys)


def unit_mm():
    return 1000.0 * bpy.context.scene.unit_settings.scale_length


def coordinates(vertices):
    v = np.empty(3 * len(vertices), np.float32)
    vertices.foreach_get("co", v)
    return v.reshape(-1, 3)


def meshes(options, triangles=False):
    """Keep selection, vertex order, evaluated transforms and physical units identical across runs."""
    deps = bpy.context.evaluated_depsgraph_get()
    scale = unit_mm()
    for ob in sorted(bpy.context.view_layer.objects, key=lambda o: o.name):
        if ob.type != "MESH" or ob.hide_render or all(c.hide_render for c in ob.users_collection):
            continue
        if not match(ob, options.get("include", ["*"])) or match(ob, options.get("exclude", [])):
            continue
        ev = ob.evaluated_get(deps)
        me = ev.to_mesh()
        try:
            if not len(me.polygons):
                continue
            world = np.asarray(ev.matrix_world, float)
            P = (coordinates(me.vertices) @ world[:3, :3].T + world[:3, 3]) * scale
            if not np.isfinite(P).all():
                raise ValueError("Nonfinite coordinates in " + ob.name)
            rows = None
            if triangles:
                me.calc_loop_triangles()
                F = np.empty(3 * len(me.loop_triangles), "i")
                me.loop_triangles.foreach_get("vertices", F)
                rows = F.reshape(-1, 3)
                if np.linalg.det(world[:3, :3]) < 0:
                    rows = rows[:, ::-1]
        finally:
            ev.to_mesh_clear()
        yield ob, P, world[:3, :3], rows


def capture(options, path):
    pts, tri, labels, names, materials, roles, owners = [], [], [], [], [], [], []
    offset = 0
    for ob, P, _, rows in meshes(options, triangles=True):
        pts.append(P)
        tri.append(rows + offset)
        labels.append(np.full(len(rows), len(names), np.int32))
        names.append(ob.name)
        desc = next((r for r in options.get("classes", []) if match(ob, r["match"])), {})
        role = desc.get("role", ob.get("role", "body"))
        default = {
            "windshield": "glass",
            "sideglass": "glass",
            "backlight": "glass",
            "front_arch": "plastic",
            "rear_arch": "plastic",
            "interior": "graphite",
            "headlight": "lamp",
            "taillight": "red",
            "wheel": "rubber",
        }.get(role, "paint")
        materials.append(desc.get("material", ob.get("surface", default)))
        roles.append(role)
        owners.append(desc.get("owner", ob.get("owner", "body")))
        offset += len(P)
    if not names:
        raise ValueError("The selection contains no render-enabled mesh in the active view layer")
    np.savez(
        path,
        points=np.vstack(pts),
        tri=np.vstack(tri),
        part=np.concatenate(labels),
        names=np.array(names),
        roles=np.array(roles),
        owners=np.array(owners),
        materials=np.array(materials),
    )
    print("MEASURE", len(names), offset)


def unsupported(ob, linear, n, field):
    mesh = ob.data
    keys = mesh.shape_keys
    if any(x.library or x.override_library or not x.is_editable for x in (ob, mesh, keys) if x):
        return "linked, overridden or read-only data"
    if mesh.users != 1:
        return "shared mesh data"
    if ob.mode != "OBJECT" or ob.show_only_shape_key:
        return "object mode with unpinned shape keys required"
    if any(x.animation_data for x in (ob, mesh, keys) if x):
        return "animation or drivers on object, mesh or shape keys"
    if keys and not keys.use_relative:
        return "absolute shape keys"
    if not np.isfinite(linear).all() or np.linalg.cond(linear) >= 1e6:
        return "singular or ill-conditioned world transform"
    if ob.modifiers:
        if len(ob.modifiers) != 1 or ob.modifiers[0].type != "MIRROR":
            return "modifier stack: " + ", ".join(m.type for m in ob.modifiers)
        mod = ob.modifiers[0]
        if not (
            mod.show_viewport
            and mod.show_render
            and tuple(mod.use_axis) == (False, True, False)
            and not any(mod.use_bisect_axis)
            and mod.mirror_object is None
        ):
            return "MIRROR requires one enabled local Y plane without bisect or a separate mirror object"
        world = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world
        if abs(world[1][3]) * unit_mm() > 1e-5 or not np.allclose(
            linear @ np.diag([1, -1, 1]), np.diag([1, -1, 1]) @ linear, atol=1e-8
        ):
            return "MIRROR plane must coincide with the vehicle centre at world Y=0"
        if any(not m["mirror"] and m["applied_mm"] for m in field["controls"]):
            return "MIRROR requires symmetric moves"
    elif len(mesh.vertices) != n:
        return "evaluated vertex count differs from cage"


def mirrored_delta(ob, linear, field):
    """Move the original half of the cage, without relying on post-merge vertex order."""
    if ob.data.shape_keys:
        selected = ob.active_shape_key_index
        probe = ob.shape_key_add(name="Temporary cage mix", from_mix=True)
        try:
            raw = coordinates(probe.data)
        finally:
            ob.shape_key_remove(probe)
            ob.active_shape_key_index = selected
    else:
        raw = coordinates(ob.data.vertices)
    world = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world
    p = (raw @ linear.T + np.asarray(world.translation, float)) * unit_mm()
    return apply(p, field) - p


def propose(job, dest):
    check(bpy.app.background and bpy.data.filepath, "Use background Blender with a saved source")
    check(not dest.exists() and not dest.is_symlink(), "Expected a fresh proposal path")
    locked = set(job["locked"])
    field = job["field"]
    used = {k.name for keys in bpy.data.shape_keys for k in keys.key_blocks}
    key_name = "Shape proposal"
    serial = 1
    while key_name in used:
        serial += 1
        key_name = f"Shape proposal {serial}"
    edited, skipped, counts = [], [], {}
    digest = sha256()
    for ob, points, linear, _ in meshes(job["selection"]):
        counts[ob.name] = len(points)
        digest.update(points)
        if ob.name in locked:
            continue
        delta = apply(points, field) - points
        if not delta.any():
            continue
        check(
            np.linalg.norm(delta, axis=1).max() <= field["max_motion_mm"] + 1e-6,
            "Motion outside the fitted bound on " + ob.name,
        )
        reason = unsupported(ob, linear, len(points), field)
        if reason:
            skipped.append(dict(name=ob.name, reason=reason))
            continue
        if ob.modifiers:
            delta = mirrored_delta(ob, linear, field)
            if np.linalg.norm(delta, axis=1).max() > field["max_motion_mm"] + 1e-6:
                skipped.append(dict(name=ob.name, reason="MIRROR cage exceeds the motion bound"))
                continue
        # A new relative key adds just the requested displacement to the current mix.
        # Inverting only the linear part also handles parent shear and reflected scale.
        keys = ob.data.shape_keys
        basis = keys.reference_key if keys else ob.shape_key_add(name="Basis", from_mix=False)
        local = delta @ np.linalg.inv(linear).T / unit_mm()
        target = (coordinates(basis.data) + local).astype(np.float32)
        check(np.isfinite(target).all(), "Nonfinite local coordinates on " + ob.name)
        key = ob.shape_key_add(name=key_name, from_mix=False)
        key.relative_key = basis
        key.data.foreach_set("co", target.ravel())
        key.slider_min, key.slider_max = 0.0, 1.0
        # Keep the original mix throughout the scan, even for dependent objects.
        key.value = 0.0
        edited.append(ob.name)
    check(
        list(counts) == job["names"] and digest.hexdigest() == job["digest"],
        "The selected meshes changed since capture. Recapture before fitting.",
    )
    if edited and not skipped:
        for name in edited:
            mesh = bpy.context.view_layer.objects[name].data
            mesh.shape_keys.key_blocks[key_name].value = 1.0
            mesh.update()
        bpy.context.view_layer.update()
        bpy.context.preferences.filepaths.save_version = 0
        saved = bpy.ops.wm.save_as_mainfile(filepath=str(dest), copy=True, compress=True, relative_remap=True)
        check("FINISHED" in saved, "Could not save the proposal")
    write(job["result"], dict(edited=edited, skipped=skipped, key=key_name, counts=counts))


def verify(job, path):
    """Stream evaluated points once, then prove that disabling the new keys restores the capture."""
    check(bpy.app.background and bpy.data.filepath, "Reopen the proposal in background Blender")
    keys = []
    for name in job["edited"]:
        blocks = bpy.context.view_layer.objects[name].data.shape_keys
        key = blocks.key_blocks.get(job["key"]) if blocks else None
        check(
            key
            and blocks.use_relative
            and key.relative_key == blocks.reference_key
            and key.value == 1
            and not key.mute,
            "Missing or inactive proposal on " + name,
        )
        keys.append(key)
    counts = job["counts"]
    with path.open("xb") as dst:
        for name, (ob, points, _, _) in zip(counts, meshes(job["selection"]), strict=True):
            check(name == ob.name and counts[name] == len(points), "Proposal selection changed")
            points.tofile(dst)
    for key in keys:
        key.value = 0.0
    bpy.context.view_layer.update()
    digest = sha256()
    for name, (ob, points, _, _) in zip(counts, meshes(job["selection"]), strict=True):
        check(name == ob.name and counts[name] == len(points), "Restored selection changed")
        digest.update(points)
    write(job["result"], dict(restored=digest.hexdigest() == job["digest"]))


def _grid_uv(me, cells):
    """Parameterise only exact car_tools.grid connectivity, including reversed and closed strips."""
    n = len(me.vertices)
    cols = abs(int(cells[0, 3] - cells[0, 0]))
    if cols < 2 or n % cols:
        return
    rows = n // cols
    closed = len(cells) == (rows - 1) * cols
    spans = cols if closed else cols - 1
    if cols < 2 + closed or len(cells) != (rows - 1) * spans:
        return
    r, c = np.divmod(np.arange(len(cells), dtype=np.int32), spans)
    a, b = r * cols + c, r * cols + (c + 1) % cols
    ordered = np.stack([a, b, b + cols, a + cols], axis=1)
    reverse = cells[0, 0] != 0
    if not np.array_equal(cells, ordered[:, ::-1] if reverse else ordered):
        return
    # Per-loop UVs give a closed strip distinct U=0 and U=1 at the same seam.
    uv = np.empty((*cells.shape, 2), np.float32)
    uv[:, :, 0] = (c[:, None] + [0, 1, 1, 0]) / spans
    uv[:, :, 1] = (r[:, None] + [0, 0, 1, 1]) / (rows - 1)
    layer = me.uv_layers.new(name="Grid", do_init=False)
    layer.uv.foreach_set("vector", (uv[:, ::-1] if reverse else uv).ravel())


def _guide(spec, studio):
    from mathutils import Matrix

    data = bpy.data.cameras.new("Guide " + spec["name"])
    data.sensor_fit = "HORIZONTAL"
    data.clip_start, data.clip_end = 0.001, 1000
    w, h = spec["size"]
    u, v = spec["principal"]
    aspect = spec.get("aspect", 1.0)
    if "scale" in spec:
        data.type = "ORTHO"
        data.ortho_scale = spec["scale"]
    else:
        data.sensor_width = 36
        data.lens = spec["lens"]
        check(np.isclose(data.lens, spec["lens"]), spec["name"] + ": lens outside Blender range")
    data.shift_x, data.shift_y = (0.5 * w - u) / w, (v - 0.5 * h) * aspect / w
    ob = bpy.data.objects.new(data.name, data)
    studio.objects.link(ob)
    ob.matrix_world = Matrix(spec["matrix"])
    ob.lock_location = ob.lock_rotation = ob.lock_scale = (True, True, True)
    ob["guide"] = spec["name"]
    ob["reference_size_px"] = [w, h]
    ob["reference_pixel_aspect"] = [max(1, 1 / aspect), max(1, aspect)]


def _study_cage(ob, cells, points, mirror, *, uv="grid"):
    me = ob.data
    check(not me.validate(), ob.name + ": Blender would repair the submitted mesh")
    indices = np.empty(cells.size, np.int32)
    me.loops.foreach_get("vertex_index", indices)
    check(len(me.vertices) == len(points) and len(me.polygons) == len(cells)
          and np.array_equal(indices, cells.ravel()), ob.name + ": changed cage topology")
    if uv == "charts":
        from study_uv import add_charts

        add_charts(ob)
    else:
        check(uv == "grid", "Unknown Study UV mode")
        _grid_uv(me, cells)
    if mirror:
        y = np.abs(points[:, 1])
        check(not (y[cells] == 0).all(axis=1).any(), ob.name + ": face lies on the mirror plane")
        mod = ob.modifiers.new("Opposite side", "MIRROR")
        mod.use_axis = (False, True, False)
        mod.use_clip = mod.use_mirror_merge = True
        # Merge matching Y=0 vertices only, never nearby design lines.
        mod.merge_threshold = min(1e-5, float(y[y > 0].min()) * 0.5)
        return ob, 2 * len(points) - np.count_nonzero(y == 0), 2 * len(cells)


def create(path, dest, *, study=False):
    from mathutils import Vector

    if study:
        check(bpy.app.background and not bpy.data.filepath, "Start from a fresh background process")
        check(dest.suffix.lower() == ".blend" and not dest.exists() and not dest.is_symlink(),
              "Expected a fresh .blend destination")
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["study"])) if study else {}
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.unit_settings.system = "METRIC"
    s.unit_settings.length_unit = "MILLIMETERS"
    s.name = "Vehicle design / editable forms"
    s.world = bpy.data.worlds.new("Studio")
    s.world.color = (0.12, 0.14, 0.16)
    mats = {}
    colours = {
        "paint": (0.6, 0.64, 0.63, 1),
        "rim": (0.24, 0.27, 0.29, 1),
        "rubber": (0.012, 0.014, 0.015, 1),
        "glass": (0.019, 0.041, 0.049, 1),
        "plastic": (0.063, 0.07, 0.076, 1),
        "lamp": (0.13, 0.15, 0.14, 1),
        "chrome": (0.62, 0.69, 0.71, 1),
        "graphite": (0.021, 0.022, 0.023, 1),
        "red": (0.21, 0.006, 0.003, 1),
    }
    names = dict.fromkeys(p["material"] for p in meta["parts"]) if study else colours
    for n in names:
        overrides = meta.get("palette", {}).get(n, {})
        rgba = colours.get(n, colours["paint"])
        if "rgb" in overrides:
            rgba = (*overrides["rgb"], 1)
        m = bpy.data.materials.new(n)
        m.diffuse_color = rgba
        m.use_nodes = True
        p = m.node_tree.nodes.get("Principled BSDF")
        p.inputs["Base Color"].default_value = rgba
        p.inputs["Metallic"].default_value = (
            0.86 if n in ("rim", "chrome") else 0.36 if n in ("glass", "paint") else 0.04
        )
        p.inputs["Roughness"].default_value = (
            0.16 if n in ("lamp", "glass", "red", "chrome") else 0.34 if n == "paint" else 0.58
        )
        p.inputs["Coat Weight"].default_value = 0.38 if n in ("glass", "lamp", "paint") else 0.07
        if study:
            for key in ("Metallic", "Roughness"):
                socket = p.inputs[key]
                socket.default_value = overrides.get(key.lower(), socket.default_value)
                setattr(m, key.lower(), socket.default_value)
            p.inputs["Emission Color"].default_value = rgba
            p.inputs["Emission Strength"].default_value = overrides.get("emission", 0)
        mats[n] = m
    groups = {}

    def group(name):
        if name not in groups:
            groups[name] = bpy.data.collections.new(name)
            s.collection.children.link(groups[name])
        return groups[name]

    mirrors = []
    if study:
        P = np.asarray(meta["bounds"])
        names = [p["name"] for p in meta["parts"]]
    else:
        P, Q, sel = z["points"], z["quads"], z["quad_part"]
        roles, owners, materials, smooth = z["roles"], z["owners"], z["materials"], z["smooth"]
        names = z["names"].tolist()
    for i, name in enumerate(names):
        if study:
            part = meta["parts"][i]
            points, cells = z[f"p{i}"] * 0.001, z[f"q{i}"]
            owner, role, surface, shade = (part[k] for k in ("owner", "role", "material", "smooth"))
        else:
            f = Q[sel == i]
            ids, cells = np.unique(f.ravel(), return_inverse=True)
            points, cells = P[ids] * 0.001, cells.reshape(-1, 4)
            owner, role, surface, shade = str(owners[i]), str(roles[i]), str(materials[i]), smooth[i]
        me = bpy.data.meshes.new(name)
        me.from_pydata(points.tolist(), [], cells.tolist())
        me.update()
        me.materials.append(mats[surface] if surface in mats else mats["paint"])
        me.polygons.foreach_set("use_smooth", np.full(len(cells), shade, bool))
        ob = bpy.data.objects.new(name, me)
        group(owner).objects.link(ob)
        ob["owner"], ob["surface"], ob["role"] = owner, surface, role
        if study:
            check(ob.name == name and group(owner).name == owner and mats[surface].name == surface,
                  name + ": Blender changed a label")
            expected = _study_cage(ob, cells, points, part["mirror"], uv=meta.get("uv", "grid"))
            if expected:
                mirrors.append(expected)
    if "recipe" in meta:
        from panel_dials import install

        install(meta["recipe"], {label: {name: z[key] for name, key in motions.items()}
                                 for label, motions in meta["motion"].items()})
    z.close()
    if study and "Studio" in groups:
        studio = bpy.data.collections.new("Studio")
        s.collection.children.link(studio)
    else:
        studio = group("Studio")
    centre = Vector((0, 0, float(P[:, 2].max()) / 2000))
    size = max(3, float(np.ptp(P[:, 0])) * 0.001)

    def point(name, data, pos):
        o = bpy.data.objects.new(name, data)
        o.location = Vector(pos)
        o.rotation_euler = (centre - o.location).to_track_quat("-Z", "Y").to_euler()
        studio.objects.link(o)
        return o

    c = point("Proportions", bpy.data.cameras.new("Proportions"), (-1.73 * size, -1.98 * size, 0.66 * size))
    c.data.lens = 72
    s.camera = c
    for j, pos in enumerate([(-3, -4, 6), (1, 4, 4), (-4, 3, 3), (3, -3, 2)]):
        a = bpy.data.lights.new("Long box", "AREA")
        a.shape = "RECTANGLE"
        a.energy = [450, 520, 300, 200][j]
        a.size = 5
        a.size_y = [2.0, 0.75, 1.0, 0.36][j]
        point("Box", a, pos)
    s.render.engine = "CYCLES"
    s.cycles.samples = 16
    s.cycles.use_denoising = True
    s.render.resolution_x = 1600
    s.render.resolution_y = 960
    s.render.resolution_percentage = 100
    for spec in meta.get("guides", []):
        _guide(spec, studio)
    bpy.context.view_layer.update()
    for ob, nv, nf in mirrors:
        me = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        check(len(me.vertices) == nv and len(me.polygons) == nf and len(me.loops) == nf * 4,
              ob.name + ": unexpected Mirror weld or face count")
    for o in studio.objects:
        o.hide_set(True)
    for screen in bpy.data.screens:
        for a in screen.areas:
            if a.type == "VIEW_3D":
                sp = a.spaces.active
                sp.overlay.show_overlays = False
                sp.region_3d.view_location = centre
                sp.region_3d.view_distance = 1.5 * size
                sp.region_3d.view_rotation = c.rotation_euler.to_quaternion()
                sp.shading.type = "SOLID"
                sp.shading.color_type = "MATERIAL"
    bpy.context.preferences.filepaths.save_version = 0
    saved = bpy.ops.wm.save_as_mainfile(filepath=str(dest.resolve()), compress=True)
    check("FINISHED" in saved, "Could not save the scene")


if __name__ == "__main__":
    op, source, path = sys.argv[sys.argv.index("--") + 1 :]
    if op == "capture":
        capture(load(source), path)
    elif op == "propose":
        propose(load(source), Path(path))
    elif op == "verify":
        verify(load(source), Path(path))
    elif op == "build":
        create(Path(source), Path(path))
    elif op == "study":
        create(Path(source), Path(path), study=True)
    else:
        raise ValueError("Unknown shape operation")
