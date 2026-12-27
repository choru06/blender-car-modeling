"""Reload a saved asset and each exchange file in a disposable background Blender."""

from pathlib import Path
import json
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import contact  # noqa: E402

root = Path(sys.argv[sys.argv.index("--") + 1])
read = lambda name: json.loads((root / name).read_text(encoding="utf8"))
made, request = read("made.json"), read("ask.json")
files, issues = [], []
reference = {}


def inspect():
    bpy.context.view_layer.update()
    meshes, pivots, broken, flat, empty_uv = [], {}, [], [], []
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    triangles = 0
    for ob in bpy.context.view_layer.objects:
        if ob.type == "EMPTY":
            pivots[ob.name] = (np.array(ob.matrix_world.translation) * 1000).round(3).tolist()
        if ob.type != "MESH":
            continue
        me = ob.data
        if not me.vertices or not me.polygons:
            broken.append(ob.name)
            continue
        meshes.append(ob.name)
        xyz = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", xyz)
        world = np.asarray(ob.matrix_world)
        P = xyz.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]
        if not np.isfinite(P).all():
            broken.append(ob.name)
            continue
        low, high = np.minimum(low, P.min(0)), np.maximum(high, P.max(0))
        me.calc_loop_triangles()
        count = len(me.loop_triangles)
        triangles += count
        if not request["unwrap"]:
            continue
        layer = me.uv_layers.active
        if layer is None:
            empty_uv.append(ob.name)
            continue
        uv = np.empty(2 * len(me.loops), np.float32)
        layer.data.foreach_get("uv", uv)
        if not np.isfinite(uv).all():
            empty_uv.append(ob.name)
            continue
        corners = np.empty(count * 3, np.int32)
        me.loop_triangles.foreach_get("loops", corners)
        t = uv.reshape(-1, 2)[corners.reshape(-1, 3)]
        a, b = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        collapsed = int(np.sum(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) <= 1e-12))
        if collapsed:
            flat.append(dict(object=ob.name, triangles=collapsed))
    if not meshes or not np.isfinite(low).all():
        raise ValueError("No finite mesh after import")
    return dict(
        meshes=len(meshes),
        triangles=triangles,
        bounds_mm=(np.array([low, high]) * 1000).round(3).tolist(),
        pivots=pivots,
        invalid=broken,
        missing_uv=empty_uv,
        collapsed_uv=flat,
    )


def verify(label, level, stats, native=False):
    problems = []

    def fail(code, action, severity="FAIL"):
        msg = dict(code=code, where=label, action=action, severity=severity)
        issues.append(msg)
        problems.append(code)

    if stats["invalid"] or stats["missing_uv"]:
        fail(
            "INVALID_ASSET_DATA", "Check the empty meshes, non-finite positions and UV maps in roundtrip.json."
        )
    # Compare the actual saved and imported hinge groups. Keep a testable angle
    # from the native source even if the exchange format discarded its extras.
    objs = bpy.context.view_layer.objects
    def axis(ob):
        z = np.asarray(ob.matrix_world, float)[:3, 2]
        return (z / max(np.linalg.norm(z), 1.e-10)).round(6).tolist()

    stats["hinges"] = {o.name: dict(axis=axis(o), angle=float(o["opens_deg"])) for o in objs
                       if o.type == "EMPTY" and "opens_deg" in o}
    expected = stats["hinges"] if native else reference[level]["hinges"]
    if expected:
        geo = [(o.name, o.parent.name if o.parent else "", contact.geometry(o)) for o in objs if o.type == "MESH"]
        stats["motion"] = {}
        for key, spec in expected.items():
            node = objs.get(key)
            if node is None:
                fail("HINGE_MISSING", "Rebuild the group " + key)
                continue
            if np.linalg.norm(np.asarray(axis(node)) - spec["axis"]) > 1.e-4:
                fail("HINGE_AXIS_CHANGED", "Inspect local Z on " + key)
            if label.lower().endswith(".glb") and abs(float(node.get("opens_deg", -1000)) - spec["angle"]) > .001:
                fail("HINGE_ANGLE_LOST", "Inspect glTF extras on " + key)
            samples = contact.sweep(node, geo, spec["angle"])
            stats["motion"][key] = samples
            if not samples:
                fail("HINGE_UNTESTED", "Check parenting of " + key)
            elif any(row["pairs"] for row in samples if row["deg"] > 0):
                worst = max((row for row in samples if row["deg"] > 0), key=lambda row: row["pairs"])
                fail("OPEN_INTERSECTION", f'{key} crosses other parts at {worst["deg"]} degrees. Inspect motion in roundtrip.json.')
            elif samples[0]["pairs"]:
                fail("CLOSED_INTERSECTION", "Check the closed contacts of " + key, "REVIEW")
    if stats["collapsed_uv"]:
        fail("UV_COLLAPSED", "Inspect zero-area UV triangles before texturing.", "REVIEW")
    if stats["triangles"] != made["densities"][level]["triangles"]:
        fail("TRIANGLE_COUNT_CHANGED", "Inspect triangulation and missing pieces.")
    suffix = "" if level == "LOD0" else "_" + level
    for key, point in made["pivots"].items():
        actual = stats["pivots"].get(key + suffix)
        if actual is None or np.linalg.norm(np.asarray(point) - actual) > 0.25:
            fail("PIVOT_CHANGED", "Check the origin of " + key)
        if key.endswith(("_left", "_right")) and actual is not None:
            if actual[1] * (1 if key.endswith("_right") else -1) <= 0:
                fail("SIDE_MISMATCH", "Check the side of " + key)
    if native:
        reference[level] = stats
    else:
        shift = np.abs(np.asarray(reference[level]["bounds_mm"]) - stats["bounds_mm"])
        stats["max_bound_change_mm"] = round(float(shift.max()), 3)
        if shift.max() > 0.25:
            fail("BOUNDS_CHANGED", "Check scale, orientation and visibility against the Blender source.")
        if stats["meshes"] != reference[level]["meshes"]:
            fail("MESH_COUNT_CHANGED", "Check merged or missing objects.", "REVIEW")
    files.append(dict(file=label, level=level, passed=not problems, codes=problems, **stats))


# This is a fresh process. Only the files just exported by asset are opened.
native_file = request["name"] + ".blend"
bpy.ops.wm.open_mainfile(filepath=str(root / native_file), load_ui=False, use_scripts=False)
for level in made["densities"]:
    name = request["name"] + "_" + level
    for child in bpy.context.view_layer.layer_collection.children:
        child.exclude = child.name != name
    verify(native_file, level, inspect(), native=True)
for name in made["files"]:
    if name == native_file:
        continue
    path = root / name
    level = path.stem.rsplit("_", 1)[1]
    try:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        if path.suffix == ".glb":
            status = bpy.ops.import_scene.gltf(filepath=str(path))
        elif path.suffix == ".fbx":
            op = bpy.ops.wm.fbx_import if "fbx_import" in dir(bpy.ops.wm) else bpy.ops.import_scene.fbx
            status = op(filepath=str(path))
        elif path.suffix == ".usdc":
            status = bpy.ops.wm.usd_import(filepath=str(path))
        else:
            raise ValueError("Unknown export")
        if "FINISHED" not in status:
            raise ValueError(str(status))
        verify(name, level, inspect())
    except Exception as e:
        issues.append(dict(code="REIMPORT_FAILED", where=name, severity="FAIL", action=str(e)[:300]))
        files.append(dict(file=name, level=level, passed=False, codes=["REIMPORT_FAILED"]))
with (root / "roundtrip.json").open("x", encoding="utf8") as f:
    json.dump(dict(files=files, issues=issues), f, indent=2, allow_nan=False)
