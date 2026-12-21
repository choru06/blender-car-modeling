"""Build an explicitly unapproved line-only scene. No skin or cuts."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bpy
import numpy as np
from quality import check, read, write, flag
from rails import bezier, add_cameras, preview, strip
from hierarchy import Vehicle, named_collection
from spatial_checks import physical_side


def plate_cameras(scene, records):
    from mathutils import Matrix

    for name, row in records.items():
        w, h = row["size"]
        P = np.array(row["P"])
        ppm = np.linalg.norm(P[0, :3])
        right, up = P[0, :3] / ppm, -P[1, :3] / ppm
        back = np.cross(right, up)
        matrix = np.eye(4)
        matrix[:3, :3] = np.column_stack([right, up, back])
        matrix[:3, 3] = back * 12.0
        cam = bpy.data.cameras.new("Plate " + name)
        cam.type = "ORTHO"
        cam.sensor_fit = "HORIZONTAL"
        cam.ortho_scale = w / ppm
        cam.shift_x = (w * 0.5 - P[0, 3]) / w
        cam.shift_y = (P[1, 3] - h * 0.5) / w
        obj = bpy.data.objects.new(cam.name, cam)
        scene.collection.objects.link(obj)
        obj.matrix_world = Matrix(matrix)
        obj["image_width"], obj["image_height"] = w, h


def build(inp, dest):
    check(
        bpy.app.background and not bpy.data.filepath and not dest.exists(),
        "Use an empty background scene",
    )
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rig = Vehicle("Line draft")
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1
    rig.root["review_state"] = "DRAFT. Not approved for skinning."
    mats = {}
    colors = {
        "shut": (0.1, 0.75, 0.48),
        "assembly": (0.95, 0.5, 0.13),
        "opening": (0.91, 0.23, 0.16),
        "hard_edge": (0.89, 0.77, 0.09),
        "soft_roll": (0.6, 0.4, 0.87),
        "section": (0.06, 0.52, 0.93),
        "glass": (0.05, 0.68, 0.91),
    }
    points = []
    groups = {}
    exterior = any(row["role"] != "section" for row in inp["curves"])
    for item in inp["curves"]:
        prop = item["role"]
        if prop not in mats:
            m = bpy.data.materials.new("Draft | " + prop)
            m.diffuse_color = (*colors.get(prop, (0.85, 0.26, 0.47)), 1)
            mats[prop] = m
        p = np.asarray(item["cage_mm"]) * 0.001
        side = physical_side(item["cage_mm"])
        label = (
            "Sections"
            if prop == "section"
            else {"negative": "Y- near", "positive": "Y+ opposite"}.get(side, "Transverse")
            if item.get("side") == "paired"
            else "Body and unique"
        )
        group = groups.setdefault(label, named_collection(rig.bucket("guides"), "Lines | " + label))
        ob = bezier(item["name"], p, item["closed"], mats[prop], group)
        ob["spatial_side"] = side
        ob.parent = rig.root
        ob.data.bevel_depth = 0.0012
        ob["role"] = "candidate"
        ob["feature_type"] = prop
        ob["approval"] = "DRAFT"
        ob["evidence"] = item["confidence"]
        # Carried into later checks, so a finished draft never has to be mapped again.
        ob["family"] = item["family"]
        ob["instance"] = item["instance"]
        ob["side_intent"] = item["side"]
        points.extend(p)
    has_curves = bool(points)
    for label, record in inp.get("landmarks", {}).items():
        p = np.array(record["xyz_mm"]) * 0.001
        points.append(p)
        mark = bpy.data.objects.new("Point " + label, None)
        rig.bucket("controls").objects.link(mark)
        mark.empty_display_type = "SPHERE"
        mark.empty_display_size = 0.008
        mark.location = p
        mark.parent = rig.root
        mark["approval"] = "DRAFT"
        mark.hide_render = True
    check(points, "No reconstructible spatial guide")
    add_cameras(scene, inp)
    plate_cameras(scene, inp.get("orthographic", {}))
    preview(scene, np.array(points))
    if not has_curves:
        for area in bpy.context.screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.overlay.show_overlays = True
                area.spaces.active.overlay.show_extras = True
    rig.assign([obj for obj in scene.objects if obj.type == "CAMERA"], "cameras")
    if groups:
        bpy.context.view_layer.update()
        initial = bpy.context.view_layer
        both = all(n in groups for n in ("Y- near", "Y+ opposite"))
        initial.name = "01 Y- near" if both else "01 Main"

        def configure(layer, excluded):
            tree = layer.layer_collection.children[rig.col.name].children[rig.bucket("guides").name]
            for label, c in groups.items():
                tree.children[c.name].exclude = label in excluded
            # Use collection exclusion for both the viewport and F12. Only the
            # first layer renders by default. Other layers are explicitly selected.
            layer.use = layer == initial
            if layer != initial:
                for obj in list(layer.objects):
                    if obj.type == "CAMERA":
                        obj.hide_set(True, view_layer=layer)
            return tree

        sections = {"Sections"} if exterior else set()
        tree = configure(initial, sections | ({"Y+ opposite"} if both else set()))
        if both:
            configure(scene.view_layers.new("02 Y+ opposite"), sections | {"Y- near"})
        if both or ("Sections" in groups and exterior):
            configure(scene.view_layers.new("03 All guides"), set())
        if "Sections" in groups and exterior:
            configure(scene.view_layers.new("04 Sections"), set(groups) - {"Sections"})
        rig.root["review_layers"] = (
            "Choose a View Layer to inspect either side, all lines or sections. Only 01 renders by default."
        )
    bpy.ops.wm.save_as_mainfile(filepath=str(dest), compress=True)
    audit = rig.audit()
    if groups:
        audit["guide_layers"] = {
            k: dict(objects=len(c.objects), hidden=tree.children[c.name].exclude)
            for k, c in groups.items()
        }
        audit["view_layers"] = {
            layer.name: dict(render=layer.use, curves=sum(o.type == "CURVE" for o in layer.objects))
            for layer in scene.view_layers
        }
    write(dest.with_suffix(".json"), audit)


def compare_subdivision(inp, geo):
    """Transient QA only, after the immutable guide file is reopened. Never save again."""
    from qa_native import ordered_boundary, check_cam

    issues = geo["issues"]
    check_cam(inp.get("cameras", {}), issues)
    for name, rec in inp.get("orthographic", {}).items():
        ob = bpy.data.objects["Plate " + name]
        w, h = rec["size"]
        pp = w / ob.data.ortho_scale
        inv = np.linalg.inv(np.array(ob.matrix_world))
        mapped = inv[:2] * np.array([pp, -pp])[:, None]
        mapped[:, 3] += [w / 2 - ob.data.shift_x * w, h / 2 + ob.data.shift_y * w]
        if ob.data.type != "ORTHO" or not np.allclose(mapped, np.asarray(rec["P"])[:2], atol=0.001):
            flag(
                issues,
                "ORTHO_NATIVE",
                name,
                "Confirm orthographic scale, axes and shift after reopening.",
            )
    probes = {}
    layer = bpy.data.collections.new("Transient curve checks")
    bpy.context.scene.collection.children.link(layer)
    for row in inp["curves"]:
        key = row["name"]
        if key not in geo["curves"]:
            continue
        try:
            probes[key] = strip(
                "QA " + key, np.asarray(row["cage_mm"], float) * 0.001, row["closed"], layer
            )
        except (ValueError, RuntimeError) as e:
            flag(issues, "DRAFT_SUBD", key, str(e), "REVIEW")
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    rows = {}
    for name, obj in probes.items():
        saved = geo["curves"][name]
        try:
            # snapshot uses 48 samples per segment, level 4 has 16.
            expected = np.asarray(saved["points_mm"])[::3] * 0.001
            path = ordered_boundary(obj, expected, saved["cyclic"], graph)
            check(len(path) == len(expected), "Subdivision sample count mismatch")
            diff = np.linalg.norm(path - expected, axis=1) * 1000
            rows[name] = dict(samples=len(path), peak_mm=max(diff), worst_index=int(np.argmax(diff)))
            if max(diff) > 1.0:
                flag(
                    issues,
                    "DRAFT_SUBD",
                    name,
                    "Compare the evaluated cage and saved Bezier. Check fast turns and uneven handles.",
                    "REVIEW",
                    mm=max(diff),
                )
        except (ValueError, RuntimeError, IndexError) as e:
            flag(issues, "DRAFT_SUBD", name, str(e), "REVIEW")
    return dict(
        curves=rows,
        level=4,
        count=len(rows),
        peak_mm=max((v["peak_mm"] for v in rows.values()), default=None),
    )


if __name__ == "__main__":
    src, dest, *extra = map(Path, sys.argv[sys.argv.index("--") + 1 :])
    build(read(src), dest)
    if extra:
        from line_export import snapshot

        bpy.ops.wm.open_mainfile(filepath=str(dest), load_ui=False, use_scripts=False)
        geo = snapshot()
        geo["subdivision"] = compare_subdivision(read(src), geo)
        write(extra[0], geo)
