"""Run with Blender in an empty background instance. Editable spatial curves + live check strips."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import bpy
from mathutils import Vector, Matrix
from quality import check, read, write, result, valid_name
from curve_math import fit
from qa_native import verify, matrices, rail_points, label
from hierarchy import Vehicle


def bezier(name, c, closed, mat, collection):
    data = bpy.data.curves.new(name, "CURVE")
    data.dimensions = "3D"
    data.resolution_u = 24
    data.bevel_depth = 0.0023
    data.bevel_resolution = 2
    data.use_fill_caps = True
    sp = data.splines.new("BEZIER")
    sp.use_cyclic_u = closed
    sp.bezier_points.add(len(c) - 1)
    for i, p in enumerate(sp.bezier_points):
        a = c[i - 1] if closed or i else 2 * c[0] - c[1]
        b = c[(i + 1) % len(c)] if closed or i < len(c) - 1 else 2 * c[-1] - c[-2]
        mid = (a + 4 * c[i] + b) / 6
        p.co = mid
        p.handle_left_type = p.handle_right_type = "FREE"
        p.handle_left = mid - (b - a) / 6
        p.handle_right = mid + (b - a) / 6
    ob = bpy.data.objects.new(name, data)
    collection.objects.link(ob)
    ob.color = mat.diffuse_color
    data.materials.append(mat)
    return ob


def strip(name, c, closed, col):
    n = len(c)
    tangent = np.roll(c, -1, axis=0) - np.roll(c, 1, axis=0)
    if not closed:
        tangent[0] = c[1] - c[0]
        tangent[-1] = c[-1] - c[-2]
    norm = np.linalg.norm(tangent, axis=1)
    check(np.min(norm) > 1e-8, name + ": collapsed/reversing control tangent")
    axis = np.eye(3)[np.argmin(np.max(abs(tangent / norm[:, None]), axis=0))]
    off = np.cross(tangent, axis)
    check(np.min(np.linalg.norm(off, axis=1)) > 1e-8, name + ": singular ribbon")
    off = 0.004 * off / np.linalg.norm(off, axis=1)[:, None]
    me = bpy.data.meshes.new(name)
    me.from_pydata(
        np.vstack((c, c + off)).tolist(),
        [],
        [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n if closed else n - 1)],
    )
    me.update()
    attr = me.attributes.new("rail_side", "FLOAT", "POINT")
    attr.data.foreach_set("value", np.repeat([0.0, 1.0], n).astype("f"))
    ob = bpy.data.objects.new(name, me)
    col.objects.link(ob)
    mod = ob.modifiers.new("Catmull-Clark check", "SUBSURF")
    mod.levels = 4
    mod.render_levels = 4
    mod.boundary_smooth = "PRESERVE_CORNERS"
    return ob


def add_cameras(scene, spec):
    for name, cam in spec.get("cameras", {}).items():
        valid_name(name)
        d = bpy.data.cameras.new("Camera " + name)
        ob = bpy.data.objects.new(d.name, d)
        scene.collection.objects.link(ob)
        d.sensor_fit = "HORIZONTAL"
        d.sensor_width = 36.0
        w, h = cam["width"], cam["height"]
        u, v = cam.get("principal", [w / 2, h / 2])
        d.lens = 36 * cam["f_px"] / w
        d.shift_x = (w / 2 - u) / w
        d.shift_y = (v - h / 2) / w
        ob.matrix_world = Matrix(cam["matrix_world"])
        ob["image_width"] = w
        ob["image_height"] = h
        ob["use_corrected_pixels"] = True


def preview(scene, points):
    lo, hi = points.min(0), points.max(0)
    center = Vector((lo + hi) / 2)
    size = max((hi - lo)[0], (hi - lo)[1] * 1.84, (hi - lo)[2] * 1.8, 1.0)
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            sp = area.spaces.active
            sp.overlay.show_overlays = False
            sp.shading.color_type = "MATERIAL"
            sp.shading.light = "FLAT"
            sp.region_3d.view_location = center
            sp.region_3d.view_distance = size * 1.45
            sp.region_3d.view_rotation = Vector((-4, -7, 3)).to_track_quat("Z", "Y")
            sp.region_3d.view_perspective = "ORTHO"
    scene.render.engine = "BLENDER_WORKBENCH"
    sh = scene.display.shading
    sh.light = "FLAT"
    sh.color_type = "MATERIAL"
    sh.show_object_outline = False
    scene.world = bpy.data.worlds.new("Paper")
    scene.world.color = (0.93, 0.95, 0.98)
    scene.view_settings.view_transform = "Standard"
    scene.render.resolution_x = 1480
    scene.render.resolution_y = 820
    scene.render.resolution_percentage = 100
    for name, eye in [
        ("Side", (0, -8, 0)),
        ("Opposite", (0, 8, 0)),
        ("Front", (-8, 0, 0)),
        ("Rear", (8, 0, 0)),
        ("Plan", (0, 0, 8)),
        ("Quarter", (-5, -7, 3.5)),
    ]:
        cam = bpy.data.cameras.new(name)
        cam.type = "ORTHO"
        cam.ortho_scale = size * 1.16
        ob = bpy.data.objects.new(name, cam)
        scene.collection.objects.link(ob)
        ob.location = Vector(eye) + center
        ob.rotation_euler = Vector(eye).to_track_quat("Z", "Y").to_euler()
        scene.camera = ob


def build(spec, out, render=True):
    P = matrices(spec)
    scene = bpy.context.scene
    rig = Vehicle(spec.get("root", "Vehicle"))
    palette = {
        "parting": (0.02, 0.085, 0.17),
        "outline": (0.055, 0.19, 0.34),
        "section": (0.025, 0.51, 0.55),
        "glass": (0.09, 0.37, 0.74),
        "lamp": (0.96, 0.32, 0.055),
        "panel": (0.15, 0.44, 0.41),
        "candidate": (0.7, 0.25, 0.63),
    }
    groups = {}
    mats = {}
    guide_col = rig.bucket("guides")
    for k, color in palette.items():
        col = bpy.data.collections.new("Guide | " + k)
        guide_col.children.link(col)
        groups[k] = col
        m = bpy.data.materials.new(k)
        m.diffuse_color = (*color, 1)
        mats[k] = m
    qa = rig.bucket("qa")
    qa["ribbon_check"] = True
    points = []
    names = set()
    batches = {}
    for r in spec["rails"]:
        kind = r["kind"]
        if kind in (
            "wheel",
            "rim",
            "tyre",
            "tire",
            "reflection",
            "hub",
            "spoke",
            "paint",
            "shadow",
        ):
            continue
        check(kind in palette, "Unsupported kind " + kind)
        pts = rail_points(r, P)
        closed = r.get("closed", False)
        c, t = fit(
            pts, r.get("tol_mm", spec["tol_mm"]) / 1000, closed, r.get("max_cv", 16), r.get("directions")
        )
        for sign in [1, -1] if r.get("mirror") else [1]:
            name = label(r, sign)
            check(
                name not in names and len(name.encode("utf-8")) <= 56 and not name.startswith("QA "),
                "Repeated or oversized name " + name,
            )
            names.add(name)
            controls = c * [1, sign, 1]
            bucket = groups[kind]
            if "group" in r:
                tag = valid_name(r["group"])
                pair = (tag, kind)
                if pair not in batches:
                    batches[pair] = bpy.data.collections.new(tag + " | " + kind)
                    bucket.children.link(batches[pair])
                bucket = batches[pair]
            ob = bezier(name, controls, closed, mats[kind], bucket)
            ob["role"] = kind
            ob.parent = rig.root
            line = strip("QA " + name, controls, closed, qa)
            line.parent = rig.root
            line.hide_render = True
            line.modifiers[0].show_expanded = False
            points.extend(pts * [1, sign, 1])
    check(points, "No 3D curves")
    qa.hide_viewport = True
    qa.hide_render = True
    groups["candidate"].hide_viewport = True
    groups["candidate"].hide_render = True
    add_cameras(scene, spec)
    preview(scene, np.asarray(points))
    rig.assign([obj for obj in scene.objects if obj.type == "CAMERA"], "cameras")
    for col in list(groups.values()):
        if not col.objects and not col.children:
            bpy.data.collections.remove(col)
    report = verify(spec)
    report["organization"] = rig.audit()
    report["issues"].extend(report["organization"]["issues"])
    report["status"] = result(report["issues"])
    rows = {}
    for key, m in report["rails"].items():
        obj = scene.objects[key]
        errors = [d for d in report["issues"] if d["where"].split("/")[0] == key]
        post = m["control_error_mm"]["maximum"]
        source = next(
            (r.get("source", "unverified") for r in spec["rails"] if key in [label(r, 1), label(r, -1)]),
            "unverified",
        )
        rows[key] = dict(
            controls=len(obj.data.splines[0].bezier_points),
            actual_subd_mm=post,
            actual_reprojection_px=max([q["maximum"] for q in m["projection"].values()], default=None),
            boundary_vs_bezier_mm=m["subd_difference_mm"]["maximum"],
            status=result(errors),
            passed=not errors,
            source=source,
        )
    write(out.with_suffix(".quality.json"), report)
    write(out.with_suffix(".json"), rows)
    scene["inspection"] = report["status"]
    scene["synthetic"] = spec.get("synthetic", False)
    txt = bpy.data.texts.new("Inspection results")
    txt.write(out.with_suffix(".quality.json").read_text(encoding="utf8"))
    print(
        "3D rails:",
        len(rows),
        "status",
        report["status"],
        "issues",
        len(report["issues"]),
    )
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(out.resolve()))
    if render:
        scene.render.filepath = str(out.with_suffix(".png").resolve())
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1 :]
    check(
        len(args) == 2 or (len(args) == 3 and args[-1] == "--no-render"),
        "controls.json new.blend [--no-render]",
    )
    src, out = map(Path, args[:2])
    if (
        not bpy.app.background
        or bpy.data.filepath
        or out.suffix != ".blend"
        or any(out.with_suffix(ext).exists() for ext in (".blend", ".json", ".quality.json", ".png"))
    ):
        raise ValueError("Use fresh background Blender and fresh output stem")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    build(read(src), out, len(args) == 2)
