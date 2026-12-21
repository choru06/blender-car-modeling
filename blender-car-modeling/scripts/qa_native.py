"""Read actual world-space Bezier handles and ordered level-4 subdivision boundaries."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import bpy
from quality import (
    check,
    read,
    write,
    result,
    flag,
    summary,
    project,
    projection,
    intersect,
)
from curve_math import fit, bezier_samples, detect_shape, closest, join_check, interp
from calibration_blender import limits_for_blender


def coords(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    check(
        ev.type == "CURVE" and len(ev.data.splines) == 1 and ev.data.splines[0].type == "BEZIER",
        "Expected a single editable 3D Bezier",
    )
    sp = ev.data.splines[0]
    vals = tuple(
        np.array([tuple(ev.matrix_world @ getattr(p, attr)) for p in sp.bezier_points], float)
        for attr in ("co", "handle_left", "handle_right")
    )
    return vals, sp.use_cyclic_u


def ordered_boundary(obj, reference, closed, dg):
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        at = me.attributes.get("rail_side")
        check(at is not None, "Missing rail_side, do not apply the ribbon modifier.")
        vert = {
            v.index: np.array(ev.matrix_world @ v.co)
            for v in me.vertices
            if at.data[v.index].value < 1e-5
        }
        near = {i: [] for i in vert}
        for edge in me.edges:
            i, j = edge.vertices
            if i in near and j in near:
                near[i].append(j)
                near[j].append(i)
        ends = [i for i, j in near.items() if len(j) == 1]
        check(
            vert and all(1 <= len(n) <= 2 for n in near.values()) and len(ends) == (0 if closed else 2),
            "Boundary topology changed or disconnected",
        )
        root = min(
            vert if closed else ends,
            key=lambda i: np.linalg.norm(vert[i] - reference[0]),
        )
        path = [root]
        nxt = min(near[root], key=lambda i: np.linalg.norm(vert[i] - reference[1]))
        while len(path) < len(vert):
            last = path[-1]
            path.append(nxt)
            options = [j for j in near[nxt] if j != last]
            if not options:
                break
            nxt = options[0]
        check(len(set(path)) == len(vert), "Multiple boundary components")
        if closed:
            path.append(root)
        return np.stack([vert[i] for i in path])
    finally:
        ev.to_mesh_clear()


def matrices(spec):
    P = {k: np.asarray(v, float) for k, v in spec.get("views", {}).items()}
    for k, v in spec.get("cameras", {}).items():
        check(v.get("passed", False), "Unverified camera " + k)
        P[k] = projection(v)
    P.update({k + "~": p @ np.diag([1, -1, 1, 1]) for k, p in list(P.items())})
    return P


def rail_points(rail, P):
    pts = []
    for m in rail["marks"]:
        pts.append(m["xyz"] if "xyz" in m else intersect(P, m)[0])
    return np.asarray(pts, float)


def label(rail, sign):
    if not rail.get("mirror"):
        return rail["id"]
    if "physical_y" in rail:
        return rail["id"] + (".Yp" if rail["physical_y"] * sign > 0 else ".Yn")
    return rail["id"] + (".L" if sign == 1 else ".R")


def check_cam(cams, issues):
    for name, cam in cams.items():
        obj = bpy.data.objects.get("Camera " + name)
        if not obj or obj.type != "CAMERA":
            flag(issues, "CAMERA_MISSING", name, "Restore the calibrated camera.")
            continue
        data = obj.data
        u, v = cam.get("principal", [cam["width"] / 2, cam["height"] / 2])
        residual = [
            data.lens / data.sensor_width * cam["width"] - cam["f_px"],
            cam["width"] / 2 - data.shift_x * cam["width"] - u,
            cam["height"] / 2 + data.shift_y * cam["width"] - v,
        ]
        if (
            data.type != "PERSP"
            or data.sensor_fit != "HORIZONTAL"
            or max(abs(np.array(residual))) > 0.15
            or not np.allclose(
                np.array(obj.matrix_world),
                cam["matrix_world"],
                atol=2.0e-5,
                rtol=1.0e-6,
            )
        ):
            flag(
                issues,
                "CAMERA_CHANGED",
                name,
                "Restore the registered pose, focal length and principal point.",
            )


def verify(spec):
    P = matrices(spec)
    cfg = limits_for_blender(spec)
    issues = []
    metrics = {}
    paths = {}
    joints = []
    pairs = []
    scene = bpy.context.scene
    if abs(scene.unit_settings.scale_length - 1) > 1e-6:
        flag(issues, "UNIT_CHANGE", "scene", "Expected meters and scale_length 1.")
    if scene.render.pixel_aspect_x != scene.render.pixel_aspect_y:
        flag(issues, "PIXEL_ASPECT", "scene", "Use square pixels.")
    check_cam(spec.get("cameras", {}), issues)
    collection = bpy.data.collections.get("QA - SubD ribbon cages")
    if collection is None:
        collection = next((c for c in bpy.data.collections if c.get("ribbon_check")), None)
    saved = None
    if collection:
        saved = collection.hide_viewport
        collection.hide_viewport = False
    try:
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        for r in spec["rails"]:
            if r["kind"] in (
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
            name = r["id"]
            mirror = r.get("mirror", False)
            closed = r.get("closed", False)
            targets = rail_points(r, P)
            tol = r.get("tol_mm", spec["tol_mm"])
            cage, t = fit(targets, tol / 1000, closed, r.get("max_cv", 16), r.get("directions"))
            for sign in [1, -1] if mirror else [1]:
                flip = np.array([1, sign, 1])
                key = label(r, sign)
                ob = scene.objects.get(key)
                qa = scene.objects.get("QA " + key)
                if not ob or not qa:
                    flag(
                        issues,
                        "RAIL_MISSING",
                        key,
                        "Restore both the Bezier rail and its live QA strip.",
                    )
                    continue
                try:
                    (co, left, right), cycle = coords(ob)
                    check(
                        cycle == closed and len(co) == len(cage),
                        "Count or cyclic state changed. Refit after editing topology.",
                    )
                    check(
                        not ob.modifiers and ob.data.dimensions == "3D",
                        "Unsupported Bezier modifier or planar mode",
                    )
                    check(
                        len(qa.modifiers) == 1,
                        "Expect a single live subdivision modifier",
                    )
                    m = qa.modifiers[0]
                    check(
                        m.type == "SUBSURF"
                        and m.levels == 4
                        and m.render_levels == 4
                        and m.show_viewport
                        and m.show_render
                        and m.subdivision_type == "CATMULL_CLARK"
                        and m.boundary_smooth == "PRESERVE_CORNERS",
                        "Re-enable Catmull-Clark L4 with preserved corners",
                    )
                    path = bezier_samples(co, left, right, closed, 32)
                    strip = ordered_boundary(qa, path[::2], closed, dg)
                    check(len(strip) == len(path[::2]), "Wrong subdivision sample count")
                except (ValueError, RuntimeError, IndexError, TypeError) as exc:
                    flag(
                        issues,
                        "RAIL_STRUCTURE",
                        key,
                        "Regenerate the evaluation strip from the intended controls.",
                        reason=str(exc),
                    )
                    continue
                paths[key] = path
                if sign == 1:
                    paths[name] = path
                gap = np.linalg.norm(path[::2] - strip, axis=1) * 1000
                if max(gap) > 1.0:
                    flag(
                        issues,
                        "STALE_CAGE",
                        key,
                        "Bezier controls and SubD no longer agree. Update the design source and regenerate.",
                        mm=summary(gap),
                        xyz_m=path[::2][gap.argmax()],
                    )
                shape = detect_shape(key, path, co, closed, cfg, issues)
                controls = interp(path, t)
                subd = interp(strip, t)
                err = (
                    np.maximum(
                        np.linalg.norm(controls - targets * flip, axis=1),
                        np.linalg.norm(subd - targets * flip, axis=1),
                    )
                    * 1000
                )
                if max(err) > tol:
                    flag(
                        issues,
                        "CONTROL_MOVED",
                        key,
                        "Restore the anchored endpoint or control.",
                        mm=summary(err),
                        xyz_m=controls[err.argmax()],
                    )
                probes = np.array(r.get("probes", []), float).reshape(-1, 3) * flip
                if sign < 0 and r.get("opposite_probes"):
                    probes = np.array(r["opposite_probes"], float).reshape(-1, 3)
                d, foot, _ = closest(path, probes)
                native_d, native_foot, _ = closest(strip, probes)
                rec = dict(
                    shape=shape,
                    control_error_mm=summary(err),
                    subd_difference_mm=summary(gap),
                )
                if len(d):
                    rec["bezier_probe_mm"] = summary(1000 * d)
                    rec["subd_probe_mm"] = summary(1000 * native_d)
                    d = np.maximum(d, native_d)
                    rec["probe_mm"] = summary(1000 * d)
                    if max(d) * 1000 > r.get("max_probe_mm", cfg["max_probe_mm"]):
                        flag(
                            issues,
                            "PROBE_MOVED",
                            key,
                            "Review between controls.",
                            values=rec["probe_mm"],
                            xyz_m=foot[d.argmax()],
                        )
                per = {}
                for seq, native, seq_obs in (
                    (controls, subd, r.get("observations", r["marks"])),
                    (foot, native_foot, r.get("probe_obs", [])),
                ):
                    if seq_obs and len(seq_obs) != len(seq):
                        flag(
                            issues,
                            "OBSERVATION_COUNT",
                            key,
                            "Match each observation list to its ordered anchors or probes.",
                        )
                    for val, sub, obs in zip(seq, native, seq_obs):
                        for oid, xy in obs.items():
                            if oid == "xyz" or (oid.endswith("~") != (sign == -1)):
                                continue
                            camera = oid.removesuffix("~")
                            errors = np.linalg.norm(project(P[camera], [val, sub]) - xy, axis=1)
                            per.setdefault(camera, []).append(float(max(errors)))
                rec["projection"] = {k: summary(v) for k, v in per.items()}
                for camera, e in rec["projection"].items():
                    if e["maximum"] > spec["max_px"] or e["rms"] > cfg["check_px"]:
                        flag(
                            issues,
                            "NATIVE_PROJECTION",
                            key + "/" + camera,
                            "Inspect original image clicks against the edited 3D curve.",
                            values=e,
                        )
                rec["independent_opposite"] = bool(sign < 0 and per and not r.get("fit_both"))
                rec["paired_fit"] = bool(r.get("fit_both"))
                if sign < 0:
                    if not per:
                        flag(
                            issues,
                            "UNOBSERVED_MIRROR",
                            key,
                            "Reflected controls are not new evidence. Check real far-side controls.",
                            "REVIEW",
                        )
                    if name in paths:
                        diff = np.linalg.norm(paths[name] * flip - path, axis=1) * 1000
                        pairs.append(dict(name=name, mm=summary(diff)))
                        if max(diff) > cfg["gap_mm"]:
                            flag(
                                issues,
                                "ASYMMETRY_EDIT",
                                key,
                                "Review mirrored handles. Separate genuinely asymmetric features.",
                                mm=summary(diff),
                                xyz_m=path[diff.argmax()],
                            )
                if not r.get("evidence") or r["kind"] == "candidate" or not per or not len(probes):
                    flag(
                        issues,
                        "NO_INDEPENDENT_REFERENCE",
                        key,
                        "Treat estimated geometry as a provisional guide.",
                        "REVIEW",
                    )
                metrics[key] = rec
        for link in spec.get("registered_mirrors", []):
            a, b = link["a"], link["b"]
            if a not in paths or b not in paths or paths[a].shape != paths[b].shape:
                flag(issues, "MIRROR_SOURCE_MISSING", a, "Restore the paired registered spans.")
                continue
            predicted = paths[a] * [1, -1, 1] + [0, 2 * link["mid_y_mm"] / 1000, 0]
            diff = np.linalg.norm(predicted - paths[b], axis=1) * 1000
            pairs.append(dict(name=a, peer=b, mid_y_mm=link["mid_y_mm"], mm=summary(diff)))
            if max(diff) > cfg["gap_mm"]:
                flag(
                    issues,
                    "ASYMMETRY_EDIT",
                    b,
                    "Check registered symmetry around the local measured plane.",
                    mm=summary(diff),
                    xyz_m=paths[b][diff.argmax()],
                )
        mirrors = {r["id"]: label(r, -1) for r in spec["rails"] if r.get("mirror")}
        for j in spec.get("joints", []):
            for alt in (False, True):
                test = dict(j)
                if alt:
                    if not any(j[k].rsplit(":", 1)[0] in mirrors for k in ("a", "b")):
                        continue
                    for k in ("a", "b"):
                        name, which = j[k].rsplit(":", 1)
                        if name in mirrors:
                            test[k] = mirrors[name] + ":" + which
                try:
                    joints.append(join_check(test, paths, cfg, issues))
                except ValueError as exc:
                    flag(issues, "JOINT_MISSING", str(exc), "Restore both curves.")
        if not metrics:
            flag(
                issues,
                "NO_CURVES",
                "scene",
                "Select the correct guide file and source manifest.",
            )
    finally:
        if saved is not None:
            collection.hide_viewport = saved
    return dict(
        status=result(issues),
        issues=issues,
        rails=metrics,
        mirrors=pairs,
        joints=joints,
    )


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1 :]
    src, out = map(Path, args[:2])
    check(
        bpy.data.filepath and bpy.app.background and out.suffix == ".json" and not out.exists(),
        "Saved blend and new JSON required",
    )
    r = verify(read(src))
    write(out, r)
    if len(args) == 3:
        from panel_audit import markers

        markers(r, Path(args[2]))
    print("3D QA", r["status"], len(r["issues"]), "findings")
