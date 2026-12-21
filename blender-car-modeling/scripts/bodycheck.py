"""Audit one intact master before any panel split, in the registered world frame."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bpy
import numpy as np
from mathutils import Vector
from panel_audit import Panel, topology
from curve_math import bezier_samples, by_length
from qa_native import coords
from quality import check, flag, read, write, file_id, projection, result, summary, array
from shell_geometry import connected, extent, area_points, drift, contact


def nearest(panel, sample):
    return np.array([panel.tree.find_nearest(Vector(x))[3] for x in sample])


def distance(a, b, count, seed):
    x = area_points(a.p, a.faces, count, seed)
    return drift(x, nearest(b, x))


def read_state(obj, mm, without=False):
    mods = [m for m in obj.modifiers if m.type == "SUBSURF" and m.show_viewport] if without else []
    try:
        for m in mods:
            m.show_viewport = False
        bpy.context.view_layer.update()
        return Panel(obj, bpy.context.evaluated_depsgraph_get(), mm)
    finally:
        for m in mods:
            m.show_viewport = True
        bpy.context.view_layer.update()


def completeness(panel, label, issues):
    c = connected(panel.faces)
    if c["components"] != 1:
        flag(
            issues,
            "SEPARATE_SKINS",
            label,
            "Inspect disconnected islands and unwelded mirror edges before panel work.",
            count=c["components"],
        )
    if c["inconsistent_orientation"] or c["nonmanifold_edges"] or panel.polygon_edges["loose"]:
        flag(
            issues,
            "SKIN_TOPOLOGY",
            label,
            "Remove folded, loose, nonmanifold and reversed patches on a copy.",
            metrics=c,
        )
    return dict(topology=c, dimensions=extent(panel.p))


def outward(panel, issues):
    lo = panel.p.min(0)
    hi = panel.p.max(0)
    mid = (lo + hi) * 0.5
    radius = np.linalg.norm(hi - lo)
    tests = []
    for axis, sign in ((0, -1), (0, 1), (1, -1), (1, 1), (2, 1)):
        n = np.eye(3)[axis] * sign
        basis = np.delete(np.eye(3), axis, axis=0) * (hi - lo)
        dots = []
        for u in [-0.28, 0, 0.28]:
            for v in [-0.22, 0, 0.22]:
                hit = panel.ray(mid + basis[0] * u + basis[1] * v, n, radius)
                if hit:
                    dots.append(float(np.dot(hit[1], n)))
        if len(dots) and np.median(dots) < -0.1:
            flag(
                issues,
                "INWARD_SKIN",
                "xyz"[axis] + ("+" if sign > 0 else "-"),
                "Check the orientation of the outside sheet, including object scale.",
            )
        tests.append(dict(axis=axis, sign=sign, normal_dots=dots))
    return tests


def read_guide(ob, mm):
    check(
        ob.type == "CURVE" and len(ob.data.splines) == 1 and not ob.modifiers,
        "Use a single editable world-space curve without deformation",
    )
    sp = ob.data.splines[0]
    if sp.type == "BEZIER":
        args, closed = coords(ob)
        seq = bezier_samples(*args, closed, 64)
    else:
        check(sp.type == "POLY", "Use BEZIER or POLY guides")
        seq = np.array([ob.matrix_world @ q.co.xyz for q in sp.points])
        if sp.use_cyclic_u:
            seq = np.vstack([seq, seq[0]])
    seq *= mm
    length = np.sum(np.linalg.norm(np.diff(seq, axis=0), axis=1))
    return by_length(seq, int(np.clip(length / 2 + 1, 32, 8000)))


def registration(cfg, where):
    link = cfg["registration"]
    project = where / link["project"]
    audit = read(where / link["audit"])
    data = read(project)
    check(
        audit["project_sha256"] == file_id(project)
        and audit.get("mode") == "body"
        and audit["pose"]["status"] == "PASS",
        "Stale or unverified exterior registration",
    )
    cameras = audit["pose"]["cameras"]
    for k in set(s["camera"] for s in cfg["contacts"]):
        check(k in cameras, "Unknown camera " + k)
        if not audit.get("synthetic"):
            check(k in audit["source_hashes"], "Real contact requires its calibrated source image")
        if k in audit["source_hashes"]:
            check(
                file_id(project.parent / data["photos"][k]["image"]) == audit["source_hashes"][k],
                "Source image changed",
            )
        if data["photos"][k].get("distortion") is not None:
            check(
                link.get("pixels") == "corrected", "Use corrected pixels in the registered pinhole frame."
            )
    return cameras


def compare_contacts(cfg, where, a, b, issues):
    if not cfg.get("contacts"):
        return {}
    cameras = registration(cfg, where)
    table = {}
    for mark in cfg["contacts"]:
        k = mark["camera"]
        cam = cameras[k]
        P = projection(cam)
        label = mark["id"]
        check(label not in table, "Duplicate contact label")
        check(
            np.all(np.asarray(mark["pixel"]) >= 0)
            and np.all(np.asarray(mark["pixel"]) < [cam["width"], cam["height"]]),
            "Invalid contact position",
        )
        check(
            mark.get("evidence") == "outer_skin", "Only visible exposed outer skin extrema are valid here"
        )
        rec = dict(camera=k)
        for panel, state, limit in (
            (a, "smooth", mark.get("limit_px", 4.0)),
            (b, "base", mark.get("base_limit_px", 8.0)),
        ):
            check(np.isfinite(limit) and limit > 0, "Require a positive limit")
            x = contact(panel.p, panel.e, P, mark)
            rec[state] = x
            if x is None:
                flag(
                    issues,
                    "OUTLINE_MISSING",
                    label + "/" + state,
                    "Inspect the section and the registered camera.",
                )
            elif abs(x["error_px"]) > limit:
                flag(
                    issues,
                    "OUTLINE_ERROR",
                    label + "/" + state,
                    "Check pose and the actual exposed contour. Positive error means excess material.",
                    px=x["error_px"],
                    contact_mm=x["contact_mm"],
                )
        table[label] = rec
    return table


def probe(panel, mark):
    point = array(mark["target_mm"], (3,), "probe")
    direction = array(mark["out"], (3,), "probe outward vector")
    check(np.linalg.norm(direction) > 1.0e-7, "Zero probe vector")
    direction /= np.linalg.norm(direction)
    reach = float(mark.get("reach_mm", 120))
    check(0 < reach <= 2000, "Set probe reach in mm")
    hit = panel.ray(point, direction, reach)
    if hit is None:
        return None
    loc, normal = hit
    return dict(
        error_mm=float((loc - point) @ direction), contact_mm=loc, incidence=float(normal @ direction)
    )


def probe_set(cfg, a, b, issues):
    table = {}
    for mark in cfg.get("probes", []):
        key = mark["id"]
        check(key not in table, "Duplicate probe " + key)
        entry = {}
        for panel, state, limit in (
            (a, "smooth", mark.get("limit_mm", 4.0)),
            (b, "base", mark.get("base_limit_mm", 12.0)),
        ):
            check(0 < limit < 1.0e4, "Positive finite probe tolerance required")
            value = probe(panel, mark)
            entry[state] = value
            if value is None or value["incidence"] < 0.2:
                flag(
                    issues,
                    "UNRESOLVED_PROBE",
                    key + "/" + state,
                    "Review the actual station, outward vector and nearer obstructions.",
                )
            elif abs(value["error_mm"]) > limit:
                flag(
                    issues,
                    "PROFILE_ERROR",
                    key + "/" + state,
                    "Inspect the signed offset and neighboring 3D stations.",
                    mm=value["error_mm"],
                    contact_mm=value["contact_mm"],
                )
        table[key] = entry
    return table


def run(cfg, where):
    scene = bpy.context.scene
    mm = scene.unit_settings.scale_length * 1000.0
    master = scene.objects[cfg["master"]]
    check(
        master.type == "MESH" and master.mode == "OBJECT",
        "Select a single continuous mesh in object mode",
    )
    issues = []
    n = cfg.get("samples", 20000)
    check(type(n) is int and 1000 <= n <= 250000, "Use 1,000 to 250,000 surface samples")
    for key in ("base_p95_mm", "station_p95_mm", "box_mm", "guide_mm", "base_guide_mm"):
        if key in cfg:
            check(np.isfinite(cfg[key]) and cfg[key] > 0, "Invalid tolerance " + key)
    for mod in master.modifiers:
        if not mod.show_viewport:
            continue
        if mod.type in ("BOOLEAN", "SOLIDIFY"):
            flag(
                issues,
                "CUT_BEFORE_REVIEW",
                mod.name,
                "Measure the intact master upstream of every cut and wall.",
            )
        if mod.type == "NODES":
            flag(
                issues,
                "UNKNOWN_NODE_STACK",
                mod.name,
                "Inspect geometry-nodes operations for topology changes before treating this as a base cage.",
                "REVIEW",
            )
    a = read_state(master, mm)
    b = read_state(master, mm, True)
    smooth = completeness(a, "evaluated", issues)
    base = completeness(b, "base", issues)
    opts = {
        k: cfg[k]
        for k in ("symmetry_mm", "min_quad_ratio", "min_levels", "intersection_budget")
        if k in cfg
    }
    diag = topology(master, opts, a, issues)
    smooth["orientation"] = outward(a, issues)
    c1 = distance(a, b, n, 741)
    c2 = distance(b, a, n, 742)
    for key, row in (("smooth_to_base", c1), ("base_to_smooth", c2)):
        if row["p95"] > cfg.get("base_p95_mm", 12.0):
            flag(
                issues,
                "SUBD_DRIFT",
                key,
                "Move the cage locally. Recheck the same physical coordinates with subdivision disabled.",
                mm=row["p95"],
                xyz_mm=row["xyz_mm"],
            )
        local = max(row["stations"], key=lambda d: d["p95"], default=None)
        if local and local["p95"] > cfg.get("station_p95_mm", 22.0):
            flag(
                issues,
                "LOCAL_SUBD_DRIFT",
                key,
                "Inspect the affected 100 mm station and neighboring spans.",
                station=local,
            )
    measured = cfg.get("car")
    if measured:
        check(measured.get("box_policy"), "Identify exclusions and the roof-to-ground measurement policy")
        for state, container in (("smooth", smooth), ("base", base)):
            d = container["dimensions"]
            delta = {k: d[k + "_mm"] - float(measured[k]) for k in ("length", "width", "height")}
            delta.update(center_x=d["center_x_mm"], center_y=d["center_y_mm"])
            container["errors_mm"] = delta
            if any(abs(m) > cfg.get("box_mm", 10.0) for m in delta.values()):
                flag(
                    issues,
                    "BODY_FRAME",
                    state,
                    "Review physical exclusions, end overhangs, symmetry plane and ground height.",
                    error_mm=delta,
                )
    guides = {}
    for name in cfg.get("guides", []):
        check(name not in guides, "Guide repeated " + name)
        xyz = read_guide(scene.objects[name], mm)
        guides[name] = {}
        for state, panel, limit in (
            ("smooth", a, cfg.get("guide_mm", 4)),
            ("base", b, cfg.get("base_guide_mm", 10)),
        ):
            d = nearest(panel, xyz)
            guides[name][state] = dict(summary(d), worst_mm=xyz[d.argmax()])
            if max(d) > limit:
                flag(
                    issues,
                    "GUIDE_FLOAT",
                    name + "/" + state,
                    "The rail leaves the skin. Verify true surface correspondence before adding any gap.",
                    max_mm=max(d),
                    xyz_mm=xyz[d.argmax()],
                )
    contacts = compare_contacts(cfg, where, a, b, issues)
    probes = probe_set(cfg, a, b, issues)
    if not guides and not contacts and not probes:
        flag(
            issues,
            "NO_EXTERNAL_SHAPE",
            "master",
            "Check independent dimensions, physical rails and unseen contours before any split.",
            "REVIEW",
        )
    return dict(
        status=result(issues),
        issues=issues,
        scope="Continuous master checks only. No approval for cutting.",
        source_sha256=file_id(bpy.data.filepath),
        master=master.name,
        smooth=smooth,
        base=base,
        cage=diag,
        smooth_to_base=c1,
        base_to_smooth=c2,
        guides=guides,
        contacts=contacts,
        probes=probes,
        ready_for_panel_trial=False,
    )


if __name__ == "__main__":
    src, out = map(Path, sys.argv[sys.argv.index("--") + 1 :])
    write(out, run(read(src), src.parent))
