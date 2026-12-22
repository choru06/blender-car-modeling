"""Late panel split only after a continuous master passes geometric inspection."""

from pathlib import Path
import argparse
import hashlib, copy
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
import numpy as np
from mathutils import Vector

from quality import check, read, write, result, flag, valid_name, summary
from panel_audit import Panel, unit, topology
from qa_native import coords
from curve_math import bezier_samples, by_length, closest
from cut_nodes import setup
from rounding import splines
from sheet import hard_edges


def components(faces):
    parent = {}

    def find(i):
        parent.setdefault(i, i)
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, c in faces:
        for i in [b, c]:
            parent[find(i)] = find(a)
    return len({find(i) for i in parent})


def edges(faces):
    e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    _, c = np.unique(np.sort(e, 1), axis=0, return_counts=True)
    return dict(nonmanifold=int((c > 2).sum()), boundary=int((c == 1).sum()))


def signature(p):
    snap = np.rint(p.p * 1000).astype("<i8").tobytes()
    return hashlib.sha256(snap + p.faces.astype("<i8").tobytes()).hexdigest()


def sample_curve(item, mm):
    obj = bpy.context.scene.objects[item["rail"]]
    check(
        obj.get("role") not in ("candidate", "reflection", "wheel"),
        "Unapproved guide " + obj.name,
    )
    (a, left, right), cycle = coords(obj)
    path = bezier_samples(a, left, right, cycle, 64) * mm
    check(
        np.min(np.linalg.norm(np.diff(path, axis=0), axis=1)) > 0.0001,
        "Collapsed cut interval",
    )
    check(1 <= item.get("pitch_mm", 4) <= 25, "Select a cutter pitch in [1,25] mm")
    return by_length(path, int(item.get("samples", 81))), cycle


def outward(panel, item, points):
    """Cutting direction at every sample: one fixed axis, or the skin's own."""
    if item["out"] == "skin":
        return np.array([unit(np.array(panel.tree.find_nearest(Vector(q))[1])) for q in points])
    return np.repeat(unit(np.array(item["out"], float))[None], len(points), 0)


def joint_zone(item, width, bevel, others, mm, joints=()):
    """Samples of this cut that lie inside the opening of another one."""
    path, _ = sample_curve(item, mm)
    inside = np.zeros(len(path), bool)
    for j in joints:
        # Rounded panel corners widen the opening here on purpose.
        inside |= np.linalg.norm(path - j["xyz_mm"], axis=1) < j["reach_mm"] + width + 1.4 * bevel
    for other, gap in others:
        line = sample_curve(dict(other, samples=401), mm)[0]
        inside |= closest(line, path)[0] < (gap + width) / 2 + 2.5 * bevel + 3
    return inside


def headings(item, points, mm):
    """Direction of the guide itself at every station. Chords between stations cut round corners."""
    (a, left, right), cycle = coords(bpy.context.scene.objects[item["rail"]])
    fine = by_length(bezier_samples(a, left, right, cycle, 64) * mm, 6001)
    out = []
    for q in points:
        k = int(np.linalg.norm(fine - q, axis=1).argmin())
        lo, hi = (k - 1, k + 1) if 0 < k < len(fine) - 1 else (max(k - 1, 0), min(k + 1, len(fine) - 1))
        if cycle and k in (0, len(fine) - 1):
            lo, hi = len(fine) - 2, 1
        out.append(unit(fine[hi] - fine[lo]))
    return out


def plan_pitch(spec, mm):
    for item in spec["cuts"]:
        if "pitch_mm" in item:
            continue
        pts, _ = sample_curve(dict(item, samples=201), mm)
        t = np.diff(pts, axis=0)
        ds = np.linalg.norm(t, axis=1)
        t /= ds[:, None]
        curvature = np.linalg.norm(np.diff(t, axis=0), axis=1) / np.maximum(ds[1:], 1.0e-7)
        budget = min(item.get("center_mm", 0.25) * 0.2, 0.05)
        estimate = np.sqrt(8 * budget / max(0.0001, float(curvature.max())))
        item["pitch_mm"] = float(np.clip(np.floor(estimate * 2) / 2, 1.0, 25.0))


def preflight(spec):
    scene = bpy.context.scene
    mm = scene.unit_settings.scale_length * 1000
    master = scene.objects[spec["master"]]
    check(
        master.type == "MESH" and master.mode == "OBJECT",
        "A continuous mesh construction shell is required",
    )
    dg = bpy.context.evaluated_depsgraph_get()
    panel = Panel(master, dg, mm)
    report = dict(master=master.name, master_signature=signature(panel), issues=[], rails={})
    issues = report["issues"]
    report["topology"] = topology(
        master,
        dict(
            require_subd=True,
            min_quad_ratio=spec.get("min_quad_ratio", 0.9),
            intersection_budget=int(spec.get("intersection_budget", 160000)),
        ),
        panel,
        issues,
    )
    report["islands"] = components(panel.faces)
    if report["islands"] != 1 or any(
        m.type in ("BOOLEAN", "SOLIDIFY") and m.show_viewport for m in master.modifiers
    ):
        flag(
            issues,
            "MASTER_ALREADY_SPLIT",
            master.name,
            "Return to a single continuous exterior sheet before thickness and panel cuts.",
        )
    if not edges(panel.faces)["boundary"]:
        flag(
            issues,
            "NOT_A_SHEET",
            master.name,
            "Use one open master sheet. Do not double-shell a closed solid.",
        )
    if not spec.get("shape_review") or spec["shape_review"] not in (
        "approved",
        "fixture",
    ):
        flag(
            issues,
            "MASTER_SHAPE_UNCONFIRMED",
            master.name,
            "Finish the silhouette, independent cross sections and zebra check before marking the master approved.",
            "REVIEW",
        )
    witnesses = spec.get("witness_mm", [])
    if len(witnesses) < 4:
        flag(
            issues,
            "MASTER_NO_CHECKS",
            master.name,
            "Supply independent surface witnesses spread across the design.",
            "REVIEW",
        )
    else:
        a = np.array(witnesses, float)
        check(
            a.ndim == 2 and a.shape[1] == 3 and np.isfinite(a).all(),
            "Invalid shape witness",
        )
        span = np.ptp(panel.p, axis=0)
        axes = np.argsort(span)[-2:]
        if np.any(np.ptp(a, axis=0)[axes] < 0.35 * span[axes]):
            flag(
                issues,
                "WITNESS_COVERAGE",
                master.name,
                "Include both sides of the cut and outer shape regions.",
                "REVIEW",
            )
        d = [panel.tree.find_nearest(Vector(v))[3] for v in a]
        report["witness_mm"] = summary(d)
        if max(d) > spec["witness_tolerance_mm"]:
            flag(
                issues,
                "MASTER_SHAPE_MISS",
                master.name,
                "Refit the uncut shell against the design before splitting.",
                mm=max(d),
                xyz_m=a[np.argmax(d)] / 1000,
            )
    check(spec.get("method", "profile") in ("profile", "native"), "Unknown cut method")
    check(
        spec["cuts"] and len({r["id"] for r in spec["cuts"]}) == len(spec["cuts"]),
        "Provide separate named cut guides",
    )
    check(
        len({r["rail"] for r in spec["cuts"]}) == len(spec["cuts"]),
        "Repeated cutter guide",
    )
    for item in spec["cuts"]:
        key = valid_name(item["id"])
        pts, cycle = sample_curve(item, mm)
        check(11 <= len(pts) <= 401, "Use 11..401 stations")
        check(item["out"] != "skin" or spec.get("method", "profile") == "profile", "Only the profile method follows the skin")
        direction = outward(panel, item, pts)
        reach = item.get("depth_mm", 55) / 2
        if reach < spec["thickness_mm"] * 1.2:
            flag(
                issues,
                "CUT_TOO_SHALLOW",
                key,
                "Increase sweep depth to cross the full shell.",
            )
        hit = []
        for i, q in enumerate(pts):
            v = panel.ray(q, direction[i], reach)
            if v is not None:
                hit.append((i, v[0], np.linalg.norm(v[0] - q), v[1] @ direction[i]))
        report["rails"][key] = dict(covered=len(hit), total=len(pts), closed=cycle)
        if len(hit) < len(pts) * 0.60:
            flag(
                issues,
                "CUT_GUIDE_MISS",
                key,
                "Position the curve on the approved surface or split the long projection into local sweeps.",
            )
            continue
        if any(hit[k + 1][0] - hit[k][0] > 1 for k in range(len(hit) - 1)) or (
            cycle and len(hit) != len(pts)
        ):
            flag(
                issues,
                "CUT_DISCONTINUOUS",
                key,
                "The cutter loses the master between stations.",
            )
        # An end may stop in the middle of another opening, and nowhere else inside the sheet.
        rest = [
            sample_curve(dict(o, samples=401), mm)[0]
            for o in spec["cuts"]
            if o["id"] in item.get("joins", [])
        ]
        loose = [
            end
            for end, h in ((0, hit[0][0] == 0), (-1, hit[-1][0] == len(pts) - 1))
            if h and not any(closest(line, pts[end][None])[0].min() < 1.0 + item.get("rest_mm", 0) for line in rest)
        ]
        if not cycle and loose and not item.get("partial", False):
            flag(
                issues,
                "SHORT_CUT",
                key,
                "Extend the free ends just past the boundary or stop on a confirmed adjacent cut.",
            )
        if min(e[-1] for e in hit) < item.get("min_normal_cos", 0.8):
            flag(
                issues,
                "GRAZING_CUT",
                key,
                "Check outward winding and local sweep direction. Split strongly curved regions.",
            )
        worst = max(hit, key=lambda e: e[2])
        report["rails"][key]["max_lift_mm"] = worst[2]
        if worst[2] > item.get("guide_mm", 3.0):
            flag(
                issues,
                "CUT_OFF_SURFACE",
                key,
                "Refit the parting guide to the actual outer sheet.",
                mm=worst[2],
                xyz_m=worst[1] / 1000,
            )
    if not issues:
        from skin_flow import audit as flow_audit

        report["master_flow"] = flow_audit(panel, spec.get("flow", {}), issues)
    report["status"] = result(issues)
    return report, panel


def inspect_gap(before, after, item, mm, width, thickness, bevel, issues, others=(), joints=()):
    path, closed = sample_curve(item, mm)
    axis = outward(before, item, path)
    ahead = headings(item, path, mm)
    shared = joint_zone(item, width, bevel, others, mm, joints)
    reach = item.get("depth_mm", 55) / 2
    rows = []
    miss = []
    joints = 0
    for i, q in enumerate(path):
        tangent = ahead[i]
        hit = before.ray(q, axis[i], reach)
        if hit is None:
            continue
        p, n = hit
        if shared[i]:
            # Two openings meet here. There are no two parallel walls to measure, but it must be open.
            joints += 1
            if after.ray(p, n, thickness * 1.4) is not None:
                miss.append(i)
            continue
        u = unit(np.cross(n, tangent))
        center = p - n * (thickness * 0.5)
        hits = []
        lips = []
        # Right at an open rim the sheet ends before the lip can be measured. It must still be open.
        span = width / 2 + max(2.0, 2.5 * bevel)
        rim = any(before.ray(p + sign * u * span, n, reach) is None for sign in (-1, 1))
        for sign in [-1, 1]:
            edge, normal, _, dist = after.tree.ray_cast(Vector(center), Vector(sign * u), 3 * width)
            if edge is None or abs(normal @ Vector(u)) < 0.55:
                break
            hits.append(dist)
            # Estimate radius extent as distance to the first region with original skin normals.
            lo = dist
            hi = lo + max(2.0, 2.5 * bevel)
            for _ in range(12):
                mid = (lo + hi) * 0.5
                pt = p + sign * u * mid
                a = before.ray(pt, n, reach)
                b = after.ray(pt, n, reach)
                if a and b and (a[1] @ b[1] > 0.99935 and np.linalg.norm(a[0] - b[0]) < 0.012):
                    hi = mid
                else:
                    lo = mid
            lips.append(hi - dist)
        blocked = after.ray(p, n, thickness * 1.4) is not None
        if rim and not blocked:
            joints += 1
            continue
        if len(hits) != 2 or blocked:
            miss.append(i)
            continue
        rows.append(
            dict(
                index=i,
                xyz_m=p / 1000,
                gap_mm=sum(hits),
                center_error_mm=0.5 * abs(hits[0] - hits[1]),
                edge_roll_mm=lips,
            )
        )
    if not rows or len(rows) + joints < len(path) * 0.5 or miss:
        flag(
            issues,
            "CUT_WALL_MISSING",
            item["id"],
            "Inspect blocked rays, bridges or intersecting cut tools. Do not assume complete separation.",
            affected=miss,
            measured=len(rows),
        )
    if not rows:
        return dict(samples=[])
    error = [abs(r["gap_mm"] - width) for r in rows]
    off = [r["center_error_mm"] for r in rows]
    if max(error) > item.get("gap_tolerance_mm", 0.25) or max(off) > item.get("center_mm", 0.25):
        j = int(np.argmax(np.maximum(error, off)))
        flag(
            issues,
            "LIVE_GAP_DRIFT",
            item["id"],
            "Compare the actual wall width and center against the live gap knob.",
            sample=rows[j],
            xyz_m=rows[j]["xyz_m"],
        )
    extent = [e for row in rows for e in row["edge_roll_mm"]]
    if bevel > 0.05 and (
        np.percentile(extent, 10) < 0.75 * bevel
        or np.percentile(extent, 90) > 1.3 * bevel
        or max(extent) > 2 * bevel
        or min(extent) < 0.3 * bevel
    ):
        flag(
            issues,
            "BEVEL_SUPPRESSED",
            item["id"],
            "Check tiny Boolean faces, clamp overlap and the bevel mask.",
            "REVIEW",
            requested_mm=bevel,
            measured=summary(extent),
        )
    return dict(
        samples=rows,
        joint_samples=joints,
        gap_error_mm=summary(error),
        center_mm=summary(off),
        lip_extent_mm=summary(extent),
    )


def inspect_corners(before, after, spec, mm, thickness, issues):
    """Measure the finished panel corners against the radius that was asked for."""
    rows = []
    for item in spec["corners"]:
        for a in item["arcs"]:
            centre = np.array(a["centre_mm"])
            for q in np.array(a["probe_mm"]):
                # Stand on the panel just inside its round corner, step out into the opening and look back.
                full = np.linalg.norm(centre - q)
                way = (q - centre) / full
                foot = centre + way * (a["radius_mm"] - 1.5 * float(spec["bevel_mm"]) - 0.5)
                p, n = (np.array(x) for x in before.tree.find_nearest(Vector(foot))[:2])
                if np.linalg.norm(p - foot) > 1.0:
                    continue
                way = unit(way - n * (way @ n))
                start = p - n * thickness / 2 + way * (full - np.linalg.norm(foot - centre))
                hit = after.tree.ray_cast(Vector(start), Vector(-way), full)
                found = None if hit[0] is None else full - hit[3]
                rows.append(dict(id=item["id"], xyz_m=p / 1000, radius_mm=found, want=a["radius_mm"]))
    bad = [r for r in rows if r["radius_mm"] is None or abs(r["radius_mm"] - r["want"]) > 0.25]
    if bad:
        flag(
            issues,
            "CORNER_RADIUS_DRIFT",
            bad[0]["id"],
            "The finished panel corner differs from the requested radius.",
            affected=len(bad),
            measured_mm=bad[0]["radius_mm"],
            wanted_mm=bad[0]["want"],
            xyz_m=bad[0]["xyz_m"],
        )
    return dict(measured=len(rows), error_mm=summary([abs(r["radius_mm"] - r["want"]) for r in rows if r["radius_mm"]]))


def review(spec, report, before):
    scene = bpy.context.scene
    mm = scene.unit_settings.scale_length * 1000
    ob = scene.objects[spec["output"]]
    ctr = scene.objects["Panel Controls"]
    issues = report["issues"]
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    after = Panel(ob, dg, mm)
    for mod in ob.evaluated_get(dg).modifiers:
        if not mod.show_viewport or not mod.show_render:
            flag(
                issues,
                "INACTIVE_LIVE_MODIFIER",
                mod.name,
                "Check preview and render settings.",
            )
        if mod.type == "NODES":
            warnings = [m.message for m in mod.node_warnings]
            if warnings:
                flag(
                    issues,
                    "NODE_EVALUATION",
                    mod.name,
                    "Inspect modifier inputs.",
                    warnings=warnings,
                )
    report["live_values"] = {k: ctr[k] for k in ctr.keys() if k != "instructions"}
    bevel = float(ctr["Bevel"])
    thick = float(ctr["Thickness"])
    if ob.animation_data and any(not d.driver.is_valid or d.mute for d in ob.animation_data.drivers):
        flag(
            issues,
            "INACTIVE_DRIVER",
            ob.name,
            "Check disabled, missing or invalid control links.",
        )
    live_modifiers = ob.evaluated_get(dg).modifiers
    if abs(abs(live_modifiers["02 | Sheet gauge"].thickness) * mm - thick) > 0.001:
        flag(issues, "THICKNESS_LINK", ob.name, "Check the gauge control and modifier.")
    if 2.01 * bevel > thick:
        flag(
            issues,
            "BEVEL_BUDGET",
            ob.name,
            "Keep both bevels inside the sheet thickness.",
        )
    if ctr.get("Seam cleanup", 0) > 0.45 * min([thick, *[ctr["Gap " + c["id"]] for c in spec["cuts"]]]):
        flag(
            issues,
            "MERGE_BUDGET",
            ob.name,
            "Set a cleanup threshold smaller than the wall and the opening.",
        )
    expected = spec["expected_islands"]
    actual = components(after.faces)
    report["islands_after"] = actual
    if actual != expected or expected < 2:
        flag(
            issues,
            "WRONG_PIECES",
            ob.name,
            "Check open cut extents and intersections.",
            expected=expected,
            actual=actual,
        )
    report["edges"] = edges(after.faces)
    report["polygon_edges"] = after.polygon_edges
    if any(after.polygon_edges.values()):
        flag(
            issues,
            "CUT_NONMANIFOLD",
            ob.name,
            "Inspect real open, loose and multiply connected edges after the Boolean.",
            counts=after.polygon_edges,
        )
    if any(report["edges"].values()):
        flag(
            issues,
            "CUT_TRIANGULATION",
            ob.name,
            "Examine coincident render triangles or interior diagonals shared by a cut wall and the reverse sheet.",
            counts=report["edges"],
        )
    report["cuts"] = {}
    guide_samples = []
    for cut in spec["cuts"]:
        k = cut["id"]
        guide_samples.append(sample_curve(dict(cut, samples=401), mm)[0])
        width = ctr["Gap " + k]
        item = dict(cut, depth_mm=ctr["Depth " + k])
        if spec.get("method", "profile") == "profile":
            mod = ob.evaluated_get(dg).modifiers["03 | " + k]
            fields = {
                s.name: s.identifier
                for s in mod.node_group.interface.items_tree
                if s.item_type == "SOCKET" and s.in_out == "INPUT"
            }
            width_setting = mod.properties.inputs[fields["Gap mm"]]["value"]
            for knob, prop in [
                ("Bevel mm", "Bevel"),
                ("Profile", "Profile"),
                ("Segments", "Segments"),
                ("Depth mm", "Depth " + k),
                ("Pitch mm", "Pitch " + k),
            ]:
                setting = mod.properties.inputs[fields[knob]]["value"]
                if abs(setting - ctr[prop]) > 0.0001:
                    flag(
                        issues,
                        "DRIVER_MISMATCH",
                        k,
                        "Inspect control and evaluated node socket.",
                        control=prop,
                        expected=ctr[prop],
                        actual=setting,
                    )
        else:
            c = scene.objects["Tool " + k]
            width_setting = abs(c.evaluated_get(dg).modifiers[-1].thickness) * mm
        if abs(width_setting - width) > 0.001:
            flag(
                issues,
                "DRIVER_MISMATCH",
                k,
                "Inspect driver values or evaluation permissions.",
                actual=width_setting,
                desired=width,
            )
        report["cuts"][k] = inspect_gap(
            before,
            after,
            item,
            mm,
            width,
            thick,
            bevel,
            issues,
            [(o, ctr["Gap " + o["id"]]) for o in spec["cuts"] if o["id"] != k],
            spec.get("joints", []),
        )
    if spec.get("corners"):
        report["corners"] = inspect_corners(before, after, spec, mm, thick, issues)
        for item in spec["corners"]:
            guide_samples += splines(scene.objects[item["rail"]], mm)
    edge = hard_edges(after.p, after.faces)
    report["hard_edges"] = dict(count=edge["count"], length_mm=edge["length_mm"])
    if edge["count"] and spec.get("corners") is not None:
        flag(
            issues,
            "HARD_EDGE",
            ob.name,
            "Sheet metal has no edge without a radius. Run seams again so that every corner is rounded.",
            count=edge["count"],
            turn_deg=float(edge["turn_deg"].max()),
            xyz_m=edge["xyz_mm"][0] / 1000,
        )
    # Audit the retained shell away from the new lips, including fragmented triangle interiors.
    samples = before.p[before.faces].mean(1)
    ix = np.linspace(0, len(samples) - 1, min(len(samples), 12000), dtype=int)
    distances = []
    angles = []
    measured = []
    pad = spec.get("keepout_mm", max(3.0, bevel * 3)) + max(ctr["Gap " + k["id"]] for k in spec["cuts"])
    from mathutils.kdtree import KDTree

    samples3 = np.concatenate(guide_samples)
    from shading import compare_shading

    shade = dict(spec.get("shading", {}))
    if bevel > 0.05 and spec.get("method", "profile") == "profile":
        shade["require_tangent"] = True
    report["shading_deg"] = compare_shading(before, after, {"shading": shade}, issues, guide_samples)
    refs = KDTree(len(samples3))
    for k, p in enumerate(samples3):
        refs.insert(Vector(p), k)
    refs.balance()
    fold = spec.get("flange")
    if fold:
        from flange import arch_points, inspect_fold
        from sheet import strip_mm

        lines = arch_points(fold, mm)
        report["arch_fold"], arch = inspect_fold(before, after, fold, lines, refs, ob.name, issues)
        # The bend replaces the skin beside the opening. It has its own check above.
        aside = strip_mm(ctr["Flange radius"]) + bevel
    for i in ix:
        q = samples[i]
        if refs.find(Vector(q))[2] < pad or fold and arch.find(Vector(q))[2] < aside:
            continue
        hit, n, _, dist = after.tree.find_nearest(Vector(q))
        ref = before.tree.find_nearest(Vector(q))
        distances.append(dist)
        angles.append(float(np.degrees(np.arccos(np.clip(n @ ref[1], -1.0, 1.0)))))
        measured.append(q)
    if not len(measured) or len(measured) < 0.5 * len(ix):
        flag(
            issues,
            "CUT_QA_COVERAGE",
            ob.name,
            "Too little unaffected skin remains for the drift check.",
            "REVIEW",
        )
    else:
        report["retained_surface"] = dict(
            distance_mm=summary(distances), normal_deg=summary(angles), sampled=len(ix)
        )
        if max(distances) > spec.get("retained_mm", 0.12) or np.percentile(angles, 99) > spec.get(
            "normal_deg", 0.8
        ):
            flag(
                issues,
                "OUTER_SKIN_MOVED",
                ob.name,
                "Inspect the non-cut area and limit the modifier masks.",
                xyz_m=measured[np.argmax(distances)] / 1000,
                peak_mm=max(distances),
                normal_p99_deg=np.percentile(angles, 99),
            )
    from hierarchy import Vehicle

    origin = spec.get("root", "Vehicle")
    check(origin in scene.objects, "Missing vehicle root")
    report["layout"] = Vehicle(origin).audit()
    issues.extend(report["layout"]["issues"])
    if len(after.faces) < max(150000, 2 * int(spec.get("intersection_budget", 0))):
        pairs = [
            (a, b)
            for a, b in after.tree.overlap(after.tree)
            if a < b and not set(after.faces[a]) & set(after.faces[b])
        ]
        report["intersection_pairs"] = len(pairs)
        if pairs:
            flag(
                issues,
                "CUT_INTERSECTION",
                ob.name,
                "Check lip collisions and very short segments.",
                count=len(pairs),
                xyz_m=after.p[after.faces[pairs[0][0]]].mean(0) / 1000,
            )
    else:
        flag(
            issues,
            "CUT_TOO_DENSE",
            ob.name,
            "Inspect in smaller regions for overlapping faces.",
            "REVIEW",
        )
    report["status"] = result(issues)
    return report


def run(spec, trial=None, recheck=False):
    scene = bpy.context.scene
    spec = copy.deepcopy(spec)
    if recheck:
        # Measure in the vehicle frame after a rigid placement in a larger scene.
        root = scene.objects[spec.get("root", "Vehicle")]
        world = np.asarray(root.matrix_world)
        check(
            root.parent is None
            and np.allclose(world[:3, :3].T @ world[:3, :3], np.eye(3), atol=1e-5)
            and np.linalg.det(world[:3, :3]) > 0,
            "The vehicle root must use a rigid transform.",
        )
        from mathutils import Matrix

        try:
            root.matrix_world = Matrix.Identity(4)
            bpy.context.view_layer.update()
            return checked_run(spec, trial, recheck)
        finally:
            root.matrix_world = Matrix(world.tolist())
            bpy.context.view_layer.update()
    return checked_run(spec, trial, recheck)


def culprits(spec, issues, mm):
    """Cuts named by an issue, or nearest to it. A clean cut keeps its sampling."""
    ids = [c["id"] for c in spec["cuts"]]
    lines = {c["id"]: [sample_curve(dict(c, samples=401), mm)[0]] for c in spec["cuts"]}
    for c in spec.get("corners", []):
        ids.append(c["id"])
        lines[c["id"]] = splines(bpy.context.scene.objects[c["rail"]], mm)
    found = set()
    for issue in issues:
        if issue.get("where") in ids:
            found.add(issue["where"])
        elif issue.get("xyz_m") is not None:
            q = np.asarray(issue["xyz_m"], float)[None] * 1000
            away = {k: min(closest(line, q)[0][0] for line in lines[k]) for k in ids}
            # Where lines meet, all of them may take part.
            found |= {k for k in ids if away[k] <= max(min(away.values()), 15.0)}
        else:
            return set(ids)
    return found or set(ids)


def checked_run(spec, trial, recheck):
    scene = bpy.context.scene
    plan_pitch(spec, scene.unit_settings.scale_length * 1000)
    report, panel = preflight(spec)
    if report["issues"]:
        return report
    attempts = []
    if not recheck:
        check(spec["output"] != spec["master"], "Choose a new output name")
        ob, ctrl = setup(spec, scene.objects[spec["master"]], scene.unit_settings.scale_length * 1000)
    initial = copy.deepcopy(report)
    options = (
        []
        if recheck or spec.get("method", "profile") != "profile"
        else spec.get("alternate_pitch_mm", [])
    )
    check(len(options) <= 8, "Limit pitch trials to eight fallback settings")
    for option in [None, *options]:
        if option is not None:
            blamed = culprits(spec, report["issues"], scene.unit_settings.scale_length * 1000)
            for k, v in option.items():
                if k.startswith("Gap "):
                    # Only the hidden slack of a corner tool, never the opening of a cut.
                    plan = {c["id"]: c["gap_mm"] for c in spec.get("corners", [])}.get(k[4:])
                    check(plan is not None and plan - 0.31 <= v <= plan, "Invalid alternative corner tool")
                    if k[4:] in blamed:
                        ctrl[k] = float(v)
                    continue
                check(
                    "Pitch " + k in ctrl and 1 <= v <= 25,
                    "Invalid alternative sampling pitch",
                )
                if k in blamed:
                    ctrl["Pitch " + k] = float(v)
            ctrl.update_tag()
            bpy.context.view_layer.update()
        report = review(spec, copy.deepcopy(initial), panel)
        attempts.append(
            dict(
                pitches={k: v for k, v in report["live_values"].items() if k.startswith("Pitch ")},
                status=report["status"],
                issues=[i["code"] for i in report["issues"]],
            )
        )
        if not report["issues"]:
            break
    report["attempts"] = attempts
    if (
        signature(
            Panel(
                scene.objects[spec["master"]],
                bpy.context.evaluated_depsgraph_get(),
                scene.unit_settings.scale_length * 1000,
            )
        )
        != report["master_signature"]
    ):
        flag(
            report["issues"],
            "MASTER_CHANGED",
            spec["master"],
            "Reject the cut. Master geometry changed during construction.",
        )
        report["status"] = "FAIL"
    if trial and report["status"] == "PASS" and not recheck:
        check(
            not trial.exists() and trial.suffix == ".blend",
            "Fresh trial filename required",
        )
        bpy.ops.wm.save_as_mainfile(filepath=str(trial.resolve()), copy=True)
        report["trial"] = trial.name
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("spec", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--trial", type=Path)
    p.add_argument("--recheck", action="store_true")
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    check(
        bpy.app.background and bpy.data.filepath and a.report.suffix == ".json" and not a.report.exists(),
        "Fresh report in a saved background file required",
    )
    from vehicle_approval import native_guard

    if not a.recheck and not native_guard(a.spec, a.report, "cut"):
        sys.exit(0)
    r = run(read(a.spec), a.trial, a.recheck)
    write(a.report, r)
    print("Cut", r["status"], len(r["issues"]))
