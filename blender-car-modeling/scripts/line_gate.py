"""Pre-surface survey, evidence binding, and physical feature validation."""

import numpy as np

from quality import read, write, file_id, check, result, flag
from vehicle_plan import input_files, inspect_plan, fingerprint
import feature_turn


def name_for(r, direct):
    if not r.get("mirror"):
        return r["id"]
    if "physical_y" in r:
        return r["id"] + (".Yp" if r["physical_y"] * (1 if direct else -1) > 0 else ".Yn")
    return r["id"] + (".L" if direct else ".R")


def validate_run(plan, root, controls, src, ids, files, issues):
    reg = plan.get("registration")
    if not (reg and reg.get("case") and reg.get("audit") and src):
        flag(
            issues,
            "REGISTRATION_MISSING",
            "project",
            "Provide the measured campaign, audit and generated control manifest.",
            "REVIEW",
        )
        return None
    case = (root / reg["case"]).resolve(strict=True)
    proof = (root / reg["audit"]).resolve(strict=True)
    data = read(case)
    report = read(proof)
    for p in (case, proof, src):
        files[str(p.resolve())] = file_id(p)
    if report.get("status") != "PASS" or report.get("issues"):
        flag(issues, "REGISTRATION_REJECTED", "project", "Repair rejected measurements before surfacing.")
    if report.get("project_sha256") != file_id(case) or report.get("controls_sha256") != file_id(src):
        flag(
            issues,
            "LINE_MANIFEST_CHANGED",
            "project",
            "Rebuild the registered control set with this release.",
        )
    if reg.get("mode") == "photos":
        if report.get("pose", {}).get("status") != "PASS" or report.get("stage") != "subdivision":
            flag(issues, "LINE_CAMERAS", "project", "Use a full camera and native rail verification.")
        cam = controls.get("cameras", {})
        actual = report.get("pose", {}).get("cameras", {})
        if set(cam) != set(actual) or any(
            not cam[k].get("passed") or cam[k].get("matrix_world") != actual[k]["matrix_world"]
            for k in cam
            if k in actual
        ):
            flag(issues, "LINE_LENS_CHANGED", "project", "Restore the registered camera parameters.")
        if not all(k in data.get("photos", {}) for k in ids):
            flag(issues, "LINE_PHOTO_MAP", "project", "Map each measured photo to its intake ID.")
        names = set(actual)
    elif reg.get("mode") == "drawings":
        names = set(controls.get("views", {}))
        physical = (case.parent / data["registration"]).resolve(strict=True)
        files[str(physical)] = file_id(physical)
        if (
            files[str(physical)] != report.get("source_hashes", {}).get("registration")
            or report.get("stage") != "drawing_subdivision"
        ):
            flag(issues, "PLATE_DATUM", "project", "Re-register the drawing plates.")
    else:
        raise ValueError("Specify registration.mode photos or drawings")
    for k in ids:
        if k not in names or report.get("source_hashes", {}).get(k) != plan["sources"][k]["sha256"]:
            flag(
                issues,
                "UNREGISTERED_SURVEY_VIEW",
                k,
                "Check the selected image, original pixel frame and registered view ID.",
            )
    if controls.get("synthetic") or report.get("synthetic"):
        flag(
            issues,
            "SYNTHETIC_STUDY",
            "project",
            "A numerical fixture cannot authorize a real vehicle build.",
            "REVIEW",
        )
    return report


def check_loop(key, elem, paths, issues):
    how = elem.get("boundary")
    if how not in ("loop", "junctions"):
        return
    parts = elem.get("rails", [])
    if not parts or any(rid not in paths for rid in parts):
        return
    threshold = 2.0
    endpoints = []
    adjacency = {i: set() for i in range(len(parts))}
    for i, rid in enumerate(parts):
        p = paths[rid]
        if np.linalg.norm(p[0] - p[-1]) <= threshold:
            continue
        endpoints.extend([(i, p[0]), (i, p[-1])])
    unmatched = []
    for i, (group, x) in enumerate(endpoints):
        links = [
            j
            for j, (k, y) in enumerate(endpoints)
            if i != j and group != k and np.linalg.norm(x - y) <= threshold
        ]
        if len(links) > 1:
            flag(
                issues,
                "BOUNDARY_FORK",
                key,
                "Resolve branches at a measured junction. Do not shortcut across an opening.",
            )
            return
        if len(links) == 0:
            unmatched.append(x)
        else:
            adjacency[group].add(endpoints[links[0]][0])
    seen = {0}
    while True:
        visited = seen.union(*(adjacency[j] for j in seen))
        if visited == seen:
            break
        seen = visited
    if len(seen) != len(parts):
        flag(
            issues, "BOUNDARY_DISCONNECTED", key, "Separate disconnected loops into individual instances."
        )
    if how == "loop" and unmatched:
        flag(
            issues,
            "UNFINISHED_PERIMETER",
            key,
            "Close the mounting loop in 3D or measure its actual endpoints.",
            open_ends_mm=unmatched,
        )
    if how == "junctions":
        anchors = elem.get("junctions", [])
        if len(anchors) != 2 or len(unmatched) != 2 or any(r not in paths or r in parts for r in anchors):
            flag(
                issues,
                "UNBOUND_ENDS",
                key,
                "Identify two independent structural stops for the open boundary.",
            )
            return
        from curve_math import closest

        dist = np.array([[closest(paths[r], [p])[0][0] for r in anchors] for p in unmatched])
        if min(max(dist[0, 0], dist[1, 1]), max(dist[1, 0], dist[0, 1])) > threshold:
            flag(
                issues,
                "MISSED_JUNCTION",
                key,
                "Open endpoints miss their independently measured neighbor.",
                distance_mm=dist,
            )


def validate_geometry(plan, meta, controls, instances, claims, ids, issues):
    native = meta.get("native") or {}
    if native.get("status") != "PASS":
        flag(
            issues,
            "NATIVE_LINES_PENDING",
            "scene",
            "Complete native guide, mirror and SubD verification.",
            "REVIEW",
        )
    observed = native.get("rails", {})
    curves = meta.get("curves", {})
    rails = {r["id"]: r for r in controls.get("rails", [])}
    direct = {}
    mates = {}
    folds = {}
    by_object = {}
    seen = set()
    for rid, label in claims.items():
        node = instances[label]
        r = rails.get(rid)
        if not r:
            flag(
                issues,
                "GUIDE_NOT_FOUND",
                label,
                "Build the actual spatial curve for each listed span.",
                rail=rid,
            )
            continue
        if r.get("kind") == "candidate" or not r.get("evidence"):
            flag(
                issues,
                "ESTIMATE_AS_GUIDE",
                label,
                "Confirm geometry independently. A candidate is not a clearance.",
            )
        if node["type"] == "shut" and r.get("kind") != "parting":
            flag(
                issues,
                "SHUTLINE_MISMATCH",
                label,
                "Use confirmed physical shut lines with interior probes.",
            )
        if (
            node["type"] in ("hard_edge", "soft_roll", "section", "opening", "throat")
            and r.get("kind") == "parting"
        ):
            flag(
                issues,
                "TURN_AS_CUT",
                label,
                "Do not convert a continuous hard edge or a lip into a panel split.",
            )
        if node.get("side") == "paired" and not r.get("mirror"):
            flag(issues, "UNPAIRED_GUIDE", label, "Verify both physical sides of this curve.")
        for positive in [True, False] if r.get("mirror") else [True]:
            name = name_for(r, positive)
            seen.add(name)
            if name not in curves or name not in observed:
                flag(
                    issues,
                    "UNTESTED_GUIDE",
                    name,
                    "Check the measured 3D path, opposite surface and limit curve.",
                )
                continue
            record = observed[name]
            sources = set(record.get("projection", {}))
            if len(sources & ids & set(node.get("views", []))) < 2 or not record.get("subd_probe_mm"):
                flag(
                    issues,
                    "LINE_DEPTH_CHECK",
                    name,
                    "Verify this side in at least two physical projections and on reserved subdivision probes.",
                    "REVIEW",
                )
            points = np.array(curves[name]["points_mm"])
            if not r.get("mirror") and node.get("side") in ("positive", "negative"):
                sign = 1 if node["side"] == "positive" else -1
                if sign * np.median(points[:, 1]) <= 0:
                    flag(
                        issues, "GUIDE_WRONG_SIDE", name, "Check the physical side in world coordinates."
                    )
            (direct if positive else mates)[rid] = points
            by_object[name] = dict(
                instance=label,
                role="throat" if rid in node.get("inner", {}).get("rails", []) else node["type"],
                family=node["family"],
                rail=rid,
                views=sorted(sources),
            )
    for name in set(curves) - seen:
        flag(
            issues,
            "UNASSIGNED_LINE",
            name,
            "Map all guides to the inspected boundary or remove the unused hypothesis from the checkpoint.",
            "REVIEW",
        )
    for key, item in instances.items():
        check_loop(key, item, direct, issues)
        if item.get("side") == "paired":
            check_loop(key, item, mates, issues)
        if item["type"] in ("soft_roll", "hard_edge"):
            folds[key] = feature_turn.audit(item, direct, ids, issues)
        inner = item.get("inner", {})
        if inner.get("state") == "present":
            if not inner.get("rails") or not item.get("rails"):
                flag(
                    issues, "DUCT_UNRESOLVED", key, "Measure the recessed perimeter separately.", "REVIEW"
                )
                continue
            check_loop(
                key + " inner", dict(inner, boundary=inner.get("boundary", "loop")), direct, issues
            )
            if item.get("side") == "paired":
                check_loop(
                    key + " inner", dict(inner, boundary=inner.get("boundary", "loop")), mates, issues
                )
            if not inner.get("depth_stations"):
                flag(
                    issues,
                    "DUCT_DEPTH_STATIONS",
                    key,
                    "Measure return direction and throat depth in separated cross sections.",
                    "REVIEW",
                )
            else:
                check_depth(key, item, direct, issues)
    return by_object, folds


def check_depth(key, item, paths, issues):
    from curve_math import closest
    from quality import array

    inner = item["inner"]
    samples = inner["depth_stations"]
    stops = []
    for row in samples:
        a = array(row["lip_mm"], (3,), "rim")
        b = array(row["throat_mm"], (3,), "throat")
        direction = array(row["inward"], (3,), "inward")
        sigma = float(row["sigma_mm"])
        check(
            np.linalg.norm(direction) > 1.0e-6 and sigma > 0,
            "Use an inward unit direction and measured depth uncertainty",
        )
        depth = (b - a) @ direction / np.linalg.norm(direction)
        stops.append(a)
        if (
            depth < 2 * sigma
            or not row.get("source")
            or len(set(row.get("views", [])) & set(item.get("views", []))) < 2
        ):
            flag(
                issues,
                "DUCT_DEPTH_AMBIGUOUS",
                key,
                "A dark patch cannot establish insert depth. Seek another oblique view.",
                "REVIEW",
            )
        for p, names in ((a, item["rails"]), (b, inner["rails"])):
            dist = min((closest(paths[g], [p])[0][0] for g in names if g in paths), default=1.0e8)
            if dist > max(2.0, 2 * sigma):
                flag(
                    issues,
                    "DUCT_STATION_MISS",
                    key,
                    "Check the measured lip and throat correspondence.",
                    mm=dist,
                )
    if len(stops) < 3 or np.linalg.norm(np.ptp(stops, axis=0)) < 10:
        flag(issues, "DUCT_SPAN", key, "Measure at least three separate stations.", "REVIEW")


def run(src, dst, blend=None, control=None, previous=None):
    plan = read(src)
    issues = []
    files, ids = input_files(plan, src.parent, issues)
    files[str(src.resolve())] = file_id(src)
    groups, instances, claims = inspect_plan(plan, ids, issues)
    controls = read(control) if control else {}
    report = validate_run(plan, src.parent, controls, control, ids, files, issues)
    snapshot = dst / "native.json"
    meta = read(snapshot) if snapshot.is_file() else {}
    parts = {}
    folds = {}
    if not blend:
        flag(
            issues, "LINE_FILE_PENDING", "scene", "Build and save the spatial guide-only file.", "REVIEW"
        )
    else:
        files[str(blend.resolve())] = file_id(blend)
        check(meta.get("blend_sha256") == file_id(blend), "Line file changed during inspection")
        issues.extend(meta["issues"])
        parts, folds = validate_geometry(plan, meta, controls, instances, claims, ids, issues)
    if not claims:
        flag(
            issues,
            "NO_FEATURE_NETWORK",
            "project",
            "A visible survey and complete spatial network are required.",
            "REVIEW",
        )
    data = dict(
        status=result(issues),
        scope="Vehicle guide checkpoint",
        schema=1,
        groups=groups,
        bindings=parts,
        fold_tests=folds,
        issues=issues,
        verified_rails=sorted(claims),
        inputs=files,
        line_scene=str(blend.resolve()) if blend else None,
        manifest=str(control.resolve()) if control else None,
        calibration_status=report.get("status") if report else None,
        ready_for_panel_trial=False,
    )
    data["curve_revision"] = fingerprint({k: v for k, v in meta.get("curves", {}).items() if k in parts})
    data["approval_state"] = "AWAITING_USER" if data["status"] == "PASS" else "BLOCKED"
    from overview import summarize

    data["brief"] = summarize(plan, data, meta, dst, previous)
    data["review_id"] = fingerprint(data)[:16]
    from line_review import render

    render(plan, src.parent, meta, controls, data, dst / "review.html")
    data["review_sha256"] = file_id(dst / "review.html")
    write(dst / "report.json", data)
    return data
