"""Ordered seam-first assessment of a spatial curve network."""

import numpy as np
from quality import flag, check, result, valid_name, project, summary, intersect
from photo_data import base, flip
from calibration import quality_point
from curve_math import basis, fit, detect_shape, closest, join_check
from evidence import inspect_images, inspect_lips, hidden, edge_field

IGNORED = {
    "wheel",
    "rim",
    "tyre",
    "tire",
    "hub",
    "spoke",
    "reflection",
    "paint",
    "shadow",
}
TYPES = {"parting", "outline", "glass", "lamp", "panel", "section", "candidate"}


def sides(key, obs, p, matrices, cfg, issues, required):
    """Infer a physical point from each side separately, then transfer the opposite prediction."""
    groups = [{k: uv for k, uv in obs.items() if flip(k) == sign} for sign in [1, -1]]
    info = {}
    independent = []
    for side, g in zip(["direct", "opposite"], groups):
        if len(g) < 2:
            continue
        try:
            q, rec = intersect(matrices, g, cfg["noise_px"])
        except ValueError:
            continue
        if rec["angle_deg"] < cfg["min_angle_deg"] or rec["sigma_mm"] > cfg["max_sigma_mm"]:
            continue
        independent.append(q)
        info[side] = dict(xyz=q, sigma_mm=rec["sigma_mm"])
    if len(independent) == 2:
        gap = float(1000 * np.linalg.norm(independent[0] - independent[1]))
        info["difference_mm"] = gap
        if gap > cfg["max_check_spread_mm"]:
            flag(
                issues,
                "MIRROR_3D_MISS",
                key,
                "Check for an asymmetric feature, incorrect depth or camera pose. Do not average it away.",
                mm=gap,
                xyz_m=p,
            )
    elif required and not groups[0]:
        flag(
            issues,
            "MISSING_PRIMARY",
            key,
            "Provide observations on the named primary side.",
            "REVIEW",
        )
    for src, dst in [("direct", groups[1]), ("opposite", groups[0])]:
        if src in info and dst:
            distances = {
                k: float(np.linalg.norm(project(matrices[k], info[src]["xyz"]) - uv))
                for k, uv in dst.items()
            }
            info[src]["transfer_px"] = distances
            if max(distances.values()) > cfg["worst_px"]:
                flag(
                    issues,
                    "MIRROR_TRANSFER",
                    key,
                    "The side fitted alone misses the opposite observations. Inspect the named image.",
                    from_side=src,
                    errors_px=distances,
                    xyz_m=p,
                )
    return info


def assemble(case, tracks, matrices, images, cfg):
    issues = []
    points = {}
    jobs = []
    reports = {}
    paths = {}
    ignored = []
    probe_logs = {}
    rails = case.get("rails", [])
    fields = {k: edge_field(v) for k, v in images.items()}
    check(rails, "No 3D rails specified")
    names = [valid_name(r["id"]) for r in rails]
    check(len(names) == len(set(names)), "Duplicate rail IDs")

    def point(tag):
        if tag not in points:
            t = tracks[tag]
            obs = t["observations"]
            info = quality_point(tag, obs, matrices, cfg, issues)
            if info:
                p = info["xyz"]
                info["sides"] = sides(tag, obs, p, matrices, cfg, issues, False)
                c = case.get("car")
                if (
                    c
                    and (
                        abs(p[0]) * 1000 > c["length"] / 2 + 15
                        or abs(p[1]) * 1000 > c["width"] / 2 + 15
                        or p[2] * 1000 > c["height"] + 15
                        or p[2] < -0.015
                    )
                    and not t.get("accessory", False)
                ):
                    flag(
                        issues,
                        "POINT_OUTSIDE_BODY",
                        tag,
                        "Confirm axle origin, principal point and attachment rules.",
                        xyz_m=p,
                    )
            points[tag] = info
        return points[tag]

    if case.get("mode") != "cabin" and not any(r["kind"] == "parting" for r in rails):
        flag(
            issues,
            "NO_PARTING_DATUM",
            "network",
            "Start with a verified shut line and its junctions.",
            "REVIEW",
        )
    endpoints = {}
    implicit = []
    for r in sorted(rails, key=lambda x: x["kind"] != "parting"):
        name = r["id"]
        kind = r["kind"]
        if kind in IGNORED:
            ignored.append(name)
            continue
        check(kind in TYPES, "Unsupported rail kind " + kind)
        start = len(issues)
        ids = r["points"]
        probes = r.get("probes", [])
        for tag in [*ids, *probes]:
            for oid in tracks[tag]["observations"]:
                reason = hidden(r, case["photos"][base(oid)])
                check(
                    not reason,
                    f"{name}: excluded {oid} used by {tag}. Remove it or split variants. {reason}",
                )
        closed = r.get("closed", False)
        mirror = r.get("mirror", False)
        check(
            len(ids) == len(set(ids)) and len(probes) == len(set(probes)),
            name + ": repeated ID",
        )
        check(
            all(tracks[p]["role"] in ("rail", "junction") for p in ids),
            name + ": only rail or junction marks may be fitted",
        )
        check(
            all(tracks[p]["role"] == "probe" for p in probes),
            name + ": probes must be reserved",
        )
        if kind == "candidate" or r.get("provenance", "") in (
            "",
            "highlight",
            "inferred",
            "estimate",
            "silhouette",
        ):
            flag(
                issues,
                "UNCONFIRMED_FEATURE",
                name,
                "Verify real geometry and name the physical feature. Never turn a highlight into a crease.",
                "REVIEW",
            )
        if not closed:
            for s, tag in [("start", ids[0]), ("end", ids[-1])]:
                endpoints.setdefault(tag, []).append(name + ":" + s)
        records = [point(k) for k in ids]
        if any(p is None for p in records):
            flag(issues, "RAIL_UNSOLVED", name, "Replace invalid observations.")
            continue
        pts = np.array([p["xyz"] for p in records])
        if kind == "parting" and len(ids) < 4:
            flag(
                issues,
                "SPARSE_SEAM",
                name,
                "Measure end points and two or more interior points.",
                "REVIEW",
            )
        if not probes:
            flag(
                issues,
                "NO_MIDSPAN_PROBE",
                name,
                "Hold out physical controls between fitted marks.",
                "REVIEW",
            )
        all_marks = np.vstack((pts, pts[0])) if closed else pts
        chord = np.linalg.norm(np.diff(all_marks, axis=0), axis=1) * 1000
        if max(chord) > cfg["max_chord_mm"]:
            flag(
                issues,
                "LONG_UNOBSERVED_SPAN",
                name,
                "Add marks along the longest span.",
                "REVIEW",
                longest_mm=max(chord),
                index=int(np.argmax(chord)),
            )
        if mirror:
            if abs(np.median(pts[:, 1])) < 1.0e-6:
                flag(
                    issues,
                    "CENTER_MIRROR",
                    name,
                    "Do not duplicate a rail on the center plane.",
                )
            adequate = [
                i
                for i, p in enumerate(records)
                if "difference_mm" in p["sides"] and abs(p["xyz"][1]) > 0.002
            ]
            count = sum(abs(p["xyz"][1]) > 0.002 for p in records)
            if count == 0 or len(adequate) < cfg["min_opposite_fraction"] * count:
                flag(
                    issues,
                    "OPPOSITE_UNVERIFIED",
                    name,
                    "Mark the opposite feature in at least two well-separated views.",
                    "REVIEW",
                    paired=len(adequate),
                    required_on=count,
                )
            if min(pts[:, 1]) < -0.003 and max(pts[:, 1]) > 0.003:
                flag(
                    issues,
                    "CROSSES_SYMMETRY",
                    name,
                    "A mirrored half crosses the centerline. Check side IDs and parity.",
                )
        tol = cfg["max_point_mm"] / 1000
        c, t = fit(pts, tol, closed, r.get("max_cv", 16))
        dense = (
            basis(
                len(c),
                np.linspace(0, 1, 32 * (len(c) if closed else len(c) - 1) + 1),
                closed,
            )
            @ c
        )
        paths[name] = dense
        after = basis(len(c), t, closed) @ c
        dist = np.linalg.norm(after - pts, axis=1) * 1000
        if max(dist) > cfg["max_point_mm"]:
            flag(
                issues,
                "LIMIT_FIT",
                name,
                "Inspect anchor order or the control budget.",
                values=summary(dist),
            )
        metrics = detect_shape(name, dense, c, closed, cfg, issues)
        cover = {}
        for tag, q in zip(ids, after):
            for vid, uv in tracks[tag]["observations"].items():
                d = float(np.linalg.norm(project(matrices[vid], q) - uv))
                cover.setdefault(vid, []).append(d)
        for vid, errors in cover.items():
            if max(errors) > cfg["worst_px"] or summary(errors)["rms"] > cfg["check_px"]:
                flag(
                    issues,
                    "LIMIT_REPROJECTION",
                    name + "/" + vid,
                    "Compare the smooth result against the original landmarks.",
                    values=summary(errors),
                )
        spans = []
        side_probe = False
        for tag in probes:
            pp = point(tag)
            if not pp:
                continue
            d, f, param = closest(dense, [pp["xyz"]])
            curve_pt = f[0]
            px = {
                k: np.linalg.norm(project(matrices[k], curve_pt) - uv)
                for k, uv in tracks[tag]["observations"].items()
            }
            rec = dict(distance_mm=d[0] * 1000, normalized_span=param[0], px=px)
            probe_logs[name + "/" + tag] = rec
            if any(flip(k) < 0 for k in px):
                side_probe = True
            spans.append(param[0])
            if rec["distance_mm"] > cfg["max_probe_mm"] or max(px.values()) > cfg["worst_px"]:
                flag(
                    issues,
                    "PROBE_MISS",
                    name + "/" + tag,
                    "Do not promote this check to a control. Verify neighboring handles and depth.",
                    metrics=rec,
                    xyz_m=pp["xyz"],
                )
            if min(abs(t - param[0])) < 0.001:
                flag(
                    issues,
                    "PROBE_TOO_CLOSE",
                    name + "/" + tag,
                    "Reserve a check away from every fitted control.",
                    "REVIEW",
                )
        if kind == "parting" and (not spans or max(np.diff(sorted([0.0, 1.0, *spans]))) > 0.45):
            flag(
                issues,
                "PROBE_COVERAGE",
                name,
                "Reserve check points throughout this seam.",
                "REVIEW",
            )
        if mirror and not side_probe:
            flag(
                issues,
                "NO_OPPOSITE_PROBE",
                name,
                "Hold out a midspan check on the other physical side.",
                "REVIEW",
            )
        recs = inspect_images(
            r,
            dense,
            images,
            matrices,
            [k for k, v in cover.items() if len(v) >= len(ids) * 0.8],
            cfg,
            issues,
            case["photos"],
            fields,
        )
        lips = inspect_lips(r, dense, matrices, case["photos"], cfg, issues)
        reports[name] = dict(
            kind=kind,
            shape=metrics,
            controls=len(c),
            input_mm=summary(dist),
            edges=recs,
            lip_pairs=lips,
            views={k: summary(v) for k, v in cover.items()},
            status=result(issues[start:]),
        )
        jobs.append(
            dict(
                id=name,
                kind=kind,
                source=r.get("provenance", ""),
                closed=closed,
                mirror=mirror,
                max_cv=r.get("max_cv", 16),
                marks=[dict(xyz=p.tolist()) for p in pts],
                physical_y=int(np.sign(np.median(pts[:, 1]))) if mirror else 0,
            )
        )
    joints = []
    declared = set()
    for j in case.get("joints", []):
        if not all(j[k].rsplit(":", 1)[0] in paths for k in ("a", "b")):
            flag(
                issues,
                "MISSING_JOINT",
                j["a"] + "/" + j["b"],
                "Check rail IDs or unresolved endpoints.",
            )
            continue
        joints.append(join_check(j, paths, cfg, issues))
        declared.add(frozenset((j["a"], j["b"])))
    for tag, refs in endpoints.items():
        if len(refs) < 2:
            continue
        for ref in refs[1:]:
            if frozenset((refs[0], ref)) not in declared:
                joint = dict(a=refs[0], b=ref, type="corner")
                implicit.append(joint)
                joints.append(join_check(joint, paths, cfg, issues))
    if not jobs:
        flag(issues, "NO_BODY_RAILS", "network", "Add confirmed physical seams.")
    return (
        dict(
            status=result(issues),
            rails=reports,
            tracks=points,
            probes=probe_logs,
            joints=joints,
            ignored=ignored,
            issues=issues,
        ),
        dict(
            views={},
            rails=jobs,
            joints=[*case.get("joints", []), *implicit],
            tol_mm=cfg["max_point_mm"],
            max_px=cfg["worst_px"],
        ),
        paths,
    )
