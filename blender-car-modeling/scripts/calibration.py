"""Reject unobservable camera and body geometry before committing to curves."""

import numpy as np
import lens
from joint_fit import bundle
from quality import check, result, flag, intersect, project, summary, rms
from photo_data import base, fold

DEFAULTS = dict(
    noise_px=1.0,
    wheel_px=3.0,
    check_px=4.0,
    worst_px=8.0,
    min_angle_deg=14.0,
    max_sigma_mm=15.0,
    max_focal_fraction=0.055,
    max_check_spread_mm=20.0,
    max_point_mm=6.0,
    gap_mm=2.0,
    tangent_deg=4.0,
    max_jump_deg=9.0,
    max_chord_mm=350.0,
    max_control_ratio=6.0,
    min_checks=4,
    max_probe_mm=8.0,
    min_edge_fraction=0.65,
    min_opposite_fraction=0.55,
)


def policy(raw):
    check(
        not set(raw) - set(DEFAULTS),
        "Unknown limit(s): " + str(sorted(set(raw) - set(DEFAULTS))),
    )
    limits = {**DEFAULTS, **raw}
    for k, v in limits.items():
        check(np.isfinite(v) and v > 0, "Limit must be finite and positive: " + k)
    check(
        0 < limits["min_angle_deg"] < 90
        and limits["min_checks"] >= 3
        and limits["worst_px"] >= limits["check_px"],
        "Invalid check limits",
    )
    return limits


def quality_point(key, obs, matrices, limits, issues, leave_out=True):
    where = key
    distinct = sorted(set(map(base, obs)))
    if len(distinct) < 2:
        flag(
            issues,
            "ONE_PHYSICAL_VIEW",
            where,
            "Add a different camera. Opposite-side points in one image are not another photograph.",
            "REVIEW",
        )
    try:
        p, info = intersect(matrices, obs, limits["noise_px"])
    except (ValueError, np.linalg.LinAlgError) as exc:
        flag(
            issues,
            "DEPTH_UNSOLVED",
            where,
            "Inspect camera pose, point labels and baseline.",
            reason=str(exc),
        )
        return None
    if info["angle_deg"] < limits["min_angle_deg"] or info["sigma_mm"] > limits["max_sigma_mm"]:
        flag(
            issues,
            "WEAK_DEPTH",
            where,
            "Use an oblique view with greater angular separation.",
            "REVIEW",
            angle_deg=info["angle_deg"],
            sigma_mm=info["sigma_mm"],
        )
    if (
        max(info["errors_px"].values()) > limits["worst_px"]
        or rms(list(info["errors_px"].values())) > limits["check_px"]
    ):
        flag(
            issues,
            "RAY_MISMATCH",
            where,
            "Verify that all controls identify the same physical point.",
            errors_px=info["errors_px"],
        )
    withheld = {}
    drifts = []
    if leave_out:
        for name in distinct:
            others = {k: v for k, v in obs.items() if base(k) != name}
            if len(set(map(base, others))) < 2:
                continue
            try:
                test, s = intersect(matrices, others, limits["noise_px"])
                if s["angle_deg"] < limits["min_angle_deg"] or s["sigma_mm"] > limits["max_sigma_mm"]:
                    continue
                drifts.append(1000 * np.linalg.norm(test - p))
                for k, uv in obs.items():
                    if base(k) == name:
                        withheld[k] = float(np.linalg.norm(project(matrices[k], test) - uv))
            except (ValueError, np.linalg.LinAlgError):
                continue
    if withheld:
        err = summary(list(withheld.values()))
        if err["rms"] > limits["check_px"] or err["maximum"] > limits["worst_px"]:
            flag(
                issues,
                "HELD_VIEW_MISS",
                where,
                "Inspect the withheld camera and correspondence. Leave both sides of the photo out together.",
                errors_px=withheld,
            )
        if max(drifts) > limits["max_check_spread_mm"]:
            flag(
                issues,
                "VIEW_DEPENDENT_DEPTH",
                where,
                "Depth changes with the view subset. Add independent depth references.",
                mm=max(drifts),
            )
    info.update(
        xyz=p,
        heldout_px=withheld,
        photo_count=len(distinct),
        max_shift_mm=max(drifts, default=None),
    )
    return info


def validate_settings(project, issues):
    c = project["car"]
    if not c.get("source") or not c.get("box_policy"):
        flag(
            issues,
            "SPEC_PROVENANCE",
            "car",
            "Identify the trim, dimension source and exclusions.",
            "REVIEW",
        )
    for axle in ("front", "rear"):
        a = c[axle]
        if a.get("basis") not in ("measured", "calibrated"):
            flag(
                issues,
                "APPROXIMATE_WHEEL",
                axle,
                "Confirm loaded radius, rim lip, hub and face offsets.",
                "REVIEW",
            )
    if len(project["photos"]) < 3:
        flag(
            issues,
            "TOO_FEW_PHOTOS",
            "project",
            "Provide at least three distinct views for leave-one-camera-out tests.",
            "REVIEW",
        )


def calibrate(project, views, tracks, issues):
    if any(v.get("registration") == "landmarks" for v in views.values()):
        from exterior_pose import extend

        return extend(project, views, tracks, issues)
    return wheel_group(project, views, tracks, issues)


def wheel_group(project, views, tracks, issues):
    c = project["car"]
    cfg = policy(project.get("limits", {}))
    validate_settings(project, issues)
    raw = {}
    init = {}
    starts = {}
    reuse = {}
    reused = []
    from vehicle_plan import fingerprint
    from quality import file_id

    engine = file_id(lens.__file__)
    for name, v in views.items():
        stamp = fingerprint(
            [
                engine,
                c,
                v["width"],
                v["height"],
                v["side"],
                v["principal"],
                v.get("fixed_f"),
                v["wheels"],
                v.get("_digest"),
            ]
        )
        rec = v.get("_wheel_seed", {})
        if rec.get("key") == stamp and rec.get("digest") == fingerprint(rec.get("values")):
            q = np.asarray(rec["values"]["q"], float)
            stats = rec["values"]["stats"]
            reused.append(name)
        else:
            q, stats = lens.solve(c, v, False)
        val = dict(q=q, stats=stats)
        reuse[name] = dict(key=stamp, values=val, digest=fingerprint(val))
        starts[name] = stats
        raw[name] = lens.camera(q, v)
        if stats["box_spread_px"] > cfg["worst_px"]:
            flag(
                issues,
                "AMBIGUOUS_POSE",
                name,
                "Plausible wheel poses disagree. Provide focal metadata or another baseline.",
                "REVIEW",
                box_spread_px=stats["box_spread_px"],
            )
        if not stats["converged"]:
            flag(
                issues,
                "WHEEL_SOLVER",
                name,
                "Wheel fit did not converge. Review the rim and camera.",
            )
        init[name] = lens.solve(c, v, True, q)[0] if len(v["anchors"]) or "box" in v else q
    poses, joint = bundle(views, init, tracks, cfg["noise_px"])
    if not joint["converged"]:
        flag(
            issues,
            "FIT_DID_NOT_CONVERGE",
            "project",
            "Fix conflicting constraints before re-running.",
        )
    cameras = {}
    for name, v in views.items():
        q = poses[name]
        cameras[name] = lens.inspect(name, v, q, issues, cfg)
        sigma = joint["uncertainty"][name]["focal_fraction"]
        if sigma > cfg["max_focal_fraction"]:
            flag(
                issues,
                "FOCAL_UNCERTAIN",
                name,
                "Calibrate the lens or add another camera and depth-spanning tie points.",
                "REVIEW",
                sigma_fraction=sigma,
            )
        if v["side"] * cameras[name]["matrix_world"][1][3] <= 0:
            flag(
                issues,
                "CAMERA_ON_WRONG_SIDE",
                name,
                "Check sign of Y and horizontal flipping.",
            )
    matrices = fold({key: lens.matrix(q, views[key]) for key, q in poses.items()})
    details = {}
    evals = {key: [] for key in views}
    for tag, t in tracks.items():
        if t["role"] not in ("tie", "check"):
            continue
        record = quality_point(tag, t["observations"], matrices, cfg, issues, t["role"] == "check")
        if not record:
            continue
        details[tag] = dict(record, role=t["role"])
        if t["role"] == "check":
            for oid, e in record["heldout_px"].items():
                evals[base(oid)].append((tag, e, t["observations"][oid], oid.endswith("~")))
            if not record["heldout_px"]:
                flag(
                    issues,
                    "NO_WITHHELD_VIEW",
                    tag,
                    "Use three or more independent viewpoints for check points.",
                    "REVIEW",
                )
    for name, v in views.items():
        known = v["checks"]
        errors = list(np.linalg.norm(lens.pixel(matrices[name], known[:, :3]) - known[:, 3:], axis=1))
        coords = list(known[:, 3:])
        samples = [
            dict(id="xyz:" + fingerprint(list(a[:3]))[:20], xy=a[3:], error_px=e)
            for a, e in zip(known, errors)
        ]
        for tag, val, uv, reflected in evals[name]:
            errors.append(val)
            coords.append(uv)
            samples.append(dict(id=tag + ("~" if reflected else ""), xy=uv, error_px=val))
        cameras[name]["check_samples"] = samples
        if len(known) + len(set(item[0] for item in evals[name])) < cfg["min_checks"]:
            flag(
                issues,
                "CHECK_COVERAGE",
                name,
                "Add reserved points around the nose, roof, tail and lower body.",
                "REVIEW",
            )
        if errors:
            cameras[name]["validation"] = summary(errors)
            if rms(errors) > cfg["check_px"] or max(errors) > cfg["worst_px"]:
                flag(
                    issues,
                    "VIEW_REJECTED",
                    name,
                    "Replace or recalibrate this view before using it for the body.",
                    px=summary(errors),
                )
            span = np.ptp(coords, axis=0) / [v["width"], v["height"]]
            if span[0] < 0.28 or span[1] < 0.10:
                flag(
                    issues,
                    "CLUSTERED_CHECKS",
                    name,
                    "Distribute check points across the measured body.",
                    "REVIEW",
                    relative_span=span,
                )
    return dict(
        status=result(issues),
        cameras=cameras,
        wheel_only=raw,
        starts=starts,
        bundle=joint,
        validation_points=details,
        wheel_seeds=reuse,
        reused_wheels=reused,
        limits=cfg,
    ), matrices
