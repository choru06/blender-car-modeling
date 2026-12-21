"""Register additional views from a separately solved set of vehicle datums.

All supplementary image measurements are removed together before solving the wheel set.
Supplementary cameras cannot influence each other or supply missing checks to the core.
"""

import numpy as np
import cv2 as cv

import lens
from cabin import camera_fit
from calibration import wheel_group
from photo_data import base, flip, fold
from quality import check, flag, result, project, summary


def _source_tracks(tracks, core):
    data = {}
    for key, item in tracks.items():
        if item["role"] not in ("tie", "check"):
            continue
        obs = {oid: xy for oid, xy in item["observations"].items() if base(oid) in core}
        if obs:
            data[key] = dict(item, observations=obs)
    return data


def _collect(key, view, pose, tracks, issues):
    fit = list(view["anchors"])
    test = list(view["checks"])
    names = {g: [g + str(i) for i in range(n)] for g, n in (("tie", len(fit)), ("check", len(test)))}
    for tag, t in tracks.items():
        role = t["role"]
        if role not in ("tie", "check"):
            continue
        for oid, uv in t["observations"].items():
            if base(oid) != key:
                continue
            r = pose["validation_points"].get(tag)
            if r is None or r["photo_count"] < 3 or (role == "check" and not r.get("heldout_px")):
                flag(
                    issues,
                    "LANDMARK_UNRESOLVED",
                    key + "/" + tag,
                    "Observe this independent physical point in three core photos with depth leverage.",
                    "REVIEW",
                )
                continue
            point = np.asarray(r["xyz"]) * [1.0, flip(oid), 1.0]
            (fit if role == "tie" else test).append(np.r_[point, uv])
            names[role].append(tag + ("~" if oid.endswith("~") else ""))
    X = np.asarray(fit, float).reshape(-1, 5)
    Y = np.asarray(test, float).reshape(-1, 5)
    all_rows = np.vstack([X, Y])
    for i, row in enumerate(all_rows):
        tail = all_rows[i + 1 :]
        if np.any(np.linalg.norm(tail[:, :3] - row[:3], axis=1) < 0.001) or np.any(
            np.linalg.norm(tail[:, 3:] - row[3:], axis=1) < 1.0
        ):
            flag(
                issues,
                "LANDMARK_REUSED",
                key,
                "Remove duplicated 3D or pixel measurements. Keep check features untouched.",
            )
            break
    return X, Y, names


def _estimate(key, raw, view, X, Y, names, limits, issues):
    w, h = view["width"], view["height"]
    internal = []
    # Same normalized pinhole/robust PnP implementation as the cabin module, with
    # externally supplied distortion already removed from observations and source.
    try:
        _, q, diagnostics = camera_fit(X, dict(raw, lens_model="pinhole"), w, h, internal, key, limits)
    except (ValueError, np.linalg.LinAlgError, cv.error) as exc:
        flag(
            issues,
            "LANDMARK_UNSOLVED",
            key,
            "Use at least seven noncoplanar landmarks. Include an opening, a roof junction and points toward both ends.",
            reason=str(exc).replace("interior", "exterior"),
        )
        return None
    for d in internal:
        if d["code"].startswith("CABIN_"):
            d["code"] = d["code"].replace("CABIN_", "LANDMARK_")
            d["action"] = "Spread stable datums across the measured body in height, width and depth."
        issues.append(d)
    P = lens.matrix(q, view)
    if min(view["corners"] @ P[2, :3] + P[2, 3]) <= 0:
        flag(
            issues,
            "LANDMARK_DEPTH",
            key,
            "The vehicle envelope crosses the camera. Check the extrinsic solution.",
        )
        return None
    sub = dict(view, anchors=X, checks=Y)
    cam = lens.inspect(key, sub, q, issues, limits)
    eye = np.array(cam["matrix_world"])[:3, 3]
    if view["side"] and view["side"] * eye[1] <= 0:
        flag(
            issues,
            "CAMERA_ON_WRONG_SIDE",
            key,
            "Confirm physical Y sign. Use side 0 only for an axial view.",
        )
    cam.update(estimate=diagnostics, registration="landmarks", landmark_ids=names)
    if len({base(k) for k in names["check"]}) < limits["min_checks"]:
        flag(
            issues,
            "CHECK_COVERAGE",
            key,
            "Use independently held 3D checks. A mirrored pair still counts as one feature.",
            "REVIEW",
        )
    if len(Y):
        err = np.linalg.norm(project(P, Y[:, :3]) - Y[:, 3:], axis=1)
        cam["validation"] = summary(err)
        from vehicle_plan import fingerprint

        cam["check_samples"] = [
            dict(
                id=("xyz:" + fingerprint(list(p[:3]))[:20] if j < len(view["checks"]) else label),
                xy=p[3:],
                error_px=e,
            )
            for j, (p, label, e) in enumerate(zip(Y, names["check"], err))
        ]
        span = np.ptp(Y[:, 3:], axis=0) / [w, h]
        if np.any(span < [0.28, 0.1]):
            flag(
                issues,
                "CLUSTERED_CHECKS",
                key,
                "Distribute held controls across the visible body.",
                "REVIEW",
                relative_span=span,
            )
    return cam, P


def extend(project, views, tracks, issues):
    core = {k: v for k, v in views.items() if v.get("registration") != "landmarks"}
    check(
        core,
        "At least one wheel-supported view is required. Add supplementary shots only to a registered core.",
    )
    remaining = [k for k in views if k not in core]
    sources = {k: project["photos"][k] for k in core}
    subset = _source_tracks(tracks, core)
    # Never include a single-view tie in the reference solve.
    for k, d in list(subset.items()):
        if d["role"] == "tie" and len({base(oid) for oid in d["observations"]}) < 2:
            flag(
                issues,
                "LANDMARK_ONE_SOURCE",
                k,
                "Add additional wheel-registered source images.",
                "REVIEW",
            )
            del subset[k]
    pose, matrices = wheel_group(dict(project, photos=sources), core, subset, issues)
    pose["additional"] = {}
    for key in remaining:
        start = len(issues)
        raw = project["photos"][key]
        if raw.get("anchors") or raw.get("checks"):
            if not raw.get("datum_source"):
                flag(
                    issues,
                    "LANDMARK_PROVENANCE",
                    key,
                    "Document the independent source of numeric landmark coordinates.",
                    "REVIEW",
                )
        X, Y, names = _collect(key, views[key], pose, tracks, issues)
        solution = _estimate(key, raw, views[key], X, Y, names, pose["limits"], issues)
        if solution is not None:
            cam, P = solution
            pose["cameras"][key] = cam
            matrices.update(fold({key: P}))
        pose["additional"][key] = dict(
            local_status=result(issues[start:]),
            core_images=list(core),
            core_status=pose["status"],
            points=names,
            solved=solution is not None,
        )
    pose["status"] = result(issues)
    return pose, matrices
