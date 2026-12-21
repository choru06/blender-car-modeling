"""Compare independent check evidence in the same original pixel coordinate frame."""

from collections import Counter
import numpy as np
from quality import flag, rms, array, result
from vehicle_plan import fingerprint


def _frame(raw, sha):
    group = raw.get("exposure_id") or sha
    hint = raw.get("registration_hint", {})
    if group == sha:
        return group, np.eye(3), 1.0
    if raw.get("distortion") is not None or hint.get("mirrored") or "from_reference" not in hint:
        return group, None, None
    try:
        t = array(hint["from_reference"], (2, 3), "crop transform")
        m = t[:, :2]
        s = np.linalg.svd(m, compute_uv=False)
        if s[-1] <= 0.01 or s[0] > 100 or np.linalg.det(m) <= 0 or s[0] / s[-1] > 1.01:
            return group, None, None
        return group, np.linalg.inv(np.vstack([t, [0, 0, 1]])), float(np.sqrt(np.linalg.det(m)))
    except (TypeError, ValueError, np.linalg.LinAlgError):
        return group, None, None


def _span(raw):
    if raw.get("body_xyxy"):
        b = np.asarray(raw["body_xyxy"], float)
        return "body_long_side", float(max(b[2:] - b[:2]))
    near = {}
    for i, w in enumerate(raw.get("wheels", [])):
        if w.get("side", raw.get("side")) != raw.get("side"):
            continue
        k = w.get("axle", ("front", "rear")[i] if i < 2 else None)
        near[k] = w["hub"]
    if "front" in near and "rear" in near:
        return "near_hub_span", float(np.linalg.norm(np.subtract(near["front"], near["rear"])))
    return None, None


def describe(raw, cam, sha):
    group, back, scale = _frame(raw, sha)
    source = cam.get("check_samples", [])
    obs = {}
    for row in source:
        p = np.r_[row["xy"], 1.0]
        if back is not None:
            p = back @ p
        obs[row["id"]] = dict(xy=p[:2], error_px=row["error_px"] / (scale or 1.0))
    errors = [r["error_px"] for r in source]
    k, span = _span(raw)
    native = rms(errors) if errors else None
    reference = rms([v["error_px"] for v in obs.values()]) if obs and back is not None else None
    return dict(
        source=sha,
        exposure=group,
        scale=scale,
        raw_rms_px=native,
        reference_rms_px=reference,
        span_basis=k,
        span_px=span,
        rms_per_1000=native * 1000 / span if native is not None and span and span > 1 else None,
        observations=obs,
        mode=raw.get("registration", "wheels"),
        intrinsic_frame=fingerprint(raw.get("distortion")),
        frame=raw.get("frame", "unknown"),
    )


def compare(old, new):
    before = {v["exposure"]: (k, v) for k, v in old.items()}
    rows = {}
    for name, r in new.items():
        prior = before.get(r["exposure"])
        if not prior:
            rows[name] = dict(status="NEW_VIEW")
            continue
        k, p = prior
        changed = p["source"] != r["source"]
        if (
            r.get("scale") is None
            or p.get("scale") is None
            or p["intrinsic_frame"] != r["intrinsic_frame"]
        ):
            rows[name] = dict(status="NO_COMMON_FRAME", previous=k)
            continue
        a, b = p["observations"], r["observations"]
        both = sorted(set(a) & set(b))
        tolerance = max(1.0, 0.8 / max(0.01, min(r["scale"], p["scale"]))) if changed else 0.0001
        good = [i for i in both if np.linalg.norm(np.subtract(a[i]["xy"], b[i]["xy"])) <= tolerance]
        delta = dict(
            previous=k,
            matched=len(good),
            lost=sorted(set(a) - set(b)),
            new=sorted(set(b) - set(a)),
            remeasured=sorted(set(both) - set(good)),
            changed_raster=changed,
            changed_method=r["mode"] != p["mode"],
        )
        if not good:
            rows[name] = dict(delta, status="NO_COMMON_CHECKS")
            continue
        x, y = (rms([d[i]["error_px"] for i in good]) for d in (a, b))
        difference = y - x
        status = "WORSE" if difference > 0.05 else "BETTER" if difference < -0.05 else "STABLE"
        # Dropping a bad sample must never be reported as a full-view improvement.
        if len(good) < 3 or delta["lost"] or delta["remeasured"] or delta["new"]:
            status = "CHECK_SET_CHANGED"
        rows[name] = dict(
            delta, status=status, before_reference_px=x, after_reference_px=y, delta_px=difference
        )
    missing = sorted(
        k for k, p in old.items() if not any(v["exposure"] == p["exposure"] for v in new.values())
    )
    return dict(
        views=rows,
        removed=missing,
        counts=dict(Counter(v["status"] for v in rows.values())),
        note="Like-for-like held checks in original exposure pixels. Changes below 0.05 px are displayed as stable, never an approval rule.",
    )


def report_views(case, pose, hashes, prior, issues):
    views = {}
    for name, cam in pose["cameras"].items():
        raw = case["photos"][name]
        # Synthetic projects with no image have no cross-file exposure identity by default.
        source = hashes.get(name) or fingerprint([name, raw.get("size"), raw.get("image")])
        row = describe(raw, cam, source)
        views[name] = row
        if row["scale"] is None and raw.get("exposure_id"):
            flag(
                issues,
                "CROP_MAPPING_UNKNOWN",
                name,
                "Verify the original-to-crop mapping before comparing scores.",
                "REVIEW",
            )
        if row["scale"] and row["scale"] < 0.999 and row["observations"]:
            vals = [v["error_px"] for v in row["observations"].values()]
            limits = pose["limits"]
            if rms(vals) > limits["check_px"] or max(vals) > limits["worst_px"]:
                flag(
                    issues,
                    "REFERENCE_SCALE_MISS",
                    name,
                    "The downscaled copy hides a residual in the original exposure. Check the original.",
                    "REVIEW",
                    original_rms_px=rms(vals),
                )
        cam["scale_check"] = {
            k: row[k] for k in ("raw_rms_px", "reference_rms_px", "span_basis", "span_px", "rms_per_1000")
        }
    pose["status"] = result(issues)
    diffs = compare(prior.get("view_quality", {}), views) if prior else None
    return views, diffs


def compact(data):
    rows = data["view_quality"]
    counts = Counter(x["code"] for x in data["issues"])
    worst = sorted(
        [(k, v["reference_rms_px"]) for k, v in rows.items() if v["reference_rms_px"] is not None],
        key=lambda r: -r[1],
    )[:3]
    brief = dict(
        poses=len(rows),
        reused_wheels=len(data["pose"]["reused_wheels"]),
        worst_reference_px={k: round(v, 2) for k, v in worst},
        problems=dict(counts.most_common(3)),
    )
    if data.get("progress"):
        p = data["progress"]
        brief.update(
            changes=p["counts"],
            worse=[k for k, v in p["views"].items() if v["status"] == "WORSE"][:3],
            removed=p["removed"][:3],
        )
    if data["status"] != "PASS":
        brief["next"] = (
            "Firstpass for provisional geometry. Resolve only the affected views before the next complete audit."
        )
    return brief
