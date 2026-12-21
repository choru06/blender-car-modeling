"""Summarize one whole-vehicle pass, group repeated symptoms and limit reruns to high-impact changes."""

from collections import defaultdict
from vehicle_plan import fingerprint
from quality import read, write, check


def priority(data):
    if data.get("status") == "PASS":
        return "confirm"
    critical = {
        "REGISTRATION_MISSING",
        "LINE_LENS_CHANGED",
        "LINE_CAMERAS",
        "REGISTRATION_REJECTED",
        "STALE_REFERENCE",
        "LINE_MANIFEST_CHANGED",
        "LINE_PHOTO_MAP",
        "LINE_NATIVE",
        "INSUFFICIENT_VIEWS",
        "STALE_REFERENCE",
        "SURFACE_BEFORE_LINES",
    }
    if any(item["code"] in critical for item in data["issues"]):
        return "source"
    return "coverage"


def summarize(plan, data, geometry, folder, previous=None):
    # No per-point dumps to the agent. Detailed evidence remains on disk.
    by_area = defaultdict(list)
    by_code = defaultdict(list)
    claimed = {}
    for k, slot in plan.get("features", {}).items():
        for inst in slot.get("instances", []):
            claimed[inst["id"]] = k
            for rid in inst.get("rails", []) + inst.get("inner", {}).get("rails", []):
                claimed[rid] = k
    bindings = data.get("bindings", {})
    for name, item in bindings.items():
        claimed[name] = item.get("family", name)
    missing = []
    for family, row in data.get("groups", {}).items():
        if row["state"] not in ("present", "absent") or (row["state"] == "present" and not row["count"]):
            by_area[row["zone"]].append(family)
            missing.append(family)
    for d in data.get("issues", []):
        loc = str(d["where"]).split("/")[0]
        key = claimed.get(loc, loc)
        if key not in by_code[d["code"]]:
            by_code[d["code"]].append(key)
    stamps = {
        name: fingerprint(dict(geometry=v, metadata=bindings.get(name)))[:16]
        for name, v in geometry.get("curves", {}).items()
    }
    old = read(previous) if previous else {}
    before = old.get("line_hashes", {})
    camera = fingerprint(geometry.get("projection", {}))[:16]
    if previous:
        check("line_hashes" in old, "Use a prior overview.json")
    changed = sorted(k for k in stamps if k in before and before[k] != stamps[k])
    added = sorted(set(stamps) - set(before))
    removed = sorted(set(before) - set(stamps))
    poses_changed = bool(previous and camera != old.get("pose_hash"))
    urgent = [
        "SURFACE_BEFORE_LINES",
        "REGISTRATION_MISSING",
        "LINE_LENS_CHANGED",
        "LINE_CAMERAS",
        "REGISTRATION_REJECTED",
        "STALE_REFERENCE",
        "IDENTITY_MISSING",
        "UNSORTED_IMAGE",
        "MIRROR_CROSSING",
        "GUIDE_WRONG_SIDE",
        "PROFILE_MISMATCH",
        "PROFILE_CHAMFER",
        "CORNER_SAMPLES",
        "DRAFT_SELF_RETURN",
        "JUNCTION_GAP",
        "INSUFFICIENT_VIEWS",
        "ZONE_NOT_REVIEWED",
        "FEATURE_UNSURVEYED",
        "MISSING_BANK",
        "GUIDE_NOT_FOUND",
        "UNFINISHED_PERIMETER",
        "UNRESOLVED_SPAN",
        "DUCT_DEPTH",
        "FOLD_UNRESOLVED",
        "NO_INDEPENDENT_REFERENCE",
        "SEAM_HOLDOUT",
        "NO_FEATURE_NETWORK",
    ]
    order = {k: i for i, k in enumerate(urgent)}
    sorted_keys = sorted(
        by_code, key=lambda code: (order.get(code, len(order)), -len(by_code[code]), code)
    )
    todo = [dict(code=k, count=len(by_code[k]), sample=by_code[k][:3]) for k in sorted_keys[:3]]
    stage = (
        "draft_all"
        if data.get("draft") and not previous
        else "verify_sources"
        if priority(data) == "source" or poses_changed
        else "complete_missing_groups"
        if missing
        else "targeted_recheck"
        if data.get("issues")
        else "user_confirmation"
    )
    small = dict(
        stage=stage,
        curves=len(stamps),
        missing={k: len(v) for k, v in by_area.items()},
        changes=dict(added=len(added), edited=len(changed), removed=len(removed), camera=poses_changed),
        next_groups=todo,
    )
    detailed = dict(
        brief=small,
        missing=by_area,
        issues=by_code,
        line_hashes=stamps,
        pose_hash=camera,
        added=added,
        edited=changed,
        removed=removed,
        note="Compare the whole vehicle first. Reinspect changed spans, their junctions, neighbors and mirrors. Any camera change invalidates dependent projections. Full verification is still mandatory before approval.",
    )
    write(folder / "overview.json", detailed)
    return small
