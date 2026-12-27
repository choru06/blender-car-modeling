"""Comparable photo evidence for critique. This module never opens Blender."""

import hashlib
import json

import cv2 as cv
import numpy as np

from quality import check, flag, projection, write


def digest(value):
    data = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf8")).hexdigest()


def collect(spec, images, base, cams, limits):
    """Check identity in the decoded frame before allocating a renderer or running GrabCut."""
    asked = spec.get("views", list(images))
    check(isinstance(asked, list) and all(isinstance(v, str) for v in asked), "views must list photo IDs")
    issues, photos, frames, seen, locations = [], {}, {}, {}, {}
    used = set()
    for v in asked:
        if v in used:
            flag(issues, "DUPLICATE_VIEW", v, "Use each photo only once.", "REVIEW")
            continue
        used.add(v)
        check(
            v and v not in (".", "..") and not any(c in v for c in '/\\:*?"<>|\x00'), "Invalid output view name"
        )
        if v not in images or v not in cams:
            flag(issues, "VIEW_MISSING", v, "Supply both this image and its solved camera.", "REVIEW")
            continue
        cam = cams[v]
        try:
            raw = np.fromfile(base / images[v], np.uint8)
            im = cv.imdecode(raw, cv.IMREAD_COLOR) if raw.size else None
        except (OSError, cv.error):
            im = None
        if im is None:
            flag(issues, "IMAGE_UNREADABLE", v, "Restore this photo or fix its path.", "REVIEW")
            continue
        h, w = im.shape[:2]
        if (w, h) != (cam["width"], cam["height"]):
            flag(
                issues,
                "FRAME_MISMATCH",
                v,
                "Restore the registered image size and crop.",
                "REVIEW",
                actual=[w, h],
                registered=[cam["width"], cam["height"]],
            )
            continue
        check(cam["f_px"] > 0 and np.isfinite(projection(cam)).all(), f"{v}: invalid camera")
        lo, hi, _, _ = cv.minMaxLoc(cv.cvtColor(im, cv.COLOR_BGR2GRAY))
        if hi - lo < 2:
            flag(issues, "NO_IMAGE_DETAIL", v, "Use an exposed photo with visible edges.", "REVIEW")
            continue
        pixels = hashlib.sha256(im).hexdigest()
        pose = [cam["matrix_world"], cam["f_px"], cam.get("principal", [w / 2, h / 2]), w, h]
        location = tuple(np.round(np.asarray(cam["matrix_world"])[:3, 3], 6))
        if pixels in seen or location in locations:
            flag(
                issues,
                "REPEATED_EXPOSURE",
                v,
                "Use a different photo from a different position.",
                "REVIEW",
                same_as=seen.get(pixels) or locations[location],
            )
            continue
        seen[pixels] = locations[location] = v
        frames[v] = dict(pixels=pixels, camera=digest(pose))
        photos[v] = im
    if len(photos) < 2:
        flag(issues, "TOO_FEW_VIEWS", "photos", "Supply two distinct registered viewpoints.", "REVIEW")
    protocol = {k: spec.get(k) for k in ("true_mm", "paint", "zones", "major")}
    evidence = dict(frames=frames, requested=sorted(asked), limits=limits, protocol=protocol, method=1)
    return photos, evidence, issues


def blocked(dst, evidence, issues, before):
    score = dict.fromkeys(("outline_mm", "sheets", "lines_mm", "wander_mm", "missing_m", "crease_deg", "parts"))
    first = [f"{r['where']}: {r['action']}" for r in issues[:3]]
    verdict = incomparable(["unusable input"]) if before else None
    brief = dict(
        finished=False, stage="evidence", score=score, change={}, verdict=verdict, first=first, look_at=[]
    )
    report = dict(
        status="REVIEW",
        scope="Photo inputs only",
        evidence=evidence,
        issues=issues,
        brief=brief,
        missing=[],
        outline=[],
        lines=[],
        sheets=[],
        parts=[],
        creases=[],
        todo=[],
        **brief,
    )
    write(dst / "report.json", report)
    return report


def incomparable(reasons):
    return dict(keep=False, say="not comparable", reasons=reasons, worse=[], total=None)


def changes(old, evidence):
    was = old.get("evidence") or {}
    return [k for k, value in evidence.items() if value != was.get(k)]


def lost_metrics(old, score):
    return [k for k, v in old.get("score", {}).items() if v is not None and score.get(k) is None]


def coverage(shapes, sheets, strokes, tones, views, with_car, major):
    """An unobserved required check stays open even when all measured values are zero."""
    from fnmatch import fnmatchcase

    need = {}
    missing = sorted(set(views) - {r["view"] for r in shapes})
    if missing:
        need["outline"] = "No usable outline in " + ", ".join(missing[:5])
    if not sheets:
        need["sheets"] = "No sheet has enough visible paint samples"
    matched = [r["line"] for r in strokes if r["off_mm"] is not None]
    if not matched:
        need["lines"] = "No line could be matched to a photo edge"
    if major:
        check(
            isinstance(major, list) and all(isinstance(x, str) for x in major),
            "major lists required line patterns",
        )
        missing = [k for k in major if not any(fnmatchcase(n, k) for n in matched)]
        if missing:
            need["lines"] = "No photo edge for " + ", ".join(missing[:5])
    if not with_car or not tones:
        need["parts"] = (
            "Supply car for the parts check" if not with_car else "No visible non-paint panel measured"
        )
    return need
