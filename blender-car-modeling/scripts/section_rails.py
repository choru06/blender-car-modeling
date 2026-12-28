"""Small, anchored corrections to one photographed open rail. No scene edits."""

import re
from pathlib import Path

import numpy as np

from quality import array, check, file_id, read
from rail_residual import RailResidual


def _guides(reference, feature, views):
    path = None if isinstance(reference, dict) else Path(reference)
    data = read(path) if path else reference
    root = path.parent if path else Path.cwd()
    specs = data["views"]
    names = {views} if isinstance(views, str) else set(specs if views is None else views)
    check(names <= specs.keys(), "Unknown view")

    # Reserve identities, never open a check file or pass check marks to the fitter.
    sources, reserved = {}, set()
    for k, v in specs.items():
        if v.get("use") not in ("check", "held"):
            continue
        meta = {a: v[a] for a in ("use", "sha256", "camera_frame") if a in v}
        if v.get("image"):
            reserved.add((root / v["image"]).resolve())
        if isinstance(v.get("camera"), dict):
            meta["camera"] = v["camera"]
        elif v.get("camera"):
            reserved.add((root / v["camera"]).resolve())
        sources[k] = meta

    entries = {}
    for k, v in specs.items():
        if k not in names or v.get("use") != "guide" or feature not in v.get("features", {}):
            continue
        entry = v["features"][feature]
        check("mm" not in entry and "ortho" not in v, f"{k}: use pinhole photos and per_1000")
        check(entry.get("side", "both") in ("left", "right", "both"), f"{k}: invalid side")
        entries[k] = entry
        source = dict(v)
        if isinstance(v.get("camera"), (str, Path)):
            camera = (root / v["camera"]).resolve()
            check(camera not in reserved, f"{k}: shared held camera file. Supply separate poses")
            source["camera"] = str(camera)
        image = source.pop("image", None)
        digest = v.get("sha256", "")
        check(isinstance(digest, str), f"{k}: invalid sha256")
        if image:
            photo = (root / image).resolve()
            check(photo not in reserved, f"{k}: shared held photo")
            if photo.is_file():
                actual = file_id(photo)
                check(not digest or actual == digest.lower(), f"{k}: guide photo hash changed")
                digest = actual
            else:
                source["image"] = str(photo)
        check(re.fullmatch("[0-9a-fA-F]{64}", digest), f"{k}: supply a guide photo or its sha256")
        source["sha256"] = digest
        sources[k] = source
    fit = RailResidual(dict(data, views=sources), feature)
    return fit, entries, data.get("dimensions", {})


def _bounds(dimensions, bounds_mm, entries):
    lo, hi = np.full(3, -np.inf), np.full(3, np.inf)
    check(isinstance(dimensions, dict), "Use dimensions in mm")
    dims = {}
    for key in ("width", "height", "length", "wheelbase", "front"):
        if key in dimensions:
            x = array(dimensions[key], (), key).item()
            check(x >= 0 if key == "front" else x > 0, f"Invalid {key} in mm")
            dims[key] = x
    if "width" in dims:
        hi[1] = dims["width"] / 2
        lo[1] = -hi[1]
    sides = {e.get("side", "both") for e in entries.values()} - {"both"}
    check(len(sides) <= 1, "Guide sides disagree. Use one photographed side")
    if "left" in sides:
        hi[1] = 0
    if "right" in sides:
        lo[1] = 0
    if "height" in dims:
        lo[2], hi[2] = 0, dims["height"]
    if "length" in dims:
        check("front" in dims and "wheelbase" in dims, "Need front and wheelbase with length")
        lo[0] = -dims["front"] - dims["wheelbase"] / 2
        hi[0] = lo[0] + dims["length"]
        check(hi[0] >= dims["wheelbase"] / 2, "Invalid axle dimensions")
    if bounds_mm is not None:
        a, b = array(bounds_mm, (2, 3), "bounds_mm")
        lo, hi = np.maximum(lo, a), np.minimum(hi, b)
        check((lo <= hi).all(), "Inconsistent bounds_mm")
    return lo, hi


def _modes(base, lengths, fixed, axes, count, travel, smooth):
    """Windowed harmonics vanish with zero slope at each end of a free span."""
    for a, b in zip(fixed, fixed[1:]):
        if b == a + 1:
            continue
        h = lengths[a:b]
        theta = np.pi * np.cumsum(h)[:-1] / h.sum()
        spacing = (h[1:] + h[:-1]) / 2
        for order in range(1, min(count, b - a - 1) + 1):
            u = np.r_[0., np.sin(theta) * np.sin(order * theta), 0.]
            u /= np.max(abs(u))
            # Penalize change in curvature, not the artist's existing crown.
            bend = np.diff(np.diff(u) / h) / spacing
            curvature = np.sqrt(np.average(bend ** 2, weights=spacing))
            amplitude = travel / np.hypot(1., smooth ** 2 * curvature)
            for axis in axes:
                mode = np.zeros_like(base)
                mode[a:b + 1, axis] = amplitude * u
                yield mode


def _intersects(points):
    """Test 3D segments, including an endpoint landing inside a non-adjacent span."""
    delta = np.diff(points, axis=0)
    if ((delta > 0).all(0) | (delta < 0).all(0)).any():
        return False
    unit = delta / np.linalg.norm(delta, axis=1, keepdims=True)
    if (np.linalg.norm(unit[:-1] + unit[1:], axis=1) < 1.e-8).any():
        return True
    tol = 1.e-6  # mm
    lo = np.minimum(points[1:], points[:-1])
    hi = np.maximum(points[1:], points[:-1])

    def dot(a, b):
        return np.einsum("ij,ij->i", a, b)

    # Sweep along the longest axis. Closest points are an endpoint against
    # the other segment or the internal closest points of two skew lines.
    k = np.argmax(np.ptp(points, axis=0))
    order = np.argsort(lo[:, k])
    active = set()
    for i in order:
        active = {j for j in active if hi[j, k] >= lo[i, k] - tol}
        ids = [j for j in active if abs(i - j) > 1]
        active.add(i)
        if not ids:
            continue
        j = np.asarray(ids)
        j = j[((lo[i] <= hi[j] + tol) & (lo[j] <= hi[i] + tol)).all(1)]
        if not len(j):
            continue
        u, v = np.broadcast_to(delta[i], (len(j), 3)), delta[j]
        w = points[j] - points[i]
        for x, e in ((w, u), (w + v, u), (-w, v), (u - w, v)):
            t = np.clip(dot(x, e) / dot(e, e), 0, 1)
            if (np.linalg.norm(x - t[:, None] * e, axis=1) <= tol).any():
                return True
        n = np.cross(u, v)
        den = dot(n, n)
        s = dot(np.cross(w, v), n)
        t = dot(np.cross(w, u), n)
        interior = (den > 0) & (s > 0) & (s < den) & (t > 0) & (t < den)
        if (interior & (abs(dot(w, n)) <= tol * np.sqrt(den))).any():
            return True
    return False


def refine_rail(reference, feature, points_mm, *, views=None, axes="Z", anchors=(),
                modes=2, max_move_mm=10., smooth_mm=250., bounds_mm=None):
    """Return (candidate_mm, info) or (original, refusal). See references/section-rails.md."""
    check(isinstance(feature, str) and feature.strip(), "Name the rail feature")
    base = array(points_mm, (None, 3), "points_mm")
    lengths = np.linalg.norm(np.diff(base, axis=0), axis=1)
    check(len(base) >= 3 and (lengths > 1e-8).all() and np.linalg.norm(base[0] - base[-1]) > 1e-8,
          "Use an open rail with at least three separated stations")
    check(isinstance(axes, str) and axes and len(set(axes)) == len(axes) and set(axes) <= set("XYZ"),
          "Choose distinct axes from XYZ")
    axes = ["XYZ".index(a) for a in axes]
    check(type(modes) is int and 1 <= modes <= 3, "Choose 1 to 3 modes per span and axis")
    travel = array(max_move_mm, (), "max_move_mm").item()
    smooth = array(smooth_mm, (), "smooth_mm").item()
    check(travel > 0 and smooth > 0 and not isinstance(max_move_mm, bool) and not isinstance(smooth_mm, bool),
          "Use positive max_move_mm and smooth_mm")
    fixed = {0, len(base) - 1}
    for i in anchors:
        check(isinstance(i, (int, np.integer)) and not isinstance(i, bool) and 0 <= i < len(base),
              "Use zero-based anchor indices")
        fixed.add(int(i))

    fit, entries, dimensions = _guides(reference, feature, views)
    lo, hi = _bounds(dimensions, bounds_mm, entries)

    def reject(reason, **extra):
        return points_mm, dict(accepted=False, views=list(entries), reason=reason, **extra)

    if len(entries) < 2:
        return reject("Need at least two independent guides")
    if ((base < lo) | (base > hi)).any():
        return reject("Initial rail outside hard dimensions")
    # Retain measured extrema even if an inward move would still fit in the box.
    contact = ((base == lo) | (base == hi))[:, axes].any(axis=1)
    fixed.update(np.flatnonzero(contact).tolist())
    if len(fixed) == len(base):
        return reject("All stations locked")
    try:
        before = fit.by_view(base)
    except ValueError as exc:
        return reject(str(exc))
    missing = {k: np.flatnonzero(~np.isfinite(r)).tolist()
               for k, r in before.items() if not np.isfinite(r).all()}
    if missing:
        return reject("Missing scan on initial rail", missing=missing)

    fixed = sorted(fixed)
    field_count = len(axes) * np.minimum(modes, np.diff(fixed) - 1).sum()
    if field_count > sum(map(len, before.values())):
        return reject("More modes than scans. Split the rail or reduce axes or modes")
    # Leave space for rounding when a saturated displacement is added to XYZ.
    limit = travel - 4 * np.spacing(max(travel, abs(base).max()))
    if limit <= 0:
        return reject("Travel below coordinate precision")
    fields = list(_modes(base, lengths, fixed, axes, modes, limit, smooth))
    candidate, info = fit.propose(base, fields, max_move_mm=limit)
    if not info["accepted"]:
        return reject(info["reason"])
    if ((candidate < lo) | (candidate > hi)).any():
        return reject("Proposal outside hard dimensions")
    change = np.diff(candidate - base, axis=0)
    slope = np.linalg.norm(change, axis=1) / lengths
    if slope.max() > .15:
        return reject("Abrupt change in segment direction or length")
    if _intersects(candidate):
        return reject("Rail segments intersect. Check the return or split at the corner")

    # One well-covered span must not hide a neighbouring span resting on a single mark.
    active = np.flatnonzero(info["coefficients"])
    after = fit.by_view(candidate)
    individual = []
    try:
        if len(active) > 1:
            for i in active:
                prediction = fit.by_view(base + fields[i] * info["coefficients"][i])
                if any(not np.isfinite(r).all() for r in prediction.values()):
                    return reject("Missing scan in individual mode")
                individual.append(prediction)
    except ValueError as exc:
        return reject(str(exc))
    regressions = {}
    for k, r in after.items():
        old_branch, new_branch = (fit._branches(p, k) for p in (base, candidate))
        if ((old_branch is None) != (new_branch is None)
                or old_branch is not None and any(a.isdisjoint(b) for a, b in zip(old_branch, new_branch))):
            return reject(f"{k}: projected support changed. Split the rail at the turn")
        entry = entries[k]
        axis = 0 if entry["edge"] in ("up", "down") else 1
        scans = np.asarray(entry["mark"], float)[:, axis]

        def count_moving(values):
            return len(np.unique(scans[abs(values - before[k]) >= .01]))

        if count_moving(r) < 2 * len(active) or any(count_moving(v[k]) < 2 for v in individual):
            return reject(f"{k}: too few distinct moving scans for {len(active)} modes")
        old, new = info["rms"][k]
        if old <= .25 or old - max(new, info["cross_rms"][k]) < .01:
            return reject(f"{k}: insufficient improvement above trace noise")
        loss = abs(r) - abs(before[k])
        worst = int(loss.argmax())
        if loss[worst] > max(1., .25 * float(entry.get("per_1000", 0))):
            return reject(f"{k}: local regression at mark {worst}")
        if loss[worst] > 1e-8:
            regressions[k] = [dict(mark=int(i), before=float(before[k][i]), after=float(r[i]))
                              for i in np.argsort(-loss) if loss[i] > 1e-8]
    return candidate, dict(info, views=list(entries), anchors=fixed, worse=regressions,
                           max_slope_change=float(slope.max()))
