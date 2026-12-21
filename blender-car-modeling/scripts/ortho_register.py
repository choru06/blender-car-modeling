"""Fit scale and two shifts to observed orthographic datums. Axes and physical identities are explicit."""

import numpy as np
from quality import check, flag, array
from photo_preflight import native_pixel


ORIENTATIONS = {
    "side": ("+x", "-z"),
    "opposite": ("-x", "-z"),
    "front": ("-y", "-z"),
    "rear": ("+y", "-z"),
    "top": ("+x", "-y"),
    "bottom": ("+x", "+y"),
}


def datums(spec):
    d = spec.get("dimensions_mm", {})
    out = {"ground": ("z", 0.0), "center_y": ("y", 0.0), "center_x": ("x", 0.0)}
    for key in (
        "length",
        "height",
        "width",
        "wheelbase",
        "front_overhang",
        "front_track",
        "rear_track",
        "front_loaded_radius",
        "rear_loaded_radius",
    ):
        if key in d:
            check(0 < float(d[key]) < 100000, key + " in mm")
    if "length" in d:
        out.update(nose=("x", -d["length"] * 0.5), tail=("x", d["length"] * 0.5))
        if "front_overhang" in d:
            front = -d["length"] * 0.5 + d["front_overhang"]
            out["front_axle"] = ("x", front)
            if "wheelbase" in d:
                check(front + d["wheelbase"] < d["length"] * 0.5, "Rear overhang must be positive")
                out["rear_axle"] = ("x", front + d["wheelbase"])
    elif "wheelbase" in d:
        check(
            spec.get("origin") == "front_axle",
            "Specify front_axle as origin for wheelbase-only registration",
        )
        out.pop("center_x")
        out.update(front_axle=("x", 0.0), rear_axle=("x", d["wheelbase"]))
    for prefix, key in (("body", "width"), ("front", "front_track"), ("rear", "rear_track")):
        if key in d:
            for suffix, sign in [("negative", -1), ("positive", 1)]:
                out[prefix + "_" + suffix] = ("y", sign * 0.5 * d[key])
    if "height" in d:
        out["roof"] = ("z", d["height"])
    for axle in ("front", "rear"):
        if axle + "_loaded_radius" in d:
            out[axle + "_hub_z"] = ("z", d[axle + "_loaded_radius"])
    for tag, p in spec.get("datums_mm", {}).items():
        check(tag not in out, "Duplicate built-in datum " + tag)
        out[tag] = array(p, (3,), tag)
    return out


def axes_for(row):
    label = row["orientation"]
    check(
        label in ORIENTATIONS,
        "Use an identified axis-aligned elevation. Exclude oblique, perspective or unknown views.",
    )
    axes = row.get("axes", ORIENTATIONS[label])
    check(
        len(axes) == 2 and all(a in ("+x", "-x", "+y", "-y", "+z", "-z") for a in axes),
        "Provide two signed axes",
    )
    check({a[1] for a in axes} == {a[1] for a in ORIENTATIONS[label]}, "Wrong axes for the physical view")
    return np.stack([np.eye(3)["xyz".index(a[1])] * (1 if a[0] == "+" else -1) for a in axes])


def fit_view(key, row, shape, known, issues, limit=2.0):
    axes = axes_for(row)
    h, w = shape
    records = []
    roles = {}
    for field in ("anchors", "checks"):
        values = row.get(field, {})
        check(isinstance(values, dict), "Use named datums for " + field)
        for tag, p in values.items():
            check(tag in known, "Unknown dimension or datum " + tag)
            check(tag not in roles, "Cannot reuse a fit datum as an independent check")
            roles[tag] = field
            datum = known[tag]
            if isinstance(datum, tuple):
                axis, value = datum
                col = axes[:, "xyz".index(axis)]
                check(any(col), "Datum " + tag + " is along the hidden axis")
                k = int(np.argmax(abs(col)))
                pairs = [(k, float(value * col[k]), float(p))]
            else:
                point = native_pixel(p, dict(row, size=[w, h]))
                uv = array(point, (2,), tag)
                pairs = [(k, float(q), float(uv[k])) for k, q in enumerate(axes @ datum)]
            for k, q, pixel in pairs:
                check(
                    np.isfinite([q, pixel]).all() and 0 <= pixel < (w, h)[k],
                    tag + " outside the original raster",
                )
                records.append(dict(name=tag, role=field, axis=k, world_mm=q, px=pixel))
    train = [r for r in records if r["role"] == "anchors"]
    held = [r for r in records if r["role"] == "checks"]
    A = np.array([[r["world_mm"] * 0.001, int(r["axis"] == 0), int(r["axis"] == 1)] for r in train])
    check(
        len(train) >= 3 and np.linalg.matrix_rank(A) == 3,
        "Provide two distinct positions along one axis and at least one on the other",
    )
    ppm, u, v = np.linalg.lstsq(A, [r["px"] for r in train], rcond=None)[0]
    check(0.1 < ppm < 1.0e6, "Incorrect axis direction or datum scale")
    P = np.zeros((3, 4))
    P[:2, :3] = ppm * axes
    P[:, 3] = [u, v, 1.0]
    for r in records:
        r["residual_px"] = r["world_mm"] * 0.001 * ppm + (u, v)[r["axis"]] - r["px"]
    if len(row.get("checks", {})) < 2 or {r["axis"] for r in held} != {0, 1}:
        flag(
            issues,
            "ORTHO_CHECKS",
            key,
            "Reserve at least two additional datums covering both axes.",
            "REVIEW",
        )
    for hrow in held:
        t = [q for q in train if q["axis"] == hrow["axis"]]
        if any(
            abs(a["world_mm"] - hrow["world_mm"]) < 0.01 and abs(a["px"] - hrow["px"]) < 0.25 for a in t
        ):
            hrow["repeated_coordinate"] = True
    distinct = [r for r in held if not r.get("repeated_coordinate")]
    if len({r["axis"] for r in distinct}) < 2:
        flag(
            issues,
            "ORTHO_REPEAT",
            key,
            "Use independent positions along both axes. A renamed coordinate supplies no new constraint.",
            "REVIEW",
        )
    scales = []
    for k in (0, 1):
        same = [r for r in records if r["axis"] == k]
        extent = np.ptp([r["px"] for r in same])
        if extent < 0.2 * (w, h)[k]:
            flag(
                issues,
                "ORTHO_SPREAD",
                key,
                "Place datums farther apart on the drawing.",
                "REVIEW",
                axis=k,
            )
        low, high = [f(same, key=lambda r: r["world_mm"]) for f in (min, max)]
        span = high["world_mm"] - low["world_mm"]
        if span > 0:
            scale = 1000 * (high["px"] - low["px"]) / span
            scales.append(scale)
            if scale <= 0 or abs(scale - ppm) * span * 0.001 > 2 * limit:
                flag(
                    issues,
                    "ORTHO_STRETCH",
                    key,
                    "Check aspect, rotation, perspective and configuration. Never fit separate horizontal and vertical scales.",
                    axis=k,
                    observed_ppm=scale,
                )
    worst = max(records, key=lambda r: abs(r["residual_px"]))
    if abs(worst["residual_px"]) > limit:
        flag(
            issues,
            "ORTHO_DATUM",
            key + "/" + worst["name"],
            "Check the physical datum, accessories, scale, handedness or perspective.",
            px=worst["residual_px"],
        )
    return P, dict(
        ppm=ppm,
        apparent_scales=scales,
        measurements=records,
        peak_px=abs(worst["residual_px"]),
        check_peak_px=max((abs(r["residual_px"]) for r in held), default=None),
        orientation=row["orientation"],
        axes=axes,
    )
