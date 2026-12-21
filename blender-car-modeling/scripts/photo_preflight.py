"""One pass over input errors before any pose or bundle solve. No evidence is inferred."""

from collections import Counter, defaultdict
import copy, math
import lens
from quality import flag, write, read, file_id, valid_name, result
from photo_frames import independent_groups


def vector(v, n):
    return (
        isinstance(v, (tuple, list))
        and len(v) == n
        and all(type(x) in (int, float) and math.isfinite(x) for x in v)
    )


def pixel(v, size):
    return vector(v, 2) and all(0 <= x < edge for x, edge in zip(v, size))


def native_pixel(p, photo):
    """Convert only explicitly labelled display coordinates. No automatic mirror or EXIF change."""
    if not isinstance(p, dict) or "crop" not in p:
        return p
    m = photo.get("crops", {}).get(p["crop"])
    if not isinstance(m, dict):
        raise ValueError("Missing crop transform")
    box = m.get("xyxy")
    display = m.get("size")
    if not (vector(box, 4) and vector(display, 2) and min(display) > 0 and pixel(p.get("xy"), display)):
        raise ValueError("Supply crop xyxy, displayed size and an in-frame xy point")
    l, t, r, b = box
    w, h = photo["size"]
    if not (0 <= l < r <= w and 0 <= t < b <= h):
        raise ValueError("Crop leaves the native image")
    u, v = p["xy"]
    return [l + u * (r - l) / display[0], t + v * (b - t) / display[1]]


def expand_marks(raw, photos, issues, where, paired=False):
    """Use physical sides. A pair is never assumed from the shape of a malformed array."""
    out = {}
    if not isinstance(raw, dict) or not raw:
        flag(issues, "EMPTY_MARKS", where, "Provide observed pixels tagged by camera ID.")
        return out
    for oid, value in raw.items():
        key = oid.removesuffix("~")
        location = where + "." + oid
        if key not in photos:
            flag(issues, "UNKNOWN_VIEW", location, "Match the camera key, including its original ID.")
            continue
        size = photos[key].get("size")
        if not vector(size, 2):
            continue
        if (
            paired
            and not oid.endswith("~")
            and isinstance(value, list)
            and len(value) == 2
            and not vector(value, 2)
        ):
            value = {"direct": value[0], "opposite": value[1]}
        if isinstance(value, dict) and "crop" not in value:
            if (
                oid.endswith("~")
                or not value
                or set(value) - {"direct", "opposite"}
                or all(p is None for p in value.values())
            ):
                flag(
                    issues,
                    "SIDE_FIELDS",
                    location,
                    "Use direct and/or opposite under one base camera ID. Omit hidden sides.",
                )
                continue
            entries = [
                (key + ("~" if k == "opposite" else ""), p) for k, p in value.items() if p is not None
            ]
        else:
            entries = [(oid, value)]
        for dest, p in entries:
            try:
                p = native_pixel(p, photos[key])
            except (TypeError, AttributeError, KeyError, ValueError) as e:
                flag(issues, "CROP_TRANSFORM", where + "." + dest, str(e))
                continue
            if dest in out:
                flag(
                    issues,
                    "DUPLICATE_SIDE",
                    where + "." + dest,
                    "Keep only one observed point for this physical side.",
                )
            elif not vector(p, 2):
                flag(
                    issues,
                    "PIXEL_SHAPE",
                    where + "." + dest,
                    'Use [x,y]. For only the opposite side write "'
                    + key
                    + '~": [x,y]. Ordered pairs require pair_order=direct_opposite.',
                )
            elif not pixel(p, size):
                flag(
                    issues,
                    "PIXEL_BOUNDS",
                    where + "." + dest,
                    "Use coordinates in the original, unrotated raster.",
                    size=size,
                )
            else:
                out[dest] = p
    return out


def part_error(node, photo, targets):
    part = node.get("part")
    if not part:
        return None
    versions = photo.get("parts", {})
    expected = node.get("part_version") or targets.get(part)
    actual = versions.get(part) if isinstance(versions, dict) else None
    if part in targets and expected != targets[part]:
        return "Declared feature revision conflicts with the target."
    if not expected or actual != expected:
        return f"Match {part} to the target revision. Expected {expected!r}, observed {actual!r}. Keep shared landmarks only."
    return None


def _camera(key, v, mode, issues):
    where = "photos." + key
    size = v.get("size")
    if not vector(size, 2) or not all(type(n) is int and 64 <= n <= 65536 for n in size):
        flag(issues, "PHOTO_SIZE", where, "Specify [width,height] in original pixels.")
        return
    if "principal" in v and not vector(v["principal"], 2):
        flag(issues, "PRINCIPAL_SHAPE", where + ".principal", "Use [cx,cy] in original pixels.")
    if "f_px" in v and (not vector([v["f_px"]], 1) or v["f_px"] <= 0):
        flag(issues, "FOCAL_VALUE", where + ".f_px", "Provide a positive focal length in pixels.")
    if v.get("frame") not in ("full", "calibrated") or (
        v.get("frame") == "calibrated" and "principal" not in v
    ):
        flag(
            issues,
            "CROP_UNKNOWN",
            where,
            "Use provisional framing for a draft only. Verify the crop before approval.",
            "REVIEW",
        )
    if v.get("frame") == "full" and v.get("page_candidate") and not v.get("frame_basis"):
        flag(
            issues,
            "PAGE_UNRESOLVED",
            where,
            "Resolve the printed border before treating the full raster as a sensor frame.",
            "REVIEW",
        )
    if "parts" in v and (
        not isinstance(v["parts"], dict)
        or not all(isinstance(k, str) and isinstance(x, str) and x for k, x in v["parts"].items())
    ):
        flag(
            issues, "PART_MAP", where + ".parts", "Use a mapping of component names to verified versions."
        )
    if "body_xyxy" in v:
        box = v["body_xyxy"]
        if not vector(box, 4) or not (
            0 <= box[0] < box[2] <= size[0] and 0 <= box[1] < box[3] <= size[1]
        ):
            flag(
                issues,
                "BODY_BOX",
                where + ".body_xyxy",
                "Give a visible body rectangle in original pixels. Omit it if the car is clipped.",
            )
    for name in ("anchors", "checks"):
        for i, row in enumerate(v.get(name, [])):
            if not vector(row, 5) or not pixel(row[-2:], size):
                flag(
                    issues,
                    "DATUM_ROW",
                    f"{where}.{name}[{i}]",
                    "Use [X_m,Y_m,Z_m,x_px,y_px] with an in-frame observation.",
                )
    if v.get("registration", "wheels") == "landmarks":
        if v.get("wheels"):
            flag(issues, "MIXED_POSE", where, "Separate wheel and supplementary landmark observations.")
        return
    if v.get("side") not in (-1, 1):
        flag(issues, "SIDE_REQUIRED", where, "Use the physical near Y sign, -1 or +1.")
    tag = v.get("rim_review")
    if tag is not None and (not isinstance(tag, dict) or tag.get("status") != "verified"):
        flag(
            issues,
            "RIM_UNVERIFIED",
            where + ".rim_review.status",
            "Inspect the actual metal boundary and disk. Only verified means measured. Pending and inspected remain unresolved.",
            "REVIEW",
        )
    if mode == "rimhint" or (
        mode in ("auto", "firstpass") and "wheel_seeds" in v and not v.get("wheels")
    ):
        for axle in ("front", "rear"):
            seed = (v.get("wheel_seeds") or {}).get(axle, {})
            q = seed.get("hint") if isinstance(seed, dict) else None
            if not vector(q, 3) or not pixel(q[:2], size) or not 20 <= q[2] <= min(size) * 0.6:
                flag(
                    issues,
                    "RIM_SEED",
                    where + ".wheel_seeds." + axle,
                    "Use [cap_x,cap_y,metal_radius_px].",
                )
        return
    wheels = v.get("wheels")
    if not isinstance(wheels, list) or not 2 <= len(wheels) <= 4:
        flag(
            issues,
            "WHEEL_COUNT",
            where,
            "Measure the two near wheels or explicitly use a supplementary view.",
        )
        return
    keys = set()
    for i, w in enumerate(wheels):
        loc = f"{where}.wheels[{i}]"
        if not isinstance(w, dict):
            flag(issues, "WHEEL_RECORD", loc, "Specify axle, hub and rim.")
            continue
        axle = w.get("axle", ("front", "rear", None, None)[i])
        side = w.get("side", v.get("side"))
        if axle not in ("front", "rear") or side not in (-1, 1) or (axle, side) in keys:
            flag(issues, "AXLE_ID", loc, "Specify each axle and side once.")
        else:
            keys.add((axle, side))
        if not pixel(w.get("hub"), size):
            flag(issues, "HUB_PIXEL", loc + ".hub", "Use one [x,y] cap center.")
        for part in ("rim", "tyre"):
            pts = w.get(part, [])
            if not isinstance(pts, list):
                flag(issues, "WHEEL_PIXELS", loc + "." + part, "Use a list of measured pixel pairs.")
                continue
            for j, p in enumerate(pts):
                if not pixel(p, size):
                    flag(
                        issues, "WHEEL_PIXELS", f"{loc}.{part}[{j}]", "Expected an in-frame [x,y] sample."
                    )


def normalize(case, root, mode="auto"):
    cfg = copy.deepcopy(case)
    issues = []
    if cfg.get("mode") == "cabin":
        flag(
            issues,
            "CABIN_PREFLIGHT",
            "mode",
            "Use photos with the cabin schema for interior datums.",
            "REVIEW",
        )
        return cfg, issues
    v = cfg.get("photos", {})
    if not isinstance(v, dict) or not v or not all(isinstance(p, dict) for p in v.values()):
        flag(issues, "PHOTO_RECORDS", "photos", "Supply camera records keyed by stable IDs.")
        return cfg, issues
    if not (mode == "firstpass" and not cfg.get("car")):
        try:
            lens.validate_car(cfg["car"])
        except (TypeError, KeyError, ValueError, IndexError) as e:
            flag(
                issues,
                "VEHICLE_SPEC",
                "car",
                "Check metric vehicle dimensions and wheel package. " + str(e),
            )
    if cfg.get("pair_order") not in (None, "direct_opposite"):
        flag(
            issues,
            "PAIR_ORDER",
            "pair_order",
            "Only direct_opposite is defined. Do not infer order from screen left and right.",
        )
    hashes = defaultdict(list)
    targets = cfg.get("target_parts", {})
    if not isinstance(targets, dict) or not all(isinstance(x, str) and x for x in targets.values()):
        flag(
            issues, "TARGET_PARTS", "target_parts", "Declare the intended revisions as nonempty strings."
        )
        targets = {}
    for key, item in v.items():
        try:
            valid_name(key)
            if item.get("axle_pick"):
                if mode not in ("auto", "firstpass"):
                    flag(
                        issues,
                        "ROUGH_AXLE_PICK",
                        "photos." + key,
                        "Measure the actual cap and metal lip for final camera registration.",
                    )
                else:
                    from axle_hints import select

                    select(item, cfg["car"])
                    flag(
                        issues,
                        "ROUGH_AXLE_PICK",
                        "photos." + key,
                        "A provisional search region is not a measured rim.",
                        "REVIEW",
                    )
            _camera(key, item, mode, issues)
            if item.get("image"):
                p = root / item["image"]
                if not p.is_file():
                    flag(issues, "MISSING_IMAGE", "photos." + key, "Restore the exact source image.")
                else:
                    h = file_id(p)
                    hashes[h].append(key)
                    if item.get("source_sha256", h) != h:
                        flag(
                            issues, "SOURCE_CHANGED", "photos." + key, "Remeasure after an image change."
                        )
                    try:
                        from PIL import Image

                        with Image.open(p) as im:
                            if list(im.size) != item.get("size"):
                                flag(
                                    issues,
                                    "RASTER_SIZE",
                                    "photos." + key,
                                    "Use the native raster. Check crop and orientation.",
                                    actual=list(im.size),
                                )
                    except (ImportError, OSError):
                        # OpenCV remains authoritative for formats unsupported by Pillow.
                        pass
            if not isinstance(item.get("exposure_id", ""), str):
                flag(issues, "EXPOSURE_ID", "photos." + key, "Use the source group's string identifier.")
                item.pop("exposure_id", None)
        except (ValueError, TypeError, AttributeError, KeyError, OSError) as e:
            flag(issues, "PHOTO_RECORD", "photos." + key, "Check camera metadata. " + str(e))
            if not isinstance(item.get("exposure_id", ""), str):
                item.pop("exposure_id", None)
    groups = {tuple(g) for g in independent_groups(v)} | {tuple(g) for g in hashes.values() if len(g) > 1}
    for group in sorted(groups):
        flag(
            issues,
            "REPEATED_EXPOSURE",
            group[0],
            "Keep one registration per original photograph. Reuse crops for detail only.",
            views=list(group),
        )
    tracks = cfg.get("tracks", {})
    if not isinstance(tracks, dict):
        flag(issues, "TRACK_TABLE", "tracks", "Use a mapping of physical track IDs.")
        return cfg, issues
    for name, row in tracks.items():
        loc = "tracks." + name
        if not isinstance(row, dict) or row.get("role") not in (
            "tie",
            "check",
            "rail",
            "probe",
            "junction",
        ):
            flag(issues, "TRACK_ROLE", loc, "Choose tie, check, rail, probe or junction.")
            continue
        expanded = expand_marks(
            row.get("observations"),
            v,
            issues,
            loc + ".observations",
            cfg.get("pair_order") == "direct_opposite",
        )
        row["observations"] = expanded
        if "exclude" in row and not isinstance(row["exclude"], (dict, list)):
            flag(issues, "EXCLUSION_MAP", loc, "List excluded source IDs or map them to reasons.")
            continue
        for oid in expanded:
            key = oid.removesuffix("~")
            if not isinstance(row.get("part", ""), str):
                flag(issues, "PART_NAME", loc, "Use one part identifier.")
                break
            problem = part_error(row, v[key], targets)
            if problem:
                flag(issues, "PART_CONFLICT", loc + ".observations." + oid, problem)
            if key in row.get("exclude", []):
                flag(issues, "EXCLUDED_SOURCE", loc + "." + oid, "Remove excluded observations.")
    return cfg, issues


def brief(issues):
    by_code = Counter(i["code"] for i in issues)
    bad = [i for i in issues if i["severity"] == "FAIL"]
    return dict(
        errors=len(bad),
        warnings=len(issues) - len(bad),
        groups=dict(by_code.most_common(4)),
        examples=[dict(code=i["code"], path=i["where"]) for i in (bad or issues)[:3]],
    )


def run(src, dest, mode="auto", case=None):
    raw = read(src) if case is None else case
    cfg, issues = normalize(raw, src.parent, mode)
    data = dict(
        status=result(issues),
        scope="Observation preflight",
        ready_for_panel_trial=False,
        issues=issues,
        brief=brief(issues),
        source_sha256=file_id(src),
    )
    write(dest / "preflight.json", data)
    return cfg, data
