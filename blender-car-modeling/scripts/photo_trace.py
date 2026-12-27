"""Propose local scanline edges in the photograph before evaluating any 3D model."""

import cv2 as cv
import numpy as np
from PIL import Image
from quality import check, file_id, read, write
from shape_view import AXES, DIRECTIONS
from sourcekit import relative


def refine(gray, points, edge, radius, polarity="either"):
    """Use a narrow 2D strip, retaining the original when evidence is weak or ambiguous."""
    check(type(radius) is int and 0 <= radius <= 128, "radius is 0..128 source pixels")
    check(polarity in ("either", "lighter", "darker"), "contrast is either, lighter or darker in pixel order")
    check(isinstance(edge, str) and edge in DIRECTIONS, "Use up, down, left or right")
    out = np.asarray(points, float).copy()
    check(
        out.ndim == 2 and out.shape[1] == 2 and 0 < len(out) <= 512 and np.isfinite(out).all(),
        "Use 1..512 finite pixel pairs",
    )
    if not radius:
        return out, ["manual"] * len(out)
    ref = DIRECTIONS[edge][0]
    scan = 1 - ref
    k = radius + 5
    # The strip spans seven neighbouring scanlines. The centre carries most weight.
    dx, dy = np.meshgrid(np.arange(-k, k + 1), np.arange(-3, 4))
    delta = np.stack([dy, dx] if scan == 1 else [dx, dy], axis=-1)
    coords = (out[:, None, None, :] + delta).astype(np.float32)
    tile = (
        cv.remap(
            gray, coords.reshape(-1, 2 * k + 1, 2), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
        )
        .astype(float)
        .reshape(len(out), 7, -1)
    )
    avg = np.average(tile, axis=1, weights=[1, 2, 4, 7, 4, 2, 1])
    raw = (
        avg[:, 6:] + 2 * avg[:, 5:-1] + avg[:, 4:-2] - avg[:, :-6] - 2 * avg[:, 1:-5] - avg[:, 2:-4]
    ) * 0.25
    contrast = abs(raw) if polarity == "either" else raw * (1 if polarity == "lighter" else -1)
    offsets = np.arange(-radius - 2, radius + 3)
    merit = contrast / (1 + 0.65 * (offsets / max(radius, 1)) ** 2)
    # A distance prior ranks edges, but must not displace the peak or create one on a flat ramp.
    peaks = (contrast[:, 1:-1] >= contrast[:, :-2]) & (contrast[:, 1:-1] > contrast[:, 2:])
    choice = np.where(peaks[:, 1:-1], merit[:, 2:-2], -np.inf)
    reason = []
    for i, row in enumerate(choice):
        j = int(row.argmax())
        if row[j] < 10:
            reason.append("weak")
            continue
        if max(row[:j].max(initial=-1), row[j + 1 :].max(initial=-1)) > 0.75 * row[j]:
            reason.append("ambiguous")
            continue
        a, b, c = contrast[i, j + 1 : j + 4]
        sub = float(np.clip((a - c) / (2 * (a - 2 * b + c)), -0.5, 0.5)) if 2 * b - a - c > 1.0e-5 else 0.0
        out[i, scan] += np.clip(j - radius + sub, -radius, radius)
        reason.append("candidate")
    return out, reason


def _number(x):
    return type(x) in (int, float) and -1.0e100 < x < 1.0e100


def _pair(x):
    return isinstance(x, list) and len(x) == 2 and all(_number(v) for v in x)


def _size(x):
    return _pair(x) and all(type(v) is int and v > 1 for v in x)


def _validate_view(name, v):
    check(
        name.strip()
        and len(name) <= 48
        and isinstance(v, dict)
        and set(v)
        <= {
            "id",
            "size",
            "marked_size",
            "image",
            "sha256",
            "camera",
            "ortho",
            "origin",
            "px_per_m",
            "axles",
            "use",
            "features",
            "note",
            "camera_frame",
        },
        f"{name}: unknown view option",
    )
    if "camera_frame" in v:
        check(
            "camera" in v and v["camera_frame"] in ("bounds", "axles"),
            "Specify camera_frame for perspective cameras",
        )
    check(isinstance(v.get("image"), str) and v["image"].strip(), f"{name}: supply a photo path")
    check(v.get("use", "guide") in ("guide", "check"), "use must be guide or check")
    check(
        isinstance(v.get("note", ""), str)
        and isinstance(v.get("id", name), str)
        and v.get("id", name).strip(),
        f"{name}: use text for id and note",
    )
    if "ortho" in v:
        check(
            "camera" not in v and isinstance(v["ortho"], str) and v["ortho"] in AXES,
            "Invalid ortho or camera conflict",
        )
    if "camera" in v:
        cam = v["camera"]
        check(
            (isinstance(cam, str) and cam.strip()) or (isinstance(cam, dict) and cam),
            "Supply a camera or registration file",
        )
    if "axles" in v:
        axles = v["axles"]
        check(
            v.get("ortho") in ("side", "right")
            and not {"origin", "px_per_m"} & set(v)
            and isinstance(axles, list)
            and len(axles) == 2
            and all(_pair(p) for p in axles),
            "Supply two side-view axle centres in source pixels",
        )
    if "origin" in v or "px_per_m" in v:
        scale = v.get("px_per_m", 1)
        check(
            "ortho" in v
            and _pair(v.get("origin", [0, 0]))
            and ((_number(scale) and scale > 0) or (_pair(scale) and min(scale) > 0)),
            "Invalid ortho origin or scale",
        )
    check(isinstance(v.get("features"), dict) and v["features"], f"{name}: supply visible marked features")
    for key, row in v["features"].items():
        check(
            key.strip()
            and len(key) <= 80
            and isinstance(row, dict)
            and {"mark", "edge"} <= set(row)
            and set(row)
            <= {
                "edge",
                "parts",
                "except",
                "mark",
                "mm",
                "per_1000",
                "importance",
                "note",
                "side",
                "radius",
                "contrast",
            },
            f"{key}: check mark, edge and feature options",
        )
        check(
            isinstance(row["mark"], list)
            and 0 < len(row["mark"]) <= 512
            and all(_pair(p) for p in row["mark"]),
            f"{key}: use 1..512 finite pixel pairs",
        )
        check(
            isinstance(row.get("note", ""), str) and row.get("side", "both") in ("left", "right", "both"),
            f"{key}: check note and side",
        )
        for field in ("parts", "except"):
            patterns = row.get(field, "*" if field == "parts" else [])
            patterns = [patterns] if isinstance(patterns, str) else patterns
            check(
                isinstance(patterns, list)
                and (patterns or field == "except")
                and all(isinstance(p, str) and p.strip() for p in patterns),
                f"{key}: use part patterns",
            )
        check(
            "mm" not in row or ("per_1000" not in row and "ortho" in v),
            "Use mm only for ortho or supply per_1000",
        )
        limit = row.get("mm", row.get("per_1000", 0))
        weight = row.get("importance", 1)
        check(
            _number(limit) and limit >= 0 and _number(weight) and 0 < weight <= 1000,
            f"{key}: use nonnegative tolerance and positive importance",
        )


def run(src, dst):
    obj = read(src)
    check(
        isinstance(obj, dict)
        and set(obj) <= {"dimensions", "views"}
        and isinstance(obj.get("views"), dict)
        and 0 < len(obj["views"]) <= 20,
        "Use dimensions and 1..20 annotated views",
    )
    if "dimensions" in obj:
        from body_sketch import check_dimensions

        check_dimensions(obj["dimensions"])
    views = obj["views"]
    for name, v in views.items():
        _validate_view(name, v)
    by_view = {name: [] for name in views}
    boards, checks = [], {}
    unknown = changed = 0
    # Check for re-encoded copies before drawing any guide. Keep the original numbering.
    order = sorted(enumerate(views, 1), key=lambda p: views[p[1]].get("use") != "check")
    for n, name in order:
        v = views[name]
        source = (src.parent / v["image"]).resolve(strict=True)
        stamp = file_id(source)
        check("sha256" not in v or v["sha256"] == stamp, f"{name}: photo changed")
        use = v.get("use", "guide")
        v.update(image=relative(source, dst), sha256=stamp)
        with Image.open(source) as im:
            w, h = im.size
            check(
                min(w, h) > 1
                and w * h <= 70000000
                and max(w, h) <= 30000
                and im.getexif().get(274, 1) in (0, 1),
                "Upright images up to 70 MP and 30000 px on either side",
            )
            if "size" in v:
                check(_size(v["size"]) and v["size"] == [w, h], "Source size changed")
            v["size"] = [w, h]
            original = v.pop("marked_size", [w, h])
            check(_size(original), "marked_size is [width,height] of the full uncropped preview")
            check(
                abs(original[0] * h - original[1] * w) <= 0.5 * max(w, h),
                "An annotation preview must keep the full image aspect",
            )
            ratio = np.array([w, h]) / original
            if checks or use == "check":
                small = im.resize((32, 24), Image.Resampling.BILINEAR).convert("L")
                fp = np.asarray(small, dtype=np.int16)
                check(
                    all(np.abs(fp - prev).mean() >= 1.0 for prev in checks.values()),
                    f"{name}: duplicate check or guide/check overlap",
                )
                if use == "check":
                    checks[name] = fp
            gray = (
                np.asarray(im.convert("L"))
                if any(r.get("radius", 0) for r in v["features"].values())
                else None
            )
            board = None
            if use != "check":
                im.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
                dims = np.array(im.size)
                board = cv.cvtColor(np.asarray(im.convert("RGB")), cv.COLOR_RGB2BGR)
        if "camera" in v:
            from shape_view import Camera

            cam = v["camera"]
            if isinstance(cam, str):
                path = (src.parent / cam).resolve(strict=True)
                rig = read(path)
                check(isinstance(rig, dict), "Expected a camera registration")
                cameras = rig.get("cameras", rig)
                key = v.get("id", name)
                check(isinstance(cameras, dict) and key in cameras, f"{key}: missing registered camera")
                cam = cameras[key]
                v["camera"] = relative(path, dst)
            check(
                isinstance(cam, dict)
                and {"width", "height", "principal", "matrix_world", "f_px"} <= set(cam)
                and _pair(cam["principal"])
                and _number(cam["f_px"]),
                f"{name}: invalid camera",
            )
            Camera(dict(size=[w, h], camera=cam), obj.get("dimensions", {}))

        def pixel(pt):
            return tuple(np.round((pt + 0.5) * dims / [w, h] - 0.5).astype(int))

        for key, row in v["features"].items():
            mark = np.asarray(row["mark"], float)
            check((mark >= 0).all() and (mark < original).all(), f"{key}: mark outside preview")
            p = mark if original == [w, h] else (mark + 0.5) * ratio - 0.5
            check((p >= 0).all() and (p < [w, h]).all(), f"{key}: mark outside source")
            pts, reasons = refine(gray, p, row["edge"], row.pop("radius", 0), row.pop("contrast", "either"))
            moved = np.asarray(reasons) == "candidate"
            pts[moved] = np.round(pts[moved], 3)
            check((pts >= 0).all() and (pts < [w, h]).all(), "A candidate left the image")
            row["mark"] = pts.tolist()
            for i, (a, b, kind) in enumerate(zip(p, pts, reasons)):
                unsure = kind in ("weak", "ambiguous")
                unknown += int(unsure)
                changed += int(kind == "candidate" and np.linalg.norm(a - b) > 0.5)
                by_view[name].append(
                    dict(
                        view=name,
                        feature=key,
                        index=i,
                        original=a.tolist(),
                        proposal=row["mark"][i],
                        reason=kind,
                    )
                )
                if board is None:
                    continue
                if not unsure:
                    cv.line(board, pixel(a), pixel(b), (224, 153, 32), 1, cv.LINE_AA)
                color = (15, 100, 255) if unsure else ((55, 235, 250) if kind == "manual" else (124, 255, 43))
                cv.circle(board, pixel(b), 5, (17, 27, 29), 2, cv.LINE_AA)
                cv.circle(board, pixel(b), 4, color, 2, cv.LINE_AA)
        if board is not None:
            filename = f"trace-{n:02d}.jpg"
            good, encoded = cv.imencode(".jpg", board, [int(cv.IMWRITE_JPEG_QUALITY), 91])
            check(good, "Failed to encode the photo annotation")
            with (dst / filename).open("xb") as f:
                f.write(encoded)
            boards.append(filename)
    logs = [mark for group in by_view.values() for mark in group]
    write(dst / "proposed.json", obj)
    report = dict(
        status="REVIEW",
        scope="Image-only hypotheses. Green is a proposed edge, orange is uncertain, yellow is manual.",
        marks=logs,
        brief=dict(
            measured=len(logs),
            proposals=changed,
            ambiguous=unknown,
            look_at=boards,
            next="Review proposals and any boards. Amend proposed.json in a new reference file and freeze it before modeling.",
        ),
    )
    write(dst / "report.json", report)
    return report
