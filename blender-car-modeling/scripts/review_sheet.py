"""A registered, read-only contact sheet for comparing two generations of a car.

Inputs are already calibrated. No silhouette, photo, or held observation here is
allowed back into a fitting equation. The cache holds only model projections.
"""

from pathlib import Path
import hashlib

import cv2 as cv
import numpy as np

from quality import check, file_id, read, write
from shape_view import evaluate, pixel_grid

SCHEMA = "car-sheet/2"
PAPER = (24, 28, 31)
INK = (241, 242, 244)
MUTED = (178, 187, 193)
NOW = (0, 160, 255)
BEFORE = (255, 210, 0)


def turnaround(d):
    """Four fixed cameras from package dimensions. Deliberately ignore the mesh bounds."""
    w, h = 1200, 700
    length, width, height = (d[k] for k in ("length", "width", "height"))
    x = (length - d["wheelbase"]) / 2 - d["front"]
    target = np.array([x, 0, height / 2])

    def axis(kind, span):
        scale = min(w * .85 / span, h * .75 / height)
        return dict(ortho=kind, size=[w, h], px_per_m=scale * 1000,
                    origin=[w / 2 - (x * scale if kind == "side" else 0), h / 2 + height * scale / 2])

    direction = np.array([-.75, -1., .32])
    direction /= np.linalg.norm(direction)
    right = np.cross([0, 0, 1], direction)
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((right, np.cross(direction, right), direction))
    pose[:3, 3] = (target + direction * 3.2 * length) / 1000
    box = np.indices((2, 2, 2)).reshape(3, -1).T - .5
    local = (target + box * [length, width, height] - 1000 * pose[:3, 3]) @ pose[:3, :3]
    extent = np.max(np.abs(local[:, :2] / local[:, 2:]), axis=0)
    angle = dict(size=[w, h], camera=dict(width=w, height=h, principal=[w / 2, h / 2],
                             f_px=float(np.min([w * .43, h * .39] / extent)), matrix_world=pose.tolist()))
    return {"Front": axis("front", width), "Three quarter": angle,
            "Side": axis("side", length), "Rear": axis("rear", width)}


def options(config, cases):
    config = {} if config is True else config
    check(isinstance(config, dict) and set(config) <= {"views", "use", "width", "masks", "cache", "limit_mm"},
          "sheet takes true or views, use, width, masks, cache, limit_mm")
    width, mode = config.get("width", 720), config.get("use", "guide")
    save, span = config.get("cache", True), config.get("limit_mm", 12)
    check(type(width) is int and 240 <= width <= 1280 and type(save) is bool,
          "Set sheet width from 240 to 1280 px and cache to a boolean")
    check(type(span) in (int, float) and 0.01 <= span <= 1000, "Check sheet depth range in mm")
    check(mode in ("guide", "check"), "Use separate guide and check sheets")
    by_name = {c[0]: c for c in cases if c[3] == mode}
    names = config.get("views", list(by_name)[:4])
    check(isinstance(names, list) and 1 <= len(names) <= 4
          and all(isinstance(n, str) and n in by_name for n in names) and len(set(names)) == len(names),
          "Select 1 to 4 different views in the same sheet.use group. Explicitly choose check for final inspection.")
    masks = config.get("masks", {})
    check(isinstance(masks, dict) and set(masks) <= set(names), "Name a selected sheet view for each mask")
    return [by_name[k] for k in names], width, save, float(span), masks


def _read_cache(previous, key):
    if previous is None:
        return None, {}, None
    prior = Path(previous)
    check((prior / "sheet.json").is_file(),
          "Previous run has no sheet. Run the baseline with --sheet and keep its projection cache.")
    info = read(prior / "sheet.json")
    check(info.get("schema") == SCHEMA and info.get("key") == key,
          "Sheet cameras, view order, resolution, marks or photos changed. Start a new sheet.")
    path = prior / "projections.npz"
    check(path.is_file() and info.get("cache_sha256") == file_id(path),
          "Previous sheet needs its unchanged projection cache. Start a new sheet with cache enabled.")
    return path, info["views"], info["focus"]


def _load(path, index, shape):
    with np.load(path, allow_pickle=False) as archive:
        depth, clay = archive[f"z{index}"], archive[f"c{index}"]
    check(depth.shape == shape and depth.dtype == np.float32 and not np.isinf(depth).any()
          and clay.shape == shape + (3,) and clay.dtype == np.uint8, "Invalid sheet cache")
    return dict(depth=depth, mask=np.isfinite(depth), clay=clay)


def _photo(path, size):
    if path is None:
        return None
    image = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
    check(image is not None and image.shape[:2] == size[::-1], "Sheet image dimensions changed")
    return image


def _digest(mask, valid, method):
    if mask is None:
        return None
    digest = hashlib.sha256(method.encode("utf8"))
    digest.update(np.packbits(mask).tobytes())
    digest.update(np.packbits(valid).tobytes())
    return digest.hexdigest()


def _scaled(p, scale):
    return tuple(int(v) for v in np.rint((np.asarray(p) + .5) * scale - .5))


def _error(row):
    worst = None
    for i, target in enumerate(row["marks"]):
        ok = row["ok"][i]
        hit = row["hit"][i] if ok else None
        off = float(abs(hit[row["j"]] - target[row["j"]]) * 1000 / row["cam"].size[0]) if ok else None
        if worst is None or off is None or off > worst["error_per_1000"]:
            worst = dict(view=row["info"]["view"], reason="mark" if ok else "missing",
                         feature=row["info"]["feature"], index=i, target=target.tolist(),
                         hit=hit.tolist() if ok else None, error_per_1000=round(off, 3) if ok else None)
        if not ok:
            break
    return worst


def _focus(candidates):
    def priority(item):
        return ({"missing": 5, "transfer": 4, "mask": 3, "mark": 3, "depth": 2, "seam": 1}[item["reason"]],
                item.get("error_per_1000") or item.get("peak_mm") or 0)
    return max(candidates, key=priority)


def _crop(focus, w, h, scale):
    point = np.array(_scaled(focus["target"], scale) if "target" in focus else focus["xy"])
    hit = np.array(_scaled(focus["hit"], scale)) if focus.get("hit") else point
    # A distant second surface is the symptom. Enlarge the end of the expected panel.
    if focus["reason"] == "transfer":
        hit = point
    point = np.clip(point, [0, 0], [w - 1, h - 1])
    hit = np.clip(hit, [0, 0], [w - 1, h - 1])
    fraction = .10 if focus["reason"] == "transfer" else .14
    size = min(w, h, max(40, round(w * fraction), int(np.max(abs(point - hit))) + 28))
    start = np.clip((point + hit - size) // 2, [0, 0], [w - size, h - size])
    return (*map(int, start), size)


def _depth_pair(a, b):
    # Identical black and white points for both depth insets. Nearer surfaces are lighter.
    values = [x[np.isfinite(x)] for x in (a, b)]
    values = np.concatenate(values)
    limits = None
    if len(values):
        lo, hi = np.percentile(values, [1, 99])
        if hi - lo < 1:
            lo -= .5
            hi += .5
        limits = [round(float(lo), 3), round(float(hi), 3)]

    def gray(x):
        im = np.zeros(x.shape, np.uint8)
        ok = np.isfinite(x)
        if ok.any():
            im[ok] = np.clip(24 + 220 * (x[ok] - lo) / (hi - lo), 24, 244)
        return cv.cvtColor(im, cv.COLOR_GRAY2BGR)
    return gray(a), gray(b), limits


def _blank(w, h):
    return np.full((h, w, 3), PAPER, np.uint8)


def _text(im, message, x, y, color=INK, size=.45, thickness=1):
    label = str(message).replace("•", "/").encode("ascii", "replace").decode()
    cv.putText(im, label, (x, y), cv.FONT_HERSHEY_SIMPLEX, size, color, thickness, cv.LINE_AA)


def _fit(image, width, height):
    ratio = min(width / image.shape[1], height / image.shape[0])
    resized = cv.resize(image, (min(width, max(1, round(ratio * image.shape[1]))),
                                min(height, max(1, round(ratio * image.shape[0])))),
                        interpolation=cv.INTER_AREA if ratio < 1 else cv.INTER_LINEAR)
    h, w = resized.shape[:2]
    tile = _blank(width, height)
    x, y = (width - w) // 2, (height - h) // 2
    tile[y:y + h, x:x + w] = resized
    return tile


def _band(images, labels, height):
    width = 264
    strip = _blank(width * len(images), height + 29)
    for i, (im, label) in enumerate(zip(images, labels)):
        left = i * width
        _text(strip, label, left + 9, 19, NOW if i == 0 else INK, .42)
        strip[27:-2, left + 3:left + width - 3] = _fit(im, width - 6, height)
    return strip


def _overview(image, frame, old, rows, scale):
    out = image.copy()
    for data, color in ((old, BEFORE), (frame, NOW)):
        if data is not None:
            contours, _ = cv.findContours(data["mask"].astype("uint8"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
            cv.drawContours(out, contours, -1, color, 2, cv.LINE_AA)
    for r in rows:
        for i, mark in enumerate(r["marks"]):
            target = _scaled(mark, scale)
            if r["ok"][i]:
                hit = _scaled(r["hit"][i], scale)
                cv.line(out, target, hit, (64, 72, 228), 2, cv.LINE_AA)
                cv.circle(out, hit, 2, NOW, -1, cv.LINE_AA)
            cv.circle(out, target, 2, (135, 253, 148), -1, cv.LINE_AA)
    return out


def _mask_tile(mask, valid, method, frame, old, summary, candidates, name):
    from review_masks import compare

    if mask is None:
        image = cv.cvtColor(frame["mask"].astype("uint8") * 255, cv.COLOR_GRAY2BGR)
        label = "MODEL MASK ONLY"
        if old is not None:
            image[frame["mask"] & ~old["mask"]] = NOW
            image[old["mask"] & ~frame["mask"]] = BEFORE
            label = "MASK  /  MODEL CHANGE"
        return image, label
    stats = compare(mask, valid, frame["mask"])
    summary["mask"] = {k: v for k, v in stats.items() if k not in ("heat", "reference")}
    if method != "grabcut" and stats["peak_xy"] is not None and (stats["extra"] or stats["missing"]):
        candidates.append(dict(view=name, reason="mask", xy=list(map(int, stats["peak_xy"])),
                               error_per_1000=stats["peak_per_1000"]))
    label = ("AUTO? " if method == "grabcut" else "MASK ") + f'IoU {stats["iou"]:.3f}'
    # Keep the reference binary silhouette readable, with signed disagreement on top.
    image = stats["reference"].copy()
    disagree = valid & (mask != frame["mask"])
    image[disagree] = stats["heat"][disagree]
    return image, label


def _detail(item, current, old, source, overlay, seam, diff, scale):
    h, w = current["mask"].shape
    if "recheck" in item:
        left, top, n, height = item["crop_xywh"]
        check(all(type(x) is int for x in (left, top, n, height)) and 0 < n == height
              and 0 <= left <= w - n and 0 <= top <= h - n, "Invalid previous crop")
    else:
        left, top, n = _crop(item, w, h, scale)
    clip = np.s_[top:top + n, left:left + n]
    item["crop_xywh"] = [left, top, n, n]
    z = current["depth"][clip]
    z0 = old["depth"][clip] if old else z
    first, second, item["depth_window_mm"] = _depth_pair(z0, z)
    key = item["reason"].upper() + "  /  " + item["view"][:16]
    strip = _band(
        [source[clip], overlay[clip], first if old else current["normal"][clip], second,
         seam[clip], diff["heat"][clip] if diff else current["clay"][clip]],
        [key, "MATCHED CONTOUR", "BEFORE   /   Z" if old else "CAMERA NORMAL", "NOW   /   Z",
         "SEAM CUE", "DEPTH CHANGE" if diff else "CLAY"], 213,
    )
    return strip


def _caption(focus, width):
    cue = _blank(width, 38)
    note = focus["view"] + "   /   " + focus["reason"].upper()
    if "feature" in focus:
        note += "   /   " + focus["feature"] + f'   #{focus["index"]}'
    if focus.get("error_per_1000") is not None or "recheck" in focus:
        error = focus.get("error_per_1000")
        note += "    missing" if error is None else f"    {error:.2f}"
        if "recheck" in focus:
            value = focus["recheck"]
            note += " -> " + ("missing" if value is None else f"{value:.2f}")
        note += " /1000"
    if focus.get("part"):
        note += "    @ " + focus["part"]
    if "recheck" in focus:
        note = "PRIOR CROP    /    " + note
    _text(cue, note[:135], 12, 25, (129, 250, 185), .5)
    return cue


def _display(strips, zoom, focus, mode, limit, previous, recheck, detail):
    width = strips[0].shape[1]
    top, bottom = _blank(width, 61), _blank(width, 44)
    _text(top, "SURFACE REVIEW", 10, 29, INK, .70, 2)
    _text(top, mode.upper() + "   /   " + ("PAIRED" if previous else "BASELINE"), 263, 27, NOW, .52)
    _text(top, "AMBER   current / extra", 638, 26, NOW, .46)
    _text(top, "CYAN   previous / missing", 903, 26, BEFORE, .46)
    _text(top, "GREEN   marked pixels", 1222, 26, (128, 242, 158), .46)
    _text(top, "Frozen cameras    /    Model projections in mm    /    Image errors per 1000 px width"
          "    /    Automatic masks and screen seams need inspection", 11, 51, MUTED, .41)
    _text(bottom, "Z: brighter is nearer, one scale for both crops.    Visible seam steps can be occlusion, not clearance.", 12, 26, MUTED, .43)
    if previous:
        _text(bottom, f"DEPTH   red toward   /   blue away   /   +/- {limit:g} mm", width - 510, 26, INK, .44)
    closeups = []
    if detail is not None:
        closeups.extend([_caption(recheck, width), detail])
    same = recheck and all(focus.get(k) == recheck.get(k)
                           for k in ("view", "feature", "index", "reason", "crop_xywh"))
    if not (same and "feature" in focus):
        closeups.extend([_caption(focus, width), zoom])
    return np.vstack([top, *strips, *closeups, bottom])


def _boundary(frame):
    """First visible change in part ownership with the largest axial step."""
    ids, z = frame["part"], frame["depth"]
    best = -1.
    xy = (ids.shape[1] // 2, ids.shape[0] // 2)
    for axis in (0, 1):
        p, d = (ids.T, z.T) if axis else (ids, z)
        a, b = p[:, :-1], p[:, 1:]
        y, x = np.nonzero((a >= 0) & (b >= 0) & (a != b))
        if not len(x):
            continue
        jump = abs(d[y, x] - d[y, x + 1])
        i = jump.argmax()
        if jump[i] > best:
            best = jump[i]
            xy = (int(y[i]), int(x[i])) if axis else (int(x[i]), int(y[i]))
    return list(xy)


def _disagreement(data, rows, limit=3):
    from contour_review import jumps

    suspects = jumps(data, rows, limit)
    for item in suspects:
        row = next(r for r in rows if r["info"]["view"] == item["view"]
                   and r["info"]["feature"] == item["feature"])
        delta = abs(item["hit"][row["j"]] - item["target"][row["j"]])
        item.update(error_per_1000=round(delta * 1000 / row["cam"].size[0], 3), reason="transfer")
    return suspects


def render(dst, model, cases, rows, evidence, config, base, previous=None, *, reserved=()):
    """Save just one comparison board and optional minimal projections for another round."""
    import review_maps
    import review_masks
    import review_openings

    selected, width, save, span, masks = options(config, cases)
    names = [c[0] for c in selected]
    use = selected[0][3]
    # An exported copy of a held photograph is still held, even if renamed as a mask.
    files = [base / spec for spec in masks.values() if isinstance(spec, str) and spec.strip()]
    if files:
        opposite = {photo for _, _, photo, role, _ in cases if role != use and photo}
        held = {file_id(p) for p in opposite.union(reserved)}
        check(not any(file_id(path) in held for path in files), "A mask reuses an opposite-group photo")
    key = [evidence, names, width, use]
    archive, prior, last_focus = _read_cache(previous, key)
    readings = [r for r in rows if r["info"]["view"] in names]
    suspects = _disagreement(model, readings)
    buffers, stats, strips = {}, {}, []
    focus = zoom = recheck = detail = None
    worse, automatic = [], []
    for i, (name, cam, photo, _, _) in enumerate(selected):
        height, scale = pixel_grid(cam.size, width)
        check(32 <= height <= 1800, "Use a less extreme sheet aspect ratio or smaller width")
        current = review_maps.raster(model, cam, width)
        old = _load(archive, i, current["mask"].shape) if archive else None
        src = _photo(photo, cam.size)
        mask, valid, method = review_masks.reference(masks.get(name), src, cam.size, width, base)
        info = stats[name] = dict(method=method, mask_id=_digest(mask, valid, method),
                                  size=[width, height], visible=int(current["mask"].sum()))
        info["openings"], _ = review_openings.locate(current["part"], model["names"], scale)
        if old is not None:
            check(prior[name]["mask_id"] == info["mask_id"],
                  name + ": reference mask changed. Start a new sheet.")
        source = (cv.resize(src, (width, height), interpolation=cv.INTER_AREA)
                  if src is not None else current["clay"].copy())
        del src
        group = [r for r in readings if r["info"]["view"] == name]
        overlay = _overview(source, current, old, group, scale)
        seam = review_maps.seams(current)
        candidates = [r for r in suspects if r["view"] == name]
        candidates.extend(_error(r) for r in group)
        silhouette, label = _mask_tile(mask, valid, method, current, old, info, candidates, name)
        if method == "grabcut":
            automatic.append(name)
        if old is not None and method:
            a, b = prior[name]["mask"], info["mask"]
            info["before_mask"] = a
            if method != "grabcut" and (b["iou"] < a["iou"] - 1e-6 or
                    a["p95_per_1000"] is not None and (b["p95_per_1000"] is None
                    or b["p95_per_1000"] > a["p95_per_1000"] + 1e-6)):
                worse.append(name)
        diff = None
        if old is not None:
            diff = review_maps.deltas(old, current, span)
            info["change"] = {k: v for k, v in diff.items() if k != "heat"}
            if diff["peak_mm"]:
                candidates.append(dict(view=name, reason="depth", peak_mm=diff["peak_mm"], xy=diff["peak_xy"]))
        if not candidates:
            candidates.append(dict(view=name, reason="seam", xy=_boundary(current)))
        if last_focus and last_focus["view"] == name and "feature" in last_focus:
            prior_row = next(r for r in group if r["info"]["feature"] == last_focus["feature"])
            k, axis = last_focus["index"], prior_row["j"]
            error = None
            if prior_row["ok"][k]:
                error = abs(prior_row["hit"][k, axis] - prior_row["marks"][k, axis]) * 1000 / cam.size[0]
                error = round(float(error), 3)
            recheck = dict(last_focus, recheck=error)
            detail = _detail(recheck, current, old, source, overlay, seam, diff, scale)
        chosen = _focus(candidates)
        if focus is None or _focus([focus, chosen]) is chosen:
            focus = chosen
            zoom = _detail(focus, current, old, source, overlay, seam, diff, scale)
            chosen_at = i
        # Draw the focus box only on the winning row after choosing across views.
        strips.append((name, overlay, silhouette, label, current["clay"],
                       old["clay"] if old else current["normal"], seam,
                       diff["heat"] if diff else _depth_pair(current["depth"], current["depth"])[0]))
        if save:
            buffers[f"z{i}"] = current["depth"]
            buffers[f"c{i}"] = current["clay"]

    cards = []
    for i, (name, overlay, silhouette, label, clay, earlier, seam, delta) in enumerate(strips):
        if i == chosen_at:
            x, y, w, h = focus["crop_xywh"]
            for c, px in (((13, 17, 21), 4), ((103, 246, 185), 2)):
                cv.rectangle(overlay, (x, y), (x + w - 1, y + h - 1), c, px)
        elif recheck and recheck["view"] == name:
            x, y, w, h = recheck["crop_xywh"]
            cv.rectangle(overlay, (x, y), (x + w - 1, y + h - 1), BEFORE, 2)
        kind = "PHOTO" if selected[i][2] else ("MARKS" if selected[i][4] else "MODEL")
        cards.append(_band([overlay, silhouette, earlier, clay, seam, delta],
                           [f"{i + 1:02}   {name[:20]}  /  " + kind,
                            label, "BEFORE" if archive else "CAMERA NORMAL", "NOW", "SEAMS   /   30 mm",
                            "DEPTH CHANGE" if archive else "DEPTH"], 178))
    board = _display(cards, zoom, focus, use, span, bool(archive), recheck, detail)
    ok, jpg = cv.imencode(".jpg", board, [cv.IMWRITE_JPEG_QUALITY, 93])
    check(ok, "Could not encode comparison")
    with (dst / "sheet.jpg").open("xb") as file:
        file.write(jpg)
    record = dict(schema=SCHEMA, key=key, use=use, views=stats, paired=bool(archive),
                  limit_mm=span, sheet="sheet.jpg", focus=focus, recheck=recheck, mask_worse=worse,
                  unverified_masks=automatic, transfers=suspects,
                  omitted=[k for k, _, _, usage, _ in cases if usage == use and k not in names])
    if save:
        path = dst / "projections.npz"
        with path.open("xb") as file:
            np.savez_compressed(file, **buffers)
        record["cache_sha256"] = file_id(path)
    write(dst / "sheet.json", record)
    return record


def study(study, folder, previous, **options_):
    from shape import identity

    dst = Path(folder)
    names = {k for k, v in study._views.items() if v.get("use") != "check"}
    check(names, "A study sheet needs a guide. Held views stay separate.")
    data = study._packed()
    if all(study._views[k].get("features") for k in names):
        cases, rows = study._measure()
    else:
        cases = study._guides(names, features=True)
        rows = evaluate(data["points"], cases)
    evidence = identity(cases, {k: study._views[k] for k in names}, study._dimensions)
    dst.mkdir(parents=True, exist_ok=False)
    reserved = {study._base / v["image"] for v in study._views.values() if v.get("use") == "check" and v.get("image")}
    return render(dst, data, cases, rows, evidence, options_, study._base, previous, reserved=reserved)
