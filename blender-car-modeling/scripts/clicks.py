"""Look at every click before solving. A wrong seam costs far more after the network is built."""

from pathlib import Path
import cv2 as cv
import numpy as np
from photo_data import load_image
from photo_preflight import native_pixel, pixel
from quality import check, flag, read, result, write

# These boundaries may legitimately have no visible edge at the click.
SOFT = {"soft_roll", "section", "unknown", "reflection", "paint", "shadow", "silhouette", "glare"}
FLAT = 9.0


def collect(spec):
    """Accept a photos case, a firstpass case or a spotcheck set."""
    rows = []
    for name, track in spec.get("tracks", {}).items():
        for oid, value in (track.get("observations") or {}).items():
            pair = value if isinstance(value, dict) and "crop" not in value else {"": value}
            for side, xy in pair.items():
                if xy is not None:
                    label = name + ("." + side if side else "")
                    rows.append((oid.removesuffix("~"), label, xy, track.get("basis", "")))
    for key, photo in spec.get("photos", {}).items():
        for i, mark in enumerate(photo.get("samples", [])):
            rows.append((key, str(mark.get("id", i)), mark.get("pixel"), mark.get("basis", "")))
    return rows


def contrast(gray, at, radius):
    """Local tonal range. A gap, trim edge or corner has one. The middle of a door does not."""
    x, y = (int(round(v)) for v in at)
    h, w = gray.shape
    patch = gray[max(0, y - radius) : min(h, y + radius + 1), max(0, x - radius) : min(w, x + radius + 1)]
    lo, hi = np.percentile(patch, [3, 97])
    return float(hi - lo)


def tile(im, at, title, warn):
    size, zoom = 60, 4
    M = np.array([[zoom, 0, 120 - at[0] * zoom], [0, zoom, 120 - at[1] * zoom]], float)
    out = cv.warpAffine(im, M, (size * zoom, size * zoom), borderValue=(32, 32, 32))
    color = (60, 80, 255) if warn else (255, 236, 37)
    # An open cross keeps the exact pixel visible.
    for a, b in (((94, 120), (112, 120)), ((128, 120), (146, 120)), ((120, 94), (120, 112)), ((120, 128), (120, 146))):  # fmt: skip
        cv.line(out, a, b, color, 1, cv.LINE_AA)
    out = cv.copyMakeBorder(out, 0, 22, 2, 2, cv.BORDER_CONSTANT, value=color if warn else (44, 44, 44))
    cv.putText(out, title[:34], (6, 256), cv.FONT_HERSHEY_SIMPLEX, 0.4, (240, 240, 240), 1, cv.LINE_AA)
    return out


def inspect(spec, root, issues, dest=None, stem="clicks"):
    cache, cards, checked = {}, [], 0
    for key, label, raw, basis in collect(spec):
        where = key + "/" + label
        photo = spec.get("photos", {}).get(key)
        if not photo or not photo.get("image"):
            continue
        if key not in cache:
            try:
                im, _, _ = load_image(photo, root)
                gray = cv.GaussianBlur(cv.cvtColor(im, cv.COLOR_BGR2GRAY), (3, 3), 0)
                cache[key] = im, gray
            except (ValueError, OSError, cv.error, KeyError) as exc:
                flag(issues, "CLICK_IMAGE", key, str(exc))
                cache[key] = None
        if cache[key] is None:
            continue
        try:
            at = native_pixel(raw, photo)
            check(pixel(at, photo["size"]), "outside the image")
        except (ValueError, KeyError, TypeError) as exc:
            flag(issues, "CLICK_INPUT", where, str(exc))
            continue
        im, gray = cache[key]
        radius = int(np.clip(round(max(gray.shape) * 0.004), 4, 12))
        span = contrast(gray, at, radius)
        checked += 1
        weak = span < FLAT and basis not in SOFT
        if weak:
            flag(
                issues,
                "CLICK_FLAT",
                where,
                "No edge near this pixel. Reopen the original photo and confirm the physical boundary.",
                "REVIEW",
                contrast=round(span, 1),
            )
        cards.append((not weak, key, label, at, weak))
    sheets = []
    if dest is not None and cards:
        # Suspects come first. The rest stay grouped by photo for a single quick look.
        cards.sort(key=lambda c: c[:3])
        for page in range(0, len(cards), 40):
            tiles = [
                tile(cache[k][0], at, k + " / " + name, weak)
                for _, k, name, at, weak in cards[page : page + 40]
            ]
            cols = min(8, len(tiles))
            tiles += [np.full_like(tiles[0], 32) for _ in range(-len(tiles) % cols)]
            sheet = np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)])
            name = f"{stem}-{page // 40 + 1:02d}.jpg"
            cv.imencode(".jpg", sheet, [cv.IMWRITE_JPEG_QUALITY, 90])[1].tofile(dest / name)
            sheets.append(name)
    return dict(checked=checked, suspects=sum(not c[0] for c in cards), sheets=sheets)


def run(src, dest):
    issues = []
    brief = inspect(read(src), Path(src).parent, issues, dest)
    check(brief["checked"] or issues, "No clicks in this file")
    report = dict(
        status=result(issues),
        scope="Click screening only. Passing contrast does not identify the correct seam.",
        issues=issues,
        brief=brief,
        ready_for_panel_trial=False,
    )
    write(dest / "report.json", report)
    return report
