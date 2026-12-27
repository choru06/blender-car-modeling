"""Independent silhouette guides for inspection. Never use a GrabCut candidate as a pass criterion."""

from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np
from PIL import Image

from quality import check
from shape_view import pixel_grid


_MAX_VIEW_PIXELS = 16_000_000
_GRABCUT_EDGE = 900  # The graph is much larger than the image. Bound it independently of preview width.


def _manual(path, size):
    try:
        with Image.open(path) as image:
            check(image.size == size, "Mask must match the native image size")
            check(image.mode in ("1", "L") and "transparency" not in image.info,
                  "Use a single-channel mask without colour or transparency")
            check(image.getexif().get(274, 1) in (0, 1) and not getattr(image, "is_animated", False),
                  "Use one upright mask image")
            labels = np.asarray(image if image.mode == "L" else image.convert("L"))
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Cannot read mask {path}") from exc
    check(((labels == 0) | (labels == 255) | (labels == 127) | (labels == 128)).all(),
          "Mask values must be 0 (background), 255 (car), or 127/128 (unknown)")
    return labels


def _points(points, size, label):
    """Validate native pixel centres before any rounding or resampling."""
    check(isinstance(points, list) and len(points) <= 10000, f"Supply a list of {label} points")
    for point in points:
        check(isinstance(point, list) and len(point) == 2 and all(
            type(x) in (int, float) and 0 <= x <= limit - 1 for x, limit in zip(point, size)
        ), f"Each {label} point must be a finite [x, y] inside the native image")
    return np.asarray(points, float).reshape(-1, 2)


def _polygon(spec, size):
    check(spec.keys() <= {"polygon", "ignore"}, "Only ignore polygons may accompany polygon")
    ignore = spec.get("ignore", [])
    check(isinstance(ignore, list) and len(ignore) <= 256, "Supply a list of ignore polygons")
    labels = np.zeros(size[::-1], np.uint8)
    for i, points in enumerate([spec["polygon"], *ignore]):
        xy = np.rint(_points(points, size, "polygon")).astype(np.int32)
        check(len(xy) >= 3 and cv.contourArea(xy) > 0, "Each polygon needs nonzero area in native pixels")
        # Fill separately so overlapping ignore regions stay unknown.
        cv.fillPoly(labels, [xy], 127 if i else 255)
    return labels


def _segment(photo, labels):
    # OpenCV's RNG is thread-local. Seed a disposable worker, never the caller's stream.
    cv.setRNGSeed(1)
    cv.grabCut(photo, labels, None, None, None, 4, cv.GC_INIT_WITH_MASK)


def _grabcut(spec, photo, size):
    check(spec.keys() <= {"box", "keep", "drop"}, "Only keep and drop seeds may accompany box")
    check(photo is not None, "GrabCut needs a native BGR photo")
    w, h = size
    box = spec["box"]
    check(isinstance(box, list) and len(box) == 4 and all(type(x) is int for x in box),
          "Supply an integer box [left, top, right, bottom]")
    left, top, right, bottom = box
    check(0 <= left < right <= w and 0 <= top < bottom <= h, "GrabCut box outside image or empty")

    scale = min(1, _GRABCUT_EDGE / max(size))
    work = tuple(max(1, round(n * scale)) for n in size)
    ratio = np.divide(work, size)

    def pixels(xy):
        # Map pixel centres using the actual dimensions after rounding the shorter side.
        return np.floor((xy + 0.5) * ratio).astype(np.int32)

    first, last = np.array([left, top]), np.array([right - 1, bottom - 1])
    x0, y0 = pixels(first)
    x1, y1 = pixels(last) + 1
    labels = np.full(work[::-1], cv.GC_BGD, np.uint8)
    labels[y0:y1, x0:x1] = cv.GC_PR_FGD
    for key, value in (("keep", cv.GC_FGD), ("drop", cv.GC_BGD)):
        native = _points(spec.get(key, []), size, key)
        if key == "keep":
            check(((native >= first) & (native <= last)).all(), "Keep seeds must be inside the GrabCut box")
        mapped = pixels(native)
        check(len(np.unique(mapped, axis=0)) == len(mapped), f"{key} seeds collapse to one GrabCut pixel")
        x, y = mapped.T
        check((labels[y, x] != cv.GC_FGD).all(), "Keep and drop seeds conflict on the GrabCut image")
        labels[y, x] = value
    foreground = np.count_nonzero(labels)
    check(min(foreground, labels.size - foreground) >= 5,
          "GrabCut needs at least five foreground and five background samples")
    if work != size:
        photo = cv.resize(photo, work, interpolation=cv.INTER_AREA)
    check(np.any(photo != photo[0, 0]), "Blank photo. Supply a manual mask or polygon")
    try:
        with ThreadPoolExecutor(max_workers=1) as worker:
            worker.submit(_segment, photo, labels).result()
    except cv.error as exc:
        raise ValueError("GrabCut failed. Check the box and seeds or supply a manual mask") from exc
    car = (labels == cv.GC_FGD) | (labels == cv.GC_PR_FGD)
    return car.astype(np.uint8) * 255


def reference(spec, photo, size, width, base):
    """Return (car, valid, method) at preview size. GrabCut boxes exclude right and bottom.

    Manual masks and polygons use native resolution. GrabCut runs independently
    of any model on a photo capped at 900 px on its longest side, never enlarged.
    Inspect every candidate visually or replace it with a manual mask.
    """
    if spec is None:
        return None, None, None
    check(isinstance(size, (list, tuple)) and len(size) == 2
          and all(type(n) is int and 0 < n <= 30000 for n in (*size, width)),
          "Supply positive integer native dimensions and preview width up to 30000")
    w, h = size
    height, _ = pixel_grid(size, width)
    check(w * h <= 70_000_000 and 0 < height <= 3000 and height * width <= _MAX_VIEW_PIXELS,
          "Native or preview image size out of range")
    check(photo is None or (isinstance(photo, np.ndarray) and photo.dtype == np.uint8
                            and photo.shape == (h, w, 3)), "Expected a native uint8 BGR photo")
    if isinstance(spec, str) and spec.strip():
        labels, method = _manual(base / spec, (w, h)), "mask"
    elif isinstance(spec, dict) and "polygon" in spec:
        labels, method = _polygon(spec, (w, h)), "polygon"
    elif isinstance(spec, dict) and "box" in spec:
        labels, method = _grabcut(spec, photo, (w, h)), "grabcut"
    else:
        raise ValueError("Supply a mask path, polygon or GrabCut box")

    if labels.shape != (height, width):
        labels = cv.resize(labels, (width, height), interpolation=cv.INTER_NEAREST_EXACT)
    mask = labels == 255
    check(mask.any() and not mask.all(), f"Empty or blank {method} silhouette. Check the reference or seeds")
    return mask, mask | (labels == 0), method


def _boundary(car, valid):
    # Only a known background neighbour can witness an edge. Ignore holes and frame cuts do not.
    background = (valid & ~car).astype(np.uint8)
    return car & (cv.dilate(background, None) != 0)


def _distances(car, model, valid, extra, missing):
    a = _boundary(car, valid)
    mismatch = extra | missing

    def widest():
        field = np.pad(mismatch.astype(np.uint8), 1)
        distance = cv.distanceTransform(field, cv.DIST_L2, cv.DIST_MASK_PRECISE)
        return list(cv.minMaxLoc(distance[1:-1, 1:-1])[3])

    if not (extra.any() or missing.any()):
        return dict(p95_per_1000=0.0 if a.any() else None, peak_xy=None, peak_per_1000=None,
                    boundary_used=2 * int(a.sum()), boundary_unknown=0)
    b = _boundary(model, valid)
    if not a.any() or not b.any():
        # With no opposite contour, centre the crop on the widest visible mismatch.
        return dict(p95_per_1000=None, peak_xy=widest(), peak_per_1000=None,
                    boundary_used=0, boundary_unknown=int(a.sum() + b.sum()))

    # If a hidden edge could be closer, the nearest visible edge is not a
    # defensible match. Retain the pixel counts and identify censored samples.
    # A silhouette cut by the frame may continue outside it. Only censor
    # along a clipped target, not a narrow but fully visible island.
    def margin(silhouette):
        known = valid.astype(np.uint8)
        known[[0, -1]] &= ~silhouette[[0, -1]]
        known[:, [0, -1]] &= ~silhouette[:, [0, -1]]
        return None if known.all() else cv.distanceTransform(known, cv.DIST_L2, cv.DIST_MASK_PRECISE)

    samples = []
    peak, xy = 0, None
    for target, source, region, silhouette in ((a, b, extra, car), (b, a, missing, model)):
        distance = cv.distanceTransform((~target).astype(np.uint8), cv.DIST_L2, cv.DIST_MASK_PRECISE)
        available = margin(silhouette)
        if available is not None:
            supported = (distance == 0) | (distance < available)
            source = source & supported
        samples.append(distance[source])
        # A measured crop must be a supported boundary, not an interior
        # mismatch beside a hidden edge. Unmatched holes use the area fallback.
        _, value, _, point = cv.minMaxLoc(distance, mask=(source & region).astype(np.uint8))
        if value > peak:
            peak, xy = value, list(point)
    used = sum(map(len, samples))
    unit = 1000 / car.shape[1]
    return dict(p95_per_1000=float(np.percentile(np.concatenate(samples), 95)) * unit if used else None,
                peak_xy=xy if xy is not None else widest(), peak_per_1000=peak * unit if xy is not None else None,
                boundary_used=used, boundary_unknown=int(a.sum() + b.sum()) - used)


def compare(mask, valid, model):
    """Compare boolean silhouettes on known pixels; return BGR guides and descriptive metrics only."""
    check(all(isinstance(a, np.ndarray) and a.ndim == 2 and a.dtype == bool for a in (mask, valid, model))
          and mask.shape == valid.shape == model.shape and 0 < mask.size <= _MAX_VIEW_PIXELS,
          "Supply matching 2D boolean silhouette and validity arrays")
    car, model = mask & valid, model & valid
    overlap = car & model
    extra, missing = model & ~car, car & ~model
    intersection = int(np.count_nonzero(overlap))
    n_extra, n_missing = int(np.count_nonzero(extra)), int(np.count_nonzero(missing))
    union = intersection + n_extra + n_missing
    check(union, "No visible silhouette in the valid region")
    distances = _distances(car, model, valid, extra, missing)

    guide = cv.cvtColor(car.astype(np.uint8) * 255, cv.COLOR_GRAY2BGR)
    heat = np.full_like(guide, 24)
    heat[overlap] = 180
    heat[extra] = (0, 160, 255)
    heat[missing] = (255, 210, 0)
    guide[~valid] = heat[~valid] = 128
    return dict(reference=guide, heat=heat, iou=intersection / union, extra=n_extra, missing=n_missing,
                **distances)
