"""Find page insets and repeated exposures without changing the originals."""

import cv2 as cv
import numpy as np


def _runs(mask, n):
    jumps = np.diff(np.r_[False, mask, False].astype(np.int8))
    return [
        (int(a), int(b))
        for a, b in zip(np.flatnonzero(jumps == 1), np.flatnonzero(jumps == -1))
        if b - a >= n
    ]


def active_frame(image):
    """Find a single dominant rectangular print on a flat page. Never infer sensor calibration."""
    h, w = image.shape[:2]
    full = [0, 0, w, h]
    # A repeated, nearly solid page color is required on all four edges. Avoid clipping
    # white skies or floors just because the main subject is dark.
    corners = np.stack([image[0, 0], image[0, -1], image[-1, 0], image[-1, -1]]).astype(float)
    color = np.median(corners, axis=0)
    if np.max(np.abs(corners - color)) > 12:
        return None
    if image.ndim == 2:
        fg = np.abs(image.astype(np.int16) - int(color)) > 15
    else:
        lo = np.clip(color - 15, 0, 255).astype("uint8").tolist()
        hi = np.clip(color + 15, 0, 255).astype("uint8").tolist()
        fg = cv.inRange(image, tuple(lo), tuple(hi)) == 0
    y = _runs(fg.mean(1) > 0.42, max(16, 0.25 * h))
    if len(y) != 1:
        return None
    top, bottom = y[0]
    x = _runs(fg[top:bottom].mean(0) > 0.42, max(16, 0.28 * w))
    if len(x) != 1:
        return None
    left, right = x[0]
    box = [left, top, right, bottom]
    if box == full or (right - left) * (bottom - top) < 0.22 * w * h:
        return None
    border = min(left, top, w - right, h - bottom)
    if border < max(2, min(w, h) * 0.004):
        return None
    tile = fg[top:bottom, left:right]
    outside = np.r_[
        fg[top - 2 : top, left:right].ravel(),
        fg[bottom : bottom + 2, left:right].ravel(),
        fg[top:bottom, left - 2 : left].ravel(),
        fg[top:bottom, right : right + 2].ravel(),
    ]
    support = [tile[:2].mean(), tile[-2:].mean(), tile[:, :2].mean(), tile[:, -2:].mean()]
    if tile.mean() < 0.53 or min(support) < 0.53 or outside.mean() > 0.14:
        return None
    return dict(
        xyxy=box,
        center_px=[(left + right) / 2, (top + bottom) / 2],
        offset_px=[(left + right - w) / 2, (top + bottom - h) / 2],
        basis="page_candidate",
    )


def descriptor(im, region):
    h, w = im.shape[:2]
    x, y, x1, y1 = region["xyxy"] if region else [0, 0, w, h]
    gray = cv.cvtColor(im[y:y1, x:x1], cv.COLOR_BGR2GRAY)
    r = min(1.0, 900 / max(gray.shape))
    small = cv.resize(
        gray,
        (max(1, round(gray.shape[1] * r)), max(1, round(gray.shape[0] * r))),
        interpolation=cv.INTER_AREA,
    )
    sift = cv.SIFT_create(nfeatures=800, contrastThreshold=0.018)
    pts, m = sift.detectAndCompute(small, None)
    if m is None or not len(pts):  # a plain picture: OpenCV gives None or, from 5.1 on, an empty table
        return np.empty((0, 130), np.float32)
    xy = (np.array([p.pt for p in pts]) + 0.5) * [
        gray.shape[1] / small.shape[1],
        gray.shape[0] / small.shape[0],
    ] + [x, y]
    return np.column_stack([xy, m]).astype(np.float32)


def _fit(a, b, first_size, second_size):
    if min(len(a), len(b)) < 18:
        return None
    matches = cv.BFMatcher(cv.NORM_L2).knnMatch(
        np.ascontiguousarray(a[:, 2:]), np.ascontiguousarray(b[:, 2:]), k=2
    )
    good = sorted(
        (x for pair in matches if len(pair) == 2 for x, y in [pair] if x.distance < 0.73 * y.distance),
        key=lambda x: x.distance,
    )
    take = {}
    for hit in good:
        take.setdefault(hit.trainIdx, hit.queryIdx)
    if len(take) < 18:
        return None
    p = a[list(take.values()), :2].astype(float)
    q = b[list(take), :2].astype(float)
    cutoff = max(1.25, 0.0019 * max(second_size))
    T, mask = cv.estimateAffinePartial2D(
        p, q, method=cv.RANSAC, ransacReprojThreshold=cutoff, maxIters=1500, confidence=0.997
    )
    if T is None or mask is None or not np.isfinite(T).all():
        return None
    ok = mask.ravel() > 0
    if ok.sum() < 18 or ok.mean() < 0.48:
        return None
    errors = np.linalg.norm(p @ T[:, :2].T + T[:, 2] - q, axis=1)
    med = float(np.median(errors[ok]))
    if med > cutoff * 0.62:
        return None

    # Reject matches concentrated on e.g. a logo, wheel or watermark.
    def coverage(points, size):
        z = points[ok] / np.asarray(size)
        return float(cv.contourArea(cv.convexHull(z.astype("f"))))

    area = max(coverage(p, first_size), coverage(q, second_size))
    if area < 0.055:
        return None
    s = float(np.hypot(T[0, 0], T[1, 0]))
    if not 0.04 <= s <= 25:
        return None
    return dict(
        from_reference=T.tolist(),
        scale=s,
        inliers=int(ok.sum()),
        matches=len(take),
        median_px=med,
        coverage=area,
    )


def match(a, b, first_size, second_size):
    plain = _fit(a, b, first_size, second_size)
    if plain:
        return dict(plain, mirrored=False)
    if len(b) < 18:
        return None
    # Reflect coordinates AND SIFT bins for a mirrored export. A mirrored attachment is
    # only a hint, never a second physical side or a camera.
    mirror = b.copy()
    mirror[:, 0] = second_size[0] - mirror[:, 0]
    bins = b[:, 2:].reshape(-1, 4, 4, 8)
    mirror[:, 2:] = bins[:, ::-1, :, np.r_[0, 7:0:-1]].reshape(-1, 128)
    reflected = _fit(a, mirror, first_size, second_size)
    if reflected:
        t = reflected["from_reference"]
        t[0] = [-t[0][0], -t[0][1], second_size[0] - t[0][2]]
        return dict(reflected, mirrored=True)
    return None


def independent_groups(photos):
    """A connected group of exact or re-framed shots is one physical camera."""
    groups = {}
    for name, row in photos.items():
        key = row.get("exposure_id") or name
        groups.setdefault(key, []).append(name)
    return [v for v in groups.values() if len(v) > 1]


def match_project(photos, images):
    """Detect duplicates for legacy cases which have no survey metadata."""
    order = []
    for name, im in images.items():
        row = photos[name]
        desc = descriptor(im, active_frame(im))
        size = list(im.shape[1::-1])
        for other, earlier, dims in order:
            if row.get("exposure_id") and row.get("exposure_id") == photos[other].get("exposure_id"):
                continue
            hit = match(earlier, desc, dims, size)
            if hit:
                yield other, name, hit
                break
        order.append((name, desc, size))
