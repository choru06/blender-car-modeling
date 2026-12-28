"""Suggest physical corners on calibrated working photos. No mesh or camera edits."""

import cv2 as cv
import numpy as np

from quality import array, check
from shape_view import pixel_grid


def _tile(image, centre, axes, rx, ry):
    # Sample a small rotated rectangle. Never correlate with a padded image border.
    span = abs(axes) @ [rx, ry]
    check((centre >= span).all() and (centre + span <= np.array(image.shape[::-1]) - 1).all(),
          "Patch or search reaches the image border")
    matrix = np.column_stack((axes, centre - axes @ [rx, ry]))
    return cv.warpAffine(image, matrix, (2 * rx + 1, 2 * ry + 1),
                         flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)


def _corner(image, seed, snap):
    if not snap:
        return seed
    r = snap + 6
    centre = seed.round()
    tile = _tile(image, centre, np.eye(2), r, r)
    corners = cv.goodFeaturesToTrack(tile, 0, .1, 4, blockSize=5)
    check(corners is not None, "No distinct corner near seed")
    cv.cornerSubPix(tile, corners, (3, 3), (-1, -1), (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 20, .01))
    points = corners[:, 0] + centre - r
    dist = np.linalg.norm(points - seed, axis=1)
    i = dist.argmin()
    check(dist[i] <= snap, "No distinct corner near seed")
    rivals = (dist <= min(snap, dist[i] + 1)) & (np.linalg.norm(points - points[i], axis=1) > 1)
    check(not rivals.any(), "Ambiguous source corners. Click closer")
    return points[i]


def _jac(cam, xyz, axis):
    # Image derivatives along the two free axes of the assumed local plane.
    x, y, z = cam.axes @ (xyz - cam.centre)
    jac = cam.f / z * (cam.axes[:2] - np.outer(np.array([x, y]) / z, cam.axes[2]))
    return np.delete(jac, axis, 1)


def _peak(scores):
    y, x = np.unravel_index(scores.argmax(), scores.shape)
    peak = float(scores[y, x])
    check(peak >= .8, "Weak patch match")
    check(0 < x < scores.shape[1] - 1 and 0 < y < scores.shape[0] - 1, "Peak at search limit")
    j, i = np.ogrid[:scores.shape[0], :scores.shape[1]]
    check(not ((scores > peak - .07) & ((i - x)**2 + (j - y)**2 >= 16)).any(),
          "Ambiguous or repeated patch")
    left = scores[[y, y - 1], [x - 1, x]]
    right = scores[[y, y + 1], [x + 1, x]]
    curvature = 2 * peak - left - right
    check((curvature > 1.e-4).all(), "Flat correlation peak")
    return np.array([x, y]) + .5 * (right - left) / curvature, peak


def _search(a, source, uv, b, target, axis, bounds, noise):
    ray = a.axes[2] + ((uv - a.origin) / a.f) @ a.axes[:2]
    ray /= np.linalg.norm(ray)
    check(abs(ray[axis]) > .2, "Grazing view of the assumed plane")
    depth = (bounds - a.centre[axis]) / ray[axis]
    check(depth.min() > 1, "Range behind source camera")
    xyz = a.centre + depth[:, None] * ray
    other = xyz - b.centre
    other /= np.maximum(np.linalg.norm(other, axis=1, keepdims=True), 1.e-9)
    check((other[:, axis] * np.sign(ray[axis]) > .2).all(), "Grazing or opposite view of the assumed plane")
    check(abs(other @ ray).max() < np.cos(np.radians(2)), "Weak parallax. Choose a wider baseline")
    ends, _ = b.project(xyz)
    dx, dy = ends[1] - ends[0]
    length = np.hypot(dx, dy)
    check(2 <= length <= 1024, "Choose a range spanning 2..1024 target pixels")

    # The centre travels along the epipolar segment. Only the patch uses the plane approximation.
    axes = np.array([[dx, -dy], [dy, dx]]) / length
    mid = xyz.mean(axis=0)
    warp = _jac(a, mid, axis) @ np.linalg.inv(_jac(b, mid, axis)) @ axes
    r, half, band = 12, int(np.ceil(length / 2)) + 1, int(np.ceil(2 * noise)) + 1
    patch = _tile(source, uv, warp, r, r)
    check(patch.std() >= 6 and cv.cornerMinEigenVal(patch, 9)[r, r] > .0004, "Weak corner texture")
    centre = ends.mean(axis=0)
    strip = _tile(target, centre, axes, r + half, r + band)
    peak, score = _peak(cv.matchTemplate(strip, patch, cv.TM_CCOEFF_NORMED))
    step = peak - [half, band]
    check(abs(step[0]) <= length / 2 and abs(step[1]) <= 2 * noise, "Match outside search range")
    return centre + axes @ step, score


def match(s, views, seeds, *, x=None, y=None, z=None, width=None, snap_px=6, noise_px=1.5):
    """Return one (XYZ mm or None, info) per seed in views[0]. See references/photo-match.md."""
    check(isinstance(views, (tuple, list)) and len(views) >= 2 and all(isinstance(k, str) for k in views)
          and len(set(views)) == len(views), "Choose distinct working photos")
    ranges = [x, y, z]
    fixed = [k for k, value in enumerate(ranges) if value is not None]
    check(len(fixed) == 1, "Give one x, y or z range in mm")
    axis = fixed[0]
    bounds = array(ranges[axis], (2,), "axis range")
    check(bounds[0] < bounds[1] and abs(bounds).max() <= 1.e6, "Use increasing vehicle-scale mm bounds")
    check(type(snap_px) is int and 0 <= snap_px <= 32, "Use snap_px of 0..32 native pixels")
    check(type(noise_px) in (float, int) and 0 < noise_px <= 10, "Use noise_px in (0, 10] native pixels")
    clicks = array(seeds, (None, 2), "source seeds")
    check(1 <= len(clicks) <= 512, "Use 1..512 source seeds")

    cases = {k: (cam, path) for k, cam, path, _, _ in s._guides(set(views))}
    check(all(k in cases and not cases[k][0].kind and cases[k][1] for k in views),
          "Choose calibrated working photos")
    g = s.guides()
    g._working(views)
    first = views[0]
    a = cases[first][0]
    if width is not None:
        check(type(width) is int and 1 < width <= 30000, "Use the uncropped displayed width")
        height, scale = pixel_grid(a.size, width)
        check(height > 1 and (clicks >= 0).all() and (clicks < [width, height]).all(),
              "Seeds outside displayed image")
        clicks = (clicks + .5) / scale - .5
    check((clicks >= 0).all() and (clicks < a.size).all(), "Seeds outside source photo")

    # Decode each working image once. Keep only the source and current target.
    rows = [(None, dict(pixels={}, score=1., roundtrip_px=0.)) for _ in clicks]
    for name in views:
        if all("warning" in info for _, info in rows):
            break
        b, path = cases[name]
        image = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_GRAYSCALE)
        check(image is not None and image.shape[::-1] == b.size, "Guide image size changed")
        if name == first:
            source = image
        for i, (_, info) in enumerate(rows):
            if "warning" in info:
                continue
            pixels = info["pixels"]
            try:
                if name == first:
                    pixels[first] = _corner(source, clicks[i], snap_px).tolist()
                    continue
                uv = np.asarray(pixels[first])
                xy, forward = _search(a, source, uv, b, image, axis, bounds, noise_px)
                back, reverse = _search(b, image, xy, a, source, axis, bounds, noise_px)
                error = float(np.linalg.norm(uv - back))
                check(error <= 1.5, "Round trip misses source corner")
                pixels[name] = xy.tolist()
                info["score"] = min(info["score"], forward, reverse)
                info["roundtrip_px"] = max(info["roundtrip_px"], error)
            except ValueError as exc:
                rows[i] = None, dict(warning=f"{name} {exc}")
        del image
    for i, (_, info) in enumerate(rows):
        if "warning" in info:
            continue
        xyz, metrics = g.anchors({k: [p] for k, p in info["pixels"].items()}, noise_px=noise_px)[0]
        if xyz is None:
            rows[i] = None, metrics
        elif not bounds[0] <= xyz[axis] <= bounds[1]:
            rows[i] = None, dict(warning="Fit outside the supplied range")
        else:
            rows[i] = xyz, dict(info, **metrics)
    return rows
