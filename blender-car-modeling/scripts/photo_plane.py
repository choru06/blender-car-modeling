"""A common metric ruler on an authored plane. No depth estimation or fitting."""
from pathlib import Path

import cv2 as cv
import numpy as np

from quality import array, check, read
from shape_view import prepare


def _layout(bounds, width):
    fixed = [j for j, value in enumerate(bounds) if np.isscalar(value)]
    check(len(fixed) == 1, "Fix one axis and give ranges on the other two")
    k = fixed[0]
    a, b = [j for j in range(3) if j != k]
    rect = array([bounds[a], bounds[b]], (2, 2), "plane ranges")
    lo, hi = rect.T
    check((hi - lo >= .001).all() and abs(rect).max() <= 1.e6, "Supply increasing vehicle-scale mm ranges")
    anchor = array(bounds[k], (), "fixed coordinate").item()
    check(type(width) is int and 240 <= width <= 1440, "Use width 240..1440")
    scale = (width - 1) / (hi[0] - lo[0])
    span = scale * (hi[1] - lo[1])
    check(47 <= span <= 1439, "Choose a crop with 48..1440 pixels of height")
    h = round(span) + 1
    # Pixel centres at both ends, increasing vertical coordinates go up.
    origin = np.zeros(3)
    origin[[a, b, k]] = [lo[0], hi[1], anchor]
    pitch = np.eye(3)[[a, b]] * np.array([[1 / scale], [(lo[1] - hi[1]) / (h - 1)]])
    return (a, b, k), origin, pitch, (width, h)


def _frame(cam, k, origin, pitch, size):
    w, h = size
    corners = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]])
    xyz = origin + corners @ pitch
    if cam.kind:
        incidence = abs(cam.axes[2, k])
    else:
        distance = np.linalg.norm(cam.centre - xyz, axis=1)
        incidence = abs(cam.centre[k] - origin[k]) / max(distance.max(), 1.e-9)
    check(incidence > .08, "Grazing view of the proposed plane. Choose a different camera or axis")
    # Exact linear map from output raster to homogeneous source pixels.
    basis = np.vstack((pitch, origin)).T
    if cam.kind:
        transform = (cam.axes[:2] @ basis) * cam.scale[:, None]
        transform[:, 2] += cam.origin
        transform = np.vstack((transform, [0., 0., 1.]))
    else:
        basis[:, 2] -= cam.centre
        transform = cam.axes @ basis
        transform[:2] = cam.f * transform[:2] + cam.origin[:, None] * transform[2]
    photo, _ = cam.project(xyz)
    return transform, float(incidence), photo


def _trace(marks, cam, transform, origin, pitch, size):
    marks = array(marks, (None, 2), "native marks")
    check(0 < len(marks) <= 512 and (marks >= 0).all() and (marks < cam.size).all(), "Use visible guide marks")
    homogeneous = np.column_stack((marks, np.ones(len(marks)))) @ np.linalg.inv(transform).T
    out = []
    for x, y, d in homogeneous:
        if d > 1.e-12:
            xy = np.array([x, y]) / d
            if (xy >= -1.e-6).all() and (xy <= np.array(size) - 1 + 1.e-6).all():
                out.append((origin + xy @ pitch).round(3).tolist())
                continue
        out.append(None)
    return out


def _ticks(lo, hi, pitch):
    step = 10. ** np.floor(np.log10(72 * pitch))
    step *= next(k for k in (1, 2, 5, 10) if k * step >= 72 * pitch - 1.e-12)
    return np.arange(np.ceil(lo / step), np.floor(hi / step) + 1) * step


def _panel(photo, transform, axes, origin, pitch, size, name, report):
    w, h = size
    a, b, k = axes
    image = cv.imdecode(np.fromfile(photo, np.uint8), cv.IMREAD_COLOR)
    check(image is not None and image.shape[1::-1] == tuple(report["size_px"]), "Guide image size changed")
    options = dict(flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP, borderValue=(32, 26, 22))
    tile = cv.warpPerspective(image, transform, size, **options)
    valid = cv.warpPerspective(np.ones(image.shape[:2], np.uint8), transform, size,
                               flags=cv.INTER_NEAREST | cv.WARP_INVERSE_MAP)
    report["coverage"] = round(float(valid.mean()), 4)
    check(valid.any(), "Plane lies outside " + name)
    board = np.full((h + 59, w + 84, 3), (31, 25, 20), np.uint8)
    ink, dim, amber = (246, 244, 239), (189, 181, 164), (82, 188, 248)
    def label(x, y, msg, color=dim, scale=.43):
        cv.putText(board, str(msg), (x, y), cv.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv.LINE_AA)
    label(6, 21, name[:min(20, (w - 120) // 11)], ink, .52)
    label(w - 104, 21, f'Assumed  {"XYZ"[k]} = {origin[k]:g} mm', amber)
    label(5, h + 49, "XYZ"[a])
    label(2, 46, "XYZ"[b])
    under = tile.copy()
    for axis, step, n in ((a, pitch[0, a], w), (b, pitch[1, b], h)):
        for val in _ticks(*sorted([origin[axis], origin[axis] + step * (n - 1)]), abs(step)):
            pos = int(round((val - origin[axis]) / step))
            if axis == a:
                cv.line(under, (pos, 0), (pos, h - 1), ink, 1)
                label(44 + pos, h + 49, f"{val:g}")
            else:
                cv.line(under, (0, pos), (w - 1, pos), ink, 1)
                label(12, 34 + pos, f"{val:g}")
    cv.addWeighted(tile, .72, under, .28, 0, tile)
    for p in report.get("trace_mm", []):
        if p is not None:
            xy = (np.asarray(p) - origin) @ pitch.T / np.sum(pitch ** 2, axis=1)
            pos = tuple(np.rint(xy).astype(int))
            cv.circle(tile, pos, 4, (20, 21, 22), 3, cv.LINE_AA)
            cv.circle(tile, pos, 4, amber, 1, cv.LINE_AA)
    board[29:29 + h, 61:61 + w] = tile
    return board


def plane(reference, views, path=None, *, x, y, z, feature=None, width=900):
    """Compare guide photographs on one explicit plane. See references/photo-plane.md."""
    source = Path(reference).resolve(strict=True)
    doc = read(source)
    specs = doc["views"]
    check(isinstance(views, (tuple, list)) and 1 <= len(views) <= 4 and len(set(views)) == len(views)
          and all(v in specs and specs[v].get("use", "guide") == "guide" for v in views),
          "Select one to four distinct guide names")
    check(feature is None or isinstance(feature, str) and feature.strip(), "Name a feature")
    if path is not None:
        path = Path(path)
        check(path.suffix.lower() in (".png", ".jpg", ".jpeg"), "Choose a new PNG or JPEG path")
    axes, origin, pitch, size = _layout((x, y, z), width)
    k = axes[-1]
    cases = prepare({}, {key: dict(v, features={}) for key, v in specs.items()
                         if key in views or v.get("use") == "check"}, doc.get("dimensions", {}), source.parent,
                    images=doc.get("images"))
    lookup = {key: (cam, photo) for key, cam, photo, _, _ in cases}
    result = dict(assumed_mm={"XYZ"[k]: float(origin[k])}, origin_mm=origin.tolist(),
                  mm_per_pixel=pitch.tolist(), crop_size=list(size), views={})
    boards = []
    for name in views:
        cam, photo = lookup[name]
        transform, incidence, corners = _frame(cam, k, origin, pitch, size)
        info = dict(size_px=list(cam.size), minimum_incidence=round(incidence, 4),
                    corners_px=corners.round(3).tolist())
        result["views"][name] = info
        if feature is not None:
            features = specs[name].get("features", {})
            check(feature in features, f"{name}: feature missing")
            info["trace_mm"] = _trace(features[feature]["mark"], cam, transform, origin, pitch, size)
        if path is not None:
            check(photo is not None, name + ": need a guide photo to draw the plane")
            boards.append(_panel(photo, transform, axes, origin, pitch, size, name, info))
    if boards:
        ok, data = cv.imencode(path.suffix.lower(), np.vstack(boards))
        check(ok, "Cannot encode plane image")
        with path.open("xb") as file:
            file.write(data)
    return result
