"""Conservative outer limits from reviewed silhouettes, before authoring any panels."""

import cv2 as cv
import numpy as np

from mesh_study import _output
from quality import check, file_id
from review_masks import _manual, _polygon


def _values(values, count):
    check(isinstance(values, (list, tuple, np.ndarray)) and np.ndim(values) == 1
          and 1 <= len(values) <= count and all(
              isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
              and -100000 <= v <= 100000 for v in values), "Supply bounded finite mm coordinates")
    return np.array(values, float)


def _axis(bounds, step):
    a = _values(bounds, 2)
    check(len(a) == 2 and 0 < a[1] - a[0] <= 767 * step, "Use increasing bounds and at most 768 samples")
    points = np.linspace(*a, max(3, int(np.ceil((a[1] - a[0]) / step)) + 1))
    return points, np.r_[a[0], (points[1:] + points[:-1]) / 2, a[1]]


def _cameras(study, masks):
    check(isinstance(masks, dict) and 2 <= len(masks) <= 6 and all(
        k in study._views and study._views[k].get("use", "guide") == "guide" for k in masks),
        "Name two to six working guides")
    cases = study._guides(set(masks))
    used, cameras = set(), {}
    if any(isinstance(v, str) for v in masks.values()):
        used.update(("photo", file_id(study._base / v["image"])) for v in study._views.values()
                    if v.get("use") == "check" and v.get("image"))
    for name, cam, _, _, _ in cases:
        identity = ("ortho", cam.kind) if cam.kind else ("centre", *cam.centre.round(3))
        sources = cam.sources | {identity}
        check(not used.intersection(sources), "Duplicate photo or camera")
        used.update(sources | cam.reserved)
        check(cam.size[0] * cam.size[1] <= 16_000_000, "Use masks up to 16 MP")
        cameras[name] = cam
    for spec in masks.values():
        if isinstance(spec, str) and spec.strip():
            path = (study._base / spec).resolve()
            check(path.is_file(), "Missing reviewed mask")
            keys = {("photo", path), ("photo", file_id(path))}
            check(not keys.intersection(used), "Duplicate mask or reused photo")
            used.update(keys)
        else:
            check(isinstance(spec, dict) and "polygon" in spec and "box" not in spec,
                  "Use a reviewed mask path or polygon. No GrabCut boxes")
    return cameras


def _tables(spec, size, base):
    # Keep native labels. Even one ignored pixel can conceal the true edge.
    labels = _manual(base / spec, size) if isinstance(spec, str) else _polygon(spec, size)
    check(labels.min() == 0 and labels.max() == 255, "Need known car and background")
    unknown = (labels != 0) & (labels != 255)
    return cv.integral((labels != 0).view('uint8')), cv.integral(unknown.view('uint8')) if unknown.any() else None


def _project(cam, corners, tables, margin):
    # With positive depth, each projected cell lies inside its four corners' pixel box.
    uv, _ = cam.project(corners.reshape(-1, 3))
    check(np.isfinite(uv).all(), "Invalid projection")
    uv = uv.reshape(*corners.shape[:2], 2)
    kernel = np.ones((2, 2), np.uint8)
    lo = np.ceil(cv.erode(uv, kernel, anchor=(0, 0))[:-1, :-1] - margin - .50000001)
    hi = np.floor(cv.dilate(uv, kernel, anchor=(0, 0))[:-1, :-1] + margin + .50000001) + 1
    known = ((lo >= 0) & (hi <= cam.size)).all(axis=2)
    l, t = np.moveaxis(lo.clip(0, cam.size).astype(np.int32), 2, 0)
    r, b = np.moveaxis(hi.clip(0, cam.size).astype(np.int32), 2, 0)

    def touches(table):
        return table[b, r] - table[t, r] - table[b, l] + table[t, l] > 0

    possible, unknown = tables
    if unknown is not None:
        known &= ~touches(unknown)
    return known, known & ~touches(possible)


def _limit(known, blocked, across, edges, x, cams, *, roof=False, low=False):
    # Find the outermost survivor INCLUDING unknowns. Never fall back to an inner island.
    if roof:
        known, blocked = known.T, blocked.T
    free = blocked == 0
    n = free.shape[1]
    i = free.argmax(1) if low else n - 1 - free[:, ::-1].argmax(1)
    j = i + (-1 if low else 1)
    row = np.arange(len(i))
    seen = known[row, i]
    cut = blocked[row, j.clip(0, n - 1)]
    bound = edges[i if low else i + 1]
    yz = (across, bound) if roof else (bound, across)
    xyz = np.column_stack((np.full(len(i), x), *yz))
    # One view must witness the transition and a second must cross it locally.
    supported = np.zeros(len(i), bool)
    rays = []
    for k, cam in enumerate(cams):
        ray = np.broadcast_to(cam.axes[2], xyz.shape) if cam.kind else xyz - cam.centre
        ray = ray / np.linalg.norm(ray, axis=1, keepdims=True)
        for h, other in enumerate(rays):
            pair = (1 << k) | (1 << h)
            crossing = abs((ray * other).sum(1)) < np.cos(np.deg2rad(5))
            supported |= crossing & ((seen & pair) == pair) & ((cut & pair) != 0)
        rays.append(ray)
    return np.where(free.any(1) & (j >= 0) & (j < n) & supported, bound, np.nan)


def sections(study, masks, *, x, y, z, step_mm=10, margin_px=1, path=None):
    """Sample axle-mm YZ envelopes at X stations. See references/photo-sections.md."""
    check(type(step_mm) in (int, float) and .1 <= step_mm <= 1000
          and type(margin_px) in (int, float) and 0 <= margin_px <= 100, "Check step_mm and margin_px")
    xs = _values(x, 24)
    check(len(np.unique(xs)) == len(xs), "Choose distinct X stations")
    ys, ye = _axis(y, step_mm)
    zs, ze = _axis(z, step_mm)
    shape = (len(xs), len(zs), len(ys))
    check(np.prod(shape) <= 4_000_000, "Use fewer stations or a coarser step")
    cams = _cameras(study, masks)
    known, blocked = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)
    corners = np.empty((len(ze), len(ye), 3))
    corners[..., 1], corners[..., 2] = ye, ze[:, None]
    reports = [dict(x_mm=float(v), coverage={}) for v in xs]
    for k, (name, cam) in enumerate(cams.items()):
        tables = _tables(masks[name], cam.size, study._base)
        for i, station in enumerate(xs):
            corners[..., 0] = station
            valid, outside = _project(cam, corners, tables, margin_px)
            known[i][valid] |= 1 << k
            blocked[i][outside] |= 1 << k
            reports[i]["coverage"][name] = round(float(valid.mean()), 4)
        del tables

    limits, panels = [], []
    for i, station in enumerate(xs):
        args = (station, cams.values())
        a, b = known[i], blocked[i]
        left = _limit(a, b, zs, ye, *args, low=True)
        right = _limit(a, b, zs, ye, *args)
        top = _limit(a, b, ys, ze, *args, roof=True)
        limits.append((left, right, top))
        free = b == 0
        count = sum(np.isfinite(v).sum() for v in limits[-1])
        expected = 2 * free.any(1).sum() + free.any(0).sum()
        status = ("empty" if not expected else "underconstrained" if not count else
                  "partial" if count < expected else "bounded")
        reports[i]["status"] = status
        if path is not None:
            panels.append(_panel(station, ys, zs, free, a, limits[-1], status))
    if panels:
        cols = min(4, int(np.ceil(np.sqrt(len(panels)))))
        panels.extend([np.zeros_like(panels[0])] * (-len(panels) % cols))
        _output(np.vstack([np.hstack(panels[i:i + cols]) for i in range(0, len(panels), cols)]), path)
    left, right, top = map(np.stack, zip(*limits))
    return dict(x_mm=xs, y_mm=ys, z_mm=zs, y_min_mm=left, y_max_mm=right, z_max_mm=top, stations=reports)


def _panel(x, y, z, free, known, limits, status):
    img = np.full((304, 400, 3), (34, 29, 24), np.uint8)
    scale = min(313 / np.ptp(y), 222 / np.ptp(z))
    w, h = (max(2, round(np.ptp(axis) * scale) + 1) for axis in (y, z))
    tile = img[36:36 + h, 63:63 + w]
    code = np.where(~free, 0, np.where(known & (known - 1), 1, 2)).astype(np.uint8)
    palette = np.array([(53, 45, 38), (138, 111, 79), (60, 146, 208)], np.uint8)
    tile[:] = palette[cv.resize(code[::-1], (w, h), interpolation=cv.INTER_NEAREST_EXACT)]

    def label(u, v, text):
        cv.putText(img, text, (u, v), cv.FONT_HERSHEY_SIMPLEX, .42, (234, 232, 228), 1, cv.LINE_AA)

    label(9, 20, f"X {x:g} mm    {status}")
    label(4, 44, f"{z[-1]:g}")
    label(4, 35 + h, f"{z[0]:g}")
    label(63, 275, f"Y {y[0]:g} to {y[-1]:g} mm     Z up")
    label(9, 296, "Cyan limits    Amber <2 views    Blue possible")
    for yy, zz in ((limits[0], z), (limits[1], z), (y, limits[2])):
        good = np.isfinite(yy + zz)
        u = np.rint((yy[good] - y[0]) * (w - 1) / np.ptp(y)).astype(int)
        v = np.rint((z[-1] - zz[good]) * (h - 1) / np.ptp(z)).astype(int)
        tile[v, u] = (255, 248, 83)
    return img
