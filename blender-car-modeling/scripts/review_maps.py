"""Visible surface diagnostics in a fixed guide camera. All images use OpenCV BGR."""

import numpy as np

from preview_raster import visible
from quality import check
from shape_view import palette


def _bands(shape):
    """Bound temporary face, colour and edge arrays even on a dense view."""
    step = max(1, 65536 // shape[1])
    for row in range(0, shape[0], step):
        yield slice(row, row + step)


def raster(model, cam, width):
    """Return mask, axial depth (mm, nearer is larger), clay, face normals and part IDs."""
    scale = width / cam.size[0]
    h = int(round(cam.size[1] * scale))
    check(0 < width <= 4096 and 0 < h <= 3000, "Use a positive preview size up to 4096 x 3000")
    points, tri = model["points"], model["tri"]
    uv, z = cam.project(points)
    ids, best = visible(
        (uv + 0.5) * scale - 0.5, z if cam.kind else -1 / z, tri, (width, h), return_depth=True
    )
    mask = ids >= 0
    depth = np.full(ids.shape, np.nan, np.float32)
    if cam.kind:
        np.copyto(depth, best, where=mask)
    else:
        np.divide(-1.0, best, out=depth, where=mask)
    del uv, z, best

    clay = np.full((h, width, 3), (224, 228, 227), np.uint8)
    normal = np.zeros_like(clay)
    colours = palette(model)
    # Camera rows point right, down and (for perspective only) away from the viewer.
    axes = cam.axes * np.array([1, -1, 1 if cam.kind else -1])[:, None]
    for rows in _bands(ids.shape):
        hit = mask[rows]
        if not hit.any():
            continue
        faces, lookup = np.unique(ids[rows][hit], return_inverse=True)
        parts = model["part"][faces]
        a, b, c = points[tri[faces]].transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        n = n / np.maximum(1e-9, np.linalg.norm(n, axis=1, keepdims=True))
        light = 0.60 + 0.32 * np.maximum(0, n[:, 2]) + 0.18 * np.abs(n @ cam.axes[2])
        shade = np.clip(colours[parts] * light[:, None], 0, 255).astype(np.uint8)
        bgr = np.rint(127.5 * (1 + n @ axes[::-1].T)).clip(0, 255).astype(np.uint8)
        clay[rows][hit] = shade[lookup]
        normal[rows][hit] = bgr[lookup]
        # The triangle buffer is no longer needed once this band has been shaded.
        ids[rows][hit] = parts[lookup]
    return dict(mask=mask, depth=depth, clay=clay, normal=normal, part=ids)


_GREY = (32, 32, 32)
_RED = (0, 0, 255)
_CYAN = (255, 255, 0)
_CHANGE = np.rint(np.vstack((
    np.linspace((255, 0, 0), _GREY, 256),
    np.linspace(_GREY, _RED, 256)[1:],
))).astype(np.uint8)


def deltas(before, after, limit_mm=12.0):
    """Signed new minus old depth. Only the colour scale clips at limit_mm."""
    check(np.isfinite(limit_mm) and limit_mm > 0, "Use a positive finite depth limit")
    old, new = before["mask"], after["mask"]
    check(
        old.shape == new.shape == before["depth"].shape == after["depth"].shape,
        "Compare frames at the same resolution",
    )
    common = old & new
    overlap = int(np.count_nonzero(common))
    heat = np.zeros((*old.shape, 3), np.uint8)
    heat[new & ~old] = (0, 191, 255)
    heat[old & ~new] = _CYAN
    result = dict(
        heat=heat, overlap=overlap, gained=int(np.count_nonzero(new)) - overlap,
        lost=int(np.count_nonzero(old)) - overlap, p95_mm=None, peak_mm=None, peak_xy=None,
    )
    if not overlap:
        return result

    # Keep just one sample per common pixel for the exact percentile.
    samples = np.empty(overlap, np.float32)
    offset = 0
    for rows in _bands(common.shape):
        hit = common[rows]
        if not hit.any():
            continue
        change = after["depth"][rows][hit] - before["depth"][rows][hit]
        signed = np.clip(change / limit_mm, -1, 1)
        heat[rows][hit] = _CHANGE[255 + np.rint(signed * 255).astype(np.int16)]
        values = samples[offset : offset + len(change)]
        np.abs(change, out=values)
        offset += len(change)
        i = values.argmax()
        if result["peak_mm"] is None or values[i] > result["peak_mm"]:
            y, x = divmod(int(np.flatnonzero(hit)[i]), old.shape[1])
            result.update(peak_mm=float(values[i]), peak_xy=(x, rows.start + y))
    result["p95_mm"] = float(np.percentile(samples, 95, overwrite_input=True))
    return result


# 0 = plain field, 1..254 = touching parts, 255 = background between distinct parts.
_SEAM = np.rint(np.vstack((_GREY, np.linspace((0, 255, 255), _RED, 254), _CYAN))).astype(np.uint8)


def _scan(part, depth, levels, limit_mm, max_slot):
    y, x = np.nonzero(part[:, :-1] != part[:, 1:])
    left, right = part[y, x], part[y, x + 1]
    touching = (left >= 0) & (right >= 0)
    v, u = y[touching], x[touching]
    jump = np.abs(depth[v, u] - depth[v, u + 1])
    level = 1 + np.rint(253 * np.minimum(jump / limit_mm, 1)).astype(np.uint8)
    for col in (u, u + 1):
        levels[v, col] = np.maximum(levels[v, col], level)

    # Consecutive transitions in a row enclose a single constant run.
    slots = (
        (y[:-1] == y[1:]) & (right[:-1] < 0) & (left[:-1] != right[1:])
        & (x[1:] - x[:-1] <= max_slot)
    )
    i = np.flatnonzero(slots)
    if len(i):
        # Runs are disjoint. A prefix sum fills every selected interval in the band at once.
        marks = np.zeros(part.shape, np.int8)
        marks[y[i], x[i] + 1] = 1
        marks[y[i], x[i + 1] + 1] = -1
        np.cumsum(marks, axis=1, dtype=np.int8, out=marks)
        levels[marks != 0] = 255


def seams(frame, limit_mm=30.0):
    """Show four-neighbour part depth steps and slots up to max(2 px, 1% of image width)."""
    check(np.isfinite(limit_mm) and limit_mm > 0, "Use a positive finite depth limit")
    part, depth = frame["part"], frame["depth"]
    levels = np.zeros(part.shape, np.uint8)
    max_slot = max(2, part.shape[1] // 100)
    for p, z, field in ((part, depth, levels), (part.T, depth.T, levels.T)):
        for rows in _bands(p.shape):
            _scan(p[rows], z[rows], field[rows], limit_mm, max_slot)
    return _SEAM[levels]
