"""Visibility for local modelling previews. No Blender session or graphics context.

Bound memory by binning covered pixel centres in blocks. Depth is linear for ortho
and reciprocal distance for a calibrated camera. Coplanar ties favour the last face.
"""

import numpy as np


def visible(xy, z, tri, size, side=None, *, return_depth=False):
    """Return a triangle index at each pixel centre, or -1 outside the mesh.

    z must increase towards the viewer. side, if supplied, is a per-vertex
    signed filter in world space used to hide a distant mirrored door.
    With return_depth, also return the winning interpolated z in the input
    convention (including reciprocal depth), with -inf for empty pixels.
    """
    w, h = size
    best = np.full(h * w, -np.inf)
    ids = np.full(h * w, -1, np.int32)
    for offset in range(0, len(tri), 65536):
        faces = tri[offset : offset + 65536]
        a, b, c = xy[faces].transpose(1, 0, 2)
        lo = np.ceil(np.maximum(0, np.minimum(np.minimum(a, b), c)))
        hi = np.floor(np.minimum([w - 1, h - 1], np.maximum(np.maximum(a, b), c)))
        relevant = (hi[:, 0] >= lo[:, 0]) & (hi[:, 1] >= lo[:, 1])
        if side is not None:
            relevant &= side[faces].sum(1) >= 0
        index = np.flatnonzero(relevant)
        if not len(index):
            continue
        point = a[index]
        du, dv = b[index] - point, c[index] - point
        area = du[:, 0] * dv[:, 1] - du[:, 1] * dv[:, 0]
        keep = np.abs(area) > 1e-11
        if not keep.any():
            continue
        point, du, dv, area, index = (x[keep] for x in (point, du, dv, area, index))
        x0, y0 = lo[index].astype(np.int32).T
        nx, ny = hi[index].astype(np.int32).T - np.stack([x0, y0]) + 1
        ends = np.cumsum(nx * ny, dtype=np.int64)
        starts = np.r_[0, ends[:-1]]
        # A single near-camera triangle may be as large as the image.
        for start in range(0, int(ends[-1]), 196608):
            stop = min(int(ends[-1]), start + 196608)
            first = ends.searchsorted(start, side="right")
            last = ends.searchsorted(stop, side="left") + 1
            counts = np.minimum(ends[first:last], stop) - np.maximum(starts[first:last], start)
            i = np.repeat(np.arange(first, last), counts)
            loc = np.arange(start, stop) - starts[i]
            x = x0[i] + loc % nx[i]
            y = y0[i] + loc // nx[i]
            px, py = x - point[i, 0], y - point[i, 1]
            r = (px * dv[i, 1] - py * dv[i, 0]) / area[i]
            s = (du[i, 0] * py - du[i, 1] * px) / area[i]
            hit = (r >= -1e-8) & (s >= -1e-8) & (r + s <= 1.00000001)
            f = index[i[hit]]
            pixels = y[hit] * w + x[hit]
            p, q, t = z[faces[f]].T
            value = p + r[hit] * (q - p) + s[hit] * (t - p)
            np.maximum.at(best, pixels, value)
            win = value == best[pixels]
            ids[pixels[win]] = f[win] + offset
    ids = ids.reshape(h, w)
    return (ids, best.reshape(h, w)) if return_depth else ids
