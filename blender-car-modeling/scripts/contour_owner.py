"""Check what is in front of a selected contour at the original subpixel coordinate."""

import numpy as np


def _front(data, cam, pixels):
    """Nearest triangle along each requested ray. Project once and bound temporary arrays."""
    uv, z = cam.project(data["points"])
    tri = data["tri"]
    hits = [None] * len(pixels)
    best = np.full(len(pixels), -np.inf)
    coords = np.asarray(pixels)
    for start in range(0, len(tri), 65536):
        faces = tri[start:start+65536]
        a, b, c = uv[faces].transpose(1, 0, 2)
        lo = np.minimum(np.minimum(a, b), c) - 1.e-7
        hi = np.maximum(np.maximum(a, b), c) + 1.e-7
        for k, (x, y) in enumerate(coords):
            ids = np.flatnonzero((lo[:, 0] <= x) & (hi[:, 0] >= x) & (lo[:, 1] <= y) & (hi[:, 1] >= y))
            if not len(ids):
                continue
            r = a[ids]
            u, v, q = b[ids] - r, c[ids] - r, [x, y] - r
            det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
            live = abs(det) > 1.e-10
            den = np.where(live, det, 1.)
            f = (q[:, 0] * v[:, 1] - q[:, 1] * v[:, 0]) / den
            g = (u[:, 0] * q[:, 1] - u[:, 1] * q[:, 0]) / den
            weights = np.column_stack((1 - f - g, f, g))
            valid = live & (weights >= -1.e-9).all(1)
            if not valid.any():
                continue
            ids = ids[valid]
            d = z[faces[ids]]
            depth = (weights[valid] * (d if cam.kind else 1 / d)).sum(1)
            if not cam.kind:
                depth = 1 / depth
            win = int(depth.argmax())
            if depth[win] > best[k]:
                best[k] = depth[win]
                hits[k] = str(data["names"][data["part"][start + ids[win]]])
    return hits, best


def owners(data, row, index):
    """All modeled triangles act as opaque, including glazing. No photo or reference edit."""
    cam = row["cam"]
    pixel = row["hit"][index]
    if not row["ok"][index] or (pixel < 0).any() or (pixel >= cam.size).any():
        return {}
    k = int(row["ok"][:index].sum())
    names, nearest = _front(data, cam, [pixel, row["marks"][index]])
    result = dict(at_projection=names[0], at_mark=names[1])
    if names[0] is not None:
        _, depth = cam.project(row["xyz"][k:k+1])
        gap = nearest[0] - depth[0]
        if gap > .1:
            result.update(hidden_by=names[0], ahead_mm=round(float(gap), 4))
    return result
