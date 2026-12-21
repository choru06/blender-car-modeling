"""Surface-wide controls to complement local station and lip inspections. Quantities in mm."""

import numpy as np
from quality import check, summary, array


def connected(faces):
    """Edge-connected triangle components. A shared corner does not make a single skin."""
    n = len(faces)
    check(n >= 1, "Empty evaluated surface")
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = e.astype(np.int64)
    ids = np.arange(len(e)) % n
    a, b = e.T
    tag = np.minimum(a, b) * (int(e.max()) + 1) + np.maximum(a, b)
    order = np.argsort(tag, kind="stable")
    left = order[:-1]
    right = order[1:]
    match = tag[left] == tag[right]
    i, j = left[match], right[match]
    p, q = ids[i], ids[j]
    parent = np.arange(n)
    while len(p):
        p, q = parent[p], parent[q]
        active = p != q
        if not active.any():
            break
        p, q = p[active], q[active]
        np.minimum.at(parent, np.maximum(p, q), np.minimum(p, q))
        while not np.array_equal(parent, parent[parent]):
            parent = parent[parent]
    _, size = np.unique(parent, return_counts=True)
    _, counts = np.unique(tag, return_counts=True)
    return dict(
        components=len(size),
        largest_triangles=sorted(size.tolist(), reverse=True)[:10],
        boundary_edges=int(np.sum(counts == 1)),
        nonmanifold_edges=int(np.sum(counts > 2)),
        inconsistent_orientation=int(np.sum(a[i] == a[j])),
    )


def extent(p):
    lo = p.min(0)
    hi = p.max(0)
    return dict(
        lo_mm=lo,
        hi_mm=hi,
        length_mm=hi[0] - lo[0],
        width_mm=hi[1] - lo[1],
        height_mm=hi[2],
        center_x_mm=0.5 * (lo[0] + hi[0]),
        center_y_mm=0.5 * (lo[1] + hi[1]),
    )


def area_points(vertices, faces, samples, seed):
    p = vertices[faces]
    a = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area = np.linalg.norm(a, axis=1)
    check(area.sum() > 1e-7, "No nondegenerate surface")
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(area), size=samples, p=area / area.sum())
    u = rng.random((samples, 2))
    u[u.sum(1) > 1] = 1 - u[u.sum(1) > 1]
    weights = np.column_stack([u, 1 - u.sum(1)])
    return (weights[:, :, None] * p[idx]).sum(1)


def drift(pts, distance):
    values = summary(distance)
    values["xyz_mm"] = pts[values["worst"]]
    stations = []
    for bin_id in np.unique(np.floor(pts[:, 0] / 100)):
        mask = np.floor(pts[:, 0] / 100) == bin_id
        if mask.sum() < 16:
            continue
        d = distance[mask]
        stations.append(
            dict(
                x_mm=bin_id * 100 + 50,
                n=int(mask.sum()),
                p95=float(np.percentile(d, 95)),
                maximum=float(max(d)),
                worst_mm=pts[mask][d.argmax()],
            )
        )
    values["stations"] = stations
    return values


def contact(p, e, mat, spec):
    """Outer screen support or extremum on a line through a measured contour pixel.

    At a curved silhouette, the material point visible in another camera generally changes.
    Do not triangulate the apparent contacts as a single fixed point.
    """
    uv = array(spec["pixel"], (2,), "contour pixel")
    n = array(spec["out"], (2,), "outward direction")
    check(np.linalg.norm(n) > 1e-9, "Invalid contour direction")
    n /= np.linalg.norm(n)
    mode = spec.get("mode", "section")
    check(mode in ("section", "support"), "Use section or support")
    homogeneous = (p * 0.001) @ mat[:, :3].T + mat[:, 3]
    check(homogeneous[:, 2].min() > 1e-4, "Skin behind camera")
    pixels = homogeneous[:, :2] / homogeneous[:, 2:]
    span = pixels - uv
    d = span @ n
    if mode == "support":
        i = int(d.argmax())
        return dict(error_px=d[i], projection_px=pixels[i], contact_mm=p[i], indices=[i], weights=[1.0])
    t = span @ np.array([-n[1], n[0]])
    i, j = e.T
    crossing = ((t[i] <= 0) & (t[j] >= 0)) | ((t[i] >= 0) & (t[j] <= 0))
    crossing &= abs(t[i] - t[j]) > 1e-10
    if not crossing.any():
        return None
    i, j = i[crossing], j[crossing]
    s = t[i] / (t[i] - t[j])
    error = d[i] + s * (d[j] - d[i])
    k = int(np.argmax(error))
    pair = np.array([i[k], j[k]])
    weights = np.array([1 - s[k], s[k]]) / homogeneous[pair, 2]
    weights /= weights.sum()
    return dict(
        error_px=error[k],
        projection_px=uv + n * error[k],
        contact_mm=weights @ p[pair],
        indices=pair,
        weights=weights,
    )
