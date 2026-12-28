"""Signed separation along an authored direction, on the common projected footprint."""

import numpy as np

from quality import array, check

# All four triangles include both possible diagonals. Each belongs to a
# triangulation of the original quad, never to a new sampled grid.
_TRIS = np.array([[0, 1, 2], [0, 2, 3], [1, 2, 3], [1, 3, 0]])
_EPS = 1.e-10


def _cross(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _candidates(a, b):
    """Yield signed B-A distance and position for each possible extremal witness."""
    # For each pair of projected triangles the height difference is affine.
    # Extrema on the overlap occur at contained corners or edge crossings.
    for p, t, sign in ((a, b, 1), (b, a, -1)):
        u, v = (t[:, 1:] - t[:, :1]).transpose(1, 0, 2)
        w = p - t[:, :1]
        det = _cross(u, v)[:, None]
        s = _cross(w, v[:, None]) / det
        r = _cross(u[:, None], w) / det
        i, j = np.where((s >= -_EPS) & (r >= -_EPS) & (s + r <= 1 + _EPS))
        at = p[i, j]
        other = t[i, 0] + s[i, j, None] * u[i] + r[i, j, None] * v[i]
        yield i, sign * (other[:, 2] - at[:, 2]), (at if sign == 1 else other)

    u = (np.roll(a, -1, axis=1) - a)[:, :, None]
    v = (np.roll(b, -1, axis=1) - b)[:, None]
    w = b[:, None] - a[:, :, None]
    det = _cross(u, v)
    # Parallel, coincident spans are covered by endpoint containment above.
    live = abs(det) > _EPS * np.linalg.norm(u[..., :2], axis=3) * np.linalg.norm(v[..., :2], axis=3)
    den = np.where(live, det, 1.)
    s = _cross(w, v) / den
    r = _cross(w, u) / den
    i, j, k = np.where(live & (s >= -_EPS) & (s <= 1 + _EPS) & (r >= -_EPS) & (r <= 1 + _EPS))
    p = a[i, j] + s[i, j, k, None] * u[i, j, 0]
    q = b[i, k] + r[i, j, k, None] * v[i, 0, k]
    yield i, q[:, 2] - p[:, 2], p


def _boxes(quad, name):
    u = np.roll(quad, -1, axis=1) - quad
    v = np.roll(u, -1, axis=1)
    signed = _cross(u, v)
    tol = np.linalg.norm(u, axis=2) * np.linalg.norm(v, axis=2) * 1.e-7
    ok = (signed > tol).all(axis=1) | (signed < -tol).all(axis=1)
    if not ok.all():
        raise ValueError(f"{name} face {np.argmin(ok)} turns or grazes in projection. Split the patch or change out")
    return quad[..., :2].min(1), quad[..., :2].max(1)


def measure(study, panel, trim, out):
    """Inspect two specific patch names. Use axle-mm coordinates for both witnesses."""
    check(panel in study._parts and trim in study._parts and panel != trim, "Name two distinct patches")
    normal = array(out, (3,), "out")
    length = np.linalg.norm(normal)
    check(np.isfinite(length) and length > 1.e-10, "Supply a nonzero outward direction")
    normal = normal / length
    x = np.cross(np.eye(3)[np.argmin(abs(normal))], normal)
    x /= np.linalg.norm(x)
    basis = np.array([x, np.cross(normal, x), normal])
    first, second = study._parts[panel], study._parts[trim]
    check(max(len(first.quads), len(second.quads)) <= 100000 and len(first.quads) * len(second.quads) <= 24000000,
          "Select smaller panels for the clearance check")
    origin = first.points[0].copy()
    a, b = [(part.points[part.quads] - origin) @ basis.T for part in (first, second)]
    lo, hi = _boxes(a, panel)
    low, high = _boxes(b, trim)
    stats = dict(panel=panel, trim=trim, out=normal.tolist(), state="NO_FOOTPRINT",
                 minimum_mm=None, maximum_mm=None)
    low_value, high_value = np.inf, -np.inf
    # Bound both the box query and the triangle-pair arrays.
    checked = 0
    batch = max(1, 100000 // len(b))
    for start in range(0, len(a), batch):
        sl = slice(start, start + batch)
        idx, jdx = np.where(((hi[sl, None] >= low - 1.e-8) & (lo[sl, None] <= high + 1.e-8)).all(2))
        checked += len(idx)
        check(checked <= 80000, "Too many projected layers. Select smaller patches")
        for offset in range(0, len(idx), 256):
            chunk = slice(offset, offset + 256)
            i, j = idx[chunk] + start, jdx[chunk]
            row, col = np.indices((4, 4)).reshape(2, 16)
            A = a[i][:, _TRIS[row]].reshape(-1, 3, 3)
            B = b[j][:, _TRIS[col]].reshape(-1, 3, 3)
            for ids, values, points in _candidates(A, B):
                if not len(ids):
                    continue
                high_value = max(high_value, values.max())
                best = values.argmin()
                if values[best] >= low_value:
                    continue
                low_value = values[best]
                p = origin + points[best] @ basis
                p[0] += study._shift
                pair, diag = divmod(int(ids[best]), 16)
                stats.update(state="MEASURED", panel_face=int(i[pair]), trim_face=int(j[pair]),
                             panel_triangle=_TRIS[row[diag]].tolist(), trim_triangle=_TRIS[col[diag]].tolist(),
                             panel_mm=p.tolist(), trim_mm=(p + normal * low_value).tolist())
    if stats["state"] == "MEASURED":
        stats.update(minimum_mm=float(low_value), maximum_mm=float(high_value))
    return stats


def guard(study, name, constraints):
    """Freeze the baseline for the explicitly named clearances of one patch."""
    check(isinstance(constraints, (tuple, list)), "Use a list of (trim, out, minimum_mm)")
    result = []
    for spec in constraints:
        check(isinstance(spec, (tuple, list)) and len(spec) == 3, "Supply (trim, out, minimum_mm)")
        detail, out, floor = spec
        check(type(floor) in (int, float) and np.isfinite(floor), "Use a finite mm clearance")
        before = measure(study, name, detail, out)
        check(before["minimum_mm"] is not None, "No shared footprint with " + detail)
        result.append(dict(trim=detail, out=before["out"], limit_mm=floor, before=before))
    return result
