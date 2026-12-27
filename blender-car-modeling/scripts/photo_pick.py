"""Intersect calibrated clicks with the artist's bilinear sheet in axle mm."""

import numpy as np

from quality import array, check


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _roots(offset):
    # Two ray planes give a + b*u + (c + d*u)*v = 0. Eliminate v before
    # perspective division so a warped quad needs no arbitrary diagonal.
    scale = np.max(np.abs(offset))
    if not scale:
        yield None
        return
    p = offset / scale
    a, b, c = p[0], p[1] - p[0], p[3] - p[0]
    d = p[2] - p[3] - b
    A, B, C = _cross(b, d), _cross(a, d) + _cross(b, c), _cross(a, c)
    if abs(A) < 1e-13:
        if abs(B) < 1e-13:
            # A collapsed image or a whole ruling on the ray can touch a boundary.
            end = np.roll(p, -1, axis=0)
            if np.any((np.abs(_cross(p, end)) < 1e-12) & ((p * end).sum(1) <= 1e-12)):
                yield None
            return
        roots = [-C / B]
    else:
        disc = B * B - 4 * A * C
        if disc < -1e-13:
            return
        q = -0.5 * (B + np.copysign(np.sqrt(max(disc, 0)), B))
        roots = [q / A, C / q] if q else [0.0]
    # Allow only roundoff at the edge, independent of the artist's click noise.
    eps = 1e-10
    for u in roots:
        if not -eps <= u <= 1 + eps:
            continue
        r, s = a + b * u, c + d * u
        i = np.argmax(np.abs(s))
        if abs(s[i]) < 1e-12:
            if np.max(np.abs(r)) < 1e-9:
                yield None
            continue
        v = -r[i] / s[i]
        if -eps <= v <= 1 + eps and np.max(np.abs(r + s * v)) < 1e-9:
            yield np.clip([u, v], 0, 1)


def _skip(reason, **details):
    return None, {"uv": None, "sigma_mm": None, "incidence": None, "warning": reason, **details}


def _pick(pixel, ray, directions, sheet, corners, folded, ids, noise):
    rows, cols = np.array(sheet.shape[:2]) - 1
    hit = xyz = None
    side = 0.0
    sigma, incidence = 0.0, 1.0
    for k in ids:
        q = corners[k]
        for root in _roots(q[:, :2] - q[:, 2:] * pixel):
            if root is None:
                return _skip("Unstable grazing or degenerate cell")
            u, v = root
            depth = (1 - v) * ((1 - u) * q[0, 2] + u * q[1, 2]) + v * ((1 - u) * q[3, 2] + u * q[2, 2])
            if depth <= 1e-4:
                continue
            if folded[k]:
                return _skip("Ambiguous folded or degenerate cell")
            j, i = divmod(k, cols)
            index = root + [i, j]
            a, b = sheet[j, i : i + 2]
            c, d = sheet[j + 1, i : i + 2]
            du, dv = b - a, c - a
            twist = d - c - du
            normal = np.cross(du + v * twist, dv + u * twist)
            size = np.linalg.norm(normal) * np.linalg.norm(ray)
            dot = normal @ ray
            if size < 1e-12 or abs(dot) <= 1e-12 * size:
                return _skip("Unstable grazing or degenerate cell")
            if hit is not None:
                # Shared stations have the same grid address. A reversal there
                # is a silhouette, even when the two XYZs coincide exactly.
                if np.max(np.abs(index - hit)) > 1e-8:
                    return _skip("Ambiguous ray. Isolate one patch of the sheet")
                if dot * side < 0:
                    return _skip("Ambiguous fold at a shared boundary")
            else:
                hit, side = index, dot
                xyz = a + u * du + v * dv + u * v * twist
            # Differentiate eye + depth * ray subject to normal @ dXYZ = 0.
            jac = depth * (directions - np.outer(ray, normal @ directions) / dot)
            sigma = max(sigma, float(noise * np.linalg.norm(jac, ord=2)))
            incidence = min(incidence, float(abs(dot) / size))
    if hit is None:
        return _skip("Miss. No forward intersection on this sheet")
    info = dict(uv=(hit / [cols, rows]).tolist(), sigma_mm=sigma, incidence=incidence)
    if incidence < 0.1:
        return _skip("Grazing incidence. Choose a more direct view", **info)
    if sigma > 100:
        return _skip("Unstable pick. Check view and click noise", **info)
    return xyz, info


def pick(P, pixels, sheet, noise):
    clicks = array(pixels, (None, 2), "pixels")
    sheet = array(sheet, (None, None, 3), "sheet")
    check(len(clicks) and min(sheet.shape[:2]) >= 2, "Supply clicks and at least two rows and columns")
    inv = np.linalg.inv(P[:, :3])
    rays = np.c_[clicks, np.ones(len(clicks))] @ inv.T
    Q = sheet @ P[:, :3].T + 1000 * P[:, 3]
    q = np.stack([Q[:-1, :-1], Q[:-1, 1:], Q[1:, 1:], Q[1:, :-1]], axis=2).reshape(-1, 4, 3)
    # The signed perspective Jacobian numerator is bilinear. A sign change
    # or zero at the corners makes the cell unsafe even for a single root.
    edges = np.roll(q, -1, axis=1) - q
    turn = (np.cross(edges, np.roll(edges, -1, axis=1)) * q).sum(2)
    tol = 1e-12 * np.max(np.abs(turn), axis=1)
    folded = (turn.min(1) <= tol) & (turn.max(1) >= -tol)
    # Projected corner boxes are conservative only for all-forward cells.
    front = q[:, :, 2] > 1e-4
    if not front.any():
        return [_skip("Sheet behind or too close to camera") for _ in clicks]
    xy = q[:, :, :2] / np.where(front, q[:, :, 2], 1)[:, :, None]
    x0, y0 = (xy.min(1) - 1e-8).T
    x1, y1 = (xy.max(1) + 1e-8).T
    visible, mixed = front.any(1), ~front.all(1)
    result = []
    for pixel, ray in zip(clicks, rays):
        x, y = pixel
        inside = (x0 <= x) & (x <= x1) & (y0 <= y) & (y <= y1)
        ids = np.flatnonzero(visible & (mixed | inside))
        result.append(_pick(pixel, ray, inv[:, :2], sheet, q, folded, ids, noise))
    return result
