"""Bounded proposals for a single authored quad panel in mm. Host Python only."""

from collections import namedtuple

import numpy as np
from scipy import sparse
from scipy.optimize import minimize

import mesh_quality
from quality import array, check
from shell_net import normals
from weave import edges_of


_Geometry = namedtuple("_Geometry", "length area2 tangent normal corner sine")
_Values = namedtuple("_Values", "minimum aspect jump turn")


def _layout(p, q, fixed, sharp):
    report = mesh_quality.analyse(p, q, ["panel"] * len(q))
    for issue in report["issues"]:
        check(issue["severity"] != "FAIL" and issue["code"] != "UNUSED_VERTICES", issue["code"])
    edges = edges_of(q)
    border = [e for e, faces in edges.items() if len(faces) == 1]
    graph = sparse.coo_matrix((np.ones(len(edges)), tuple(np.array(list(edges)).T)), shape=(len(p), len(p)))
    check(border and sparse.csgraph.connected_components(graph, directed=False, return_labels=False) == 1,
          "Supply one connected open panel")
    locked = np.zeros(len(p), bool)
    locked[np.asarray(border)] = True
    ids = np.asarray(list(fixed) if isinstance(fixed, (set, frozenset)) else fixed)
    if ids.dtype.kind == "b":
        check(ids.shape == locked.shape, "Expected one fixed flag per vertex")
        locked |= ids
    elif ids.shape != (0,):
        check(ids.ndim == 1 and ids.dtype.kind in "iu" and ids.min() >= 0 and ids.max() < len(p),
              "Expected fixed vertex indices")
        locked[ids] = True
    pairs = np.asarray(list(sharp) if isinstance(sharp, (set, frozenset)) else sharp)
    hard = set()
    if pairs.shape != (0,):
        check(pairs.ndim == 2 and pairs.shape[1] == 2 and pairs.dtype.kind in "iu", "Expected sharp edge pairs")
        for e in pairs:
            key = tuple(sorted(e))
            check(key in edges, "Unknown sharp edge")
            hard.add(key)
            locked[q[edges[key]]] = True  # Hold both incident faces, including their dihedral.
    # Opposite edges of a quad define a strip locally, even at a pole.
    across = np.full(q.shape, -1)
    for f, face in enumerate(q.tolist()):
        for k, a in enumerate(face):
            e = tuple(sorted((a, face[(k + 1) % 4])))
            if len(edges[e]) == 2 and e not in hard:
                across[f, k] = sum(edges[e]) - f
    i, k = np.where(across > np.arange(len(q))[:, None])
    m, h = np.where((across[:, :2] >= 0) & (across[:, 2:] >= 0))
    return np.flatnonzero(~locked), (i, across[i, k]), (across[m, h], m, across[m, h + 2]), p[border].mean((0, 1))


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _geometry(t):
    edge = np.roll(t, -1, 1) - t
    diag = np.cross(t[:, 2] - t[:, 0], t[:, 3] - t[:, 1])
    length = np.maximum(np.linalg.norm(edge, axis=2), 1e-12)
    area2 = np.maximum(np.linalg.norm(diag, axis=1), 1e-12)
    u, n = edge / length[:, :, None], diag / area2[:, None]
    corner = np.cross(u, np.roll(u, -1, 1))
    return _Geometry(length, area2, u, n, corner, _dot(corner, n[:, None]))


def _fit(p, q, free, hinges, strips, limit, source, normal):
    i, j = hinges
    a, b, c = strips
    lengths, n0 = source.length, source.normal
    size = np.median(lengths)
    ceiling = np.log(np.clip(np.percentile(lengths.max(1) / lengths.min(1), 95), 3, 6))
    # A smooth crown needs a stiff depth anchor. Loosen it only near an abrupt
    # second difference of normals on the original cage, never across a crease.
    noise = np.zeros(len(p))
    swing0 = np.linalg.norm(n0[a] - 2 * n0[b] + n0[c], axis=1)
    for faces in strips:
        np.maximum.at(noise, q[faces], swing0[:, None])
    stiff = 2 + 2000 / (1 + (noise[free] / .06)**4)
    damp = 1 - (4 + stiff / 16)**(-.5)
    trial = p.copy()

    def precondition(v):
        return .05 * size / limit * (v - normal * (damp * _dot(v, normal))[:, None])

    def energy(x):
        # Map each independent step to an open ball. Rotation and axes don't affect the cap.
        raw = precondition(x.reshape(-1, 3))
        k = (1 + _dot(raw, raw)**4)**(-1/8)
        d = raw * k[:, None]
        trial[free] = p[free] + limit * d
        t = trial[q]
        length, area2, u, n, corner, s = _geometry(t)
        if s.min() <= 1e-9:
            return 1e30, np.zeros_like(x)

        # Log barriers for all four signed corners. Opposite lengths should change gradually.
        log = np.log(length)
        ratio, taper = log - np.roll(log, 1, 1), log - np.roll(log, 2, 1)
        excess = ratio - ratio.clip(-ceiling, ceiling)
        pinch = np.minimum(np.log(s / .55), 0)
        cost = (-np.log(s) + 2 * pinch**2 + .18 * ratio**2 + .4 * taper**2 + 16 * excess**2).sum()
        dr = .36 * ratio + 32 * excess
        dl = dr - np.roll(dr, -1, 1) + 1.6 * taper
        ds = ((4 * pinch - 1) / s)[:, :, None]
        dn = (corner * ds).sum(1)
        du = np.cross(np.roll(u, -1, 1), n[:, None]) * ds + np.roll(np.cross(n[:, None], u) * ds, 1, 1)

        # Prefer a steady change in normals to flattening each individual bend.
        bend = n[i] - n[j]
        swing = n[a] - 2 * n[b] + n[c]
        twist = _dot(u, n[:, None])
        cost += 4 * (bend**2).sum() + 8 * (swing**2).sum() + 16 * (twist**2).sum()
        du += 32 * twist[:, :, None] * n[:, None]
        dn += 32 * (twist[:, :, None] * u).sum(1)
        for ix, force in ((i, 8 * bend), (j, -8 * bend), (a, 16 * swing), (b, -32 * swing), (c, 16 * swing)):
            np.add.at(dn, ix, force)

        # Pull derivatives back through the two unit vectors and the diagonal cross product.
        de = (du + u * (dl - _dot(u, du))[:, :, None]) / length[:, :, None]
        dg = (dn - n * _dot(n, dn)[:, None]) / area2[:, None]
        dx = np.cross(t[:, 3] - t[:, 1], dg)
        dy = np.cross(dg, t[:, 2] - t[:, 0])
        g = np.zeros_like(p)
        np.add.at(g, q, np.roll(de, 1, 1) - de + np.stack((-dx, -dy, dx, dy), axis=1))

        # Normal motion costs more than sliding along the existing crown.
        depth = _dot(d, normal)
        w = (limit / size)**2
        cost += w * (.7 * _dot(d, d).sum() + (stiff * depth**2).sum())
        grad = limit * g[free] + 2 * w * (.7 * d + (stiff * depth)[:, None] * normal)
        radial = _dot(d, d)**3 * _dot(d, grad)
        return cost, precondition((grad - d * radial[:, None]) * k[:, None]).ravel()

    result = minimize(energy, np.zeros(3 * len(free)), jac=True, method="L-BFGS-B",
                      options=dict(maxiter=180, ftol=1e-6))
    energy(result.x)
    return trial, result


def _metrics(geometry, hinges, strips):
    length, area2, u, n, _, s = geometry
    i, j = hinges
    a, b, c = strips
    ratio = length.max(1) / length.min(1)
    jump = np.maximum(area2[i], area2[j]) / np.minimum(area2[i], area2[j])
    turn = np.degrees(2 * np.arcsin(np.minimum(np.linalg.norm(n[i] - n[j], axis=1) / 2, 1)))
    swing = n[a] - 2 * n[b] + n[c]
    minimum = s.min(1)
    stats = dict(
        minimum=float(minimum.min()), low5=float(np.percentile(minimum, 5)),
        pinched=int((minimum < .3).sum()), stretched=int((ratio > 8).sum()),
        density_steps=int((jump > 4).sum()), aspect95=float(np.percentile(ratio, 95)),
        jump95=float(np.percentile(jump, 95)) if jump.size else None,
        bend95_deg=float(np.percentile(turn, 95)) if turn.size else None,
        bend_max_deg=float(turn.max()) if turn.size else None,
        swing_rms=float(np.sqrt(np.mean(_dot(swing, swing)))) if len(swing) else None,
        twist_mm=float(np.abs(_dot(u, n[:, None]) * length).max()),
    )
    return stats, _Values(minimum, ratio, jump, turn)


def _crown(x, geometry, origin):
    # Six times each quad's signed volume to the fixed rim centre, averaging both diagonals.
    return _dot(x.mean(1) - origin, geometry.normal) * geometry.area2


def _unsafe(source, fitted, old, new):
    # Positive squareness alone cannot detect a whole quad or corner turning over.
    if (_dot(source.normal, fitted.normal) <= 0).any() or (_dot(source.corner, fitted.corner) <= 0).any():
        return "Reversed face or corner"
    if (new.minimum < np.minimum(.3, old.minimum) - 1e-9).any() or (fitted.area2 < .25 * source.area2).any():
        return "Collapsed or pinched face"
    for prior, now, limit, label in zip(old[1:], new[1:], (8, 4, 45), ("aspect", "area jump", "bend")):
        if (now > np.maximum(limit, prior) + 1e-9).any():
            return "New or worse severe " + label


def _locked_corner(p, q, free, source):
    """The sine of a fixed included angle bounds every possible face-normal projection."""
    pinned = np.ones(len(p), bool)
    pinned[free] = False
    fixed = pinned[q]
    limits = np.linalg.norm(source.corner, axis=2)
    # corner[:, j] uses the turn from edge j to edge j+1, at vertex j+1.
    hard = fixed & np.roll(fixed, -1, 1) & np.roll(fixed, -2, 1) & (limits < .3)
    if not hard.any():
        return None
    i, j = np.unravel_index(np.where(hard, limits, np.inf).argmin(), hard.shape)
    ids = q[i, (j + np.arange(3)) % 4]
    return dict(count=int(hard.sum()), face=int(i), vertices=ids.tolist(),
                at_mm=p[ids[1]].tolist(), ceiling=float(limits[i, j]))


def propose(points_mm, quads, *, max_move_mm, fixed=(), sharp=()):
    """Return a separate XYZ array and a JSON-ready review. Indices refer to the input cage."""
    check(np.asarray(points_mm).dtype.kind in "iuf", "Expected real XYZ coordinates")
    p = array(points_mm, (None, 3), "points_mm")
    q = np.asarray(quads)
    check(q.ndim == 2 and q.shape[1] == 4 and len(q) and q.dtype.kind in "iu"
          and q.min() >= 0 and q.max() < len(p), "Expected integer quad indices")
    q = q.astype(int, copy=False)
    check(np.isscalar(max_move_mm) and np.asarray(max_move_mm).dtype.kind in "iuf"
          and np.isfinite(max_move_mm) and max_move_mm > 0, "Expected positive finite max_move_mm")
    free, hinges, strips, origin = _layout(p, q, fixed, sharp)
    source = _geometry(p[q])
    before, old = _metrics(source, hinges, strips)
    check((old.turn < 150).all(), "Near-closed hinge. Split the patch or mark a confirmed sharp edge")
    report = dict(status="UNCHANGED", free=len(free), before=before, after=before.copy(),
                  max_move_mm=0., max_normal_mm=0., tradeoffs=[], iterations=0, worst_face=int(old.minimum.argmin()))
    corner = _locked_corner(p, q, free, source)
    if corner is not None:
        report["locked_corner"] = corner
    if not len(free) or max_move_mm < 1e-8:
        return p.copy(), report
    normal = normals(p, q)[free]
    limit = min(float(max_move_mm), float(np.linalg.norm(np.ptp(p, axis=0))))
    candidate, result = _fit(p, q, free, hinges, strips, limit, source, normal)
    report["iterations"] = int(result.nit)
    peak = float(np.linalg.norm(candidate - p, axis=1).max())
    if not result.success or not np.isfinite(result.fun):
        return p.copy(), dict(report, status="REJECTED", reason="Solver failed", detail=str(result.message))
    if not np.isfinite(peak) or peak > limit:
        return p.copy(), dict(report, status="REJECTED", reason="Motion limit exceeded")
    fitted = _geometry(candidate[q])
    after, new = _metrics(fitted, hinges, strips)
    reason = _unsafe(source, fitted, old, new)
    # Only a coherent broad bulge supplies a meaningful volume target. Skip flat
    # sheets, isolated dents and opposing lobes that would cancel one another.
    volume = _crown(p[q], source, origin)
    if abs(volume.mean()) > max(1e-8, .6 * np.sqrt(np.mean(volume**2))):
        ratio = float(_crown(candidate[q], fitted, origin).mean() / volume.mean())
        report["trial_crown_ratio"] = ratio
        if abs(ratio - 1) > .1:
            reason = reason or "Broad crown changed by over 10%"
    if (after["swing_rms"] or 0) > max(.01, 1.1 * (before["swing_rms"] or 0)):
        reason = reason or "Increased normal swing"
    if reason:
        return p.copy(), dict(report, status="REJECTED", reason=reason, attempted=after)
    gains = {k: (after[k] - v) * (1 if k in ("minimum", "low5") else -1)
             for k, v in before.items() if v is not None}
    if peak < 1e-8 or not any(g > .01 * before[k] + 1e-9 for k, g in gains.items()):
        return p.copy(), report
    report.update(status="REVIEW", after=after, max_move_mm=peak,
                  max_normal_mm=float(np.abs(_dot((candidate - p)[free], normal)).max()),
                  tradeoffs=[k for k, g in gains.items() if g < -1e-9],
                  worst_face=int(new.minimum.argmin()))
    return candidate, report
