"""Route an arch to the sides AND crown of a wing. NumPy only, drawing coordinates in mm."""

import numpy as np
from quality import array, check


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _cross(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _rail(raw, name):
    p = array(raw, (None, 2), name)
    check(
        len(p) >= 2 and (np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-6).all(),
        f"{name}: supply an open path with distinct stations",
    )
    return p


def _at(p, t):
    s = np.r_[0.0, np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
    return np.stack([np.interp(t, s / s[-1], x) for x in p.T], -1)


def _outside(p):
    """Exclude distant intersections of the perimeter, including contacts at vertices."""
    q = np.roll(p, -1, axis=0)
    low, high = np.minimum(p, q), np.maximum(p, q)
    order = np.argsort(low[:, 0])
    x = low[order, 0]
    for k, i in enumerate(order):
        j = order[k + 1 : np.searchsorted(x, high[i, 0], side="right")]
        j = j[(low[j, 1] <= high[i, 1]) & (high[j, 1] >= low[i, 1])]
        j = j[(np.abs(j - i) > 1) & (np.abs(j - i) < len(p) - 1)]
        if len(j):
            u, v = q[i] - p[i], q[j] - p[j]
            a = _cross(u, p[j] - p[i]) * _cross(u, q[j] - p[i])
            b = _cross(v, p[i] - p[j]) * _cross(v, q[i] - p[j])
            check(not ((a <= 0) & (b <= 0)).any(), "Arch boundary crosses itself. Separate the rails.")


def arch_rows(opening, shoulder, *, corners=None, legs=None, steps=(0, 1 / 3, 2 / 3, 1)):
    """Return rows of XZ pairs from the given lip to a three-sided frame.

    Walk the opening and shoulder front to rear. Each optional leg runs from the
    sill to a shoulder endpoint. To lock the frame supply two lip indices and
    matching counts on the three rails. The first row always equals the opening.
    """
    p, cap = _rail(opening, "opening"), _rail(shoulder, "shoulder")
    n = len(p) - 1
    check(
        n >= 3 and p[0, 0] < p[-1, 0] and cap[0, 0] < cap[-1, 0],
        "Use at least three opening intervals and order opening and shoulder front to rear",
    )
    f = array(steps, (None,), "steps")
    check(
        len(f) >= 2 and f[0] == 0 and f[-1] == 1 and (np.diff(f) > 0).all(), "Steps must increase from 0 to 1"
    )
    if legs is None:
        legs = [([cap[j, 0], p[j, 1]], cap[j]) for j in (0, -1)]
    check(
        isinstance(legs, (list, tuple)) or isinstance(legs, np.ndarray) and legs.ndim > 0,
        "Supply a front and rear leg",
    )
    check(len(legs) == 2, "Supply a front and rear leg")
    front, rear = [_rail(leg, "leg") for leg in legs]
    check(
        np.linalg.norm(front[-1] - cap[0]) < 1e-6 and np.linalg.norm(rear[-1] - cap[-1]) < 1e-6,
        "Run each leg from the sill to its shoulder corner",
    )
    if corners is not None:
        ab = np.asarray(corners)
        check(
            ab.shape == (2,) and ab.dtype.kind in "iu" and 0 < ab[0] < ab[1] < n,
            "Corners must be two ordered interior lip indices",
        )
        pairs = ab.astype(int)[None]
    else:
        # Try only the best aligned lip normals for each turn. Artists can set
        # the two indices for a non-radial layout or an exact panel interface.
        tangent = _unit(np.diff(p, axis=0))
        unit = _unit(tangent[:-1] + tangent[1:])

        def candidates(corner):
            align = _cross(unit, _unit(corner - p[1:-1]))
            return np.argsort(-align, kind="stable")[:10] + 1

        a, b = np.meshgrid(candidates(cap[0]), candidates(cap[-1]))
        pairs = np.stack([a[a < b], b[a < b]], axis=-1)
        check(len(pairs), "Cannot route this opening. Set corners or split the wing.")
    i = np.arange(n + 1)[None]
    a, b = pairs[:, :1], pairs[:, 1:]
    frame = np.where(
        (i < a)[..., None],
        _at(front, i / a),
        np.where((i > b)[..., None], _at(rear, (n - i) / (n - b)), _at(cap, (i - a) / (b - a))),
    )
    if corners is not None:
        a, b = pairs[0]
        for part, curve in [(slice(0, a + 1), front), (slice(a, b + 1), cap), (slice(b, None), rear[::-1])]:
            if len(curve) == len(frame[0, part]):
                frame[0, part] = curve

    # The planar bilinear cell Jacobian is affine. Its sign at the four
    # corners certifies all inserted rows between these two stations.
    rays = _unit(frame - p)
    lip = _unit(np.diff(p, axis=0))
    far = _unit(np.diff(frame, axis=1))
    sine = np.minimum.reduce([_cross(t, u) for t in (lip, far) for u in (rays[:, :-1], rays[:, 1:])])
    worst = sine.min(axis=1)
    valid = worst > 1e-6
    check(valid.any(), "Arch cells fold. Widen the legs, raise the shoulder or change corner indices.")
    choice = np.argmax(np.where(valid, worst + 0.10 * sine.mean(axis=1), -1))
    outer = frame[choice]
    _outside(np.vstack([p, outer[::-1]]))
    t = f[:, None, None]
    return (1 - t) * p + t * outer
