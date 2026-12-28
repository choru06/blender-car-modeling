"""Paired open panel returns for an authored gap. Millimetres, NumPy only."""

import numpy as np

from car_tools import grid
from fender import _outside
from quality import array, check, squareness


def _unit(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    check(np.isfinite(length).all() and (length > 1e-8).all(), "Collapsed station, gap or direction")
    return x / length


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _frame(a, b, out):
    da, db = np.diff(a, axis=0), np.diff(b, axis=0)
    check((_dot(_unit(da), _unit(db)) > .9).all(), "Match the two borders in the same direction")
    along = _unit(da + db)
    check((_dot(along[1:], along[:-1]) > .5).all(), "Split at a sharp turn in the gap")
    # Bisect directions, not lengths. Unequal station pitch must not pull a corner.
    tangent = np.vstack((along[0], _unit(along[:-1] + along[1:]), along[-1]))
    gap = b - a
    skew = abs(_dot(tangent, _unit(gap)))
    check((skew < .35).all(), "Skewed correspondence. Match stations across the opening")
    slip = abs(_dot(tangent, gap))
    pitch = np.minimum(np.linalg.norm(da, axis=1), np.linalg.norm(db, axis=1))
    check((np.maximum(slip[:-1], slip[1:]) < .5 * pitch).all(), "Station slip exceeds half a span")
    normal = _unit(np.cross(tangent, gap))
    across = np.cross(normal, tangent)
    check((normal @ out > .4).all() and (abs(across @ out) < .35).all(),
          "Check the exterior direction and border order. Split at a surface turn")
    check((_dot(across[1:], across[:-1]) > .8).all(), "Twisting gap. Check the station order")
    return normal, across, skew


def _strip(edge, side, normal, run, drop, forward):
    rows = edge + run * side - drop * normal
    # Look between skin and wall. A single exterior hint alone can flip the
    # winding of a deep strip whose wall is almost edge-on.
    view = _unit((side + normal).mean(0))
    p, q = grid(rows, view)
    corner = squareness(p, q).min()
    check((q[0, 0] == 0) == forward and corner >= .3, "Folded or pinched return. Check depth and pitch")
    # Convex projected faces of one sign and a simple projected perimeter
    # exclude self-intersections, including folds between otherwise good quads.
    xyz = p[q]
    e = _unit(np.roll(xyz, -1, axis=1) - xyz)
    check((np.cross(e, np.roll(e, -1, axis=1)) @ view > 1e-5).all(),
          "Return folds in projection. Reduce depth or split the run")
    rim = np.vstack((rows[0], rows[1:, -1], rows[-1, -2::-1], rows[-2:0:-1, 0]))
    u = _unit(np.cross(view, side[0]))
    try:
        _outside(rim @ np.stack((u, np.cross(view, u)), axis=1))
    except ValueError as exc:
        raise ValueError("Return perimeter crosses in projection. Split the run") from exc
    return rows, view.tolist(), float(corner)


def _bounds(rows):
    low, high = rows.min(0), rows.max(0)
    return np.minimum(low[:-1], low[1:]), np.maximum(high[:-1], high[1:])


def _separation(a, b, normal, widths, radius):
    """Bound both distances over whole spans, including non-corresponding pairs."""
    lo, hi = _bounds(a)
    other_lo, other_hi = _bounds(b)
    mid = normal[:-1] + normal[1:]
    axes = [_unit(np.cross(mid, np.diff(rows[0], axis=0))) for rows in (a, b)]
    # Never credit tangential station offset as usable throat width.
    upper = width = widths.min()
    clear = width - 2 * radius
    station = min(int(widths.argmin()), len(lo) - 1)
    worst = [station, station]
    for start in range(0, len(lo), 64):
        # Any closer pair must have overlapping boxes after expansion.
        sl = slice(start, start + 64)
        i, j = np.where(((hi[sl, None] + upper >= other_lo) & (lo[sl, None] - upper <= other_hi)).all(2))
        if not len(i):
            continue
        i += start
        # Project the entire span onto each border's local width axis.
        # All triangle points stay between the extrema, on either diagonal.
        skin, wall = [], []
        for axis in (axes[0][i], axes[1][j]):
            x = np.maximum(_dot(a[:, i], axis), _dot(a[:, i + 1], axis))
            y = np.minimum(_dot(b[:, j], axis), _dot(b[:, j + 1], axis))
            skin.append(y[0] - x[0])
            wall.append(y.min(0) - x.max(0))
        width = min(width, np.maximum(*skin).min())
        bound = np.maximum(*wall)
        k = bound.argmin()
        if bound[k] < clear:
            clear, worst = bound[k], [int(i[k]), int(j[k])]
    return float(width), float(clear), worst


def returns(a, b, out, *, owners, radius_mm, depth_mm, segments, min_clear_mm):
    """Return two (segments + 2, N, 3) sheets and a JSON-ready inspection report.

    Order both open rails so along × (b - a) points outside. Depth includes
    the radius. Supply different owners. Nothing is added to a Study.
    """
    check(isinstance(owners, (tuple, list)) and len(owners) == 2
          and all(isinstance(s, str) and s.strip() == s and s for s in owners)
          and owners[0].casefold() != owners[1].casefold(), "Supply two distinct owners")
    check(type(segments) is int and 3 <= segments <= 32, "Choose 3..32 arc segments")
    for x in (radius_mm, depth_mm, min_clear_mm):
        check(np.isscalar(x) and np.asarray(x).dtype.kind in "iuf" and np.isfinite(x) and x > 0,
              "Supply positive finite radius_mm, depth_mm and min_clear_mm")
    r, d, limit = map(float, (radius_mm, depth_mm, min_clear_mm))
    check(d > r, "depth_mm must exceed radius_mm for a straight return")
    check(all(np.asarray(x).dtype.kind in "iuf" for x in (a, b, out)), "Use real XYZ coordinates")
    a = array(a, (None, 3), "a")
    b = array(b, a.shape, "b")
    out = _unit(array(out, (3,), "out"))
    check(len(a) >= 2 and all(np.linalg.norm(p[-1] - p[0]) > 1e-8 for p in (a, b)),
          "Supply two open borders with matching stations")
    normal, across, skew = _frame(a, b, out)
    widths = _dot(b - a, across)
    k = int(widths.argmin())
    check(widths[k] - 2 * r >= limit - 1e-9,
          f"Insufficient clearance at station {k}. Width {widths[k]:.6g} mm, need {2 * r + limit:.6g} mm")
    angle = np.linspace(0, np.pi / 2, segments + 1)
    run = np.r_[r * np.sin(angle), r][:, None, None]
    drop = np.r_[r * (1 - np.cos(angle)), d][:, None, None]
    first, va, ca = _strip(a, across, normal, run, drop, True)
    second, vb, cb = _strip(b, -across, normal, run, drop, False)
    width, clear, spans = _separation(first, second, normal, widths, r)
    check(clear > 1e-8 and clear >= limit - 1e-9,
          f"Cannot certify {limit:g} mm clearance at spans {spans}. Lower bound {clear:.6g} mm")
    report = dict(
        owners=list(owners), out=[va, vb], radius_mm=r, depth_mm=d, min_clear_mm=limit,
        width_mm=[float(widths.min()), float(widths.max())], gap_bound_mm=width,
        clear_mm=clear, spans=spans, min_corner=min(ca, cb), max_skew_deg=float(np.degrees(np.arcsin(skew.max()))),
    )
    return first, second, report
