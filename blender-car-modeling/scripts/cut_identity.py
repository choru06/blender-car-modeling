"""An evaluated Blender mesh may be re-indexed when Geometry Nodes recomputes it."""

import numpy as np


def _canonical(rows, oriented):
    if oriented:
        # Rotate a triangle to its least vertex. Keep the direction of winding.
        first = rows.argmin(axis=1)
        rows = rows[np.arange(len(rows))[:, None], (first[:, None] + np.arange(3)) % 3]
    else:
        rows = np.sort(rows, axis=1)
    return rows[np.lexsort(rows.T)]


def indexed_distance(before, after):
    """Fast path for evaluated, indexed triangles. None requests a general comparison."""
    for k, width in (("p", 3), ("e", 2), ("faces", 3)):
        a, b = getattr(before, k, None), getattr(after, k, None)
        if not (
            isinstance(a, np.ndarray)
            and isinstance(b, np.ndarray)
            and a.ndim == 2
            and a.shape[1] == width
            and a.shape == b.shape
        ):
            return None
    if not len(before.p):
        return None
    diff = np.abs(after.p - before.p).max(1)
    if not np.isfinite(diff).all():
        return None
    moved = np.flatnonzero(diff >= 1e-3)
    index = np.arange(len(before.p))
    if len(moved):
        # Sort only the displaced subset. Ambiguous matches fail closed.
        def order(points):
            return moved[np.lexsort(points[moved].T)]

        index[order(after.p)] = order(before.p)
    far = float(np.linalg.norm(after.p - before.p[index], axis=1).max())
    if not far < 1e-3:
        return None
    for field, oriented in (("e", False), ("faces", True)):
        a, b = getattr(before, field), index[getattr(after, field)]
        if not np.array_equal(a, b) and not np.array_equal(_canonical(a, oriented), _canonical(b, oriented)):
            return None
    return far


def same_cut(before, after):
    return indexed_distance(before, after) is not None


def oriented(face, hits):
    """Allow a different starting corner. Reversing a loop changes its surface normal."""
    ids = tuple(hits[i][1] for i in face)
    return min(ids[j:] + ids[:j] for j in range(len(ids)))
