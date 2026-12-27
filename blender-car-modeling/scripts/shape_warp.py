"""Replay a small bounded registration edit on unlocked world points, in mm.
This module uses NumPy only and works in Blender's bundled Python.
"""

import numpy as np


def weight(P, centre, radius, dims, axis, symmetry):
    delta = P - centre
    if symmetry:
        delta[:, 1] = np.abs(P[:, 1]) - centre[1]
    r = np.sqrt(np.sum((delta / radius) ** 2, axis=1))
    # Wendland C2. Compact support keeps an unrelated region stationary.
    w = np.maximum(1 - r, 0.0) ** 4 * (1 + 4 * r)
    if axis == 1 and symmetry:
        w *= np.clip(P[:, 1] / max(1.0, dims["width"] * 0.12), -1.0, 1.0)
    return w


def apply(P, field, lock=None):
    out = np.array(P, float, copy=True)
    for m in field["controls"]:
        j = "XYZ".index(m["axis"])
        amount = m["applied_mm"]
        if amount:
            out[:, j] += amount * weight(P, m["at"], m["radius"], field["dimensions"], j, m["mirror"])
    if lock is not None:
        out[lock] = P[lock]
    return out
