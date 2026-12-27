"""Fold directions in the outward frame of the body. Positive is a ridge."""
from fnmatch import fnmatchcase

import numpy as np

from quality import check


def match(folds, name):
    """Last matching fold wins, including a radius or a step that replaces a turn."""
    return next((folds[k] for k in reversed(folds) if fnmatchcase(name, k)), None)


def degrees(rule, name="line"):
    """Return signed samples without changing the user's scalar or list.
    Auto starts as a magnitude and is resolved on the unmodified cage."""
    if not isinstance(rule, dict):
        return None
    value, kind = rule.get("turn_deg"), rule.get("turn_kind")
    if "turn_kind" in rule:
        check(kind in ("ridge", "hollow", "auto"), f"folds {name}: choose ridge, hollow or auto")
        check(value is not None and not rule.get("step_mm"), f"folds {name}: turn_kind requires turn_deg on a crease, not a step")
    if value is None:
        return None
    angles = np.asarray(value, float)
    check(angles.size and angles.ndim <= 1 and np.isfinite(angles).all(), f"folds {name}: use a finite angle or a nonempty list")
    check(kind is None or (angles >= 0).all(), f"folds {name}: use nonnegative turn_deg with turn_kind")
    if rule.get("step_mm"):
        return None
    return np.atleast_1d(-angles if kind == "hollow" else angles)


def oppose(first, second):
    """Check every constant-sign interval of two linearly interpolated edge goals."""
    cuts = [0., 1.]
    for a, b in (first, second):
        if a * b < 0:
            cuts.append(a / (a - b))
    cuts.sort()
    for start, end in zip(cuts, cuts[1:]):
        t = (start + end) / 2
        a, b = (u * (1 - t) + v * t for u, v in (first, second))
        if a * b < -1e-12:
            return True
    return False


def automatic(rule, P, quads, edges):
    """For auto only, inherit the bend of the adjacent outward-facing quads.
    Swapping neighbours, reversing the line, or mirroring with corrected winding leaves the sign unchanged."""
    if not isinstance(rule, dict) or rule.get("turn_kind") != "auto":
        return rule
    goal = degrees(rule)
    beside = {tuple(sorted(e)): [] for e in edges}
    for i, q in enumerate(np.asarray(quads, int).tolist()):
        for a, b in zip(q, q[1:] + q[:1]):
            key = (min(a, b), max(a, b))
            if key in beside:
                beside[key].append(i)
    pairs = [v for v in beside.values() if len(v) == 2]
    sign = 1
    if pairs:
        faces = np.asarray(P, float)[np.asarray(quads)[pairs]]
        normals = np.cross(faces[:, :, 2] - faces[:, :, 0], faces[:, :, 3] - faces[:, :, 1])
        normals /= np.maximum(np.linalg.norm(normals, axis=2, keepdims=True), 1e-12)
        direction = faces[:, 1].mean(1) - faces[:, 0].mean(1)
        bend = (direction * (normals[:, 1] - normals[:, 0])).sum(1)
        bend /= np.maximum(np.linalg.norm(direction, axis=1), 1e-12)
        strong = bend[np.abs(bend) > np.radians(.7)]
        if (np.median(strong) if len(strong) else bend.sum()) < -1e-9:
            sign = -1
    result = dict(rule, turn_deg=(goal * sign).tolist() if np.ndim(rule["turn_deg"]) else float(goal[0] * sign))
    del result["turn_kind"]
    return result
