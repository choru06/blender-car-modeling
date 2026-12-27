"""Small reversible stamping trials. All geometry is in the user's vehicle coordinate system."""

import numpy as np
from quality import array, check
from skin_cast import VIEWS
from relief import positive


def frame(view, center, radii, trial_mm, angle_deg=0):
    check(view in VIEWS, "Choose one exterior view")
    center = array(center, (2,), "centre in drawing mm")
    radii = array(radii, (2,), "two support radii in mm")
    check(
        np.min(radii) > 0 and positive(trial_mm, "trial_mm") <= 0.25 * np.min(radii),
        "For this shallow trial use at most one quarter of the shorter radius",
    )
    check(type(angle_deg) in (float, int) and np.isfinite(angle_deg), "Give a finite angle in degrees")
    a = np.radians(angle_deg)
    D = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * radii
    i, j, k, sign = VIEWS[view]
    return center, D, [i, j, k], sign


def envelope(q):
    """Compact C2 footprint with zero value, slope and curvature on its rim."""
    r2 = np.sum(q * q, axis=-1)
    return np.maximum(0.0, 1 - r2) ** 3 * (1 + r2)


def relief_key(obj, view, center, radii, trial_mm, *, angle_deg=0, vertices=None, name="Relief trial"):
    """In Blender add ONE relative key at zero. -1 in, +1 out, 0 original.
    The artist selects a single exterior sheet. trial_mm is cage travel at the peak.
    """
    import bpy

    center, D, axes, sign = frame(view, center, radii, trial_mm, angle_deg)
    check(
        obj.type == "MESH"
        and obj.mode == "OBJECT"
        and obj.data.users == 1
        and obj.library is None
        and obj.data.library is None,
        "Work on a local single-user mesh in object mode",
    )
    check(
        isinstance(name, str) and name.strip() and len(name.encode("utf8")) <= 60 and name != "Basis",
        "Use a short new key name",
    )
    keys = obj.data.shape_keys
    check(
        keys is None or (keys.use_relative and name not in keys.key_blocks),
        "Use a new key name and relative keys",
    )
    M = np.asarray(obj.matrix_world, float)
    check(np.linalg.cond(M[:3, :3]) < 1e6, "Check scale and transform")
    unit = bpy.context.scene.unit_settings.scale_length * 1000
    src = obj.data.vertices if keys is None else keys.reference_key.data
    p = np.empty(len(src) * 3, np.float32)
    src.foreach_get("co", p)
    p = p.reshape(-1, 3).astype(float)
    world = (p @ M[:3, :3].T + M[:3, 3]) * unit
    q = (world[:, axes[:2]] - center) @ np.linalg.inv(D).T
    w = envelope(q)
    if vertices is not None:
        indices = np.asarray(list(vertices))
        check(
            indices.ndim == 1
            and indices.dtype.kind in "iu"
            and len(indices) > 0
            and indices.min() >= 0
            and indices.max() < len(w),
            "Choose valid vertex indices",
        )
        w[~np.isin(np.arange(len(w)), indices)] = 0
    check(np.count_nonzero(w > 1e-4) >= 3, "Add more well-spaced controls across the footprint first")
    delta = np.linalg.solve(M[:3, :3], np.eye(3)[axes[2]] * sign * trial_mm / unit)
    target = np.asarray(p + w[:, None] * delta, dtype=np.float32)
    check(np.isfinite(target).all(), "Invalid transformed cage")
    if keys is None:
        obj.shape_key_add(name="Basis", from_mix=False)
    key = obj.shape_key_add(name=name, from_mix=False)
    key.relative_key = obj.data.shape_keys.reference_key
    key.slider_min = -1
    key.slider_max = 1
    key.value = 0.0
    key.data.foreach_set("co", target.ravel())
    obj.data.update()
    return key
