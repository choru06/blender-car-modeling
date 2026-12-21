"""Portable thresholds used inside Blender without OpenCV and SciPy."""


def limits_for_blender(spec):
    return dict(
        {
            "gap_mm": 2.0,
            "tangent_deg": 4.0,
            "max_jump_deg": 9.0,
            "max_control_ratio": 6.0,
            "max_probe_mm": 8.0,
            "check_px": spec["max_px"],
        },
        **spec.get("limits", {}),
    )
