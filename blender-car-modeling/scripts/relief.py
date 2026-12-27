"""Local relief in an explicit outward convention. NumPy only, including inside Blender."""

import numpy as np
from quality import array, check

SIGNS = ("raised", "recessed")


def positive(x, name):
    check(type(x) in (int, float) and np.isfinite(x) and x > 0, f"Choose a positive {name}")
    return x


def unknown(reason, **extra):
    return dict(sign="unknown", reason=reason, **extra)


def _fit(x, z, keep, order=2):
    # Small robust fit. Centre the depth to retain precision on a translated vehicle.
    A = np.vander(x, order + 1)
    y = z - np.median(z[keep])
    B, v = A[keep], y[keep]
    w = np.ones(len(v))
    for _ in range(4):
        p, _, rank, _ = np.linalg.lstsq(B * w[:, None], v * w, rcond=None)
        check(rank == order + 1, "Degenerate shoulder samples")
        diff = np.abs(B @ p - v)
        w = np.sqrt(np.minimum(1, (1e-10 + 2.5 * np.median(diff)) / np.maximum(diff, 1e-12)))
    return A @ p + np.median(z[keep])


def relief_profile(values, *, reference=None, span=(0.20, 0.80), minimum=0.5, stations=None, trace=False):
    """Measure a single feature relative to its support. Larger values point OUT.
    span brackets the feature in 0..1 along the cut. Outputs use input units.
    Supply depths in mm, or use Cues.relief for a dimensionless image diagnostic.
    """
    z = np.asarray(values, dtype=float)
    n = z.size
    check(z.ndim == 1 and 5 <= n <= 4097, "Use 5..4097 ordered samples")
    positive(minimum, "minimum")
    if stations is None:
        t = np.linspace(0, 1, n)
    else:
        t = array(stations, (n,), "stations")
        check(np.all(np.diff(t) > 1e-7) and abs(t[0]) + abs(t[-1] - 1) < 1e-6, "Order stations from 0 to 1")
    lo, hi = array(span, (2,), "span")
    check(0 < lo < hi < 1, "Bracket the feature and leave both flanks")
    mid, width = (lo + hi) / 2, hi - lo
    left, right = t <= lo + 1e-10, t >= hi - 1e-10
    flanks = left | right
    inside = ~flanks
    if not np.isfinite(z).all():
        return unknown("cut crosses a hole or mask")
    measured = reference is not None
    side = min(left.sum(), right.sum())
    if side < (2 if measured else 4) or inside.sum() < (1 if measured else 5):
        return unknown("sample more stations on both shoulders and through the centre")
    if np.min(abs(t - mid)) > width * 0.15:
        return unknown("missing centre")
    x = t * 2 - 1
    if measured:
        base = np.asarray(reference, float)
        check(base.shape == z.shape, "Match master station count")
        if not np.isfinite(base).all():
            return unknown("master misses part of cut")
        disagreement = 0.0
    else:
        # Keep the centre out of all fits. Re-estimate after shortening the inner
        # ends of both shoulders, and allow a slowly changing base curvature.
        if np.max(np.diff(t)) > min(0.19, width * 0.34):
            return unknown("sparse stations")
        base = _fit(x, z, flanks)
        outer = (t <= 0.8 * lo) | (t >= 1 - 0.8 * (1 - hi))
        if min((outer & left).sum(), (outer & right).sum()) < 3:
            return unknown("shoulders are too short")
        alts = [_fit(x, z, outer), _fit(x, z, flanks, 3)]
        disagreement = float(np.max(np.abs(np.stack(alts)[:, inside] - base[inside])))
    residual = z - base
    shoulder = np.abs(residual[flanks])
    noise = 1.4826 * float(np.median(shoulder))
    flank95 = float(np.percentile(shoulder, 95))
    floor = max(minimum, 3.5 * noise, 2 * disagreement, 1.5 * flank95)
    # The central 24% should tell a single story. A lone spike or a lobe
    # beside a trough is not evidence of a simple stamp.
    core = abs(t - mid) <= width * 0.12 + 1e-9
    if not core.any():
        return unknown("missing centre")
    c = float(np.interp(mid, t, residual))
    broad = float(np.median(residual[core]))
    chord = float(np.interp(mid, t, z) - ((1 - mid) * z[0] + mid * z[-1]))
    peak = int(np.argmax(np.where(inside, abs(residual), -1)))
    out = dict(
        baseline="master" if measured else "fitted",
        center=c,
        chord=chord,
        peak=float(residual[peak]),
        peak_at=float(t[peak]),
        threshold=float(floor),
        shoulder_p95=flank95,
        fit_spread=disagreement,
    )
    if trace:
        out["trace"] = dict(
            t=t.round(7).tolist(),
            outward=z.round(8).tolist(),
            base=base.round(8).tolist(),
            residual=residual.round(8).tolist(),
            span=[float(lo), float(hi)],
        )
    if measured and np.max(shoulder) > minimum:
        return unknown("master and shoulders disagree", **out)
    if not measured and np.max(shoulder) > max(minimum, 5 * noise, abs(broad) * 0.5):
        return unknown("shoulder outlier or broken section", **out)
    # Reject abrupt steps in the support or an isolated erroneous return.
    if not measured and np.max(abs(np.diff(residual))) > max(2 * floor, 0.80 * np.max(abs(residual))):
        return unknown("abrupt step or occlusion", **out)
    signs = set()
    for direction, label in ((1, "raised"), (-1, "recessed")):
        run = direction * residual[inside] > floor
        if run.sum() and (len(run) < 3 or np.any(run[:-1] & run[1:])):
            signs.add(label)
    if len(signs) > 1:
        return dict(sign="mixed", reason="opposite lobes in one cut", **out)
    if measured and np.max(abs(residual)) <= minimum:
        return dict(sign="flat", reason="within tolerance of master", **out)
    if np.min(np.abs([c, broad])) <= floor or c * broad <= 0 or len(signs) != 1:
        return unknown("weak or inconsistent centre", **out)
    sign = "raised" if c > 0 else "recessed"
    if sign not in signs or np.sign(c) * np.sign(residual[peak]) < 0:
        return unknown("peak and centre disagree", **out)
    return dict(sign=sign, **out)


def skin_relief(skin, a, b, *, master=None, span=(0.2, 0.8), minimum=0.5, count=121, trace=False):
    """Read one section from an evaluated Skin, in outward drawing-axis mm."""
    check(type(count) is int and 21 <= count <= 4097, "Choose 21..4097 samples")
    a, b = array([a, b], (2, 2), "section endpoints")
    check(np.linalg.norm(a - b) > 1e-5, "Choose distinct section endpoints")
    uv = np.linspace(a, b, count)

    def sample(s):
        check(np.array_equal(skin.outward, s.outward), "Measure master and body on the same side")
        return s.project(uv, partial=True) @ skin.outward

    return relief_profile(
        sample(skin),
        reference=sample(master) if master is not None else None,
        span=span,
        minimum=minimum,
        trace=trace,
    )


def photo_relief(cues, key, a, b, *, span=(0.2, 0.8), trace=False):
    """One image only. Predicted near-side relief divided by the view's robust inverse depth range."""
    from cue_view import crop_pixels

    data = cues.arrays(key)
    meta = cues.views[key]
    ok = data["support"]
    a, b = array([a, b], (2, 2), "pixel endpoints")
    start, end = crop_pixels([a, b], ok.shape, meta["size_px"])
    vec = end - start
    steps = int(np.max(abs(vec)))
    if steps < 32:
        return unknown("short cut at inference resolution")
    uv = np.linspace(start, end, steps + 1)
    s = np.zeros(2, int)
    s[np.argmin(abs(vec))] = 1
    q = np.rint(uv).astype(int)[:, None, :] + s * np.arange(-1, 2)[None, :, None]
    if (q < 0).any() or (q >= ok.shape[::-1]).any() or not ok[q[:, :, 1], q[:, :, 0]].all():
        return unknown("cut crosses a mask or frame edge")
    lo, hi = meta["range"]
    check(hi > lo, "No depth variation")
    idx = q[:, :, 1], q[:, :, 0]
    if "relative_z" in data:
        z = data["relative_z"][idx].astype(float)
        if not np.all(z > 0) or np.max(abs(np.diff(np.log(z), axis=0))) > 0.04:
            return unknown("depth step within cut")
        inv = 1 / z
    else:
        inv = data["disparity"][idx].astype(float)
    # Work on three neighbouring lines. A depth discontinuity across any of
    # them contaminates the median. Ignore normal and luminance by design.
    fields = (inv - lo) / (hi - lo)
    if (
        not np.isfinite(fields).all()
        or np.max(np.ptp(fields, axis=1)) > 0.045
        or np.max(abs(np.diff(fields, axis=0))) > 0.045
    ):
        return unknown("masked, discontinuous or occluded trace")
    uncertainty = 3 * float(np.median(np.ptp(fields, axis=1)))
    floor = max(0.006, uncertainty)
    return relief_profile(np.median(fields, axis=1), span=span, minimum=floor, trace=trace)
