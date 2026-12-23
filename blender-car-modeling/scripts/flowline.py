"""Car lines are drawn with a spline ruler or a sweep of the arm: straight, or one calm bend. This finds lines that wander."""

import numpy as np
from quality import check, flag

CORNER = 28.0  # degrees within a short stretch: a real corner, not a wave


def _even(p, step):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    n = max(12, int(s[-1] / step))
    t = np.linspace(0, s[-1], n + 1)
    return np.stack([np.interp(t, s, c) for c in p.T], 1), t


def _bends(q, t, least):
    """Turning of a flat curve, split wherever it changes direction."""
    d = np.gradient(q, axis=0)
    a = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    wide = max(3, int(round(60 / (t[1] - t[0]))) | 1)
    wide = min(wide, len(a) // 4 * 2 + 1)
    a = np.convolve(np.pad(a, wide // 2, "edge"), np.ones(wide) / wide, "valid")[: len(a)]
    turn = np.degrees(np.diff(a))
    out, run, at = [], 0.0, 0
    for i, v in enumerate(turn):
        if run and np.sign(v) != np.sign(run) and v:
            out.append([run, at, i])
            run, at = 0.0, i
        run += v
    out.append([run, at, len(turn)])
    # A tiny change back and forth is noise of the measurement. Merge it into its neighbours.
    while len(out) > 1:
        k = int(np.argmin([abs(b[0]) for b in out]))
        if abs(out[k][0]) >= least:
            break
        if 0 < k < len(out) - 1:
            out[k - 1 : k + 2] = [[sum(b[0] for b in out[k - 1 : k + 2]), out[k - 1][1], out[k + 1][2]]]
        else:
            out.pop(k)
    # A corner turns within a hand's width. A big bend that takes its time is still a bend.
    short = max(1, int(round(90 / (t[1] - t[0]))))
    total = np.r_[0, np.cumsum(turn)]
    for b in out:
        s = total[b[1] : b[2] + 1]
        gap = min(short, len(s) - 1)
        peak = float(np.abs(s[gap:] - s[: len(s) - gap]).max()) if gap > 0 else 0.0
        b.append(peak >= CORNER and peak > 0.75 * abs(b[0]))
    return out


def waves(points, closed=False, least=2.5, side_only=False):
    """Number of times a line changes the way it bends, seen from the side, from above and from the front."""
    p = np.asarray(points, float)
    if closed or len(p) < 4:
        return 0, []
    if p[:, 1].min() < -50 and p[:, 1].max() > 50:
        side = p[p[:, 1] >= 0]  # both halves are the same drawing, so judge one
        p = side if len(side) >= 4 else p
    length = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
    if length < 80:
        return 0, []
    q, t = _even(p, max(4.0, length / 200))
    worst, where = 0, []
    for axes in ((0, 2),) if side_only else ((0, 2), (0, 1), (1, 2)):
        flat = q[:, axes]
        if np.linalg.norm(np.ptp(flat, axis=0)) < 0.5 * length:
            continue  # seen almost end on, every wobble looks like a bend
        b = _bends(flat, t, least)
        # Lines with corners change direction there on purpose. Count only the calm stretches between them.
        turns = [k for k in range(1, len(b)) if not b[k][3] and not b[k - 1][3]]
        if len(turns) > worst:
            worst, where = len(turns), [q[b[k][1]].round(1).tolist() for k in turns]
    return worst, where


def rough(points, closed=False):
    """Largest short wobble in mm, away from real corners. Nothing on a car looks nibbled."""
    p = np.asarray(points, float)
    if closed or len(p) < 8 or np.linalg.norm(np.diff(p, axis=0), axis=1).sum() < 160:
        return 0.0, None
    q, t = _even(p, 4.0)
    from scipy.signal import savgol_filter

    w = min(21, len(q) // 2 * 2 - 1)
    if w < 7:
        return 0.0, None
    calm = savgol_filter(q, w, 2, axis=0)
    gap = np.linalg.norm(q - calm, axis=1)
    k = w // 2
    d = q[k:] - q[:-k]
    cos = (d[:-k] * d[k:]).sum(1) / np.maximum(np.linalg.norm(d[:-k], axis=1) * np.linalg.norm(d[k:], axis=1), 1e-9)
    turn = np.zeros(len(q))
    turn[k:-k] = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    near = np.array([turn[max(0, i - k) : i + k + 1].max() for i in range(len(q))])
    gap[(near > CORNER)] = 0
    gap[:k] = gap[-k:] = 0
    i = int(gap.argmax())
    return float(gap[i]), q[i].round(1).tolist()


def lopsided(points):
    """A line across the car must be its own mirror image. Returns the largest difference in mm."""
    p = np.asarray(points, float)
    if p[:, 1].min() > -50 or p[:, 1].max() < 50:
        return 0.0
    dense = _even(p, 3.0)[0]
    twin = dense * [1, -1, 1]
    low = min(-dense[:, 1].min(), dense[:, 1].max())
    twin = twin[np.abs(twin[:, 1]) <= low]
    return float(np.max([np.linalg.norm(dense - r, axis=1).min() for r in twin[:: max(1, len(twin) // 80)]]))


def excuses(raw, names):
    """A real exception names the line, says why the car is really like that and where it can be seen."""
    raw = raw or {}
    for n, r in raw.items():
        check(n in names, f"exceptions: no line named {n}")
        check(isinstance(r, dict) and len(str(r.get("reason", "")).strip()) >= 10 and r.get("seen_in"), f"exceptions {n}: give reason and seen_in")
    return set(raw)


def audit(curves, issues, allow=(), severity="REVIEW", limit=2.0, over=()):
    """curves: name -> (points, closed). allow: lines with a proven exception.
    over: joints that run up the body side. Seen from the front they ride over every ridge, so only the side view must be calm."""
    out = {}
    for n, (p, closed) in curves.items():
        if n in allow:
            continue
        flank = n in over and np.median(np.abs(np.asarray(p, float)[:, 1])) > 400
        k, where = waves(p, closed, side_only=flank)
        gap = lopsided(p) if not closed else 0.0
        if k > 1:
            out[n] = k
            flag(issues, "WAVY_LINE", n, "A car line is straight or bends calmly one way, at most once back. Fit it again with fewer control points, "
                 "or split it where two different lines meet.", severity, changes=k, xyz_mm=where[:6])  # fmt: skip
        bite, at = rough(p, closed)
        if bite > 0.8:
            flag(issues, "NIBBLED_LINE", n, "The line shakes over a few centimetres. It follows clicks or shadows, not the car.", severity, mm=round(bite, 2), xyz_mm=at)
        if gap > limit:
            flag(issues, "NOT_MIRRORED", n, "Left and right differ. Draw one half and mirror it, unless the car really is different there.", severity, mm=round(gap, 1))
    return out
