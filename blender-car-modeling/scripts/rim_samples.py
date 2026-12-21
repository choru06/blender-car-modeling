"""Collect sparse image evidence at the metal/tire interface. Never output fitted ellipse points."""

import math

import cv2 as cv
import numpy as np

from quality import array, check


def _ellipse(c):
    if len(c) < 6:
        return None
    try:
        (x, y), (u, v), a = cv.fitEllipse(np.asarray(c, dtype=np.float32))
    except cv.error:
        return None
    e = np.array([x, y, u * 0.5, v * 0.5, a], float)
    return e if np.isfinite(e).all() and min(e[2:4]) > 1.8 and v >= u else None


def _axes(e, n=144):
    a = math.radians(e[4])
    R = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
    t = (np.arange(n) + 0.25) * (math.tau / n)
    c = np.stack([np.cos(t), np.sin(t)], axis=1)
    p = e[:2] + (c * e[2:4]) @ R
    d = (c / e[2:4]) @ R
    return p, d / np.linalg.norm(d, axis=1)[:, None]


def _profile(luma, e, span, polarity):
    # Empirical local gradient extrema. Use positive outward contrast only when the user asks.
    p, d = _axes(e)
    dt = 0.25
    r = np.arange(-span - 1, span + 1 + 0.01, dt)
    xy = (p[:, None, :] + r[None, :, None] * d[:, None, :]).astype(np.float32)
    h, w = luma.shape
    keep = ((xy[:, :, 0] > 1) & (xy[:, :, 0] < w - 2) & (xy[:, :, 1] > 1) & (xy[:, :, 1] < h - 2)).all(1)
    value = cv.remap(luma, xy, None, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
    slope = polarity * (value[:, :-8] - value[:, 8:])
    margin = r[4:-4]
    winner = (slope / (1 + (margin[None, :] / max(0.8, span * 0.65)) ** 2)).argmax(axis=1)
    # Keep the peak observed in each ray. Do not extrapolate into occluded sectors.
    bins = np.arange(len(p))
    z = slope[bins, winner]
    local = (winner > 0) & (winner < len(margin) - 1)
    rleft = slope[bins, np.maximum(winner - 1, 0)]
    rright = slope[bins, np.minimum(winner + 1, len(margin) - 1)]
    den = np.maximum(2 * z - rleft - rright, 0.1)
    peak = margin[winner] + dt * np.clip(0.5 * (rright - rleft) / den, -0.75, 0.75)
    valid = keep & local & (z > max(4.0, 0.12 * float(np.percentile(z[keep], 80)) if keep.any() else 4.0))
    return p + peak[:, None] * d, peak, z, valid


def _refine(luma, e, polarity, cap=False):
    # Alternating sectors only. Reserve the rest for an internal consistency diagnostic.
    train = (np.arange(144) // 6) % 2 == 0
    for span in (2.25, 1.75, 1.5) if cap else (4.0, 3.0, 2.0):
        xy, delta, z, mask = _profile(luma, e, span, polarity)
        good = mask & train & (np.abs(delta) < 0.9 * span)
        if good.sum() < 30:
            return None
        e2 = _ellipse(xy[good])
        if e2 is None or abs(e2[3] / e[3] - 1) > 0.20 or np.linalg.norm(e2[:2] - e[:2]) > span * 2:
            return None
        e = e2
    xy, delta, z, mask = _profile(luma, e, 2.5, polarity)
    ok = mask & (np.abs(delta) < 1.4)
    score = np.mean(np.clip(z / 25.0, 0, 1) * ok * np.exp(-0.5 * (delta / 0.9) ** 2))
    held = ok & ~train
    if held.sum() < 20 or ok.sum() < 68:
        return None
    # Select one physical sample in each supported angular bin, using residual and contrast.
    samples = []
    sectors = []
    for i in range(0, len(mask), 6):
        ix = np.arange(i, i + 6)
        ix = ix[ok[ix]]
        if len(ix) < 3:
            continue
        j = ix[np.argmin(abs(delta[ix] - np.median(delta[ix])) + 0.025 * abs(ix - i - 2.5))]
        samples.append(xy[j])
        sectors.append(i // 6)
    if len(samples) < 12:
        return None
    return dict(
        ellipse=e,
        samples=np.array(samples),
        sectors=sectors,
        score=float(score),
        support=float(np.mean(ok)),
        check_support=float(held.sum() / (~train).sum()),
        check_p95_px=float(np.percentile(np.abs(delta[held]), 95)),
        contrast_luma=float(np.median(z[ok])),
        polarity=int(polarity),
    )


def _near(e, b, limit):
    sam, _ = _axes(e, 36)
    a = math.radians(b[4])
    uv = (sam - b[:2]) @ np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    residual = (np.linalg.norm(uv / b[2:4], axis=1) - 1) * b[3]
    return np.max(np.abs(residual)) < limit


def _seeds(crop, r, xy):
    blurred = cv.GaussianBlur(crop, (5, 5), 0.85)
    contours = []
    for low, high in ((12, 34), (5, 16), (36, 93)):
        mask = cv.Canny(blurred, low, high, L2gradient=True)
        for c in cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)[0]:
            if len(c) < max(14, r * 0.24):
                continue
            e = _ellipse(c)
            if e is None or e[2] < e[3] * 0.21:
                continue
            offset = np.linalg.norm(e[:2] - xy)
            if 0.78 * r < e[3] < 1.19 * r and offset < 0.55 * r and len(c) > 1.6 * r:
                contours.append((len(c), False, e))
            if 0.065 * r < e[3] < 0.225 * r and offset < 0.15 * r and len(c) > 0.26 * r:
                contours.append((len(c), True, e))
    # Suppress nearly identical Canny detections.
    used = {True: [], False: []}
    for _, is_cap, e in sorted(contours, key=lambda v: -v[0]):
        if len(used[is_cap]) < 15 and not any(_near(e, b, 0.72 if is_cap else 1.6) for b in used[is_cap]):
            used[is_cap].append(e)
    return used


def _best(luma, seeds, r, hint, polarity, ring=None):
    is_cap = ring is not None
    fits = []
    for e in seeds:
        for pol in [polarity] if polarity else [1, -1]:
            d = _refine(luma, e, pol, is_cap)
            if d is None:
                continue
            u = d["ellipse"]
            offset = np.linalg.norm(u[:2] - hint) / r
            if is_cap:
                if offset > 0.12 or not 0.065 < u[3] / r < 0.215:
                    continue
                # Disk may be recessed and therefore not concentric with the actual rim.
                g = ring["ellipse"]
                diff = abs(u[2] / u[3] - g[2] / g[3])
                if diff > 0.25:
                    continue
                penalty = offset * 1.3 + diff * 0.75
            else:
                if offset > 0.48 or not 0.78 < u[3] / r < 1.19 or u[2] / u[3] < 0.21:
                    continue
                penalty = 0.8 * abs(u[3] / r - 1)
            d["rank"] = d["score"] - penalty
            fits.append(d)
    fits.sort(key=lambda d: -d["rank"])
    if not fits:
        return None
    best = fits[0]
    other = next(
        (d for d in fits if not _near(d["ellipse"], best["ellipse"], 1.6 if is_cap else 2.2)), None
    )
    best["alternative"] = (
        None
        if other is None
        else dict(rank=other["rank"], ellipse=other["ellipse"], polarity=other["polarity"])
    )
    return best


def _disk_seeds(luma, r, hint, ring, polarity):
    # A partly visible cap often has no closed Canny contour. Search a family of small,
    # similarly oriented disks. These are seeds only and must pass the same pixel test.
    g = ring["ellipse"]
    span = min(24, r * 0.14)
    y, x = np.mgrid[-span : span + 1 : 1.25, -span : span + 1 : 1.25]
    offsets = np.stack([x.ravel(), y.ravel()], axis=1)
    seeds = []
    for radius in np.linspace(max(5, r * 0.08), r * 0.20, 9):
        e = np.r_[hint, radius * g[2] / g[3], radius, g[4]]
        p, d = _axes(e, 32)
        inside = (p - d * 1.4 + offsets[:, None, :]).astype(np.float32)
        outside = (p + d * 1.4 + offsets[:, None, :]).astype(np.float32)
        if inside.shape[0] >= 32767:
            return []
        z = cv.remap(luma, inside, None, cv.INTER_LINEAR) - cv.remap(luma, outside, None, cv.INTER_LINEAR)
        z = z * polarity if polarity else abs(z)
        scores = np.mean(np.clip(z / 20.0, 0, 1), axis=1)
        best = scores.argmax()
        if scores[best] > 0.48:
            e[:2] += offsets[best]
            seeds.append((scores[best], e))
    return [e for _, e in sorted(seeds, key=lambda a: -a[0])[:3]]


def measure(frame, seed, polarity=1, cap_mode="assist"):
    check(polarity in (-1, 0, 1), "rim polarity must be -1, 0 or 1")
    check(cap_mode in ("assist", "manual"), "cap_mode must be assist or manual")
    x, y, r = array(seed, (3,), "seed [cap x,cap y,metal radius in pixels]")
    h, w = frame.shape[:2]
    check(20 <= r <= min(w, h) * 0.6 and 0 <= x < w and 0 <= y < h, "Invalid wheel center or radius")
    lo = np.maximum(np.floor([x - 1.8 * r, y - 1.8 * r]), [0, 0]).astype(int)
    hi = np.minimum(np.ceil([x + 1.8 * r, y + 1.8 * r]), [w, h]).astype(int)
    origin = lo + 0.5
    hint = np.array([x, y]) - origin
    crop = frame[lo[1] : hi[1], lo[0] : hi[0]]
    if crop.ndim == 3:
        crop = cv.cvtColor(crop, cv.COLOR_BGR2GRAY)
    luma = cv.GaussianBlur(crop.astype(np.float32), (5, 5), 0.55)
    seeds = _seeds(crop, r, hint)
    ring = _best(luma, seeds[False], r, hint, polarity)
    if ring is None:
        return dict(hub=[x, y], rim=[], cap=None, ring=None, alerts=["NO_COHERENT_LIP"])
    disk = _best(luma, seeds[True], r, hint, polarity, ring) if cap_mode == "assist" else None
    if disk is None and cap_mode == "assist" and r >= 40:
        disk = _best(luma, _disk_seeds(luma, r, hint, ring, polarity), r, hint, polarity, ring)
    alerts = []
    for name, d in (("LIP", ring), ("CAP", disk)):
        if not d:
            if cap_mode == "assist":
                alerts.append("MANUAL_CAP")
            continue
        d["ellipse"][:2] += origin
        d["samples"] += origin
        if d["alternative"]:
            d["alternative"]["ellipse"][:2] += origin
            if d["rank"] - d["alternative"]["rank"] < 0.095:
                alerts.append("AMBIGUOUS_" + name)
        if d["check_support"] < 0.66 or d["support"] < 0.7 or d["check_p95_px"] > 1.05:
            alerts.append("WEAK_" + name)
    if disk and np.linalg.norm(disk["ellipse"][:2] - [x, y]) > r * 0.085:
        alerts.append("CHECK_CAP_SHIFT")
    return dict(
        hub=[x, y]
        if not disk or any(a.endswith("CAP") or a == "CHECK_CAP_SHIFT" for a in alerts)
        else disk["ellipse"][:2].tolist(),
        rim=ring["samples"].tolist(),
        cap=disk,
        ring=ring,
        alerts=alerts,
    )
