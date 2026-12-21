"""Consensus offsets in a local metric plane orthogonal to a spatial guide tangent."""

from itertools import combinations
import numpy as np


def candidates(rows, radius, minimum_angle):
    active = [row for row in rows if row["peaks"]]
    if len({r["key"] for r in active}) < 3:
        return []
    out = []
    for a, b in combinations(active, 2):
        if a["key"] == b["key"]:
            continue
        u, v = a["a"], b["a"]
        if abs(u[0] * v[1] - v[0] * u[1]) < minimum_angle * np.linalg.norm(u) * np.linalg.norm(v):
            continue
        for i, _, _ in a["peaks"]:
            x, y = u - i * a["z"]
            for j, _, _ in b["peaks"]:
                m, n = v - j * b["z"]
                det = x * n - y * m
                if abs(det) < 1e-10:
                    continue
                h = (i * n - j * y) / det
                k = (j * x - i * m) / det
                if h * h + k * k <= radius * radius:
                    out.append((h, k))
    return out


def station(rows, radius, min_angle=14.0, sigma_px=0.75, max_sigma_mm=6.0):
    # Each vote is a measured image line. Its projection equation at unknown metric
    # offset q is (a - measured*z) @ q = measured, including perspective denominator.
    options = candidates(rows, radius, np.sin(np.deg2rad(min_angle)))
    if not options:
        return dict(state="weak_baseline_or_banks")
    q = np.asarray(options)
    if len(q) > 5000:
        return dict(state="too_many_peaks")
    active = [r for r in rows if r["peaks"]]
    residual = []
    peak_indices = []
    score = []
    for row in active:
        d = q @ row["a"] / np.maximum(0.001, 1 + q @ row["z"])
        peaks = np.asarray(row["peaks"])
        dist = abs(d[:, None] - peaks[:, 0])
        idx = dist.argmin(axis=1)
        val = dist[np.arange(len(q)), idx]
        peak_indices.append(idx)
        residual.append(val)
        score.append(
            (1 - np.minimum(1.0, (val / (2 * sigma_px)) ** 2)) ** 2 * (0.8 + 0.2 * peaks[idx, 1])
        )
    score = np.stack(score)
    residual = np.stack(residual)
    # One camera contributes at most one vote even when the two sides are both visible.
    unique = sorted({r["key"] for r in active})
    groups = [[j for j, v in enumerate(active) if v["key"] == k] for k in unique]
    votes = np.stack([score[idx].max(0) for idx in groups])
    strength = votes.sum(0)
    count = (votes > 0.12).sum(0)
    required = max(3, int(np.ceil(0.60 * len({r["key"] for r in rows}))))
    choices = count >= required
    if not choices.any():
        return dict(state="inconsistent")
    rank = strength - 0.05 * np.linalg.norm(q, axis=1) / radius
    i = int(np.where(choices, rank, -np.inf).argmax())
    independent = np.linalg.norm(q - q[i], axis=1) > max(2.5, 0.22 * radius)
    # A different combination of real peaks is evidence of ambiguity. Slightly
    # different intersections of the exact same rays must not create a second mode.
    idx = np.stack(peak_indices)
    independent &= (idx != idx[:, i, None]).any(axis=0)
    if np.any(independent & choices & (strength >= strength[i] - 0.35)):
        return dict(state="competing_lines")
    obs = []
    for j, row in enumerate(active):
        if residual[j, i] > sigma_px * 1.7:
            continue
        d, weight, width = row["peaks"][idx[j, i]]
        obs.append((row, d, weight, width))
    if len({r["key"] for r, _, _, _ in obs}) < required:
        return dict(state="inconsistent")
    A = np.array([r["a"] - d * r["z"] for r, d, _, _ in obs])
    b = np.array([d for r, d, _, _ in obs])
    w = np.sqrt(
        [
            (0.65 + 0.35 * weight) / sum(c["key"] == r["key"] for c, _, _, _ in obs)
            for r, _, weight, _ in obs
        ]
    )
    x, _, rank, s = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)
    if rank < 2 or s[-1] < 0.0001 or sigma_px / s[-1] > max_sigma_mm:
        return dict(state="weak_depth")
    if np.linalg.norm(x) > radius:
        return dict(state="outside_trust_region")
    error = abs(A @ x - b)
    if max(error) > 2 * sigma_px:
        return dict(state="inconsistent")
    return dict(
        state="supported",
        offset_mm=x,
        observed=[r["oid"] for r, _, _, _ in obs],
        apparent_width_px=[width for _, _, _, width in obs],
        sigma_mm=sigma_px / s[-1],
        peak_px=max(error),
    )


def compare(rows):
    """Score the same fixed visibility intervals. No withholding after seeing a miss."""
    table = {}
    labels = {}
    for i, samples in enumerate(rows):
        for row in samples:
            vals = [abs(p[0]) for p in row["peaks"]]
            dark = min(vals, default=1e6) <= 1.5
            high = min((abs(p[0]) for p in row["high"]), default=1e6) <= 1.5
            kind = "paired_dark" if dark else "bright_only" if high else "missing_or_offset"
            labels.setdefault(row["oid"], {}).setdefault(kind, []).append(i)
            table.setdefault(row["oid"], []).append(min(vals, default=None))
    out = {}
    for name, vals in table.items():
        data = np.array([v for v in vals if v is not None])
        out[name] = dict(
            visible=len(vals),
            observed=len(data),
            matched=float(np.sum(data <= 1.5) / len(vals)),
            bright_only_fraction=len(labels[name].get("bright_only", [])) / len(vals),
            by_station=labels[name],
            median_px=float(np.median(data)) if len(data) else None,
            p95_px=float(np.percentile(data, 95)) if len(data) else None,
        )
    return out
