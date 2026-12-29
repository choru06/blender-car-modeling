"""Pick a small working pair for a feature the agent has already identified."""

from itertools import combinations
import numpy as np

from quality import array, check


def pairs(
    guides, views, point_mm, *, reflection=None, out=None, noise_px=1.0, min_angle_deg=12.0, margin_px=6.0, limit=3
):
    """Rank by worst-axis precision. The bearing is local to this part."""
    check(
        isinstance(views, (list, tuple))
        and 2 <= len(views) <= 128
        and all(isinstance(k, str) for k in views)
        and len(set(views)) == len(views),
        "List 2..128 distinct working views where you see the same feature",
    )
    check(type(limit) is int and 1 <= limit <= 32, "Choose 1..32 pairs")
    check(
        all(type(n) in (int, float) and np.isfinite(n) for n in (min_angle_deg, margin_px, noise_px))
        and 0 < min_angle_deg <= 90
        and noise_px > 0
        and margin_px >= 0,
        "Invalid view limits",
    )
    levels = {} if reflection is None else reflection
    check(
        isinstance(levels, dict)
        and levels.keys() <= set(views)
        and all(l in ("low", "medium", "high") for l in levels.values()),
        "Use low, medium or high reflection",
    )
    p = array(point_mm, (3,), "axle mm") / 1000
    if out is not None:
        out = array(out, (3,), "out")
        check(np.linalg.norm(out) > 1e-9, "Use an outward direction")
    seen = {}
    for k in sorted(views):
        guides._working([k])
        cam = guides.cameras[k]
        M = guides.P[k]
        q = M @ np.r_[p, 1.0]
        ray = np.asarray(cam["matrix_world"])[:3, 3] - p
        if q[2] <= 1e-6 or (out is not None and ray @ out <= 0):
            continue
        xy = q[:2] / q[2]
        if np.any(xy < margin_px) or np.any(xy >= np.array([cam["width"], cam["height"]]) - margin_px):
            continue
        jac = (M[:2, :3] - xy[:, None] * M[2, :3]) / q[2]
        seen[k] = (ray / np.linalg.norm(ray), jac)
    proposals = []
    for a, b in combinations(seen, 2):
        if guides._observations[a] & guides._observations[b]:
            continue
        angle = np.degrees(np.arccos(np.clip(seen[a][0] @ seen[b][0], -1.0, 1.0)))
        if min(angle, 180 - angle) < min_angle_deg:
            continue
        j = np.vstack((seen[a][1], seen[b][1]))
        small = np.linalg.svd(j, compute_uv=False)[-1]
        if small <= 1e-9:
            continue
        sigma = 1000 * noise_px / small
        # Reflection is a selection preference, never a change to the measured geometry.
        cost = {"low": 0.0, "medium": 0.15, "high": 0.7, None: 0.1}
        priority = sigma * (1 + cost[levels.get(a)] + cost[levels.get(b)])
        proposals.append((priority, a, b, dict(views=[a, b], angle_deg=float(angle), sigma_mm=float(sigma))))
    return [row for _, _, _, row in sorted(proposals)[:limit]]
