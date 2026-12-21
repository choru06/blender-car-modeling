"""Prioritize where a local shoulder or apex needs inspection, before refining a whole car."""

import numpy as np
from curve_math import closest
from quality import flag


def candidates(curves, inputs, bindings, issues):
    """Screen for smoothing drift at measured marks and scale-dependent turns on the actual saved path.
    The shape of a fitted design curve is not physical evidence of the source corner.
    """
    targets = {r["name"]: r for r in inputs if "observed_mm" in r}
    items = []
    for name, curve in curves.items():
        p = np.asarray(curve["points_mm"], float)
        closed = curve["cyclic"]
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        total = s[-1]
        if total < 4:
            continue

        def at(x):
            t = np.mod(x, total) if closed else np.clip(x, 0, total)
            return np.column_stack([np.interp(t, s, a) for a in p.T])

        def turn(a, b, c):
            u, v = b - a, c - b
            mag = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
            d = (u * v).sum(1) / np.maximum(mag, 1e-9)
            return np.where(mag > 1e-9, np.degrees(np.arccos(np.clip(d, -1, 1))), 0)

        probe = np.linspace(0.0, total, min(4096, max(32, int(total))), endpoint=not closed)
        center = at(probe)
        radius = min(18.0, total * 0.125)
        angles = [turn(at(probe - d), center, at(probe + d)) for d in (min(2.0, radius * 0.2), radius)]
        small, wide = angles
        strength = wide + 0.5 * small
        if not closed:
            strength[(probe < radius) | (probe > total - radius)] = 0.0
        peaks = np.flatnonzero(
            (strength >= 35) & (strength > np.roll(strength, 1)) & (strength >= np.roll(strength, -1))
        )
        ranked = []
        for j in peaks:
            ranked.append(
                dict(
                    station=probe[j] / total,
                    xyz_mm=center[j],
                    score=strength[j],
                    near_deg=small[j],
                    broad_deg=wide[j],
                    near_span_mm=min(2.0, radius * 0.2),
                    broad_span_mm=radius,
                    trigger="concentrated" if small[j] > 0.65 * wide[j] else "distributed",
                )
            )
        if name in targets:
            m = np.asarray(targets[name]["observed_mm"], float)
            raw_turn = turn(np.roll(m, 1, axis=0), m, np.roll(m, -1, axis=0))
            if not closed:
                raw_turn[[0, -1]] = 0
            error, foot, ids = closest(p, m)
            worst = []
            for i in np.flatnonzero(raw_turn >= 26):
                station = np.interp(ids[i], np.linspace(0, 1, len(s)), s) / total
                drift = error[i]
                j = int(np.argmin(abs(probe - station * total)))
                ranked.append(
                    dict(
                        station=station,
                        xyz_mm=foot[i],
                        physical_mark_mm=m[i],
                        mark_index=int(i),
                        score=raw_turn[i] + min(100, drift * 8),
                        turn_at_mark_deg=raw_turn[i],
                        offset_mm=drift,
                        near_deg=small[j],
                        broad_deg=wide[j],
                        near_span_mm=min(2.0, radius * 0.2),
                        broad_span_mm=radius,
                        trigger="missed_mark" if drift > 2 else "sparse_turn",
                    )
                )
                if drift > 2:
                    worst.append((drift, int(i)))
            if worst:
                gap, index = max(worst)
                flag(
                    issues,
                    "DRAFT_ROUNDING",
                    name,
                    "The fitted path misses a turning mark. Check both shoulders and apex before introducing a common corner or radius.",
                    "REVIEW",
                    mm=gap,
                    index=index,
                )
        # Merge local maxima on the same arc interval, including cyclic wraps.
        kept = []
        for r in sorted(ranked, key=lambda a: -a["score"]):
            d = [abs(k["station"] - r["station"]) for k in kept]
            if any((min(q, 1 - q) if closed else q) * total < radius for q in d):
                continue
            kept.append(r)
            info = bindings.get(name, {})
            items.append(dict(r, curve=name, family=info.get("family"), role=info.get("role")))
            if len(kept) >= 6:
                break
    # Spread the first review across distinct features. Keep all raw candidates on disk.
    first, more = [], []
    used = set()
    for row in sorted(items, key=lambda r: -r["score"]):
        k = bindings.get(row["curve"], {}).get("instance") or row["curve"]
        (more if k in used else first).append(row)
        used.add(k)
    return first + more


def focus_rows(rows):
    labels = dict(
        missed_mark="기준점 이탈",
        sparse_turn="모서리 측정",
        distributed="완만한 회전",
        concentrated="급한 회전",
    )
    return [
        dict(
            curve=r["curve"],
            xyz_mm=r["xyz_mm"],
            text=labels[r["trigger"]] + " · " + r["curve"] + " · " + str(round(r["station"] * 100)) + "%",
            reference_mm=r.get("physical_mark_mm"),
        )
        for r in rows[:80]
    ]
