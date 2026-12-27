"""Advisory scanline discontinuities for inspection after fitting."""

import numpy as np


def _candidates(row):
    marks, ok, j = row["marks"], row["ok"], row["j"]
    scale = 1000.0 / row["cam"].size[0]
    scan = marks[:, 1 - j]
    order = np.argsort(scan, kind="stable")
    # Keep misses in scan order. Unlike marks and hit, err, slope and ends
    # are indexed only by successful samples in the original input order.
    slot = np.cumsum(ok) - 1
    for a, b in zip(order, order[1:]):
        if not (ok[a] and ok[b]):
            continue
        u, v = slot[a], slot[b]
        span = float(scan[b] - scan[a]) * scale
        drift = abs(marks[b, j] - marks[a, j]) * scale
        jump = float(abs(row["err"][v] - row["err"][u])) * scale
        # Local, mostly scan-aligned marks. Require a substantial residual step
        # even at dense sampling, and a steep change relative to the spacing.
        if not 0 < span <= 50 or drift > span or jump < max(12, 2 * span):
            continue

        # A steep but smooth contour can cross many short edges. Compare the
        # observed travel with the two projected edge tangents over this interval.
        travel = (row["hit"][b, j] - row["hit"][a, j]) * scale
        expected = span * (row["slope"][u] + row["slope"][v]) / 2
        if abs(travel - expected) <= jump / 2:
            continue
        if abs(row["err"][u]) < abs(row["err"][v]):
            a, b, u, v = b, a, v, u
        edge = tuple(sorted(row["ends"][u]))
        other = tuple(sorted(row["ends"][v]))
        if not set(edge).isdisjoint(other):
            continue
        yield edge, other, dict(
            view=str(row["info"]["view"]),
            feature=str(row["info"]["feature"]),
            index=int(a),
            neighbor=int(b),
            target=marks[a].tolist(),
            hit=row["hit"][a].tolist(),
            jump_per_1000=jump,
            span_per_1000=span,
        )


def _edge_names(model, candidates):
    """Look up only the requested edges. Two shared vertices need not share a face."""
    tri, part, labels = model["tri"], model["part"], model["names"]
    names = {edge: set() for a, b, _ in candidates for edge in (a, b)}
    wanted = np.zeros(len(model["points"]), bool)
    for a, b in names:
        wanted[a] = wanted[b] = True
    for start in range(0, len(tri), 150000):
        triangles = tri[start : start + 150000]
        for i in np.flatnonzero(np.count_nonzero(wanted[triangles], axis=1) >= 2):
            a, b, c = sorted(triangles[i])
            for edge in ((a, b), (a, c), (b, c)):
                if edge in names:
                    names[edge].add(str(labels[part[start + i]]))
    return names


def jumps(model, rows, limit=3):
    """Rank possible support changes by signed residual step, without inferring a cause.

    Indices and image coordinates refer to the original marks. Both distances
    are in pixels per 1000 pixels of image width, including for vertical scans.
    """
    if limit <= 0:
        return []
    candidates = [pair for row in rows for pair in _candidates(row)]
    if not candidates:
        return []
    names = _edge_names(model, candidates)
    result = []
    for edge, other, item in sorted(candidates, key=lambda pair: -pair[2]["jump_per_1000"]):
        if len(names[edge]) > 1 or len(names[other]) > 1:
            continue
        item["part"] = next(iter(names[edge]), None)
        item["other_part"] = next(iter(names[other]), None)
        result.append(item)
        if len(result) == limit:
            break
    return result
