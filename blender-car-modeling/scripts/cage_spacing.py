"""Place common control stations from dense measured sections, keeping authored rails."""

import numpy as np
from quality import check


def simplify(rows, *, error_mm, max_span_mm, anchors=(), growth=2.0):
    """Return a subset of input columns. Distances bound the input polyline, before SubD."""
    check(np.asarray(rows).dtype.kind in "iuf", "Use real section points")
    p = np.asarray(rows, float)
    check(
        p.ndim == 3
        and p.shape[2] == 3
        and 1 <= p.shape[0]
        and 2 <= p.shape[1] <= 8192
        and p.size <= 3_000_000
        and np.isfinite(p).all(),
        "Supply a finite strip of measured XYZ rows",
    )
    check(
        all(type(x) in (float, int) and x > 0 and np.isfinite(x) for x in (error_mm, max_span_mm, growth))
        and growth > 1,
        "Use positive mm limits and a span growth ratio above one",
    )
    n = p.shape[1]
    check(
        isinstance(anchors, (tuple, list)) and all(type(i) is int and 0 <= i < n for i in anchors),
        "Pin valid column indices",
    )
    lengths = np.linalg.norm(np.diff(p, axis=1), axis=2)
    check(
        lengths.min() > 1.0e-8 and lengths.max() <= max_span_mm + 1e-8,
        "Resolve collapsed controls or sample the reference more densely",
    )
    arc = np.column_stack((np.zeros(len(p)), np.cumsum(lengths, axis=1)))
    locked = sorted({0, *anchors, n - 1})

    def refine(spans):
        done = []
        while spans:
            a, b = spans.pop()
            if b == a + 1:
                done.append((a, b, 0.0))
                continue
            # The same column must be retained in every station row.
            d = arc[:, b] - arc[:, a]
            t = (arc[:, a : b + 1] - arc[:, a, None]) / d[:, None]
            chord = p[:, a, None] + (p[:, b, None] - p[:, a, None]) * t[:, :, None]
            misses = np.linalg.norm(p[:, a : b + 1] - chord, axis=2).max(axis=0)
            k = int(misses.argmax())
            if misses[k] > error_mm:
                mid = min(b - 1, max(a + 1, a + k))
            elif d.max() > max_span_mm:
                mid = a + 1 + int(np.abs(np.median(t[:, 1:-1], axis=0) - 0.5).argmin())
            else:
                done.append((a, b, float(misses[k])))
                continue
            spans.extend(((a, mid), (mid, b)))
        return sorted(done)

    spans = refine(list(zip(locked, locked[1:])))
    while True:
        starts = np.array([a for a, _, _ in spans])
        spans_mm = arc[:, np.r_[starts[1:], n - 1]] - arc[:, starts]
        wide = spans_mm[:, :-1] > growth * spans_mm[:, 1:] + 1e-8
        narrow = spans_mm[:, 1:] > growth * spans_mm[:, :-1] + 1e-8
        split = np.r_[wide.any(0), False] | np.r_[False, narrow.any(0)]
        if not split.any():
            break
        keep = []
        again = []
        for i, (a, b, dev) in enumerate(spans):
            if not split[i]:
                keep.append((a, b, dev))
                continue
            check(b > a + 1, f"Source spacing already jumps at column {a}. Resample before simplifying")
            u = (arc[:, a + 1 : b] - arc[:, a, None]) / spans_mm[:, i, None]
            k = a + 1 + int(np.abs(np.median(u, axis=0) - 0.5).argmin())
            again.extend(((a, k), (k, b)))
        spans = sorted(keep + refine(again))
    cols = [*starts.tolist(), n - 1]
    return p[:, cols].copy(), dict(
        columns=cols, peak_mm=max(t[2] for t in spans), spacing_mm=[float(spans_mm.min()), float(spans_mm.max())]
    )
