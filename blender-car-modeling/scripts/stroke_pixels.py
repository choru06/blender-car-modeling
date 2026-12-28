"""Sample a curved band of a photo. All signal tests are in native pixels."""

import cv2 as cv
import numpy as np

from quality import check


def path(clicks, spacing):
    from scipy.interpolate import PchipInterpolator

    delta = np.diff(clicks, axis=0)
    length = np.linalg.norm(delta, axis=1)
    check(np.all(length >= 1), "Separate consecutive clicks by at least one source pixel")
    d = delta / length[:, None]
    check(np.all((d[:-1] * d[1:]).sum(1) > -.35), "Split sharp corners and reversals into separate traces")
    knots = np.r_[0, length.cumsum()]
    count = int(np.ceil(knots[-1] / spacing)) + 1
    check(3 <= count <= 512, "Use a spacing that gives 3..512 samples")
    # PCHIP has no overshoot between the clicks. Smooth the estimated tangent
    # separately so a single kink does not rotate a whole profile.
    xy = PchipInterpolator(knots, clicks)(np.linspace(0, knots[-1], count))
    v = np.gradient(xy, axis=0)
    speed = np.linalg.norm(v, axis=1)
    check(speed.min() > .25, "Trace doubles back or samples are too close")
    return xy, v / speed[:, None]


def _strip(image, xy, tangent, offsets):
    perp = tangent[:, ::-1] * [-1., 1.]
    gc = xy[:, None, :] + perp[:, None, :] * offsets[None, :, None]
    # Average along the edge, not across it. Keep clipped samples out of the
    # evidence even if border replication would make a spurious peak.
    normal = np.zeros(gc.shape[:2] + (3,), np.float32)
    valid = np.ones(gc.shape[:2], bool)
    for dist, weight in ((0, .5), (-1.25, .25), (1.25, .25)):
        points = (gc + dist * tangent[:, None]).astype(np.float32)
        valid &= (points >= 0).all(axis=2) & (points <= np.array(image.shape[1::-1]) - 1).all(axis=2)
        normal += weight * cv.remap(image, points, None, cv.INTER_LINEAR)
    return normal, valid


def _steps(image, polarity):
    # Two scales must support the same transition. Use the colour gradient
    # for equal-luminance trim. A ramp by itself has no localized maximum.
    blurred = cv.GaussianBlur(image, (7, 1), 1.15)
    gradient = cv.Sobel(blurred, cv.CV_32F, 1, 0, ksize=1)
    wide = cv.Sobel(cv.GaussianBlur(image, (13, 1), 2.35), cv.CV_32F, 1, 0, ksize=1)
    if polarity != "either":
        sign = 1 if polarity == "lighter" else -1
        a, b = (sign * cv.cvtColor(g, cv.COLOR_BGR2GRAY) for g in (gradient, wide))
    else:
        a = np.sqrt((gradient**2).mean(axis=2))
        b = np.sum(gradient * wide, axis=2) / np.maximum(3 * a, 1.e-5)
    return np.minimum(a, 1.65 * b)


def _peaks(image, offsets, valid, radius, kind, polarity):
    def eligible(i, j):
        return abs(offsets[j]) <= radius + .25 and valid[i, j - 7:j + 8].all()

    if kind in ("dark", "bright"):
        from seam_pixels import troughs

        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        for i, peaks in enumerate(troughs(gray if kind == "dark" else 255. - gray)):
            yield [(d, score, width) for d, score, width in peaks
                   if abs(d) <= radius and eligible(i, round(2 * d) + len(offsets) // 2)]
        return

    response = _steps(image, polarity)
    peaks = np.zeros_like(valid)
    peaks[:, 1:-1] = ((response[:, 1:-1] >= response[:, :-2]) &
                      (response[:, 1:-1] > response[:, 2:]) & (response[:, 1:-1] >= 6))
    for i, row in enumerate(response):
        choices = []
        for j in np.flatnonzero(peaks[i] & (np.abs(offsets) <= radius + .25)):
            if not eligible(i, j):
                continue
            a, b, c = row[j - 1:j + 2]
            if min(b - row[j - 5], b - row[j + 5]) < b * .28:
                continue
            dx = .25 * (c - a) / max(2 * b - a - c, 1.e-5)
            d = offsets[j] + dx
            if abs(d) <= radius:
                choices.append((d, float(min(1., b / 24)), 0.))
        yield choices


def _choose(rows, xy, radius):
    """Score alternate paths in both directions, including the cost of a break."""
    n = len(rows)
    options = 6
    data = np.zeros((n, options + 1, 3))
    loss = np.full((n, options + 1), np.inf)
    loss[:, -1] = 1.
    for i, row in enumerate(rows):
        ranked = sorted(row, key=lambda p: (.55 * (p[0] / radius)**2 - .85 * p[1], abs(p[0])))
        for j, p in enumerate(ranked[:options]):
            data[i, j] = p
            loss[i, j] = .68 * (1 - p[1]) + .52 * (p[0] / radius)**2
    offset = data[:, :, 0]
    pitch = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    jump = abs(offset[:-1, :, None] - offset[1:, None, :])
    scale = 1.5 + pitch * .21
    trans = .13 * (jump / scale[:, None, None])**2
    trans[jump > (pitch * .80 + 2)[:, None, None]] = np.inf
    trans[:, -1, :] = .29
    trans[:, :, -1] = .29
    trans[:, -1, -1] = 0
    forward, reverse = loss.copy(), loss.copy()
    for i in range(1, n):
        forward[i] += (forward[i - 1, :, None] + trans[i - 1]).min(axis=0)
        reverse[-i - 1] += (trans[-i] + reverse[-i, None, :]).min(axis=1)
    # The best score for a complete path through each individual candidate.
    total = forward + np.where(np.isfinite(loss), reverse, 0) - np.where(np.isfinite(loss), loss, 0)
    best = total.argmin(axis=1)
    indices = np.arange(n)
    at = indices, best
    shifts, score, spans = data[at].T
    rival = (np.abs(offset - shifts[:, None]) > 1.25) & np.isfinite(loss)
    rival[:, -1] = False
    delta = np.where(rival, total, np.inf).min(axis=1) - total[at]
    # Even a consistent long path is dubious when another parallel edge
    # is comparably strong and comparably close to the agent's stroke.
    close = (abs(offset) <= abs(shifts[:, None]) + max(1., radius * .14))
    strong = (data[:, :, 1] >= score[:, None] * .80)
    rivals = np.sum(rival & close & strong, axis=1) > 0
    unclear = (delta < .19) | rivals
    weak = best == options
    valid = ~(weak | unclear)
    neighbor = valid[:-1] & valid[1:] & (abs(np.diff(shifts)) <= pitch * .65 + 1.75)
    isolated = ~np.r_[True, neighbor] & ~np.r_[neighbor, True]
    isolated[[0, -1]] = ~neighbor[[0, -1]]
    lost = ~np.array([bool(row) for row in rows])
    reason = np.select([lost, weak, unclear, isolated], ["weak", "break", "rival", "isolated"], default="edge")
    return shifts, spans, reason


def sample(image, xy, tangent, radius, kind, polarity):
    offsets = np.arange(-int(np.ceil(2 * radius)) - 12, int(np.ceil(2 * radius)) + 13) * .5
    band, valid = _strip(image, xy, tangent, offsets)
    peaks = list(_peaks(band, offsets, valid, radius, kind, polarity))
    shift, span, why = _choose(peaks, xy, radius)
    support = valid[:, np.abs(offsets) <= radius + 3.5]
    why[~support.any(axis=1)] = "clipped"
    points = xy + tangent[:, ::-1] * [-1., 1.] * shift[:, None]
    points[why != "edge"] = np.nan
    span[why != "edge"] = np.nan
    return points, span, why
