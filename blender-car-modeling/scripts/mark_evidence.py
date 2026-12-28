"""Local guide observations. Never fit, relabel or infer visibility from contrast."""

from itertools import islice
from pathlib import Path

import cv2 as cv
import numpy as np

from quality import check
from contour_owner import owners


_MIN_GAP = 12


def _transitions(strip, start, low, high):
    """Centre-line gray jumps supported along a short, possibly sloping edge."""
    # Position k is the break between pixels k-1 and k in increasing image order.
    step = np.diff(strip)
    span = strip[:, 3:] - strip[:, :-3]
    strength = abs(step[6])
    peaks = np.flatnonzero(
        (strength[1:-1] >= 10) & (strength[1:-1] > strength[:-2])
        & (strength[1:-1] >= strength[2:]) & (np.sign(step[6, 1:-1]) * span[6] >= 28)
    ) + 2
    # Look along straight tracks, never maximizing each adjacent scan independently.
    # The same polarity must persist at both the one- and three-pixel scales.
    lines = np.arange(13)
    # A diagonal can cross either side of the centre pixel. Vary the intercept
    # of each track without resizing the photo or moving the observed peak.
    slopes, phases = np.meshgrid(np.arange(-20, 21) / 8, [0, -.375, .375])
    offsets = np.rint(slopes.reshape(-1, 1) * (lines - 6) + phases.reshape(-1, 1)).astype(int)
    for k in peaks:
        if not low <= k + start <= high:
            continue
        delta = int(step[6, k - 1])
        sign = 1 if delta > 0 else -1
        pos = k + offsets
        valid = (pos >= 2) & (pos <= strip.shape[1] - 2)
        pos = pos.clip(2, strip.shape[1] - 2)
        broad = sign * span[lines, pos - 2]
        aligned = valid & (broad >= 22) & (sign * step[lines, pos - 1] >= 4)
        count = aligned.sum(axis=1)
        best = (count + (aligned * broad).mean(axis=1) / 256).argmax()
        if count[best] >= 10:
            yield dict(at_px=int(k + start), delta_gray=delta, lines=int(count[best]),
                       slope=float(slopes.flat[best]))


def _assess(report, gray, station, start, a, b):
    gap = abs(b - a)
    strip = gray[station - 6:station + 7].astype(np.int16)
    radius = min(18, .4 * gap)
    low, high = min(a, b) - radius, max(a, b) + radius
    # Six candidates already make the scan too cluttered for a warning.
    peaks = list(islice(_transitions(strip, start, low, high), 6))
    report["candidates"] = peaks
    local = strip[:, max(0, int(low) - start):int(high) - start + 1]
    # Repeated slats or a busy reflection can put a peak close to any mark.
    spacing = np.diff([p["at_px"] for p in peaks])
    repeating = len(spacing) >= 2 and spacing.min() >= .85 * spacing.max()
    if repeating or len(peaks) > min(5, 2 + gap // _MIN_GAP) or np.median(abs(np.diff(local))) > 9:
        return "Dense or noisy transitions. Inspect the clean crop."
    if len(peaks) < 2:
        return "Fewer than two coherent transitions."
    pair = []
    for end in (a, b):
        edge = min(peaks, key=lambda p: abs(p["at_px"] - end))
        # Bound distance normal to the track as well as along the scan.
        if abs(edge["at_px"] - end) > min(radius, 10 * np.hypot(1, edge["slope"])):
            return "Missing a nearby transition at one or both ends."
        pair.append(edge)

    def narrow(p):
        return any(abs(p["at_px"] - q["at_px"]) <= 5 and p["delta_gray"] * q["delta_gray"] < 0
                   for q in peaks)

    if all(map(narrow, pair)):
        return "Both jumps reverse within five pixels. Check for narrow highlights."
    positions = [p["at_px"] for p in pair]
    if not max(_MIN_GAP, .6 * gap) <= abs(positions[1] - positions[0]) <= 1.3 * gap:
        return "Transitions do not span the discrepancy."
    report.update(state="CHECK_BOUNDARY", pair_px=positions)
    return "Compare both breaks in another guide. Reflections can also produce edges."


def evidence(study, view, feature, index, path=None):
    """Inspect one original guide scan. Optionally write a new native-crop PNG."""
    if path is not None:
        path = Path(path)
        check(path.suffix.lower() == ".png", "Choose a new PNG path")
    cases, rows = study._measure()
    row = next((r for r in rows if (r["info"]["view"], r["info"]["feature"], r["info"]["use"])
                == (view, feature, "guide")), None)
    check(row is not None, "Choose a marked guide feature")
    check(type(index) is int and 0 <= index < len(row["ok"]), "Bad mark index")
    j = row["j"]
    mark = row["marks"][index]
    fixed = float(mark[1 - j])
    b = float(mark[j])
    report = dict(view=view, feature=feature, index=index, edge=row["info"]["edge"], axis="xy"[j],
                  station_px=fixed, mark_px=b, candidates=[], state="UNRESOLVED")
    if not row["ok"][index]:
        return dict(report, reason="No projected support at this station.")

    # ends is compacted to hits. hit and marks retain the original scan indices.
    slot = int(row["ok"][:index].sum())
    vertex = row["ends"][slot, 0]
    parts = list(study._parts.values())
    ends = np.cumsum([len(p.points) for p in parts])
    part = parts[ends.searchsorted(vertex, side="right")]
    a = float(row["hit"][index, j])
    report.update(part=part.name, projection_px=round(a, 3), shift_px=round(b - a, 3))
    report.update(owners(study._packed(), row, index))
    _, cam, photo, _, _ = next(c for c in cases if c[0] == view and c[3] == "guide")
    if photo is None:
        return dict(report, reason="Guide has no photograph.")
    if not 0 <= a < cam.size[j]:
        return dict(report, reason="Projected support is outside the photograph.")
    if abs(a - b) > 192:
        return dict(report, reason="Gap exceeds the local crop. Check registration and coverage.")
    if abs(a - b) < _MIN_GAP:
        report["reason"] = "Too little separation to distinguish two edges."
    elif not 6 <= int(fixed) < cam.size[1 - j] - 6 or min(a, b) < 3 or max(a, b) > cam.size[j] - 3:
        report["reason"] = "Too close to the image border for a two-sided comparison."
    if path is None and "reason" in report:
        return report

    image = cv.imdecode(np.fromfile(photo, np.uint8), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
    check(image is not None and image.shape[1::-1] == cam.size, "Cannot read guide at its original size")
    size = np.minimum(cam.size, [360, 240])
    centre = mark.copy()
    centre[j] = (a + b) / 2
    origin = (centre.astype(int) - size // 2).clip(0, cam.size - size)
    x, y = origin
    w, h = size
    crop = image[y:y + h, x:x + w]
    gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY)
    if j:
        gray = gray.T
    station = int(fixed) - int(origin[1 - j])
    if "reason" not in report:
        report["reason"] = _assess(report, gray, station, int(origin[j]), a, b)
    if path is not None:
        _sheet(path, report, crop, origin, gray[station], j)
    return report


def _sheet(path, r, crop, origin, profile, j):
    from PIL import Image, ImageDraw, ImageFont

    ink, muted, grid = "#f2f5fa", "#aec0d1", "#3a4b5b"
    cyan, coral, lime = "#60dffa", "#ff996e", "#cae698"
    board = Image.new("RGB", (768, 512), "#101a24")
    draw = ImageDraw.Draw(board)
    for name in ("segoeui.ttf", "DejaVuSans.ttf"):
        try:
            font = ImageFont.truetype(name, 16)
            break
        except OSError:
            continue
    else:
        font = ImageFont.load_default()

    def label(x, y, text, color=ink):
        draw.text((x, y), text, color, font=font)

    label(16, 9, f'{r["view"][:16]}   /   {r["feature"][:28]}   [{r["index"]}]')
    label(584, 9, r["state"], lime)
    label(16, 37, "Reference   /   1:1", muted)
    label(392, 37, f'Support   /   {r["part"][:30]}', muted)
    native = Image.fromarray(cv.cvtColor(crop, cv.COLOR_BGR2RGB))
    for left in (16, 392):
        board.paste(native, (left, 64))
    a, b = r["projection_px"], r["mark_px"]
    for t, color in ((a, cyan), (b, coral)):
        point = (r["station_px"], t) if j else (t, r["station_px"])
        x, y = np.floor(point).astype(int) - origin + [392, 64]
        for radius, stroke in ((6, "#101a24"), (5, color)):
            box = (x - radius, y - radius, x + radius, y + radius)
            if color == cyan:
                draw.polygon([(x - radius, y), (x, y - radius), (x + radius, y), (x, y + radius)], fill=stroke)
            else:
                draw.ellipse(box, outline=stroke, width=2)

    label(16, 315, f'Gray along +{r["axis"]}   /   {"yx"[j]} = {r["station_px"]:.2f}')
    label(336, 315, f'Projection   {a:.2f}', cyan)
    label(552, 315, f'Mark   {b:.2f}', coral)
    lo = max(int(origin[j]), int(min(a, b)) - 22)
    hi = min(int(origin[j]) + len(profile), int(max(a, b)) + 23)

    def u(t):
        return round(56 + (t - lo) * 672 / (hi - lo))

    for gray in (0, 128, 255):
        y = 424 - round(gray * 76 / 255)
        draw.line((56, y, 728, y), grid)
        label(16, y - 10, str(gray), muted)
    for t in np.linspace(lo, hi, min(7, hi - lo + 1)).round().astype(int):
        label(u(t) - draw.textlength(str(t), font=font) / 2, 426, str(t), muted)
    for t, color in ((a, cyan), (b, coral)):
        draw.line((u(t), 344, u(t), 424), color, width=2)
    draw.line([(u(k + .5), 424 - round(int(profile[k - origin[j]]) * 76 / 255))
               for k in range(lo, hi)], ink, width=2)
    for p in r["candidates"]:
        x = u(p["at_px"])
        draw.line((x, 344, x, 354), lime, width=2)
    label(16, 452, "Transitions   " + ("    ".join(str(p["at_px"]) for p in r["candidates"]) or "none"), lime)
    if "pair_px" in r:
        label(520, 452, "Nearest   %d  /  %d" % tuple(r["pair_px"]), lime)
    label(16, 479, r["reason"], muted)
    with path.open("xb") as file:
        board.save(file, format="PNG")
