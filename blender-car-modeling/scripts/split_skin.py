"""Turn an authored quad sheet into two panels. No second skin, decals or tubes."""

import numpy as np

from car_tools import grid
from panel_returns import returns, _unit, _dot
from quality import array, check, squareness


def _regular(p, q):
    # car_tools.grid stores row-major points, reversing whole faces for winding.
    columns = int(q[0].max()) - 1
    check(
        columns >= 2 and len(p) % columns == 0 and len(p) // columns >= 2,
        "Use an open row-major grid. Isolate the regular strip around the cut",
    )
    sheet = p.reshape(-1, columns, 3)
    i = np.arange(len(p)).reshape(sheet.shape[:2])[:-1, :-1].ravel()
    expected = i[:, None] + [0, 1, columns + 1, columns]
    check(
        np.array_equal(q, expected) or np.array_equal(q, expected[:, ::-1]),
        "Use a single open grid. Cut irregular topology along authored chains",
    )
    return sheet, (1 if q[0, 0] == 0 else -1)


def _resample(row, low, high, count):
    lengths = np.linalg.norm(np.diff(row, axis=0), axis=1)
    check((lengths > 1e-7).all(), "Collapsed span in the parent sheet")
    s = np.r_[0.0, lengths.cumsum()]
    f = np.linspace(low, high, count + 1)
    return np.column_stack([np.interp(f, s, v) for v in row.T])


def _sides(sheet, centers, band, spans, radius, lips):
    """Keep controls outside the cut band bit-for-bit, including shared borders."""
    i, j = band
    pieces = [[], []]
    for k, row in enumerate(sheet):
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(row, axis=0), axis=1))]
        d = np.interp(centers[k], np.arange(len(row)), s)
        for side, (dest, lip, count) in enumerate(zip(pieces, lips, spans)):
            sign = 2 * side - 1
            end = s[j if side else i]
            # Land a support control behind the start of the radius. The return
            # shares that boundary with the outer sheet; no overlapping faces.
            step = lip[k] - _point(row, centers[k])
            start = d + sign * (np.linalg.norm(step) + radius)
            check(sign * (end - start) > 1e-5, f"Widen the cut band at row {k}")
            curve = _resample(row, start, end, count)
            # Align the last support with the true perpendicular. Sampling along
            # the source row here would drag a diagonal shut line sideways.
            curve[0] = lip[k] + radius * _unit(step)
            if side:
                dest.append(np.vstack((curve[:-1], row[j:])))
            else:
                dest.append(np.vstack((row[: i + 1], curve[-2::-1])))
    return tuple(np.asarray(part) for part in pieces)


def _point(row, f):
    i = int(f)
    return row[i] + (row[i + 1] - row[i]) * (f - i)


def _verify(rows, out, sign, folded, side, count):
    p, q = grid(rows, out)
    check((q[0, 0] == 0) == (sign == 1), "Split reverses parent winding")
    corner = squareness(p, q).min()
    check(corner >= 0.3, "Pinched quad beside the gap. Move stations or widen the band")
    # The walls turn away from out. Check the skin separately.
    visible = rows[:, folded : folded + count + 2] if side else rows[:, -folded - count - 2 : -folded]
    a = visible[:-1, 1:] - visible[:-1, :-1]
    b = visible[1:, :-1] - visible[:-1, :-1]
    check(
        (np.cross(a, b) @ out * sign > 1e-8).all(),
        "Outer sheet reverses. Split at the surface turn or use more even rows",
    )
    return float(corner)


def split_sheet(sheet, at, out, *, band, spans, owners, gap_mm, radius_mm, depth_mm, min_clear_mm, segments=3):
    """Cut one open panel from first to last row. at contains fractional column indices.

    gap_mm is nominal clearance between straight walls. Both results include
    their skin and their return. They replace the entire original sheet.
    """
    check(np.asarray(sheet).dtype.kind in "iuf", "Use real XYZ coordinates in mm")
    sheet = np.asarray(sheet, float)
    out = _unit(array(out, (3,), "out"))
    _, base = grid(sheet, out)
    n, m = sheet.shape[:2]
    check(n <= 4096 and m <= 4096, "Cut a local patch")
    at = array(at, (n,), "at")
    for name, pair in (("band", band), ("spans", spans)):
        check(
            isinstance(pair, (tuple, list)) and len(pair) == 2 and all(type(i) is int for i in pair),
            f"Use two integers for {name}",
        )
    a, b = band
    check(
        0 <= a < b < m and (at > a).all() and (at < b).all(), "Every cut station must lie strictly within the band"
    )
    check(
        min(spans) >= 1 and max(spans) <= 4096 and n * (m + sum(spans) + 72) <= 1_000_000,
        "Choose positive, local span counts",
    )
    check(
        all(
            type(v) in (float, int) and np.isfinite(v) and v > 0
            for v in (gap_mm, radius_mm, depth_mm, min_clear_mm)
        ),
        "Use positive finite mm",
    )
    check(gap_mm >= min_clear_mm, "Nominal gap below minimum clearance")
    sign = 1 if base[0, 0] == 0 else -1
    center = np.array([_point(row, x) for row, x in zip(sheet, at)])
    step = _unit(np.diff(center, axis=0))
    tangent = np.vstack((step[0], _unit(step[:-1] + step[1:]), step[-1]))
    idx = at.astype(int)
    driver = _unit(sheet[np.arange(n), idx + 1] - sheet[np.arange(n), idx])
    skew = np.abs(_dot(driver, tangent))
    check((1 - skew**2 > 0.3**2).all(), "Align rows across the gap before cutting")
    normal = _unit(np.cross(driver, tangent)) * sign
    across = _unit(np.cross(tangent, normal)) * sign
    reach = (gap_mm * 0.5 + radius_mm) * across
    lips = center - reach, center + reach
    # The panel_returns contract expects along x (second - first) to point out.
    reverse = sign > 0
    pair = lips[::-1] if reverse else lips
    aa, bb, report = returns(
        *pair,
        out,
        owners=owners,
        radius_mm=radius_mm,
        depth_mm=depth_mm,
        segments=segments,
        min_clear_mm=min_clear_mm,
    )
    if reverse:
        aa, bb = bb, aa
        report["out"].reverse()
    left, right = _sides(sheet, at, band, spans, radius_mm, lips)
    results = (
        np.concatenate((left, aa.transpose(1, 0, 2)), axis=1),
        np.concatenate((bb[::-1].transpose(1, 0, 2), right), axis=1),
    )
    report["skin_min_corner"] = min(
        _verify(net, out, sign, segments + 1, j, spans[j]) for j, net in enumerate(results)
    )
    report.update(points_mm=center.tolist(), outside=normal.tolist(), nominal_mm=gap_mm, orientation=-sign)
    return results[0], results[1], report


def partition(study, name, at, out, *, names, owners, **options):
    check(
        isinstance(names, (tuple, list))
        and len(names) == 2
        and all(isinstance(x, str) and x.strip() for x in names)
        and names[0] != names[1],
        "Name two different replacements",
    )
    specs = study.patches()
    check(name in specs, "Name an existing original panel")
    sheet, sign = _regular(*study.net(name))
    first, second, note = split_sheet(sheet, at, out, owners=owners, **options)
    check((grid(sheet, out)[1][0, 0] == 0) == (sign == 1), "Out must agree with the original skin")
    result = study.with_nets({}, remove=[name])
    for side, label in enumerate(names):
        result.grid((first, second)[side], out, label, **dict(specs[name], owner=owners[side]))
    note["panels"] = list(names)
    note["shift_mm"] = float(study._shift)
    return result, note
