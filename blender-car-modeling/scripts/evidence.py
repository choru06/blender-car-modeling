"""Local photometric checks on projected 3D paths. These can veto, never invent geometry."""

import cv2 as cv
import numpy as np

from quality import check, flag, project, intersect
from photo_data import base, flip
from curve_math import closest

CONDITIONS = ("paint", "place", "weather", "time", "lighting")


def conditions(meta):
    """Group diversity for reporting only. Different paints need not have the same brightness."""
    fields = meta.get("conditions", {})
    return {k: fields.get(k, "unknown") for k in CONDITIONS}


def hidden(rail, photo):
    if photo.get("calibration_only"):
        return "calibration only"
    if rail["id"] in photo.get("exclude_rails", {}):
        return photo["exclude_rails"][rail["id"]]
    part = rail.get("part")
    expected = rail.get("part_version")
    actual = photo.get("parts", {}).get(part)
    if part and expected and expected != actual:
        return "different or unverified part version"
    return None


def capture_bands(image, xy):
    # Work within one photo. Never compare RGB values at two poses.
    # Retain shadow detail without turning a flat black patch into a seam.
    data = cv.remap(image, xy[:, :, 0].astype("f"), xy[:, :, 1].astype("f"), cv.INTER_LINEAR)
    if data.ndim == 2:
        data = np.repeat(data[:, :, None], 3, axis=2)
    luma = data @ np.array([0.114, 0.587, 0.299])
    smooth = cv.GaussianBlur(luma.astype("float32"), (5, 1), 0.85)
    grad = np.gradient(smooth, axis=1) * 2
    # Local noise from orthogonal high-frequency residuals on both shoulders.
    residual = np.concatenate([(luma - smooth)[:, :8], (luma - smooth)[:, -8:]], axis=1)
    noise = 1.4826 * np.median(abs(residual - np.median(residual, axis=1)[:, None]), axis=1)
    # Saturation of a red channel alone is normal on red paint.
    flat = ((data.max(2) < 5) | (data.min(2) > 250)).mean(1) > 0.72
    return smooth, grad, noise, flat


def band_evidence(image, pixels, kind="parting", radius=3.0):
    """Find the nearest paired contrast transition, with reliability and ambiguity."""
    delta = np.diff(pixels, axis=0)
    t = np.r_[0.0, np.cumsum(np.linalg.norm(delta, axis=1))]
    n = int(np.clip(t[-1] / 3, 12, 720))
    ts = np.linspace(0.035, 0.965, n) * t[-1]
    p = np.column_stack([np.interp(ts, t, v) for v in pixels.T])
    direction = np.gradient(p, axis=0)
    norm = np.linalg.norm(direction, axis=1)
    normal = direction[:, ::-1] * [-1, 1] / np.maximum(1.0e-6, norm[:, None])
    dx = np.arange(-12, 12.1, 0.5)
    xy = p[:, None, :] + normal[:, None, :] * dx[None, :, None]
    valid = ((xy >= [1, 1]) & (xy < [image.shape[1] - 1, image.shape[0] - 1])).all((1, 2)) & (norm > 0.25)
    data, deriv, noise, flat = capture_bands(image, xy)
    offset = np.full(n, np.nan)
    widths = np.full(n, np.nan)
    competing = 0
    for j in np.flatnonzero(valid & ~flat):
        row = data[j]
        # Account for camera exposure, paint brightness and local texture noise.
        threshold = max(5.0, 4.0 * noise[j], 0.055 * np.percentile(row, 80))
        if kind == "parting":
            valley = (
                np.where((row[1:-1] <= row[:-2]) & (row[1:-1] < row[2:]) & (abs(dx[1:-1]) <= 7))[0] + 1
            )
            choices = []
            for m in valley:
                i = max(0, m - 12)
                k = min(len(row), m + 13)
                prominence = min(row[i:m].max(), row[m + 1 : k].max()) - row[m]
                if prominence < threshold:
                    continue
                left = i + deriv[j, i:m].argmin()
                right = m + 1 + deriv[j, m + 1 : k].argmax()
                if deriv[j, left] > -0.33 * threshold or deriv[j, right] < 0.33 * threshold:
                    continue
                center = 0.5 * (dx[left] + dx[right])
                if abs(center - dx[m]) > 1.75:
                    continue
                choices.append((abs(center), center, dx[right] - dx[left]))
            if choices:
                _, offset[j], widths[j] = min(choices)
                if any(abs(e[1] - offset[j]) > 2 for e in choices):
                    competing += 1
        else:
            k = int(abs(deriv[j]).argmax())
            if abs(deriv[j, k]) >= threshold * 0.55:
                offset[j] = dx[k]
    good = np.isfinite(offset) & valid & (abs(offset) <= radius)
    finite = widths[good & np.isfinite(widths)]
    longest = run = 0
    start = 0
    for i, ok in enumerate(good):
        run = 0 if ok else run + 1
        if run > longest:
            longest = run
            start = i + 1 - run
    return dict(
        length_px=float(t[-1]),
        sample_count=n,
        inside_fraction=float(valid.mean()),
        clipped_fraction=float(flat.mean()),
        matched_fraction=float(good.mean()),
        longest_miss_fraction=longest / n,
        miss_segment=[start / n, (start + longest) / n],
        median_offset_px=float(np.median(offset[good])) if np.any(good) else None,
        median_width_px=float(np.median(finite)) if finite.size else None,
        width_p90_over_p10=float(np.percentile(finite, 90) / max(0.1, np.percentile(finite, 10)))
        if len(finite) > 5
        else None,
        ambiguous_fraction=competing / n,
    )


def edge_field(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    sm = cv.GaussianBlur(gray, (3, 3), 0.75)
    # Keep both absolute gradients and low-contrast shadow transitions.
    mag = cv.magnitude(cv.Sobel(sm, cv.CV_32F, 1, 0), cv.Sobel(sm, cv.CV_32F, 0, 1))
    mask = mag > np.maximum(14.0, sm.astype("f") * 0.19)
    return cv.distanceTransform((~mask).astype("uint8"), cv.DIST_L2, 5)


def station_support(rail, path, matrices, records, fields, cfg, issues):
    """Require independent support at both ends and through common missing stretches."""
    q = np.linspace(0.0, 1.0, 81)
    t = np.linspace(0.0, 1.0, len(path))
    samples = np.column_stack([np.interp(q, t, a) for a in path.T])
    radius = min(cfg["check_px"], 4.5)
    detail = {}
    for sign in [1, -1] if rail.get("mirror") else [1]:
        visible = np.zeros(len(q), int)
        supported = np.zeros(len(q), int)
        for oid, rec in records.items():
            if flip(oid) != sign:
                continue
            lo, hi = rec["interval"]
            uv = project(matrices[oid], samples)
            d = cv.remap(
                fields[base(oid)],
                uv.astype("f").reshape(-1, 1, 2),
                None,
                cv.INTER_LINEAR,
                borderMode=cv.BORDER_CONSTANT,
                borderValue=1000,
            ).ravel()
            present = (q >= lo) & (q <= hi)
            visible += present
            supported += present & (d <= radius)
            rec["endpoint_distance_px"] = [float(d[i]) if present[i] else None for i in [0, -1]]
        detail[str(sign)] = dict(visible=visible.tolist(), supported=supported.tolist())
        if not rail.get("closed"):
            for i, which in [(0, "start"), (-1, "end")]:
                if supported[i] < 2:
                    flag(
                        issues,
                        "ENDPOINT_UNSUPPORTED",
                        rail["id"] + ":" + which,
                        "Check the last real junction in separate views. A consistent extrapolation is still unsupported.",
                        "FAIL" if visible[i] >= 2 and not supported[i] else "REVIEW",
                        xyz_m=samples[i] * [1, sign, 1],
                        side=sign,
                        visible=int(visible[i]),
                        supported=int(supported[i]),
                    )
        # At least two visible images must contradict a span to call it missing.
        missing = (visible >= 2) & (supported == 0)
        transitions = np.flatnonzero(np.diff(np.r_[False, missing, False].astype(int))).reshape(-1, 2)
        for a, b in transitions:
            if b - a < 4:
                continue
            flag(
                issues,
                "CONSENSUS_GAP",
                rail["id"],
                "All available cameras lack an edge here. Shorten the rail or mark the hidden span.",
                "REVIEW",
                interval=[q[a], q[b - 1]],
                side=sign,
                xyz_m=samples[(a + b) // 2] * [1, sign, 1],
            )
    return detail


def inspect_images(rail, path, images, matrices, coverage, cfg, issues, photos, fields):
    name = rail["id"]
    records = {}
    excluded = {}
    if rail["kind"] == "candidate":
        return records
    ranges = rail.get("visible", {})
    full = sorted(ranges or coverage)
    good = set()
    concerns = []
    for oid in full:
        k = base(oid)
        check(oid in matrices, "No camera " + oid)
        reason = hidden(rail, photos[k])
        if reason or k not in images:
            excluded[oid] = reason or "missing pixels"
            continue
        start, end = ranges.get(oid, [0, 1])
        check(0 <= start < end <= 1, "Visible intervals are normalized curve parameters")
        p = path[int(start * (len(path) - 1)) : int(end * (len(path) - 1)) + 1]
        check(len(p) >= 3, "Visible interval is too short")
        xy = project(matrices[oid], p)
        rec = band_evidence(images[k], xy, rail["kind"], radius=min(5.0, cfg["check_px"]))
        rec["conditions"] = conditions(photos[k])
        rec["interval"] = [start, end]
        records[oid] = rec
        if rec["inside_fraction"] < 0.8 or rec["length_px"] < 24 or rec["clipped_fraction"] > 0.30:
            rec["status"] = "underexposed_or_hidden"
        elif rec["matched_fraction"] < cfg["min_edge_fraction"] or rec["longest_miss_fraction"] > 0.30:
            rec["status"] = "weak"
        elif rec["ambiguous_fraction"] > 0.22 or (rec["width_p90_over_p10"] or 0) > 2.8:
            rec["status"] = "ambiguous"
        else:
            rec["status"] = "supported"
            good.add(oid)
        if oid not in good:
            concerns.append(oid)
    if len(set(map(base, good))) < 2:
        flag(
            issues,
            "LIMITED_PHOTO_SUPPORT",
            name,
            "Provide independent images with resolved detail. Do not substitute a reflection.",
            "REVIEW",
            weak=concerns,
            excluded=excluded,
        )
    diversity = {
        k: sorted({records[oid]["conditions"][k] for oid in good} - {"unknown"}) for k in CONDITIONS
    }
    if rail["kind"] == "parting":
        for side in [1, -1] if rail.get("mirror") else [1]:
            # Redundant observations can cover a glint or a local occlusion in another view.
            supporting = [oid for oid in good if flip(oid) == side]
            spans = sorted(ranges.get(oid, [0, 1]) for oid in supporting)
            covered = 0.0
            last = 0.0
            for a, b in spans:
                covered += max(0, b - max(a, last))
                last = max(last, b)
            if covered < 0.8 or len(supporting) < 2:
                flag(
                    issues,
                    "SEAM_HIDDEN",
                    name,
                    "Measure a visible span from another side or lighting condition.",
                    "REVIEW",
                    side=side,
                    coverage=covered,
                    supported=supporting,
                    weak=concerns,
                )
        if not any(len(v) > 1 for k, v in diversity.items() if k != "paint") and not rail.get("lips"):
            flag(
                issues,
                "LIGHTING_UNCONFIRMED",
                name,
                "Look for paired lips or matching positions in different light.",
                "REVIEW",
            )
    stations = station_support(rail, path, matrices, records, fields, cfg, issues)
    return dict(
        views=records,
        excluded=excluded,
        diversity=diversity,
        weak_or_ambiguous=concerns,
        stations=stations,
    )


def inspect_lips(r, path, matrices, photos, cfg, issues):
    out = []
    pairs = r.get("lips", [])
    if not pairs:
        return out
    widths = []
    target = r["gap_range_mm"]
    check(0 < target[0] < target[1], "Supply a credible gap interval for this part")
    for i, pair in enumerate(pairs):
        tag = f"{r['id']} lips {i}"
        ends = []
        sigma = []
        for edge in ("a", "b"):
            obs = pair[edge]
            check(
                all(not hidden(r, photos[base(oid)]) for oid in obs),
                "Excluded view used for lip " + tag,
            )
            if len(set(map(base, obs))) < 2:
                flag(
                    issues,
                    "LIP_NO_DEPTH",
                    tag,
                    "Match both physical lips from separate cameras.",
                    "REVIEW",
                )
                break
            a, s = intersect(matrices, obs, cfg["noise_px"])
            if max(s["errors_px"].values()) > cfg["worst_px"]:
                flag(
                    issues,
                    "LIP_RAY_MISS",
                    tag,
                    "Check lip ordering and correct the observation.",
                    edge=edge,
                    errors=s["errors_px"],
                )
            ends.append(a)
            sigma.append(s["sigma_mm"])
        if len(ends) != 2:
            continue
        center = np.mean(ends, axis=0)
        distance, foot, t = closest(path, [center])
        width = np.linalg.norm(ends[1] - ends[0]) * 1000
        idx = min(len(path) - 2, int(t[0] * (len(path) - 1)))
        direction = path[idx + 1] - path[idx]
        skew = abs((ends[1] - ends[0]) @ direction) / max(
            1.0e-12, np.linalg.norm(direction) * width / 1000
        )
        uncertainty = np.linalg.norm(sigma)
        rec = dict(
            width_mm=width,
            center_mm=distance[0] * 1000,
            t=t[0],
            skew_cos=skew,
            sigma_mm=uncertainty,
        )
        out.append(rec)
        if uncertainty > (target[1] - target[0]) * 0.5:
            flag(
                issues,
                "GAP_UNRESOLVED",
                tag,
                "Use a calibrated close-up. Do not report apparent pixel width as a measured gap.",
                "REVIEW",
                values=rec,
            )
        elif (
            not target[0] <= width <= target[1] or skew > 0.40 or distance[0] * 1000 > cfg["max_probe_mm"]
        ):
            flag(
                issues,
                "GAP_OR_CENTER",
                tag,
                "Check both edge points and the seam centerline.",
                values=rec,
                xyz_m=center,
            )
        else:
            widths.append(width)
    if len(widths) >= 2 and np.ptp(widths) > r.get("gap_variation_mm", target[1] - target[0]):
        flag(
            issues,
            "GAP_VARIATION",
            r["id"],
            "Inspect gap drift between measured stations.",
            spread_mm=np.ptp(widths),
        )
    return out
