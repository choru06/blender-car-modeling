"""Local optical assistance for independently identified physical gaps.
Probe a measured 3D flank frame. Never infer a crease, silhouette or section radius from brightness.
"""

import cv2 as cv
import numpy as np
from quality import read, file_id, check, projection, project
from photo_data import load_image, lens_correction
from photo_preflight import part_error
from corner_profile import frame, infer, coordinates
from seam_pixels import troughs


def registered(spec, root, proof):
    case_path = (root / spec["case"]).resolve(strict=True)
    case = read(case_path)
    data = read(proof)
    check(
        file_id(case_path) == data.get("project_sha256"), "Use the same camera case as the registration"
    )
    poses = data.get("pose", {}).get("cameras", {})
    check(
        poses and data.get("status") == "PASS", "Use accepted camera registration with independent checks"
    )
    cache = {}

    def resolve(name, record):
        raw = case["photos"][name]
        why = part_error(record, raw, case.get("target_parts", {}))
        check(not why, why)
        check(
            not raw.get("mirrored")
            and raw.get("decision") != "exclude"
            and not raw.get("calibration_only"),
            "Use only visible, unmirrored, physical observations",
        )
        if name not in cache:
            file = case_path.parent / raw["image"]
            digest = file_id(file)
            check(data.get("source_hashes", {}).get(name) == digest, "Stale image " + name)
            im, w, h = load_image(raw, case_path.parent)
            corrected, _ = lens_correction(raw, im, w, h)
            cam = poses[name]
            check([cam["width"], cam["height"]] == [w, h], "Camera and image dimensions differ")
            cache[name] = dict(
                P=projection(cam),
                gray=cv.cvtColor(corrected, cv.COLOR_BGR2GRAY),
                digest=digest,
                exposure=raw.get("exposure_id") or digest,
            )
        return cache[name]

    return resolve


def scan(f, x, P, gray, noise):
    """Gather one unambiguous dark gap per transverse line in the local plane."""
    base = coordinates(f, x, 0.0, "angular")
    v = f["y_axis"]
    p = project(P, base * 0.001)
    z = base * 0.001 @ P[2, :3] + P[2, 3]
    j = ((P[:2, :3] @ v) - p * (P[2, :3] @ v)[None]) / z[:, None] * 0.001
    gain = np.linalg.norm(j, axis=1)
    check(min(gain) > 0.02, "This view has insufficient transverse resolution")
    direction = j / gain[:, None]
    order = np.gradient(p, axis=0)
    sine = abs(direction[:, 0] * order[:, 1] - direction[:, 1] * order[:, 0]) / np.maximum(
        1e-9, np.linalg.norm(order, axis=1)
    )
    check(np.percentile(sine, 20) > 0.25, "The two sides overlap in this view")
    # Search the whole space from the virtual sharp intersection to the widest supported bevel.
    upper = coordinates(f, x, f["max_half_width_mm"], "chamfer")
    projected = np.linalg.norm(project(P, upper * 0.001) - p, axis=1)
    check(
        max(projected) > 4 * noise and max(projected) < 240,
        "Use a resolved local crop at the original calibration",
    )
    radius = int(np.ceil(max(projected) * 2 + 14))
    d = 0.5 * np.arange(-radius, radius + 1)
    xy = p[:, None, :] - 0.5 + direction[:, None, :] * d[None, :, None]
    lum = cv.remap(gray, xy.astype("f"), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    peaks = troughs(lum)
    bright = troughs(255.0 - lum)
    samples = {}
    ambiguous = high = 0
    for i, options in enumerate(peaks):
        valid = (d > -5) & (d < projected[i] + 5)
        if not np.all((xy[i, valid] > 2) & (xy[i, valid] < np.array(gray.shape[::-1]) - 3)):
            continue
        options = [a for a in options if -2 * noise <= a[0] <= projected[i] + 2 * noise and a[1] > 0.24]
        if len(options) != 1:
            ambiguous += int(len(options) > 1)
            high += int(not options and bool(bright[i]))
            continue
        px = options[0][0]
        # Invert the one-dimensional projective map exactly.
        den = gain[i] - px * (P[2, :3] @ v) * 0.001 / z[i]
        if den <= 0:
            continue
        xyz = base[i] + px / den * v
        samples[i] = dict(
            xyz_mm=xyz, uncertainty_mm=noise * gain[i] / den**2, at_px=p[i] + px * direction[i]
        )
    return samples, dict(
        supported=len(samples), ambiguous=ambiguous, bright_only=high, median_px_per_mm=np.median(gain)
    )


def probe(row, resolve):
    check(
        row["kind"] == "path" and row.get("basis") == "shut" and row.get("physical_gap") is True,
        "Scan only a confirmed physical panel gap. Use measured 3D samples for a body section or assembly edge.",
    )
    check("through_mm" not in row, "Keep measured profiles and photographic proposals separate")
    fit, hold = row["fit"], row["hold"]
    check(
        isinstance(fit, list)
        and isinstance(hold, list)
        and len(fit) >= 2
        and len(hold) >= 1
        and len(set(fit + hold)) == len(fit + hold),
        "List two or more visible fitting shots and a separate visible reserved shot",
    )
    noise = float(row.get("sigma_px", 0.9))
    check(0.4 <= noise <= 4, "Record image uncertainty between 0.4 and 4 pixels")
    f = frame(row)
    x = np.linspace(-0.96, 0.96, 25) * f["max_half_width_mm"]
    center = f["vertex_mm"] * 0.001
    entries = {k: resolve(k, row) for k in fit + hold}
    for tag in ("digest", "exposure"):
        check(len({r[tag] for r in entries.values()}) == len(entries), "Repeated camera exposure")
    seen = {}
    logs = {}
    rays = {}

    def get(k):
        P = entries[k]["P"]
        eye = -np.linalg.solve(P[:, :3], P[:, 3])
        rays[k] = (eye - center) / np.linalg.norm(eye - center)
        seen[k], logs[k] = scan(f, x, P, entries[k]["gray"], noise)

    for k in fit:
        get(k)

    def separated(names):
        return any(
            abs(rays[a] @ rays[b]) < np.cos(np.deg2rad(10))
            for i, a in enumerate(names)
            for b in names[:i]
        )

    check(separated(fit), "Use more separated camera angles")
    through = []
    sigma = [float(row["sigma_mm"])]
    rejected = 0
    for i in range(len(x)):
        names = [k for k in fit if i in seen[k]]
        if not separated(names):
            continue
        readings = [seen[k][i] for k in names]
        xyz = np.array([r["xyz_mm"] for r in readings])
        mid = np.median(xyz, axis=0)
        spread = np.max(np.linalg.norm(xyz - mid, axis=1))
        uncertainty = max(r["uncertainty_mm"] for r in readings)
        if spread > 2.5 * uncertainty:
            rejected += 1
            continue
        through.append(mid)
        sigma.append(max(uncertainty, spread))
    info = dict(views=logs, matched=len(through), disputed=rejected, source="photographic proposal")
    if len(through) < 9 or rejected > 5:
        return dict(
            classification="unresolved",
            reason="No stable physical gap through the corner. Check lighting, bank identification and pose.",
            optical=info,
        )
    proposal = infer(dict(row, through_mm=through, sigma_mm=max(sigma)))
    proposal["optical"] = info
    info["through_mm"] = through
    if proposal["classification"] == "unresolved":
        return proposal
    # Reserved images enter after model selection. They can veto only.
    expected = coordinates(f, x, proposal.get("width_mm", 0.0) * 0.5, proposal["classification"])
    for k in hold:
        get(k)
        p = project(entries[k]["P"], expected * 0.001)
        active = [
            i
            for i in seen[k]
            if abs(x[i])
            <= max(proposal.get("width_mm", proposal["resolve_width_mm"]) * 0.6, 0.18 * max(x))
        ]
        err = [np.linalg.norm(p[i] - seen[k][i]["at_px"]) for i in active]
        logs[k]["held_peak_px"] = max(err, default=None)
        if (
            len(err) < 4
            or not any(x[i] < 0 for i in active)
            or not any(x[i] > 0 for i in active)
            or max(err) > 3 * noise
            or np.median(err) > 1.5 * noise
            or not all(separated([k, i]) for i in fit)
        ):
            return dict(
                classification="unresolved",
                reason="A reserved view could not independently confirm this profile.",
                optical=info,
            )
    return proposal
