"""Sample registered orthographic sections into 3D. No planar curve or source depth access."""

from pathlib import Path
import numpy as np
import cv2 as cv

from quality import (
    array,
    check,
    file_id,
    flag,
    read,
    result,
    summary,
    valid_name,
    write,
    intersect,
    project,
)


def load_plates(root, cfg):
    path = root / cfg["registration"]
    check(path.suffix.lower() == ".json", "A registered projection manifest is required")
    reg = read(path)
    check(
        reg.get("registration_status", "PASS") == "PASS",
        "Resolve the orthographic calibration before measuring the drawings",
    )
    origin = array(cfg.get("datum_mm", [0, 0, 0]), (3,), "datum_mm") / 1000
    check(not np.any(origin) or cfg.get("datum_source"), "Explain the independent datum")
    sources = {"registration": file_id(path)}
    images, projections = {}, {}
    for key, filename in cfg["images"].items():
        valid_name(key)
        path = root / filename
        check(path.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"), "Image required")
        im = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_GRAYSCALE | cv.IMREAD_IGNORE_ORIENTATION)
        check(im is not None, "Unreadable drawing " + key)
        if key in reg.get("plates", {}):
            slot = reg["plates"][key]
            check(
                slot["size"] == list(im.shape[::-1]) and file_id(path) == slot["sha256"],
                "Stale, flipped or resized plate " + key,
            )
        raw = array(reg["views"][key], (3, 4), key)
        check(np.allclose(raw[2], [0, 0, 0, 1]), "Perspective photos require the camera workflow")
        gram = raw[:2, :3] @ raw[:2, :3].T
        check(
            gram[0, 0] > 0 and np.allclose(gram / gram[0, 0], np.eye(2), atol=1e-5),
            "Anisotropic drawing scale or oblique axes",
        )
        if "frame_m" in reg and "ppm" in reg:
            lengths = np.abs(raw[:2, :3]) @ reg["frame_m"]
            check(
                np.allclose(lengths, im.shape[::-1], atol=0.51)
                and np.isclose(gram[0, 0], reg["ppm"] ** 2),
                "Drawing size disagrees with frame " + key,
            )
        raw[:, 3] += raw[:, :3] @ origin
        sources[key] = file_id(path)
        images[key], projections[key] = im, raw
    return projections, images, sources, reg, origin


def external_ink(im, background=250):
    # Only for an isolated filled engineering plate with a clear outer margin.
    # Internal holes cannot touch the white region connected to the border.
    air = (im >= background).astype(np.uint8)
    check(
        air[0].all() and air[-1].all() and air[:, 0].all() and air[:, -1].all(),
        "Unclipped white margin required",
    )
    cv.floodFill(air, None, (0, 0), 2, flags=4)
    outer = (air == 2).astype(np.uint8)
    adjacent = cv.dilate(outer, np.ones((3, 3), np.uint8))
    return np.where(outer, 255, np.where(adjacent, im, 238)).astype(np.uint8)


def read_crossing(im, P, axis, station, settings):
    # Each query is a physical section plane. One isolated edge is required on
    # the corresponding epipolar line in every chosen view.
    col = P[:2, axis]
    k = int(np.argmax(abs(col)))
    check(
        abs(col[k]) > 1
        and abs(col[1 - k]) < 1.0e-7
        and np.max(np.abs(np.delete(P[k, :3], axis))) < 1.0e-7,
        "Station axis not isolated in this plate",
    )
    px = col[k] * station / 1000 + P[k, 3]
    fixed = int(round(px))
    if not 0 <= fixed < im.shape[1 - k]:
        raise LookupError("Station outside the registered image")
    line = im[:, fixed] if k == 0 else im[fixed, :]
    lo, hi = map(int, settings["window"])
    check(0 <= lo < hi <= len(line), "Pixel range exceeds plate")
    hits = np.flatnonzero(line[lo:hi] <= int(settings.get("threshold", 35))) + lo
    if not len(hits):
        raise LookupError("Missing edge in measurement window")
    if np.any(np.diff(hits) > 1) or len(hits) > int(settings.get("max_width", 5)):
        raise LookupError("Multiple edges or an unresolved band")
    if hits[0] == lo or hits[-1] == hi - 1:
        raise LookupError("Edge clipped by measurement window")
    method = settings.get("pick", "center")
    check(method in ("center", "border"), "Pick center of a physical stroke or an isolated part border")
    cross = float(np.mean(hits))
    if method == "border":
        # In occupancy plates the outline pigment sits inside the component.
        # The physical boundary is halfway to the first empty pixel.
        empty = settings.get("background", 250)
        lower = line[hits[0] - 1] >= empty
        upper = line[hits[-1] + 1] >= empty
        if lower == upper:
            raise LookupError("Not an isolated occupied-to-empty transition")
        cross = float(hits[0] - 0.5 if lower else hits[-1] + 0.5)
    uv = [0.0, 0.0]
    uv[k], uv[1 - k] = fixed, cross
    return uv


def holdout(im, P, points, setting):
    # Containment is only a veto. A curved surface silhouette moves with view.
    mask = im <= setting.get("ink", 245)
    check(mask.any() and not mask.all(), "Holdout needs an isolated component and empty background")
    dist = cv.distanceTransform((~mask).astype("uint8"), cv.DIST_L2, cv.DIST_MASK_PRECISE)
    uv = np.rint(project(P, points)).astype(int)
    ok = (uv >= 0).all(1) & (uv < np.array(im.shape[::-1])).all(1)
    if not ok.all():
        return None
    return summary(dist[uv[:, 1], uv[:, 0]])


def shared_direction(spec, joint, issues):
    """Estimate the shared physical direction locally. Only fit marks enter here."""
    from quality import angle

    check(joint.get("type") == "tangent", "A corner cannot be silently smoothed")

    def local(key):
        name, end = key.rsplit(":", 1)
        check(end in ("start", "end"), "Invalid rail endpoint")
        found = [r for r in spec["rails"] if r["id"] == name]
        check(len(found) == 1, "Need both measured spans for a tangent joint")
        rail = found[0]
        check(end not in rail.get("directions", {}), "Duplicate endpoint direction")
        p = np.array([q["xyz"] for q in rail["marks"]])
        p = p if end == "start" else p[::-1]
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        check(np.all(np.diff(t) > 0), "Merged samples at this resolution")
        length = joint.get("span_mm", 35) * 0.001
        check(0.002 <= length <= 0.3, "Set a physical joint neighborhood")
        n = max(3, int(np.searchsorted(t, length, side="right")))
        return rail, end, p[:n], t[:n]

    a, first, pa, ta = local(joint["a"])
    b, second, pb, tb = local(joint["b"])
    check(a is not b, "Use separate adjacent spans")
    if np.linalg.norm(pa[0] - pb[0]) > 1.0e-6:
        flag(issues, "NO_SHARED_STATION", joint["a"], "Measure the same physical endpoint on both spans.")
        return
    t = np.r_[-ta[1:], tb[1:]]
    samples = np.vstack((pa[1:], pb[1:])) - pa[0]

    def tangent(t, samples):
        t = t / np.max(np.abs(t))
        v = np.linalg.lstsq(np.column_stack([t, t * t]), samples, rcond=None)[0][0]
        check(np.linalg.norm(v) > 1.0e-7, "Unresolved common direction")
        return v / np.linalg.norm(v)

    dir1 = tangent(-ta[1:], pa[1:] - pa[0])
    dir2 = tangent(tb[1:], pb[1:] - pb[0])
    mismatch = angle(dir1, dir2)
    d = tangent(t, samples)
    if mismatch > joint.get("estimate_deg", 15):
        flag(
            issues,
            "AMBIGUOUS_TANGENT",
            joint["a"],
            "Confirm a smooth physical join before tying directions.",
            "REVIEW",
            angle_deg=mismatch,
            xyz_m=pa[0],
        )
        return
    a.setdefault("directions", {})[first] = d if first == "end" else -d
    b.setdefault("directions", {})[second] = d if second == "start" else -d
    return dict(
        a=joint["a"],
        b=joint["b"],
        before_deg=mismatch,
        unit=d,
        measured_span_mm=[ta[-1] * 1000, tb[-1] * 1000],
    )


def reconstruct(cfg, root):
    P, images, sources, reg, origin = load_plates(root, cfg)
    filtered = {}

    def get_plate(key, setting):
        if not setting.get("exterior_only", False):
            return images[key]
        check(
            setting.get("pick") == "border" and setting.get("threshold", 35) < 238,
            "exterior_only requires a filled border measurement",
        )
        token = (key, setting.get("background", 250))
        if token not in filtered:
            filtered[token] = external_ink(images[key], token[1])
        return filtered[token]

    check(cfg.get("source") and cfg.get("rails"), "Identify the source and real part edges")
    issues = []
    limits = cfg["limits"]
    check(
        all(
            0 < limits[k] < 100
            for k in ["noise_px", "max_px", "tol_mm", "max_probe_mm", "sigma_mm", "mirror_mm"]
        ),
        "Invalid error budgets",
    )
    spec = dict(
        views=P,
        rails=[],
        synthetic=bool(cfg.get("synthetic")),
        tol_mm=limits["tol_mm"],
        max_px=limits["max_px"],
        limits=dict(max_probe_mm=limits["max_probe_mm"]),
        joints=cfg.get("joints", []),
        source_hashes=sources,
        datum=dict(
            plate_offset_mm=origin * 1000,
            offset_mm=origin * 1000 + 1000 * array(reg.get("origin_m", [0, 0, 0]), (3,), "origin"),
            source=cfg.get("datum_source", "Registration origin"),
            front=reg.get("front", "-x"),
        ),
    )
    report = dict(
        issues=issues,
        rails={},
        source=cfg["source"],
        source_hashes=sources,
        stage="orthographic",
        datum=spec["datum"],
    )
    for item in cfg["rails"]:
        name = valid_name(item["id"])
        check(name not in report["rails"], "Duplicate guide")
        check(
            item["kind"] in ("glass", "lamp", "parting", "panel", "section")
            and item.get("boundary_evidence"),
            "Identify a physical part edge. Do not match silhouettes, highlights or wheels.",
        )
        axis = "xyz".index(item["axis"])
        mirrored = bool(item.get("mirror", False))
        paired = item.get("fit_both", False)
        check(
            not paired or mirrored and item.get("symmetry_basis"),
            "A bilateral fit needs mirror and independently supported symmetry",
        )
        check(
            not mirrored or axis == 1 or item.get("mirror_views"),
            "Longitudinal and vertical stations need separate mirror_views for the far edge.",
        )
        fit = array(item["stations_mm"], (None,), name)
        probes = array(item["checks_mm"], (None,), name)
        check(
            len(fit) >= 3 and (np.all(np.diff(fit) > 0) or np.all(np.diff(fit) < 0)),
            "Use monotone station order",
        )
        check(
            not mirrored or axis != 1 or np.all(fit < 0) or np.all(fit > 0),
            "Paired stations must stay on one physical side",
        )
        ordered = np.sort(fit)
        check(
            len(np.unique(probes)) == len(probes)
            and np.all((probes > min(fit)) & (probes < max(fit)))
            and not np.intersect1d(probes, fit).size
            and all(np.any((probes > a) & (probes < b)) for a, b in zip(ordered, ordered[1:])),
            "Use at least one independent intervening station per interval",
        )
        windows = item["views"]
        other = item.get("mirror_views", windows)
        reserved = item.get("holdout", {})
        check(
            len(windows) >= 2
            and (not mirrored or len(other) >= 2)
            and not set(reserved).intersection(set(windows) | set(other))
            and (not item.get("mirror_views") or mirrored),
            "Separate fitting and held-out drawings",
        )
        check((set(windows) | set(other) | set(reserved)) <= set(images), "Missing registered plate")
        if reserved:
            fit_directions = [P[k][:2, :3] for k in set(windows) | set(other)]

            def direction(p):
                n = np.cross(p[0, :3], p[1, :3])
                return n / np.linalg.norm(n)

            if all(
                any(abs(direction(P[k]) @ direction(matrix)) > 0.999999 for matrix in fit_directions)
                for k in reserved
            ):
                flag(
                    issues,
                    "DRAWING_HOLDOUT_REDUNDANT",
                    name,
                    "Provide a withheld view on another axis.",
                    "REVIEW",
                )
        record = dict(stations=[], containment={}, fit_both=paired)
        report["rails"][name] = record
        # Do not treat a mirror estimate or a duplicate raster division as another measurement.
        for station in np.r_[fit, probes]:
            row = dict(station_mm=station, role="fit" if station in fit else "probe", observations={})
            for sign in [1, -1] if mirrored else [1]:
                side = "" if sign == 1 else "~"
                level = station * sign if axis == 1 else station
                try:
                    obs = {
                        key: read_crossing(get_plate(key, setting), P[key], axis, level, setting)
                        for key, setting in (windows if sign == 1 else other).items()
                    }
                    pt, q = intersect(P, obs, limits["noise_px"])
                except (LookupError, ValueError) as e:
                    flag(
                        issues,
                        "DRAWING_AMBIGUOUS",
                        name,
                        str(e),
                        "REVIEW",
                        station_mm=level,
                        partner=sign < 0,
                    )
                    break
                if max(q["errors_px"].values()) > limits["max_px"] or q["sigma_mm"] > limits["sigma_mm"]:
                    flag(
                        issues,
                        "DRAWING_UNCERTAIN",
                        name,
                        "Check registration, resolution and point identity.",
                        "REVIEW",
                        station_mm=level,
                        partner=sign < 0,
                        diagnostic=q,
                    )
                row["observations"].update({key + side: v for key, v in obs.items()})
                if sign == 1:
                    row.update(xyz=pt, diagnostics=q)
                else:
                    if any(
                        key in row["observations"]
                        and np.linalg.norm(np.subtract(xy, row["observations"][key])) < 1.0e-5
                        for key, xy in obs.items()
                    ):
                        flag(
                            issues,
                            "DRAWING_PAIR_REUSED",
                            name,
                            "Do not count the same pixels as both edges.",
                            "REVIEW",
                            station_mm=station,
                        )
                    row["mirror_mm"] = float(np.linalg.norm(row["xyz"] * [1, -1, 1] - pt) * 1000)
                    row["observed_opposite"] = pt
                    if row["mirror_mm"] > limits["mirror_mm"]:
                        flag(
                            issues,
                            "DRAWING_ASYMMETRY",
                            name,
                            "Inspect actual asymmetry, origin or correspondence.",
                            station_mm=station,
                            mm=row["mirror_mm"],
                            xyz_m=pt,
                        )
                    elif paired and row["role"] == "fit":
                        row["observed_primary"] = row["xyz"]
                        row["xyz"] = (row["xyz"] + pt * [1, -1, 1]) * 0.5
            if "xyz" in row:
                record["stations"].append(row)
        rows = record["stations"]
        if len(rows) != len(fit) + len(probes):
            continue
        signs = np.sign([r["xyz"][1] for r in rows])
        if mirrored and (0 in signs or len(np.unique(signs)) != 1):
            flag(issues, "DRAWING_CROSSES_CENTER", name, "Split the guide at the center plane.", "REVIEW")
        if mirrored and all(r.get("mirror_mm") is not None for r in rows):
            if len(
                {tuple(v for key in other for v in r["observations"][key + "~"]) for r in rows}
            ) != len(rows):
                flag(
                    issues,
                    "DRAWING_REPEAT",
                    name,
                    "Separate fit and check stations on the opposite edge.",
                    "REVIEW",
                )
        for key, setting in reserved.items():
            side = -1 if setting.get("mirror", False) else 1
            check(side == 1 or mirrored, "Unexpected opposite test")
            spatial = np.array([r["xyz"] for r in rows]) * [1, side, 1]
            d = holdout(images[key], P[key], spatial, setting)
            record["containment"][key] = d
            if d is None or d["maximum"] > limits["max_px"]:
                flag(
                    issues,
                    "DRAWING_HOLDOUT",
                    name + "/" + key,
                    "Wrong feature identity or depth. Review this physical section.",
                    px=d,
                )
        if not reserved:
            flag(
                issues,
                "DRAWING_NO_HOLDOUT",
                name,
                "Reserve an independent plate or physical measurement.",
                "REVIEW",
            )
        if len({tuple(v for key in windows for v in r["observations"][key]) for r in rows}) != len(rows):
            flag(
                issues,
                "DRAWING_REPEAT",
                name,
                "Separate fit and check locations at this resolution.",
                "REVIEW",
            )
        marks = rows[: len(fit)]
        checks = rows[len(fit) :]
        goal = float(item.get("tol_mm", limits["tol_mm"]))
        check(0 < goal <= limits["tol_mm"], "Local fit may only tighten the measurement budget")
        spec["rails"].append(
            dict(
                id=name,
                kind=item["kind"],
                mirror=mirrored,
                physical_y=int(signs[0]) if mirrored else 0,
                tol_mm=goal,
                marks=[dict(xyz=r["xyz"]) for r in marks],
                observations=[r["observations"] for r in marks],
                probes=[r["xyz"] for r in checks],
                opposite_probes=[r["observed_opposite"] for r in checks]
                if mirrored and all("observed_opposite" in r for r in checks)
                else [],
                fit_both=paired,
                symmetry_basis=item.get("symmetry_basis"),
                probe_obs=[r["observations"] for r in checks],
                evidence="drawing",
                source=item["boundary_evidence"],
                max_cv=item.get("max_cv", 12),
            )
        )
    if not issues:
        report["common_directions"] = [
            shared_direction(spec, j, issues) for j in spec["joints"] if j.get("solve_tangent")
        ]
    report["status"] = result(issues)
    return report, spec


def run(path, folder, blender):
    from photos import run_blender

    report, spec = reconstruct(read(path), Path(path).parent)
    if report["status"] == "PASS":
        write(folder / "controls.json", spec)
        run_blender(folder / "controls.json", folder / "Guides.blend", blender)
        native = read(folder / "Guides.quality.json")
        report["native"] = native
        report["stage"] = "drawing_subdivision"
        report["issues"].extend(native["issues"])
        report["status"] = result(report["issues"])
    report["ready_for_panel_trial"] = False
    report["project_sha256"] = file_id(path)
    if (folder / "controls.json").exists():
        report["controls_sha256"] = file_id(folder / "controls.json")
    report["scope"] = (
        "Registered physical boundaries only. Confirm correspondence and shell proportions separately."
    )
    write(folder / "report.json", report)
    return report
