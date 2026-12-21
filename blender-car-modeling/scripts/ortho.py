"""Register physical elevations in one coordinate frame. No perspective model, 2D paths or wheel tracing."""

import copy
import cv2 as cv
import numpy as np
from quality import check, file_id, valid_name, read, write, flag, result
from ortho_source import survey
from ortho_register import datums, fit_view
from vehicle_plan import template


def expand(item, P):
    row = copy.deepcopy(item)
    if "range_mm" in row:
        a, b, n = row.pop("range_mm")
        check(type(n) is int and 3 <= n <= 800 and a != b, "Use [first_mm,last_mm,fit_count]")
        check(
            "stations_mm" not in row and "checks_mm" not in row, "Choose an explicit sequence or range_mm"
        )
        seq = np.linspace(a, b, n * 2 - 1)
        row["stations_mm"] = seq[::2].tolist()
        row["checks_mm"] = seq[1::2].tolist()
    axis = "xyz".index(row["axis"])
    for group in ("views", "mirror_views"):
        for key, window in row.get(group, {}).items():
            if "window_mm" not in window:
                continue
            mat = P[key]
            check(np.max(abs(mat[:2, axis])) > 0, "Station axis cannot be seen in " + key)
            i = 1 - int(np.argmax(abs(mat[:2, axis])))
            j = int(np.argmax(abs(mat[i, :3])))
            xy = np.asarray(window.pop("window_mm"), float)
            check(
                xy.shape == (2,) and np.isfinite(xy).all(),
                "Set a constant full-scale search interval in mm",
            )
            pixels = mat[i, j] * 0.001 * xy + mat[i, 3]
            window["window"] = [int(np.floor(min(pixels))), int(np.ceil(max(pixels))) + 1]
    return row


def registered(src, spec, dest):
    known = datums(spec)
    issues = []
    limit = float(spec.get("registration_px", 2))
    check(0 < limit <= 10, "Set a defensible registration error budget in pixels")
    if not spec.get("source"):
        flag(
            issues,
            "ORTHO_SOURCE",
            "drawing",
            "Identify source, units, design version and physical scale basis.",
            "REVIEW",
        )
    entries = {}
    hashes = set()
    P, images, plates, shape = {}, {}, {}, {}
    axes = set()
    for key, row in spec["views"].items():
        if row.get("decision") == "exclude":
            continue
        local = []
        try:
            valid_name(key)
            path = src.parent / row["image"]
            digest = file_id(path)
            check(digest == row.get("source_sha256", digest), "Input changed after survey")
            check(digest not in hashes, "Repeated raster is not another projection")
            image = cv.imdecode(
                np.fromfile(path, np.uint8), cv.IMREAD_GRAYSCALE | cv.IMREAD_IGNORE_ORIENTATION
            )
            check(image is not None, "Unreadable drawing")
            matrix, measure = fit_view(key, row, image.shape, known, local, limit)
            h, w = image.shape
            shape[key] = measure
            if any(
                t in ("nose", "tail", "roof", "body_negative", "body_positive")
                for t in (*row.get("anchors", {}), *row.get("checks", {}))
            ) and not spec.get("box_policy"):
                flag(
                    local,
                    "ORTHO_ACCESSORIES",
                    key,
                    "Document body dimensions and exclusions for mirrors, rails and antennae.",
                    "REVIEW",
                )
            vis = cv.cvtColor(image, cv.COLOR_GRAY2BGR)
            for r in measure["measurements"]:
                k = r["axis"]
                pixel = int(round(r["px"] + r["residual_px"]))
                color = (43, 153, 48) if r["role"] == "checks" else (195, 97, 30)
                if abs(r["residual_px"]) > limit:
                    color = (40, 45, 221)
                cv.line(
                    vis,
                    (pixel, 0) if k == 0 else (0, pixel),
                    (pixel, h - 1) if k == 0 else (w - 1, pixel),
                    color,
                    1,
                    cv.LINE_AA,
                )
                cv.putText(
                    vis,
                    r["name"],
                    (min(w - 107, max(1, pixel + 3)), 22) if k == 0 else (5, max(15, pixel - 4)),
                    0,
                    0.46,
                    color,
                    1,
                    cv.LINE_AA,
                )
            cv.imencode(".png", vis)[1].tofile(dest / ("axes-" + key + ".png"))
            if result(local) != "FAIL":
                hashes.add(digest)
                P[key] = matrix
                axes.add(int(np.argmin(abs(matrix[:2, :3]).sum(axis=0))))
                raster = "plate-" + key + ".png"
                cv.imencode(".png", image)[1].tofile(dest / raster)
                images[key] = raster
                plates[key] = dict(size=[w, h], sha256=file_id(dest / raster))
                entries[key] = dict(
                    image=raster,
                    **plates[key],
                    decision="use",
                    orientation=row["orientation"],
                    source_sha256=digest,
                )
        except (
            TypeError,
            ValueError,
            OSError,
            KeyError,
            AttributeError,
            cv.error,
            np.linalg.LinAlgError,
        ) as exc:
            flag(local, "ORTHO_INPUT", key, str(exc))
        issues.extend(local)
    if len(axes) < 2:
        flag(
            issues,
            "ORTHO_NO_DEPTH",
            "views",
            "Supply a drawing on a different axis. Opposite sides alone cannot recover depth.",
        )
    elif len(axes) < 3:
        flag(
            issues,
            "ORTHO_NEED_THIRD",
            "views",
            "Use another axis or a reserved physical measurement before accepting the spatial lines.",
            "REVIEW",
        )
    manifest = dict(
        views=P,
        plates=plates,
        registration_status=result(issues),
        front="-x",
        source_sha256=file_id(src),
        scope="Registered axis-aligned orthographic views",
        origin_m=[0, 0, 0],
    )
    write(dest / "plates.json", manifest)
    lineplan = template(entries)
    lineplan.update(
        vehicle=spec.get("vehicle"),
        variant=spec.get("variant"),
        review_note="정투상 도면 대조 · 축척 및 독립 치수를 확인한 다음 3D 선을 검토한다.",
    )
    write(dest / "lineplan.json", lineplan)
    return (
        dict(
            issues=issues,
            views=shape,
            status=result(issues),
            source_sha256=file_id(src),
            scope=manifest["scope"],
            ready_for_panel_trial=False,
        ),
        P,
        images,
        lineplan,
    )


def run(src, dest, previous, background, blender):
    if src.is_dir() or src.suffix.lower() != ".json":
        return survey(src, dest)
    import drawings, draft

    spec = read(src)
    report, P, images, plan = registered(src, spec, dest)
    write(dest / "registration.json", report)
    issues = report["issues"].copy()
    paths = spec.get("paths", []).copy()
    if spec.get("features"):
        plan["features"].update(spec["features"])
    mapping = {}
    enabled = report["status"] == "PASS"
    if spec.get("rails") and enabled:
        rails = []
        for row in spec["rails"]:
            try:
                item = expand(row, P)
                mapping[item["id"]] = item
                rails.append(item)
            except (KeyError, TypeError, ValueError) as e:
                flag(issues, "ORTHO_WINDOW", row.get("id", "?"), str(e))
        if rails:
            cfg = dict(
                registration="plates.json",
                source=spec["source"],
                synthetic=bool(spec.get("synthetic")),
                images=images,
                limits=spec["limits"],
                rails=rails,
                joints=spec.get("joints", []),
            )
            write(dest / "drawings.json", cfg)
            data, controls = drawings.reconstruct(cfg, dest)
            issues.extend(data["issues"])
            write(dest / "stations.json", data)
            for rail in controls["rails"]:
                row = mapping[rail["id"]]
                role = {"parting": "shut", "lamp": "assembly", "panel": "trim"}.get(
                    rail["kind"], rail["kind"]
                )
                if not row.get("family"):
                    flag(
                        issues,
                        "ORTHO_FAMILY",
                        row["id"],
                        "Bind the measured edge to a vehicle inventory family.",
                        "REVIEW",
                    )
                    continue
                paths.append(
                    dict(
                        id=row["id"],
                        source=row["boundary_evidence"],
                        family=row["family"],
                        type=row.get("type", role),
                        mirror=rail["mirror"],
                        marks=rail["observations"],
                        max_cv=rail["max_cv"],
                    )
                )
    elif spec.get("rails"):
        flag(
            issues,
            "ORTHO_MEASUREMENT_LOCK",
            "views",
            "Correct scale and independent checks before using automatic station windows.",
            "REVIEW",
        )
    if len(P) >= 2 and paths and report["status"] != "FAIL":
        job = dict(affine=P, paths=paths, joins=spec.get("draft_joins", []))
        preview = dest / "draft"
        preview.mkdir()
        prior = (
            previous / "draft/overview.json"
            if previous and (previous / "draft/overview.json").is_file()
            else None
        )
        if plan.get("vehicle") is None:
            plan["vehicle"] = "정투상 도면"
        data = draft.run(
            dest / "lineplan.json",
            None,
            preview,
            None,
            None,
            prior,
            background,
            blender,
            prepared=(plan, job, issues),
        )
        report["draft"] = data["brief"]
    flag(
        issues,
        "ORTHO_ONLY",
        "vehicle",
        "Review registered elevations and actual 3D lines. Use drawings for full native verification.",
        "REVIEW",
    )
    report.update(
        status=result(issues),
        issues=issues,
        approval_state="BLOCKED",
        registration=report["status"],
        brief=dict(
            views=len(P),
            registration=report["status"],
            curves=report.get("draft", {}).get("curves", 0),
            top=list(dict.fromkeys(i["code"] for i in issues))[:3],
        ),
    )
    write(dest / "report.json", report)
    return report
