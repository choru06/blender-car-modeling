"""Independent image diagnostics on saved spatial lines. Never edits guides or grants approval."""

from collections import defaultdict
from pathlib import Path
import shutil
import cv2 as cv
import numpy as np
import lens
from cabin import camera_fit
from photo_data import load_image, lens_correction
from photo_preflight import part_error, pixel, native_pixel
from quality import array, check, flag, projection, project, read, write, file_id, result, valid_name
from spatial_checks import contact, audit_joins
from vehicle_plan import fingerprint


def stats(values):
    if not values:
        return dict(count=0)
    return dict(
        count=len(values),
        median_px=float(np.median(values)),
        p95_px=float(np.percentile(values, 95)),
        max_px=float(max(values)),
        rms_px=float(np.mean(np.square(values)) ** 0.5),
    )


def solve(key, raw, root, issues):
    """Fit only declared fixed datums. Never read spatial curves or samples in this function."""
    im, w, h = load_image(raw, root)
    check(im is not None, "Supply an actual source image")
    digest = file_id(root / raw["image"])
    check(raw.get("source_sha256", digest) == digest, "Changed reference pixels")
    check(not raw.get("mirrored"), "Restore the original photo orientation")
    cam = raw.get("camera")
    meta = raw.copy()
    if cam:
        check([cam["width"], cam["height"]] == [w, h], "Camera raster size changed")
        for field in ("principal", "f_px"):
            if field in cam:
                check(field not in raw or raw[field] == cam[field], "Conflicting camera intrinsics")
                meta[field] = cam[field]
    if "f_px" in meta:
        check(0 < float(meta["f_px"]) < w * 100, "Invalid focal length")
    if "principal" in meta:
        array(meta["principal"], (2,), "principal")
    im, fix = lens_correction(meta, im, w, h)

    def datums(field):
        if not raw.get(field):
            return np.empty((0, 5))
        a = array(raw[field], (None, 5), field).copy()
        a[:, :3] *= 0.001
        check(np.max(abs(a[:, :3])) < 20, "Use body datums in mm")
        a[:, 3:] = fix(a[:, 3:])
        return a

    x = datums("anchors_mm")
    y = datums("pose_checks_mm")
    all_rows = np.vstack((x, y))
    for i, r in enumerate(all_rows):
        other = all_rows[i + 1 :]
        check(
            not (
                np.any(np.linalg.norm(other[:, :3] - r[:3], axis=1) < 0.001)
                or np.any(np.linalg.norm(other[:, 3:] - r[3:], axis=1) < 1)
            ),
            "Remove reused anchors or pose checks",
        )
    if cam:
        check(not len(x), "Choose an external camera or fit with anchors_mm")
    else:
        check(len(x) >= 7, "Provide at least seven fixed noncoplanar 3D datums independent of test lines")
        notes = []
        view, q, _ = camera_fit(
            x,
            dict(raw, lens_model="pinhole"),
            w,
            h,
            notes,
            key,
            dict(noise_px=1, max_focal_fraction=0.055),
        )
        for note in notes:
            flag(
                issues,
                "SPOT_POSE_WEAK",
                key,
                "Check lens and anchor spread.",
                "REVIEW",
                reason=note["code"],
            )
        cam = lens.camera(q, view)
    P = projection(cam)
    check(np.isfinite(P).all(), "Invalid camera projection")

    def errors(a):
        return (
            stats(np.linalg.norm(project(P, a[:, :3]) - a[:, 3:], axis=1).tolist())
            if len(a)
            else stats([])
        )

    fit, held = errors(x), errors(y)
    if len(y) < 3:
        flag(
            issues,
            "SPOT_POSE_UNVERIFIED",
            key,
            "Add separate fixed pose checks before diagnosing the guides.",
            "REVIEW",
        )
    if max(held.get("max_px", 0), fit.get("max_px", 0)) > max(3, 0.004 * w):
        flag(
            issues,
            "SPOT_POSE_ERROR",
            key,
            "Inspect scale, crop and camera before changing any 3D controls.",
        )
    tag = fingerprint(
        [digest, P.round(10), raw.get("distortion"), raw.get("parts"), raw.get("exposure_id")]
    )
    data = dict(
        source_sha256=digest,
        frame=tag,
        projection=P,
        anchors=fit,
        pose_checks=held,
        method="external" if raw.get("camera") else "fixed_datums",
        size=[w, h],
    )
    return data, im, fix, all_rows[:, 3:]


def score(item, curves, P):
    name = item["curve"]
    if item["side"] == "across":
        check(
            not name.endswith((".direct", ".opposite")) and not item.get("other_curve"),
            "A paired guide needs its physical Y side",
        )
    args = [P, item["observed_px"], item["side"], item["span"]]
    out = contact(curves[name]["points_mm"], *args)
    other = item.get("other_curve")
    if other:
        check(other != name, "Use a different paired guide")
        flipped = {"positive": "negative", "negative": "positive"}[item["side"]]
        out["other_error_px"] = contact(curves[other]["points_mm"], P, item["observed_px"], flipped)[
            "error_px"
        ]
    return out


def compare(previous, rows, curves, views, issues):
    """Evaluate this geometry on the old frozen marks too. Never pool changed annotations."""
    old = previous["samples"]
    frozen, changed, gone, added, blocked = {}, {}, [], [], []
    for k in sorted(old.keys() | rows.keys()):
        if k not in old:
            added.append(k)
            continue
        if k not in rows:
            gone.append(k)
        before = old[k]
        if k in rows and before["identity"] != rows[k]["identity"]:
            changed[k] = dict(
                previous={i: before.get(i) for i in ("pixel", "curve", "side", "span", "basis")},
                revised={i: rows[k].get(i) for i in ("pixel", "curve", "side", "span", "basis")},
                reason=rows[k].get("revision_reason"),
            )
            if not changed[k]["reason"]:
                flag(
                    issues,
                    "SPOT_REVISION_REASON",
                    k,
                    "Explain the new identification. Keep both readings.",
                    "REVIEW",
                )
        view = views.get(before["view"])
        if not view or view["frame"] != before["frame"]:
            blocked.append(k)
            continue
        try:
            e = score(before, curves, view["projection"])["error_px"]
            frozen[k] = dict(old_px=before["error_px"], current_px=e, delta_px=e - before["error_px"])
        except (ValueError, KeyError, TypeError):
            blocked.append(k)
    comparable = bool(old) and not (added or gone or changed or blocked)
    if not comparable:
        flag(
            issues,
            "SPOT_SET_CHANGED",
            "baseline",
            "Retain the original marks. Use the frozen subset only. Inspect all revised, missing and moved entries.",
            "REVIEW",
        )
    delta = [r["delta_px"] for r in frozen.values()]
    return dict(
        same_test=comparable,
        added=added,
        dropped=gone,
        revised=changed,
        uncomparable=blocked,
        frozen=frozen,
        before=stats([v["old_px"] for v in frozen.values()]),
        after=stats([v["current_px"] for v in frozen.values()]),
        improved=sum(bool(v < -0.1) for v in delta),
        worse=sum(bool(v > 0.1) for v in delta),
        worst_regressions=sorted(
            (k for k, v in frozen.items() if v["delta_px"] > 0.1), key=lambda k: -frozen[k]["delta_px"]
        )[:5],
    )


def crop(im, row):
    a, b = np.array([row["observed_px"], row["projection_px"]])
    # Both endpoints remain visible even when the residual is large.
    factor = min(2.0, 260 / max(1, abs(a[0] - b[0])), 154 / max(1, abs(a[1] - b[1])))
    offset = np.array([160.0, 93.0]) - (a + b) * 0.5 * factor
    M = np.column_stack((np.eye(2) * factor, offset))
    image = cv.warpAffine(im, M, (320, 186), borderValue=(26, 29, 33))
    p, q = [tuple(np.round(x * factor + offset).astype(int)) for x in (a, b)]
    cv.line(image, p, q, (55, 63, 255), 2, cv.LINE_AA)
    cv.circle(image, q, 6, (20, 218, 255), 2, cv.LINE_AA)
    cv.drawMarker(image, p, (255, 236, 37), cv.MARKER_CROSS, 16, 2, cv.LINE_AA)
    tile = cv.copyMakeBorder(image, 0, 49, 0, 0, cv.BORDER_CONSTANT, value=(33, 37, 45))
    lines = [
        row["view"] + " / " + row["curve"],
        f"{row['id']}   {row['error_px']:.2f}px    s={row['station']:.3f}",
    ]
    for i, t in enumerate(lines):
        cv.putText(
            tile,
            t,
            (8, 205 + i * 19),
            cv.FONT_HERSHEY_SIMPLEX,
            min(0.45, 16 / len(t)),
            (224, 232, 238),
            1,
            cv.LINE_AA,
        )
    return tile


def measure(spec, src, dest, geo, previous=None):
    curves = geo["curves"]
    issues = [a for a in geo["issues"] if a["code"] != "NO_LINE_CONTROLS"]
    limit = float(spec.get("max_px", 6))
    check(0 < limit <= 100, "Set a peak error limit in source pixels before viewing results")
    views, rows, skipped, tiles, exposures = {}, {}, {}, {}, {}
    declared = set()
    joins = audit_joins(curves, spec.get("joins", []), issues)
    for key, raw in spec.get("photos", {}).items():
        try:
            valid_name(key)
            view, im, fix, used = solve(key, raw, src.parent, issues)
            for tag in [view["source_sha256"], raw.get("exposure_id")]:
                if tag:
                    check(exposures.get(tag, key) == key, "Use a single representation per shot")
                    exposures[tag] = key
            views[key] = view
        except (ValueError, KeyError, TypeError, OSError, cv.error, np.linalg.LinAlgError) as e:
            flag(issues, "SPOT_CAMERA", key, str(e))
            continue
        local = defaultdict(list)
        for index, mark in enumerate(raw.get("samples", [])):
            label = key + "/" + str(index)
            try:
                check(isinstance(mark, dict), "Give a named physical sample")
                sid = valid_name(mark["id"])
                label = key + "/" + sid
                check(label not in declared, "Repeated sample ID")
                declared.add(label)
                if mark.get("occluded") or mark.get("basis") in (
                    "unknown",
                    "reflection",
                    "paint",
                    "shadow",
                    "silhouette",
                    "glare",
                    "decal",
                ):
                    skipped[label] = mark.get("basis", "occluded")
                    flag(
                        issues,
                        "SPOT_UNCERTAIN",
                        label,
                        "Keep obscured or appearance-only evidence outside the metric.",
                        "REVIEW",
                    )
                    continue
                check(
                    mark.get("basis")
                    in (
                        "shut",
                        "assembly",
                        "opening",
                        "glass",
                        "trim",
                        "hard_edge",
                        "throat",
                        "soft_roll",
                    ),
                    "Identify the physical boundary. Treat uncertain reflections as unknown.",
                )
                why = part_error(mark, raw, spec.get("target_parts", {}))
                check(not why, why)
                at = native_pixel(mark["pixel"], raw)
                check(pixel(at, raw["size"]), "Use a measured source pixel")
                obs = fix(at)
                check(
                    not np.any(np.linalg.norm(used - obs, axis=1) < 1.0),
                    "Do not re-use a pose datum as a line sample",
                )
                rec = dict(
                    id=sid,
                    view=key,
                    frame=view["frame"],
                    curve=mark["curve"],
                    side=mark["side"],
                    basis=mark["basis"],
                    pixel=at,
                    observed_px=obs,
                    span=mark.get("span", [0, 1]),
                    other_curve=mark.get("other_curve"),
                    part=mark.get("part"),
                    part_version=mark.get("part_version"),
                )
                rec.update(identity=fingerprint(rec), revision_reason=mark.get("revision_reason"))
                rec.update(score(rec, curves, view["projection"]))
                if rec["side"] == "across" and rec["span"] == [0, 1]:
                    flag(
                        issues,
                        "SPOT_FULL_SPAN",
                        label,
                        "This full transverse path is a coarse screen check. Restrict the arc span for local correspondence.",
                        "REVIEW",
                    )
                rows[label] = rec
                local[(rec["curve"], rec["side"])].append(label)
                if rec["error_px"] > limit:
                    flag(
                        issues,
                        "SPOT_RESIDUAL",
                        label,
                        "Inspect the camera and the identified bank first. Cross-check neighboring views before moving a control.",
                        px=rec["error_px"],
                    )
                if rec.get("other_error_px", np.inf) + max(2, limit * 0.5) < rec["error_px"]:
                    flag(
                        issues,
                        "SPOT_SIDE",
                        label,
                        "The paired side is nearer. Verify the real side. No automatic swap.",
                        "REVIEW",
                    )
            except (ValueError, KeyError, TypeError, IndexError) as e:
                flag(
                    issues,
                    "SPOT_INPUT",
                    label,
                    "Verify side, interval, parts and exact saved curve name. " + str(e),
                )
        view["errors"] = stats([v["error_px"] for v in rows.values() if v["view"] == key])
        if not local:
            flag(
                issues, "SPOT_NO_CHECKS", key, "No measurable boundaries remain for this view.", "REVIEW"
            )
        for group in local.values():
            worst = max(group, key=lambda k: rows[k]["error_px"])
            tiles[worst] = crop(im, rows[worst])
    from click_votes import triage

    blame = triage(rows, issues)
    if not rows:
        flag(
            issues, "SPOT_EMPTY", "samples", "Supply independent clicks, a camera and visible 3D guides."
        )
    ranking = sorted(tiles, key=lambda k: -rows[k]["error_px"])
    if ranking:
        panels = [tiles[k] for k in ranking[:9]]
        n = min(3, len(panels))
        panels.extend(np.zeros_like(panels[0]) for _ in range(-len(panels) % n))
        sheet = np.vstack([np.hstack(panels[i : i + n]) for i in range(0, len(panels), n)])
        cv.imencode(".jpg", sheet, [cv.IMWRITE_JPEG_QUALITY, 94])[1].tofile(dest / "outliers.jpg")
    progress = compare(previous, rows, curves, views, issues) if previous else None
    if previous and previous["max_px"] != limit:
        flag(
            issues,
            "SPOT_LIMIT_CHANGED",
            "baseline",
            "Restore the frozen limit for a fair comparison.",
            "REVIEW",
        )
    flag(
        issues,
        "SPOT_ONLY",
        "vehicle",
        "A point-to-curve residual cannot establish line coverage, 3D depth, independence or approval.",
        "REVIEW",
    )
    summary = dict(
        count=len(rows),
        skipped=len(skipped),
        views=len(views),
        top=[[k, rows[k]["curve"], round(rows[k]["error_px"], 2)] for k in ranking[:3]],
    )
    totals = stats([r["error_px"] for r in rows.values()])
    suspects = sorted((k for k, v in blame.items() if v != "curve"), key=lambda k: -rows[k]["error_px"])
    if suspects:
        summary["recheck_clicks"] = suspects[:5]
    if rows:
        summary["rms_px"] = round(totals["rms_px"], 3)
    if progress:
        summary.update(
            same_test=progress["same_test"], frozen=len(progress["frozen"]), worse=progress["worse"]
        )
    return dict(
        scope="Projected saved 3D guides in original pixel units after lens correction",
        status=result(issues),
        spotcheck=True,
        blend_sha256=geo["blend_sha256"],
        max_px=limit,
        approval_state="BLOCKED",
        ready_for_panel_trial=False,
        views=views,
        samples=rows,
        skipped=skipped,
        joins=joins,
        comparison=progress,
        worst_per_group=ranking,
        triage=blame,
        issues=issues,
        brief=summary,
        pooled_native_pixels=totals,
    )


def overlays(spec, src, report):
    rows = report["samples"]
    bindings = {}
    for row in rows.values():
        b = bindings.setdefault(row["curve"], dict(role=row["basis"], views=[]))
        if row["view"] not in b["views"]:
            b["views"].append(row["view"])
    priority = report["worst_per_group"]
    rest = sorted(set(rows) - set(priority), key=lambda k: (-rows[k]["error_px"], k))
    focus = [
        dict(
            curve=rows[k]["curve"],
            view=rows[k]["view"],
            text=k + " · " + str(round(float(rows[k]["error_px"]), 2)) + " px",
            xyz_mm=rows[k]["xyz_mm"],
            pixel=rows[k]["observed_px"],
        )
        for k in priority + rest
    ]
    sources = {}
    for k in report["views"]:
        raw = spec["photos"][k]
        sources[k] = dict(
            raw, **{a: b for a, b in raw.get("camera", {}).items() if a in ("f_px", "principal")}
        )
        sources[k]["image"] = str((src.parent / raw["image"]).resolve())
    return bindings, focus, sources


def review(spec, src, dest, geo, report):
    from line_review import render

    bindings, focus, sources = overlays(spec, src, report)
    if not focus:
        return
    scene = dict(geo, projection={k: v["projection"] for k, v in report["views"].items()})
    plan = dict(
        vehicle=spec.get("vehicle", "독립 사진 대조"),
        sources=sources,
        review_note="청록색 십자 표시가 관측점, 흰 원이 3D 선 투영점. 실제로 확인한 구간과 가림을 함께 검토한다.",
    )
    report["review_id"] = fingerprint([report["blend_sha256"], report["spec_sha256"]])[:16]
    render(
        plan, src.parent, scene, {}, dict(report, focus=focus, bindings=bindings), dest / "review.html"
    )


def run(src, dest, blend, previous, background, *, draft_native=None):
    check(blend and blend.suffix.lower() == ".blend", "Use --blend with a saved line-only file")
    old = read(previous) if previous else None
    if previous:
        check(old.get("spotcheck"), "Use the prior spotcheck report.json")
    native = dest / "native.json"
    stamp = fingerprint([file_id(p) for p in sorted(Path(__file__).parent.glob("*.py"))])
    digest = file_id(blend)
    prior = previous.parent / "native.json" if previous else None
    cached = bool(
        old
        and old["blend_sha256"] == digest
        and old.get("engine") == stamp
        and prior.is_file()
        and file_id(prior) == old.get("native_sha256")
    )
    if draft_native:
        native = draft_native
        cached = True
    elif cached:
        shutil.copyfile(prior, native)
    else:
        background("line_export.py", [native], blend)
    geo = read(native)
    check(geo["blend_sha256"] == digest, "The file changed during inspection")
    spec = read(src)
    report = measure(spec, src, dest, geo, old)
    report.update(engine=stamp, native_sha256=file_id(native), spec_sha256=file_id(src))
    report["brief"]["reused_blender"] = cached
    from review_tables import photos

    photos(dest, report)
    if not draft_native:
        review(spec, src, dest, geo, report)
    write(dest / "report.json", report)
    return report
