"""Run a local survey revision with a short queue and a verified, content-based cache."""

from collections import defaultdict
from pathlib import Path
import re
import shutil
from quality import check, read, write, file_id, flag, result
from vehicle_plan import fingerprint


def dependencies(src, exe):
    project = read(src)
    parts = [str(src.resolve()), str(exe), Path(exe).stat().st_mtime_ns if exe else None]

    def track(p):
        parts.append([str(p.resolve()), file_id(p) if p.is_file() else None])

    def photos(p, obj):
        for row in (obj.get("photos") or obj.get("sources") or {}).values():
            if isinstance(row, dict) and isinstance(row.get("image"), str):
                track(p.parent / row["image"])

    track(src)
    for field in ("case", "plan", "request", "registration", "holdout", "profiles"):
        if not project.get(field):
            continue
        path = src.parent / project[field]
        track(path)
        if path.is_file() and field in ("case", "plan", "holdout", "profiles"):
            obj = read(path)
            photos(path, obj)
            included = (
                (obj.get("registration") or {}).get("case")
                if field == "plan"
                else obj.get("case")
                if field == "profiles"
                else None
            )
            if included:
                other = path.parent / included
                track(other)
                if other.is_file():
                    photos(other, read(other))
        if field == "registration":
            track(path.parent / "draft.json")
    here = Path(__file__).resolve().parent
    for path in sorted(here.glob("*.py")) + sorted((here.parent / "assets").glob("*.html")):
        track(path)
    return fingerprint(parts)


def revision(a):
    """Allocate a new numbered folder. An identical run is read-only."""
    src = a.spec.resolve(strict=True)
    root = a.folder.resolve()
    check(
        not any([a.request, a.registration, a.blend, a.controls, a.analysis_only, a.hints, a.trial]),
        "Set request, registration, holdout and profiles in the project file",
    )
    stamp = dependencies(src, shutil.which(a.blender))
    prior = None
    seq = 0
    if root.exists():
        check(root.is_dir(), "Expected a project run directory")
        folders = sorted(
            (p for p in root.iterdir() if p.is_dir() and re.fullmatch(r"r[0-9]{5}", p.name)), reverse=True
        )
        if folders:
            seq = int(folders[0].name[1:])
        for p in folders:
            if (p / "run.json").is_file() and (p / "result.json").is_file():
                history = read(p / "run.json")
                if history.get("project") != str(src):
                    continue
                if not all(
                    (p / k).is_file() and file_id(p / k) == v
                    for k, v in history.get("outputs", {}).items()
                ):
                    # Never replace an edited work file. Don't silently resurrect an older revision.
                    break
                if history.get("input") == stamp and not a.previous and history.get("outputs"):
                    cached = read(p / "result.json")
                    check(
                        cached["tool"] == "iterate" and cached["status"] in ("REVIEW", "FAIL"),
                        "Unexpected cache state",
                    )
                    return p, stamp, cached
                prior = p
                break
    check(seq < 99999, "Start another run directory")
    if a.previous:
        prior = a.previous.resolve(strict=True)
        check(
            (prior / "run.json").is_file() and read(prior / "run.json").get("project") == str(src),
            "Select an earlier revision directory of this project",
        )
    a.previous = prior
    return root / f"r{seq + 1:05d}", stamp, None


def record(folder, src, stamp):
    paths = {
        str(p.relative_to(folder)): file_id(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.suffix in (".json", ".blend", ".html", ".jpg", ".csv")
    }
    write(folder / "run.json", dict(project=str(src.resolve()), input=stamp, outputs=paths))


def priorities(issues, spot):
    rows = defaultdict(list)
    for i in issues:
        key = i["code"]
        if key in ("DRAFT_ONLY", "SPOT_ONLY", "CORNERS_ONLY", "SPOT_FULL_SPAN"):
            continue
        target = str(i["where"])
        if key == "SPOT_RESIDUAL" and spot:
            target = spot["samples"][target]["curve"]
        if target not in rows[key]:
            rows[key].append(target)
    order = [
        "SURFACE_BEFORE_LINES",
        "SOURCE_CHANGED",
        "REPEATED_EXPOSURE",
        "FIRSTPASS_VIEW",
        "SPOT_CAMERA",
        "SPOT_POSE_ERROR",
        "SPOT_SET_CHANGED",
        "SPOT_TRAINING_VIEW",
        "MIRROR_CROSSING",
        "GUIDE_WRONG_SIDE",
        "CLICK_SUSPECT",
        "CLICK_UNCONFIRMED",
        "CURVE_SUSPECT",
        "TRACK_DISAGREES",
        "CLICK_FLAT",
        "FEATURE_UNSURVEYED",
        "JUNCTION_GAP",
        "SPOT_SIDE",
        "SPOT_RESIDUAL",
        "DRAFT_ROUNDING",
        "CORNER_MISMATCH",
        "DRAFT_SELF_RETURN",
        "DRAFT_TURN",
    ]
    ordered = sorted(rows, key=lambda k: (order.index(k) if k in order else len(order), -len(rows[k]), k))
    if spot and rows.get("SPOT_RESIDUAL"):
        rows["SPOT_RESIDUAL"] = list(
            dict.fromkeys(
                spot["samples"][key]["curve"]
                for key in spot["worst_per_group"]
                if spot["samples"][key]["error_px"] > spot["max_px"]
            )
        )
    return [[k, len(rows[k]), rows[k][0]] for k in ordered[:3]]


def run(src, dest, previous, background, blender):
    import first_pass, draft, spotcheck, corners

    project = read(src)

    def path(field):
        return (src.parent / project[field]).resolve(strict=True) if project.get(field) else None

    check(bool(project.get("case")) != bool(project.get("plan")), "Supply one case or one spatial plan")
    check(
        not set(project) - {"case", "plan", "registration", "request", "profiles", "holdout"},
        "Unexpected field in iteration project",
    )
    plan = path("plan")
    request = path("request")
    proof = path("registration")
    check(not plan or request, "Use a spatial request with plan")
    old = previous / "overview.json" if previous and (previous / "overview.json").is_file() else None
    build = draft.run if plan else first_pass.run
    spot = None

    def inspect(layout, geo, data):
        nonlocal spot
        check_path = path("holdout")
        if not check_path:
            return
        from copy import deepcopy

        held = read(check_path)
        target = dest / "held"
        target.mkdir()
        baseline = (
            previous / "held/report.json"
            if previous and (previous / "held/report.json").is_file()
            else None
        )
        spot = spotcheck.run(
            check_path,
            target,
            dest / "Draft.blend",
            baseline,
            background,
            draft_native=dest / "native.json",
        )
        extra, focus, sources = spotcheck.overlays(held, check_path, spot)
        src = plan or path("case")
        used = {
            file_id(src.parent / v["image"])
            for k, v in layout["sources"].items()
            if v.get("image") and k in geo["projection"]
        }
        exposures = {
            v.get("exposure_id")
            for k, v in layout["sources"].items()
            if k in geo["projection"] and v.get("exposure_id")
        }
        for name, row in sources.items():
            if (
                name in geo["projection"]
                or spot["views"][name]["source_sha256"] in used
                or row.get("exposure_id") in exposures
            ):
                flag(
                    data["issues"],
                    "SPOT_TRAINING_VIEW",
                    name,
                    "This is a fitted shot. Keep local diagnostics separate and reserve an unused exposure.",
                )
            tag = "Held." + name
            check(tag not in layout["sources"], "Choose distinct held camera IDs")
            layout["sources"][tag] = row
            geo["projection"][tag] = spot["views"][name]["projection"]
        for name, binding in extra.items():
            if name in data["bindings"]:
                data["bindings"][name] = deepcopy(data["bindings"][name])
                data["bindings"][name].setdefault("views", []).extend(
                    "Held." + k for k in binding["views"]
                )
        for mark in focus:
            mark["view"] = "Held." + mark["view"]
        data["focus"] = focus[:3] + data["focus"] + focus[3:]
        data["issues"].extend(i for i in spot["issues"] if i["code"].startswith(("SPOT_", "CLICK_", "CURVE_")))
        data["review_id"] = fingerprint(
            [data["review_id"], spot["spec_sha256"], [(k, v["frame"]) for k, v in spot["views"].items()]]
        )[:16]

    data = build(
        plan or path("case"), request, dest, None, proof, old, background, blender, inspect=inspect
    )
    issues = list(data["issues"])
    summary = data["brief"]
    from clicks import inspect as screen

    clicked = dict(checked=0, suspects=0)
    for field in ("case", "holdout"):
        if project.get(field):
            found = screen(read(path(field)), path(field).parent, issues, dest, "clicks-" + field)
            for k in clicked:
                clicked[k] += found[k]
    counts = dict(
        run=dest.name, lines=summary.get("curves", 0), cached=bool(summary.get("reused_blender"))
    )
    if clicked["suspects"]:
        counts["flat_clicks"] = clicked["suspects"]
    if "changes" in summary:
        counts["edited"] = summary["changes"]["edited"]
    if "joins" in summary:
        counts["gaps"] = summary["joins"]["review"]
    if "landmarks" in summary:
        counts["points"] = summary["landmarks"]
    if "subd" in summary:
        counts["subd_mm"] = summary["subd"]["peak_mm"]
    if project.get("profiles"):
        target = dest / "profiles"
        target.mkdir()
        profiles = corners.run(path("profiles"), target, proof)
        issues.extend(profiles["issues"])
        counts["profiles"] = profiles["brief"]["groups"]
    if project.get("holdout"):
        if spot:
            counts["held"] = spot["brief"]["count"]
            if spot["brief"].get("recheck_clicks"):
                counts["recheck_clicks"] = spot["brief"]["recheck_clicks"]
            if spot["comparison"]:
                counts["worse"] = spot["brief"]["worse"]
            if spot["brief"]["top"]:
                counts["peak_px"] = spot["brief"]["top"][0][2]
        else:
            flag(
                issues,
                "NO_HELD_GEOMETRY",
                "holdout",
                "Resolve the 3D lines before measuring the held images.",
                "REVIEW",
            )
    elif previous and (previous / "held/report.json").is_file():
        flag(
            issues,
            "SPOT_DROPPED",
            "holdout",
            "Restore the reserved test set for a comparable revision.",
            "REVIEW",
        )
    counts["next"] = priorities(issues, spot)
    if not issues:
        flag(issues, "DRAFT_ONLY", "vehicle", "No approval in the survey loop.", "REVIEW")
    status = result(issues)
    record = dict(
        status=status,
        scope="Read-only inspection of a new guide revision",
        approval_state="BLOCKED",
        ready_for_panel_trial=False,
        issues=issues,
        brief=counts,
        review_id=data.get("review_id"),
    )
    write(dest / "queue.json", record)
    return record
