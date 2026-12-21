"""Batch a coarse 3D network before detail work. One unresolved guide never stops the survey."""

from pathlib import Path
import shutil
from quality import file_id
import numpy as np
from quality import read, write, array, check, flag, projection, intersect, valid_name
from photo_data import fold, base
from vehicle_plan import CATALOG, KINDS, fingerprint
from curve_math import fit
from line_review import render
from overview import summarize


def build_path(r, matrices, issues):
    name = valid_name(r["id"])
    check(len(name) <= 40, "Shorten this ID to 40 characters")
    role = r.get("type", "unclassified")
    check(role in KINDS, "Identify the physical line type. Never trace wheels or reflections")
    check(r.get("family") and r.get("source"), "Record feature family and observation basis")
    check(
        r.get("basis") not in ("wheel", "shadow", "reflection", "paint", "silhouette", "glare"),
        "Only spatial features, not moving edge contacts",
    )
    closed = bool(r.get("closed"))
    views = set()
    stats = []
    status = "estimated"
    if "cage_mm" in r:
        c = array(r["cage_mm"], (None, 3), "3D controls")
    else:
        if "marks_mm" in r:
            p = array(r["marks_mm"], (None, 3), "spatial marks")
        else:
            points = []
            for mark in r["marks"]:
                distinct = {base(k) for k in mark}
                check(len(distinct) >= 2, "A mirror or crop is not a second camera")
                check(all(k in matrices for k in mark), "Unregistered camera")
                for k in mark:
                    views.add(k)
                x, q = intersect(matrices, mark)
                points.append(x)
                stats.append(q)
            p = np.asarray(points) * 1000
            if stats:
                status = "provisional triangulation"
                if any(
                    s["angle_deg"] < 14 or s["sigma_mm"] > 15 or max(s["errors_px"].values()) > 6
                    for s in stats
                ):
                    flag(
                        issues,
                        "WEAK_DRAFT_DEPTH",
                        name,
                        "Recheck the span with better angles after the whole vehicle pass.",
                        "REVIEW",
                    )
        check(len(p) >= 2, "At least two sparse 3D marks needed")
        c = fit(p * 0.001, 0.004, closed, maxcv=r.get("max_cv", 10))[0] * 1000
    check(
        (4 if closed else 2) <= len(c) <= 128 and np.max(abs(c)) < 20000, "Incorrect curve scale or count"
    )
    check(np.min(np.linalg.norm(np.diff(c, axis=0), axis=1)) > 0.05, "Repeated control")
    pieces = []
    sides = (1, -1) if r.get("mirror") else (1,)
    for side in sides:
        label = name + (".direct" if side > 0 else ".opposite") if len(sides) == 2 else name
        used = sorted({base(k) for k in views if k.endswith("~") == (side < 0)})
        if side == -1 and len(used) < 2:
            flag(
                issues,
                "DRAFT_OPPOSITE_PENDING",
                name,
                "The mirror is a prediction until checked in actual views.",
                "REVIEW",
            )
        pieces.append(
            dict(
                name=label,
                cage_mm=c * [1.0, side, 1.0],
                role=role,
                closed=closed,
                family=r["family"],
                instance=name,
                views=used,
                confidence=status,
                source=r["source"],
            )
        )
    return pieces, stats


def run(src, request, dest, blend, proof, previous, background, blender):
    plan = read(src)
    job = read(request)
    issues = []
    cameras = job.get("cameras", {})
    if proof:
        audit = read(proof)
        check(not cameras, "Choose one camera source")
        cameras = audit.get("pose", {}).get("cameras", {})
    check(set(cameras) <= set(plan["sources"]), "Map camera keys to the actual source IDs")
    P = {name: projection(cam) for name, cam in cameras.items()}
    matrix = fold(P)
    bindings = {}
    checks = {}
    generated = []
    by_family = {}
    for row in job.get("paths", []):
        name = row.get("id", "missing-id")
        try:
            pieces, stats = build_path(row, matrix, issues)
            check(row["family"] in plan["features"], "Add a model-specific family to the inventory")
            check(all(c["name"] not in bindings for c in pieces), "Duplicate curve name")
        except (ValueError, TypeError, KeyError, np.linalg.LinAlgError) as exc:
            flag(
                issues,
                "DRAFT_SPAN",
                str(name),
                "Keep this span open during the first pass. " + str(exc),
                "REVIEW",
            )
            continue
        checks[name] = stats
        for part in pieces:
            bindings[part["name"]] = {k: part[k] for k in ("family", "instance", "role", "views")}
            generated.append(part)
    cached = (previous.parent / "draft-cache.json") if previous else None
    cache = read(cached) if cached and cached.is_file() else {}
    stamp = fingerprint(
        [file_id(p) for p in sorted(Path(__file__).resolve().parent.glob("*.py"))]
        + [str(blender), Path(blender).stat().st_mtime_ns if blender else None]
    )
    reused = False
    if blend:
        check(not generated, "A saved lines-only draft and a new build are separate inputs")
        for name, row in job.get("bindings", {}).items():
            check(
                row.get("family") in plan["features"] and row.get("role") in KINDS,
                "Unknown physical binding " + name,
            )
            bindings[name] = row
    elif generated:
        config = dest / "draft-controls.json"
        write(config, dict(curves=generated, cameras=cameras, diagnostics=checks, approved=False))
        blend = dest / "Draft.blend"
        prior_files = ["Draft.blend", "Draft.json", "native.json"]
        if (
            cache.get("engine") == stamp
            and cache.get("config") == file_id(config)
            and previous
            and all(
                (previous.parent / k).is_file() and file_id(previous.parent / k) == cache.get(k)
                for k in prior_files
            )
        ):
            for k in prior_files:
                shutil.copyfile(previous.parent / k, dest / k)
            reused = True
        else:
            background("draft_scene.py", [config, blend], None)
    geo = dict(curves={}, issues=[])
    if blend:
        if not reused:
            background("line_export.py", [dest / "native.json"], blend)
        geo = read(dest / "native.json")
        if generated:
            info = {k: file_id(dest / k) for k in prior_files}
            write(dest / "draft-cache.json", dict(info, engine=stamp, config=file_id(config)))
        issues.extend(a for a in geo["issues"] if a["code"] != "NO_LINE_CONTROLS")
    geo["projection"] = P
    for name in list(bindings):
        if name not in geo["curves"]:
            flag(
                issues,
                "DRAFT_MISSING_OBJECT",
                name,
                "Bind the real curve name from the saved draft.",
                "REVIEW",
            )
            del bindings[name]
    for name in geo["curves"]:
        if name not in bindings:
            flag(
                issues, "DRAFT_UNASSIGNED", name, "Classify the feature before detail fitting.", "REVIEW"
            )
    for node in bindings.values():
        by_family.setdefault(node["family"], set()).add(node.get("instance", node["family"]))
    groups = {}
    for k, f in plan["features"].items():
        n = len(by_family.get(k, ()))
        state = (
            "present" if n else "absent" if f.get("state") == "absent" and f.get("reason") else "unseen"
        )
        if state == "unseen":
            flag(
                issues,
                "FEATURE_UNSURVEYED",
                k,
                "Obtain a coarse spatial path or document actual absence before detail refinement.",
                "REVIEW",
            )
        groups[k] = dict(
            zone=f["zone"], state=state, title=f["description"], count=n, reason=f.get("reason")
        )
    for k, (zone, title) in CATALOG.items():
        if k not in groups:
            groups[k] = dict(zone=zone, state="unseen", title=title, count=0)
            flag(issues, "FEATURE_UNSURVEYED", k, "Restore the missing inventory slot.", "REVIEW")
    flag(
        issues,
        "DRAFT_ONLY",
        "vehicle",
        "Review complete proportions first. This preview cannot authorize any surface.",
        "REVIEW",
    )
    code = fingerprint(dict(curves=geo["curves"], poses=P, groups=groups))[:16]
    data = dict(
        status="REVIEW",
        scope="Whole-vehicle draft only",
        draft=True,
        issues=issues,
        review_id=code,
        approval_state="BLOCKED",
        groups=groups,
        bindings=bindings,
        ready_for_panel_trial=False,
    )
    data["brief"] = summarize(plan, data, geo, dest, previous)
    data["brief"]["reused_blender"] = reused
    render(plan, src.parent, geo, {}, data, dest / "review.html")
    write(dest / "report.json", data)
    return data
