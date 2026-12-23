"""Batch a coarse 3D network before detail work. One unresolved guide never stops the survey."""

from pathlib import Path
import shutil
from quality import file_id
import numpy as np
from quality import read, write, array, check, flag, projection, intersect, valid_name
from photo_data import fold, base
from vehicle_plan import CATALOG, KINDS, fingerprint, upgrade
from curve_math import fit
from line_review import render
from overview import summarize
from spatial_checks import audit_shape, audit_joins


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
        # Clicked photo marks are noisy. Measured XYZ marks deserve a closer curve, because the
        # body repeats every millimetre of a wavy guide in its reflections.
        tol = float(r.get("tol_mm", 1.5 if "marks_mm" in r else 4.0))
        check(0.1 <= tol <= 20, "Use tol_mm from 0.1 to 20")
        c = fit(p * 0.001, tol * 0.001, closed, maxcv=r.get("max_cv", 10))[0] * 1000
    check(
        (4 if closed else 2) <= len(c) <= 128 and np.max(abs(c)) < 20000, "Incorrect curve scale or count"
    )
    check(np.min(np.linalg.norm(np.diff(c, axis=0), axis=1)) > 0.05, "Repeated control")
    pieces = []
    intent = r.get("side", "paired" if r.get("mirror") else "unique")
    check(
        intent in ("positive", "negative", "paired", "across", "center", "unique"), "Unknown spatial side"
    )
    check(
        (intent == "paired") == bool(r.get("mirror")),
        "Use mirror only for paired halves, never for a full-width path or unique part",
    )
    sides = (1, -1) if r.get("mirror") else (1,)
    for side in sides:
        label = name + (".direct" if side > 0 else ".opposite") if len(sides) == 2 else name
        used = sorted({base(k) for k in views if k.endswith("~") == (side < 0)})
        visible = {}
        for oid, spans in r.get("visible", {}).items():
            if oid.endswith("~") != (side < 0):
                continue
            q = array(spans, (None, 2), name + " visibility")
            check(
                oid in matrices and len(q) and np.all((q >= 0) & (q <= 1)) and np.all(q[:, 0] < q[:, 1]),
                "Expected visible arc fractions in registered cameras",
            )
            visible[base(oid)] = q.tolist()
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
                side=intent,
                visible=visible,
                views=used,
                confidence=status,
                source=r["source"],
                **({"observed_mm": p * [1.0, side, 1.0]} if "cage_mm" not in r else {}),
            )
        )
    return pieces, stats


def run(src, request, dest, blend, proof, previous, background, blender, *, prepared=None, inspect=None):
    if prepared is None:
        plan, job, issues = read(src), read(request), []
    else:
        plan, job, issues = prepared
    upgrade(plan)
    landmarks = job.get("landmarks", {})
    cameras = job.get("cameras", {})
    if proof:
        audit = read(proof)
        if audit.get("car"):
            plan["car"] = audit["car"]
        check(not cameras, "Choose one camera source")
        cameras = audit.get("pose", {}).get("cameras", {})
        if not cameras and audit.get("views"):
            cameras = {
                k: rec["provisional_camera"]
                for k, rec in audit["views"].items()
                if "provisional_camera" in rec
            }
        check(cameras, "No usable cameras in the registration file")
        for name in cameras:
            digest = audit.get("source_hashes", {}).get(name) or audit.get("views", {}).get(name, {}).get(
                "source_sha256"
            )
            if digest:
                rec = plan["sources"][name]
                check(file_id(src.parent / rec["image"]) == digest, "The reference changed for " + name)
    check(set(cameras) <= set(plan["sources"]), "Map camera keys to the actual source IDs")
    P = {name: projection(cam) for name, cam in cameras.items()}
    if prepared is not None and job.get("affine"):
        check(not P, "Separate orthographic and perspective registration")
        P = job["affine"]
    matrix = fold(P)
    from photo_frames import independent_groups

    for group in independent_groups({k: plan["sources"][k] for k in cameras}):
        for k in group[1:]:
            matrix.pop(k, None)
            matrix.pop(k + "~", None)
            flag(
                issues,
                "REPEATED_EXPOSURE",
                k,
                "Display only. Another crop supplies no extra parallax.",
                "REVIEW",
            )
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
            bindings[part["name"]] = {
                k: part[k] for k in ("family", "instance", "role", "views", "side", "visible")
            }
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
    elif generated or landmarks:
        config = dest / "draft-controls.json"
        orthos = {k: dict(P=M, size=plan["sources"][k]["size"]) for k, M in job.get("affine", {}).items()}
        write(
            config,
            dict(
                curves=generated,
                cameras=cameras,
                orthographic=orthos,
                diagnostics=checks,
                landmarks=landmarks,
                approved=False,
            ),
        )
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
            background("draft_scene.py", [config, blend, dest / "native.json"], None)
    geo = dict(curves={}, issues=[])
    if blend:
        if not reused and not (dest / "native.json").is_file():
            background("line_export.py", [dest / "native.json"], blend)
        geo = read(dest / "native.json")
        if generated or landmarks:
            info = {k: file_id(dest / k) for k in prior_files}
            write(dest / "draft-cache.json", dict(info, engine=stamp, config=file_id(config)))
        issues.extend(a for a in geo["issues"] if a["code"] != "NO_LINE_CONTROLS")
    geo["projection"] = P
    geo["landmarks"] = landmarks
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
    shapes = audit_shape(geo["curves"], bindings, issues)
    from flowline import audit

    audit({n: (c["points_mm"], c["cyclic"]) for n, c in geo["curves"].items() if bindings.get(n, {}).get("role") != "section"}, issues,
          over={n for n, b in bindings.items() if b.get("role") == "shut"})
    from corner_watch import candidates, focus_rows

    local = candidates(geo["curves"], generated, bindings, issues)
    write(
        dest / "corner-candidates.json",
        dict(
            scope="Locations to measure. These shape signals do not classify the physical corner.",
            candidates=local,
        ),
    )
    joins = audit_joins(geo["curves"], job.get("joins", []), issues)
    from review_tables import guides

    guides(dest, shapes, joins, bindings, geo)
    write(
        dest / "spatial.json",
        dict(
            shapes=shapes,
            joins=joins,
            scope="Saved spatial paths and declared joints. Inspect small turns, gaps and crossings before refining.",
        ),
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
    code = fingerprint(dict(curves=geo["curves"], poses=P, groups=groups, landmarks=landmarks))[:16]
    data = dict(
        status="REVIEW",
        scope="Whole-vehicle draft only",
        draft=True,
        issues=issues,
        review_id=code,
        focus=focus_rows(local),
        approval_state="BLOCKED",
        groups=groups,
        bindings=bindings,
        ready_for_panel_trial=False,
    )
    data["brief"] = summarize(plan, data, geo, dest, previous)
    data["brief"]["reused_blender"] = reused
    if local:
        data["brief"]["corners"] = dict(count=len(local), inspect=[r["curve"] for r in local[:3]])
    subd = geo.get("subdivision", {})
    if subd.get("count"):
        data["brief"]["subd"] = dict(curves=subd["count"], peak_mm=round(float(subd["peak_mm"]), 5))
    if joins:
        data["brief"]["joins"] = dict(
            count=len(joins),
            review=sum(j["needs_review"] for j in joins),
            peak_mm=round(float(joins[0]["gap_mm"]), 3),
        )
    if prepared is not None:
        data["brief"]["landmarks"] = len(landmarks)
        data["brief"]["poses"] = len(P)
        data["brief"]["next"] = "Inspect whole vehicle, repair high-impact gaps and run " + (
            "drawings." if job.get("affine") else "photos."
        )
    if inspect and geo["curves"]:
        inspect(plan, geo, data)
    for rec in plan["sources"].values():
        if rec.get("image"):
            rec["image"] = str((src.parent / rec["image"]).resolve())
    write(
        dest / "draft-plan.json",
        dict(car=plan.get("car"), sources=plan["sources"], projection=geo["projection"]),
    )
    render(plan, src.parent, geo, {}, data, dest / "review.html")
    write(dest / "report.json", data)
    return data
