"""Fast unapproved survey using observed 3D points and ordered tracks. No shell or approval route."""

from pathlib import Path
import copy
import cv2 as cv
import numpy as np
import lens
import draft
from photo_data import base, fold, lens_correction, load_image
from photo_preflight import normalize, brief, part_error
from quality import read, write, flag, check, projection, intersect, file_id, valid_name
from vehicle_plan import template, fingerprint
from rim_samples import measure


def _wheel(raw, car, frame, correct):
    w, h = raw["size"]
    if not raw.get("wheels"):
        check(frame is not None, "Wheel proposals require the source image")
        raw["wheels"] = []
        for axle in ("front", "rear"):
            seed = raw["wheel_seeds"][axle]
            x, y, r = seed["hint"]
            m = measure(
                frame, [*correct([x, y]), r], seed.get("polarity", 1), seed.get("cap_mode", "assist")
            )
            check(
                len(m["rim"]) >= 5 and "AMBIGUOUS_LIP" not in m["alerts"],
                axle + " rim needs manual metal samples",
            )
            raw["wheels"].append(
                dict(
                    axle=axle,
                    hub=m["hub"],
                    rim=m["rim"],
                    **{k: seed[k] for k in ("steer_deg", "camber_deg") if k in seed},
                )
            )
    else:
        for wh in raw["wheels"]:
            for k in ("hub", "rim", "tyre"):
                if wh.get(k):
                    wh[k] = correct(wh[k])
    for k in ("anchors", "checks", "body_xyxy"):
        raw.pop(k, None)
    check(
        raw.get("steering") in ("straight", "measured"),
        "Unknown steering. Use a verified straight view or body landmarks.",
    )
    check(
        raw.get("steering") != "measured"
        or any("steer_deg" in v and v.get("axle", "front") == "front" for v in raw["wheels"]),
        "Missing steering angle",
    )
    v = lens.setup(car, raw, w, h)
    check(all(len(a["rim_px"]) >= 5 for a in v["near"]), "Supply broad rim observations on both axles")
    seeds = lens.conic_seeds(v)
    check(seeds, "Cannot initialize two measured rims")
    # Bounded local estimate. The independent final solve retains all its starts.
    q, stats = lens.solve(car, v, False, seeds[0])
    scale = max(1.0, w / 1000.0)
    err = lens.error(q, v, False)
    check(stats["converged"] and np.sqrt(np.mean(err**2)) <= 5 * scale, "Bad wheel support")
    check(
        "fixed_f" in v or 0.31 < np.exp(q[6]) < 7.9,
        "Focal search limit. Reclassify as a supplemental view.",
    )
    return dict(lens.camera(q, v), status="REVIEW", estimate_only=True)


def _anchors(cameras, photos, tracks, corrected, issues):
    # Additional views never supply observations for each other's initialization.
    core = fold({k: projection(c) for k, c in cameras.items()})
    for key, raw in photos.items():
        if key in cameras or raw.get("registration") != "landmarks" or key not in corrected:
            continue
        try:
            rows = [[*a[:3], *corrected[key](a[3:])] for a in raw.get("anchors", [])]
            for track in tracks.values():
                if track["role"] != "tie":
                    continue
                obs = track["observations"]
                used = {k: v for k, v in obs.items() if k in core}
                if len({base(k) for k in used}) < 2 or not any(k in obs for k in (key, key + "~")):
                    continue
                try:
                    x, m = intersect(core, used)
                except (ValueError, np.linalg.LinAlgError):
                    continue
                if m["angle_deg"] < 10 or max(m["errors_px"].values()) > 6:
                    continue
                for k, s in [(key, 1), (key + "~", -1)]:
                    if k in obs:
                        rows.append([*(x * [1, s, 1]), *obs[k]])
            check(len(rows) >= 6, "Not enough shared physical anchors for a supplementary pose")
            from cabin import camera_fit

            w, h = raw["size"]
            view, q, stats = camera_fit(
                np.array(rows, float),
                dict(raw, lens_model="pinhole"),
                w,
                h,
                [],
                key,
                dict(noise_px=1, max_focal_fraction=0.055),
            )
            pred = lens.pixel(lens.matrix(q, view), np.array(rows)[:, :3])
            check(
                np.median(np.linalg.norm(pred - np.array(rows)[:, 3:], axis=1)) <= max(5, w * 0.005),
                "Poorly supported body pose",
            )
            cameras[key] = dict(lens.camera(q, view), status="REVIEW", estimate_only=True)
        except (ValueError, cv.error, np.linalg.LinAlgError) as exc:
            flag(issues, "FIRSTPASS_VIEW", key, str(exc), "REVIEW")


def named_paths(case, tracks, cameras, issues):
    """Build only uninterrupted runs. A missing depth observation splits a path."""
    rows = case.get("draft_paths") or case.get("rails", [])
    output = []
    for item in rows:
        name = item.get("id", "missing-id")
        if not item.get("family"):
            flag(
                issues,
                "DRAFT_FAMILY",
                name,
                "Assign this physical rail to a vehicle feature family.",
                "REVIEW",
            )
            continue
        if "marks_mm" in item or "cage_mm" in item:
            output.append(item)
            continue
        role = item.get("type") or {
            "parting": "shut",
            "glass": "glass",
            "section": "section",
            "lamp": "assembly",
            "panel": "trim",
        }.get(item.get("kind"))
        source = item.get("source") or item.get("provenance")
        segments = [[]]
        for tid in item.get("points", []):
            row = tracks.get(tid, {})
            obs = {}
            if row.get("role") in ("rail", "tie", "junction"):
                for oid, p in row.get("observations", {}).items():
                    k = base(oid)
                    if k not in cameras:
                        continue
                    if part_error(item, case["photos"][k], case.get("target_parts", {})):
                        flag(
                            issues,
                            "DRAFT_TRIM",
                            name + "/" + k,
                            "Excluded conflicting trim from the rough path.",
                            "REVIEW",
                        )
                        continue
                    obs[oid] = p
            if len({base(k) for k in obs}) < 2:
                flag(
                    issues,
                    "DRAFT_BREAK",
                    name + "/" + str(tid),
                    "Unresolved mark or reserved check. Do not bridge it.",
                    "REVIEW",
                )
                segments.append([])
            else:
                segments[-1].append((tid, obs))
        closed = bool(item.get("closed"))
        if closed and len(segments) > 1:
            segments = [segments[-1] + segments[0]] + segments[1:-1]
            closed = False
        for index, chain in enumerate(segments):
            if len(chain) < (4 if closed else 2):
                continue
            suffix = (
                ""
                if len(segments) == 1 and closed == bool(item.get("closed"))
                else "-run" + str(index + 1)
            )
            output.append(
                dict(
                    item,
                    id=name + suffix,
                    type=role,
                    source=source,
                    marks=[obs for tid, obs in chain],
                    run_ids=[tid for tid, obs in chain],
                    closed=closed,
                )
            )
    return output


def _cached(proof, source, cfg):
    if not proof:
        return {}
    previous = read(proof)
    if previous.get("pose"):
        check(
            previous.get("project_sha256") == file_id(source),
            "Stale registration. Use the same measured case or omit --registration.",
        )
        poses = previous["pose"]["cameras"]
    else:
        check(
            "views" in previous and (proof.parent / "draft.json").is_file(),
            "Use a photos audit or a rimhint report with its draft",
        )
        prior = read(proof.parent / "draft.json")
        check(prior["car"] == cfg["car"], "Wheel measurements changed. Omit --registration.")
        poses = {}
        for key, raw in cfg["photos"].items():
            cam = previous["views"].get(key, {}).get("provisional_camera")
            old = prior["photos"].get(key)
            if (
                cam
                and old
                and all(
                    raw.get(k) == old.get(k)
                    for k in ("size", "side", "principal", "f_px", "distortion", "wheels", "steering")
                )
            ):
                poses[key] = cam
    result = {}
    for k, c in poses.items():
        if k not in cfg["photos"]:
            continue
        raw = cfg["photos"][k]
        src = previous.get("source_hashes", {}).get(k) or previous.get("views", {}).get(k, {}).get(
            "source_sha256"
        )
        if raw.get("image"):
            check(src and file_id(source.parent / raw["image"]) == src, "Stale camera source " + k)
        check([c["width"], c["height"]] == raw["size"], "Changed image size " + k)
        if not raw.get("f_px") and not 0.31 < c["f_px"] / c["width"] < 7.9:
            continue
        result[k] = dict(c, status="REVIEW", estimate_only=True)
    return result


def selected(case, supplement):
    """Let the agent keep a small measurement file and reuse the survey instead of rewriting camera JSON."""
    if supplement.get("car"):
        case["car"] = supplement["car"]
    if supplement.get("views"):
        views = {}
        for name, settings in supplement["views"].items():
            check(
                name in case["photos"] and isinstance(settings, dict),
                "Unknown survey camera or view override " + name,
            )
            check(
                not set(settings)
                & {"source_sha256", "image", "size", "exposure_id", "axle_candidates", "mirrored"},
                "Preserve original exposure and image identities",
            )
            views[name] = dict(case["photos"][name], **settings)
        case["photos"] = views
    if supplement.get("tracks"):
        case.setdefault("tracks", {}).update(supplement["tracks"])
    for key in ("vehicle", "variant", "target_parts", "pair_order"):
        if key in supplement:
            case[key] = supplement[key]
    for item in supplement.get("paths", []):
        if not item.get("marks"):
            continue
        check(
            not any(k in item for k in ("points", "cage_mm", "marks_mm")),
            "Choose named track IDs, spatial marks or observations for each path",
        )
        item["points"] = []
        for index, mark in enumerate(item.pop("marks")):
            name = item["id"] + ".p" + str(index)
            check(name not in case.setdefault("tracks", {}), "Duplicate generated track " + name)
            item["points"].append(name)
            case["tracks"][name] = dict(
                role="rail",
                observations=mark,
                **{k: item[k] for k in ("part", "part_version") if k in item},
            )
    return case


def run(src, request, dest, blend, proof, previous, background, blender, *, inspect=None):
    case = read(src)
    supplement = read(request) if request else {}
    check(
        not (
            proof
            and any(supplement.get(k) for k in ("tracks", "views", "car", "target_parts", "pair_order"))
        ),
        "Do not change registration inputs while importing a pose",
    )
    case = selected(case, supplement)
    check(case.get("mode") != "cabin", "Use cabin registration for interiors.")
    cfg, issues = normalize(case, src.parent, "firstpass")
    # Repeated photographs and mismatched trim may be isolated during a DRAFT.
    # The production photos path rejects them before a solve.
    rejected = set()
    for i in issues:
        if i["code"] == "REPEATED_EXPOSURE":
            rejected.update(i["views"][1:])
    # A broken view is never interpreted or repaired silently. Isolate it in
    # a draft only, retaining the complete preflight and the valid observations.
    view_errors = set()
    for k in cfg.get("photos", {}) if isinstance(cfg.get("photos"), dict) else []:
        prefix = "photos." + k
        for idx, i in enumerate(issues):
            if i["severity"] == "FAIL" and (i["where"] == prefix or i["where"].startswith(prefix + ".")):
                rejected.add(k)
                view_errors.add(idx)
    isolated = {
        "REPEATED_EXPOSURE",
        "PART_CONFLICT",
        "PIXEL_SHAPE",
        "PIXEL_BOUNDS",
        "UNKNOWN_VIEW",
        "EMPTY_MARKS",
        "SIDE_FIELDS",
        "EXCLUDED_SOURCE",
    }
    fatal = [
        i
        for idx, i in enumerate(issues)
        if i["severity"] == "FAIL" and idx not in view_errors and i["code"] not in isolated
    ]
    pre = dict(
        status="FAIL" if fatal else "REVIEW",
        issues=list(issues),
        scope="Provisional survey input",
        ready_for_panel_trial=False,
        brief=brief(issues),
    )
    write(dest / "preflight.json", pre)
    if fatal:
        return pre
    for i in issues:
        if i["severity"] == "FAIL":
            i.update(isolated=True, severity="REVIEW")
    photos = cfg["photos"]
    tracks = cfg.get("tracks", {})
    plan = template(photos)
    plan["car"] = cfg.get("car")
    for k in rejected:
        photos[k]["decision"] = "exclude"
    plan.update(
        vehicle=cfg.get("vehicle"),
        variant=cfg.get("variant"),
        review_note="임시 카메라와 관측점으로 만든 첫 초안 · 검증점과 면 생성은 잠금 상태",
    )
    if request:
        if "features" in supplement:
            plan["features"].update(supplement["features"])
            plan["vehicle"] = supplement.get("vehicle") or plan["vehicle"]
            plan["variant"] = supplement.get("variant") or plan["variant"]
        if "paths" in supplement:
            cfg["draft_paths"] = supplement["paths"]
        if "joins" in supplement:
            cfg["draft_joins"] = supplement["joins"]
    saved = _cached(proof, src, cfg)
    cameras, corrected, choices = {}, {}, {}
    memo = {}
    stamp = fingerprint(
        [
            file_id(Path(__file__).with_name(v + ".py"))
            for v in ("first_pass", "lens", "photo_data", "rim_samples", "photo_frames", "axle_hints")
        ]
    )
    if previous and (previous.parent / "rough-poses.json").exists():
        memo = read(previous.parent / "rough-poses.json").get("per_view", {})
    for k, v in photos.items():
        if k in rejected or v.get("mirrored") or v.get("decision") == "exclude":
            flag(
                issues,
                "FIRSTPASS_EXCLUDED",
                k,
                "Repeated, excluded or mirrored exposure. Keep for visual review only.",
                "REVIEW",
            )
            continue
        try:
            raw = copy.deepcopy(v)
            im, w, h = load_image(raw, src.parent)
            digest = file_id(src.parent / raw["image"]) if im is not None else None
            check(raw.get("source_sha256", digest) == digest, "Source changed")
            if (
                raw.get("page_candidate")
                and raw.get("frame") == "unknown"
                and "principal" not in raw
                and raw.get("distortion") is None
            ):
                raw["principal"] = raw["page_candidate"]["center_px"]
                flag(
                    issues,
                    "FIRSTPASS_INSET",
                    k,
                    "Testing the page inset center only. This does not establish the optical principal point.",
                    "REVIEW",
                )
            frame, fix = lens_correction(raw, im, w, h)
            corrected[k] = fix
            stamp_in = fingerprint(
                [
                    stamp,
                    digest,
                    cfg.get("car"),
                    {a: b for a, b in raw.items() if a not in ("checks", "anchors", "image")},
                ]
            )
            past = memo.get(k, {})
            if k in saved:
                camera = saved[k]
                method = "registered_estimate"
            elif raw.get("registration") == "landmarks":
                photos[k] = raw
                continue
            elif (
                past.get("key") == stamp_in
                and past.get("method") in ("wheel", "cached_wheel")
                and past.get("digest") == fingerprint(past.get("initial_camera", past["camera"]))
            ):
                camera = past.get("initial_camera", past["camera"])
                method = "cached_wheel"
            else:
                if raw.get("axle_pick"):
                    from axle_hints import estimate

                    camera = estimate(raw, cfg["car"], fix)
                else:
                    camera = _wheel(raw, cfg["car"], frame, fix)
                method = "wheel"
            if camera.get("axle_hypothesis"):
                flag(
                    issues,
                    "AXLE_POSE_ESTIMATE",
                    k,
                    "Approximate view only. Measure the lip, cap, steering, crop and unused datums before accepting any shape.",
                    "REVIEW",
                )
            projection(camera)
            cameras[k] = camera
            choices[k] = dict(method=method, key=stamp_in, camera=camera, digest=fingerprint(camera))
        except (ValueError, cv.error, KeyError, IndexError, np.linalg.LinAlgError) as e:
            flag(
                issues,
                "FIRSTPASS_VIEW",
                k,
                "Collect additional landmarks or a different oblique. " + str(e),
                "REVIEW",
            )
    for tid, track in tracks.items():
        obs = track["observations"]
        track["observations"] = {
            oid: corrected[base(oid)](xy)
            for oid, xy in obs.items()
            if base(oid) in corrected
            and not part_error(track, photos[base(oid)], cfg.get("target_parts", {}))
            and base(oid) not in track.get("exclude", [])
        }
    if any(c.get("axle_hypothesis") for c in cameras.values()):
        from axle_hints import align

        try:
            updated = align(photos, cameras, tracks, cfg["car"])
            for name, cam in updated.items():
                cameras[name] = cam
                choices[name].update(initial_camera=choices[name]["camera"], camera=cam)
        except (ValueError, np.linalg.LinAlgError, cv.error):
            flag(
                issues,
                "FIRSTPASS_TIES",
                "views",
                "Insufficient independent ties. Use the coarse camera hypotheses only.",
                "REVIEW",
            )
    _anchors(cameras, photos, tracks, corrected, issues)
    for k, c in cameras.items():
        if k not in choices:
            choices[k] = dict(method="supplementary", camera=c)
    P = fold({k: projection(c) for k, c in cameras.items()})
    points = {}
    if len(cameras) >= 3:
        from click_votes import tracks as compare_views

        # Rough poses are loose, so only a gross disagreement is reported here.
        width = float(np.median([c["width"] for c in cameras.values()]))
        fitted = {n: r for n, r in tracks.items() if r["role"] in ("tie", "rail", "junction")}
        compare_views(P, fitted, issues, limit=max(6.0, 0.006 * width))
    for name, r in tracks.items():
        if r["role"] not in ("tie", "rail", "junction"):
            continue
        obs = {k: v for k, v in r["observations"].items() if k in P}
        if len({base(k) for k in obs}) < 2:
            continue
        try:
            valid_name(name)
            xyz, info = intersect(P, obs)
            if (
                np.max(abs(xyz)) > 20
                or info["angle_deg"] < 3
                or info["sigma_mm"] > 80
                or any(
                    e > max(12, 0.01 * cameras[base(oid)]["width"])
                    for oid, e in info["errors_px"].items()
                )
            ):
                flag(
                    issues,
                    "FIRSTPASS_DEPTH",
                    name,
                    "Too uncertain for a spatial connection. Retain the break and add another angle.",
                    "REVIEW",
                    diagnostics=info,
                )
                continue
            points[name] = dict(
                xyz_mm=1000 * xyz,
                weak=bool(
                    info["angle_deg"] < 14 or info["sigma_mm"] > 15 or max(info["errors_px"].values()) > 6
                ),
                views=list(obs),
                **info,
            )
        except (ValueError, np.linalg.LinAlgError):
            flag(
                issues,
                "FIRSTPASS_DEPTH",
                name,
                "Insufficient baseline. Preserve the unresolved landmark.",
                "REVIEW",
            )
    usable = {
        n: {**t, "observations": t["observations"] if n in points else {}} for n, t in tracks.items()
    }
    paths = named_paths(cfg, usable, cameras, issues)
    if not paths:
        flag(
            issues,
            "ORDER_PATHS",
            "draft_paths",
            "Supply ordered physical track IDs for the full set. Individual points are not curves.",
            "REVIEW",
        )
    write(
        dest / "rough-poses.json",
        dict(status="REVIEW", per_view=choices, landmarks=points, ready_for_panel_trial=False),
    )
    from spatial_checks import shared_joins

    job = dict(
        cameras=cameras,
        landmarks=points,
        paths=paths,
        joins=cfg.get("draft_joins", []) + shared_joins(paths),
    )
    return draft.run(
        src,
        None,
        dest,
        None,
        None,
        previous,
        background,
        blender,
        prepared=(plan, job, issues),
        inspect=inspect,
    )
