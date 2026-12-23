"""Whole-vehicle guide review for a build with openly disclosed estimates.

The measured route (lines) needs every boundary verified. Ordinary photographs rarely allow
that, so this route separates errors that must be fixed from unknowns a user may accept.
It never reports PASS and never turns an estimate into a measurement.
"""

from collections import defaultdict
from fnmatch import fnmatchcase
import numpy as np
from quality import array, check, file_id, flag, project, read, write
from flowline import audit, excuses
from spatial_checks import audit_joins, audit_shape, physical_side
from vehicle_plan import BOTH, CATALOG, KINDS, fingerprint

SCOPE = "Estimated vehicle guide checkpoint"
WAITING = "AWAITING_ESTIMATE"

# A car cannot be proportioned without these. Everything else may be deferred with a reason.
CORE = {
    "hood",
    "headlamp",
    "front_bumper",
    "doors",
    "side_glass",
    "front_arch",
    "rear_arch",
    "rocker",
    "rear_glass",
    "deck",
    "tail_lamp",
    "rear_bumper",
    "windscreen",
    "roof",
    "longitudinal",
    "cross_sections",
}
PAIRS = (".direct", ".opposite", ".L", ".R", ".Yp", ".Yn")
# Defects in the file or its proportions. A user decision cannot waive any of them.
BLOCKING = {
    "SURFACE_BEFORE_LINES",
    "LINE_READ",
    "NO_LINES",
    "POLY_ONLY",
    "UNVERIFIED_EDGES",
    "MIRROR_CROSSING",
    "GUIDE_WRONG_SIDE",
    "DRAFT_COLLAPSE",
    "DRAFT_LOOP_GAP",
}
SKIP = {
    "DRAFT_ONLY",
    "FEATURE_UNSURVEYED",
    "NO_LINE_CONTROLS",
    "DRAFT_UNASSIGNED",
    "SPOT_ONLY",
    "SPOT_RESIDUAL",
    "SPOT_FULL_SPAN",
    # Judged again on the actual curves below. The softer note of the draft must not hide that verdict.
    "WAVY_LINE",
    "NIBBLED_LINE",
    "NOT_MIRRORED",
}
KOREAN = {
    "LINE_EXCEPTION": "실차가 원래 그렇다고 보고 굴곡을 남긴 선",
    "ESTIMATED_CURVE": "사진 대조점이 없는 선",
    "WEAK_DRAFT_DEPTH": "깊이 근거가 약한 선",
    "DRAFT_OPPOSITE_PENDING": "반대편을 대칭으로 추정한 선",
    "DEFERRED_FEATURE": "아직 그리지 않은 부위",
    "KNOWN_UNKNOWN": "미확정으로 남긴 내용",
    "HELD_OUTLIER": "사진과 크게 어긋난 지점",
    "JUNCTION_GAP": "벌어진 접점",
    "DRAFT_SPAN": "위치를 구하지 못한 구간",
    "HELD_INDEPENDENCE": "검증 사진의 독립성 미확인",
    "DRAFT_ROUNDING": "측정점 사이를 부드럽게 이은 선",
    "DRAFT_SELF_RETURN": "선이 되돌아오거나 거의 겹친 곳",
    "DRAFT_TURN": "급하게 꺾인 곳",
    "DRAFT_BREAK": "방향이 끊긴 곳",
    "DRAFT_SUBD": "섭디 결과와 다른 선",
    "DRAFT_TRIM": "가려진 범위가 불확실한 선",
    "DRAFT_JUNCTION": "확인되지 않은 접점",
    "CORNER_MISMATCH": "모서리 모양이 다른 곳",
    "CORNER_UNRESOLVED": "각과 라운드를 구분하지 못한 곳",
    "REPEATED_EXPOSURE": "같은 촬영본이라 근거에서 뺀 사진",
    "NOSE_OR_TAIL_SHORT": "제원보다 짧게 나온 앞뒤 끝",
    "CLICK_FLAT": "경계가 없는 곳을 찍은 점",
    "CLICK_SUSPECT": "잘못 찍었을 가능성이 있는 점",
    "CLICK_UNCONFIRMED": "비교할 점이 부족해 확인이 필요한 점",
    "CURVE_SUSPECT": "사진 여러 점과 어긋난 선",
    "TRACK_DISAGREES": "사진끼리 맞지 않는 기준점",
    "EDITED_AFTER_DRAFT": "초안 이후 직접 고친 파일",
    "LINE_RULE_UNUSED": "쓰이지 않은 분류 규칙",
}
# Share of the projected vehicle size, so a smaller copy of a photo cannot look better.
LIMITS = dict(median=0.005, worst=0.03, samples=12, views=2)


def pair_name(name):
    return next((name[: -len(s)] for s in PAIRS if name.endswith(s)), None)


def classify(name, tag, rules):
    """Explicit mapping first, then the tags saved by draft. No guess from a curve's position."""
    row = {k: v for k, v in dict(tag).items() if v}
    hits = [k for k in rules if fnmatchcase(name, k)]
    if hits:
        # The longest pattern is the most specific one.
        row.update(rules[max(hits, key=len)])
    base = pair_name(name)
    row.setdefault("instance", base or name)
    row.setdefault("side", "paired" if base else "unique")
    return row


def bind(curves, tags, rules, issues):
    bindings = {}
    for name in curves:
        row = classify(name, tags.get(name, {}), rules)
        # Model-specific families are welcome. A misspelled core family stays visibly unsurveyed.
        if not row.get("family") or row.get("role") not in KINDS:
            flag(
                issues,
                "LINE_UNCLASSIFIED",
                name,
                "Map this curve in lines with a glob, a family and a role, or supply bindings.",
            )
            continue
        bindings[name] = {k: row[k] for k in ("family", "role", "instance", "side")}
        bindings[name].update(views=[], evidence=row.get("evidence", "estimated"), basis="estimated")
    for pattern in rules:
        if not any(fnmatchcase(n, pattern) for n in curves):
            flag(issues, "LINE_RULE_UNUSED", pattern, "Correct the pattern or remove it.", "REVIEW")
    return bindings


def coverage(spec, curves, bindings, issues):
    groups = {}
    absent, deferred = spec.get("absent", {}), spec.get("deferred", {})
    check(not (set(absent) | set(deferred)) - set(CATALOG), "Use catalog families in absent and deferred")
    for family, (zone, title) in CATALOG.items():
        mine = [n for n, b in bindings.items() if b["family"] == family]
        reason = absent.get(family) or deferred.get(family)
        state = (
            "present" if mine else "absent" if absent.get(family) else "deferred" if reason else "unseen"
        )
        if mine and reason:
            flag(issues, "FEATURE_CONFLICT", family, "This family has curves. Remove the exclusion.")
        if state == "unseen" or (state != "present" and zone == "form"):
            flag(
                issues,
                "FEATURE_UNSURVEYED",
                family,
                "Draw a coarse curve, or give a reason in absent or deferred.",
            )
        elif state == "deferred" and family in CORE:
            flag(issues, "CORE_FEATURE_MISSING", family, "The proportions depend on this boundary. Draw it.")
        elif state == "deferred":
            flag(issues, "DEFERRED_FEATURE", family, str(reason), "REVIEW")
        if mine and family in BOTH:
            sides = {physical_side(curves[n]["points_mm"]) for n in mine}
            if "across" not in sides and not {"negative", "positive"} <= sides:
                flag(issues, "MISSING_BANK", family, "Draw both physical sides of the vehicle.")
        groups[family] = dict(
            zone=zone,
            title=title,
            state=state,
            reason=reason,
            count=len({bindings[n]["instance"] for n in mine}),
        )
    for family in sorted({b["family"] for b in bindings.values()} - set(CATALOG)):
        groups[family] = dict(
            zone="additional",
            title=family,
            state="present",
            reason=None,
            count=len({b["instance"] for b in bindings.values() if b["family"] == family}),
        )
    return groups


def envelope(spec, curves, bindings, issues):
    """Published dimensions are the cheapest guard against a badly posed camera."""
    car = spec.get("car") or {}
    if not all(car.get(k) for k in ("length", "width", "height")) or not car.get("source"):
        flag(issues, "CAR_SIZE_MISSING", "car", "Supply length, width, height in mm and their source.")
        return None
    size = array([car[k] for k in ("length", "width", "height")], (3,), "car size")
    check(np.all(size > 500) and np.all(size < 20000), "Use vehicle dimensions in mm")
    skip = spec.get("exclude_box", [])
    pts = [
        curves[n]["points_mm"] for n in bindings if not any(fnmatchcase(n, pattern) for pattern in skip)
    ]
    if not pts:
        return None
    p = np.vstack(pts)
    lo, hi = p.min(axis=0), p.max(axis=0)
    # Ground is Z=0. Roof rails and antennas make published heights the loosest datum.
    actual = np.array([hi[0] - lo[0], hi[1] - lo[1], hi[2]])
    over, short = np.maximum(size * 0.01, 15), size * [0.03, 0.03, 0.06]
    rows = {}
    for i, axis in enumerate(("length", "width", "height")):
        delta = float(actual[i] - size[i])
        rows[axis] = dict(guides_mm=float(actual[i]), published_mm=float(size[i]), delta_mm=delta)
        if axis == "length" and -short[i] <= delta < -max(20, size[i] * 0.007):
            flag(
                issues,
                "NOSE_OR_TAIL_SHORT",
                axis,
                "Compare the centre profile of both bumpers with the outline in a side photo. Horizontal lines there have weak depth.",
                "REVIEW",
                mm=rows[axis],
            )
        if delta > over[i] or delta < -short[i]:
            flag(
                issues,
                "PROPORTION_MISMATCH",
                axis,
                "Correct scale or placement. If a mirror, antenna or rail sets this limit, list it in exclude_box.",
                mm=rows[axis],
                extreme=max(
                    (n for n in bindings if not any(fnmatchcase(n, k) for k in skip)),
                    key=lambda n: float(np.abs(np.asarray(curves[n]["points_mm"])[:, i]).max()),
                ),
            )
    center = float((lo[1] + hi[1]) / 2)
    rows["center_y_mm"] = center
    if abs(center) > max(20, size[1] * 0.015):
        flag(issues, "CENTERLINE_SHIFT", "width", "Place the center plane at Y=0.", mm=center)
    return rows


def held(report, blend, curves, bindings, training, known, issues):
    """Photos kept out of the fit must agree at vehicle scale. Residuals stay visible."""
    if not report:
        flag(issues, "HELD_PHOTOS_MISSING", "photos", "Run spotcheck on photos that were not fitted.")
        return None
    if report.get("blend_sha256") != file_id(blend) or not report.get("spotcheck"):
        flag(issues, "HELD_STALE", "photos", "Repeat spotcheck on this exact Blender file.")
        return None
    broken = {i["where"] for i in report["issues"] if i["code"] in ("SPOT_POSE_ERROR", "SPOT_CAMERA")}
    if not known:
        flag(
            issues,
            "HELD_INDEPENDENCE",
            "photos",
            "The fitted photo list is not linked. State whether these views were used in the fit.",
            "REVIEW",
        )
    cloud = np.vstack([np.asarray(curves[n]["points_mm"]) for n in curves]) / 1000
    spans = {}
    for key, view in report["views"].items():
        if key in training or key in broken:
            continue
        P = np.asarray(view["projection"], float)
        front = cloud[cloud @ P[2, :3] + P[2, 3] > 0.1]
        if len(front) > 2:
            uv = project(P, front)
            # Clip to the raster. A cropped close-up must not inflate the reference length.
            uv = np.clip(uv, 0, view["size"])
            spans[key] = float(np.linalg.norm(np.ptp(uv, axis=0)))
    rows = [
        dict(id=k, curve=r["curve"], view=r["view"], px=r["error_px"], share=r["error_px"] / spans[r["view"]])
        for k, r in report["samples"].items()
        if spans.get(r["view"], 0) > 50 and r["curve"] in bindings
    ]
    views = {r["view"] for r in rows}
    if len(rows) < LIMITS["samples"] or len(views) < LIMITS["views"]:
        flag(
            issues,
            "HELD_TOO_FEW",
            "photos",
            f"Supply at least {LIMITS['samples']} points over {LIMITS['views']} unfitted photos.",
            count=len(rows),
            views=len(views),
        )
    if not rows:
        return None
    share = np.array([r["share"] for r in rows])
    rows.sort(key=lambda r: -r["share"])
    if np.median(share) > LIMITS["median"]:
        flag(
            issues,
            "HELD_SHAPE_MISS",
            "photos",
            "The whole vehicle misses the unfitted photos. Repair the cameras or the scale first.",
            median_percent=float(np.median(share) * 100),
        )
    for r in rows:
        if r["share"] > LIMITS["worst"]:
            flag(
                issues,
                "HELD_POINT_MISS",
                r["id"],
                "Open the click at full size, then correct the click or the curve.",
                percent=r["share"] * 100,
                curve=r["curve"],
            )
        elif r["share"] > LIMITS["worst"] / 3:
            flag(
                issues,
                "HELD_OUTLIER",
                r["id"],
                f"{r['curve']} is {r['px']:.1f} px away.",
                "REVIEW",
                percent=r["share"] * 100,
            )
        bindings[r["curve"]]["views"] = sorted({*bindings[r["curve"]]["views"], r["view"]})
    return dict(
        points=len(rows),
        views=len(views),
        median_percent=float(np.median(share) * 100),
        worst_percent=float(share.max() * 100),
        median_px=float(np.median([r["px"] for r in rows])),
        worst=rows[:5],
    )


def disclose(issues):
    """One stable, readable list. The user accepts this list and nothing beyond it."""
    by = defaultdict(list)
    for i in issues:
        if i["severity"] == "REVIEW" and str(i["where"]) not in by[i["code"]]:
            by[i["code"]].append(str(i["where"]))
    order = list(KOREAN)
    rows = [
        dict(code=k, label=KOREAN.get(k, k), count=len(v), where=sorted(v))
        for k, v in sorted(by.items(), key=lambda e: (order.index(e[0]) if e[0] in order else 99, e[0]))
    ]
    return rows


def question(spec, rows, data):
    lines = [f"3D 선 검토 {data['review_id']} · {spec.get('vehicle')} · 선 {data['brief']['curves']}개"]
    size = data["proportions"]
    if size:
        names = dict(length="전장", width="전폭", height="전고")
        lines.append(
            "제원과의 차이 "
            + ", ".join(f"{names[k]} {size[k]['delta_mm']:+.0f}mm" for k in ("length", "width", "height"))
        )
    h = data["held"]
    if h:
        lines.append(
            f"검증 사진 {h['views']}장, {h['points']}점 · 차체 크기 대비 중앙값 {h['median_percent']:.2f}%,"
            f" 최대 {h['worst_percent']:.2f}%"
        )
    lines.append("추정이 포함된 항목")
    for r in rows:
        sample = ", ".join(r["where"][:3]) + (" 등" if r["count"] > 3 else "")
        lines.append(f"- {r['label']} {r['count']}곳 ({sample})")
    lines.append("이 추정을 포함한 상태로 차체 면을 만들까요?")
    return "\n".join(lines)


def run(src, dst, previous, background):
    from line_review import render
    from overview import summarize

    spec = read(src)
    known = {
        "vehicle", "variant", "car", "draft", "blend", "held", "lines", "absent", "deferred",
        "exclude_box", "unknown", "joins", "note", "bindings", "exceptions", "found",
    }  # fmt: skip
    check(not set(spec) - known, "Unexpected field: " + ", ".join(sorted(set(spec) - known)))
    check(bool(spec.get("draft")) or bool(spec.get("blend")), "Supply a draft folder or a blend file")
    root = src.parent
    folder = (root / spec["draft"]).resolve(strict=True) if spec.get("draft") else None
    blend = (root / spec["blend"]).resolve(strict=True) if spec.get("blend") else folder / "Draft.blend"
    check(blend.is_file(), "Save the line file first")
    issues, training = [], set()
    files = {str(src.resolve()): file_id(src), str(blend): file_id(blend)}
    layout = {}
    if folder:
        if (folder / "draft-plan.json").is_file():
            layout = read(folder / "draft-plan.json")
            files[str(folder / "draft-plan.json")] = file_id(folder / "draft-plan.json")
        prior = read(folder / "report.json")
        training = {i["where"] for i in prior["issues"] if i["code"] == "SPOT_TRAINING_VIEW"}
        edited = "blend" in spec or file_id(blend) != read(folder / "native.json")["blend_sha256"]
        if edited:
            flag(
                issues,
                "EDITED_AFTER_DRAFT",
                blend.name,
                "The curves were edited after the draft. Its depth notes may be outdated.",
                "REVIEW",
            )
        for i in prior["issues"]:
            if i["severity"] == "REVIEW" and i["code"] not in SKIP and not i["code"].startswith("SPOT_"):
                issues.append(i)
    for k in ("vehicle", "variant"):
        if not spec.get(k):
            flag(issues, "IDENTITY_MISSING", k, "Identify the vehicle and its variant.")
    if not spec.get("car"):
        spec["car"] = layout.get("car")
    background("line_export.py", [dst / "native.json"], blend)
    geo = read(dst / "native.json")
    check(geo["blend_sha256"] == file_id(blend), "The line file changed during inspection")
    curves = geo["curves"]
    issues.extend(i for i in geo["issues"] if i["code"] != "NO_LINE_CONTROLS")
    tags = geo.get("tags", {})
    if spec.get("bindings"):
        # Reuse the mapping of an earlier draft request or report instead of typing it again.
        source = (root / spec["bindings"]).resolve(strict=True)
        files[str(source)] = file_id(source)
        for name, row in read(source)["bindings"].items():
            if name in curves:
                kept = {k: v for k, v in tags.get(name, {}).items() if v}
                tags[name] = {**kept, **{k: row[k] for k in ("family", "role", "instance", "side") if row.get(k)}}
    bindings = bind(curves, tags, spec.get("lines", {}), issues)
    groups = coverage(spec, curves, bindings, issues)
    fresh = []
    audit_shape(curves, bindings, fresh)
    audit_joins(curves, spec.get("joins", []), fresh)
    calm = {n: (c["points_mm"], c["cyclic"]) for n, c in curves.items() if bindings.get(n, {}).get("role") != "section"}
    audit(calm, fresh, excuses(spec.get("exceptions"), curves), "FAIL", over={n for n in calm if bindings.get(n, {}).get("role") == "shut"})
    for n, r in (spec.get("exceptions") or {}).items():
        flag(fresh, "LINE_EXCEPTION", n, str(r["reason"]), "REVIEW", seen_in=r["seen_in"])
    from hunt import answered

    # Surfaces come after this checkpoint, so every kind of character line is drawn or shown to be absent by now.
    answered(spec.get("found", {}), set(curves) | {n.rsplit(".", 1)[0] for n in curves}, fresh, "FAIL")
    seen = {(i["code"], str(i["where"])) for i in issues}
    issues.extend(i for i in fresh if (i["code"], str(i["where"])) not in seen)
    size = envelope(spec, curves, bindings, issues)
    source = (
        (root / spec["held"]).resolve(strict=True)
        if spec.get("held")
        else folder / "held/report.json"
        if folder and (folder / "held/report.json").is_file()
        else None
    )
    if source:
        files[str(source)] = file_id(source)
    proof = read(source) if source else None
    photos = held(proof, blend, curves, bindings, training, bool(folder), issues) if curves else None
    for name, b in bindings.items():
        if not b["views"]:
            flag(issues, "ESTIMATED_CURVE", name, "No unfitted photo point supports this curve.", "REVIEW")
    for i, text in enumerate(spec.get("unknown", [])):
        flag(issues, "KNOWN_UNKNOWN", str(text), "Declared by the agent.", "REVIEW")
    for i in issues:
        i["severity"] = "FAIL" if i["code"] in BLOCKING or i["severity"] == "FAIL" else "REVIEW"
    blocked = [i for i in issues if i["severity"] == "FAIL"]
    rows = disclose(issues)
    data = dict(
        # Deliberately never PASS. Estimates stay estimates after approval.
        status="FAIL" if blocked else "REVIEW",
        scope=SCOPE,
        schema=1,
        basis="estimated",
        vehicle=spec.get("vehicle"),
        variant=spec.get("variant"),
        groups=groups,
        bindings=bindings,
        issues=issues,
        inputs=files,
        line_scene=str(blend),
        curve_revision=fingerprint({k: v for k, v in curves.items() if k in bindings}),
        proportions=size,
        held=photos,
        disclosed=rows,
        disclosed_id=fingerprint(rows)[:16],
        approval_state="BLOCKED" if blocked else WAITING,
        ready_for_panel_trial=False,
    )
    plan = dict(
        layout,
        vehicle=spec.get("vehicle"),
        variant=spec.get("variant"),
        car=spec.get("car"),
        review_note=spec.get("note", ""),
        features={},
    )
    geo["projection"] = {
        **layout.get("projection", {}),
        **({} if not proof else {"Held." + k: v["projection"] for k, v in proof["views"].items()}),
    }
    data["brief"] = summarize(plan, data, geo, dst, previous)
    data["brief"].update(must_fix=len(blocked), estimates=sum(r["count"] for r in rows))
    if blocked:
        # Defects first. Unknowns are for the user, not for another round of polishing.
        codes = defaultdict(list)
        for i in blocked:
            codes[i["code"]].append(str(i["where"]))
        data["brief"]["next_groups"] = [
            dict(code=k, count=len(v), sample=v[:3]) for k, v in list(codes.items())[:3]
        ]
    data["review_id"] = fingerprint(data)[:16]
    data["question"] = None if blocked else question(spec, rows, data)
    render(plan, root, geo, {}, data, dst / "review.html")
    data["review_sha256"] = file_id(dst / "review.html")
    if not blocked:
        (dst / "ask-user.txt").write_text(data["question"] + "\n", encoding="utf-8-sig")
    write(dst / "report.json", data)
    return data
