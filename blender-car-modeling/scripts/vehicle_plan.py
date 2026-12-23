"""Agent inventory of the entire vehicle before surfacing. No implied approval."""

import hashlib, json
import numpy as np
from quality import check, file_id, valid_name, flag


# Each category can expand to N actual features. The inventory is open, not a fixed part count.
FAMILIES = {
    "front": {
        "hood": "보닛·프렁크 외곽과 카울 접점",
        "headlamp": "헤드램프 조립 외곽과 분할 모듈",
        "front_bumper": "앞 범퍼와 펜더·보닛의 경계",
        "grille": "그릴과 중앙 흡기구 테두리",
        "front_duct": "측면 에어덕트·에어커튼·보조등 주변의 큰 개구부",
        "front_lip": "앞 하단 립·스플리터와 큰 면 전환",
        "front_fold": "보닛 능선·눈썹·범퍼의 뚜렷한 면 경계",
    },
    "side": {
        "doors": "각 도어의 전후·하부·상부 닫힘선",
        "side_glass": "옆유리·필러와 쿼터글라스·벨트라인",
        "front_arch": "앞 휠하우스의 차체 입술과 펜더 전환",
        "rear_arch": "뒤 휠하우스의 차체 입술과 펜더 전환",
        "rocker": "사이드실과 하부 경계",
        "side_duct": "측면 흡배기구·별도 부착부",
        "side_fold": "숄더·캐릭터라인·휠아치 플레어의 면 꺾임",
    },
    "rear": {
        "rear_glass": "뒤 유리 외곽 또는 후면 개구부",
        "deck": "트렁크·해치·엔진 커버의 닫힘선",
        "tail_lamp": "테일램프 조립 외곽과 분할 모듈",
        "rear_bumper": "뒤 범퍼와 쿼터패널 경계",
        "rear_opening": "후면 그릴·번호판 오목면·디퓨저·큰 배출구",
        "rear_fold": "후면 꺾임·스포일러와 덱 끝의 전환",
    },
    "upper": {
        "windscreen": "앞유리 외곽·필러 시작점",
        "roof": "지붕 외곽·옆 몰딩 홈·패널과 큰 유리 경계",
        "roof_rail": "루프랙의 윗선·아랫선·안쪽 선과 앞뒤 발, 없으면 없음으로 확인",
        "roof_parts": "선루프·안테나·스포일러 윗면과 아랫면 등 지붕 부착부",
        "roof_fold": "루프·필러의 각과 롤 전환",
    },
    "form": {
        "longitudinal": "전후 길이 방향의 중심·어깨·측면 기준 단면",
        "cross_sections": "노즈·펜더·도어·루프·쿼터·테일의 횡단면",
        "between_guides": "큰 선 사이의 볼록·오목·변곡 확인 단면",
    },
}
ZONES = tuple(FAMILIES)
CATALOG = {k: (zone, text) for zone, items in FAMILIES.items() for k, text in items.items()}
ADDED = {"roof_rail", "roof_parts"}  # approvals given before these existed stay valid
FOLDS = {k for k in CATALOG if k.endswith("_fold")}
BOTH = {"headlamp", "tail_lamp", "front_arch", "rear_arch", "rocker", "side_glass", "doors"}
OPENINGS = {"front_duct", "grille", "side_duct", "rear_opening"}
KINDS = {"shut", "assembly", "opening", "throat", "hard_edge", "soft_roll", "section", "glass", "trim"}
INVALID_EVIDENCE = {
    "reflection",
    "paint",
    "shadow",
    "glare",
    "light_graphic",
    "dark_void",
    "wheel",
    "silhouette",
}


def template(sources):
    return dict(
        schema=1,
        vehicle=None,
        variant=None,
        units="mm",
        scope="whole_exterior",
        sources=sources,
        zones={
            z: dict(reviewed_images=[], unresolved=[], additional=[], second_look=None) for z in ZONES
        },
        features={
            k: dict(
                zone=z, description=title, state="unseen", evidence_views=[], reason=None, instances=[]
            )
            for k, (z, title) in CATALOG.items()
        },
        folds=[],
        registration=None,
        controls=None,
        notes="Agent completes the survey. This is not a user questionnaire.",
    )


def upgrade(plan):
    """A survey begun with an older version lacks the newer slots. Open them instead of losing their lines."""
    if plan.get("features"):
        for k in sorted(ADDED - set(plan["features"])):
            plan["features"][k] = template({})["features"][k]
    return plan


def fingerprint(data):
    def simple(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x).__name__)

    return hashlib.sha256(
        json.dumps(
            data,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
            default=simple,
        ).encode()
    ).hexdigest()


def inspect_plan(plan, ids, issues):
    def hold(code, where, msg, **extra):
        flag(issues, code, where, msg, "REVIEW", **extra)

    if not plan.get("vehicle") or not plan.get("variant"):
        hold("IDENTITY_MISSING", "car", "Resolve vehicle identity and variant.")
    features = plan.get("features", {})
    expected = set(CATALOG)
    surveyed = set()
    for zone in ZONES:
        z = plan.get("zones", {}).get(zone, {})
        valid = set(z.get("reviewed_images", []))
        if len(valid) < 2 or not valid <= ids or not z.get("second_look"):
            hold(
                "ZONE_NOT_REVIEWED",
                zone,
                "Inspect different angles for every major feature. Record the second sweep and omitted details.",
            )
        if z.get("unresolved"):
            hold(
                "ZONE_INCOMPLETE",
                zone,
                "Resolve or obtain references for the listed major boundaries.",
                pending=z["unresolved"],
            )
        for k in z.get("additional", []):
            valid_name(k)
            if k in expected or k in surveyed or features.get(k, {}).get("zone") != zone:
                hold(
                    "ADDITIONAL_FEATURE",
                    k,
                    "Give each additional assembly its own zone and feature record.",
                )
            surveyed.add(k)
    expected |= surveyed
    for k in sorted(set(features) - expected):
        hold("UNMAPPED_FEATURE", k, "Add the model-specific group to its zone inventory.")
    claims = {}
    instances = {}
    records = {}
    for k in sorted(expected):
        f = features.get(k, {})
        zone = CATALOG[k][0] if k in CATALOG else f.get("zone")
        evidence = set(f.get("evidence_views", []))
        surveyed_views = set(plan.get("zones", {}).get(zone, {}).get("reviewed_images", []))
        state = f.get("state", "unseen")
        pieces = f.get("instances", [])
        records[k] = dict(
            title=CATALOG[k][1] if k in CATALOG else f.get("description", k),
            zone=zone,
            state=state,
            count=len(pieces),
            reason=f.get("reason"),
        )
        if state not in ("present", "absent"):
            hold(
                "FEATURE_UNSURVEYED",
                k,
                "Inspect the entire region. Unknown, hidden and not applicable are distinct.",
            )
            continue
        if (
            f.get("zone") != zone
            or len(evidence) < 2
            or not evidence <= ids
            or not evidence <= surveyed_views
        ):
            hold(
                "FEATURE_EVIDENCE",
                k,
                "Use at least two identified source views from the corresponding zone.",
            )
        if state == "absent":
            if (
                zone == "form"
                or not f.get("reason")
                or pieces
                or f.get("absence_basis") not in ("verified_design", "confirmed_unbroken")
            ):
                hold(
                    "ABSENCE_UNPROVEN",
                    k,
                    "Absence needs a specific design reason with corroboration. Occlusion is not absence.",
                )
            continue
        if not pieces or f.get("observed_count") != len(pieces):
            hold(
                "INSTANCE_COVERAGE",
                k,
                "Count the visible units first, including split lamps, separate vents and doors. A pair is one symmetric unit.",
            )
        side_coverage = set()
        for item in pieces:
            label = valid_name(item["id"])
            check(label not in instances, "Repeated instance " + label)
            role = item.get("type")
            side = item.get("side")
            rails = item.get("rails", [])
            views = set(item.get("views", []))
            if role not in KINDS or side not in (
                "paired",
                "negative",
                "positive",
                "center",
                "across",
                "unique",
            ):
                hold("MISSING_IDENTITY", label, "State the physical boundary type and side.")
            if side == "paired":
                side_coverage.update(["negative", "positive"])
            else:
                side_coverage.add(side)
            if not rails or len(set(rails)) != len(rails):
                hold("EMPTY_TRACE", label, "Map each physical span to distinct spatial guide IDs.")
            if item.get("basis") not in (
                "measured",
                "joint",
                "paired_banks",
                "section_break",
                "registered_drawing",
                "surface_section",
                "lip_turn",
            ) or not item.get("description"):
                hold(
                    "UNSUPPORTED_TRACE",
                    label,
                    "Record a physical observation, not a shade, graphic or paint boundary.",
                )
            if len(views) < 2 or not views <= evidence or item.get("missing"):
                hold("UNRESOLVED_SPAN", label, "Preserve missing spans and seek another view.")
            if k in FOLDS and role not in ("hard_edge", "soft_roll"):
                hold("FOLD_EXPECTED", label, "Identify geometric hard edges and broad rolls separately.")
            if k in ("headlamp", "tail_lamp") and role not in ("assembly", "shut"):
                hold(
                    "LAMP_HOUSING",
                    label,
                    "Track the outer mounting perimeter. Exclude emitter graphics and highlights.",
                )
            if k in OPENINGS and role not in ("opening", "assembly", "shut", "trim"):
                hold("OPENING_EXPECTED", label, "Identify the physical ingress, surround or insert.")
            if zone == "form" and role != "section":
                hold(
                    "SECTION_EXPECTED", label, "Use independent spatial sections for the unbroken shape."
                )
            if k in ("doors", "hood", "deck") and role not in ("shut", "assembly"):
                hold("SHUTLINE_EXPECTED", label, "Use the panel gap perimeter, not a crease.")
            if role in ("opening", "assembly") or k in (
                "hood",
                "deck",
                "doors",
                "windscreen",
                "rear_glass",
                "side_glass",
            ):
                if item.get("boundary") not in ("loop", "junctions"):
                    hold(
                        "LOOP_REQUIRED",
                        label,
                        "Close the perimeter or identify the two verified structural junctions.",
                    )
            inside = item.get("inner", {})
            if role == "opening":
                if inside.get("state") == "present" and inside.get("rails"):
                    if (
                        len(set(inside.get("views", []))) < 2
                        or not set(inside.get("views", [])) <= evidence
                    ):
                        hold("INNER_VIEWS", label, "Verify the recessed edge in independent views.")
                elif inside.get("state") != "absent" or not inside.get("reason"):
                    hold(
                        "DUCT_DEPTH",
                        label,
                        "Distinguish outer lip, return and inset or grille. Unknown depth stays unresolved.",
                    )
            for rid in list(rails) + list(inside.get("rails", [])):
                valid_name(rid)
                if rid in claims:
                    hold(
                        "REUSED_TRACE",
                        label,
                        "A rail cannot fill unrelated slots. Use explicit junctions for common endpoints.",
                        rail=rid,
                    )
                claims[rid] = label
            instances[label] = dict(item, family=k)
        if (
            k in BOTH
            and not {"negative", "positive"} <= side_coverage
            and not (k in ("headlamp", "tail_lamp") and "across" in side_coverage)
        ):
            if not f.get("documented_asymmetry"):
                hold("MISSING_BANK", k, "Require both physical banks or measured asymmetry.")
    return records, instances, claims


def input_files(plan, root, issues):
    files = {}
    usable = set()
    hashes = set()
    for key, item in plan.get("sources", {}).items():
        valid_name(key)
        src = (root / item["image"]).resolve()
        if not src.is_file() or item.get("sha256") != file_id(src):
            flag(issues, "STALE_REFERENCE", key, "Restore the measured input or repeat registration.")
            continue
        files[str(src)] = item["sha256"]
        if item.get("decision") == "use":
            if item["sha256"] in hashes:
                flag(issues, "DUPLICATE_VIEW", key, "Do not count another copy as independent evidence.")
                continue
            hashes.add(item["sha256"])
            usable.add(key)
        elif item.get("decision") != "exclude" or not item.get("reason"):
            flag(
                issues,
                "UNSORTED_IMAGE",
                key,
                "Classify year, trim, steering, mirrored state, lighting and usability.",
                "REVIEW",
            )
    if len(usable) < 2:
        flag(issues, "INSUFFICIENT_VIEWS", "project", "Find independent corroborating views.", "REVIEW")
    return files, usable
