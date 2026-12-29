"""What has been collected, what is still missing, and what to search next. More angles beat more copies."""

from collections import Counter, defaultdict
from quality import check, flag, read, result, write

# Each cell is one thing a modeller must be able to look at. need counts different places or films.
CELLS = {
    "front34_left": (3, "front three-quarter, left side visible"),
    "front34_right": (3, "front three-quarter, right side visible"),
    "rear34_left": (3, "rear three-quarter, left side visible"),
    "rear34_right": (3, "rear three-quarter, right side visible"),
    "side": (3, "square side view from far away"),
    "front": (2, "straight front"),
    "rear": (2, "straight rear"),
    "high": (3, "from above: roof, hood crown, how the ends taper"),
    "low": (2, "from near the ground: sill, bumper underside, tuck under"),
    "hood": (2, "hood crown along the panel, from the driver or over the wing"),
    "roof_side": (3, "roof rack from both ends and from the side, ditch and edge above the doors"),
    "roof_rear": (2, "roof end, spoiler underside, top of the rear glass"),
    "face_depth": (2, "grille and intakes at a flat angle, to see how deep they are"),
    "lamp_front": (2, "headlamp close-up from two angles"),
    "lamp_rear": (2, "tail lamp close-up from two angles"),
    "arch": (2, "wheel opening close-up along the body"),
    "gap": (2, "door, hood and tailgate gaps close up"),
    "open": (1, "doors, hood or tailgate open: edges, returns, thickness"),
    "reflection": (2, "slow pass of light or moving camera on dark clean paint"),
    "driver": (2, "driver's view through the windscreen"),
    "cabin": (2, "dashboard and seats from the rear bench or the open door"),
    "spec": (1, "official dimensions of the exact market and year"),
    "structure": (1, "body-in-white, pillar feet, rails, floor and suspension attachments"),
    "jamb": (1, "open aperture from the latch and hinge sides, with flange and weather strip visible"),
    "package": (1, "wheel centres, cowl, occupant position and floor in the same longitudinal reference"),
}
# Words that find each cell. {car} is replaced by the model name in the search language.
WORDS = {
    "high": ["{car} drone", "{car} top view", "{car} roof", "{car} 위에서", "{car} 드론"],
    "low": ["{car} undercarriage", "{car} lift underbody", "{car} 하부"],
    "hood": ["{car} POV test drive", "{car} POV drive 4K", "{car} 시승기 POV", "{car} hood close up"],
    "roof_side": ["{car} roof rack", "{car} roof rails install", "{car} cross bars", "{car} roof box", "{car} 루프랙", "{car} 가로바 장착"],
    "roof_rear": ["{car} rear spoiler", "{car} spoiler removal", "{car} high mount brake light replacement", "{car} 스포일러"],
    "face_depth": ["{car} front bumper removal", "{car} grille replacement", "{car} walkaround 4K", "{car} 범퍼 탈거"],
    "lamp_front": ["{car} headlight close up", "{car} headlight removal", "{car} 헤드램프"],
    "lamp_rear": ["{car} tail light removal", "{car} tail light", "{car} 테일램프 탈거"],
    "arch": ["{car} wheel arch", "{car} fender", "{car} wheels detail"],
    "gap": ["{car} detailing", "{car} body kit install", "{car} paint protection film", "{car} PPF 시공"],
    "open": ["{car} trunk open", "{car} door sill", "{car} used car inspection", "{car} 중고차 점검"],
    "reflection": ["{car} detailing black", "{car} ceramic coating", "{car} 광택 유리막"],
    "driver": ["{car} POV test drive", "{car} night drive POV", "{car} 시승기 1인칭"],
    "cabin": ["{car} interior review", "{car} interior walkaround", "{car} 실내"],
    "spec": ["{car} brochure pdf", "{car} specifications dimensions", "{car} 카탈로그 제원"],
}
GENERAL = ["{car} walkaround 4K", "{car} review", "{car} 360", "{car} in-depth tour", "{car} 시승기", "{car} 외관 리뷰", "{car} press photos"]
# What a finding of another tool really asks for.
DOUBTS = [
    ("LINES_MISS_IN_DEPTH", None, ["reflection", "high", "arch"], "Look along the ridge. A flat angle shows which line lies further out."),
    ("PANEL_AGAINST_FORM", None, ["reflection", "gap"], "Moving light shows whether the panel is full or hollow."),
    ("WEAK_DRAFT_DEPTH", None, ["high", "front34_left", "front34_right", "rear34_left", "rear34_right"], "Depth needs a second direction."),
    ("NOSE_OR_TAIL_SHORT", None, ["side", "high"], "Compare the outline of both ends from the side and from above."),
    ("PROPORTION_DISAGREES", None, ["side", "spec"], "Get a side view from farther away and the exact data sheet."),
    ("HELD_OUTLIER", None, ["gap", "side"], "Look at this spot in a sharper picture."),
    ("CORNER_UNRESOLVED", None, ["gap", "lamp_front", "lamp_rear"], "Only a close-up shows a small radius."),
    ("DEFERRED_FEATURE", None, ["open", "low"], "Repair films show parts that press photos hide."),
]
FAMILY = {
    "hood": ["hood", "driver"], "roof_rail": ["roof_side", "high"], "roof_parts": ["roof_rear", "high"], "roof": ["high", "roof_side"], "roof_fold": ["roof_rear", "high"], "rear_glass": ["roof_rear", "rear"],
    "windscreen": ["driver", "high"], "grille": ["face_depth", "front"], "front_duct": ["face_depth", "low"], "headlamp": ["lamp_front"],
    "tail_lamp": ["lamp_rear"], "front_bumper": ["face_depth", "low", "high"], "rear_bumper": ["low", "high", "rear"], "front_lip": ["low"],
    "front_arch": ["arch", "low"], "rear_arch": ["arch", "low"], "rocker": ["low", "side"], "deck": ["rear", "open"], "doors": ["gap", "open"],
}  # fmt: skip
WORD_CELLS = {
    "hood": ("hood", "bonnet", "보닛", "본넷"), "roof_side": ("rack", "rail", "루프랙", "레일"), "roof_rear": ("spoiler", "rear glass", "스포일러", "지붕 뒤", "뒤유리", "뒤 유리"),
    "high": ("roof", "crown", "지붕", "볼록"), "face_depth": ("grille", "depth", "그릴", "안개등", "깊이"),
    "low": ("sill", "underside", "아래", "하부"), "arch": ("arch", "휠아치", "몰딩"), "lamp_front": ("headlamp", "헤드램프"),
    "lamp_rear": ("tail lamp", "테일램프"), "driver": ("windscreen", "앞유리", "앞 유리"),
}  # fmt: skip


def doubts(paths):
    """Turn open findings into things to look for."""
    out = defaultdict(list)
    for p in paths:
        for i in [*read(p).get("issues", []), *read(p).get("assumptions", [])]:
            code, where = i.get("code", ""), str(i.get("where", ""))
            for want, _, cells, hint in DOUBTS:
                if code == want:
                    for c in cells:
                        out[c].append(dict(why=f"{code}: {where}", hint=hint))
            if code in ("KNOWN_UNKNOWN", "ESTIMATED_CURVE", "DEFERRED_FEATURE"):
                for c in FAMILY.get(where, []):
                    out[c].append(dict(why=f"{code}: {where}", hint="Estimated so far."))
                if code == "KNOWN_UNKNOWN":
                    text = where.casefold()
                    for c, words in WORD_CELLS.items():
                        if any(w in text for w in words):
                            out[c].append(dict(why=where, hint="Listed as unknown."))
    return out


def searches(cell, names, done):
    # Start with the source most likely to answer this particular question.
    if cell in {"front", "side", "rear", "high"}:
        angle = {"high": "top"}.get(cell, cell)
        first = [f"official press kit {angle} view studio", f"design patent vehicle {angle} view",
                 f"diffuse overcast {angle} view", "디자인등록공보 자동차 도면"]
    elif cell in {"structure", "package", "spec"}:
        first = ["manufacturer technical specifications dimensions", "body repair manual body dimensions",
                 "body in white cutaway", "차체 정비지침서 차체 치수도"]
    elif cell in {"open", "jamb", "gap", "low"}:
        first = ["used car inspection door jamb trunk open", "DIY door hinge weatherstrip removal",
                 "중고차 실매물 문 열림 트렁크 힌지", "도어 탈거 웨더스트립 교체"]
    elif cell in {"driver", "cabin", "hood", "reflection"}:
        first = ["road test POV interior walkaround", "시승기 운전석 실내", "used car detailed interior photos"]
    elif "34_" in cell:
        side, end = cell.split("34_")
        first = [f"official press {side} three quarter {end} studio",
                 f"overcast {side} {end} walkaround", f"used car {end} {side} exterior"]
    else:
        first = ["DIY "+cell.replace("_", " ")+" removal", "정비 분해 탈거"]
    terms = [w for pair in zip(first, WORDS.get(cell, GENERAL)) for w in pair]
    terms += first + WORDS.get(cell, GENERAL)
    words = (w.replace("{car}", name) if "{car}" in w else name+" "+w for w in terms for name in names)
    return list(dict.fromkeys(w for w in words if w.casefold() not in done))[:8]


def run(src, dst):
    spec = read(src)
    check(not set(spec) - {"car", "names", "items", "reports", "searched", "exhausted", "focus"}, "Unexpected field")
    check(spec.get("car"), "Name the exact car")
    items = spec.get("items", [])
    issues = []
    have = defaultdict(set)
    places = Counter()
    focus = spec.get("focus", list(CELLS))
    check(isinstance(focus, list) and focus and all(isinstance(c, str) and c in CELLS for c in focus),
          "Choose one or more known reference cells")
    check(len(set(focus)) == len(focus), "Do not repeat a reference cell")
    clean = defaultdict(set)
    studio = defaultdict(set)
    for k, r in enumerate(items):
        check(r.get("file") or r.get("url"), f"items {k + 1}: give a file or url")
        check(r.get("kind") in ("photo", "film", "drawing", "document"), f"items {k + 1}: kind is photo, film, drawing or document")
        check(isinstance(r.get("shows"), list) and not set(r["shows"]) - set(CELLS), f"items {k + 1}: shows uses " + ", ".join(CELLS))
        # Ten crops of one press picture are one picture. origin names the shoot, the film or the owner's car.
        origin = r.get("origin") or r.get("url") or r["file"]
        if r.get("fits") is False or r.get("use") == "check":
            continue
        places[origin] += 1
        level = r.get("reflection")
        check(level in (None, "low", "medium", "high"), "Use low, medium or high reflection")
        check(r.get("lighting") in (None, "studio", "diffuse", "direct", "unknown"), "Label the lighting")
        for c in r["shows"]:
            have[c].add(origin)
            if level == "low":
                clean[c].add(origin)
                if r.get("lighting")=="studio" and r["kind"]=="photo":
                    studio[c].add(origin)
        if not r.get("variant"):
            flag(issues, "VARIANT_UNKNOWN", r.get("file") or r["url"], "Record year, market and trim.", "REVIEW")
    open_ = doubts([(src.parent / p).resolve(strict=True) for p in spec.get("reports", [])])
    names = spec.get("names") or [spec["car"]]
    done = {s.casefold() for s in spec.get("searched", [])}
    spent = spec.get("exhausted", {})
    check(isinstance(spent, dict) and not set(spent) - set(CELLS), "exhausted maps a cell to what you tried")
    table, todo = {}, []
    for c in dict.fromkeys([*focus, *open_]):
        need, text = CELLS[c]
        want = need + (1 if c in open_ else 0)
        n = len(have[c])
        table[c] = dict(shows=text, have=n, want=want, low_reflection=len(clean[c]), studio=len(studio[c]),
                        open=[d["why"] for d in open_.get(c, [])][:6])
        if c in spent:
            continue
        if n >= want and c in {"side","front","rear","front34_left","front34_right","rear34_left","rear34_right"} and not clean[c]:
            flag(issues,"LIGHTING_UNVERIFIED",c,"Check low-reflection studio views before tracing surface turns.",
                 "REVIEW",search=searches(c,names,done)[:2])
        if n >= want:
            continue
        words = searches(c, names, done)
        todo.append(dict(cell=c, look_for=text, missing=want - n, urgent=c in open_, hints=sorted({d["hint"] for d in open_.get(c, [])}),
                         search=words[:8]))  # fmt: skip
    todo.sort(key=lambda t: (not t["urgent"], -t["missing"]))
    for t in todo:
        flag(issues, "LOOK_FOR_MORE" if t["urgent"] else "VIEW_MISSING", t["cell"],
             "Search before estimating. " + t["look_for"], "REVIEW", missing=t["missing"], search=t["search"])  # fmt: skip
    films = {r.get("origin") or r.get("url") or r.get("file") for r in items
             if r["kind"] == "film" and r.get("fits") is not False and r.get("use") != "check"}
    data = dict(status=result(issues), scope="Reference coverage. Collecting is not verifying.", issues=issues, coverage=table, next=todo,
                exhausted=spent, ready_for_panel_trial=False,
                brief=dict(items=len(items), origins=len(places), films=len(films), covered=sum(v["have"] >= v["want"] for v in table.values()),
                           cells=len(table), next=[t["cell"] for t in todo[:6]], search=[w for t in todo[:3] for w in t["search"][:2]]))  # fmt: skip
    write(dst / "report.json", data)
    return data
