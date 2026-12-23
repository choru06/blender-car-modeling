"""Whole-vehicle synthetic guides from draft to an estimated surface, including refusals."""

from pathlib import Path
import copy, json, os, shutil, subprocess, sys
import cv2 as cv
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "blender-car-modeling/scripts"))
from quality import project, projection
from hunt import CHECKLIST
from vehicle_plan import template

work = Path(sys.argv[1]).resolve()
work.mkdir(parents=True)
L, W, H = 4200.0, 1800.0, 1500.0


def put(name, data):
    (work / name).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf8")
    return work / name


def car(action, spec, out, *extra, code=None):
    p = subprocess.run(
        [sys.executable, "-B", str(root / "blender-car-modeling/scripts/car.py"), action, str(spec)]
        + [str(work / out), *map(str, extra)],
        capture_output=True, text=True, encoding="utf8",
    )  # fmt: skip
    r = json.loads((work / out / "result.json").read_text(encoding="utf8"))
    assert code is None or p.returncode == code, (action, out, p.returncode, r, p.stderr[-600:])
    return r


def need(ok, *why):
    assert ok, why


# One coarse, wholly invented body. Y- is the direct half of each pair.
S = -W / 2
half = {
    "HoodSide": ("hood", "shut", [[-1950, S * 0.7, 780], [-1500, S * 0.76, 880], [-1000, S * 0.8, 960]]),
    "LampRim": ("headlamp", "assembly", [[-2050, S * 0.6, 650], [-1850, S * 0.86, 720], [-1700, S * 0.93, 700]]),
    "BumperFender": ("front_bumper", "shut", [[-1800, S * 0.95, 400], [-1780, S * 0.95, 550], [-1700, S * 0.94, 690]]),
    "DoorRear": ("doors", "shut", [[500, S, 350], [520, S * 0.99, 700], [560, S * 0.93, 1000]]),
    "Belt": ("side_glass", "glass", [[-900, S * 0.93, 980], [200, S * 0.92, 1010], [1300, S * 0.88, 1050]]),
    "ArchF": ("front_arch", "opening", [[-1750, S, 300], [-1300, S, 720], [-900, S, 300]]),
    "ArchR": ("rear_arch", "opening", [[850, S, 300], [1300, S, 720], [1750, S, 300]]),
    "Sill": ("rocker", "trim", [[-900, S, 260], [0, S, 250], [850, S, 260]]),
    "Shoulder": ("side_fold", "hard_edge", [[-1600, S * 0.97, 800], [0, S * 0.97, 830], [1900, S * 0.93, 850]]),
    "TailRim": ("tail_lamp", "assembly", [[1750, S * 0.94, 800], [1950, S * 0.85, 860], [2060, S * 0.6, 850]]),
    "RoofRail": ("roof", "trim", [[-400, S * 0.62, 1400], [300, S * 0.64, 1440], [1100, S * 0.62, 1400]]),
    "RearBumperSide": ("rear_bumper", "shut", [[1750, S * 0.94, 420], [1760, S * 0.95, 600], [1760, S * 0.94, 780]]),
}  # fmt: skip
full = {
    "Grille": ("grille", "trim", [[-2080, -400, 500], [-2100, 0, 510], [-2080, 400, 500]]),
    "Windscreen": ("windscreen", "glass", [[-900, S * 0.75, 980], [-1000, 0, 1000], [-900, -S * 0.75, 980]]),
    "RearGlass": ("rear_glass", "glass", [[1500, S * 0.65, 1050], [1560, 0, 1070], [1500, -S * 0.65, 1050]]),
    "Deck": ("deck", "shut", [[2000, S * 0.6, 900], [2080, 0, 910], [2000, -S * 0.6, 900]]),
    "RoofSection": ("cross_sections", "section", [[300, S * 0.64, 1440], [300, 0, 1490], [300, -S * 0.64, 1440]]),
}  # fmt: skip
center = {
    "Center": ("longitudinal", "section", [[-2100, 0, 600], [-1000, 0, 1000], [300, 0, 1490], [1560, 0, 1070], [2080, 0, 700]]),
    "Between": ("between_guides", "section", [[-1500, 0, 900], [-1300, 0, 940], [-1100, 0, 980]]),
}  # fmt: skip
paths = []
for group, side in ((half, "paired"), (full, "across"), (center, "center")):
    for name, (family, role, pts) in group.items():
        paths.append(
            dict(id=name, family=family, type=role, marks_mm=pts, side=side, mirror=side == "paired",
                 source="Invented benchmark")
        )  # fmt: skip


def camera(eye):
    eye = np.array(eye, float)
    back = eye - [0, 0, 0.7]
    back /= np.linalg.norm(back)
    right = np.cross([0, 0, 1], back)
    right /= np.linalg.norm(right)
    M = np.eye(4)
    M[:3, :3] = np.column_stack([right, np.cross(back, right), back])
    M[:3, 3] = eye
    return dict(width=1600, height=1000, f_px=1900.0, matrix_world=M.tolist())


eyes = dict(A=(-6, -6, 1.8), B=(-6, 6, 1.8), H1=(-7, -4.5, 2.2), H2=(6.5, -5, 2.0), H3=(-6.2, 5, 2.4))
cams = {k: camera(v) for k, v in eyes.items()}


def picture(key):
    im = np.full((1000, 1600, 3), 170, np.uint8)
    P = projection(cams[key])
    for group in (half, full, center):
        for _, _, pts in group.values():
            for flip in (1, -1) if group is half else (1,):
                uv = project(P, np.array(pts) * [1, flip, 1] / 1000)
                cv.polylines(im, [np.round(uv).astype(np.int32)], False, (30, 30, 30), 3, cv.LINE_AA)
    cv.imwrite(str(work / (key + ".png")), im)


for key in cams:
    picture(key)
plan = template({k: dict(image=k + ".png", decision="use", size=[1600, 1000]) for k in ("A", "B")})
box = dict(length=L, width=W, height=H, source="Invented benchmark")
plan["car"] = box
put("lineplan.json", plan)
put("paths.json", dict(cameras={k: cams[k] for k in ("A", "B")}, paths=paths))
r = car("draft", work / "lineplan.json", "draft", "--request", work / "paths.json", code=2)
need(r["brief"]["curves"] == len(half) * 2 + len(full) + len(center), r)

# The v2.6 dead end: a complete draft cannot satisfy the measured gate.
r = car("lines", work / "lineplan.json", "measured", "--blend", work / "draft/Draft.blend", code=2)
need(r["approval_state"] == "BLOCKED" and "UNASSIGNED_LINE" in r["codes"], r)


def held(noise=0.0, name="held.json", shift=0):
    photos = {}
    for key in ("H1", "H2", "H3"):
        P = projection(cams[key])
        marks = []
        near = 1 if eyes[key][1] < 0 else -1
        for curve in ("HoodSide", "DoorRear", "Belt", "Shoulder", "RoofRail", "Sill"):
            xyz = np.array(half[curve][2][1]) * [1, near, 1] / 1000
            uv = project(P, xyz) + [noise, 0]
            if shift and curve == "DoorRear" and key == "H1":
                uv = uv + [shift, 0]
            marks.append(
                dict(id=curve, curve=curve + (".direct" if near == 1 else ".opposite"),
                     side="negative" if near == 1 else "positive", basis=half[curve][1], pixel=uv.tolist())
            )  # fmt: skip
        photos[key] = dict(image=key + ".png", size=[1600, 1000], camera=cams[key], samples=marks)
    return put(name, dict(photos=photos))


blend = work / "draft/Draft.blend"
car("spotcheck", held(), "check", "--blend", blend, code=2)
base = dict(
    vehicle="Invented hatchback",
    variant="benchmark",
    draft="draft",
    held="check/report.json",
    absent=dict(roof_rail="No rack", roof_parts="Nothing fitted", front_duct="No opening", side_duct="No opening", rear_opening="No opening"),
    deferred=dict(
        front_lip="Hidden below the bumper",
        front_fold="Reflection and ridge not separable",
        rear_fold="No oblique rear photo",
        roof_fold="No overhead photo",
    ),
    unknown=["Roof crown between the rails"],
    found={k: "Invented car, looked at every rendered view" for k in CHECKLIST},
)
r = car("estimate", put("estimate.json", base), "ask", code=2)
rep = json.loads((work / "ask/report.json").read_text(encoding="utf8"))
need(
    r["approval_state"] == "AWAITING_ESTIMATE" and r["status"] == "REVIEW" and r["basis"] == "estimated",
    r, [i for i in rep["issues"] if i["severity"] == "FAIL"],
)  # fmt: skip
need((work / "ask/ask-user.txt").is_file() and "추정" in rep["question"], rep["question"])
need({"DEFERRED_FEATURE", "KNOWN_UNKNOWN", "ESTIMATED_CURVE"} <= {d["code"] for d in rep["disclosed"]})

# Defects that no acceptance can waive.
cases = {}
bad = copy.deepcopy(base)
bad["deferred"]["hood"] = "skip"
cases["conflict"] = (bad, "FEATURE_CONFLICT")
bad = copy.deepcopy(base)
del bad["deferred"]["front_lip"]
cases["unseen"] = (bad, "FEATURE_UNSURVEYED")
bad = dict(base, car=dict(box, length=4700))
cases["scale"] = (bad, "PROPORTION_MISMATCH")
bad = dict(base, variant="")
cases["identity"] = (bad, "IDENTITY_MISSING")
car("spotcheck", held(30, "bad-pose.json"), "bad-check", "--blend", blend, code=2)
cases["shape"] = (dict(base, held="bad-check/report.json"), "HELD_SHAPE_MISS")
car("spotcheck", held(0, "bad-click.json", 160), "bad-click", "--blend", blend, code=2)
cases["click"] = (dict(base, held="bad-click/report.json"), "HELD_POINT_MISS")
nohold = {k: v for k, v in base.items() if k != "held"}
cases["photos"] = (nohold, "HELD_PHOTOS_MISSING")
bad = copy.deepcopy(base)
del bad["found"]["hood_ribs"]
cases["hunt"] = (bad, "CHARACTER_LINE_OPEN")
# The draft only notes a wavy line. The checkpoint must refuse it, and accept it with a real reason.
shaky = copy.deepcopy(paths)
row = next(p for p in shaky if p["id"] == "Belt")
ends = np.array(row["marks_mm"], float)[[0, -1]]
t = np.linspace(0, 1, 81)[:, None]
row.update(marks_mm=(ends[0] + (ends[1] - ends[0]) * t + [0, 0, 14] * np.sin(8 * np.pi * t)).tolist(), tol_mm=0.4, max_cv=48)
put("shaky.json", dict(cameras={k: cams[k] for k in ("A", "B")}, paths=shaky))
car("draft", work / "lineplan.json", "shaky", "--request", work / "shaky.json", code=2)
car("spotcheck", held(name="shaky-held.json"), "shaky-check", "--blend", work / "shaky/Draft.blend", code=2)
wavy = dict(base, draft="shaky", held="shaky-check/report.json")
cases["wavy"] = (wavy, "WAVY_LINE")
real = {f"Belt.{k}": dict(reason="This invented car has a rippled belt moulding", seen_in=["A.png"]) for k in ("direct", "opposite")}
r = car("estimate", put("case-excused.json", dict(wavy, exceptions=real)), "case-excused", code=2)
need("WAVY_LINE" not in r["codes"], r)
for name, (spec, code) in cases.items():
    r = car("estimate", put(f"case-{name}.json", spec), "case-" + name, code=2)
    need(r["approval_state"] == "BLOCKED" and r["status"] == "FAIL" and code in r["codes"], name, r)
    need(not (work / ("case-" + name) / "ask-user.txt").exists(), name)

note = dict(
    origin="user_chat",
    decision="approve_estimates",
    review_id=rep["review_id"],
    disclosed_id=rep["disclosed_id"],
    report="ask/report.json",
    actual_reply="응 추정 포함해서 진행해줘",
)
for label, change in {
    "plain": dict(decision="approve"),
    "undisclosed": dict(disclosed_id="0" * 16),
    "negative": dict(actual_reply="추정은 빼고 다시 해줘"),
    "other": dict(review_id="0" * 16),
}.items():
    r = car("confirm", put(label + ".json", dict(note, **change)), "no-" + label, code=2)
    need(not (work / ("no-" + label) / "approval.json").exists(), label, r)
r = car("confirm", put("yes.json", note), "approved", code=0)
need(r["basis"] == "estimated", r)

patch = dict(
    line_approval="approved/approval.json",
    object="Roof",
    guides=[dict(v=0, curve="RoofRail.direct"), dict(v=1, curve="RoofRail.opposite")],
    ribs=[dict(id="Crown", role="fit", u=0.47, basis="estimated", sigma_mm=15, out=[0, 0, 1],
               samples=[dict(v=0.5, xyz_mm=[300, 0, 1490])])],
    profile_limits=dict(sag_mm=6, base_sag_mm=25, position_mm=25),
    smooth_mm=6, base_mm=25, separation_mm=25, max_aspect=14,
    budgets=[[5, 7], [7, 9], [9, 13]],
)  # fmt: skip
r = car("loft", put("roof.json", patch), "roof", "--blend", blend, "--trial", code=0)
need(r["status"] == "ESTIMATE" and r["basis"] == "estimated" and "Trial.blend" in r["artifacts"], r)
made = json.loads((work / "roof/report.json").read_text(encoding="utf8"))
need({"RIB_UNRESOLVED", "RIB_BLIND_BAND"} <= {a["code"] for a in made["assumptions"]}, made["assumptions"])

# A second patch in the derived file keeps the approved lineage.
nxt = dict(patch, object="Hood", ribs=[], budgets=[[5, 7], [7, 9]],
           guides=[dict(v=0, curve="HoodSide.direct"), dict(v=1, curve="HoodSide.opposite")])  # fmt: skip
r = car("loft", put("hood.json", nxt), "hood", "--blend", work / "roof/Trial.blend", "--trial", code=0)
need(r["status"] == "ESTIMATE", r)

# Damaged geometry is refused even after acceptance.
twist = copy.deepcopy(patch)
twist["max_turn_deg"] = 0.05
r = car("loft", put("twist.json", twist), "twist", "--blend", blend, "--trial", code=2)
need("Trial.blend" not in r["artifacts"] and r["status"] == "FAIL", r)
# No receipt, no surface.
r = car("loft", put("bare.json", {k: v for k, v in patch.items() if k != "line_approval"}), "bare",
        "--blend", blend, "--trial", code=2)  # fmt: skip
need("LINES_OR_APPROVAL_REQUIRED" in r["codes"], r)

# A self-made file without draft tags is mapped by pattern instead of being redrawn.
own = work / "own"
own.mkdir()
code = (
    "import bpy,sys\n"
    "for o in bpy.data.objects:\n"
    "    for k in ('family','instance','side_intent','feature_type'):\n"
    "        if k in o: del o[k]\n"
    "    if o.name=='DoorRear.direct': o.data.splines[0].bezier_points[-1].co.z+=EDIT\n"
    "bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])\n"
)


def native(name, dz):
    script = work / (name + ".py")
    script.write_text(code.replace("EDIT", str(dz)))
    subprocess.run(
        [os.environ.get("BLENDER_EXE") or shutil.which("blender"), "-b", "--factory-startup"]
        + ["--disable-autoexec", str(blend), "-P", str(script), "--", str(own / (name + ".blend"))],
        check=True, capture_output=True,
    )  # fmt: skip
    return own / (name + ".blend")


mine = native("Mine", 0.0)
car("spotcheck", work / "held.json", "own-check", "--blend", mine, code=2)
rules = {n + "*": dict(family=f, role=t) for g in (half, full, center) for n, (f, t, _) in g.items()}
spec = dict({k: v for k, v in base.items() if k != "draft"}, blend="own/Mine.blend",
            held="own-check/report.json", car=box)  # fmt: skip
r = car("estimate", put("own-raw.json", spec), "own-raw", code=2)
need("LINE_UNCLASSIFIED" in r["codes"] and r["approval_state"] == "BLOCKED", r)
r = car("estimate", put("own-map.json", dict(spec, lines=rules)), "own-map", code=2)
need(r["approval_state"] == "AWAITING_ESTIMATE", r)
# Approval does not transfer to an edited copy of the same car.
r = car("loft", work / "roof.json", "moved", "--blend", native("Moved", 0.03), "--trial", code=2)
need("Trial.blend" not in r["artifacts"], r)
print("Estimated route passed")
