"""Known analytic body, guides only, then one continuous skin. Compared with the true surface."""

from pathlib import Path
import copy, json, subprocess, sys
import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "blender-car-modeling/scripts"))
from quality import project, projection
from hunt import CHECKLIST
from vehicle_plan import template

work = Path(sys.argv[1]).resolve()
work.mkdir(parents=True)
T = np.linspace(0, 1, 13)


def ramp(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def body(u, s):
    """u runs nose to tail, s from the roof centre to the sill. One half at negative Y, in mm."""
    u, s = np.broadcast_arrays(np.asarray(u, float), np.asarray(s, float))
    top = 720 + 230 * ramp(u, 0, 0.3) + 500 * ramp(u, 0.27, 0.5) - 330 * ramp(u, 0.68, 0.95) - 120 * ramp(u, 0.9, 1)
    half = 760 + 140 * np.sin(np.pi * np.clip(u, 0, 1)) ** 0.6
    a = s * np.pi / 2
    waist = 1 - 0.1 * ramp(u, 0.3, 0.5) * (1 - ramp(u, 0.7, 0.95)) * np.sin(2 * a) ** 2
    y = half * np.sin(a) ** 0.85 * waist
    z = 270 + (top - 270) * np.cos(a) ** 0.75
    x = -2100 + 4200 * u + (140 * (1 - ramp(u, 0, 0.22)) - 140 * ramp(u, 0.8, 1)) * np.sin(a) ** 2
    return np.stack([x, -y, z], -1)


def put(name, data):
    (work / name).write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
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


columns = dict(Nose=0, FrontA=0.09, FrontB=0.27, Cowl=0.4, Post=0.62, RearA=0.72, RearB=0.9, Tail=1)
paths, truth_lines = [], {}


def line(name, family, role, pts, side="paired", cv_max=28):
    truth_lines[name] = pts
    paths.append(dict(id=name, family=family, type=role, marks_mm=pts.tolist(), side=side,
                      mirror=side == "paired", max_cv=cv_max, source="Analytic body"))  # fmt: skip


wide = np.linspace(0, 1, 25)
line("Center", "longitudinal", "section", body(wide, 0) * [1, 0, 1], "center")
for name, s, family, role in (
    ("Rail", 0.42, "roof", "trim"),
    ("Shoulder", 0.68, "side_glass", "glass"),
    ("Sill", 1, "rocker", "trim"),
):
    line(name, family, role, body(wide, s))
for name, u in columns.items():
    line("Ring" + name, "cross_sections", "section", body(u, np.linspace(0, 1, 19)))
for name, u, family in (("ArchF", 0.18, "front_arch"), ("ArchR", 0.81, "rear_arch")):
    th = np.linspace(0, np.pi, 19)
    line(name, family, "opening", body(u - 0.075 * np.cos(th), 1 - 0.24 * np.sin(th)))
for i, u in enumerate((0.045, 0.18, 0.335, 0.51, 0.81, 0.95)):
    line(f"Rib{i}", "between_guides", "section", body(u, np.linspace(0, 0.7, 15)))
# Never used to shape the body. These boundaries lie on the true surface.
line("HoodSide", "hood", "shut", body(np.linspace(0.05, 0.3, 9), 0.55))
line("Lamp", "headlamp", "assembly", body(np.linspace(0.02, 0.07, 7), np.linspace(0.5, 0.75, 7)))
line("BumperF", "front_bumper", "shut", body(np.linspace(0.06, 0.08, 7), np.linspace(0.75, 0.95, 7)))
line("DoorCut", "doors", "shut", body(np.linspace(0.56, 0.5, 13), np.linspace(0.45, 0.97, 13)))
line("TailLamp", "tail_lamp", "assembly", body(np.linspace(0.93, 0.98, 7), np.linspace(0.6, 0.75, 7)))
line("BumperR", "rear_bumper", "shut", body(np.linspace(0.93, 0.92, 7), np.linspace(0.75, 0.96, 7)))
line("DeckSide", "deck", "shut", body(np.linspace(0.8, 0.97, 9), 0.4))
line("ScreenSide", "windscreen", "glass", body(np.linspace(0.31, 0.45, 9), np.linspace(0.5, 0.36, 9)))
line("RearGlassSide", "rear_glass", "glass", body(np.linspace(0.68, 0.79, 9), np.linspace(0.34, 0.42, 9)))
loop = np.linspace(0, 2 * np.pi, 41)[:-1]
box = lambda t: np.sign(t) * np.abs(t) ** 0.35
door = body(0.52 + 0.085 * box(np.cos(loop)), 0.72 + 0.19 * box(np.sin(loop)))
paths.append(dict(id="DoorLoop", family="doors", type="shut", marks_mm=door.tolist(), side="paired", mirror=True,
                  closed=True, max_cv=60, source="Analytic body"))  # fmt: skip
# A whole set of shut lines that share gaps: two doors per side on one pillar, hood, deck, bumper corners.
bow = np.linspace(-np.pi / 2, np.pi / 2, 21)
soft = lambda t, k: np.sign(t) * np.abs(t) ** k
for name, family, pts in (
    ("HoodCut", "hood", body(0.175 + 0.115 * soft(np.sin(bow), 0.4), 0.5 * soft(np.cos(bow), 0.4))),
    ("DeckCut", "deck", body(0.885 + 0.075 * soft(np.sin(bow), 0.4), 0.4 * soft(np.cos(bow), 0.4))),
    ("Pillar", "doors", body(np.linspace(0.535, 0.525, 13), np.linspace(0.525, 0.905, 13))),
    ("Corner", "front_bumper", body(np.linspace(0.133, 0.002, 13), np.linspace(0.8, 0.76, 13))),
):
    if name in ("HoodCut", "DeckCut"):
        pts[[0, -1], 1] = 0
    line(name, family, "shut", pts)
outline = body(0.53 + 0.165 * soft(np.cos(loop), 0.3), 0.72 + 0.19 * soft(np.sin(loop), 1))
paths.append(dict(id="Doors", family="doors", type="shut", marks_mm=outline.tolist(), side="paired", mirror=True,
                  closed=True, max_cv=60, source="Analytic body"))  # fmt: skip
# Glass, lamps and the roof joint become fitted parts after the cut.
for name, family, pts in (
    ("ScreenCut", "windscreen", body(0.385 + 0.08 * soft(np.sin(bow), 0.4), 0.36 * soft(np.cos(bow), 0.4))),
    ("BackCut", "rear_glass", body(0.745 + 0.05 * soft(np.sin(bow), 0.4), 0.34 * soft(np.cos(bow), 0.4))),
):
    pts[[0, -1], 1] = 0
    line(name, family, "glass", pts)
line("RoofCut", "roof", "shut", body(np.linspace(0.4645, 0.6955, 13), np.full(13, 0.22)))
for name, family, pts in (
    ("PaneLoop", "side_glass", body(0.54 + 0.115 * soft(np.cos(loop), 0.35), 0.52 + 0.085 * soft(np.sin(loop), 0.45))),
    ("LampLoop", "headlamp", body(0.05 + 0.03 * soft(np.cos(loop), 0.6), 0.61 + 0.085 * soft(np.sin(loop), 0.6))),
):
    paths.append(dict(id=name, family=family, type="glass" if family == "side_glass" else "assembly", marks_mm=pts.tolist(),
                      side="paired", mirror=True, closed=True, max_cv=60, source="Analytic body"))  # fmt: skip
held_out = ["HoodSide", "Lamp", "DoorCut", "TailLamp", "DeckSide", "ScreenSide", "RearGlassSide"]

U, V = np.meshgrid(np.linspace(0, 1, 2400), np.linspace(0, 1, 1100))
true = body(U, V).reshape(-1, 3)
tree = cKDTree(true)
size = dict(length=4200, width=float(2 * -true[:, 1].min()), height=float(true[:, 2].max()), source="Analytic body")


def camera(eye):
    eye = np.array(eye, float)
    back = (eye - [0, 0, 0.7]) / np.linalg.norm(eye - [0, 0, 0.7])
    right = np.cross([0, 0, 1], back)
    right /= np.linalg.norm(right)
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = np.column_stack([right, np.cross(back, right), back]), eye
    return dict(width=1600, height=1000, f_px=1900.0, matrix_world=M.tolist())


eyes = dict(A=(-6, -6, 1.8), B=(-6, 6, 1.8), H1=(-7, -4.5, 2.2), H2=(6.5, -5, 2.0))
cams = {k: camera(v) for k, v in eyes.items()}
for key in cams:
    im = np.full((1000, 1600, 3), 170, np.uint8)
    for pts in truth_lines.values():
        uv = project(projection(cams[key]), pts / 1000)
        cv.polylines(im, [np.round(uv).astype(np.int32)], False, (30, 30, 30), 3, cv.LINE_AA)
    cv.imwrite(str(work / (key + ".png")), im)
plan = template({k: dict(image=k + ".png", decision="use", size=[1600, 1000]) for k in ("A", "B")})
put("lineplan.json", plan)
put("paths.json", dict(cameras={k: cams[k] for k in ("A", "B")}, paths=paths))
car("draft", work / "lineplan.json", "draft", "--request", work / "paths.json", code=2)
blend = work / "draft/Draft.blend"
photos = {}
for key in ("H1", "H2"):
    P = projection(cams[key])
    photos[key] = dict(image=key + ".png", size=[1600, 1000], camera=cams[key], samples=[
        dict(id=n, curve=n + ".direct", side="negative", basis="shut",
             pixel=project(P, truth_lines[n][3] / 1000).tolist()) for n in held_out + ["Rail", "Shoulder"]])  # fmt: skip
car("spotcheck", put("held.json", dict(photos=photos)), "check", "--blend", blend, code=2)
over = dict(reason="Test guide that crosses hood, screen, roof and deck in one stroke", seen_in=["H1.png"])
car("estimate", put("estimate.json", dict(
    exceptions={f"{n}.{k}": over for n in ("Rail", "Shoulder", "HoodSide", "DeckSide") for k in ("direct", "opposite")}
    | {f"ScreenCut.{k}": dict(over, reason="Coarse cutting loop of the test body, its corners overshoot a little") for k in ("direct", "opposite")},
    vehicle="Analytic body", variant="benchmark", car=size, draft="draft", held="check/report.json",
    absent={k: "Smooth test body" for k in ("roof_rail", "roof_parts", "grille", "front_duct", "front_lip", "front_fold", "side_duct",
                                            "side_fold", "rear_opening", "rear_fold", "roof_fold")},
    found={k: "Smooth test body, looked at every rendered view" for k in CHECKLIST} | dict(shoulder=["Shoulder"], roof_edge=["Rail"]),
)), "ask", code=2)  # fmt: skip
rep = json.loads((work / "ask/report.json").read_text(encoding="utf8"))
need(rep["approval_state"] == "AWAITING_ESTIMATE", [i for i in rep["issues"] if i["severity"] == "FAIL"])
car("confirm", put("yes.json", dict(
    origin="user_chat", decision="approve_estimates", review_id=rep["review_id"], report="ask/report.json",
    disclosed_id=rep["disclosed_id"], actual_reply="응 추정 포함해서 진행해줘",
)), "approved", code=0)  # fmt: skip

patches = []
names = list(columns)
at = lambda n: n + ".direct"
for a, b in zip(names[:-1], names[1:]):
    ra, rb = at("Ring" + a), at("Ring" + b)
    for row, top, low in (("Roof", "Center", at("Rail")), ("Side", at("Rail"), at("Shoulder")), ("Lower", at("Shoulder"), at("Sill"))):  # fmt: skip
        if row == "Lower" and a in ("FrontA", "RearA"):
            arch = at("ArchF" if a == "FrontA" else "ArchR")
            patches.append(dict(id=row + a, arch=arch, front=ra, rear=rb, top=top, sill=low))
            continue
        patches.append(dict(id=row + a, sides=[
            dict(curve=top, span=["@" + ra, "@" + rb]), dict(curve=rb, span=["@" + top, "@" + low]),
            dict(curve=low, span=["@" + rb, "@" + ra]), dict(curve=ra, span=["@" + low, "@" + top])]))  # fmt: skip
spec = dict(line_approval="approved/approval.json", object="Body", patches=patches, mirror=True,
            fit=["Rib*.direct"], check=[n + ".direct" for n in held_out])  # fmt: skip
r = car("shell", put("shell.json", spec), "body", "--blend", blend, "--trial", code=0)
made = json.loads((work / "body/report.json").read_text(encoding="utf8"))
need(r["status"] == "ESTIMATE" and r["basis"] == "estimated" and "Trial.blend" in r["artifacts"], r)
last = next(a for a in made["attempts"] if a["quads"] == made["brief"]["quads"])
need(made["brief"]["settled"], made["brief"])
need(last["topology"]["components"] == 1 and not last["topology"]["nonmanifold_edges"], last["topology"])
probe = work / "probe.py"
probe.write_text(
    "import bpy,sys,numpy as np\n"
    "o=bpy.data.objects['Body'];d=bpy.context.evaluated_depsgraph_get();m=o.evaluated_get(d).to_mesh()\n"
    "a=np.empty(len(m.vertices)*3);m.vertices.foreach_get('co',a)\n"
    "np.savez(sys.argv[-1],p=a.reshape(-1,3)*1000,n=len(o.data.polygons),sides=[len(f.vertices) for f in o.data.polygons],\n"
    " meshes=[x.name for x in bpy.data.objects if x.type=='MESH'],mods=[x.type for x in o.modifiers])\n"
)
import os, shutil

exe = os.environ.get("BLENDER_EXE") or shutil.which("blender")
subprocess.run([exe, "-b", "--factory-startup", "--disable-autoexec", str(work / "body/Trial.blend"),
                "--python-exit-code", "1", "-P", str(probe), "--", str(work / "body.npz")], check=True,
               capture_output=True)  # fmt: skip
with np.load(work / "body.npz") as f:
    need(set(f["sides"].tolist()) == {4} and f["meshes"].tolist() == ["Body"] and f["mods"].tolist() == ["SUBSURF"])
    p = f["p"] * [1, 1, 1]
d, _ = tree.query(np.c_[p[:, 0], -np.abs(p[:, 1]), p[:, 2]])
print("quads", last["quads"], "error mm median %.2f p95 %.2f max %.2f" % (np.median(d), np.percentile(d, 95), d.max()))
need(np.median(d) < 2 and np.percentile(d, 95) < 7 and d.max() < 13, np.median(d), np.percentile(d, 95), d.max())

# A polygon cage from the same lines. Every named line is an edge and nothing is solved for.
put("design.json", dict(
    vehicle="Analytic body", body="two box", theme="One smooth shell with a single soft shoulder line",
    volumes=dict(tub="carries everything", crown="grows out of the tub", wheels="round openings"),
    lines={"Shoulder": dict(kind="shoulder", rank=1, why="widest point", starts="nose", ends="tail"),
           "*": dict(kind="gap", rank=3, why="joints")},
    forms={"*": dict(form="free", why="bench"), "LowerCowl": dict(form="convex", why="tub")},
    measure=dict(front_hub=[-1344, 330], rear_hub=[1302, 330], wheel_mm=680,
                 lines=dict(belt="Shoulder", roof_rail="Rail", sill="Sill")),
    seen=dict(wheelbase_in_wheels=3.9),
))  # fmt: skip
r = car("design", work / "design.json", "reading", "--blend", blend)
need(r["status"] == "PASS" and abs(r["brief"]["proportions"]["wheelbase_in_wheels"] - 3.89) < 0.02, r)
panels = {}
for a, b in zip(names[:-1], names[1:]):
    ra, rb = "Ring" + a, "Ring" + b
    for row, top, low in (("Roof", "Center", "Rail"), ("Side", "Rail", "Shoulder"), ("Lower", "Shoulder", "Sill")):
        ta, tb, la, lb = (f"{c}*{q}" for c in (top, low) for q in (ra, rb))
        if row == "Lower" and a in ("FrontA", "RearA"):
            w = "ArchF" if a == "FrontA" else "ArchR"
            panels[row + a + "F"] = [f"Sill: {la} > {w}@start", f"{w}: {w}@start > {w}@0.3", f"{w}@0.3 > {ta}", f"{ra}: {ta} > {la}"]
            panels[row + a + "T"] = [f"{w}: {w}@0.3 > {w}@0.7", f"{w}@0.7 > {tb}", f"{top}: {tb} > {ta}", f"{ta} > {w}@0.3"]
            panels[row + a + "R"] = [f"{w}: {w}@0.7 > {w}@end", f"Sill: {w}@end > {lb}", f"{rb}: {lb} > {tb}", f"{tb} > {w}@0.7"]
        else:
            panels[row + a] = [f"{top}: {ta} > {tb}", f"{rb}: {tb} > {lb}", f"{low}: {lb} > {la}", f"{ra}: {la} > {ta}"]
mesh = dict(line_approval="approved/approval.json", design="design.json", object="Body", panels=panels)
r = car("cage", put("sharp.json", mesh), "sharp", "--blend", blend, "--trial", code=2)
need(r["status"] == "REVIEW" and r["brief"]["half_quads"] < 260 and r["brief"]["lines_as_edges"] == 14, r)
need({"Cage.blend", "cage.jpg"} <= {f.name for f in (work / "sharp").iterdir()}, "The working cage must be saved")
need(not (work / "sharp/Trial.blend").exists(), "Sharp lines are a working state")
codes = {i["code"] for i in json.loads((work / "sharp/report.json").read_text(encoding="utf8"))["assumptions"]}
need({"LINE_NOT_EDGE", "LINES_STILL_SHARP"} <= codes, codes)
r = car("cage", put("polygon.json", dict(mesh, stage="surface", creases=["Shoulder"], fold_radius_mm=9, check=held_out)),
        "polygon", "--blend", blend, "--trial", code=0)  # fmt: skip
need(r["status"] == "ESTIMATE" and "Trial.blend" in r["artifacts"], r)
made = json.loads((work / "polygon/report.json").read_text(encoding="utf8"))
need(max(v["maximum"] for v in made["measured"]["held"].values()) < 6, made["measured"]["held"])
need(made["how_made"]["panels_named_by_hand"] == len(panels), made["how_made"])
# A ridge that dies away inside the panels. Blender must land exactly where the plan says, or SUBD_MISMATCH stops it.
r = car("cage", put("fading.json", dict(mesh, stage="surface", creases=dict(Shoulder=dict(radius_mm=12, fade_mm=[600, 900])), check=held_out)),
        "fading", "--blend", blend, "--trial", code=0)  # fmt: skip
with np.load(work / "fading/plan-0.npz") as f:
    need(((f["strength"] > 0.02) & (f["strength"] < 0.98)).any(), "No partly creased edge was made")
unread = {k: v for k, v in mesh.items() if k != "design"}
need(car("cage", put("unread.json", unread), "unread", "--blend", blend)["status"] in ("ERROR", "FAIL"), "The car must be read first")
car("seams", put("cageseams.json", dict(line_approval="approved/approval.json", master="Body", lines=dict(Door="DoorLoop.direct"))),
    "cageseams", "--blend", work / "polygon/Trial.blend", "--trial", code=0)  # fmt: skip

# Rows alone give the same body. Nobody has to list patches.
auto = dict(line_approval="approved/approval.json", object="Body", check=[n + ".direct" for n in held_out],
            grid=dict(rows=["Center", at("Rail"), at("Shoulder"), at("Sill")], arches=["Arch*.direct"]),
            fit=["Rib*.direct"], creases=["Shoulder.direct"], fold_radius_mm=9)  # fmt: skip
net = car("network", put("rows.json", auto["grid"]), "network", "--blend", blend, code=2)
need(net["brief"]["arches"] == 2 and net["brief"]["half_quads"] > 100, net)
need(not list((work / "network").glob("*.blend")), "The dry run must not build anything")
r = car("shell", put("auto.json", auto), "auto", "--blend", blend, "--trial", code=0)
need(r["status"] == "ESTIMATE" and r["brief"]["settled"], r)
# Sheet metal takes no line without a radius, and a flat fold takes a wider one.
bent = next(a for a in json.loads((work / "auto/report.json").read_text(encoding="utf8"))["attempts"] if "folds" in a)
need(bent["folds"]["radius_mm"][0] >= 9 and bent["folds"]["radius_mm"][1] > 15 and not bent["hard_edges"], bent["folds"])

lost = dict(auto, creases=["Belt.direct"])
r = car("shell", put("lost.json", lost), "lost", "--blend", blend, "--trial", code=1)
need("Belt.direct is not a line of this body" in r["reason"], r)

# Parting lines come last. They are laid on the skin, then both doors are cut.
laid = dict(line_approval="approved/approval.json", master="Body", witness=[n + ".direct" for n in held_out[:4]],
            lines=dict(DoorL="DoorLoop.direct", DoorR="DoorLoop.opposite"))  # fmt: skip
trial = work / "auto/Trial.blend"
car("seams", put("seams.json", laid), "seams", "--blend", trial, "--trial", code=0)
cut = json.loads((work / "seams/cut.json").read_text(encoding="utf8"))
need(cut["shape_review"] == "pending" and cut["expected_islands"] == 3, cut)
cut["line_approval"] = "approved/approval.json"
r = car("cut", put("early.json", cut), "early", "--blend", work / "seams/Trial.blend", "--trial", code=2)
need("MASTER_SHAPE_UNCONFIRMED" in r["codes"], r)
need(len(cut["alternate_pitch_mm"]) == 5 and set(cut["alternate_pitch_mm"][0]) == {"DoorL", "DoorR"}, cut)
need(cut["flow"]["folds_mm"] and not cut["corners"], cut["flow"].keys())
cut.update(shape_review="approved")
r = car("cut", put("cut.json", cut), "cut", "--blend", work / "seams/Trial.blend", "--trial", code=0)
report = json.loads((work / "cut/report.json").read_text(encoding="utf8"))
# Two long closed lines on a full body, both sides at once, without a sliver.
need(r["status"] == "PASS" and "Trial.blend" in r["artifacts"] and report["islands_after"] == 3, r)
need(max(c["gap_error_mm"]["maximum"] for c in report["cuts"].values()) < 0.05, report["cuts"])
print("Both doors cut:", [a["status"] for a in report["attempts"]])
# Panels that share a gap. The pillar line ends on the door outline, hood and deck wrap over the body.
both = lambda n: {n + "L": n + ".direct", n + "R": n + ".opposite"}
whole = dict(laid, lines=dict(**both("Doors"), **both("Pillar"), **both("Corner"),
                              Hood=["HoodCut.direct", "HoodCut.opposite"], Deck=["DeckCut.direct", "DeckCut.opposite"]))  # fmt: skip
car("seams", put("whole.json", whole), "whole", "--blend", trial, "--trial", code=0)
cut = json.loads((work / "whole/cut.json").read_text(encoding="utf8"))
need(cut["expected_islands"] == 9, cut["expected_islands"])
need({c["id"]: c["joins"] for c in cut["cuts"]}["PillarL"] == ["DoorsL", "DoorsL"], cut["cuts"])
cut.update(shape_review="approved")
r = car("cut", put("panels.json", cut), "panels", "--blend", work / "whole/Trial.blend", "--trial", code=0)
report = json.loads((work / "panels/report.json").read_text(encoding="utf8"))
need(r["status"] == "PASS" and report["islands_after"] == 9, r)
need(max(c["gap_error_mm"]["maximum"] for c in report["cuts"].values()) < 0.05, report["cuts"])
need(report["cuts"]["PillarL"]["joint_samples"] > 1, report["cuts"]["PillarL"])
need(report["hard_edges"]["count"] == 0 and report["corners"]["measured"] > 20, report["hard_edges"])
need(report["corners"]["error_mm"]["maximum"] < 0.25, report["corners"])
parts = json.loads((work / "whole/report.json").read_text(encoding="utf8"))
need({c["id"]: c["gap_mm"] for c in cut["cuts"]} | {"Hood": 3.5, "PillarL": 4.5, "CornerL": 2.0}
     == {c["id"]: c["gap_mm"] for c in cut["cuts"]}, cut["cuts"])  # fmt: skip
need(len(parts["panels"]) == 9 and all(p["steepest_deg"] < 60 for p in parts["panels"][1:]), parts["panels"])
print("Nine panels cut:", [a["status"] for a in report["attempts"]])
need(report["arch_fold"]["folded_share"] > 0.95 and report["arch_fold"]["outline_mm"] < 0.5, report["arch_fold"])
# Glass, lamps and the roof joint. The cut stays as audited, and the parts must fit without touching.
glazed = dict(laid, lines=dict(**both("PaneLoop"), **both("LampLoop"), **both("RoofCut"),
                               Screen=["ScreenCut.direct", "ScreenCut.opposite"], Back=["BackCut.direct", "BackCut.opposite"]))  # fmt: skip
car("seams", put("glazed.json", glazed), "glazed", "--blend", trial, "--trial", code=0)
cut = json.loads((work / "glazed/cut.json").read_text(encoding="utf8"))
need(sorted(p["kind"] for p in cut["parts"]) == ["lamp"] * 2 + ["pane"] * 2 + ["screen"] * 2, cut["parts"])
need(sorted(q["kind"] for q in cut["strips"]) == ["moulding"] * 2 + ["seal"] * 4, cut["strips"])
cut.update(shape_review="approved")
r = car("cut", put("glazed_cut.json", cut), "glazed_cut", "--blend", work / "glazed/Trial.blend", "--trial", code=0)
r = car("dress", work / "glazed_cut.json", "dress", "--blend", work / "glazed_cut/Trial.blend", "--trial", code=0)
fit = json.loads((work / "dress/report.json").read_text(encoding="utf8"))
need("Trial.blend" in r["artifacts"] and {k: v["pieces"] for k, v in fit["objects"].items()}
     == dict(metal=2, screen=2, pane=2, lamp=2, bowl=2, seal=4, moulding=2), fit["objects"])  # fmt: skip
need(all(abs(p["depth_mm"] - dict(screen=1.5, pane=4, lamp=0)[p["kind"]]) < 0.1 for p in fit["parts"]), fit["parts"])
# The dressed file still holds the audited cut,.
r = car("cutcheck", work / "glazed_cut.json", "dress_check", "--blend", work / "dress/Trial.blend", code=0)
need(r["status"] == "PASS", r)
print("Fitted parts:", {k: v["pieces"] for k, v in fit["objects"].items()})
# The same pillar 23 mm short of the outline must be named, not guessed.
short = copy.deepcopy(whole)
short["join_mm"] = 0.5
r = car("seams", put("short.json", short), "short", "--blend", trial, "--trial", code=2)
need("SEAM_OPEN_END" in r["codes"] and "Trial.blend" not in r["artifacts"], r)
stray = dict(laid, lines=dict(Belt="Rib3.direct"))
r = car("seams", put("stray.json", stray), "stray", "--blend", trial, "--trial", code=2)
need("SEAM_OPEN_END" in r["codes"] and "Trial.blend" not in r["artifacts"], r)

# A declared fold is kept exactly, on both halves and in the evaluated surface.
fold = dict(spec, creases=["Shoulder.direct"], quad_mm=[140])
r = car("shell", put("fold.json", fold), "fold", "--blend", blend, "--trial", code=0)
sharp = json.loads((work / "fold/report.json").read_text(encoding="utf8"))["attempts"][-1]
need(sharp["creases"] == ["Shoulder.direct"] and sharp["limit_mm"] < 0.5, sharp["limit_mm"])

# Independent sections must notice a body that was never told about the crown.
blind = {k: v for k, v in spec.items() if k != "fit"}
blind.update(check=["Rib*.direct"], check_mm=8)
r = car("shell", put("blind.json", blind), "blind", "--blend", blend, "--trial", code=2)
need("HELD_CURVE_MISS" in r["codes"] and "Trial.blend" not in r["artifacts"], r)
# A missing patch still gives one open skin, but its neighbour with a wrong span is refused with a name.
wrong = copy.deepcopy(spec)
wrong["patches"][0]["sides"][1]["span"][1] = 0.9
r = car("shell", put("gap.json", wrong), "gap", "--blend", blend, "--trial", code=1)
need("mm apart" in r["reason"] and "RoofNose" in r["reason"], r)
island = copy.deepcopy(spec)
island["patches"] = [q for q in island["patches"] if not q["id"].endswith(("Cowl",))]
r = car("shell", put("island.json", island), "island", "--blend", blend, "--trial", code=2)
need("SEPARATE_SKINS" in r["codes"], r)
r = car("shell", put("free.json", {k: v for k, v in spec.items() if k != "line_approval"}), "free",
        "--blend", blend, "--trial", code=2)  # fmt: skip
need("LINES_OR_APPROVAL_REQUIRED" in r["codes"], r)
print("Body route passed")
