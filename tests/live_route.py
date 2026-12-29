"""Lines in, body out, and the body follows a line that is moved afterwards. Needs Blender."""

import json, os, subprocess, sys
from pathlib import Path
import numpy as np

work = Path(sys.argv[1])
work.mkdir(parents=True)
code = Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"
exe = os.environ.get("BLENDER_EXE", "blender")


def need(ok, *why):
    if not ok:
        raise SystemExit("FAILED " + " ".join(map(str, why)))


def car(name, spec, want):
    (work / f"{name}.json").write_text(json.dumps(spec), encoding="utf8")
    p = subprocess.run([sys.executable, "-B", str(code / "car.py"), "live", str(work / f"{name}.json"), str(work / name), "--full"], capture_output=True, text=True)
    r = json.loads(p.stdout.strip().splitlines()[-1])
    need(p.returncode in want, name, r)
    return r


t = np.linspace(0, 1, 41)
arc = lambda a, b, lift: (np.array(a) + (np.array(b) - a) * t[:, None] + np.array(lift) * 4 * (t * (1 - t))[:, None]).tolist()
lines = dict(
    Roof=arc([-900, 0, 1400], [900, 0, 1400], [0, 0, 40]), Edge=arc([-900, 620, 1330], [900, 620, 1330], [0, 0, 40]),
    Belt=arc([-900, 800, 900], [900, 800, 900], [0, 25, 20]), Sill=arc([-900, 820, 350], [900, 820, 350], [0, 15, 0]),
    Front1=arc([-900, 0, 1400], [-900, 620, 1330], [0, 0, 15]), Front2=arc([-900, 620, 1330], [-900, 800, 900], [0, 20, 0]), Front3=arc([-900, 800, 904], [-900, 820, 350], [0, 20, 0]),
    Rear1=arc([900, 0, 1400], [900, 620, 1330], [0, 0, 15]), Rear2=arc([900, 620, 1330], [900, 800, 900], [0, 20, 0]), Rear3=arc([900, 800, 900], [900, 820, 350], [0, 20, 0]),
)  # fmt: skip
panels = dict(
    Top=["Roof: a > b", "Rear1: b > c", "Edge: c > d", "Front1: d > a"],
    Glass=["Edge: d > c", "Rear2: c > e", "Belt: e > f", "Front2: f > d"],
    Door=["Belt: f > e", "Rear3: e > g", "Sill: g > h", "Front3: h > f"],
)
nodes = dict(a="Roof@start", b="Roof@end", c="Edge@end", d="Edge@start", e="Belt@end", f="Belt@start", g="Sill@end", h="Sill@start")
spec = dict(lines="lines.json", panels=panels, nodes=nodes, folds={"Belt": dict(radius_mm=20), "Edge": dict(radius_mm=12)}, look=[["Glass", "glass"], ["*", "paint"]])
(work / "lines.json").write_text(json.dumps(lines), encoding="utf8")
r = car("body", spec, (0,))
need(r["brief"]["lines"] == 10 and r["brief"]["skin_to_line_mm"] < 3 and r["brief"]["welded_ends"] >= 2, r["brief"])
made = json.loads((work / "body/report.json").read_text(encoding="utf8"))["how_made"]
need(made["hand_moved_polygons"] == 0, made)
# Another material is another mesh. The two share the drawn line, not a point.
with np.load(work / "body/plan.npz") as z:
    P, Q, owner = z["points"], z["quads"], [str(o).rstrip("~") for o in z["owner"]]
rows = json.loads((work / "body/report.json").read_text(encoding="utf8"))
need(sorted(p["material"] for p in rows["parts"]) == ["glass", "paint", "paint"], rows["parts"])
need(all(r.get("between_materials") for r in rows["character_lines"]), rows["character_lines"])
glass = {int(v) for q, o in zip(Q, owner) if o == "Glass" for v in q}
paint = {int(v) for q, o in zip(Q, owner) if o != "Glass" for v in q}
need(not glass & paint and glass and paint, "glass and paint share points")
belt = np.array(json.loads((work / "body/used.json").read_text(encoding="utf8"))["Belt"])
dense = np.stack([np.interp(np.linspace(0, len(belt) - 1, 4000), range(len(belt)), belt[:, c]) for c in range(3)], 1)
for side in (glass, paint):
    rim = P[[v for v in side if P[v, 1] > 0 and np.linalg.norm(dense - P[v], axis=1).min() < 3]]
    need(len(rim) >= 3 and np.ptp(rim[:, 0]) > 1700, "both rims follow the belt", len(rim))
# A line that shapes nothing is named, a wrong side is refused with a reason.
(work / "lines.json").write_text(json.dumps(dict(lines, Stray=arc([0, 700, 600], [100, 700, 600], [0, 0, 0]))), encoding="utf8")
need("LINE_NOT_USED" in car("stray", spec, (2,))["codes"], "stray line")
need("Unexpected field" in car("typo", dict(spec, pannels={}), (1,))["reason"], "typo")

# An agent edits by command. Neighbours come along, loose ends are named, details lie on the skin.
crease = arc([-500, 830, 600], [500, 830, 620], [0, 0, 8])
(work / "lines.json").write_text(json.dumps(lines), encoding="utf8")
(work / "more.json").write_text(json.dumps(dict(Crease=crease)), encoding="utf8")
r = car("loose", dict(spec, details="more.json"), (2,))
need("LOOSE_DETAIL" in r["codes"] and r["brief"]["loose_ends"] == 2 and r["brief"]["details"] == 1, r)
fix = [dict(op="connect", line="Crease@start", to="Front3", up_to_mm=500), dict(op="connect", line="Crease@end", to="Rear3", up_to_mm=500), dict(op="move", line="Belt", by_mm=[0, 10, 0])]
r = car("fixed", dict(spec, details="more.json", edits=fix), (0,))
need(r["brief"]["loose_ends"] == 0 and (work / "fixed/views.jpg").stat().st_size > 20000, r)
row = json.loads((work / "fixed/report.json").read_text(encoding="utf8"))["edits"][2]
need(set(row["took_along"]) == {"Front2", "Front3", "Rear2", "Rear3"}, row)
kept = json.loads((work / "fixed/details.json").read_text(encoding="utf8"))["Crease"]
need(kept["off_skin_mm"] < 25 and kept["side"] == "paired", kept["off_skin_mm"])
# Parting lines and edges of their own come in the same run.
r = car("parted", dict(spec, finish=False, look=[["*", "paint"]], folds={"Belt": dict(radius_mm=30, hold=0.9), "Edge": "crisp"}, gaps=dict(Belt=4, Nothing=3)), (2,))
need("GAP_NOT_CUT" in r["codes"], r["codes"])
rows = {x["line"]: x for x in json.loads((work / "parted/report.json").read_text(encoding="utf8"))["character_lines"]}
need(rows["Edge"]["kind"] == "bevel" and 3 < rows["Edge"]["radius_mm"] <= 4.1 and rows["Edge"]["bevel_mm"] > 0.5, rows)
need(rows["Belt"]["kind"] == "shut line", rows["Belt"])  # its lips roll in, a bevel would tear them
(work / "open.py").write_text(f"""
import bpy
import numpy as np
bpy.ops.wm.open_mainfile(filepath={str(work / 'parted/Live.blend')!r})
ob = bpy.data.objects["Body"]
def shells():
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    me = ob.evaluated_get(dg).to_mesh()
    P = np.array([v.co for v in me.vertices]) * 1000
    top = list(range(len(P)))
    def f(x):
        while top[x] != x:
            top[x] = top[top[x]]
            x = top[x]
        return x
    for e in me.edges:
        top[f(e.vertices[0])] = f(e.vertices[1])
    return P, np.array([f(i) for i in range(len(P))])
P, one = shells()
opened = len(set(one))
ob.modifiers["Parting lines"].show_viewport = False
P, whole = shells()
assert len(set(whole)) == 1, "Below the modifier the paint is one piece"
assert opened >= 3, "The belt separates the roof from both sides"
roll = ob.modifiers["Character lines"]
faces = lambda: len(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh().polygons)
with_edges = faces()
roll.show_viewport = False
assert with_edges > faces() + 200, "A bevel is made of faces"
roll.show_viewport = True
ob.modifiers["Parting lines"].show_viewport = True
bpy.context.view_layer.update()
me = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
names = [m.name for m in ob.data.materials] + [m.name for m in bpy.data.materials]
P2 = np.array([v.co for v in me.vertices]) * 1000
from mathutils.kdtree import KDTree
near = KDTree(len(P))
for i, p in enumerate(P):
    near.insert(p, i)
near.balance()
deep = max(near.find(p)[2] for p in P2)
assert 20 < deep < 45, deep  # the flange goes down about 28 mm
lip = np.array([d.value for d in me.attributes["lip_mm"].data])
mid = lip[(np.abs(P2[:, 0]) < 300) & (np.abs(P2[:, 2] - 920) < 40) & (P2[:, 1] > 780) & (lip > 0.1)]
assert len(mid) and np.abs(mid - 2).max() < 0.05, f"A gap of 4 mm is 4 mm wide: {{mid.min()}} {{mid.max()}}"
ob.modifiers["Parting lines"].show_viewport = False
print("PARTS", opened)
""", encoding="utf8")
p = subprocess.run([exe, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(work / "open.py")], capture_output=True, text=True)
need("PARTS" in p.stdout, p.stdout[-1200:], p.stderr[-800:])
# The finished body has the same gap without any modifier: parts apart, one width from end to end, flange and seal, nothing torn.
r = car("finished", dict(spec, look=[["*", "paint"]], folds={"Belt": dict(radius_mm=30, hold=0.9), "Edge": "crisp"}, gaps=dict(Belt=4)), (0, 2))
need(not {"GAP_UNEVEN", "LIP_NIBBLED", "SHEET_WAVY", "NET_FOLDED"} & set(r["codes"]), r["codes"])
wide = {x["line"]: x for x in json.loads((work / "finished/report.json").read_text(encoding="utf8"))["gap_widths"]}["Belt"]
need(wide["even_percent"] == 100 and abs(wide["mm"] - 4) < 0.1, wide)
with np.load(work / "finished/finished.npz") as z:
    need(set(z["kind"].tolist()) == {0, 1, 2, 3} and {"field", "cell"} <= set(z.files), "lips, flanges and seals")
    full = len(z["quads"])
with np.load(work / "finished/light.npz") as z:  # what goes into the file has squares only where the metal bends
    few = len(z["quads"])
need(5000 < full and few < 0.6 * full, few, full)
(work / "shut.py").write_text(f"""
import bpy
bpy.ops.wm.open_mainfile(filepath={str(work / 'finished/Live.blend')!r})
ob, cage = bpy.data.objects["Body"], bpy.data.objects["Cage"]
assert [m.name for m in ob.modifiers] in ([], ["Fillets", "Fillet roll", "Fillet light"]) and len(cage.modifiers) and cage.hide_render, "The body is done but for the radii of its lines, the cage waits beside it"
assert "custom_normal" in ob.data.attributes and len(ob.data.polygons) == {few} and "Net" in bpy.data.objects
print("SHUT")
""", encoding="utf8")
p = subprocess.run([exe, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(work / "shut.py")], capture_output=True, text=True)
need("SHUT" in p.stdout, p.stdout[-1200:], p.stderr[-800:])
# A closed line inside a panel becomes a panel and is cut. A bar stands between two lines.
a = np.linspace(0, 2 * np.pi, 49)
door = np.c_[-50 + 80 * np.cos(a), np.full(49, 850.0), 620 + 80 * np.sin(a)].tolist()
(work / "round.json").write_text(json.dumps(dict(Cap=door, RailT=arc([-600, 480, 1440], [600, 480, 1440], [0, 0, 40]), RailB=arc([-600, 480, 1385], [600, 480, 1385], [0, 0, 40]))), encoding="utf8")
r = car("cap", dict(spec, details="round.json", inset=dict(Cap="Door"), gaps={"Cap_*": 3}, sweeps=dict(Rail=dict(top="RailT", base="RailB", width_mm=30), Raised=dict(top="RailT", base="RailB", width_mm=30, bar_mm=16, foot_mm=[50, 25], web=True)), fades={k + e: "stands on the roof" for k in ("RailT", "RailB") for e in ("@start", "@end")}), (0, 2))
got = json.loads((work / "cap/report.json").read_text(encoding="utf8"))
need(any("Cap" in p["panels"] for p in got["parts"]) and "GAP_NOT_CUT" not in r["codes"], got["parts"], r["codes"])
need(got["brief"]["finished"] is False and any("light in photos" in x for x in got["missing"]), got["missing"])
need(not any("shut line" in x for x in got["missing"]), got["missing"])
with np.load(work / "cap/skin.npz") as z:
    P = z["points"]
ring = P[(np.abs(np.hypot(P[:, 0] + 50, P[:, 2] - 620) - 80) < 6) & (P[:, 1] > 0)]
need(len(ring) > 30, "the cap keeps its round edge", len(ring))
# A raised rail: a bar with a foot at either end and a black plate behind the opening
(work / "raised.py").write_text(f"""import bpy
bpy.ops.wm.open_mainfile(filepath={str(work / "cap/Live.blend")!r})
o = bpy.data.objects["Raised"]
P = [v.co * 1000 for v in o.data.vertices]
bar = [i for f in o.data.polygons if f.material_index == 0 for i in f.vertices]
mid = [P[i].z for i in bar if abs(P[i].x) < 100]
foot = [P[i].z for i in bar if P[i].x < -570]
print("RAISED", round(max(mid) - min(mid), 1), round(min(mid) - min(foot), 1), len(o.data.materials), bpy.data.objects["Rail"].data.vertices[0].co.z < o.data.vertices[60].co.z)
""", encoding="utf8")
p = subprocess.run([exe, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(work / "raised.py")], capture_output=True, text=True)
said = next((x.split() for x in p.stdout.splitlines() if x.startswith("RAISED")), None)
need(said and 15 < float(said[1]) < 25 and float(said[2]) > 25 and said[3] == "2", "a raised rail has air below its bar", said, p.stdout[-800:], p.stderr[-800:])
# One calm function per side: the net is set down on it, and rims of other materials still meet it.
r = car("formed", dict(spec, forms=dict(Side=dict(over="side", panels=["Door"], stiff=0.05), Roof=dict(over="top", panels=["Top"]), Pane=dict(over="flat", panels=["Glass"]))), (0, 2))
need(r["brief"]["skin_to_line_mm"] < 6, "skin follows the lines on a form", r["brief"])
need("forms" in car("no form", dict(spec, forms=dict(Side=dict(panels=["Door"]))), (1,))["reason"], "a form says over what it lies")
# Parts are bolted on: real geometry, a mesh each, an opening where a handle is let in.
ring = lambda x, z, a, b: [[x + a * np.cos(k), 850.0, z + b * np.sin(k)] for k in np.linspace(0, 2 * np.pi, 40, endpoint=False)]
parts = [dict(type="wheel", name="Wheel", centre_mm=[-500, 760, 320], tyre="205/55R16"), dict(type="well", name="Well", line=[[-900 + 20 * k, 840.0, 350 + 400 * np.sin(k / 40 * np.pi)] for k in range(41)], to_mm=500),
         dict(type="slab", name="Badge", line=ring(300, 700, 60, 25), material="chrome"), dict(type="tube", name="Trim", line="Belt", material="chrome"), dict(type="recess", name="Window well", panel="Glass", deep_mm=30, material="liner"),
         dict(type="bar", name="Blade", between=[[[-200, 850, 600], [0, 850, 600], [200, 850, 600]], [[-200, 850, 580], [0, 850, 580], [200, 850, 580]]], material="plastic"), dict(type="box", name="Plate", centre_mm=[0, 0, 300], size_mm=[400, 300, 20], material="liner"),
         dict(type="handle", name="Handle", dish=ring(0, 720, 110, 40), grip=[[[-95, 850, 738], [0, 850, 738], [95, 850, 738]], [[-95, 850, 712], [0, 850, 712], [95, 850, 712]]]), dict(type="mirror", name="Mirror", outline=[[850 + 100 + 95 * np.cos(k), 1000 + 65 * np.sin(k)] for k in np.linspace(0, 2 * np.pi, 24, endpoint=False)], glass_x_mm=-560, foot_mm=[-650, 800, 930])]
(work / "parts.json").write_text(json.dumps(dict(body="body", parts=parts)), encoding="utf8")
p = subprocess.run([sys.executable, "-B", str(code / "car.py"), "parts", str(work / "parts.json"), str(work / "fitted"), "--full"], capture_output=True, text=True)
r = json.loads(p.stdout.strip().splitlines()[-1])
need(p.returncode == 0 and r["brief"]["parts"] == 9 and r["brief"]["quads_percent"] > 90, r)
(work / "look.py").write_text(f"""
import bpy
bpy.ops.wm.open_mainfile(filepath={str(work / 'fitted/Car.blend')!r})
d = bpy.context.evaluated_depsgraph_get()
body = bpy.data.objects["Body"].evaluated_get(d).to_mesh()
at = lambda x, z: sum(1 for f in body.polygons if abs(f.center.x - x) < 0.05 and abs(f.center.z - z) < 0.015 and f.center.y > 0.7)
assert at(0.0, 0.72) == 0 and at(0.4, 0.72) > 0, "The door is open where the handle goes in"
tyre = bpy.data.objects["Wheel tyre"].evaluated_get(d)
assert abs(tyre.dimensions.z - 0.632) < 0.01 and tyre.dimensions.y > 1.6, "Both wheels, true size"
assert all(len(o.data.materials) == 1 for o in bpy.data.collections["Parts"].all_objects), "One material per part"
print("FITTED")
""", encoding="utf8")
p = subprocess.run([exe, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(work / "look.py")], capture_output=True, text=True)
need("FITTED" in p.stdout, p.stdout[-1500:], p.stderr[-800:])
# Taken apart for use elsewhere: a door of its own on each side with its hinge in front, wheels that turn about their centre, unwrapped, in two densities.
(work / "asset.json").write_text(json.dumps(dict(car="fitted/Car.blend", name="Demo", groups={"Door": dict(panels="Door Glass", parts="Handle*|Mirror*", sides=True, hinge="front")}, wheels=dict(Wheel=["wheel*"]), formats=["glb"], levels=[1, 0], true_mm=dict(length=1818))), encoding="utf8")
p = subprocess.run([sys.executable, "-B", str(code / "car.py"), "asset", str(work / "asset.json"), str(work / "asset"), "--full"], capture_output=True, text=True)
need(p.returncode in (0, 2), p.stdout[-800:], p.stderr[-400:])
r = json.loads((work / "asset/report.json").read_text(encoding="utf8"))
need({"Door_left", "Door_right", "Wheel_left", "Wheel_right"} <= set(r["pivots"]) and r["pivots"]["Door_left"][0] < -850 and abs(r["pivots"]["Wheel_left"][2] - 320) < 5 and -506 < r["pivots"]["Wheel_left"][0] < -503 and "STRETCHED" in {i["code"] for i in r["issues"]}, r["pivots"])
need(all(o["unwrapped"] for o in r["objects"]) and r["densities"]["LOD0"]["triangles"] > 1.4 * r["densities"]["LOD1"]["triangles"], r["densities"])
need((work / "asset/Demo_LOD0.glb").stat().st_size > 20000 and {o["name"] for o in r["objects"]} >= {"Door_left_paint", "Door_left_glass"}, [o["name"] for o in r["objects"]])
for part in ("Door", "Wheel"):
    need(r["pivots"][part + "_left"][1] < 0 < r["pivots"][part + "_right"][1], "Driver side naming", r["pivots"])
# Even squares, whatever the lines do. Paint needs photos that are kept back, or nobody can tell whether it helped.
even = car("even", dict(spec, even_mm=100), (0, 2))
with np.load(work / "even/plan.npz") as z:
    P, Q = z["points"], z["quads"]
size = np.linalg.norm(P[Q] - P[np.roll(Q, -1, 1)], axis=2)
need(np.percentile(size, 95) < 160 and np.median(size) > 50, "even net", np.percentile(size, [5, 50, 95]))
(work / "cams.json").write_text(json.dumps(dict(cameras={})), encoding="utf8")
need("hold_out" in car("proof", dict(spec, cameras="cams.json", paint=dict(images=dict(A="a.jpg", B="b.jpg", C="c.jpg"))), (1,))["reason"], "paint without proof")
# Round after round: a line drawn a little too deep dents the door. The loop finds a cure, keeps it, and says what is left.
bad = {k: np.array(v) for k, v in lines.items()}
x = np.linspace(-900, 900, 41)
bad["Mid"] = np.c_[x, 822 + 9 * np.sin(x / 1800 * 2 * np.pi * 3) + 16 * (1 - (x / 900) ** 2), np.full(41, 640.0)]
bad["Front3"] = np.vstack([bad["Front3"][:19], [bad["Mid"][0]], bad["Front3"][20:]])
bad["Rear3"] = np.vstack([bad["Rear3"][:19], [bad["Mid"][-1]], bad["Rear3"][20:]])
(work / "bad.json").write_text(json.dumps({k: np.asarray(v).tolist() for k, v in bad.items()}), encoding="utf8")
two = dict(panels, Door=["Belt: f > e", "Rear3: e > m2", "Mid: m2 > m1", "Front3: m1 > f"], Low=["Mid: m1 > m2", "Rear3: m2 > g", "Sill: g > h", "Front3: h > m1"])
rough = dict(spec, lines="bad.json", panels=two, nodes=dict(nodes, m1="Mid@start", m2="Mid@end"), even_mm=120, folds={"Belt": dict(radius_mm=20)})
(work / "rough.json").write_text(json.dumps(rough), encoding="utf8")
(work / "ideas.json").write_text(json.dumps(dict(tries=[dict(must=True, why="photo A shows the belt edge rolling softer", set=[[["folds", "Belt", "radius_mm"], 24]]), dict(why="the middle line is drawn with a wobble", edit=[dict(op="smooth", line="Mid", points=3)])])), encoding="utf8")
p = subprocess.run([sys.executable, "-B", str(code / "car.py"), "polish", str(work / "rough.json"), str(work / "better"), "--minutes", "0.7", "--jobs", "1", "--tries", str(work / "ideas.json"), "--full"], capture_output=True, text=True)
r = json.loads(p.stdout.strip().splitlines()[-1])
need(p.returncode in (0, 2), r)
b = r["brief"]
need(b["accepted"] >= 1 and b["score"][1] < 0.7 * b["score"][0], b)
idea = json.loads((work / "better/report.json").read_text(encoding="utf8"))["agent_ideas"][0]
need(idea["gain"] > 0, idea)
need(json.loads((work / "better/best.json").read_text(encoding="utf8"))["folds"]["Belt"]["radius_mm"] == 24, "what a photo shows stays in")
need((work / "better/whole.jpg").stat().st_size > 5000, "picture of the whole car")
need((work / "better/body/Live.blend").is_file() and (work / "better/worst.jpg").stat().st_size > 5000, "body and picture")
again = car("again", dict(json.loads((work / "better/best.json").read_text(encoding="utf8")), **{k: v for k, v in dict(lines="better/" + json.loads((work / "better/best.json").read_text(encoding="utf8"))["lines"]).items()}), (0, 2))
need(again["brief"]["quads_per_half"] > 20, "best.json goes on from here")
need("missing piece" in car("far", dict(spec, details="more.json", edits=[dict(op="connect", line="Crease@end", to="Rear3")]), (1,))["reason"], "wide gap")

(work / "move.py").write_text(f"""
import bpy, sys
import numpy as np
sys.path.insert(0, {str(code)!r})
from live_build import evaluated
bpy.ops.wm.open_mainfile(filepath={str(work / 'body/Live.blend')!r})
ob = bpy.data.objects["Cage"]
ob.modifiers["Round"].show_viewport = ob.modifiers["Parting lines"].show_viewport = False
rest = np.array([v.co for v in ob.data.vertices])
a = evaluated(ob, ["co"])["co"]
assert np.abs(a - rest).max() < 1e-5, "The body must open exactly as it was built"
line = next(o for o in bpy.data.collections["Lines"].objects if o["line"] == "Belt")
assert len(line.data.splines[0].bezier_points) <= 4, "A calm line needs few handles"
for p in line.data.splines[0].bezier_points:
    p.co.y += 0.05; p.handle_left.y += 0.05; p.handle_right.y += 0.05
line.data.update_tag()
bpy.context.view_layer.update()
b = evaluated(ob, ["co"])["co"]
d = (b - a) * 1000
at = ob.data.attributes
index = int(line.name[:3])
belt = [i for i in range(len(a)) if any(at["has_" + k].data[i].value and at["line_" + k].data[i].value == index for k in "ab")]
side = np.sign(a[belt, 1])
assert len(set(side)) == 2 and np.abs(d[belt, 1] * side - 50).max() < 1, "Both halves follow the one line"
far = np.abs(a[:, 1]) < 1e-6
assert np.abs(d[far]).max() < 1e-3, "The roof middle stays"
door = [i for i in range(len(a)) if i not in belt and 0.5 < a[i, 2] < 0.85]
assert door and 2 < np.abs(d[door, 1]).max() < 50, "The panel beside it bends along"
print("FOLLOWS")
""", encoding="utf8")
p = subprocess.run([exe, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(work / "move.py")], capture_output=True, text=True)
need("FOLLOWS" in p.stdout, p.stdout[-1500:], p.stderr[-800:])
# a line gets the turn it is asked for, and a pressed step runs from border to border
r = car("bent", dict(spec, look=[["*", "paint"]], even_mm=50, folds={"Belt": dict(radius_mm=6, turn_deg=24)}), (0, 2))
before = car("calm", dict(spec, look=[["*", "paint"]], even_mm=50, folds={"Belt": dict(radius_mm=6)}), (0, 2))
told = lambda n: next(x for x in json.loads((work / n / "report.json").read_text(encoding="utf8"))["character_lines"] if x["line"] == "Belt")["turn_deg"]
need(abs(told("bent") - 24) < 8 and told("bent") > told("calm") + 4, "turn", told("bent"), told("calm"))
car("pressed", dict(spec, look=[["*", "paint"]], folds={"Belt": dict(radius_mm=4, step_mm=8, step_side="Door", step_wide_mm=20, fade_mm=[150, 150])}), (0, 2))
(work / "peek.json").write_text(json.dumps(dict(body="pressed", cuts=[dict(across="x", at_mm=0, box=[600, 300, 900, 1000])])), encoding="utf8")
p = subprocess.run([sys.executable, "-B", str(code / "car.py"), "peek", str(work / "peek.json"), str(work / "seen")], capture_output=True, text=True)
told = json.loads((work / "seen/report.json").read_text(encoding="utf8"))["pictures"][0]
need(p.returncode == 0 and told["pieces"] > 10 and "Belt" in [x["line"] for x in told["lines"]] and (work / "seen/cut-1.png").exists(), "peek", p.stdout[-300:])
print("Live route passed")
