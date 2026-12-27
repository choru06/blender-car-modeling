"""A small flank with a door in it: every panel knows what it is, the joints come out of the table, the door opens, gets an inner side and leaves as a part on its hinge. Needs Blender."""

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


def car(tool, name, spec, want):
    (work / f"{name}.json").write_text(json.dumps(spec), encoding="utf8")
    p = subprocess.run([sys.executable, "-B", str(code / "car.py"), tool, str(work / f"{name}.json"), str(work / name), "--full"], capture_output=True, text=True)
    r = json.loads(p.stdout.strip().splitlines()[-1])
    need(p.returncode in want, name, r)
    return r


t = np.linspace(0, 1, 61)
arc = lambda a, b, lift: np.array(a, float) + (np.array(b, float) - a) * t[:, None] + np.array(lift, float) * 4 * (t * (1 - t))[:, None]
long = dict(Edge=arc([-900, 730, 1340], [900, 730, 1340], [0, 12, 6]), Belt=arc([-900, 800, 900], [900, 800, 900], [0, 15, 10]), Sill=arc([-900, 815, 380], [900, 815, 380], [0, 15, 0]), Low=arc([-900, 800, 260], [900, 800, 260], [0, 15, 0]))
at = lambda n, x: np.array([np.interp(x, long[n][:, 0], long[n][:, k]) for k in range(3)])
lines = dict(long, Roof=arc([-900, 0, 1420], [900, 0, 1420], [0, 0, 30]))
top = {-900: -900, -300: -120, 450: 450, 900: 900}  # the pillar leans back, or the glass in front of the hinge would swing into the roof
for n, x in dict(Front=-900, DoorF=-300, DoorR=450, Rear=900).items():
    lines[n + "U"] = arc(at("Edge", top[x]), at("Belt", x), [0, 18, 0])
    lines[n] = arc(at("Belt", x), at("Sill", x), [0, 22, 0])
    if x in (-900, 900):
        lines[n + "T"] = arc([x, 0, 1420], at("Edge", x), [0, 0, 18])
        lines[n + "L"] = arc(at("Sill", x), at("Low", x), [0, 3, 0])
nodes = {f"{n[0].lower()}{k}": f"{n}@x={top[x] if n == 'Edge' else x}" for n in ("Edge", "Belt", "Sill") for k, x in enumerate((-900, -300, 450, 900))} | dict(r0="Roof@start", r3="Roof@end", l0="Low@start", l3="Low@end")
flank = lambda a, b, front, rear, up, down: [f"{up}: {up[0].lower()}{a} > {up[0].lower()}{b}", f"{rear}: {up[0].lower()}{b} > {down[0].lower()}{b}", f"{down}: {down[0].lower()}{b} > {down[0].lower()}{a}", f"{front}: {down[0].lower()}{a} > {up[0].lower()}{a}"]
panels = dict(
    RoofC=["Roof: r0 > r3", "RearT: r3 > e3", ["Edge: e3 > e2", "Edge: e2 > e1", "Edge: e1 > e0"], "FrontT: e0 > r0"],
    PillarA=flank(0, 1, "FrontU", "DoorFU", "Edge", "Belt"), GlassF=flank(1, 2, "DoorFU", "DoorRU", "Edge", "Belt"), PillarC=flank(2, 3, "DoorRU", "RearU", "Edge", "Belt"),
    Fender=flank(0, 1, "Front", "DoorF", "Belt", "Sill"), DoorF=flank(1, 2, "DoorF", "DoorR", "Belt", "Sill"), Quarter=flank(2, 3, "DoorR", "Rear", "Belt", "Sill"),
    Rocker=[["Sill: s0 > s1", "Sill: s1 > s2", "Sill: s2 > s3"], "RearL: s3 > l3", "Low: l3 > l0", "FrontL: l0 > s0"],
)  # fmt: skip
(work / "lines.json").write_text(json.dumps({k: np.asarray(v).tolist() for k, v in lines.items()}), encoding="utf8")
spec = dict(lines="lines.json", panels=panels, nodes=nodes, folds={"Belt": dict(radius_mm=30), "Edge": dict(radius_mm=12)}, look=[["Glass*", "glass"], ["*", "paint"]], anatomy={"Rocker": "side"}, gaps={"DoorF*": None, "DoorR*": None, "Sill": None, "Edge": None}, even_mm=70)
r = car("live", "body", spec, (0, 2))
report = json.loads((work / "body/report.json").read_text(encoding="utf8"))
s = report["structure"]
need(s["roles"]["DoorF"] == "front_door" and s["roles"]["GlassF"] == "door_glass" and s["roles"]["Quarter"] == "side", s["roles"])
wide = {x["line"]: x["mm"] for x in report["gap_widths"]}
need(abs(wide["DoorF"] - 4.0) < 0.15 and abs(wide["DoorR"] - 4.0) < 0.15, "a door gap comes from the table", wide)
need({"PART_MISSING"} <= {i["code"] for i in report["issues"]} and "SPLIT_IN_ONE_PRESSING" not in r["codes"], r["codes"])
r = car("structure", "whole", dict(body="body"), (0, 2))
door = json.loads((work / "whole/report.json").read_text(encoding="utf8"))["opens"]["front_door"]
need(door["least_room_mm"] >= 2 and set(door["panels"]) == {"DoorF", "GlassF"}, door)
inner = {p["name"] for p in json.loads((work / "whole/inner.json").read_text(encoding="utf8"))}
need({"Front door shut face", "Front door frame", "Front door inner panel", "Front door seal"} <= inner, inner)
need((work / "whole/sections.jpg").stat().st_size > 5000 and (work / "whole/open.jpg").stat().st_size > 20000, "both pictures")
need(car("structure", "bare", dict(body="nowhere"), (1,))["status"] == "ERROR", "no body, no answer")
r = car("parts", "fitted", dict(body="body", parts=[dict(type="structure", name="Structure", **{"from": "whole"})]), (0, 2))
groups = json.loads((work / "whole/groups.json").read_text(encoding="utf8"))
r = car("asset", "asset", dict(car="fitted/Car.blend", name="Demo", groups=groups, formats=["glb"], levels=[0]), (0, 2))
checks = json.loads((work / "asset/roundtrip.json").read_text(encoding="utf8"))
need(len(checks["files"]) == 2, checks["issues"])
for row in checks["files"]:
    need("HINGE_ANGLE_LOST" not in row["codes"] and "HINGE_AXIS_CHANGED" not in row["codes"], row["codes"])
    for side in ("left", "right"):
        key = "Door_front_" + side
        need(row["pivots"][key][1] * (1 if side == "right" else -1) > 0, row["pivots"])
        sequence = row["motion"][key]
        need(len(sequence) == 7 and sequence[-1]["deg"] == row["hinges"][key]["angle"], key)
(work / "swing.py").write_text(f"""
import bpy, math, json
import numpy as np
from mathutils import Matrix
bpy.ops.wm.open_mainfile(filepath={str(work / 'asset/Demo.blend')!r})
hung = [o for o in bpy.data.objects if o.type == "EMPTY" and "opens_deg" in o]
assert sorted(o.name.rsplit("_", 1)[-1] for o in hung) == ["left", "right"], [o.name for o in hung]
for e in hung:
    kids = [o for o in e.children_recursive if o.type == "MESH"]
    assert any("shut face" in o.name.lower() or "inner" in o.name.lower() for o in kids) or len(kids) >= 2, [o.name for o in kids]
    far = lambda: max(abs((o.matrix_world @ v.co).y) for o in kids for v in o.data.vertices)
    shut = far()
    e.matrix_basis = e.matrix_basis @ Matrix.Rotation(math.radians(e["opens_deg"]), 4, "Z")
    bpy.context.view_layer.update()
    assert far() > shut + 0.45, f"{{e.name}} opens outwards: {{shut:.3f}} {{far():.3f}}"
print("SWUNG")
""", encoding="utf8")
p = subprocess.run([exe, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(work / "swing.py")], capture_output=True, text=True)
need("SWUNG" in p.stdout, p.stdout[-1500:], p.stderr[-800:])
print("STRUCTURE PASS")
