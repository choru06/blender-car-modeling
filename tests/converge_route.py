"""The whole loop on a car whose shape is known. The drawing has the roof 8 mm too low and the door gap 6 mm beside its place, the belt is right. converge has to find both by itself, from
three photos of the true car, and has to say so in numbers. Needs Blender."""

import json, os, subprocess, sys
from pathlib import Path
import cv2 as cv
import numpy as np

work = Path(sys.argv[1])
work.mkdir(parents=True)
code = Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"
W, H = 1200, 750


def need(ok, *why):
    if not ok:
        raise SystemExit("FAILED " + " ".join(map(str, why)))


def tool(name, spec, out, want=(0, 2)):
    (work / f"{out}.json").write_text(json.dumps(spec), encoding="utf8")
    p = subprocess.run([sys.executable, "-B", str(code / "car.py"), name, str(work / f"{out}.json"), str(work / out), "--full"], capture_output=True, text=True)
    need(p.returncode in want, name, out, p.stdout[-1500:], p.stderr[-600:])
    return json.loads((work / out / "report.json").read_text(encoding="utf8"))


t = np.linspace(0, 1, 61)
arc = lambda a, b, lift: np.array(a, float) + (np.array(b, float) - a) * t[:, None] + np.array(lift) * 4 * (t * (1 - t))[:, None]
true = dict(
    Roof=arc([-900, 0, 1400], [900, 0, 1400], [0, 0, 40]), Edge=arc([-900, 620, 1330], [900, 620, 1330], [0, 0, 40]),
    BeltA=arc([-900, 800, 900], [60, 822, 916], [0, 6, 5]), BeltB=arc([60, 822, 916], [900, 800, 900], [0, 6, 5]), SillA=arc([-900, 820, 350], [40, 834, 350], [0, 4, 0]), SillB=arc([40, 834, 350], [900, 820, 350], [0, 4, 0]),
    Gap=arc([60, 822, 916], [40, 834, 350], [0, 22, 0]),
    Front1=arc([-900, 0, 1400], [-900, 620, 1330], [0, 0, 15]), Front2=arc([-900, 620, 1330], [-900, 800, 900], [0, 20, 0]), Front3=arc([-900, 800, 900], [-900, 820, 350], [0, 20, 0]),
    Rear1=arc([900, 0, 1400], [900, 620, 1330], [0, 0, 15]), Rear2=arc([900, 620, 1330], [900, 800, 900], [0, 20, 0]), Rear3=arc([900, 800, 900], [900, 820, 350], [0, 20, 0]),
)  # fmt: skip
wrong = {n: X + np.c_[6 * (n == "Gap") * np.sin(np.pi * t), 0 * t, -8 * np.clip((X[:, 2] - 930) / 390, 0, 1)] for n, X in true.items()}
panels = dict(
    Top=["Roof: a > b", "Rear1: b > c", "Edge: c > d", "Front1: d > a"], Glass=["Edge: d > c", "Rear2: c > e", ["BeltB: e > k", "BeltA: k > f"], "Front2: f > d"],
    DoorF=["BeltA: f > k", "Gap: k > m", "SillA: m > h", "Front3: h > f"], DoorR=["BeltB: k > e", "Rear3: e > g", "SillB: g > m", "Gap: m > k"],
)  # fmt: skip
nodes = dict(a="Roof@start", b="Roof@end", c="Edge@end", d="Edge@start", e="BeltB@end", f="BeltA@start", g="SillB@end", h="SillA@start", k="Gap@start", m="Gap@end")
plan = lambda name: dict(lines=f"{name}-lines.json", panels=panels, nodes={k: (np.asarray(true[v.split("@")[0]])[0 if v.endswith("start") else -1] if name == "true" else np.asarray(wrong[v.split("@")[0]])[0 if v.endswith("start") else -1]).round(3).tolist() for k, v in nodes.items()}, gaps={"Gap": [5, 20], "Edge": [6, 20], "Belt?": [5, 20]}, look=[["Glass", "glass"], ["*", "paint"]])  # fmt: skip
for name, L in (("true", true), ("wrong", wrong)):
    (work / f"{name}-lines.json").write_text(json.dumps({n: X.tolist() for n, X in L.items()}), encoding="utf8")
tool("live", plan("true"), "true")


def look(eye):
    z = np.array(eye, float) - [0, 0, 0.8]
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = np.c_[x, np.cross(z, x), z], eye
    return dict(width=W, height=H, f_px=1720.0, matrix_world=M.tolist())


cams = dict(P1=look((-3.2, 4, 1.7)), P2=look((0.3, 5.2, 1.3)), P3=look((3.3, 3.9, 1.9)), P4=look((-1.6, 4.9, 1.9)))
(work / "cams.json").write_text(json.dumps(dict(cameras=cams)), encoding="utf8")
blank = np.zeros((H, W, 3), np.uint8)
for v in cams:
    cv.imwrite(str(work / f"{v}.png"), blank)
images = {v: f"{v}.png" for v in cams}
tool("shots", dict(body="true", cameras="cams.json", images=images, whole=True, samples=16), "photos")
rng = np.random.default_rng(1)
for v in cams:  # the pictures of the true car become photos: a sky behind it, a little blur and grain
    m = cv.imread(str(work / "photos" / f"model-{v}.png"), cv.IMREAD_UNCHANGED).astype(float)
    a, sky = m[..., 3:] / 255, np.linspace(225, 170, H)[:, None, None] * np.ones(3)
    cv.imwrite(str(work / f"{v}.png"), np.clip(cv.GaussianBlur(m[..., :3] * a + sky * (1 - a), (0, 0), 0.6) + rng.normal(0, 1.5, m[..., :3].shape), 0, 255).astype(np.uint8))

r = tool("converge", dict(plan="wrong.json", cameras="cams.json", images=images, rounds=1, moves=[["pull"]], pull=dict(unseen=1, cameras_stay=True), minutes=60), "loop") if (work / "wrong.json").write_text(json.dumps(plan("wrong")), encoding="utf8") else None
first, best = r["brief"]["first"], r["brief"]["best"]
print(json.dumps(r["brief"]["rounds"]))
need(any(x["kept"] for x in r["rounds"][1:]), "no round was kept", r["rounds"])
need(best["outline_mm"] < 0.7 * first["outline_mm"], "the outline did not come nearer", first, best)
new = json.loads((work / "loop/best/live.json").read_text(encoding="utf8"))
L = {n: np.array(P) for n, P in json.loads((work / "loop/best" / new["lines"]).read_text(encoding="utf8")).items()}
far = {n: round(float(np.median([np.linalg.norm(true[n] - p, axis=1).min() for p in L[n]])), 2) for n in ("Gap", "BeltA", "BeltB", "Roof")}
print("mm from the truth, first 6, 0, 0 and 8:", far)
need(far["Gap"] < 4.0 and abs(L["Gap"][len(L["Gap"]) // 2][0] - true["Gap"][30][0]) < 1.0, "the gap is not where the true car has it", far)
need(max(far["BeltA"], far["BeltB"]) < 1.0, "a joint beside black glass was right and is not any more", far)
need(far["Roof"] < 5.0, "the roof did not come up", far)
need((work / "loop/pictures/pairs.jpg").exists() and (work / "loop/pictures/close.jpg").exists(), "no pictures to look at")
print("PASS")
