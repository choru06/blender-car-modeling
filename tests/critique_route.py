"""The loop against photos whose answer is known: a true body, one with a roof 40 mm too low, and back. Needs Blender."""

import json, os, subprocess, sys
from pathlib import Path
import cv2 as cv
import numpy as np

work = Path(sys.argv[1]).resolve()
work.mkdir(parents=True)
code = Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"
exe = os.environ.get("BLENDER_EXE", "blender")
W, H = 900, 560


def need(ok, *why):
    if not ok:
        raise SystemExit("FAILED " + " ".join(map(str, why)))


def tool(name, spec, out, want=(0, 2)):
    (work / f"{out}.json").write_text(json.dumps(spec), encoding="utf8")
    p = subprocess.run([sys.executable, "-B", str(code / "car.py"), name, str(work / f"{out}.json"), str(work / out), "--full"], capture_output=True, text=True)
    need(p.returncode in want, name, out, p.stdout[-900:], p.stderr[-600:])
    return json.loads(p.stdout.strip().splitlines()[-1])


t = np.linspace(0, 1, 41)
arc = lambda a, b, lift: np.array(a, float) + (np.array(b, float) - a) * t[:, None] + np.array(lift) * 4 * (t * (1 - t))[:, None]
true = dict(
    Roof=arc([-900, 0, 1400], [900, 0, 1400], [0, 0, 40]), Edge=arc([-900, 620, 1330], [900, 620, 1330], [0, 0, 40]),
    Belt=arc([-900, 800, 900], [900, 800, 900], [0, 25, 20]), Sill=arc([-900, 820, 350], [900, 820, 350], [0, 15, 0]),
    Front1=arc([-900, 0, 1400], [-900, 620, 1330], [0, 0, 15]), Front2=arc([-900, 620, 1330], [-900, 800, 900], [0, 20, 0]), Front3=arc([-900, 800, 900], [-900, 820, 350], [0, 20, 0]),
    Rear1=arc([900, 0, 1400], [900, 620, 1330], [0, 0, 15]), Rear2=arc([900, 620, 1330], [900, 800, 900], [0, 20, 0]), Rear3=arc([900, 800, 900], [900, 820, 350], [0, 20, 0]),
)  # fmt: skip
low = {n: X - np.c_[0 * t, 0 * t, 40 * np.clip((X[:, 2] - 930) / 390, 0, 1)] for n, X in true.items()}
panels = dict(Top=["Roof: a > b", "Rear1: b > c", "Edge: c > d", "Front1: d > a"], Glass=["Edge: d > c", "Rear2: c > e", "Belt: e > f", "Front2: f > d"], Door=["Belt: f > e", "Rear3: e > g", "Sill: g > h", "Front3: h > f"])
nodes = dict(a="Roof@start", b="Roof@end", c="Edge@end", d="Edge@start", e="Belt@end", f="Belt@start", g="Sill@end", h="Sill@start")
for name, L in (("true", true), ("low", low)):
    (work / f"{name}-lines.json").write_text(json.dumps({n: X.tolist() for n, X in L.items()}), encoding="utf8")
    # Four rows on the door of both. Its height asks for 3.2, so a mm more or less in the roof decides between three and four, and what is judged here is the roof
    tool("live", dict(lines=f"{name}-lines.json", panels=panels, nodes=nodes, look=[["Glass", "glass"], ["*", "paint"]], rows={"Door": [0, 4]}), name)


def look(eye):
    z = np.array(eye, float) - [0, 0, 0.75]
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = np.c_[x, np.cross(z, x), z], eye
    return dict(width=W, height=H, f_px=1290.0, matrix_world=M.tolist())


cams = dict(P1=look((-3.2, 4, 1.7)), P2=look((0.3, 5.2, 1.3)), P3=look((3.3, 3.9, 1.9)))
(work / "cams.json").write_text(json.dumps(dict(cameras=cams)), encoding="utf8")
(work / "shot.json").write_text(json.dumps(dict(cameras={v: dict(c, k=1.0, box=[0, 0, W, H]) for v, c in cams.items()}, samples=12)), encoding="utf8")
p = subprocess.run([exe, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(code / "critique_build.py"), "--", str(work / "true/Live.blend"), str(work / "shot.json"), str(work)], capture_output=True, text=True)
need(p.returncode == 0, p.stdout[-800:], p.stderr[-800:])
rng = np.random.default_rng(1)
for v in cams:
    m = cv.imread(str(work / f"model-{v}.png"), cv.IMREAD_UNCHANGED).astype(float)
    a = m[..., 3:] / 255
    back = np.linspace(205, 130, H)[:, None, None] + cv.GaussianBlur(rng.normal(0, 40, (H, W)), (0, 0), 6)[..., None] * 2
    cv.imwrite(str(work / f"{v}.png"), np.clip(m[..., :3] * a + back * (1 - a) + rng.normal(0, 1.5, (H, W, 1)), 0, 255).astype(np.uint8))
ask = dict(cameras="cams.json", images={v: v + ".png" for v in cams})
good = tool("critique", dict(ask, body="true"), "seen-true")["brief"]
need(good["score"]["outline_mm"] < 6 and good["stage"] != "outline", "the true body has the right outline", good)
need(good["score"]["lines_mm"] < 4 and good["score"]["wander_mm"] < 1.2, "and its lines lie on their edges", good)
need(all((work / "seen-true" / f).is_file() for f in good["look_at"]), "names only pictures that are there", good["look_at"])
bad = tool("critique", dict(ask, body="low", before="seen-true/report.json"), "seen-low")["brief"]
need(bad["stage"] == "outline" and bad["first"][0].startswith("roof: outline -"), "a roof that is too low is found and called roof", bad)
need(-48 < float(bad["first"][0].split()[2]) < -30, "by 40 mm", bad["first"])
need(bad["verdict"]["say"] == "undo", bad["verdict"])
back = tool("critique", dict(ask, body="true", before="seen-low/report.json", car="true/Live.blend", samples=6), "seen-back")["brief"]
need(back["verdict"]["say"] == "keep" and back["score"]["parts"] < 6, "the way back is kept", back)
tool("zoom", dict(images=ask["images"], cameras="cams.json", body="true", cuts=[dict(photo="P2", box=[250, 150, 450, 300])]), "zoomed")
for i, v in enumerate(cams):
    cv.imwrite(str(work / f"blank-{v}.png"), np.full((H,W,3), 90 + i, np.uint8))
none = tool("critique", dict(ask, body="true", before="seen-low/report.json",
                             images={v: f"blank-{v}.png" for v in cams}), "blank", (2,))
need(not none["brief"]["finished"] and not none["brief"]["verdict"]["keep"] and "NO_IMAGE_DETAIL" in none["codes"], none)
part = tool("critique", dict(ask, body="true", before="seen-low/report.json", views=["P1", "P2"]), "fewer", (2,))
need(part["brief"]["verdict"]["say"] == "not comparable" and not part["brief"]["change"], part)
print("Critique route passed")
