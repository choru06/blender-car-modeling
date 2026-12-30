"""The road from a folder of photos to a body, walked as `next` tells it: neutral car, clicks, fit, two lines drawn, metal. The car in the photos is known, and it is not the neutral one. Needs Blender."""

import json, subprocess, sys
from pathlib import Path
import cv2
import numpy as np

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parent / "blender-car-modeling/scripts")]
import fit  # noqa: E402
import test_seed as known  # noqa: E402

job = Path(sys.argv[1]) / "job"
(job / "photos").mkdir(parents=True)
code = here.parent / "blender-car-modeling/scripts"


def need(ok, *why):
    if not ok:
        raise SystemExit("FAILED " + " ".join(map(str, why)))


def car(*args, want=(0,)):
    p = subprocess.run([sys.executable, "-B", str(code / "car.py"), *args], capture_output=True, text=True, cwd=job)
    need(p.returncode in want, args, p.stdout[-1200:], p.stderr[-600:])
    return json.loads(p.stdout.strip().splitlines()[-1])


def step(stage, tool, want=(0,), change=None):
    """Ask what comes next, do it, and nothing else"""
    said = car("next", ".")
    need(said["stage"].startswith(stage) and said["run"][0].split()[1] == tool, stage, tool, said)
    if change:
        change(said)
        said = car("next", ".")
    car(*said["run"][0].split()[1:], "--compact", want=want)
    return job / said["run"][0].split()[-1]


d, L, N = known.other_car()
known.EYES.update(high=[-5.5, -5.0, 4.0], rear=[6.5, -6.0, 1.1])
seen = known.photos(job / "photos", N, L)
for v in ("side", "corner", "high"):  # the highest points of the wheel openings, as anybody would click them
    c, flip = fit.from_world(known.camera(known.EYES[v], [0.1, 0.0, 0.75], f=2100.0, size=(1600, 900))), [1, 1 if known.EYES[v][1] > 0 else -1, 1]
    for t, n in fit.TOPS.items():
        seen[v]["marks"][t] = fit.shoot(c, (L[n][L[n][:, 2].argmax()] * flip)[None], (1600, 900))[0].round(1).tolist()

said = car("next", ".")
need(said["stage"].startswith("1 of 8") and "car.json" in said["inputs"], said)
(job / "car.json").write_text(json.dumps(dict(name="Demo", kind="suv", length=4385, width=1810, height=1555, wheelbase=2620)), encoding="utf8")
step("2 of 8", "seed")


def click(said):
    ask = json.loads((job / "next/fit.json").read_text(encoding="utf8"))
    need(len(ask["photos"]) == len(seen), ask["photos"])
    for p in ask["photos"].values():
        s = seen[Path(p["image"]).stem]
        p.update(side=s["side"], marks=s["marks"])
    (job / "next/fit.json").write_text(json.dumps({**ask, "edges": False}), encoding="utf8")


first = step("2 of 8", "fit", want=(0, 2), change=click)


def draw_(said):
    """The shoulder and the belt, each read in two photos"""
    ask = json.loads((job / "next/draw.json").read_text(encoding="utf8"))
    need(ask["lines"] == {}, ask)
    named = {Path(f).stem: v for v, f in json.loads((first / "request.json").read_text(encoding="utf8"))["images"].items()}
    for n, kind in (("Shoulder", dict(kind="crease", radius_mm=14)), ("Belt", dict(kind="edge"))):
        ask["lines"][n] = kind
        for v in ("side", "corner"):
            c, flip = fit.from_world(known.camera(known.EYES[v], [0.1, 0.0, 0.75], f=2100.0, size=(1600, 900))), [1, 1 if known.EYES[v][1] > 0 else -1, 1]
            X = L[n][np.linspace(0, len(L[n]) - 1, 7).round().astype(int)]
            ask["lines"][n][named[v]] = fit.shoot(c, X * flip, (1600, 900)).round(1).tolist()
    (job / "next/draw.json").write_text(json.dumps(ask), encoding="utf8")


said = car("next", ".")
need(said["stage"].startswith("3 of 8") and said["read"] == "draw.md", said)
car("draw", "next/draw.json", "empty", want=(1,))  # nothing drawn is nothing done
own = step("3 of 8", "draw", want=(0, 2), change=draw_)
need((own / "cells.jpg").exists(), "no picture of the cells")
said = car("next", ".")  # the lines are tuned where they answer in a second
need(said["stage"].startswith("3 of 8") and said["read"] == "desk.md" and said["run"] == ["car.py desk open next/draw.json desk1"], said)


def desk(*words):
    r = subprocess.run([sys.executable, "-B", str(code / "car.py"), "desk", *words], cwd=job, capture_output=True, text=True, encoding="utf8", timeout=900)
    need(r.stdout.strip(), words, r.stderr[-600:])
    r = json.loads(r.stdout.strip().splitlines()[-1])
    need(r["status"] == "OK", words, r)
    return r


photo = next(k for k in json.loads((job / "next/draw.json").read_text(encoding="utf8"))["lines"]["Shoulder"] if k not in ("kind", "radius_mm"))
try:
    desk("open", "next/draw.json", "desk1")
    moved = desk("desk1", f"nudge Shoulder {photo} 3 0 -2")
    need(moved["s"] < 20 and (job / "desk1/desk.jpg").exists(), moved)
    said = car("next", ".")
    need(said["run"] == ["car.py desk desk1 whole"], said)
    desk("desk1", "undo; whole")
finally:
    subprocess.run([sys.executable, "-B", str(code / "car.py"), "desk", "desk1", "close"], cwd=job, capture_output=True, timeout=60)
own = max((job / "desk1").glob("plan*"), key=lambda p: int(p.name[4:]))
plan = json.loads((own / "live.json").read_text(encoding="utf8"))
(own / "live.json").write_text(json.dumps({**plan, "even_mm": 180}), encoding="utf8")  # an agent goes on with the plan where it lies. Large squares, for this has to be over soon
got = step("3 of 8", "live", want=(0, 2))
report = json.loads((got / "report.json").read_text(encoding="utf8"))
need((got / "Live.blend").exists() and (got / "handed.npz").exists() and (got / "views.jpg").exists(), sorted(p.name for p in got.iterdir()))
with np.load(got / "handed.npz") as z:
    P, Q = z["points"].astype(float), z["quads"]
need(np.isfinite(P).all() and np.ptp(P[:, 1]) > 1700 and abs(np.ptp(P[:, 0]) - 4385) < 90, "size", np.ptp(P, axis=0))
from scipy.spatial import cKDTree  # noqa: E402

p = P[Q]
metal = cKDTree(np.vstack([(1 - u) * (1 - v) * p[:, 0] + u * (1 - v) * p[:, 1] + u * v * p[:, 2] + (1 - u) * v * p[:, 3] for u in np.linspace(0, 1, 7) for v in np.linspace(0, 1, 7)]))
off = np.concatenate([metal.query(X[::6])[0] for n, X in L.items() if n in ("ArchF", "ArchR", "Belt", "Shoulder", "ScreenSide", "HoodSide", "RoofSide")])
need(np.median(off) < 20 and np.percentile(off, 90) < 45, "the metal is not that car", np.median(off), np.percentile(off, 90))
near = np.concatenate([metal.query(X[::6])[0] for n, X in L.items() if n in ("Belt", "Shoulder")])
need(np.median(near) < 12, "what was drawn is not where it was drawn", np.median(near))
wheels = json.loads((first / "parts.json").read_text(encoding="utf8"))
need([p["type"] for p in wheels["parts"]] == ["wheel", "well"] * 2 and abs(wheels["parts"][0]["centre_mm"][0] + 1310) < 15, wheels)
(first / "parts.json").write_text(json.dumps({**wheels, "body": f"../{got.name}"}), encoding="utf8")
car("parts", f"{first.name}/parts.json", "car1", "--compact", want=(0, 2))
need((job / "car1/Car.blend").exists(), "no car")
said = car("next", ".")
need(said["stage"].startswith("4 of 8") and said["run"] == ["car.py converge next/converge.json loop1"], said)
ask = json.loads((job / "next/converge.json").read_text(encoding="utf8"))
need(all((job / "next" / ask[k]).exists() for k in ("plan", "cameras", "images", "body")), ask)
print(json.dumps(dict(status="PASS", metal_off_mm=round(float(np.median(off)), 1), fails=sum(i["severity"] == "FAIL" for i in report["issues"]))))
