"""The finished body through the cameras of the photos, and beside each photo what the model shows there. The eye finds in one look what no number names.

shots.json: {"body": "body8", "cameras": "request.json", "images": "request.json"}. If wanted views, width_px, samples, paint, before (an earlier folder of this tool),
car: the folder parts made of this body, shown instead of it,
close: [["what", "P1", [x, y, z] mm, half the width in mm], ..], worst: a witness folder, whose worst places are cut out by themselves,
whole: true makes every picture as large as its photo, which is what witness wants as model, pictures: a folder of this tool whose pictures are taken instead of new ones.
model-P1.png is the car alone with nothing behind it, else cut to its box in shots.json. pairs.jpg: photo, before, now. close.jpg: the same places cut out of each"""

from pathlib import Path

import cv2 as cv
import numpy as np
from quality import check, read, result, write
from tracer import pack, shoot

GREY = 58
SIDE = 460  # px of a cut-out square


def frame(c, X, margin=0.04):
    """The part of the photo where the car is"""
    size = c["width"], c["height"]
    p = shoot(pack(c), size, X)
    lo, hi = p.min(0), p.max(0)
    m = margin * max(hi - lo)
    lo, hi = np.maximum(lo - m, 0), np.minimum(hi + m, size)
    return [float(v) for v in (*lo, *hi)]


def laid(png):
    """The car on plain grey"""
    a = png[..., 3:].astype(np.float32) / 255
    return (png[..., :3] * a + GREY * (1 - a)).astype(np.uint8)


def cut(im, k, box, c, P, half, size=SIDE):
    """A square of the same real size around a place of the car. im shows the box of the photo k times as large"""
    p = shoot(pack(c), (c["width"], c["height"]), np.array([P], float))[0]
    away = np.linalg.norm(np.asarray(P, float) - np.asarray(c["matrix_world"], float)[:3, 3] * 1000)
    z = size / 2 / (c["f_px"] / away * half * k)
    q = (p - box[:2]) * k
    return cv.warpAffine(im, np.array([[z, 0, size / 2 - q[0] * z], [0, z, size / 2 - q[1] * z]]), (size, size), flags=cv.INTER_CUBIC if z > 1 else cv.INTER_AREA, borderValue=(GREY,) * 3)


def named(im, text):
    w = cv.getTextSize(text, 0, 0.5, 1)[0][0]
    cv.rectangle(im, (0, 0), (w + 10, 20), (0, 0, 0), -1)
    cv.putText(im, text, (5, 14), 0, 0.5, (255, 255, 255), 1, cv.LINE_AA)
    return im


def worst(folder, cams, most=8):
    """Where the witness was least content: the outline first, then joints that lie beside themselves, one place per name"""
    said, out = read(folder / "report.json"), []
    for i in said["issues"]:
        at, v = i.get("xyz_mm") or i.get("at_mm"), i.get("photo") or (i.get("photos") or [None])[0]
        if at is None or i["where"] in {o[0] for o in out}:
            continue
        if v not in cams:  # the photo that looks at it most squarely from near by
            row = next((r for r in said["lines"] if r["line"] == i["where"] and r.get("rows")), None)
            if row is None:
                continue
            best = next((b for b in row["rows"] if b["photo"] in cams), None)
            if best is None:
                continue
            v, at = best["photo"], np.asarray(at, float) * [1, 1 if best["side"] == "right" else -1, 1]
        out.append([i["where"], v, [float(x) for x in at], 140.0])
    return out[:most]


def run(src, dst, background):
    spec, base = read(src), src.parent
    ok = {"body", "car", "cameras", "images", "views", "width_px", "samples", "paint", "before", "close", "worst", "whole", "pictures", "scene"}
    check(not set(spec) - ok and {"body", "cameras", "images"} <= set(spec), "shots.json holds body, cameras, images, and if needed car, views, width_px, samples, paint, before, close, worst, whole, pictures, scene")
    check(spec.get("scene") in (None, "studio", "road"), "scene is studio or road")
    folder = (base / spec["body"]).resolve(strict=True)
    cams = read((base / spec["cameras"]).resolve(strict=True))
    cams = cams.get("cameras", cams)
    images, at = spec["images"], base
    if isinstance(images, str):
        at = (base / images).resolve(strict=True).parent
        images = read(base / images)
        images = images.get("images", images)
    names = [v for v in spec.get("views") or images if v in cams and v in images]
    check(names, "shots needs a photo with a solved camera")
    with np.load(folder / "finished.npz", allow_pickle=False) as z:
        X = z["points"].astype(float)
    if np.ptp(X[:, 1]) < 0.75 * 2 * np.abs(X[:, 1]).max():
        X = np.vstack([X, X * [1, -1, 1]])
    wide = int(spec.get("width_px", 1000))
    check(200 <= wide <= 6000, "shots: width_px from 200 to 6000")
    ask, whole = {}, bool(spec.get("whole"))
    for v in names:
        c = cams[v]
        box = frame(c, X)
        if whole:
            box = [float(np.floor(box[0])), float(np.floor(box[1])), float(np.ceil(box[2])), float(np.ceil(box[3]))]
        ask[v] = dict({k: c[k] for k in ("width", "height", "f_px", "matrix_world", "principal") if k in c}, box=box, k=1.0 if whole else wide / (box[2] - box[0]), cut=not whole)
    taken = (base / spec["pictures"]).resolve(strict=True) if spec.get("pictures") else dst
    if taken is not dst:
        ask = read(taken / "shots.json")["cameras"]
        check(set(names) <= set(ask), "shots: these pictures do not show every view")
        whole = not next(iter(ask.values())).get("cut")
        cams = {**cams, **{v: ask[v] for v in names}}
    else:
        write(dst / "shots.json", dict(cameras=ask, samples=int(spec.get("samples", 16)), paint=spec.get("paint"), floor=True, scene=spec.get("scene")))
        look = (base / spec["car"]).resolve(strict=True) if spec.get("car") else folder  # car: what parts made of this body, with wheels, lamps and glass
        scene = next((look / f for f in (("Car.blend",) if spec.get("car") else ("Live.blend", "Car.blend")) if (look / f).exists()), None)
        check(scene, f"shots: no {'Car' if spec.get('car') else 'Live'}.blend in {look}")
        background("critique_build.py", [scene, dst / "shots.json", dst], None)
    old = (base / spec["before"]).resolve(strict=True) if spec.get("before") else None
    then = read(old / "shots.json")["cameras"] if old else {}
    gap = lambda h: np.full((h, 6, 3), 255, np.uint8)
    rows, seen = [], {}
    for v in names:
        im = cv.imread(str((at / images[v]).resolve(strict=True)))
        check(im is not None and im.shape[1] == cams[v]["width"], f"{v}: the photo is not the one its camera was solved for")
        now = cv.imread(str(taken / f"model-{v}.png"), cv.IMREAD_UNCHANGED)
        check(now is not None, "shots: no picture for " + v)
        x0, y0, x1, y1 = ask[v]["box"]
        now = now[int(y0) : int(y1), int(x0) : int(x1)] if whole else now
        k = now.shape[1] / (x1 - x0)
        photo = cv.warpAffine(im, np.array([[k, 0, -x0 * k], [0, k, -y0 * k]]), now.shape[1::-1], flags=cv.INTER_AREA if k < 1 else cv.INTER_CUBIC)
        seen[v] = [("photo", photo, k, [x0, y0], cams[v])]
        if v in then and (old / f"model-{v}.png").exists():
            b, p = then[v]["box"], cv.imread(str(old / f"model-{v}.png"), cv.IMREAD_UNCHANGED)
            p = laid(p if then[v].get("cut") else p[int(b[1]) : int(b[3]), int(b[0]) : int(b[2])])
            seen[v].append(("before", p, p.shape[1] / (b[2] - b[0]), b[:2], then[v]))
        seen[v].append(("now", laid(now), k, [x0, y0], cams[v]))
        H = 420
        row = []
        for what, p, *_ in seen[v]:
            row += [named(cv.resize(p, (int(p.shape[1] * H / p.shape[0]), H), interpolation=cv.INTER_AREA), f"{v} {what}"), gap(H)]
        rows.append(np.hstack(row[:-1]))
    most = max(r.shape[1] for r in rows)
    cv.imwrite(str(dst / "pairs.jpg"), np.vstack([cv.copyMakeBorder(r, 0, 6, 0, most - r.shape[1], cv.BORDER_CONSTANT, value=(255,) * 3) for r in rows]), [cv.IMWRITE_JPEG_QUALITY, 90])
    close = [list(c) for c in spec.get("close") or []]
    if spec.get("worst"):
        close += worst((base / spec["worst"]).resolve(strict=True), {v: cams[v] for v in names})
    strips = []
    for what, v, P, half in close:
        check(v in seen, f"close {what}: {v} is not among the views")
        strips.append(np.hstack(sum(([named(cut(p, k, b, c, P, float(half)), f"{what} {v} {n}"), gap(SIDE)] for n, p, k, b, c in seen[v]), [])[:-1]))
    if strips:
        most = max(r.shape[1] for r in strips)
        cv.imwrite(str(dst / "close.jpg"), np.vstack([cv.copyMakeBorder(r, 0, 6, 0, most - r.shape[1], cv.BORDER_CONSTANT, value=(255,) * 3) for r in strips]), [cv.IMWRITE_JPEG_QUALITY, 92])
    report = dict(status=result([]), issues=[], pictures={v: str(taken / f"model-{v}.png") for v in names}, close=close, brief=dict(views=len(names), close=len(close), next="Open pairs.jpg and close.jpg and say what differs before any number is trusted"))
    write(dst / "report.json", report)
    return report
