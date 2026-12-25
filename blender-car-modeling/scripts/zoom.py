"""Enlarged cut-outs of photos with rulers in photo pixels, so an agent can read off where an edge runs. On request with the drawing (red) and
what the model made of it (green) on top: one look tells whether a line was drawn wrong or bent afterwards."""

import re
import cv2 as cv
import numpy as np
from fnmatch import fnmatchcase
from quality import check, read, write


def clear(im, k, tiles, dark=False):
    """Edges in black plastic and in bright paint have to be seen alike. dark: only what lies in the shade, drawn far apart, and everything bright goes white"""
    if dark:
        im = cv.GaussianBlur(im, (0, 0), max(k / 2.2, 0.3)).astype(np.float32)
        lo, hi = np.percentile(im, 2), np.percentile(im, 60)
        return (255 * np.clip((im - lo) / (min(hi, lo + 70) - lo + 1), 0, 1) ** 0.8).astype(np.uint8)
    lab = cv.cvtColor(im, cv.COLOR_BGR2LAB)
    lab[..., 0] = cv.createCLAHE(2.0, (tiles, tiles)).apply(lab[..., 0])
    return cv.cvtColor(lab, cv.COLOR_LAB2BGR)


def ruled(im, box, k, step=10, dark=False):
    x0, y0, x1, y1 = box
    im = clear(cv.resize(im[y0:y1, x0:x1], None, fx=k, fy=k, interpolation=cv.INTER_CUBIC), k, 4, dark)
    for axis, (a, b) in enumerate(((x0, x1), (y0, y1))):
        for v in range(-(-a // step) * step, b, step):
            p, long = int((v - a) * k), v % (5 * step) == 0
            q = ((p, 0), (p, im.shape[0] if long else 6)) if axis == 0 else ((0, p), (im.shape[1] if long else 6, p))
            cv.line(im, *q, (0, 255, 255), 1)
            if long:
                cv.putText(im, str(v), (p + 2, 13) if axis == 0 else (2, p - 2), 0, 0.42, (0, 0, 255), 1, cv.LINE_AA)
    return im


def on_top(im, box, k, view, sets, names):
    for lines, colour in sets:
        for n, X in lines.items():
            if n.startswith(("F_", "C_")) or not any(fnmatchcase(n, p) for p in names):
                continue
            q = (view.px(np.asarray(X, float)) - box[:2]) * k
            if (q.max(0) < 0).any() or (q.min(0) > [im.shape[1], im.shape[0]]).any():
                continue
            cv.polylines(im, [np.round(q * 8).astype(np.int32)], False, colour, 1, cv.LINE_AA, 3)
            if colour == sets[-1][1]:
                i = q[np.argmin(np.linalg.norm(q - [im.shape[1] / 2, im.shape[0] / 2], axis=1))]
                cv.putText(im, n, (int(i[0]) + 3, int(i[1]) - 3), 0, 0.4, (255, 60, 0), 1, cv.LINE_AA)
    return im


COLOURS = ((0, 0, 255), (0, 220, 255), (0, 255, 0), (255, 120, 0), (255, 0, 255), (255, 255, 0), (80, 160, 255), (255, 255, 255))


def beside(images, at, cams, c, lines, wide=980):
    """One place of the car in every photo that shows it: the photo as it is, and next to it the same with the drawn lines, each in its own colour.
    The side of the car is the one the camera stands on. Looking at the far side by mistake shows good lines as bad ones"""
    from stroke import View

    names = [n for n in lines if any(fnmatchcase(n, p) for p in c.get("lines", ["*"])) and not n.startswith("F_")]
    p, rows, tall = np.asarray(c["at"], float), [], int(wide * 0.62)
    if not c.get("lines"):
        names = sorted(names, key=lambda n: np.linalg.norm(lines[n] - p, axis=1).min())
    names = names[: len(COLOURS)]
    for v in c.get("photos") or [v for v in cams if v in images]:
        cam = cams[v]
        side = {"right": 1, "left": -1}.get(c.get("side"), 1 if cam["matrix_world"][1][3] > 0 else -1)
        view = View(cam, side)
        q = view.px(np.array([p, *(p + np.eye(3) * 50)]))
        per_mm = np.linalg.norm(q[1:] - q[0], axis=1).max() / 50
        if per_mm < 1e-4 or not (0 < q[0][0] < cam["width"] and 0 < q[0][1] < cam["height"]):
            continue
        k = wide / (2 * float(c.get("half_mm", 120)) * per_mm)
        x0, y0 = q[0] - [wide / 2 / k, tall / 2 / k]
        im = cv.imread(str((at / images[v]).resolve(strict=True)))
        g = cv.warpAffine(im, np.array([[k, 0, -k * x0], [0, k, -k * y0]]), (wide, tall), flags=cv.INTER_CUBIC)
        g = clear(g, k, 2, bool(c.get("dark")))
        d = g.copy()
        for n, colour in zip(names, COLOURS):
            cv.polylines(d, [np.round((view.px(lines[n]) - [x0, y0]) * k * 16).astype(np.int32)], False, colour, 1, cv.LINE_AA, 4)
        step = next(s for s in (5, 10, 20, 50, 100, 200) if s * k > 38 or s == 200)
        for axis, (a, long) in enumerate(((x0, wide), (y0, tall))):
            for u in range(int(np.ceil(a / step)) * step, int(a + long / k), step):
                t = int((u - a) * k)
                cv.line(g, *(((t, 0), (t, 10)) if axis == 0 else ((0, t), (10, t))), (0, 255, 0), 1)
                cv.putText(g, str(u), (t + 2, 14) if axis == 0 else (12, t + 4), 0, 0.4, (0, 255, 0), 1, cv.LINE_AA)
        cv.putText(g, f"{v} {'right' if side > 0 else 'left'}", (wide - 110, tall - 10), 0, 0.6, (0, 255, 0), 2, cv.LINE_AA)
        rows.append(np.hstack([g, d]))
    check(rows, "zoom: no photo shows that place")
    key = np.full((26, 2 * wide, 3), 24, np.uint8)
    x = 8
    for n, colour in zip(names, COLOURS):
        cv.putText(key, n, (x, 18), 0, 0.5, colour, 1, cv.LINE_AA)
        x += 14 + cv.getTextSize(n, 0, 0.5, 1)[0][0]
    return np.vstack([key, *rows])


def polylines(file):
    d = read(file)
    d = d.get("lines", d)
    return {n: np.asarray(v["points_mm"] if isinstance(v, dict) else v, float) for n, v in d.items()}


def run(src, dst):
    from stroke import View

    spec = read(src)
    check(set(spec) <= {"images", "cameras", "cuts", "drawn", "body", "lines", "folder"} and spec.get("cuts"), "zoom.json holds images, cuts and, to see lines, cameras, drawn, body, lines")
    base, at = src.parent, src.parent
    images = spec["images"]
    if isinstance(images, str):
        at = (base / images).resolve(strict=True).parent
        images = read(base / images)
        images = images.get("images", images)
    cams = read(base / spec["cameras"]) if spec.get("cameras") else {}
    cams = cams.get("cameras", cams)
    sets = [(polylines(base / spec[k]), c) for k, c in (("drawn", (0, 0, 255)),) if spec.get(k)]
    if spec.get("body"):
        sets.append((polylines(base / spec["body"] / "used.json"), (0, 220, 0)))
    check(not sets or cams, "zoom: lines can only be shown with cameras")
    files = []
    cuts = []
    for i, c in enumerate(spec["cuts"]):  # a place on the car instead of a box: the same spot in every photo, side by side
        if "half_mm" in c:
            check(cams and len(c.get("at", ())) == 3 and sets, "zoom: half_mm needs at, cameras and drawn lines")
            name = f"{i + 1:02d}-{re.sub('[^A-Za-z0-9]+', '-', str(c.get('name', 'place')))}.jpg"
            cv.imwrite(str(dst / name), beside(images, at, cams, c, sets[0][0]), [cv.IMWRITE_JPEG_QUALITY, 90])
            files.append(name)
            continue
        if "at" not in c:
            cuts.append(c)
            continue
        photos = c.get("photos") or [v for v in cams if v in images]
        check(cams and len(c["at"]) == 3 and all(v in cams and v in images for v in photos), "zoom: at needs cameras, a place in mm and photos")
        for v in photos:
            side = {"right": 1, "left": -1}.get(c.get("side"), 1 if cams[v]["matrix_world"][1][3] > 0 else -1)
            x, y = View(cams[v], side).px(np.asarray(c["at"], float)[None])[0]
            half = float(c.get("half", 70))
            if -half / 2 < x < cams[v]["width"] + half / 2 and -half / 2 < y < cams[v]["height"] + half / 2:
                cuts.append(dict({k: c[k] for k in ("scale", "ruler", "side", "dark") if k in c}, photo=v, name=f"{c.get('name', 'at')}-{v}", box=[x - half, y - half, x + half, y + half]))
    check(cuts or files, "zoom: no photo shows that place")
    for i, c in enumerate(cuts):
        check(c.get("photo") in images and len(c.get("box", ())) == 4, "zoom: a cut needs photo and box [x0, y0, x1, y1] in photo pixels")
        im = cv.imread(str((at / images[c["photo"]]).resolve(strict=True)))
        h, w = im.shape[:2]
        x0, y0, x1, y1 = [int(v) for v in c["box"]]
        box = [max(0, x0), max(0, y0), min(w, x1), min(h, y1)]
        check(box[2] - box[0] > 8 and box[3] - box[1] > 8, f"zoom: box of cut {i + 1} lies outside {c['photo']} ({w} x {h})")
        k = float(c.get("scale", np.clip(1500 / max(box[2] - box[0], box[3] - box[1]), 1, 8)))
        out = ruled(im, box, k, int(c.get("ruler", 10)), bool(c.get("dark")))
        if sets:
            cam = cams[c["photo"]]
            side = {"right": 1, "left": -1}.get(c.get("side"), 1 if cam["matrix_world"][1][3] > 0 else -1)
            on_top(out, box, k, View(cam, side), sets, spec.get("lines", ["*"]))
        name = f"{i + 1:02d}-{re.sub('[^A-Za-z0-9]+', '-', str(c.get('name', c['photo'])))}.jpg"
        cv.imwrite(str(dst / name), out, [cv.IMWRITE_JPEG_QUALITY, 90])
        files.append(name)
    report = dict(status="PASS", scope="Pictures to look at. Red is what was drawn, green what the model made of it", issues=[], brief=dict(look_at=files))
    write(dst / "report.json", report)
    return report
