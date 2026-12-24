"""Two pictures that say why a place looks wrong, in seconds and without Blender.

cuts: a section through the finished skin with every line that passes it. A gutter, a belly or a line at the wrong depth shows at once.
nets: the squares of the cage over the skin, seen from a solved photo. Crowded rows, folded squares and a panel laid out wrong show at once.

peek.json: {"body": "body7", "cameras": "traced/request.json",
 "cuts": [{"across": "y", "at_mm": 560, "box": [1820, 480, 2060, 790]}],
 "nets": [{"photo": "P3", "box": [960, 560, 1300, 830], "scale": 3.5}]}"""

import cv2 as cv
import numpy as np
from quality import check, read, write
from tracer import pack, shoot


def cut(P, T, lines, across, at, box):
    ax = "xyz".index(across)
    o = [i for i in range(3) if i != ax]
    s = P[T][:, :, ax] - at
    k = np.flatnonzero((s.min(1) < 0) & (s.max(1) > 0))
    S = 1400 / max(box[2] - box[0], box[3] - box[1])
    W, H = int((box[2] - box[0]) * S), int((box[3] - box[1]) * S)
    im = np.full((H, W, 3), 255, np.uint8)
    to = lambda q: (int((q[0] - box[0]) * S * 8), int((box[3] - q[1]) * S * 8))
    step = 10 if max(box[2] - box[0], box[3] - box[1]) < 150 else 50
    for g in range(int(np.ceil(box[0] / step) * step), int(box[2]) + 1, step):
        x = int((g - box[0]) * S)
        cv.line(im, (x, 0), (x, H), (228, 228, 228), 1)
        cv.putText(im, str(g), (x + 2, H - 5), 0, 0.42, (140, 140, 140), 1, cv.LINE_AA)
    for g in range(int(np.ceil(box[1] / step) * step), int(box[3]) + 1, step):
        y = int((box[3] - g) * S)
        cv.line(im, (0, y), (W, y), (228, 228, 228), 1)
        cv.putText(im, str(g), (2, y - 2), 0, 0.42, (140, 140, 140), 1, cv.LINE_AA)
    n = 0
    for t in k:
        A, d, two = P[T[t]], s[t], []
        for i in range(3):
            j = (i + 1) % 3
            if d[i] * d[j] < 0:
                two.append((A[i] + (A[j] - A[i]) * d[i] / (d[i] - d[j]))[o])
        if len(two) == 2:
            cv.line(im, to(two[0]), to(two[1]), (0, 0, 0), 2, cv.LINE_AA, 3)
            n += 1
    seen = []
    for name, X in lines.items():
        X = np.asarray(X, float)
        d = X[:, ax] - at
        for i in np.flatnonzero(d[:-1] * d[1:] <= 0):
            q = (X[i] + (X[i + 1] - X[i]) * d[i] / (d[i] - d[i + 1] + 1e-9))[o]
            c = tuple(v // 8 for v in to(q))
            if 0 <= c[0] < W and 0 <= c[1] < H:
                cv.circle(im, c, 6, (0, 0, 230), -1, cv.LINE_AA)
                cv.putText(im, name, (c[0] + 9, c[1] + 4), 0, 0.5, (200, 60, 0), 1, cv.LINE_AA)
                seen.append(dict(line=name, at_mm=np.round(q, 1).tolist()))
    return im, n, seen


def net_over(P, T, cage, quads, cam, box, k):
    c, size = pack(cam), (cam["width"], cam["height"])
    eye = np.asarray(cam["matrix_world"], float)[:3, 3] * 1000
    W, H = int((box[2] - box[0]) * k), int((box[3] - box[1]) * k)
    u = (shoot(c, size, P) - box[:2]) * k
    q = P[T]
    n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-9
    m = q.mean(1)
    far = np.linalg.norm(eye - m, axis=1)
    t = u[T]
    see = np.flatnonzero((t.max(1) > 0).all(1) & (t.min(1) < [W, H]).all(1))
    im = np.full((H, W, 3), 255, np.uint8)
    side = 1.0 if eye[1] >= 0 else -1.0
    sun = np.array([-0.3 * np.sign(-eye[0]), side * 0.35, 0.9])
    sun /= np.linalg.norm(sun)
    for j in see[np.argsort(-far[see])]:
        a = n[j] * np.sign(n[j] @ (eye - m[j]))
        g = int(np.clip(70 + 170 * max(0, a @ sun) + 30 * np.sin(14 * a[2]), 0, 255))
        cv.fillConvexPoly(im, np.round(t[j] * 8).astype(np.int32), (g, g, g), cv.LINE_8, 3)
    w = (shoot(c, size, cage) - box[:2]) * k
    near = np.quantile(far, 0.6)
    for a in quads:
        y = cage[a].mean(0)
        if y[1] * side > -5 and np.linalg.norm(y - eye) < near:
            cv.polylines(im, [np.round(w[a] * 8).astype(np.int32)], True, (0, 0, 220), 1, cv.LINE_AA, 3)
    return im


def run(src, dst):
    spec = read(src)
    check(not set(spec) - {"body", "cameras", "cuts", "nets"} and (spec.get("cuts") or spec.get("nets")), "peek.json holds body, cameras, and cuts or nets")
    base = src.parent
    body = (base / spec["body"]).resolve(strict=True)
    with np.load(body / "skin.npz") as z:
        P, T = z["points"], z["tri"]
    lines = {n: X for n, X in read(body / "used.json").items() if not n.startswith("C_")}
    files, told = [], []
    for i, r in enumerate(spec.get("cuts") or []):
        check(r.get("across") in ("x", "y", "z") and len(r.get("box", ())) == 4 and r["box"][0] < r["box"][2] and r["box"][1] < r["box"][3], "a cut holds across x, y or z, at_mm, and box [low, low, high, high] in mm of the other two directions")
        im, n, seen = cut(P, T, lines, r["across"], float(r["at_mm"]), [float(v) for v in r["box"]])
        files.append(f"cut-{i + 1}.png")
        cv.imwrite(str(dst / files[-1]), im)
        told.append(dict(file=files[-1], across=r["across"], at_mm=r["at_mm"], pieces=n, lines=seen))
    if spec.get("nets"):
        cams = read((base / spec["cameras"]).resolve(strict=True))
        cams = cams.get("cameras", cams)
        with np.load(body / "plan.npz") as z:
            cage, quads = z["points"], z["quads"]
        for i, r in enumerate(spec["nets"]):
            check(r.get("photo") in cams and len(r.get("box", ())) == 4, "a net holds photo, a solved camera, and box in photo pixels")
            files.append(f"net-{i + 1}.jpg")
            cv.imwrite(str(dst / files[-1]), net_over(P, T, cage, quads, cams[r["photo"]], np.asarray(r["box"], float), float(r.get("scale", 3))), [cv.IMWRITE_JPEG_QUALITY, 90])
            told.append(dict(file=files[-1], photo=r["photo"]))
    report = dict(status="PASS", scope="Sections and nets to look at. Judges nothing", pictures=told, issues=[], brief=dict(look_at=files))
    write(dst / "report.json", report)
    return report
