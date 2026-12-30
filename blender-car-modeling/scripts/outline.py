"""The outline of the car against its background. No other edge in a photo says so much about the metal: there the line of sight just touches it, so the metal
cannot lie outside, and somewhere it has to reach that far. Lines read inside the car leave their depth open, the outline closes it.

outline.json: {"images": "request.json", "cameras": "request.json", "body": "body7", "photos": ["P1"], "skip": {"P1": [[x0, y0, x1, y1]]}, "clicks": {"P1": [[[x, y], ..]]}}
body: any rough body of the car, to know about where the car is. skip: boxes where the outline is something the body does not have: a mirror, a roof rail, an aerial, a
hand. A windscreen seen from the side bulges past its pillar, but nobody sees it there: skip it. whose: {"Screen": "PillarA"} where the body as it stands shows one panel against
the background, while in the photo it is another one that stands out there: a pillar that is still flat, a lip that is missing. clicks: where the found outline runs wrong, a few points along the right one; they replace that stretch.
Look at every picture it writes: green is the outline that counts, grey is left out, red is the body as it stands."""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import map_coordinates

from fit import from_world, shoot, turn
from quality import check, read, write


def ROUND(n):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1,) * 2)


def paint(P, T, cam, size, ids=False):
    """The body seen by a camera: which triangle each pixel shows, or only where it is"""
    u = shoot(cam, P, size)
    q = np.round(np.clip(u[T], -3e4, 3e4) * 16).astype(np.int32)
    ok = ((P / 1000 - cam[3:6]) @ turn(cam[:3])[2])[T]
    if not ids:
        m = np.zeros((size[1], size[0]), np.uint8)
        for t in q[ok.min(1) > 0.2]:
            cv2.fillConvexPoly(m, t, 255, cv2.LINE_8, 4)
        return m
    m = np.full((size[1], size[0]), -1, np.int32)
    for i in np.argsort(-ok.mean(1)):
        if ok[i].min() > 0.2:
            cv2.fillConvexPoly(m, q[i], int(i), cv2.LINE_8, 4)
    return m


def cut_out(im, m):
    """The car cut out of its photo. m: about where it is. Colours inside against colours outside (GrabCut, after Rother, Kolmogorov and Blake)"""
    x, y, w, h = cv2.boundingRect(m)
    r, e = max(10, w // 50), w // 10
    whole = cv2.morphologyEx(cv2.copyMakeBorder(m, e, e, e, e, cv2.BORDER_CONSTANT), cv2.MORPH_CLOSE, ROUND(w // 12))[e:-e, e:-e]  # wheels stand in the arches
    g = np.full(m.shape, cv2.GC_BGD, np.uint8)
    g[cv2.dilate(whole, ROUND(r)) > 0] = cv2.GC_PR_BGD
    g[m > 0] = cv2.GC_PR_FGD
    g[cv2.erode(m, ROUND(r)) > 0] = cv2.GC_FGD
    a, b = max(0, x - 4 * r), max(0, y - 4 * r)
    box = np.s_[b : y + h + 4 * r, a : x + w + 4 * r]
    sub = g[box].copy()
    cv2.setRNGSeed(1)
    cv2.grabCut(im[box].copy(), sub, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
    out = np.zeros_like(m)
    out[box] = np.where((sub == 1) | (sub == 3), 255, 0)
    return cv2.morphologyEx(out, cv2.MORPH_OPEN, ROUND(2))


def slope_of(im):
    """How strongly the photo changes, across every colour, along x and along y"""
    lab = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2LAB), (0, 0), 0.9).astype(np.float32)
    return [np.stack([cv2.Sobel(lab[..., c], cv2.CV_32F, *d, ksize=3) / 8 for c in range(3)]) for d in ((1, 0), (0, 1))]


def to_edge(X, G, reach):
    """Points of an outline on the edge itself. With it how clear that edge is"""
    t = np.gradient(X, axis=0).astype(float)
    t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    r = np.arange(-reach, reach + 0.01, 0.25)
    at = X[:, None] + r[None, :, None] * n[:, None]
    xy = [at[..., 1], at[..., 0]]
    e = sum(np.square(n[:, None, 0] * map_coordinates(G[0][c], xy, order=1, mode="nearest") + n[:, None, 1] * map_coordinates(G[1][c], xy, order=1, mode="nearest")) for c in range(3)) ** 0.5
    e = cv2.blur(e.astype(np.float32), (1, min(9, len(X))))
    pay = 2.4 * (r[:, None] - r[None]) ** 2
    C = -np.minimum(e / (np.percentile(e.max(1), 60) + 1e-6), 1.3) + 0.35 * (np.abs(r) / reach) ** 2
    best, back = C[0], []
    for c in C[1:]:
        a = best[None] + pay
        j = a.argmin(1)
        back.append(j)
        best = a[np.arange(len(r)), j] + c
    j = [int(best.argmin())]
    for b in back[::-1]:
        j.append(int(b[j[-1]]))
    j = np.array(j[::-1])
    return X + r[j][:, None] * n, e[np.arange(len(X)), j]


def through(c, every):
    """A calm curve through a few clicks"""
    c = np.asarray(c, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1) ** 0.5)]
    d = CubicSpline(s, c)(np.linspace(0, s[-1], 400)) if len(c) > 2 else c
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(d, axis=0), axis=1))]
    return np.stack([np.interp(np.linspace(0, s[-1], max(6, int(s[-1] / every))), s, x) for x in d.T], 1)


def trace(im, m, skip=(), clicks=(), every=3.0):
    """[x, y, how far to trust it] all the way around the car"""
    G = slope_of(im)
    cs, _ = cv2.findContours(cut_out(im, m), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    X = max(cs, key=cv2.contourArea)[:, 0].astype(float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([X, X[:1]]), axis=0), axis=1))]
    t = np.linspace(0, s[-1], int(s[-1] / every) + 1)[:-1]
    X = np.stack([np.interp(t, s, np.r_[c, c[0]]) for c in X.T], 1)
    k = np.exp(-(np.arange(-3, 4) ** 2) / 4.5)
    X = np.stack([np.convolve(np.r_[c[-3:], c, c[:3]], k / k.sum(), "valid") for c in X.T], 1)
    Y, e = to_edge(X, G, 3.0)
    out = np.c_[Y, np.clip((e - 2.0) / 5.0, 0, 1) * (np.linalg.norm(Y - X, axis=1) < 2.6)]
    h, w = im.shape[:2]
    out[(Y.min(1) < 3) | (Y[:, 0] > w - 4) | (Y[:, 1] > h - 4), 2] = 0
    for line in clicks:
        c, _ = to_edge(through(line, every), G, 2.0)
        i, j = (int(np.linalg.norm(out[:, :2] - p, axis=1).argmin()) for p in (c[0], c[-1]))
        a = (j - i) % len(out)
        if a > len(out) / 2:
            c, i, a = c[::-1], j, (i - j) % len(out)
        out = np.vstack([np.c_[c, np.ones(len(c))], np.roll(out, -i, axis=0)[a:]])
    for x0, y0, x1, y1 in skip:
        out[(out[:, 0] > x0) & (out[:, 0] < x1) & (out[:, 1] > y0) & (out[:, 1] < y1), 2] = 0
    return out


def outwards(X, wide):
    """Which way leads out of a closed outline"""
    t = np.roll(X, -wide, 0) - np.roll(X, wide, 0)
    t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    round_ = (X[:, 0] * np.roll(X[:, 1], -1) - X[:, 1] * np.roll(X[:, 0], -1)).sum()
    return t, -n * np.sign(round_)


def against(P, quads, owner, N, outlines, cams, sizes, whose=None, reach_mm=70.0, every=6):
    """The body as it stands against the outlines -> rows on the right half: where on the metal, which way out, how far it still has to go there (mm), how surely, panel, photo,
    and whether the metal is round there (then the sheet has to go) or turns a sharp edge (then the line on it has to)"""
    q4 = np.asarray(quads)
    T, face = np.vstack([q4[:, [0, 1, 2]], q4[:, [0, 2, 3]]]), np.r_[np.arange(len(q4)), np.arange(len(q4))]
    e = np.sort(np.vstack([q4[:, [i, (i + 1) % 4]] for i in range(4)]), axis=1)
    e, n = np.unique(e, axis=0, return_counts=True)
    open_ = np.zeros(len(P), bool)
    open_[e[n == 1].ravel()] = True
    rows = []
    name = np.array([str(o).split("~")[0].split(".")[0] for o in owner])
    mid, up = P[q4].mean(1), np.cross(P[q4[:, 2]] - P[q4[:, 0]], P[q4[:, 3]] - P[q4[:, 1]])
    for v, O in outlines.items():
        cam, size, O = cams[v], sizes[v], np.asarray(O, float)
        ids = paint(P, T, cam, size, True)
        cs, _ = cv2.findContours((ids >= 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        X = max(cs, key=cv2.contourArea)[:, 0]
        k = 7
        S = np.stack([np.convolve(np.r_[c[-k:], c, c[:k]], np.ones(2 * k + 1) / (2 * k + 1), "valid") for c in X.T.astype(float)], 1)
        t2, n2 = outwards(S, 5)
        _, no = outwards(O[:, :2], 2)
        u, R, f = shoot(cam, P, size), turn(cam[:3]), np.exp(cam[6]) * size[0]
        mine = []
        for i in range(0, len(X), every):
            k = ids[X[i][1], X[i][0]]
            a, b, c = u[T[k]]
            M = np.array([b - a, c - a]).T
            w = np.linalg.solve(M, X[i] - a) if abs(np.linalg.det(M)) > 1e-6 else np.ones(2) / 3
            w = np.clip([1 - w.sum(), *w], 0, 1)
            w /= w.sum()
            if w[open_[T[k]]].sum() > 0.6:
                continue  # the net ends here. What the photo shows beyond is another part
            p = w @ P[T[k]]
            q = R @ (p / 1000 - cam[3:6])
            mm = 1000 * q[2] / f  # one pixel at that distance
            d = O[:, :2] - S[i]
            side = d @ n2[i]
            ok = (np.abs(d @ t2[i]) < 2.5) & (np.abs(side) * mm < reach_mm) & (no @ n2[i] > 0.8) & (O[:, 2] > 0.3)
            if not ok.any():
                continue
            j = np.flatnonzero(ok)[np.abs(side[ok]).argmin()]
            ray = q / np.linalg.norm(q)
            out = np.array([*n2[i], 0.0])
            out = R.T @ (out - (out @ ray) * ray)  # across the line of sight
            out /= np.linalg.norm(out)
            nn = w @ N[T[k]]
            nn /= np.linalg.norm(nn) + 1e-9
            flip = np.array([1, -1.0 if p[1] < 0 else 1.0, 1])
            mine.append(dict(at=p * flip, half=float(flip[1]), out=out * flip, uv=(S[i] + side[j] * n2[i]).tolist(), way=n2[i].tolist(), mm=float(side[j] * mm), per_px=float(mm), sure=float(np.hypot(1.3 * mm, 1.5) / max(O[j, 2], 0.3)), panel=name[face[k]], photo=v, round=bool(abs(nn @ out) > 0.93), px=S[i].round(1).tolist(), i=i))
        for r in mine:
            other = (whose or {}).get(r["panel"])
            if other and r["mm"] > 0:
                c = np.array([(r["uv"][0] - size[0] * (0.5 + cam[7])) / f, (r["uv"][1] - size[1] / 2 - size[0] * cam[8]) / f, 1.0])
                ray, eye = R.T @ c / np.linalg.norm(c), cam[3:6] * 1000
                at = np.flatnonzero((name == other) & (mid[:, 1] * r["half"] > 0))
                if not len(at):
                    continue
                d = eye + ((mid[at] - eye) @ ray)[:, None] * ray - mid[at]
                i = int(np.linalg.norm(d, axis=1).argmin())
                n, h = up[at[i]] / np.linalg.norm(up[at[i]]), d[i]
                if np.linalg.norm(h) < reach_mm:
                    out = h / (np.linalg.norm(h) + 1e-9)
                    side = 1.0 if out @ n * np.sign(n @ (mid[at[i]] - [np.clip(mid[at[i], 0], -900, 900), 0, 700])) > 0 else -1.0
                    flip = np.array([1, r["half"], 1])
                    r.update(panel=other, at=mid[at[i]] * flip, out=out * side * flip, mm=float(side * np.linalg.norm(h)), round=True)
        for r in mine:  # what stands out alone is not the outline of the metal
            near = np.array([o["mm"] for o in mine if abs(o["i"] - r["i"]) <= 5 * every])
            if len(near) < 5 or abs(r["mm"] - np.median(near)) > max(4.0, 3 * np.median(np.abs(near - np.median(near)))):
                r["sure"] *= 4
        rows += mine
    return rows


def touched(T, marks, cams, sizes, reach=160.0, step=0.006):
    """A car of loose triangles, right half, against pieces of its outline that were clicked in photos -> where on the skin the outline lies now, which way out, and how far the metal still has to go there"""
    both = np.concatenate([T, T[:, ::-1] * [1, -1, 1]])
    P, tri = both.reshape(-1, 3), np.arange(3 * len(both)).reshape(-1, 3)
    rows = []
    for v, lines in marks.items():
        cam, size = cams[v], sizes[v]
        ids = paint(P, tri, cam, size, True)
        whole = cv2.morphologyEx((ids >= 0).astype(np.uint8), cv2.MORPH_CLOSE, ROUND(max(2, size[0] // 400)))
        cs, _ = cv2.findContours(whole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        X = max(cs, key=cv2.contourArea)[:, 0]
        k = 7
        S = np.stack([np.convolve(np.r_[c[-k:], c, c[:k]], np.ones(2 * k + 1) / (2 * k + 1), "valid") for c in X.T.astype(float)], 1)
        _, away = outwards(S, 5)
        u, R, f, eye = shoot(cam, P, size), turn(cam[:3]), np.exp(cam[6]) * size[0], cam[3:6] * 1000
        for line in lines:
            c = np.asarray(line, float)
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
            at = np.linspace(0, s[-1], max(2, int(s[-1] / (step * size[0]))) + 1)
            O = np.stack([np.interp(at, s, x) for x in c.T], 1)
            t = np.stack([np.interp(at + 1, s, x) - np.interp(at - 1, s, x) for x in c.T], 1)
            t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9
            for o, w in zip(O, t):
                d = o - S
                n = np.array([-w[1], w[0]])
                side = d @ n
                ok = np.flatnonzero((np.abs(d @ w) < 2.5) & (np.abs(away @ n) > 0.55))
                if not len(ok):
                    continue
                i = ok[np.abs(side[ok]).argmin()]
                x = X[i]
                if ids[x[1], x[0]] < 0:  # a hair of air between two panels
                    a, b = np.maximum(x - 6, 0), x + 7
                    y_, x_ = np.nonzero(ids[a[1] : b[1], a[0] : b[0]] >= 0)
                    if not len(x_):
                        continue
                    j = ((x_ + a[0] - x[0]) ** 2 + (y_ + a[1] - x[1]) ** 2).argmin()
                    x = np.array([x_[j] + a[0], y_[j] + a[1]])
                K = tri[ids[x[1], x[0]]]
                A, B, C = u[K]
                M = np.array([B - A, C - A]).T
                g = np.linalg.solve(M, x - A) if abs(np.linalg.det(M)) > 1e-6 else np.ones(2) / 3
                g = np.clip([1 - g.sum(), *g], 0, 1)
                p = g / g.sum() @ P[K]
                deep = (R @ (p - eye))[2]
                ray = R.T @ np.array([(o[0] - size[0] * (0.5 + cam[7])) / f, (o[1] - size[1] / 2 - size[0] * cam[8]) / f, 1.0])
                ray /= np.linalg.norm(ray)
                to = eye + ((p - eye) @ ray) * ray  # the place on the line of sight beside it
                out = np.array([*(n * np.sign(away[i] @ n)), 0.0]) @ R
                out -= (out @ ray) * ray
                out /= np.linalg.norm(out)
                if np.linalg.norm(to - p) > reach:
                    continue
                half = np.array([1, -1.0 if p[1] < 0 else 1.0, 1])
                rows.append(dict(at=p * half, to=to * half, out=out * half, mm=float((to - p) @ out), per_px=float(deep / f), photo=v, look=ray * half))
    return rows


def pulled(rows, held, now, sure, reach=300.0, across=600.0, much=40.0, clear=3.0):
    """The shift of a whole draft that brings its skin to these outlines and leaves the lines of the draft where their own places in the photos hold them.
    held: where points of its lines stood at first, now: where they stand, sure: how well each was known, mm. A draft knows its edges. What bulges between them, the pane, the nose, the tail, only the outline tells.
    Far from both everything goes along calmly, farther across the car than along it, for seen from the side a car is one profile (kriging)"""
    twin, scale = np.array([1.0, -1.0, 1.0]), np.array([reach, across, reach])
    at = np.vstack([[r["at"] for r in rows], now])
    go = np.vstack([[r["out"] * r["mm"] for r in rows], held - now])  # out or in, never along itself: an outline does not tell that
    sd = np.r_[np.full(len(rows), clear), np.maximum(sure, 5.0)]
    at, go, sd = np.vstack([at, at * twin]), np.vstack([go, go * twin]), np.r_[sd, sd]

    def alike(a, b):
        a, b = a / scale, b / scale
        return np.exp(np.minimum(2 * a @ b.T - (a**2).sum(1)[:, None] - (b**2).sum(1), 0))

    w = np.linalg.solve(alike(at, at) + np.diag((sd / much) ** 2), go)

    def move(X):
        X = np.asarray(X, float)
        Y = X.reshape(-1, 3)
        if len(Y) < 500:
            return (Y + alike(Y, at) @ w).reshape(X.shape) if len(Y) else X
        _, one, back = np.unique(np.ascontiguousarray(Y).view("V24").ravel(), return_index=True, return_inverse=True)  # six triangles share a point
        Z = Y[one]
        out = np.vstack([alike(Z[i : i + 2000], at) @ w for i in range(0, len(Z), 2000)])
        return (Y + out[back.ravel()]).reshape(X.shape)

    return move


def body_of(folder):
    with np.load(folder / "skin.npz") as z:
        return z["points"].astype(float), z["tri"]


def picture(im, m, O, dst, wide=1900):
    x, y, w, h = cv2.boundingRect(m)
    e = w // 25
    x0, y0, x1, y1 = max(0, x - e), max(0, y - e), min(im.shape[1], x + w + e), min(im.shape[0], y + h + e)
    k = wide / (x1 - x0)
    g = cv2.resize(im[y0:y1, x0:x1], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    big = cv2.resize(m[y0:y1, x0:x1], None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR)
    cs, _ = cv2.findContours((big > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(g, cs, -1, (0, 0, 255), 1, cv2.LINE_AA)
    q = np.round((O[:, :2] + 0.5 - [x0, y0]) * k * 16).astype(np.int32)
    for i in range(len(q)):
        if np.linalg.norm(q[i] - q[i - 1]) < 16 * k * 12:
            cv2.line(g, tuple(map(int, q[i - 1])), tuple(map(int, q[i])), (0, 255, 0) if min(O[i, 2], O[i - 1, 2]) > 0.3 else (170, 170, 170), 1, cv2.LINE_AA, 4)
    for v in range(-(-x0 // 100) * 100, x1, 100):
        cv2.putText(g, str(v), (int((v - x0) * k), 18), 0, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.line(g, (int((v - x0) * k), 0), (int((v - x0) * k), 6), (0, 255, 255), 1)
    for v in range(-(-y0 // 100) * 100, y1, 100):
        cv2.putText(g, str(v), (8, int((v - y0) * k)), 0, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.line(g, (0, int((v - y0) * k)), (6, int((v - y0) * k)), (0, 255, 255), 1)
    cv2.imwrite(str(dst), g, [1, 88])


def run(src, dst):
    spec, base = read(src), src.parent
    ok = {"images", "cameras", "body", "photos", "skip", "clicks", "whose"}
    check(set(spec) <= ok, "outline: use " + ", ".join(sorted(ok)))
    f = (base / spec["images"]).resolve(strict=True)
    images = {k: (f.parent / x).resolve(strict=True) for k, x in read(f)["images"].items()}
    cams = read((base / spec["cameras"]).resolve(strict=True))["cameras"]
    P, T = body_of((base / spec["body"]).resolve(strict=True))
    dst.mkdir(parents=True, exist_ok=True)
    out, told = {}, {}
    for v in spec.get("photos") or [v for v in cams if v in images]:
        im = cv2.imread(str(images[v]))
        size = (cams[v]["width"], cams[v]["height"])
        check(im.shape[1] == size[0] and im.shape[0] == size[1], f"{v}: the photo is {im.shape[1]} x {im.shape[0]}, its camera {size[0]} x {size[1]}")
        m = paint(P, T, from_world(cams[v]), size)
        O = trace(im, m, (spec.get("skip") or {}).get(v, ()), (spec.get("clicks") or {}).get(v, ()))
        out[v] = O.round(2).tolist()
        told[v] = round(float((O[:, 2] > 0.3).mean()), 2)
        picture(im, m, O, dst / f"{v}.jpg")
    write(dst / "outline.json", dict(photos=out, whose=spec.get("whose") or {}))
    report = dict(status="REVIEW", scope="Outlines of the car in its photos. Look at every picture", clear=told, brief=dict(photos=len(out), clear=told, next="look at the pictures: skip what is not body, click where it runs wrong, run again. Then name the folder in doubt and in live surface: outline"))
    write(dst / "report.json", report)
    return report


if __name__ == "__main__":
    import sys

    print(json.dumps(run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))["brief"]))
