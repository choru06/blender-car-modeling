"""The ledger of edges. Every clear edge that a photo shows on the car has to be explained: by a line of the model, by a part, or as a reflection.

What nobody drew cannot be found by looking at what was drawn. So this goes the other way round: it takes the edges out of the photos,
strikes out all that the model already has, and asks of the rest whether it sits on the car. An edge that belongs to the metal is seen in the
same place of the car from another viewpoint. A reflection or a shadow wanders off."""

import cv2 as cv
import numpy as np
import edit
from tracer import shoot

SOLID = ("paint", "plastic", "silver", "satin")


def drawn(e, C, wide):
    """Pixels near a line of the model"""
    m = np.zeros(e.shape, np.uint8)
    for X in C.values():
        X = np.asarray(X, float)
        s = edit.measure(X)
        X = np.stack([np.interp(np.linspace(0, s[-1], max(8, int(s[-1] / 8))), s, c) for c in X.T], 1)
        for k in (1, -1):
            Y = X * [1, k, 1]
            p = shoot(e.c, e.size, Y) * e.k
            i = p.round().astype(int)
            ok = (i >= 0).all(1) & (i[:, 0] < e.shape[1]) & (i[:, 1] < e.shape[0])
            q = np.clip(i, 0, np.array(e.shape[::-1]) - 1)
            f = e.ids[q[:, 1], q[:, 0]]
            ok &= (f < 0) | (np.linalg.norm(Y - e.eye, axis=1) < np.linalg.norm(e.mid[np.maximum(f, 0)] - e.eye, axis=1) + 60)
            for a, b, g, h in zip(p[:-1], p[1:], ok[:-1], ok[1:]):
                if g and h:
                    cv.line(m, tuple(int(t) for t in a * 8), tuple(int(t) for t in b * 8), 255, max(1, int(round(wide))), cv.LINE_8, 3)
    return m > 0


def leftover(e, C, solid, skip, mm=14.0, least=70.0):
    """Edges of one photo that no line explains, as chains of pixels"""
    grey = cv.GaussianBlur(cv.cvtColor(e.small, cv.COLOR_BGR2GRAY), (0, 0), 1.1)
    edge = cv.Canny(cv.createCLAHE(2.0, (8, 8)).apply(grey), 60, 130) > 0
    px = e.k / e.mm  # small pixels per mm
    name = np.where(e.ids >= 0, e.of[np.maximum(e.ids, 0)], "")
    on = np.isin(name, list(solid))
    on = cv.erode(on.astype(np.uint8), cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * int(9 * px + 1) + 1,) * 2)) > 0
    known = drawn(e, C, 2 * mm * px + 2)
    if skip is not None:
        known |= skip
    rest = edge & on & ~known
    n, tag, stat, _ = cv.connectedComponentsWithStats(rest.astype(np.uint8), connectivity=8)
    out = []
    for k in np.flatnonzero(np.hypot(stat[:, 2], stat[:, 3]) >= least * px):
        if k:
            x0, y0, w, h = stat[k, :4]
            y, x = np.nonzero(tag[y0 : y0 + h, x0 : x0 + w] == k)
            out.append(np.c_[x + x0, y + y0].astype(float))
    return edge & on, rest, out


def book(eyes, C, solid, skip=None, mm=10.0):
    """[{points_mm, seen_in, mm, panel}] edges on the metal that the model lacks, longest first, and how many were reflections"""
    seen = {}
    for e in eyes:
        every, rest, chains = leftover(e, C, solid, (skip or {}).get(e.name))
        far = cv.distanceTransform((~rest).astype(np.uint8), cv.DIST_L2, 5)
        seen[e.name] = (e, every, rest, chains, far)
    found, wandered = [], 0
    for e, _, _, chains, _ in seen.values():
        for q in chains:
            q = q[:: max(1, len(q) // 60)]
            P = e.body.hit(e.c, e.size, e.ids, e.k, q / e.k)
            P = P[~np.isnan(P[:, 0])]
            if len(P) < 8:
                continue
            agree, asked = [e.name], 0
            for f, _, rest, _, far in seen.values():
                if f is e:
                    continue
                best = None
                for k in (1, -1):
                    Y = P * [1, k, 1]
                    p = shoot(f.c, f.size, Y) * f.k
                    i = p.round().astype(int)
                    ok = (i >= 1).all(1) & (i[:, 0] < f.shape[1] - 1) & (i[:, 1] < f.shape[0] - 1)
                    i = np.clip(i, 0, np.array(f.shape[::-1]) - 1)
                    t = f.ids[i[:, 1], i[:, 0]]
                    ok &= (t >= 0) & (np.linalg.norm(f.mid[np.maximum(t, 0)] - Y, axis=1) < 70)
                    look = f.body.n[np.maximum(t, 0)]
                    way = f.eye - Y
                    ok &= np.abs((look * way).sum(1)) / np.linalg.norm(way, axis=1) > 0.25
                    turn = np.degrees(np.arccos(np.clip(((e.eye - P) * [1, k, 1] * way).sum(1) / np.linalg.norm(e.eye - P, axis=1) / np.linalg.norm(way, axis=1), -1, 1)))
                    if ok.sum() < 0.6 * len(P) or np.median(turn) < 8:  # from almost the same place a reflection stays where it is
                        continue
                    near = (far[i[ok, 1], i[ok, 0]] < mm * f.k / f.mm + 1).mean()
                    chance = float(cv.dilate(rest.astype(np.uint8), np.ones((3, 3)))[max(0, i[:, 1].min() - 40) : i[:, 1].max() + 40, max(0, i[:, 0].min() - 40) : i[:, 0].max() + 40].mean())
                    best = max(best or 0, near if chance < 0.12 else 0)
                if best is not None:
                    asked += 1
                    if best > 0.75:
                        agree.append(f.name)
            if len(agree) < 2:
                wandered += asked > 0
                continue
            P = P * [1, np.sign(np.median(P[:, 1])) or 1, 1]
            u = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][0]
            P = P[np.argsort(P @ u)]
            i = np.clip(q.round().astype(int), 0, None)
            names, count = np.unique(e.of[np.maximum(e.ids[i[:, 1], i[:, 0]], 0)], return_counts=True)
            found.append(dict(points_mm=P, seen_in=agree, view=e.name, mm=float(np.linalg.norm(P[-1] - P[0])), panel=str(names[count.argmax()]), px=q / e.k))
    found.sort(key=lambda r: -r["mm"] * len(r["seen_in"]))
    kept = []
    for r in found:  # the same edge comes from every photo that shows it
        from scipy.spatial import cKDTree

        if all((cKDTree(k["points_mm"]).query(r["points_mm"])[0] < 22).mean() < 0.6 for k in kept):
            kept.append(r)
    return kept, wandered


def show(eyes, kept, file, most=12):
    """Each missing edge in the photo that shows it best"""
    eye, tiles = {e.name: e for e in eyes}, []
    for n, r in enumerate(kept[:most]):
        e = eye[r["view"]]
        p = r["px"] * e.k
        c, h = p.mean(0), max(60.0, np.ptp(p, axis=0).max() * 0.75)
        im = cv.copyMakeBorder(e.small, 200, 200, 200, 200, cv.BORDER_CONSTANT)
        x, y = (c + 200 - h).astype(int)
        x, y = max(0, x), max(0, y)
        cut = im[y : y + int(2 * h), x : x + int(2 * h)]
        a = cv.resize(cut, (330, 330), interpolation=cv.INTER_CUBIC)
        b = a.copy()
        for q in (p + 200 - [x, y]) * 330 / max(cut.shape[:2]):
            cv.circle(b, tuple(int(t) for t in q), 2, (0, 0, 255), -1, cv.LINE_AA)
        t = np.hstack([a, b])
        cv.rectangle(t, (0, 0), (660, 18), (0, 0, 0), -1)
        cv.putText(t, f"missing {n + 1}: {r['mm']:.0f} mm on {r['panel']}  {'+'.join(r['seen_in'])}", (4, 13), 0, 0.4, (255, 255, 255), 1, cv.LINE_AA)
        tiles.append(t)
    if tiles:
        if len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        cv.imwrite(str(file), np.vstack([np.hstack(tiles[i : i + 2]) for i in range(0, len(tiles), 2)]), [cv.IMWRITE_JPEG_QUALITY, 88])
