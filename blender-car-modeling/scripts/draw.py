"""What makes this car this car is drawn on photos, and lands on the metal. One photo is enough: the car is there already, so a line lies where the look through that pixel meets its skin.
A second photo from another side says how deep it really lies. Where lines meet they are led into each other, and the panels are found anew by fill.

draw.json: {"plan": "fit1/live.json", "cameras": "fit1/request.json", "images": "fit1/request.json",
 "lines": {"Haunch": {"P3": [[x, y], ..], "P5": [[x, y], ..], "kind": "crease", "radius_mm": 14}, ..},
 "drop": ["Fog_*"], "inside": {"Opening*": "mesh"}}

kind: crease (the metal turns there), gap (a joint, 4 mm or "gap_mm") or edge (another material or an opening begins).
A photo may be written "P3 left" or "P3 right" when the half of the car the line lies on cannot be seen from its place. A line that crosses the middle of the car is cut there.
turn_deg: how far the metal turns there, + a ridge, - a hollow, one number or a list along the line.
outline: {"P1": [[[x, y], ..], ..]}: pieces of the car against its background. The whole draft is bent there first, and the sheets have to touch them.
"kind": "part": a line of something bolted on, like the edge of a spoiler. It forms no metal and goes to part_lines.json. "beside": "SpoilerEdge", "mm": [dx, dy, dz] or one of these for each place along it: a line nobody can see.
A line that has the name of an old one takes its place. drop: lines of the neutral car that this one does not have. inside: what a cell with nothing but these lines around it is made of. look: the same by the name of the panel, {"Roof": "gloss black"}.
"body": a folder of live. Its skin is taken instead of the first draft's."""

from fnmatch import fnmatchcase
import os
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial import Delaunay, cKDTree

import blueprint
import edit
import fill
import fit
import law
import outline
from kept import ask, kept
from quality import check, flag, read, result, write

NEAR = 16.0  # mm in the picture within which two lines are meant to meet
DEEP = 110.0  # mm one may lie behind the other there and still be meant
SKIN = 28.0  # mm the skin of a first draft may be wrong by
CLICK = 1.6  # px a careful click is off by, in a picture 1600 px wide
OLD = 14.0  # mm a line of the first draft may be wrong by
KINDS = ("crease", "gap", "edge", "part")
SAYS = ("kind", "radius_mm", "turn_deg", "fade_mm", "gap_mm", "beside", "mm")  # what is said of a line besides its places in the photos
FIRM_MM = 15.0  # a corner whose depth several looks settle to within this stays where it is
BEHIND = -15  # mm a mesh lies behind what frames it
ASIDE = 3.0, 10.0  # degrees two sheets may turn at a drawn line of which nobody said that they do. Paint, plastic and lamps lie flush. A pane and its pillar do not, and held to one plane they push the line between them a hand's breadth aside
FADE = 250.0  # mm over which a crease dies away
RING = ("Arch",)  # a wheel opening stays round about its wheel. What is drawn comes to it


# -------------------------------------------------------------------------------------------------------------------------------- the skin
def skin_of(plan, C, nodes, metal):
    """The car as triangles, right half"""
    T = []
    panels = {**plan["panels"], **{f: r["around"] for f, r in (plan.get("frames") or {}).items()}}
    for p, sides in panels.items():
        try:
            X = fill.outline_of(sides, C, nodes)
        except KeyError:
            continue
        X = X[np.r_[True, np.linalg.norm(np.diff(X, axis=0), axis=1) > 1e-6]]
        X, _ = fill.even(np.vstack([X, X[:1]]), 22.0)
        X = X[:-1]
        to = fill.flat_on(X)
        q = to(X)[:, :2]
        inner = [np.asarray(P, float) for k, P in metal.items() if fnmatchcase(p, k) or fnmatchcase(p + "*", k)]
        if inner and len(np.vstack(inner)):
            P = np.vstack(inner)
            u = to(P)
            ring = q.astype(np.float32).reshape(-1, 1, 2)
            k = [i for i, v in enumerate(u) if cv2.pointPolygonTest(ring, (float(v[0]), float(v[1])), True) > 12]
            X, q = np.vstack([X, P[k]]), np.vstack([q, u[k, :2]])
        n = len(to(X))
        try:
            D = Delaunay(q)
        except Exception:
            continue
        edge = fill.outline_of(sides, C, nodes)
        e = to(edge)[:, :2].astype(np.float32).reshape(-1, 1, 2)
        for t in D.simplices:
            m = q[t].mean(0)
            if cv2.pointPolygonTest(e, (float(m[0]), float(m[1])), False) >= 0:
                T.append(X[t])
    return np.array(T)


def rays(cam, size, uv):
    """Eye and way of the look through every pixel, mm"""
    uv = np.asarray(uv, float)
    f = np.exp(cam[6]) * size[0]
    q = np.stack([(uv[:, 0] - size[0] * (0.5 + cam[7])) / f, (uv[:, 1] - size[1] / 2 - size[0] * cam[8]) / f, np.ones(len(uv))], 1)
    d = q @ fit.turn(cam[:3])
    return cam[3:6] * 1000, d / np.linalg.norm(d, axis=1)[:, None]


def cast(eye, D, T):
    """How far along every look the first metal lies, and whether it was hit at all. A look that goes past takes the depth of the metal it passes nearest"""
    out, hit = np.full(len(D), np.nan), np.zeros(len(D), bool)
    if not len(D):
        return out, hit
    middle = D.sum(0) / (np.linalg.norm(D.sum(0)) + 1e-12)  # all looks of a line leave in one bundle. Metal that lies beside it is met by none of them
    mid = T.mean(1) - eye
    far = np.linalg.norm(mid, axis=1)
    size = np.sqrt(((T - eye - mid[:, None]) ** 2).sum(2).max(1)) * 1.1
    wide = np.degrees(np.arccos(np.clip((D @ middle).min(), -1, 1))) + 0.01
    near = np.degrees(np.arccos(np.clip(mid @ middle / far, -1, 1))) - np.degrees(np.arcsin(np.clip(size / far, 0, 1))) < wide
    S = T[near]
    a, u, v = S[:, 0], S[:, 1] - S[:, 0], S[:, 2] - S[:, 0]
    s = eye - a
    K, B, C = np.cross(v, u), np.cross(v, s), np.cross(s, u)  # everything asked here is even in the way of the look
    deep = (v * C).sum(1)
    for i in range(0, len(D), 64):
        d = D[i : i + 64].T
        k = K @ d
        ok = np.abs(k) > 1e-9
        f = 1 / np.where(ok, k, 1)
        b, c, t = f * (B @ d), f * (C @ d), f * deep[:, None]
        ok &= (b >= -0.04) & (c >= -0.04) & (b + c <= 1.04) & (t > 100)  # two panels may leave a hair of air between them, and nobody is meant to look through it
        t = np.where(ok, t, np.inf).min(0, initial=np.inf)
        hit[i : i + 64] = good = np.isfinite(t)
        out[i : i + 64][good] = t[good]
    if not hit.all():
        mid = T.reshape(-1, 3) - eye
        for i in np.flatnonzero(~hit):
            t = mid @ D[i]
            miss = np.linalg.norm(mid - t[:, None] * D[i], axis=1)
            out[i] = t[(miss + 0.2 * (t - t.min())).argmin()]
    return whole(out), hit


def whole(t, jump=160.0):
    """Depths along a line without the places where the look slipped past the car and met its far side"""
    n = len(t)
    if n < 4:
        return t
    runs = np.split(np.arange(n), np.flatnonzero(np.abs(np.diff(t)) > jump) + 1)
    if len(runs) == 1:
        return t
    big = [r for r in runs if len(r) >= max(2, 0.08 * n)] or runs
    home = min(big, key=lambda r: np.median(t[r]) - 4.0 * len(r))
    good = np.zeros(n, bool)
    good[home] = True
    for side in (range(home[-1] + 1, n), range(home[0] - 1, -1, -1)):  # on from there, as long as the depth goes on as it did
        last, step = (home[-1], 0.0) if side.step > 0 else (home[0], 0.0)
        for i in side:
            if abs(t[i] - t[last]) < jump + 12.0 * (abs(i - last) - 1):
                good[i], last = True, i
    return np.interp(np.arange(n), np.flatnonzero(good), t[good])


# ------------------------------------------------------------------------------------------------------------------------------- one line
def reading(uv, grey, kind, reach):
    """The clicks as a calm curve, drawn to the edge that runs along them"""
    uv = np.asarray(uv, float)
    long = np.linalg.norm(np.diff(uv, axis=0), axis=1)
    keep = np.r_[True, long > 0.5]
    uv = uv[keep]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(uv, axis=0), axis=1))]
    u = np.linspace(0, s[-1], max(12, int(s[-1] / 4)))
    if len(uv) > 2:  # a calm way through all clicks, with a corner only where one was clicked
        q = np.stack([PchipInterpolator(s, c)(u) for c in uv.T], 1)
        turn = _bends(uv)
        if turn.max(initial=0) < 40:
            tube = law.taut(np.c_[q, 0 * u], 1.2)[:, :2]
            q = tube
    else:
        q = np.stack([np.interp(u, s, c) for c in uv.T], 1)
    if grey is not None and reach > 0 and s[-1] > 30:
        p, good = blueprint.snap(grey, q, reach, "gap" if kind == "gap" else "border", step=4.0, stiff=5.0, s=1.2)
        if good.mean() > 0.7:
            k = np.interp(np.linspace(0, 1, len(q)), np.linspace(0, 1, len(p)), np.arange(len(p)))
            p = np.stack([np.interp(k, np.arange(len(p)), c) for c in p.T], 1)
            if _bends(uv).max(initial=0) < 40:
                p = law.taut(np.c_[p, 0 * u], 1.0)[:, :2]
            q = p
    return q


def _bends(uv):
    if len(uv) < 3:
        return np.zeros(1)
    a, b = np.diff(uv, axis=0)[:-1], np.diff(uv, axis=0)[1:]
    return np.degrees(np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))))


def on_old(eye, D, t, was, most=80.0):
    """Depths from the line of the same name in the first draft where the looks pass it closely. At the rim of a sheet that says more than the sheet, which steps there"""
    if was is None:
        return t
    Y = fill.even(was, 8.0)[0]
    Y = np.vstack([Y, Y * [1, -1, 1]]) - eye
    far = Y @ D.T  # places, looks
    miss = np.sqrt(np.maximum((Y**2).sum(1)[:, None] - far**2, 0))
    k = miss.argmin(0)
    i = np.arange(len(D))
    near = (miss[k, i] < most) & (np.abs(far[k, i] - t) < 400)
    if near.mean() < 0.5:
        return t
    at = np.flatnonzero(near)
    off = np.interp(i, at, far[k, i][at] - t[at])
    return np.where(near, far[k, i], t + off)


def crossed(eye, D, t, r, cam, size, reach=450.0, step=6.0, soft=1.0):
    """Two photos that look at a line from different sides say where it is, whatever the draft thinks: along each look, the depth at which it meets the line in the other photo -> depths, how sure (mm), nan where nothing is said"""
    n, s = len(D), np.arange(-reach, reach + 1, step)
    X = eye + (t[:, None] + s)[..., None] * D[:, None]
    u = fit.shoot(cam, X.reshape(-1, 3) * r["flip"], size).reshape(n, len(s), 2)
    q = fill.even(np.c_[r["q"], np.zeros(len(r["q"]))], 0.5)[0][:, :2]
    tree, px = cKDTree(q), soft * CLICK * size[0] / 1600
    d, at = tree.query(u)
    ahead = q[np.minimum(at + 3, len(q) - 1)] - q[np.maximum(at - 3, 0)]
    may = [[] for _ in range(n)]
    for i in range(n):
        go = np.gradient(u[i], axis=0)
        for k in np.flatnonzero((d[i] <= np.r_[np.inf, d[i, :-1]]) & (d[i] <= np.r_[d[i, 1:], np.inf])):
            w, g = ahead[i, k] / (np.linalg.norm(ahead[i, k]) + 1e-9), go[k]
            over = abs(g[0] * w[1] - g[1] * w[0])  # px across the line there for every step in depth
            if d[i, k] > 0.7 * np.linalg.norm(g) + 0.6 or over < 0.3 * np.linalg.norm(g) or not 4 < at[i, k] < len(q) - 5:
                continue
            # Where the look runs along the line for a while, a pixel decides at which end of it they cross. So: how far does the crossing go when a click or a camera is off by a few?
            v = (q - q[at[i, k]]) / np.linalg.norm(g)
            along, beside = v @ g / np.linalg.norm(g), np.abs(v @ [-g[1], g[0]])
            a, b = np.flatnonzero(beside[: at[i, k] + 1] > 3 * px), at[i, k] + np.flatnonzero(beside[at[i, k] :] > 3 * px)
            if not len(a) and not len(b):
                continue
            far = max(np.abs(along[a[-1] if len(a) else 0]), np.abs(along[b[0] if len(b) else -1]))
            sure = max(2.0, px / over * step, far * step / 1.5)
            if sure < SKIN:  # worse than that the draft knows it better
                off = (q[at[i, k]] - u[i, k]) @ [w[1], -w[0]] / (g @ [w[1], -w[0]])
                may[i].append((s[k] + np.clip(off, -1, 1) * step, sure, at[i, k]))
    # One calm way through them, from one end of the other line to its other end. A look along the level part of a brow misses that part by a hair and meets its upright one, which is no answer
    home = fit.shoot(cam, X[:, len(s) // 2] * r["flip"], size)
    along = np.sign(np.diff(home, axis=0).sum(0) @ (q[-1] - q[0])) or 1.0
    rows = np.array([(i, c, e, a) for i in range(n) for c, e, a in may[i]]).reshape(-1, 4)
    best, back = np.zeros(len(rows)), np.full(len(rows), -1)
    gain = 4.0 - 0.5 * (rows[:, 1] / 100) ** 2
    for j, (i, c, _, a) in enumerate(rows):
        gap = i - rows[:j, 0]
        on = best[:j] - gap * ((c - rows[:j, 1]) / np.maximum(gap, 1) / 9.0) ** 2 - 25.0 * (along * (a - rows[:j, 3]) < -4) - 1e9 * (gap < 1)
        if j and on.max() > 0:
            back[j], best[j] = on.argmax(), on.max()
        best[j] += gain[j]
    out = np.full((n, 2), np.nan)
    j = int(best.argmax()) if len(rows) else -1
    while j >= 0:
        out[int(rows[j, 0])] = rows[j, 1:3]
        j = back[j]
    return t + out[:, 0], out[:, 1]


def by_two(eye, D, t, others, cams, sizes, soft=1.0):
    """The depths of a line where its photos cross, and calmly on from there with the form of the draft"""
    n, A, b, best = len(t), np.zeros(len(t)), np.zeros(len(t)), 99.0
    for r in others:
        c, e = crossed(eye, D, t, r, cams[r["photo"]], sizes[r["photo"]], soft=soft)
        ok = np.isfinite(c)
        if ok.sum() < 6:
            continue
        A[ok] += 1 / e[ok] ** 2
        b[ok] += (c[ok] - t[ok]) / e[ok] ** 2
        best = min(best, np.sort(e[ok])[5])
    if best > 20:  # one steep piece is enough to say how far off the draft is here. Level all along, the photos say nothing
        return t
    at = np.flatnonzero(A)
    known = np.isin(np.arange(n), [i for a, c in zip(at[:-1], at[1:]) if c - a < 5 for i in range(a, c + 1)])  # there the line itself is calm. Beyond, what is calm is how far the draft is off
    curve = np.diff(np.eye(n), 2, axis=0) / 3.0
    slope = np.diff(np.eye(n), axis=0)[~(known[1:] & known[:-1])] / 3.0
    own = curve[known[1:-1]]
    return t + np.linalg.solve(np.diag(A) + slope.T @ slope + curve.T @ curve, b - own.T @ (own @ t))


def simple(eye, D, t, sure, middle, q, spine=(), held=None):
    """The depths of a line, made as simple as lines on cars are. Two photos say how deep a level line lies to a few cm only, a few cm more here and less there, and a sheet that follows this is a wavy sheet.
    In the photo that leads nothing moves: every point goes along its own look. A line that ends in the middle of the car is one bow around the nose or the tail, seen from above, and never hollow. Any other changes its depth evenly from one end to its other. spine: the lines of the draft along the middle of the car, where the view from the side has put them. held: {point: depth} where it goes through a place known in space. Several lines
    meet there, and none of them grows simpler by leaving it"""
    held, t = held or {}, t.copy()
    for i, z in held.items():
        t[i] = z

    def kept_ends(new):
        for i, z in held.items():
            new = new + (z - new[i]) * np.exp(-np.abs(s - s[i]) / min(170.0, 0.4 * long + 1))
        return new

    X, w = eye + t[:, None] * D, 1 / np.maximum(sure, 2.0)
    s = edit.measure(X)
    long = s[-1]
    ways = np.gradient(X, axis=0)
    ways /= np.linalg.norm(ways, axis=1)[:, None] + 1e-9
    if np.percentile(np.linalg.norm(np.cross(ways, D), axis=1), 20) < 0.3:  # this photo looks along the line, so its depth is how far along it one is
        return t
    if any(middle) and np.ptp(X[:, 1]) > 150:
        e = 0 if middle[0] else -1
        x0 = X[e, 0]
        c = x0 + (900.0 if x0 < 0 else -900.0)  # what it goes around
        ahead = np.sign(x0 - c)
        there = met_in_the_middle(eye, D[e], t[e], spine)
        plan = lambda P: (np.arctan2(np.abs(P[:, 1]), np.maximum((P[:, 0] - c) * ahead, 1.0)), np.hypot(P[:, 0] - c, P[:, 1]))
        a, far = plan(X)
        if a.max() > 1.45:  # it runs on along the side of the car
            return t
        bow = lambda a: np.stack([a**k for k in (0, 2, 4, 6)], 1)
        V = np.c_[bow(a), np.ones(len(a))]  # the last: how far all of it lies off, together. A draft is wrong in one piece, and photos of a level line say nothing against it
        soft = np.diag([0.0, *(4 / np.array([250.0, 200, 200]) ** 2), 1 / (1.5 * np.median(sure) if there is not None else 0.1) ** 2])
        v = w.copy()
        for _ in range(12):  # a few cm in one place are no reason to bend
            A, b = (V * v[:, None] ** 2).T @ V + soft, V.T @ (v**2 * far) + soft @ [0, k0(far, a), 0, 0, 0]
            if there is not None:  # as good as a quarter of the line
                A[0, 0] += len(t) / 4 / 6.0**2
                b[0] += len(t) / 4 / 6.0**2 * abs(there[0] - c)
            for i in held:
                A += np.outer(V[i], V[i]) * len(t) / 4 / 4.0**2
                b += V[i] * far[i] * len(t) / 4 / 4.0**2
            k = np.linalg.solve(A, b)
            v = w / (1 + ((V @ k - far) / 25.0) ** 2) ** 0.5
        most = 0.47 * k[0]
        if k[1] > most:  # straight across the car, or hollow
            k[1] = most
            k[0] = np.average(far - V[:, 1:] @ k[1:], weights=v**2)
        k, new = k[:4], t.copy()
        for _ in range(25):  # along its look to where that bow is
            P = eye + new[:, None] * D
            a, far = plan(P)
            off = far - bow(a) @ k
            b, wide = plan(P + 0.5 * D)
            grow = (wide - bow(b) @ k - off) / 0.5
            new = new - np.clip(off / np.where(np.abs(grow) < 0.15, 0.15 * np.where(grow < 0, -1, 1), grow), -40, 40)
        return kept_ends(new) if (np.abs(new - t) < 160).all() else t
    if _bends(q[:: max(1, len(q) // 12)]).max(initial=0) < 25:
        n, v = len(t), w.copy()
        step = max(long, 1.0) / (n - 1)
        D2, D3 = np.diff(np.eye(n), 2, axis=0), np.diff(np.eye(n), 3, axis=0)
        round_ = min(500.0 / step**2, 1e4) ** 2 * D2.T @ D2  # and nothing bends tighter than half a metre in depth
        firm = min((900.0 / (2 * np.pi * step)) ** 6, 1e7)  # waves shorter than about 900 mm are none of the car
        fast = np.zeros(n)
        fast[list(held)] = 1e6
        for _ in range(12):
            new = np.linalg.solve(np.diag(v**2 + fast) + np.mean(v**2) * firm * D3.T @ D3 + round_, (v**2 + fast) * t)
            v = w / (1 + ((new - t) / 25.0) ** 2) ** 0.5
        return new
    else:  # around corners the depth is that of the metal it lies on
        a = (q - q.mean(0)) / (np.ptp(q, axis=0).max() / 2 + 1e-9)
        V = np.stack([a[:, 0] ** i * a[:, 1] ** j for i, j in ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))], 1)
    v = w.copy()
    for _ in range(12):
        v[list(held)] = w.max() * len(t) ** 0.5
        k = np.linalg.solve((V * v[:, None] ** 2).T @ V + np.diag([0] + [1e-5] * (V.shape[1] - 1)) * len(t), V.T @ (v**2 * (t - t.mean())))
        v = w / (1 + ((V @ k + t.mean() - t) / 15.0) ** 2) ** 0.5
    return kept_ends(V @ k + t.mean())


def met_in_the_middle(eye, d, t, spine, most=170.0):
    """Where a look that runs along the middle of the car meets a line that lies there, seen from the side -> the place or None"""
    if abs(eye[1]) > 0.15 * t or abs(d[1]) > 0.15:
        return None  # it crosses the middle, and by that alone its depth is known
    a, w, best = eye[[0, 2]], d[[0, 2]], None
    for Y in spine:
        P = np.asarray(Y, float)[:, [0, 2]]
        off = (P - a) @ [-w[1], w[0]]
        far = (P - a) @ w / (w @ w)
        for i in np.flatnonzero(off[:-1] * off[1:] <= 0):
            u = off[i] / (off[i] - off[i + 1]) if off[i] != off[i + 1] else 0.0
            at = far[i] + u * (far[i + 1] - far[i])
            if abs(at - t) < most and (best is None or abs(at - t) < abs(best - t)):
                best = at
    return None if best is None else (eye + best * d) * [1, 0, 1]


def k0(far, a, wide=2600.0):
    """How the distance grows with the angle on a bow of the usual width"""
    r = float(np.median(far))
    return r / 2 - r * r / (2 * wide)


def laid(readings, cams, sizes, T, knots=9, was=None, tips=None, pins=None, spine=(), calm=True, soft=1.0):
    """readings: [(photo, half, curve in pixels)] -> points in space, how well each depth is known (mm), how far the photos are apart (px), the photo that leads.
    soft: how much worse than a sharp edge this line can be clicked"""
    tips, pins = tips or {}, pins or {}
    base, best = None, -1
    rows, looks = [], []
    for v, half, q in readings:
        eye, D = rays(cams[v], sizes[v], q)
        both = np.vstack([T, T * [1, -1, 1]])
        t, hit = cast(eye, D[:: max(1, len(D) // 40)], both)
        i = np.arange(len(D))[:: max(1, len(D) // 40)]
        t = on_old(eye, D, np.interp(np.arange(len(D)), i, t), was)
        X = eye + t[:, None] * D
        if half is None:
            half = 1.0 if np.median(X[:, 1]) >= 0 else -1.0
        looks.append(dict(photo=v, q=q, eye=eye, D=D, t=t, flip=np.array([1, half, 1])))
    for r in looks:
        v, q, eye, D, flip = (r[k] for k in ("photo", "q", "eye", "D", "flip"))
        r["t"] = gaussian_filter1d(median_filter(r["t"], 5, mode="nearest"), 1.6, mode="nearest")  # the first skin has steps between its panels, the line has none
        i = np.unique(np.linspace(0, len(D) - 1, 60).round().astype(int))
        t = np.interp(np.arange(len(D)), i, by_two(eye * flip, D[i] * flip, r["t"][i], [x for x in looks if x is not r], cams, sizes, soft) - r["t"][i]) + r["t"]
        X = (eye + t[:, None] * D) * flip
        # a line that runs over the middle is cut there, the longer half counts
        if (X[:, 1] < -4).any() and (X[:, 1] > 4).any():
            k = X[:, 1] > 0
            runs = np.split(np.arange(len(k)), np.flatnonzero(np.diff(k.astype(int))) + 1)
            run = max((r for r in runs if k[r[0]]), key=len)
            a, b = run[0], run[-1]
            cut = [None, None]
            if a > 0:
                cut[0] = q[a - 1] + (q[a] - q[a - 1]) * X[a - 1, 1] / (X[a - 1, 1] - X[a, 1])
            if b < len(q) - 1:
                cut[1] = q[b] + (q[b + 1] - q[b]) * X[b, 1] / (X[b, 1] - X[b + 1, 1])
            q = np.vstack([*([cut[0][None]] if cut[0] is not None else []), q[a : b + 1], *([cut[1][None]] if cut[1] is not None else [])])
            middle = (cut[0] is not None, cut[1] is not None)
            eye, D = rays(cams[v], sizes[v], q)
            t = np.interp(np.linspace(0, 1, len(q)), np.linspace(0, 1, b + 1 - a), t[a : b + 1])
            X = (eye + t[:, None] * D) * flip
        else:
            middle = (abs(X[0, 1]) < 9, abs(X[-1, 1]) < 9)
        long = edit.measure(X)[-1]
        sharp = np.linalg.norm(np.diff(q, axis=0), axis=1).sum() / max(long, 1)  # px per mm
        ways = np.gradient(X, axis=0)
        ways /= np.linalg.norm(ways, axis=1)[:, None] + 1e-9
        across = np.median(np.linalg.norm(np.cross(ways, D * flip), axis=1))
        rows.append(dict(photo=v, flip=flip, q=q, eye=eye * flip, D=D * flip, t=t, X=X, middle=middle))
        score = long * min(across, 1) * min(sharp, 1.2) * (1 + 0.5 * sum((v, e) in tips for e in (0, -1)))  # best the photo that shows it from corner to corner
        if score > best:
            base, best = rows[-1], score
    n = 48
    s = edit.measure(base["X"])
    at = np.interp(np.linspace(0, s[-1], n), s, np.arange(len(s)))
    pick = lambda A: np.stack([np.interp(at, np.arange(len(A)), c) for c in A.T], 1)
    q0 = pick(base["q"])
    eye, D = rays(cams[base["photo"]], sizes[base["photo"]], q0)
    eye, D = eye * base["flip"], D * base["flip"]
    t0 = np.interp(at, np.arange(len(s)), base["t"])
    t0 = gaussian_filter1d(median_filter(t0, 5, mode="nearest"), 1.6, mode="nearest")  # the first skin has steps between its panels, the line has none
    x = np.linspace(0, 1, n)
    spots = {i % n: pins[base["photo"], i] for i in (0, -1) if (base["photo"], i) in pins}
    for uv, K, W in pins.get((base["photo"], "in"), ()):
        far = np.linalg.norm(q0 - uv, axis=1)
        i = int(far.argmin())
        if 1 < i < n - 2 and i not in spots and far[i] < 0.02 * sizes[base["photo"]][0]:
            spots[i] = K, W
    known = {i: float((K - eye) @ D[i]) for i, (K, _) in spots.items()}
    firm = {i: z for i, z in known.items() if D[i] @ spots[i][1] @ D[i] > 1 / (FIRM_MM if i in (0, n - 1) else FIRM_MM / 2) ** 2}
    if any(abs(t0[i] - t) > 60 for i, t in known.items()):  # at a corner that is known the look missed the skin, and it did so for a while beside it. What a calm line from the corner can follow of the skin counts, the rest does not
        V = np.vander(2 * x - 1, 4)
        sd, c = np.ones(n), None
        for _ in range(25):
            A = np.vstack([V / sd[:, None], *(V[[i]] * 4 for i in known), 0.02 * np.eye(4)[:2]])
            c = np.linalg.lstsq(A, np.r_[t0 / sd, [4 * t for t in known.values()], 0, 0], rcond=None)[0]
            sd = 1 + (np.abs(V @ c - t0) / 20.0) ** 2
        t0 = V @ c
    if known:  # by as much as the skin of the draft is wrong at a place that is known, it is wrong beside it as well
        run, i = np.interp(at, np.arange(len(s)), s), sorted(known)
        beyond = np.maximum(np.maximum(run[i[0]] - run, run - run[i[-1]]), 0)
        t0 = t0 + np.interp(run, run[i], [(known[k] - t0[k]) / (1 + 1 / (SKIN**2 * (D[k] @ spots[k][1] @ D[k]))) for k in i]) * np.exp(-beyond / 600.0)
    k = np.linspace(0, 1, knots)
    from scipy.interpolate import CubicSpline

    B = CubicSpline(k, np.eye(knots), bc_type="natural")(x)
    d = np.zeros(knots)
    stiff = np.diff(np.eye(knots), 2, axis=0) / 6.0
    others = [r for r in rows if r is not base]
    H = None
    for turn in range(12):
        X = eye + (t0 + B @ d)[:, None] * D
        prior = np.diag(1 / (1 + (d / (2 * SKIN)) ** 2)) * 3 / knots / SKIN**2 + stiff.T @ (stiff / (1 + (stiff @ d / 3) ** 2)[:, None])  # a draft that is a hand off where two photos agree has no say there, neither in where the line lies nor in its form. It errs in large pieces: all along a line it has not said more than three things
        A, b = prior.copy(), -prior @ d
        for i, (K, W) in spots.items():  # a corner that several photos show from different sides is a place in space, whatever this line alone would say
            A += np.outer(B[i], B[i]) * (D[i] @ W @ D[i])
            b += B[i] * (D[i] @ W @ (K - X[i]))
        for r in others:
            cam, size = cams[r["photo"]], sizes[r["photo"]]
            p = fit.shoot(cam, X * r["flip"], size)
            g = fit.shoot(cam, (X + D) * r["flip"], size) - p
            q = r["q"]
            px = soft * CLICK * size[0] / 1600
            foot, _, j = edit.nears(q, p)
            ok = (j >= 0.5) & (j <= len(q) - 1.5)
            k = j[ok].astype(int)
            w = q[np.minimum(k + 1, len(q) - 1)] - q[k]
            w = np.stack([-w[:, 1], w[:, 0]], 1) / (np.linalg.norm(w, axis=1)[:, None] + 1e-9)
            e, a = ((foot[ok] - p[ok]) * w).sum(1) / px, ((g[ok] * w).sum(1) / px)[:, None] * B[ok]
            weight = 1 / (1 + (e / (30.0 if turn < 4 else 6.0)) ** 2) / 5.0  # neighbours say the same
            # A line is clicked a little too high or a little askew as a whole, and no number of points makes that better. Of a level line it would be a wrong depth of many cm
            N = np.stack([np.ones(ok.sum()), np.linspace(-1, 1, ok.sum())], 1)
            Nw = N * weight[:, None]
            all_ = Nw @ np.linalg.solve(Nw.T @ N + np.eye(2), Nw.T)
            A += (a * weight[:, None]).T @ a - a.T @ all_ @ a
            b += a.T @ (weight * e - all_ @ e)
        go = np.linalg.solve(A, b)
        d, H = d + np.clip(go, -120, 120), A
        if np.abs(go).max() < 0.05:
            break
    X = eye + (t0 + B @ d)[:, None] * D
    sure = np.sqrt(np.einsum("ij,jk,ik->i", B, np.linalg.inv(H), B))
    if calm:
        X = eye + simple(eye, D, t0 + B @ d, sure, base["middle"], q0, spine, held=firm)[:, None] * D
    sure = np.minimum(sure, 1.3 * np.median(sure))  # it is one calm line, so its ends are known by the rest of it
    base["others"] = others
    miss = []
    for r in others:
        p = fit.shoot(cams[r["photo"]], X * r["flip"], sizes[r["photo"]])
        _, gap, j = edit.nears(r["q"], p)
        miss += gap[(j > 0.5) & (j < len(r["q"]) - 1.5)].tolist()
    for r in others:  # where another photo sees more of the line it is carried on with that
        for e in (0, -1):
            if (base["photo"], e) in tips:  # its end was clicked on the end of another line, so there is no more of it
                continue
            way = X[e] - X[1 if e == 0 else -2]
            foot, gap, j = edit.near(r["q"], fit.shoot(cams[r["photo"]], (X[e] * r["flip"])[None], sizes[r["photo"]])[0])
            if gap > 12 * CLICK * sizes[r["photo"]][0] / 1600:
                continue
            j = int(round(j))
            for more in (np.arange(j + 1, len(r["q"])), np.arange(j - 1, -1, -1)):
                if len(more) < 4:
                    continue
                D2, t2 = r["D"][more], gaussian_filter1d(r["t"], 6, mode="nearest")[more]
                Y = r["eye"] + t2[:, None] * D2
                off = float((X[e] - r["eye"]) @ D2[0] - t2[0])
                Y = r["eye"] + (t2 + off)[:, None] * D2
                if (Y[-1] - Y[0]) @ way <= 0.3 * np.linalg.norm(Y[-1] - Y[0]) * np.linalg.norm(way) or edit.measure(Y)[-1] < 40 or min(edit.near(X, p)[1] for p in Y[len(Y) // 2 :]) < 30:
                    continue
                Y = Y[np.linalg.norm(Y - X[e], axis=1) > 6]
                Y = Y[:: max(1, len(Y) // 24)] if len(Y) > 24 else Y
                X = np.vstack([Y[::-1], X] if e == 0 else [X, Y])
                sure = np.r_[np.full(len(Y), 18.0), sure] if e == 0 else np.r_[sure, np.full(len(Y), 18.0)]
                ends = list(base["middle"])
                q = r["middle"][1 if more[-1] > j else 0]
                ends[0 if e == 0 else 1] = q
                base["middle"] = tuple(ends)
                break
    for e, m in zip((0, -1), base["middle"]):
        if m:
            X[e, 1] = 0
    return X, sure, float(np.median(miss)) if miss else None, base


def rests_on(ends, tips, seen, sizes, near=0.0016, clear=2.5, photos=None, lines=None):
    """Ends that were clicked on the side of another line, and on no second one as closely -> {(line, end): that line}. photos: takes in which photos that was seen.
    lines: the clicks themselves. A line drawn to the edge that runs along it may have left the very click another one ends on"""
    votes = {}
    for v, rows in ends.items():
        curves = {n: [q] for n, reads in seen.items() for photo, _, q in reads if photo == v}
        for n, r in (lines or {}).items():
            if n in curves:
                curves[n] += [np.array(uv, float) for k, uv in r.items() if k.split()[0] == v and np.ndim(uv) == 2]
        flat = [(n, q) for n, some in curves.items() for q in some]
        lo, hi = (np.array([f(q, axis=0) for _, q in flat]).reshape(-1, 2) for f in (np.min, np.max))
        for n, e, p, _ in rows:
            if (v, e) in tips[n]:
                continue
            may = {}  # only what comes near at all
            for i in np.flatnonzero((np.maximum(np.maximum(lo - p, p - hi), 0) < 0.02 * sizes[v][0]).all(1)):
                m, q = flat[i]
                if m != n:
                    may[m] = min(may.get(m, np.inf), edit.near(q, p)[1])
            gaps = sorted((g, m) for m, g in may.items())
            if gaps and gaps[0][0] < near * sizes[v][0] and (len(gaps) == 1 or gaps[1][0] > clear * max(gaps[0][0], 0.0008 * sizes[v][0])):
                votes.setdefault((n, e), []).append((gaps[0][0] / sizes[v][0], gaps[0][1], v))
    votes = {k: r for k, r in votes.items() if len({m for _, m, _ in r}) == 1}
    if photos is not None:
        photos.update({k: (r[0][1], {v for *_, v in r}) for k, r in votes.items()})
    return {k: min(r)[1] for k, r in votes.items()}


def where_they_cross(rows, cams, sizes):
    """rows: [(photo, pixel, which half)] -> the place in space all these looks come nearest to, how well it is known, the looks, how far away it is along each"""
    looks = []
    for v, p, flip in rows:
        eye, d = rays(cams[v], sizes[v], p[None])
        looks.append((eye * flip, d[0] * flip, 1.5 * CLICK * sizes[v][0] / 1600 / (np.exp(cams[v][6]) * sizes[v][0])))
    far = [9000.0] * len(looks)
    for _ in range(3):
        A, b = np.zeros((3, 3)), np.zeros(3)
        for (eye, d, wide), z in zip(looks, far):
            W = (np.eye(3) - np.outer(d, d)) / (wide * z) ** 2
            A += W
            b += W @ eye
        K = np.linalg.solve(A, b)
        far = [float((K - eye) @ d) for eye, d, _ in looks]
    return K, A, looks, far


def places(ends, tips, leads, cams, sizes, amiss=None, rests=None, crossings=()):
    """Corners first. Where lines end on one pixel in two photos or more, the looks through it cross in one place, and every line that ends there gets that depth.
    ends: {photo: [(line, its end, pixel, way)]}, leads: {line: the photos as laid read them} -> {line: {(photo, end): (place, how well it is known, 3x3 in 1/mm²)}}. amiss: takes the corners whose looks pass each other.
    rests: {(line, end): (the line on whose side it was clicked, in which photos)}. Such an end is as much a place as a corner is, and so is every crossing.
    crossings: [(line, line, {photo: pixel})]. What passes through such a place has it under (photo, "in"): [(pixel, place, how well known)]"""
    knots, plain_ = [], []  # one per photo: the ends that lie on one pixel. plain_: in that photo they run on into each other
    for v, rows in ends.items():
        left = [r for r in rows if (v, r[1]) in tips[r[0]]]
        while left:
            p = left[0][2]
            mine = [r for r in left if np.linalg.norm(r[2] - p) < 0.004 * sizes[v][0]]
            left = [r for r in left if not any(r is m for m in mine)]
            if any(tips[r[0]][v, r[1]] > 35 for r in mine):  # two of them make a corner. Whatever else was clicked there ends there too
                knots.append((v, np.mean([r[2] for r in mine], 0), {(r[0], r[1]) for r in mine}))
            elif len(mine) > 1 and max(np.linalg.norm(r[2] - p) for r in mine) < 0.0015 * sizes[v][0]:
                plain_.append((v, np.mean([r[2] for r in mine], 0), {(r[0], r[1]) for r in mine}))
    alone = [([(v, r[2], {(n, e)}) for v in sorted(photos) for r in ends[v] if (r[0], r[1]) == (n, e)], [m]) for (n, e), (m, photos) in (rests or {}).items() if len(photos) > 1]
    alone += [([(v, p, {(n, "in"), (m, "in")}) for v, p in sorted(at.items())], [n, m]) for n, m, at in crossings]
    out = {n: {} for n in tips}
    while knots or alone:
        group, through = ([knots.pop(0)], []) if knots else alone.pop(0)
        for k in list(knots):
            if all(k[0] != g[0] for g in group) and any(len(k[2] & g[2]) > 1 for g in group):  # the same two lines end there
                group.append(k)
                knots = [x for x in knots if x is not k]
        for k in plain_:  # a corner in one photo is the same place in another one that looks along its fold
            if not through and all(k[0] != g[0] for g in group) and len(k[2] & group[0][2]) > 1:
                group.append(k)
        if len(group) < 2:
            continue
        flips = lambda v, who: next((r["flip"] for n, _ in sorted(who) for r in leads[n] if r["photo"] == v), None)
        K, A, looks, far = where_they_cross([(v, p, flips(v, who)) for v, p, who in group], cams, sizes)
        more, mine = [], set.union(*(k[2] for k in group))
        for v, rows in ends.items():  # a third photo that shows only one of these lines knows the corner as well, as long as that line ends there and is not cut off somewhere before
            here = [r for r in rows if (r[0], r[1]) in mine]
            if min(far) > 500 and here and not through and all(v != k[0] for k in group):
                flip = flips(v, {(r[0], r[1]) for r in here})
                at = fit.shoot(cams[v], (K * flip)[None], sizes[v])[0] if flip is not None else np.full(2, np.inf)
                here = [r for r in here if np.linalg.norm(r[2] - at) < 0.005 * sizes[v][0]]
                if here:
                    more.append((v, np.mean([r[2] for r in here], 0), {(r[0], r[1]) for r in here}))
        if more:
            group += more
            K, A, looks, far = where_they_cross([(v, p, flips(v, who)) for v, p, who in group], cams, sizes)
        miss = max(np.linalg.norm((K - eye) - ((K - eye) @ d) * d) for eye, d, _ in looks)
        W = np.linalg.inv(np.linalg.inv(A) + np.eye(3) * (4.0**2 + miss**2))
        said = [(*leads[n][0]["ends"][e], leads[n][0]["eye"]) for n, e in sorted(set.union(*(k[2] for k in group))) if e != "in" and "ends" in leads[n][0]]
        said = [(X, sd, (X - eye) / np.linalg.norm(X - eye)) for X, sd, eye in said if np.linalg.norm(X - K) < 150]
        P, V = K, W
        for _ in range(6):  # every line that ends there has an idea of its own how deep that is, and it is the depth that the crossing knows least. Who is far off with it says nothing
            V, b = W.copy(), W @ K
            for X, sd, d in said:
                w = 1 / (1 + (float((X - P) @ d) / (2 * sd)) ** 2) ** 2 / (sd**2 + 4) / 2  # lines read in the same photos err alike
                V += w * np.outer(d, d)
                b += w * d * float(d @ X)
            P = np.linalg.solve(V, b)
        K, W = P, V
        if amiss is not None and miss > 9:
            amiss.append((sorted({n for n, _ in set.intersection(*(g[2] for g in group)) or group[0][2]}), {v: np.round(p, 1).tolist() for v, p, _ in group}, round(float(2 * miss), 1)))
        if min(far) < 500 or miss > 40 or 1 / np.sqrt(np.linalg.eigvalsh(W)[0]) > 60:  # the looks run side by side, or somebody clicked two different corners
            continue
        if abs(K[1]) < 12:
            continue
        for v, _, who in group:
            for n, e in who:
                if e != "in":
                    out[n].setdefault((v, e), (K, W))
        for v, p, _ in group:
            for n in through:
                out[n].setdefault((v, "in"), []).append((p, K, W))
    return out


def same_places(a, b, near=0.3):
    """Whether two answers of places for one line are the same"""
    if set(a) != set(b):
        return False
    for k in a:
        P, Q = ([x[1] for x in r[k]] if k[1] == "in" else [r[k][0]] for r in (a, b))
        if len(P) != len(Q) or any(np.linalg.norm(p - q) > near for p, q in zip(P, Q)):
            return False
    return True


def crossed_lines(seen, first, sizes, names, clear=0.006):
    """Pairs of lines that cross once, amid both of them, in two photos or more -> [(line, line, {photo: pixel})]"""
    by = {}
    for n in names:
        half = {r["photo"]: r["flip"][1] for r in first[n]}
        for v, _, q in seen[n]:
            if v in half:
                by.setdefault(v, []).append((n, half[v], np.asarray(q, float)))
    found = {}
    for v, rows in by.items():
        for i, (n, a, p) in enumerate(rows):
            for m, b, q in rows[i + 1 :]:
                if a != b or (p.min(0) > q.max(0)).any() or (q.min(0) > p.max(0)).any():
                    continue
                u, w, o = np.diff(p, axis=0)[:, None], np.diff(q, axis=0)[None], q[None, :-1] - p[:-1, None]
                turn = u[..., 0] * w[..., 1] - u[..., 1] * w[..., 0]
                turn = np.where(np.abs(turn) < 1e-9, np.nan, turn)
                x, y = (o[..., 0] * w[..., 1] - o[..., 1] * w[..., 0]) / turn, (o[..., 0] * u[..., 1] - o[..., 1] * u[..., 0]) / turn
                hit = np.argwhere((x >= 0) & (x < 1) & (y >= 0) & (y < 1))
                if len(hit) == 1:
                    at = p[hit[0][0]] + x[tuple(hit[0])] * u[hit[0][0], 0]
                    if min(np.linalg.norm(e - at) for e in (p[0], p[-1], q[0], q[-1])) > clear * sizes[v][0]:
                        found.setdefault((n, m), {})[v] = at
    return [(n, m, at) for (n, m), at in found.items() if len(at) > 1]


def softness(r):
    """The edge of a pressed step is where it is. A soft bend shows wherever the light happens to break on it, and that is another place in every photo"""
    return float(np.clip(r.get("radius_mm", 0) / 12.0, 1.0, 5.0)) if r.get("kind", "crease") == "crease" else 1.0


def read_first(reads, cams, sizes, T, was, tips, spine, soft=1.0):
    """A line by itself, before anybody knows where its corners are -> what every photo of it says, the leading one first, with where it thinks its ends are"""
    X, sure, _, lead = laid(reads, cams, sizes, T, was=was, tips=tips, spine=spine, soft=soft)
    lead["ends"] = {e: (X[e], float(sure[e])) for e in (0, -1)}
    return [lead, *lead["others"]]


def corners_first(ends, tips, seen, first, cams, sizes, amiss=None, lines=None):
    rested = {}
    rests_on(ends, tips, seen, sizes, photos=rested, lines=lines)
    own = [n for n, r in (lines or {}).items() if "beside" not in r and r.get("kind") != "part"]
    return places(ends, tips, first, cams, sizes, amiss, rested, crossed_lines(seen, first, sizes, own))


# ------------------------------------------------------------------------------------------------------------------------- lines into lines
@kept
def bent(X, rows, fade=170.0):
    """A line led through places: rows [(mm along it, shift)]. What lies farther off stays"""
    if not rows:
        return X
    s = edit.measure(X)
    for e in (0, -1):  # an end that is led back along its own line cuts the line there. Pushed back it would lie folded over itself
        way = [d for t, d in rows if abs(t - (0.0 if e == 0 else s[-1])) < 3]
        if way:
            goal = X[e] + np.mean(way, 0)
            t, gap = fill.where(X, goal)
            back = t if e == 0 else s[-1] - t
            if 4 < back < 0.5 * s[-1]:
                new = fill.place(X, t)
                keep = s > t + 1 if e == 0 else s < t - 1
                X = np.vstack([new[None], X[keep]] if e == 0 else [X[keep], new[None]])
                cut = t if e == 0 else 0.0
                end = s[-1] - back
                rows = [((0.0, goal - new) if e == 0 else (end, goal - new)) if abs(u - (0.0 if e == 0 else s[-1])) < 3 else (min(max(u - cut, 0.0), end), d) for u, d in rows]
                s = edit.measure(X)
    merged = {}
    for t, d in rows:
        k = next((u for u in merged if abs(u - t) < 3), t)
        merged.setdefault(k, []).append(d)
    t = np.array(sorted(merged))
    d = np.array([np.mean(merged[u], 0) for u in t])
    for e, x in ((0, 0.0), (-1, s[-1])):  # what ends on the middle of the car stays on it
        if abs(X[e, 1]) < 0.5 and 3 < abs(t[e] - x) < fade:
            t, d = (np.r_[x, t], np.vstack([d[:1] * [1, 0, 1], d])) if e == 0 else (np.r_[t, x], np.vstack([d, d[-1:] * [1, 0, 1]]))
    still = [x for a, b in zip(np.r_[-1e9, t], np.r_[t, 1e9]) for x in (a + fade, b - fade) if b - a > 2.2 * fade and 0 < x < s[-1]]
    t, d = np.r_[t, still], np.vstack([d, np.zeros((len(still), 3))])
    k = np.argsort(t)
    t, d = t[k], d[k]
    u = np.unique(np.r_[s, np.clip(t, 0, s[-1])])
    Y = fill.run_of(X, u)
    return Y + (PchipInterpolator(t, d)(np.clip(u, t[0], t[-1])) if len(t) > 1 else d[:1])


def meets(P, Q, X, Y, near, deep):
    """Places where two lines meet in a picture. P, Q: the lines in mm across the look, X, Y: in space -> [(mm along the first, mm along the second)]"""
    out = []
    a, b = P[:-1], np.diff(P, axis=0)
    c, e = Q[:-1], np.diff(Q, axis=0)
    sx, sy = edit.measure(X), edit.measure(Y)
    den = b[:, None, 0] * e[None, :, 1] - b[:, None, 1] * e[None, :, 0]
    w = c[None] - a[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (w[..., 0] * e[None, :, 1] - w[..., 1] * e[None, :, 0]) / den
        u = (w[..., 0] * b[:, None, 1] - w[..., 1] * b[:, None, 0]) / den
    for i, j in np.argwhere((t >= 0) & (t < 1) & (u >= 0) & (u < 1)):
        x, y = sx[i] + t[i, j] * (sx[i + 1] - sx[i]), sy[j] + u[i, j] * (sy[j + 1] - sy[j])
        turn = abs(den[i, j]) / (np.linalg.norm(b[i]) * np.linalg.norm(e[j]) + 1e-9)
        ends = min(x, sx[-1] - x, y, sy[-1] - y) < 1.6 * near
        # two lines that pass each other in the picture meet on the car only if they lie at one depth
        far = np.linalg.norm(fill.place(X, x) - fill.place(Y, y))
        if far < (deep if ends else 0.5 * deep) and (ends or turn > 0.2):
            out.append((x, y, 0.0, far))
    for e_, (A, B, U, V, su, sv) in enumerate(((P, Q, X, Y, sx, sy), (Q, P, Y, X, sy, sx))):  # an end that nearly reaches the other line
        for k in (0, -1):
            foot, gap, j = edit.near(B, A[k])
            if gap < (3.0 if abs(U[k][1]) < 1 else near):  # on the middle of the car lines end one above the other
                x, y = su[k], float(np.interp(j, np.arange(len(B)), sv))
                far = np.linalg.norm(U[k] - fill.place(V, y))
                if far < deep:
                    out.append((x, y, gap, far) if e_ == 0 else (y, x, gap, far))
    out.sort()
    kept = []
    for x, y, gap, far in out:
        if all(abs(x - p) > near or abs(y - q) > near for p, q, *_ in kept):
            kept.append((x, y, gap, far))
    return kept


def joined(C, new, told, cams, sizes, near=NEAR, deep=DEEP, on=None):
    """Old and new lines led into each other. C holds all of them. told: {new line: (how well its depth is known, its photo, its half)}. on: {(line, end): the line it was clicked on}. C is changed in place"""
    on = on or {}
    said = []
    who = [(m, f) for m in new for f in (0, -1)]
    tip = np.array([C[m][f] for m, f in who]).reshape(-1, 3)
    for n in new:  # ends of new lines that lie together in the picture are one corner. All of them go there at once
        for e in (0, -1):
            p = C[n][e].copy()
            eye, way = told[n][1]["eye"], C[n][e] - told[n][1]["eye"]
            way = way / np.linalg.norm(way)
            d = tip - p
            deep_, middle = d @ way, np.maximum(abs(p[1]), np.abs(tip[:, 1])) < 2  # there lines end one above the other
            mates = [who[i] for i in np.flatnonzero((np.abs(deep_) < deep) & (np.linalg.norm(d - deep_[:, None] * way, axis=1) < np.where(middle, 3.0, 0.75 * near))) if who[i] != (n, e)]
            if mates:
                mates.append((n, e))
                w = [1 / (told[m][0][f] ** 2 + 4) for m, f in mates]
                goal = np.average([C[m][f] for m, f in mates], axis=0, weights=w)
                if any(abs(C[m][f][1]) < 1 for m, f in mates):
                    goal[1] = 0
                for m, f in mates:
                    if np.linalg.norm(C[m][f] - goal) > 0.01:
                        C[m] = bent(C[m], [(0.0 if f == 0 else edit.measure(C[m])[-1], goal - C[m][f])], min(170.0, 0.8 * edit.measure(C[m])[-1]))
                        for g in (0, -1):
                            tip[who.index((m, g))] = C[m][g]
    for sweep in range(3):
        moves = {n: [] for n in C}
        trims = {}
        done = set()
        events = []
        for n in new:
            sure, base = told[n]
            X = C[n]
            eye = base["eye"]
            m = X.mean(0)
            way = (m - eye) / np.linalg.norm(m - eye)
            e = np.cross([0, 0, 1.0], way)
            e /= np.linalg.norm(e)
            f = np.cross(way, e)
            far = np.linalg.norm(m - eye)

            def seen(Z):  # mm across the look, at the depth of the line
                v = Z - eye
                return np.stack([v @ e, v @ f], 1) * (far / (v @ way))[:, None]

            P, mine, long = seen(X), (eye.tobytes(), X.tobytes()), edit.measure(X)[-1] + 300
            for o in C:
                if o == n or (o, n) in done or o.startswith(("F_",)):
                    continue
                Y = C[o]
                if np.maximum(np.maximum(Y.min(0) - m, m - Y.max(0)), 0).max() > long or np.linalg.norm(Y - m, axis=1).min() > long:
                    continue
                here = ask(("meets", *mine, Y.tobytes(), sweep == 0, near, deep), lambda: meets(P, seen(Y), X, Y, near if sweep == 0 else 5.0, deep))
                if o in told:
                    done.add((n, o))
                events += [(n, o, x, y, gap + 0.15 * far_, way) for x, y, gap, far_ in here]
        # an end rests on one line, the nearest. What only passes close behind it is another matter
        best = {}
        for i, (n, o, x, y, cost, _) in enumerate(events):
            for k, t in ((n, x), (o, y)):
                long = edit.measure(C[k])[-1]
                e = 0 if t < 1.6 * near else -1 if long - t < 1.6 * near else None
                if e is not None and cost < best.get((k, e), (1e9,))[0]:
                    best[k, e] = cost, i
        for i, (n, o, x, y, cost, way) in enumerate(events):
            X, Y = C[n], C[o]
            sure = told[n][0]
            lx, ly = edit.measure(X)[-1], edit.measure(Y)[-1]
            rests = [(k, 0 if t < 1.6 * near else -1) for k, t, l in ((n, x, lx), (o, y, ly)) if t < 1.6 * near or l - t < 1.6 * near]
            if any(on.get(r, other) != other for r, other in zip(rests, [o if r[0] == n else n for r in rests])):  # it was clicked on another one
                continue
            if rests and not any(best[r][1] == i or cost < best[r][0] + 3 for r in rests) and np.linalg.norm(fill.place(X, x) - fill.place(Y, y)) > near:
                continue
            p, q = fill.place(X, x), fill.place(Y, y)
            a = float(np.interp(x / lx, np.linspace(0, 1, len(sure)), sure))
            b = float(np.interp(y / ly, np.linspace(0, 1, len(told[o][0])), told[o][0])) if o in told else 3 * OLD if o.startswith("C_") else OLD
            # across the look the new line knows its place, along it both have a say
            d = q - p
            along = (d @ way) * way
            side = d - along
            wa, wb = 1 / (a * a + 4), 1 / (b * b + 4)
            share = 0.5 if o in told else 0.0
            goal = q if o.startswith(RING) else p + side * share + along * wb / (wa + wb)
            if o in told and len(rests) == 1 and not o.startswith(RING):  # what ends on the side of a line comes to it, and the line runs on as if nothing had happened
                goal = q if rests[0][0] == n else p
            if abs(p[1]) < 1 and abs(q[1]) < 25 or abs(q[1]) < 1 and abs(p[1]) < 25:
                goal[1] = 0
            moves[n].append((x, goal - p)), moves[o].append((y, goal - q))
            for k, t, l in ((n, x, lx), (o, y, ly)):  # what sticks out by a little is cut off
                if any(abs(C[k][z][1]) < 1 and (t if z == 0 else l - t) < 1.6 * near for z in (0, -1)):
                    continue  # on the middle of the car it goes over into its other half
                if sweep == 0 and 0 < t < 1.6 * near:
                    trims.setdefault(k, {})[0] = max(t, trims.get(k, {}).get(0, 0))
                if sweep == 0 and 0 < l - t < 1.6 * near:
                    trims.setdefault(k, {})[-1] = min(t, trims.get(k, {}).get(-1, 1e9))
            if sweep == 0:
                said.append((n, o, round(float(np.linalg.norm(d)), 1)))
        for n, rows in moves.items():
            X = bent(C[n], rows, 170.0 if n in told else max(170.0, 0.6 * edit.measure(C[n])[-1]))  # a line nobody drew is wrong all along where its end is wrong
            if n in trims and sweep == 0:
                l0, l1 = edit.measure(C[n])[-1], edit.measure(X)[-1]
                held = [t for t, _ in rows]  # an end that is itself where two lines meet is no stub
                a = 0 if min(held) < 3 else trims[n].get(0, 0) * l1 / l0
                b = l1 if max(held) > l0 - 3 else trims[n].get(-1, l0) * l1 / l0
                if b - a > 12:
                    s = edit.measure(X)
                    X = np.array([fill.place(X, u) for u in np.unique(np.r_[a, s[(s > a) & (s < b)], b])])
            C[n] = X
    return said


def corners_of(C, tie=fill.TIE):
    """Where lines meet now: [(line, its end or None, line, its end or None, place)]"""
    out = []
    ends = [(n, e) for n in C for e in (0, -1)]
    tips = np.array([C[n][e] for n, e in ends]).reshape(-1, 3)
    gap = np.stack([edit.nears(C[m], tips)[1] for m in C], 1) if C else np.zeros((0, 0))
    names = list(C)
    for i, (n, e) in enumerate(ends):
        p = tips[i]
        for j in np.flatnonzero(gap[i] < tie):
            m = names[j]
            if m == n:
                continue
            f = next((k for k in (0, -1) if np.linalg.norm(C[m][k] - p) < 1.5 * tie), None)
            if f is None or (n, e) < (m, f):
                out.append((n, e, m, f, p.copy()))
    for a, s, b, t in fill.crossings(C, tie):
        p = fill.place(C[a], s)
        if all(np.linalg.norm(p - q) > 2 * tie for x, _, y, _, q in out if {x, y} == {a, b}):
            out.append((a, None, b, None, p))
    return out


def kept_together(C, corners, rounds=9, told=None):
    """What met before still meets, though one of the two has moved"""
    for _ in range(rounds):
        moves, worst = {n: [] for n in C}, 0.0
        for i, (a, e, b, f, p) in enumerate(corners):
            if a not in C or b not in C:
                continue
            qa = C[a][e] if e is not None else edit.near(C[a], p)[0]
            qb = C[b][f] if f is not None else edit.near(C[b], qa)[0]
            if e is not None and f is None:
                goal = qa.copy() if told and a in told and b.startswith("C_") else qb  # an end goes to the line it rests on. But the middle of the draft goes to what was drawn
            elif f is not None and e is None:
                goal = qb.copy() if told and b in told and a.startswith("C_") else edit.near(C[a], qb)[0]
            elif told and (a in told) != (b in told):  # what was drawn stays, and the draft comes to it
                goal = (qa if a in told else qb).copy()
            else:
                goal = (qa + qb) / 2
            if abs(p[1]) < 1:
                goal[1] = 0
            worst = max(worst, np.linalg.norm(qa - qb))
            for n, q, k in ((a, qa, e), (b, qb, f)):
                if np.linalg.norm(goal - q) > 0.02:
                    t = (0.0 if k == 0 else edit.measure(C[n])[-1]) if k is not None else fill.where(C[n], q)[0]
                    moves[n].append((t, goal - q))
            corners[i] = (a, e, b, f, goal)
        for n, rows in moves.items():
            if rows:
                C[n] = bent(C[n], rows, 120.0 if told is None or n in told else max(120.0, 0.6 * edit.measure(C[n])[-1]))
        if worst < 0.5:
            break


def one_corner(C, corners, close=13.0, reach=20.0, on=None, told=None):
    """Ends that came to lie a finger apart are one corner"""
    ends = [(n, e) for n in C for e in (0, -1) if edit.measure(C[n])[-1] > 3 * close]
    P = np.array([C[n][e] for n, e in ends])
    group = list(range(len(ends)))

    def top(i):
        while group[i] != i:
            i = group[i]
        return i

    for i, j in cKDTree(P).query_pairs(close):
        if ends[i][0] != ends[j][0] and (max(abs(P[i, 1]), abs(P[j, 1])) > 2 or np.linalg.norm(P[i] - P[j]) < 4):  # on the middle of the car many lines end one above the other
            group[top(i)] = top(j)
    moved = False
    for g in {top(i) for i in range(len(ends))}:
        mine = [i for i in range(len(ends)) if top(i) == g]
        goal = P[mine].mean(0)
        if any(abs(P[i, 1]) < 1 for i in mine):
            goal[1] = 0
        if len(mine) > 1 and np.linalg.norm(P[mine] - goal, axis=1).max() > 0.05:
            moved = True
            for i in mine:
                n, e = ends[i]
                long = edit.measure(C[n])[-1]
                C[n] = bent(C[n], [(0.0 if e == 0 else long, goal - C[n][e])], min(120.0, 0.6 * long))
            corners += [(ends[mine[0]][0], ends[mine[0]][1], *ends[i], goal.copy()) for i in mine[1:]]
    for i, (n, e) in enumerate(ends):  # and one that stops a finger short of a line, or runs past it as near, ends on it
        p = C[n][e]
        mates = {ends[j][0] for j in range(len(ends)) if top(j) == top(i)}
        for m in C if abs(p[1]) >= 1 else ():
            if m in mates or np.maximum(C[m].min(0) - p, p - C[m].max(0)).max() > DEEP:
                continue
            if (on or {}).get((n, e), m) != m:  # it was clicked on another one
                continue
            q, gap, _ = edit.near(C[m], p)
            if m.startswith(RING) and len(mates) > 1:
                continue
            if 0.3 < gap < (DEEP if (n, e) in (on or {}) else reach) and min(np.linalg.norm(C[m][k] - q) for k in (0, -1)) > close:
                moved = True
                if len(mates) > 1:  # several end there, so the line comes to them
                    C[m] = bent(C[m], [(fill.where(C[m], q)[0], p - q)], 120.0)
                    corners.append((n, e, m, None, p.copy()))
                else:
                    C[n] = bent(C[n], [(0.0 if e == 0 else edit.measure(C[n])[-1], q - p)], min(120.0, 0.6 * edit.measure(C[n])[-1]))
                    corners.append((n, e, m, None, q.copy()))
                    break
    if moved:
        kept_together(C, corners, told=told)


def unhooked(C, told, most=80.0):
    """A line that ends on the side of another one and was pulled along it touches it a few cm too early and then runs on beside it. It ends where it first touches"""
    names = [m for m, Y in C.items() if len(Y) > 1]
    lo, hi = (np.array([f(C[m], axis=0) for m in names]) for f in (np.min, np.max))
    for n in told:
        for e in (0, -1):
            long = edit.measure(C[n])[-1]
            for i in np.flatnonzero((np.maximum(lo - C[n][e], C[n][e] - hi) < 60).all(1)):  # they change by less than that here
                m, Y = names[i], C[names[i]]
                if m == n or edit.near(Y, C[n][e])[1] > fill.TIE or min(np.linalg.norm(Y[k] - C[n][e]) for k in (0, -1)) < 3 * fill.TIE:
                    continue
                back = np.arange(8.0, min(most, 0.4 * long), 3.0)
                X = C[n] if e == 0 else C[n][::-1]
                touch = [b for b in back if edit.near(Y, fill.place(X, b))[1] < 0.6 * fill.TIE]
                if touch:
                    s, goal = edit.measure(X), edit.near(Y, fill.place(X, touch[-1]))[0]
                    X = np.vstack([goal, X[s > touch[-1] + 1.0]])
                    C[n] = X if e == 0 else X[::-1]
                    break


def closed_up(C, T, around=200.0, narrow=12.0):
    """Three lines that cross each other in three places a finger apart meant one place. The little cell between them is closed"""
    P = np.vstack([fill.even(X, 12.0)[0] for X in C.values()] + [T.mean(1)])
    P = np.vstack([P, P * [1, -1, 1]])
    for _ in range(12):
        G = fill.Graph(C, {})
        ways = dict(zip(G.at, fit.skin_ways(P, np.array(list(G.at.values())))))
        found = None
        for ring in G.cells(ways)[0]:
            X = G.outline(ring)
            if edit.measure(np.vstack([X, X[:1]]))[-1] < around and fill.heart(X)[1] < narrow:
                found = {G.start(h) for h in ring}
                break
        if not found:
            return
        goal = np.mean([G.at[k] for k in found], 0)
        if any(abs(G.at[k][1]) < 1 for k in found):
            goal[1] = 0
        for n in list(C):
            on = [t for t, k in G.stops[n] if k in found]
            if not on:
                continue
            X, long = C[n], edit.measure(C[n])[-1]
            a, b = min(on), max(on)
            if a < 1 and long - b < 1:  # all of it lay in there
                C.pop(n)
                continue
            s = edit.measure(X)
            parts = []
            if a >= 1:
                Y = np.array([fill.place(X, u) for u in np.r_[s[s < a - 0.5], a]])
                parts.append(bent(Y, [(edit.measure(Y)[-1], goal - Y[-1])], min(120.0, 0.7 * a)))
            if long - b >= 1:
                Y = np.array([fill.place(X, u) for u in np.r_[b, s[s > b + 0.5]]])
                Y = bent(Y, [(0.0, goal - Y[0])], min(120.0, 0.7 * (long - b)))
                parts.append(Y[1:] if parts else Y)
            C[n] = fill.apart(np.vstack(parts), [goal])


def carried(nodes, old, C):
    """The named places where their lines are now. A place whose lines are gone goes with them"""
    out = {}
    for k, p in nodes.items():
        mine = [n for n in old if edit.near(old[n], p)[1] < fill.TIE]
        left = [n for n in mine if n in C]
        if not left or len(left) < 2 <= len(mine):
            continue
        q = p
        for _ in range(40):
            q = np.mean([edit.near(C[n], q)[0] for n in left], 0)
        if max(edit.near(C[n], q)[1] for n in left) < fill.TIE:
            out[k] = q
    return out


def reattach(C, gone, new, most=260.0):
    """Old lines that ended on one that is no more run on to the next line, or are cut where a new one crosses them"""
    hung = []
    fine = {n: fill.even(X, 5.0)[0] for n, X in C.items()}
    for n in list(C):
        if n.startswith(("F_", "C_", *RING)) or n in new:
            continue
        for e in (0, -1):
            p = C[n][e]
            tip = next(((g, k) for g, G in gone.items() if g in new for k in (0, -1) if np.linalg.norm(G[k] - p) < 1.5 * fill.TIE), None)
            if tip is not None:  # it met the end of a line that is drawn anew now, so it meets the end of the new one
                goal = min((C[tip[0]][k] for k in (0, -1)), key=lambda q: np.linalg.norm(q - p))
                if np.linalg.norm(goal - p) < 1.5 * most:
                    long = edit.measure(C[n])[-1]
                    C[n] = bent(C[n], [(0.0 if e == 0 else long, goal - p)], min(max(3 * np.linalg.norm(goal - p), 200.0), 0.9 * long))
                    continue
            side = next((g for g, G in gone.items() if g in new and edit.near(G, p)[1] < fill.TIE * 1.5), None)
            if side is not None:  # it ended on the side of a line that is drawn anew, alone or with others, as two door gaps do at the belt. All of them go there
                goal, gap, _ = edit.near(C[side], p)
                if 0.5 < gap < 0.6 * most:
                    long = edit.measure(C[n])[-1]
                    C[n] = bent(C[n], [(0.0 if e == 0 else long, goal - p)], min(max(3 * gap, 200.0), 0.9 * long))
                    continue
            if not any(edit.near(G, p)[1] < fill.TIE * 1.5 for G in gone.values()) or any(edit.near(X, p)[1] < fill.TIE * 1.5 for m, X in C.items() if m != n):
                continue
            Y = C[n] if e == -1 else C[n][::-1]
            s = edit.measure(Y)
            way = Y[-1] - fill.place(Y, max(0, s[-1] - 60))
            way /= np.linalg.norm(way) + 1e-9
            best = None
            for m, Q in fine.items():
                if m == n:
                    continue
                v = Q - Y[-1]
                d = np.linalg.norm(v, axis=1)
                ok = np.flatnonzero((d < most) & (v @ way > 0.88 * d))
                if len(ok):
                    i = ok[d[ok].argmin()]
                    if best is None or d[i] < best[0]:
                        best = d[i], Q[i]
            if best is not None and best[0] > 1:
                Y = np.vstack([Y, fill.even(np.array([Y[-1], best[1]]), 12.0)[0][1:]])
                C[n] = Y if e == -1 else Y[::-1]
            elif best is None:
                hung.append((n, np.round(p).astype(int).tolist()))
    return hung


# ------------------------------------------------------------------------------------------------------------------------------------- run
def anchors(C, known, home, step=70.0):
    """Places along the lines of a draft, and how well each is known, mm"""
    known = read(home.parent / known) if isinstance(known, str) else known or {}
    at, sure = [], []
    for n, X in C.items():
        if n.startswith(("F_", "C_")):
            continue
        s = edit.measure(X)[-1]
        rows = np.array(known.get(n) or [[0, OLD**2, OLD**2, OLD**2, 0, 0, 0]], float)
        for u in np.linspace(0, 1, max(2, int(s / step))):
            c = [np.interp(u, rows[:, 0], x) for x in rows[:, 1:].T]
            at.append(fill.place(X, u * s))
            sure.append(1.5 * np.sqrt(np.linalg.eigvalsh([[c[0], c[3], c[4]], [c[3], c[1], c[5]], [c[4], c[5], c[2]]])[-1]))
    return np.array(at), np.array(sure)


def along(X, Y, most=3):
    """A line of the draft goes along with the metal around it as a whole. X: as it was, Y: as the metal took it. A window edge that got a dip where a roof rail stood before the sky would keep it for good"""
    s = edit.measure(X)
    V = np.vander(2 * s / max(s[-1], 1e-9) - 1, 1 + min(most, 1 + int(s[-1] / 400)), increasing=True)
    w = np.sqrt(np.gradient(s) + 1e-6)[:, None]
    Z = X + V @ np.linalg.lstsq(V * w, (Y - X) * w, rcond=None)[0]
    Z[np.abs(X[:, 1]) < 1e-6, 1] = 0
    return Z


def seen_beside(name, r, lines, shown, cams, sizes, grey, T, old):
    """A line no photo shows, said in mm beside one that they do show -> the same as if it had been clicked in two photos"""
    of = r["beside"]
    check(of in lines and "beside" not in lines[of], f"{name}: beside names a line that is clicked in a photo")
    check(np.ndim(r.get("mm", 0)) in (1, 2) and np.shape(r["mm"])[-1] == 3, f"{name}: mm is [dx, dy, dz], or a list of them from the start of {of} to its end")
    if of not in shown:
        b = lines[of]
        reads = [(k.split()[0], {"left": -1.0, "right": 1.0}.get(k.partition(" ")[2].strip()), reading(uv, grey[k.split()[0]], b.get("kind", "crease"), 0.0035 * sizes[k.split()[0]][0])) for k, uv in b.items() if k.split()[0] in cams]
        X, _, _, lead = laid(reads, cams, sizes, T, was=old.get(of), spine=() if lines[of].get("kind") == "part" else [X for n, X in old.items() if n.startswith("C_")])
        shown[of] = X, lead["photo"], float(lead["flip"][1])
    X, first, there = shown[of]
    way, u = np.atleast_2d(np.asarray(r["mm"], float)), edit.measure(X)
    Y = X + np.stack([np.interp(u / u[-1], np.linspace(0, 1, len(way)), c) for c in way.T], 1)
    Y[np.abs(X[:, 1]) < 1e-6, 1] = 0
    old[name] = Y
    P, mid, seen = fill.even(Y, max(20.0, edit.measure(Y)[-1] / 12))[0], Y[len(Y) // 2], {}
    for v, cam in cams.items():
        half = there if v == first else 1.0 if cam[4] >= 0 else -1.0
        uv = fit.shoot(cam, P * [1, half, 1], sizes[v])
        d = mid * [1, half, 1] - cam[3:6] * 1000
        if ((uv > 0) & (uv < sizes[v])).all():
            seen[v] = half, uv, d / np.linalg.norm(d) * [1, half, 1], np.linalg.norm(np.diff(uv, axis=0), axis=1).sum() / sizes[v][0]
    check(first in seen or len(seen) > 1, f"{name}: no two photos look at this place")
    first = first if first in seen else next(iter(seen))
    other = max((v for v in seen if v != first), key=lambda v: np.linalg.norm(np.cross(seen[v][2], seen[first][2])) * seen[v][3], default=None)
    return {**{k: x for k, x in r.items() if k in SAYS}, **{f"{v} {'right' if seen[v][0] > 0 else 'left'}": seen[v][1].round(2).tolist() for v in (first, other) if v}}


def touching(rows, metal, most=45.0):
    """The outline as something the sheets can be held to: which panel shows itself against the background there, and along which look. Where on that look the finished sheet touches it is up to the sheet"""
    names = [p for p, X in metal.items() if len(X) and "*" not in p]
    X = np.vstack([np.asarray(metal[p], float) for p in names])
    who = np.repeat(names, [len(metal[p]) for p in names])
    out = []
    for r in rows:
        d, i = cKDTree(X).query(r["to"])
        if d < most:
            out.append(dict(panel=str(who[i]), look=np.round(r["look"], 5).tolist(), at=np.round(r["to"], 2).tolist(), out=np.round(r["out"], 5).tolist(), mm=0.0, sure=round(float(np.hypot(1.3 * r["per_px"], 2.5)), 2), round=True, agreed=True, photo=r["photo"]))
    return out


def drawn(r, reads, cams, sizes, T, was, tips, pins, spine):
    """One line as its clicks say it, before it meets any other -> points, how well each depth is known, px between its photos, the photo that leads"""
    X, sure, miss, lead = laid(reads, cams, sizes, T, was=was, tips=tips, pins=pins, spine=spine, calm="beside" not in r, soft=softness(r))  # what is said in mm beside a line has the form that was said
    X[np.abs(X[:, 1]) < 2, 1] = 0
    for e in (0, -1):  # a line that comes within a hand of the middle of the car and heads for it ends there
        way = X[e] - fill.place(X, 40.0 if e == 0 else max(0.0, edit.measure(X)[-1] - 40.0))
        if 0 < abs(X[e, 1]) < 60 and -way[1] * np.sign(X[e, 1]) > 0.7 * np.linalg.norm(way):
            tip = X[e] + way * abs(X[e, 1] / way[1])
            tip[1] = 0
            X = np.vstack([[tip], X] if e == 0 else [X, [tip]])
    if _bends(np.asarray(lead["q"], float)[:: max(1, len(lead["q"]) // 12)]).max(initial=0) < 25:
        X = law.taut(X, 2.0)
    for e in (0, -1):
        if abs(X[e, 1]) < 9:  # as good as in the middle
            X[e, 1] = 0
    return X, sure, miss, lead


def ends_of(lines, cams):
    """Where every line begins and ends in every photo, and which way it goes from there: {photo: [(line, 0 or -1, pixel, way)]}"""
    ends = {}
    for name, r in lines.items():
        for k, uv in r.items():
            if k.split()[0] in cams and np.ndim(uv) == 2:
                ends.setdefault(k.split()[0], []).extend((name, e, np.array(uv[e], float), np.array(uv[1 if e == 0 else -2], float) - uv[e]) for e in (0, -1))
    return ends


def tips_of(lines, ends, sizes):
    """Ends that lie on the end of another line, and by how many degrees the two bend there"""
    tips = {n: {} for n in lines}
    for v, rows_ in ends.items():
        for n, e, p, a in rows_:
            for m, _, q, b in rows_:
                if m != n and np.linalg.norm(p - q) < 0.004 * sizes[v][0]:
                    one_way = a @ b > 0.9 * np.linalg.norm(a) * np.linalg.norm(b)
                    if one_way and np.linalg.norm(p - q) > 0.0012 * sizes[v][0]:  # two lines side by side that leave the picture together
                        continue
                    bend = 180 - np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9), -1, 1)))
                    tips[n][v, e] = max(bend, tips[n].get((v, e), 0))
    return tips


def reads_of(name, r, lines_reach, grey, sizes):
    """The clicks of one line in all its photos, drawn to the edges they lie on"""
    kind, reads = r.get("kind", "crease"), []
    for k, uv in r.items():
        photo, _, half = k.partition(" ")
        if photo not in sizes:
            check(k in SAYS, f"{name}: {k} is no photo and nothing draw knows")
            continue
        check(np.ndim(uv) == 2 and np.shape(uv)[1] == 2 and len(uv) > 1, f"{name} {k}: [[x, y], ..] in pixels")
        reach = 0 if "beside" in r else float(0.0035 * sizes[photo][0] if lines_reach is None else lines_reach)
        reads.append((photo, {"left": -1.0, "right": 1.0}.get(half.strip()), reading(uv, grey[photo], kind, reach)))
    check(reads, f"{name}: no photo shows it")
    return reads


def led_together(C, old, told, drop, ends, tips, seen, cams, sizes, T, folds, lines=None):
    """What was drawn, each line by itself, and what is left of the draft become one drawing: whatever meets, meets in one place. C is changed in place"""
    gone = {n: X for n, X in old.items() if n in told or any(fnmatchcase(n, k) for k in drop)}
    for n in gone:
        if n not in told:
            C.pop(n)
    corners = corners_of({n: X for n, X in C.items() if n not in told})
    hung = reattach(C, gone, told)
    on = {k: m for k, m in rests_on(ends, tips, seen, sizes, lines=lines).items() if k[0] in told and m in told}
    met = joined(C, list(told), told, cams, sizes, on=on)
    corners += [c for c in corners_of(C) if c[0] in told or c[2] in told]
    kept_together(C, corners, told=told)
    one_corner(C, corners, on=on, told=told)
    unhooked(C, told)
    closed_up(C, T)
    return hung, met, tongues(C, told, folds, T)


def run(src, dst, keep=None):
    """keep: a dict that takes what is known in the end, for desk.py"""
    src, dst = Path(src), Path(dst)
    spec = read(src)
    known = {"plan", "cameras", "images", "lines", "drop", "inside", "look", "open", "body", "snap_px", "keep", "outline"}
    check({"plan", "cameras", "lines"} <= set(spec) <= known, "draw.json holds plan, cameras, lines and if wanted " + ", ".join(sorted(known - {"plan", "cameras", "lines"})))
    check(isinstance(spec["lines"], dict) and spec["lines"], "lines is empty. references/draw.md has the list to go through")
    base = src.parent
    home = (base / spec["plan"]).resolve(strict=True)
    plan = read(home)
    old = {n: np.array(X, float) for n, X in read(home.parent / plan["lines"]).items() if len(X) > 1}
    nodes = {k: np.array(p, float) for k, p in plan.get("nodes", {}).items() if not isinstance(p, str)}
    surface = plan.get("surface") if isinstance(plan.get("surface"), dict) else {}
    metal = surface.get("metal") or {}
    metal = read(home.parent / metal) if isinstance(metal, str) else metal
    world = read((base / spec["cameras"]).resolve(strict=True))["cameras"]
    files = spec.get("images", spec["cameras"])
    at = (base / files).resolve(strict=True) if isinstance(files, str) else src
    files = read(at)["images"] if isinstance(files, str) else files
    cams, sizes, grey, colour, issues = {}, {}, {}, {}, []
    marks = spec.get("outline") or {}
    for text in {k.split()[0] for r in spec["lines"].values() for k in r if isinstance(r[k], list) and k not in SAYS} | set(marks):
        check(text in world and text in files, f"No camera or no picture for {text}")
        im = cv2.imread(str((at.parent / files[text]).resolve(strict=True)))
        check(im is not None, f"{text}: no picture")
        cams[text], sizes[text] = fit.from_world(world[text]), (im.shape[1], im.shape[0])
        colour[text], grey[text] = im, cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    if spec.get("body"):
        with np.load((base / spec["body"]).resolve(strict=True) / "handed.npz") as z:
            P, Q = z["points"].astype(float), z["quads"]
        T = P[np.vstack([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])]
        T = T[T[:, :, 1].mean(1) > -1]
    else:
        T = skin_of(plan, old, nodes, metal)
    check(len(T) > 50, "The plan has no skin yet")
    short = []
    if marks:  # nothing says as much about the form of a car as where it ends against the sky. What is drawn afterwards lands on a car of the right outline
        held, sure = anchors(old, surface.get("certain"), home)
        now, first, places_ = held.copy(), {n: X.copy() for n, X in old.items()}, nodes
        for _ in range(6):
            rows = outline.touched(T, marks, cams, sizes)
            check(rows, "No piece of the outline lies near the car. outline holds {photo: [[[x, y], ..], ..]}")
            move = outline.pulled(rows, held, now, sure)
            short.append(rows)
            now = move(now)
            T, old, nodes = move(T), {n: move(X) for n, X in old.items()}, {k: move(p[None])[0] for k, p in nodes.items()}
            metal = {k: move(np.asarray(X, float)) if len(X) else X for k, X in metal.items()}
        short.append(outline.touched(T, marks, cams, sizes))
        ties = corners_of(first)
        old = {n: along(first[n], X) for n, X in old.items()}
        kept_together(old, ties)
        nodes = carried(places_, first, old)
    lines, shown = {}, {}
    for name, r in spec["lines"].items():
        if "beside" in r:
            lines[name] = seen_beside(name, r, spec["lines"], shown, cams, sizes, grey, T, old)
        else:
            lines[name] = r
    spec = {**spec, "lines": lines}
    C, told, rows = dict(old), {}, []
    ends = ends_of(spec["lines"], cams)
    tips = tips_of(spec["lines"], ends, sizes)
    folds, gaps, cuts = dict(plan.get("folds") or {}), dict(plan.get("gaps") or {}), list(surface.get("cuts") or [])
    seen, first = {}, {}
    for name, r in spec["lines"].items():
        kind = r.get("kind", "crease")
        check(kind in KINDS, f"{name}: kind is " + ", ".join(KINDS))
        check(name.replace("_", "").isalnum() and not name.startswith(("F_", "C_")), f"{name}: letters, numbers and _")
        seen[name] = reads_of(name, r, spec.get("snap_px"), grey, sizes)
        for k, uv in r.items():
            if "beside" not in r and k.split()[0] in cams:
                way = np.diff(np.asarray(uv, float), axis=0)
                long = np.linalg.norm(way, axis=1) + 1e-9
                bend = np.degrees(np.arccos(np.clip((way[1:] * way[:-1]).sum(1) / long[1:] / long[:-1], -1, 1))) * (np.minimum(long[1:], long[:-1]) > 0.0075 * sizes[k.split()[0]][0])
                if len(bend) and bend.max() > 50:
                    i = int(bend.argmax())
                    flag(issues, "CORNER_IN_LINE", name, f"It turns by {bend[i]:.0f} degrees at {uv[i + 1]} in {k}. A line goes from corner to corner: make two of it that both end on this pixel. Around a corner in the middle of a line no net of squares can be laid", "REVIEW")
                    break
    spine = [X for n, X in old.items() if n.startswith("C_")]
    own = lambda r: () if r.get("kind") == "part" or "beside" in r else spine  # a spoiler does not end on the middle of the body, and what lies so many mm beside a line lies there
    for name, r in spec["lines"].items():
        kind, reads = r.get("kind", "crease"), seen[name]
        seen[name] = reads
        first[name] = read_first(reads, cams, sizes, T, old.get(name), tips[name], own(r), softness(r))
    amiss = []
    pins = corners_first(ends, tips, seen, first, cams, sizes, amiss, spec["lines"])
    for who, at, mm in amiss:
        flag(issues, "CORNERS_DISAGREE", " and ".join(who), f"The looks through this corner pass each other by {mm} mm: " + ", ".join(f"{v} {p}" for v, p in at.items()) + ". One of the clicks lies on another corner. Enlarge both photos and click it again", "REVIEW", mm=mm)
    bolted, raw = {}, {}
    for name, r in spec["lines"].items():
        kind, reads = r.get("kind", "crease"), seen[name]
        X, sure, miss, lead = drawn(r, reads, cams, sizes, T, old.get(name), tips[name], pins[name], own(r))
        raw[name] = X.copy()
        if len(reads) > 1 and miss is not None and miss > 5 * CLICK * sizes[lead["photo"]][0] / 1600:
            flag(issues, "PHOTOS_DISAGREE", name, f"The photos do not show the same line: {miss:.0f} px apart. One reading follows another edge, or lies on the other half of the car", "REVIEW", px=round(miss, 1))
        if kind == "part":
            bolted[name] = X
        else:
            C[name], told[name] = X, (sure, lead)
        rows.append(dict(line=name, photos=[k for k, *_ in reads], led_by=lead["photo"], long_mm=round(float(edit.measure(X)[-1])), depth_mm=round(float(np.median(sure)), 1), apart_px=None if miss is None else round(miss, 1)))
        if kind == "part":
            continue
        for table in (folds, gaps):
            table.pop(name, None)
        if kind == "crease" or "turn_deg" in r:  # a joint may lie in a crease, as beside a bonnet that stands above its fender
            folds[name] = {k: r[k] for k in ("radius_mm", "turn_deg", "fade_mm") if k in r} or {"radius_mm": 8}
        else:
            cuts.append(name)
        if kind == "gap":
            gaps[name] = r.get("gap_mm", 4)
    for (n, e), m in rests_on(ends, tips, seen, sizes, lines=spec["lines"]).items():  # in the picture it ends on that line. In space each of the two was placed by its own photos, and both cannot be right when they pass each other
        if n in told and m in told and min(len(seen[n]), len(seen[m])) > 1 and abs(raw[n][e][1]) > 5:
            gap, sure = edit.near(raw[m], raw[n][e])[1], sum(float(np.median(told[k][0])) for k in (n, m))
            if gap > max(45.0, 3 * sure):
                flag(issues, "PASSES_BEHIND", f"{n} and {m}", f"{n} was clicked on {m}, and in space the two pass each other by {gap:.0f} mm. In one photo a click of one of them was guessed or lies on something else. Look at {', '.join(k for k, *_ in seen[n])} enlarged, and click only what can be seen there", "REVIEW", mm=round(gap))
    single = dict(C)
    hung, met, runs = led_together(C, old, told, spec.get("drop", ()), ends, tips, seen, cams, sizes, T, folds, spec["lines"])
    glued = dict(C)
    for n, p in hung:
        flag(issues, "END_HANGS", n, "It ended on a line that was dropped, and nothing lies ahead of it now. Drop it too, or draw what it ends on", "REVIEW", at_mm=p)
    nodes = carried(nodes, old, C)
    for n in [n for n in C if n.startswith("F_")]:  # a helper that leads nowhere any more is no help
        if any(min(edit.near(X, C[n][e])[1] for m, X in C.items() if m != n) > 2 * fill.TIE for e in (0, -1)):
            C.pop(n)
    alone = {n for n in told if all(min(edit.near(X, C[n][e])[1] for m, X in C.items() if m != n) > fill.TIE for e in (0, -1)) and np.linalg.norm(C[n][0] - C[n][-1]) > 5}
    work = dict(plan, folds={k: v for k, v in folds.items() if k in C or "*" in k}, gaps={k: v for k, v in gaps.items() if k in C or "*" in k})
    body = np.vstack([fill.even(X, 12.0)[0] for X in C.values()] + [T.mean(1)])
    skin = {k: np.asarray(X, float) for k, X in metal.items()}
    inside = {**{k: v for k, v in (plan.get("inside") or {}).items()}, **(spec.get("inside") or {})}
    out, C, more, helpers = fill.filled(work, C, nodes, old_C=old, body=body, open_=spec.get("open", ()), inside_=inside, look=spec.get("look"), keep=spec.get("keep", True))
    issues += more
    for name, r in list((out.get("frames") or {}).items()):  # a frame runs from corner to corner of its opening
        lost = [side for side in r["around"] if any(k.strip() not in out["nodes"] for k in side.split(":")[1].split(">"))]
        if lost:
            out["frames"] = {k: v for k, v in out["frames"].items() if k != name}
            flag(issues, "OPENING_IS_OPEN", name, "The lines around it no longer meet at " + " and ".join(s_.split(":")[0] for s_ in lost) + ". End them on the same pixel in every photo. A line that turns a corner there in any view is two lines", "REVIEW")
    back = {p: BEHIND for p in out["panels"] if (fill.material(out.get("look") or [], p) or [0, ""])[1] == "mesh" and not any(fnmatchcase(p, k) for k in out.get("proud") or {})}
    if back:  # a grille lies behind its frame on every car
        out["proud"] = {**(out.get("proud") or {}), **back}
    faded = dying(C, told, spec["lines"], out, {k: np.array(p) for k, p in out["nodes"].items()})
    dst.mkdir(parents=True, exist_ok=True)
    away = lambda f: os.path.relpath((home.parent / f).resolve(), dst.resolve()).replace(os.sep, "/")
    out["lines"] = "lines.json"
    if isinstance(out.get("cameras"), str):
        out["cameras"] = away(out["cameras"])
    out["surface"] = {k: v for k, v in surface.items() if k != "certain"} | {"cuts": cuts}
    if plan.get("rules", True):  # what was read in a photo is not made one width by a rule
        mine = plan["rules"] if isinstance(plan.get("rules"), dict) else {}
        out["rules"] = {**mine, "leave": sorted({*mine.get("leave", ()), *told})}
    known_ = surface.get("certain")
    known_ = read(home.parent / known_) if isinstance(known_, str) else known_ or {}
    out["surface"]["certain"] = "certain.json"
    out["surface"] |= {"read_deg": 1.0, "plain": 0.05, "take_turns": True}  # how far a crease turns is said by the one who drew it. The depths of two lines a hand apart say little about it
    panes = {n for p, sides in out["panels"].items() if (fill.material(out.get("look") or [], p) or [0, ""])[1] in ("glass", "privacy") for n in fill.lines_of(sides)}
    out["surface"]["joints"] = {n: ASIDE[n in panes] for n in told if n not in out["folds"]}
    out["surface"]["evidence"] = False  # clicks err all along a line at once. Sheets that work out their own stiffness from them take that for shape, and every door gets a dent
    write(dst / "certain.json", certain(C, told, cams, sizes, old, known_))
    if skin:
        out["surface"]["metal"] = "metal.json"
        at_ = {k: np.array(p) for k, p in out["nodes"].items()}
        one = pressed(out["panels"], at_, C, T, set(out["folds"]), out.get("look") or [])
        out["surface"]["sheets"] = {g[0]: g for g in one}
        calm = rest(skin, out["panels"], at_, C, T, one)
        write(dst / "metal.json", calm)
        if marks:
            out["surface"]["rim"] = touching(short[-1], calm)
    if bolted:
        write(dst / "part_lines.json", {n: X.round(3).tolist() for n, X in bolted.items()})
    write(dst / "lines.json", {n: X.round(3).tolist() for n, X in C.items()})
    write(dst / "live.json", out)
    fill.picture(C, {k: np.array(p) for k, p in out["nodes"].items()}, out["panels"], helpers, dst / "cells.jpg")
    for v in cams:
        cv2.imwrite(str(dst / f"{v}.jpg"), overlay(colour[v], C, told, cams[v], sizes[v], T, [(n, uv) for n, r in spec["lines"].items() for k, uv in r.items() if k.split()[0] == v and isinstance(uv, list)]))
    before, now = set(plan["panels"]), set(out["panels"])
    if marks:
        mm = lambda some: round(float(np.median([abs(x["mm"]) for x in some])), 1)
        brief_ = {v: [mm([x for x in short[0] if x["photo"] == v]), mm([x for x in short[-1] if x["photo"] == v])] for v in marks if any(x["photo"] == v for x in short[0]) and any(x["photo"] == v for x in short[-1])}
    brief = dict(**({"outline_mm": brief_} if marks else {}), drawn=len(told), lines=len(C), panels=len(now), new=sorted(now - before), helpers=len(helpers), one_photo_only=[r["line"] for r in rows if len(r["photos"]) == 1], ends_free=sorted(alone), fades=faded, look_at=["cells.jpg", *(f"{v}.jpg" for v in sorted(cams))], next="car.py live live.json body")
    rep = dict(status=result(issues), scope="Lines from photos on the skin of the car, and the panels between them", brief=brief, lines=rows, met=[list(m) for m in met], issues=issues)
    write(dst / "report.json", rep)
    if keep is not None:
        keep.update(spec=spec, cams=cams, sizes=sizes, grey=grey, colour=colour, T=T, old=old, tips=tips, seen=seen, first=first, pins=pins, raw=raw, told=told, C=C, single=single, glued=glued, ends=ends, folds=folds, spine=spine, plan=out, skin=skin, one=one if skin else [], shown=shown)
    return rep


def tongues(C, told, folds, T, most=900.0):
    """Two creases that run together to a point amid a panel, like the hollow along the foot of many doors. Above and below it the metal faces two ways, and a single stiff sheet around the point can do neither.
    So the point is led on to the next line by a helper that parts the sheets and turns nothing -> names of the helpers, put into C"""
    out = []
    drawn = [n for n in told if n in folds]
    metal = cKDTree(T.mean(1))
    fine = {n: fill.even(X, 5.0)[0] for n, X in C.items() if not n.startswith("F_")}
    for i, n in enumerate(drawn):
        for m in drawn[i + 1 :]:
            for e in (0, -1):
                p = C[n][e]
                f = next((k for k in (0, -1) if np.linalg.norm(C[m][k] - p) < fill.TIE), None)
                if f is None or abs(p[1]) < 1 or any(edit.near(X, p)[1] < 2 * fill.TIE for k, X in C.items() if k not in (n, m)):
                    continue
                ways = []
                for k, g in ((n, e), (m, f)):
                    Y = C[k] if g == -1 else C[k][::-1]
                    w = Y[-1] - fill.place(Y, max(0.0, edit.measure(Y)[-1] - 120))
                    ways.append(w / (np.linalg.norm(w) + 1e-9))
                turn = [np.mean(np.atleast_1d(folds[k].get("turn_deg", 0))) for k in (n, m)]
                if ways[0] @ ways[1] < 0.75 or abs(sum(turn)) < 5 or np.sign(turn[0]) == np.sign(turn[1]):  # two ridges with a trough between them leave the metal above and below in one plane
                    continue
                way = ways[0] + ways[1]
                t = T[metal.query(p, k=6)[1]]
                up = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
                up = (up * np.sign(up @ up[0])[:, None]).sum(0)
                up /= np.linalg.norm(up)
                way = way - (way @ up) * up
                way /= np.linalg.norm(way)
                best = None
                for k, Q in fine.items():
                    if k in (n, m):
                        continue
                    v = Q - p
                    d = np.linalg.norm(v, axis=1)
                    ok = np.flatnonzero((d < most) & (d > 12) & (v @ way > 0.93 * np.linalg.norm(v - np.outer(v @ up, up), axis=1)) & (np.abs(v @ up) < 0.8 * d))  # seen square on to the metal
                    if len(ok) and (best is None or d[ok].min() < best[0]):
                        j = ok[d[ok].argmin()]
                        best = d[j], Q[j]
                if best is None:
                    continue
                X = fill.even(np.array([p, best[1]]), 20.0)[0]
                lie = (T[metal.query(X[1:-1], k=6)[1]].mean(2)).mean(1) if len(X) > 2 else X[:0]  # along the metal, not through it
                if len(lie):
                    off = (lie - X[1:-1]) @ up
                    X[1:-1] += np.outer(gaussian_filter1d(off - np.linspace(off[0], off[-1], len(off)), 3, mode="nearest"), up)
                name = f"F_run_{n}{'' if e == 0 else '_1'}"
                C[name] = X
                out.append(name)
    return out


def dying(C, told, spec, plan, nodes):
    """A crease does not stop dead. Where it ends amid metal of one kind, in the open or at a gap, and no crease goes on from there, it dies away over the last stretch, unless somebody has said otherwise.
    If not, the sheet would have to turn in one place and be flat a hand further on, and that is a dent -> {line: [mm at its start, mm at its end]}, written into plan"""
    folds, out = plan["folds"], {}
    shapes = [n for n in C if any(fnmatchcase(n, f) for f in folds)]
    made = {p: (fill.material(plan.get("look") or [], p) or [0, "paint"])[1] for p in plan["panels"]}
    ring = {p: fill.outline_of(s, C, nodes) for p, s in plan["panels"].items()}
    for n in told:
        if n not in folds or "fade_mm" in spec[n]:
            continue
        long, fade = edit.measure(C[n])[-1], [0, 0]
        for k, e in enumerate((0, -1)):
            p = C[n][e]
            around = {made[q] for q, X in ring.items() if edit.near(X, p)[1] < 60}  # a hand short of a lamp it runs into the lamp
            if abs(p[1]) > 1 and len(around) == 1 and not any(edit.near(C[m], p)[1] < 2 * fill.TIE for m in shapes if m != n):
                fade[k] = round(min(FADE, 0.4 * long))
        if any(fade):
            folds[n], out[n] = {**folds[n], "fade_mm": fade}, fade
    return out


INLET = ("lamp", "red", "reflector", "mesh", "gloss black")  # let into the metal, and small


def pressed(panels, nodes, C, T, folds, look, most=14.0):
    """Which panels are one piece of metal. A car is pressed first and cut afterwards: fender, doors and quarter below the shoulder are one sheet with gaps in it, and only a crease parts two sheets.
    Panels of one material come together over a gap or where no line runs, if the draft hardly turns there, but never the two sides of a crease.
    What a helper parts is parted by nothing on the car: a ring around a fog lamp is one sheet, in however many pieces the plan has it. And a lamp, a mesh or a black field lies flush in the sheet around it or straight behind it, unless its edge was drawn as a turn -> [[panel, ..], ..], the largest first"""
    beside, size, bits = {}, {}, []
    for p, sides in panels.items():
        size[p] = edit.measure(fill.outline_of(sides, C, nodes))[-1]
        for x in (x for s in sides for x in (s if isinstance(s, list) else [s])):
            n, _, ab = x.rpartition(":")
            stops = [k.strip() for k in ab.split(">")]
            bits += [(n.strip(), a, b, p) for a, b in zip(stops[:-1], stops[1:])]
    along_ = {}
    for n, a, b, _ in bits:  # one panel may have a corner on a line where its neighbour has none
        if n in C:
            along_.setdefault(n, {}).update({k: fill.where(C[n], np.asarray(nodes[k], float))[0] for k in (a, b) if k not in along_.get(n, ())})
    for n, a, b, p in bits:
        row = along_.get(n, {a: 0, b: 1})
        lo, hi = sorted((row[a], row[b]))
        chain = sorted((k for k, t in row.items() if lo <= t <= hi), key=row.get)
        for i, j in zip(chain[:-1], chain[1:]):
            beside.setdefault((n, frozenset((i, j))), set()).add(p)
    way = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    way /= np.linalg.norm(way, axis=1)[:, None] + 1e-9
    mid = T.mean(1)
    way *= np.sign((way * (mid - [mid[:, 0].mean(), 0, 0.6 * np.median(mid[:, 2])]) * [0.35, 1, 1]).sum(1))[:, None]
    tree = cKDTree(mid)
    faces = {}
    for p, sides in panels.items():
        X = fill.outline_of(sides, C, nodes)
        X = np.vstack([X, X.mean(0) + 0.5 * (X - X.mean(0))])
        N = way[tree.query(X, k=3)[1]].reshape(-1, 3)
        N = N[N @ N.mean(0) > 0].mean(0)
        faces[p] = N / np.linalg.norm(N)
    heart = {p: fill.heart(fill.outline_of(s, C, nodes))[0] for p, s in panels.items()}
    made = lambda p: (fill.material(look, p) or [0, "paint"])[1]
    let_in = {p for p in panels if made(p) in INLET and size[p] < 1900}  # mm around
    apart, touch, tied = set(), {}, set()
    for (n, ends), two in beside.items():
        if len(two) != 2:
            continue
        k, (a, b) = tuple(sorted(two)), (np.asarray(nodes[e], float) for e in sorted(ends))
        X = C.get(n)
        i, j = sorted(fill.where(X, p)[0] for p in (a, b)) if X is not None else (0, np.linalg.norm(b - a))
        long = abs(j - i)
        if any(fnmatchcase(n, f) for f in folds) and not n.startswith("F_") or n.startswith("F_run_") or made(k[0]) != made(k[1]) and not let_in & set(k):
            if long > 25:
                apart.add(k)
            continue
        if not n:
            tied.add(k)
        at = [fill.place(X, u) for u in np.linspace(i, j, 7)[1:-1]] if X is not None else [a + (b - a) * u for u in (0.25, 0.5, 0.75)]
        turn = []
        for p in at:
            N = []
            for q in k:
                d = heart[q] - p
                x = p + d * min(1.0, 70.0 / (np.linalg.norm(d) + 1e-9))
                N.append(way[tree.query(x, k=4)[1]].mean(0))
            turn.append(np.degrees(np.arccos(np.clip(N[0] @ N[1] / (np.linalg.norm(N[0]) * np.linalg.norm(N[1]) + 1e-9), -1, 1))))
        touch.setdefault(k, []).append((long, float(np.median(turn))))
    group = {p: {p} for p in panels}
    for k, rows in sorted(touch.items(), key=lambda r: (r[0] not in tied, -sum(x for x, _ in r[1]))):
        if made(k[0]) != made(k[1]):
            continue
        long = sum(x for x, _ in rows)
        A, B = group[k[0]], group[k[1]]
        if A is B or any(tuple(sorted((x, y))) in apart for x in A for y in B):
            continue
        if k not in tied and (long < 80 or sum(x * t for x, t in rows) / long > most):
            continue
        if any(faces[x] @ faces[y] < np.cos(np.radians(50 if k in tied else 32)) for x in A for y in B):  # round the corner of the car it is another sheet, however softly it gets there
            continue
        A |= B
        for p in B:
            group[p] = A
    for q in sorted(let_in, key=lambda p: -size[p]):  # a lamp in a corner of the car is a sheet of its own. One that a single sheet holds on most of its edge is let into that
        if len(group[q]) > 1:
            continue
        near = {}
        for k, rows in touch.items():  # where the metal turns away, as from a lamp to the bonnet, there is nobody to belong to
            if q in k and sum(x * t for x, t in rows) <= most * sum(x for x, _ in rows):
                p = k[0] if k[1] == q else k[1]
                near[id(group[p])] = near.get(id(group[p]), 0) + sum(x for x, _ in rows)
        A = next((g for g in group.values() if near and id(g) == max(near, key=near.get)), None)
        if A is None or near[id(A)] < 0.55 * sum(near.values()) or any(tuple(sorted((q, y))) in apart for y in A):
            continue
        A.add(q)
        group[q] = A
    out = {id(g): g for g in group.values()}
    return sorted((sorted(g, key=lambda p: -size[p]) for g in out.values()), key=lambda g: -sum(size[p] for p in g))


def calmed(P, way):
    """Points of a sheet without its small relief: only how it is bent as a whole. What the draft had in the way of creases sits in the wrong places on this car"""
    m = P.mean(0)
    f = way / (np.linalg.norm(way) + 1e-9)
    e = np.cross([0, 0, 1.0] if abs(f[2]) < 0.9 else [1.0, 0, 0], f)
    e /= np.linalg.norm(e)
    q = (P - m) @ np.stack([e, np.cross(f, e), f], 1)
    size = np.abs(q[:, :2]).max(0) + 1
    u, v = (q[:, :2] / size).T
    out = P
    for deg in (3, 5):
        if len(P) < 3 * (deg + 1) * (deg + 2) / 2:
            break
        A = np.stack([u**i * v**j for i in range(deg + 1) for j in range(deg + 1 - i)], 1)
        c = np.linalg.solve(A.T @ A + 1e-4 * len(P) * np.eye(A.shape[1]), A.T @ q[:, 2])
        h = A @ c
        out = P + (h - q[:, 2])[:, None] * f
        if np.sqrt(np.mean((h - q[:, 2]) ** 2)) < 12:
            break
    return out


def certain(C, told, cams, sizes, old, known, places=14):
    """How well every line is known, all ways at once, as fit writes it: {line: [[share of its length, xx, yy, zz, xy, xz, yz], ..]} in mm². Along the look a line is only as sure as the photos cross.
    So the metal decides how deep it lies, within that, and no error of a click makes a dent"""
    out = {}
    for n, X in C.items():
        s = edit.measure(X)
        if n in told:
            sure, base = told[n]
            cam, size = cams[base["photo"]], sizes[base["photo"]]
            rows = []
            for u in np.linspace(0, 1, places):
                p = fill.place(X, u * s[-1])
                d = p - base["eye"]
                far = np.linalg.norm(d)
                d = d / far
                across = max(1.0, 0.4 * CLICK * size[0] / 1600 * far / (np.exp(cam[6]) * size[0]))
                deep = np.clip(np.interp(u, np.linspace(0, 1, len(sure)), sure), across, 1.3 * SKIN)
                V = across**2 * np.eye(3) + (deep**2 - across**2) * np.outer(d, d)
                rows.append([round(float(u), 4)] + [round(float(x), 2) for x in (V[0, 0], V[1, 1], V[2, 2], V[0, 1], V[0, 2], V[1, 2])])
            out[n] = rows
        elif n in known:
            moved = 0.0 if n not in old else float(np.median([edit.near(old[n], p)[1] for p in X[:: max(1, len(X) // 20)]]))
            out[n] = [[r[0], *(round(v + (moved / 2) ** 2, 2) for v in r[1:4]), *r[4:]] for r in known[n]]
    return out


def rest(skin, panels, nodes, C, T, one=(), reach=240.0):
    """The finished sheet under every new panel: the old one, moved as a whole to where the lines lie now. Calmly: how it passes from line to line in detail is the business of the solver, which knows how sure each of them is"""
    P = np.vstack(list(skin.values()))
    P = P[P[:, 1] > -5]
    ring = {p: fill.outline_of(s, C, nodes) for p, s in panels.items()}
    if len(panels) < 12:  # only what lies near them
        near_ = np.zeros(len(P), bool)
        for Y in ring.values():
            size = 0.3 * np.ptp(Y, axis=0).max() + 40
            near_ |= ((P > Y.min(0) - size) & (P < Y.max(0) + size)).all(1)
        P = P[near_]
    if not hasattr(rest, "of") or rest.of[0] is not T:
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        rest.of = T, cKDTree(T.mean(1)), n / (np.linalg.norm(n, axis=1)[:, None] + 1e-9)
    _, mid, n = rest.of
    X = np.vstack([fill.even(L, 45.0)[0] for k, L in C.items() if not k.startswith("F_")])
    d, i = mid.query(X)
    off = ((X - T[i, 0]) * n[i]).sum(1)[:, None] * n[i]
    ok = np.linalg.norm(off, axis=1) < 90
    X, off = X[ok], off[ok]
    tree = cKDTree(X)
    d, i = tree.query(P, k=min(80, len(X)))
    w = np.exp(-((d / reach) ** 2))
    P = P + (w[..., None] * off[i]).sum(1) / (w.sum(1) + 0.3)[:, None]
    out = {}
    for p, sides in panels.items():
        Y = ring[p]
        to = fill.flat_on(Y)
        q, u = to(Y)[:, :2], to(P)
        edge, size = q.astype(np.float32).reshape(-1, 1, 2), np.ptp(q, axis=0).max()
        may = (np.abs(u[:, 2]) < 0.25 * size + 30) & (u[:, :2] > q.min(0)).all(1) & (u[:, :2] < q.max(0)).all(1)
        k = [i for i in np.flatnonzero(may) if cv2.pointPolygonTest(edge, (float(u[i, 0]), float(u[i, 1])), True) > 4]
        out[p] = P[k]
    for g in one:
        if sum(len(out[p]) for p in g) > 30:
            X = np.vstack([out[p] for p in g])
            _, i = mid.query(X)
            way = n[i] * np.sign(n[i] @ n[i].mean(0))[:, None]
            if (way @ (way.mean(0) / np.linalg.norm(way.mean(0))) > 0.5).mean() < 0.95:
                continue  # it goes round a corner of the car
            X, at = calmed(X, way.mean(0)), 0
            for p in g:
                out[p], at = X[at : at + len(out[p])], at + len(out[p])
    out = {p: X.round(2).tolist() for p, X in out.items()}
    return {**{k: X.round(2).tolist() for k, X in skin.items() if k not in panels and "*" in k}, **out}


def overlay(im, C, told, cam, size, T, clicks):
    k = max(1.0, 1500 / size[0])
    a = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    hide = fit.depth_map(np.vstack([T, T * [1, -1, 1]]), cam, size)
    for flip in (1, -1):
        for n, X in C.items():
            if n.startswith("F_"):
                continue
            q = X * [1, flip, 1]
            uv = fit.shoot(cam, q, size)
            d = ((q / 1000 - cam[3:6]) @ fit.turn(cam[:3]).T)[:, 2]
            c = np.round(uv * hide[1]).astype(int)
            ok = (d > 0.2) & (c[:, 0] >= 0) & (c[:, 1] >= 0) & (c[:, 0] < hide[0].shape[1]) & (c[:, 1] < hide[0].shape[0])
            ok[ok] = d[ok] < hide[0][c[ok, 1], c[ok, 0]] + 0.12
            for i, j in zip(np.flatnonzero(ok[:-1] & ok[1:]), np.flatnonzero(ok[:-1] & ok[1:]) + 1):
                cv2.line(a, tuple(np.round(uv[i] * k).astype(int).tolist()), tuple(np.round(uv[j] * k).astype(int).tolist()), (60, 60, 255) if n in told else (255, 150, 40), 2 if n in told else 1, cv2.LINE_AA)
    for n, uv in clicks:
        for p in uv:
            cv2.circle(a, (int(p[0] * k), int(p[1] * k)), 3, (0, 255, 255), -1, cv2.LINE_AA)
        p = np.mean(uv, 0)
        cv2.putText(a, n, (int(p[0] * k) + 5, int(p[1] * k) - 5), 0, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(a, n, (int(p[0] * k) + 5, int(p[1] * k) - 5), 0, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    return a
