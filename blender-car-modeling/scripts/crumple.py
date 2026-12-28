"""Does any face of the finished metal look wavy, crumpled or dented? Then the body has failed, whatever else is right.

The eye does not see a tenth of a mm. It sees the light on a face go up, down and up again where one press stroke bends the metal one way. So that is what is read here, on the finished metal, after every step that
could have spoiled it: each face is laid out as a picture of the way it faces, and along straight cuts through that picture, in eight directions, the turns to and fro are counted.
Three turns in a row, up, down and up, are a wave or a crumple. No pressed face has them. Two, up and down, within some fingers' breadths are a dent or a lump, unless a line is drawn there."""

import cv2 as cv
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

STEP = 4.0  # mm between two readings
WAVE, DENT = 3.0, 6.0  # degrees of the smallest of three turns, of the smaller of two
BROAD = 2.0, 40.0  # degrees and cm2: over a whole hand less will do for the eye
SMALL = 1.0  # degrees nobody sees
HAND = 120.0  # mm in which three turns are a wave. Two are a dent within half of that, for a waist that a designer drew also turns up and down again, only wider
ROOM = 3.0  # cm2. What is smaller is a nick and told by iron.nicks


def fails(r):
    """Is this place of faces() one that no car has?"""
    return r["deg"] > (WAVE if r["kind"] == "wave" else DENT) or r["kind"] == "wave" and r["deg"] > BROAD[0] and r["cm2"] >= BROAD[1]


def turns(a, ok, least=SMALL, hand=HAND, reach=1.0):
    """a: degrees the face looks up at each place of a picture, ok: where there is metal. Row by row -> for each place the smallest of three turns that follow each other there, and the smaller of two. reach: how much farther two readings lie apart than STEP"""
    three, two = np.zeros(a.shape), np.zeros(a.shape)
    for i in np.flatnonzero(ok.sum(1) >= 6):
        k = np.flatnonzero(ok[i])
        for run in np.split(k, np.flatnonzero(np.diff(k) > 1) + 1):
            if len(run) < 6:
                continue
            x = a[i, run]
            if np.ptp(x) < least:
                continue
            e, way, top, low = [0], 0, 0, 0
            for j in range(1, len(x)):
                top, low = j if x[j] > x[top] else top, j if x[j] < x[low] else low
                if way >= 0 and x[top] - x[j] > least:
                    if way == 0:
                        e = [low] if low < top and x[top] - x[low] > least else [0]
                    if e[-1] != top:
                        e.append(top)
                    way, low = -1, j
                elif way <= 0 and x[j] - x[low] > least:
                    if way == 0:
                        e = [top] if top < low and x[top] - x[low] > least else [0]
                    if e[-1] != low:
                        e.append(low)
                    way, top = 1, j
            if way:
                e.append(top if way > 0 else low)
            much = np.abs(np.diff(x[e]))
            for n, out, most in ((2, two, 0.55 * hand), (3, three, 1.5 * hand)):
                for j in range(len(much) - n + 1):
                    # The first and the last turn count for as much as they do close by. A long calm bow on both sides neither makes a dent deeper nor hides it
                    a_, b_ = e[j + 1], e[j + n - 1]
                    side = int((most / (STEP * reach) - (b_ - a_)) / 2)
                    if side < 1:
                        continue
                    first, last = max(e[j], a_ - side), min(e[j + n], b_ + side)
                    m = min(abs(x[first] - x[a_]), abs(x[last] - x[b_]), *much[j + 1 : j + n - 1])
                    at = run[first : last + 1]
                    out[i, at] = np.maximum(out[i, at], m)
    return three, two


def laid_out(P, q, n, metal=None):
    """One face as a picture: the way it looks at each place, where there is metal, how far that is from its rim, and the way back to the points"""
    v, small = np.unique(q, return_inverse=True)
    small, X, N = small.reshape(-1, 4), P[v], np.zeros((len(v), 3))
    for i in range(4):
        np.add.at(N, small[:, i], n)
    N /= np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]
    out = n.sum(0) / max(np.linalg.norm(n.sum(0)), 1e-12)
    up = np.array([0, 0, 1.0]) if abs(out[2]) < 0.8 else np.array([1.0, 0, 0])
    up = up - (up @ out) * out
    up /= np.linalg.norm(up)
    side = np.cross(up, out)
    U = np.stack([X @ side, X @ up], 1)
    low = U.min(0) - 2 * STEP
    size = np.ceil((np.ptp(U, axis=0) + 4 * STEP) / STEP).astype(int) + 1
    if size.min() < 8 or size.prod() > 4e6:
        return None
    there = np.zeros((size[1], size[0]), np.uint8)
    for t in ((U[small] - low) / STEP * 16).round().astype(np.int32):
        cv.fillConvexPoly(there, t, 1, shift=4)
    gx, gy = np.meshgrid(np.arange(size[0]), np.arange(size[1]))
    F = LinearNDInterpolator(U, N)(np.stack([gx.ravel(), gy.ravel()], 1) * STEP + low).reshape(size[1], size[0], 3)
    there = (there > 0) & np.isfinite(F).all(2)
    return np.nan_to_num(F), there, distance_transform_edt(np.pad(there, 1))[1:-1, 1:-1] * STEP, X, U, low


def slanted(a, way):
    """The picture sheared so that its columns run at 45 degrees"""
    h, w = a.shape[:2]
    out = np.zeros((h, w + h, *a.shape[2:]), a.dtype)
    for i in range(h):
        out[i, i if way > 0 else h - i : (i if way > 0 else h - i) + w] = a[i]
    return out


def upright(a, way, w):
    h = a.shape[0]
    return np.stack([a[i, i if way > 0 else h - i : (i if way > 0 else h - i) + w] for i in range(h)])


def faces(P, quads, panel, creases=(), rim=4.0, only_right=True):
    """-> [{panel, kind: wave or dent, deg, cm2, at_mm}], the worst first. creases: (points of a drawn crease, how wide its roll is), there the metal is meant to turn"""
    P, quads, panel = np.asarray(P, float), np.asarray(quads, int), np.asarray(panel).astype(str)
    p = P[quads]
    n, mid = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]), p.mean(1)
    lines = np.vstack([np.asarray(L, float) for L, _ in creases]) if len(creases) else np.zeros((0, 3))
    wide = np.concatenate([np.broadcast_to(np.asarray(w, float), len(L)) for L, w in creases]) if len(creases) else np.zeros(0)
    tree, found = cKDTree(lines) if len(lines) else None, []
    for name in np.unique(panel):
        k = (panel == name) & ((mid[:, 1] > -1) if only_right else True)
        got = laid_out(P, quads[k], n[k]) if k.sum() >= 16 else None
        if got is None:
            continue
        F, there, far, X, U, low = got
        ok = there & (far > rim)
        if tree is not None:
            d, i = tree.query(X)
            near = d < wide[i] + 3.0
            if near.any():
                gx, gy = np.meshgrid(np.arange(there.shape[1]), np.arange(there.shape[0]))
                ok &= cKDTree(U[near]).query(np.stack([gx.ravel(), gy.ravel()], 1) * STEP + low)[0].reshape(there.shape) > STEP
        if ok.sum() < 30:
            continue
        m = F[ok].mean(0)
        m /= np.linalg.norm(m)
        a = np.array([0, 0, 1.0]) if abs(m[2]) < 0.8 else np.array([1.0, 0, 0])
        a -= (a @ m) * m
        a /= np.linalg.norm(a)
        b = np.cross(m, a)
        three, two = np.zeros(ok.shape), np.zeros(ok.shape)
        for way in (a, b, (a + b) / 2**0.5, (a - b) / 2**0.5):
            tilt = np.degrees(np.arcsin(np.clip(F @ way, -1, 1)))
            for x, y in ([turns(tilt, ok), [z.T for z in turns(tilt.T, ok.T)]] + [[upright(z.T, s, ok.shape[1]) for z in turns(slanted(tilt, s).T, slanted(ok, s).T, reach=2**0.5)] for s in (1, -1)]):
                np.maximum(three, x, out=three), np.maximum(two, y, out=two)
        for kind, value, limit in (("wave", three, WAVE), ("dent", two, DENT)):
            lumps, of = cv.connectedComponents((value > max(limit / 2, SMALL)).astype(np.uint8))
            for c in range(1, lumps):
                here = np.where(of == c, value, 0)
                cm2 = float((here > limit / 2).sum() * STEP**2 / 100)
                y, x = np.unravel_index(here.argmax(), here.shape)
                if cm2 >= ROOM:
                    at = X[np.linalg.norm(U - (np.array([x, y]) * STEP + low), axis=1).argmin()]
                    found.append(dict(panel=str(name), kind=kind, deg=round(float(here.max()), 1), cm2=round(cm2), at_mm=np.round(at).astype(int).tolist()))
    if tree is not None:
        found += beside(P, quads, panel, n, creases, only_right)
    return sorted(found, key=lambda r: -r["deg"] / (WAVE if r["kind"] == "wave" else DENT))


def beside(P, quads, panel, n, creases, only_right=True, limit=5.0):
    """Streaks along a crease: right beside its roll the metal faces one way all along, or turns calmly as the line does. Read in two narrow lanes that run with the line"""
    mid, found = P[quads].mean(1), []
    size = np.linalg.norm(n, axis=1)
    tree = cKDTree(mid)
    for this, (L, w) in enumerate(creases):
        L, w = np.asarray(L, float), np.broadcast_to(np.asarray(w, float), len(L))
        if only_right and L[:, 1].mean() < -1 or len(L) < 4:
            continue
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
        u = np.arange(0, s[-1] + 1e-6, 1.0)
        fine = np.stack([np.interp(u, s, c) for c in L.T], 1)
        f = np.unique(np.concatenate(tree.query_ball_point(L, float(w.max()) + 12.0)).astype(int)) if len(L) else []
        if len(f) < 12:
            continue
        d, i = cKDTree(fine).query(mid[f])
        wide = np.interp(u[i], s, w)
        others = [(K, v) for j_, (K, v) in enumerate(creases) if j_ != this]
        inside = (i > 2) & (i < len(u) - 3)
        if others:  # between two creases a finger apart there is no lane
            K, v = np.vstack([np.asarray(K, float) for K, _ in others]), np.concatenate([np.broadcast_to(np.asarray(v, float), len(K)) for K, v in others])
            e, j_ = cKDTree(K).query(mid[f])
            inside &= e > v[j_] + 3.0
        along = np.gradient(fine, axis=0)[i]
        left = ((mid[f] - fine[i]) * np.cross(along, n[f])).sum(1) > 0  # a bevel along a hood ridge belongs to the hood on both sides of its line
        for name, a, b, which in ((m, *lane, w_) for m in np.unique(panel[f]) for lane in ((1.0, 6.0), (6.0, 11.0)) for w_ in (True, False)):
            k = f[(panel[f] == name) & (left == which) & inside & (d >= wide + a) & (d < wide + b)]
            if len(k) < 8:
                continue
            at = (u[cKDTree(fine).query(mid[k])[1]] / STEP).astype(int)
            N = np.stack([np.bincount(at, n[k, c], int(u[-1] / STEP) + 1) for c in range(3)], 1)
            there = np.bincount(at, size[k], len(N)) > 0
            x = np.arange(len(N))
            if there.sum() < 6:
                continue
            N = np.stack([np.interp(x, x[there], c[there]) for c in N.T], 1)
            N /= np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]
            ok = (x >= x[there][0]) & (x <= x[there][-1])
            best = (0.0, 0)
            for way in np.linalg.svd(N[ok] - N[ok].mean(0))[2][:2]:
                v = turns(np.degrees(np.arcsin(np.clip(N @ way, -1, 1)))[None], ok[None], 2.0, 40.0)[0][0]
                best = max(best, (float(v.max()), int(v.argmax())))
            if best[0] > limit:
                found.append(dict(panel=str(name), kind="wave", deg=round(best[0], 1), cm2=0, beside=True, at_mm=np.round(fine[min(int((best[1] + 0.5) * STEP), len(fine) - 1)]).astype(int).tolist()))
    out = []
    for r in sorted(found, key=lambda r: -r["deg"]):
        if not any(o["panel"] == r["panel"] and np.linalg.norm(np.subtract(o["at_mm"], r["at_mm"])) < 40 for o in out):
            out.append(r)
    return out
