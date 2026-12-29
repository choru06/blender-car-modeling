"""Does any face of the finished metal look wavy, crumpled or dented? Then the body has failed, whatever else is right.

The eye does not see a tenth of a mm. It sees the light on a face go up, down and up again where one press stroke bends the metal one way. So that is what is read here, on the finished metal, after every step that
could have spoiled it: each face is laid out as a picture of the way it faces, and along straight cuts through that picture, in eight directions, the turns to and fro are counted.
Three turns in a row, up, down and up, are a wave or a crumple. No pressed face has them. Two, up and down, within some fingers' breadths are a dent or a lump, unless a line is drawn there."""

import cv2 as cv
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

STEP = 4.0  # mm between two readings
WAVE, DENT = 2.0, 3.0  # degrees of the smallest of three turns, of the smaller of two. Set beside pictures of real places: from here on paint shows it
BROAD = 1.5, 20.0  # degrees and cm2: over half a hand less will do for the eye
LONG = 500.0, 1000.0  # mm. A gutter or a waist somebody drew looks the same a hand farther on, and goes on so for this long to both ends of its panel, or this far in any case. A dent stops in the middle of the metal, and on a small panel a crumple may well run from end to end
SMALL = 1.0  # degrees nobody sees
HAND = 120.0  # mm in which three turns are a wave. Two are a dent within half of that, for a waist that a designer drew also turns up and down again, only wider
ROOM = 3.0  # cm2. What is smaller is a nick and told by iron.nicks


def fails(r):
    """Is this place of faces() one that no car has?"""
    return r["deg"] > (WAVE if r["kind"] == "wave" else DENT) or r["kind"] == "wave" and r["deg"] > BROAD[0] and r["cm2"] >= BROAD[1]


def runs_on(F, there, y, x, half=15, step=5):
    """Is this the section of a part and no accident? Then it looks the same farther along. It is followed both ways, also where it bends, until it has lost more than half of its height or the panel ends"""
    G, o = F[max(y - half, 0) : y + half + 1, max(x - half, 0) : x + half + 1], there[max(y - half, 0) : y + half + 1, max(x - half, 0) : x + half + 1]
    down, right = (G[1:] - G[:-1])[:, :-1], (G[:, 1:] - G[:, :-1])[:-1]
    k = o[1:, :-1] & o[:-1, :-1] & o[:-1, 1:]
    if k.sum() < 12:
        return False
    a, b = right[k], down[k]
    along = np.linalg.eigh([[(a * a).sum(), (a * b).sum()], [(a * b).sum(), (b * b).sum()]])[1][:, 0]  # where it changes least
    at, s = F.astype(np.float32), np.arange(-half, half + 1.0)
    mask = there.astype(np.float32)

    def section(c, u, aside=(0.0,)):
        p = (c + np.add.outer(np.asarray(aside, float), s)[..., None] * u).astype(np.float32)
        return cv.remap(at, p, None, cv.INTER_LINEAR), cv.remap(mask, p, None, cv.INTER_LINEAR, borderValue=0) > 0.99

    first, seen = section(np.array([x, y], float), np.array([-along[1], along[0]]))
    first, seen = first[0], seen[0]

    def like(p, ok):
        """How much of the first section is still in this one, and how well the two agree"""
        ok = ok & seen
        if ok.sum() < 0.6 * seen.sum() or ok.sum() < 8:
            return None
        A = np.c_[np.ones(ok.sum()), s[ok]]  # a sheet bends as a whole, that is not what is looked for
        P, Q = (q[ok] - A @ np.linalg.lstsq(A, q[ok], rcond=None)[0] for q in (first, p))
        return float((P * Q).sum() / max((P * P).sum(), 1e-12)), float((P * Q).sum() / max(((P * P).sum() * (Q * Q).sum()) ** 0.5, 1e-12))

    length, ends = 0.0, 0
    for sense in (1.0, -1.0):
        c, way = np.array([x, y], float), along * sense
        while length * STEP < 2 * LONG[1]:
            aside, u = (0.0, -1.0, 1.0, -2.0, 2.0), np.array([-way[1], way[0]]) * sense
            got = [(like(p, ok), e) for p, ok, e in zip(*section(c + way * step, u, aside), aside)]
            got = [(g, e) for g, e in got if g is not None]
            if not got:
                ends += 1
                break
            (much, alike), e = max(got, key=lambda g: g[0][1])
            if much < 0.4 or alike < 0.8:
                break
            go = way * step + u * e
            c, way, length = c + go, way * 3 + go / step, length + step
            way /= np.linalg.norm(way)
    return length * STEP >= LONG[ends < 2]


def rolls_of(light):
    """The creases of a finished body with the width of their rolls, a point every few mm"""
    if "fold_edge" not in light:
        return []
    P, E, R, L = np.asarray(light["points"], float), light["fold_edge"], np.asarray(light["fold_reach"], float), light["fold_line"]
    t, out = np.linspace(0, 1, 24)[:, None], []
    for n in np.unique(L):
        a, b, w = P[E[L == n][:, 0]], P[E[L == n][:, 1]], R[L == n]
        out.append(((a[None] * (1 - t[..., None]) + b[None] * t[..., None]).reshape(-1, 3), (w[:, 0] * (1 - t) + w[:, 1] * t).ravel()))
    return out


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


def laid_out(P, q, n, looks=None):
    """One face as a picture: the way it looks at each place, where there is metal, how far that is from its rim, the way back to the points, and where in the car each place lies"""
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
    F, there = spread(U[small], np.concatenate([N[small] if looks is None else looks, X[small]], 2), np.linalg.norm(n, axis=1), low, size, there > 0)
    return F[..., :3], there, distance_transform_edt(np.pad(there, 1))[1:-1, 1:-1] * STEP, X, U, low, F[..., 3:]


def spread(U, V, area, low, size, there):
    """Values at the corners of squares, laid into a picture as they run over each square and not as the nearest points have them. Squares may be 90 mm long and 3 wide"""
    many = [np.clip(np.ceil(np.maximum(np.linalg.norm(U[:, a] - U[:, b], axis=1), np.linalg.norm(U[:, c] - U[:, d], axis=1)) / (0.6 * STEP)), 1, 500).astype(int) for a, b, c, d in ((0, 1, 3, 2), (0, 3, 1, 2))]
    of, back = np.unique(many[0] * 1000 + many[1], return_inverse=True)
    pixels, m = size[0] * size[1], V.shape[2]
    total, weight = np.zeros((pixels, m)), np.zeros(pixels)
    order = np.argsort(back, kind="stable")
    for key, k in zip(of, np.split(order, np.cumsum(np.bincount(back))[:-1])):
        s, t = [(np.arange(c) + 0.5) / c for c in (key // 1000, key % 1000)]
        s, t = [x.ravel() for x in np.meshgrid(s, t)]
        w = np.stack([(1 - s) * (1 - t), s * (1 - t), s * t, (1 - s) * t], 1)
        at = np.round((np.einsum("ij,kjc->kic", w, U[k]) - low) / STEP).astype(int)
        at = (np.clip(at[..., 1], 0, size[1] - 1) * size[0] + np.clip(at[..., 0], 0, size[0] - 1)).ravel()
        much = np.repeat(area[k] / len(w), len(w))
        v = np.einsum("ij,kjc->kic", w, V[k]).reshape(-1, m) * much[:, None]
        weight += np.bincount(at, much, pixels)
        for c in range(m):
            total[:, c] += np.bincount(at, v[:, c], pixels)
    total, weight = total.reshape(size[1], size[0], m), weight.reshape(size[1], size[0])
    seen = weight > 0
    F = total / np.where(seen, weight, 1)[..., None]
    near = cv.blur(seen.astype(float), (3, 3))
    F = np.where(seen[..., None], F, np.stack([cv.blur(F[..., c] * seen, (3, 3)) for c in range(m)], 2) / np.maximum(near, 1e-9)[..., None])
    return F, there & (near > 0)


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


def faces(P, quads, panel, creases=(), rim=4.0, only_right=True, looks=None, lanes=True, only_lanes=False):
    """-> [{panel, kind: wave or dent, deg, cm2, at_mm}], the worst first. creases: (points of a drawn crease, how wide its roll is), there the metal is meant to turn. looks: how light sees the corners of each square, where that is not the way of the square itself. lanes: look at the narrow lanes beside creases too, only_lanes: at nothing else"""
    P, quads, panel = np.asarray(P, float), np.asarray(quads, int), np.asarray(panel).astype(str)
    p = P[quads]
    n, mid = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]), p.mean(1)
    lines = np.vstack([np.asarray(L, float) for L, _ in creases]) if len(creases) else np.zeros((0, 3))
    wide = np.concatenate([np.broadcast_to(np.asarray(w, float), len(L)) for L, w in creases]) if len(creases) else np.zeros(0)
    tree, found = cKDTree(lines) if len(lines) else None, []
    for name in () if only_lanes else np.unique(panel):
        k = (panel == name) & ((mid[:, 1] > -1) if only_right else True)
        got = laid_out(P, quads[k], n[k], None if looks is None else looks[k]) if k.sum() >= 16 else None
        if got is None:
            continue
        F, there, far, X, U, low, place = got
        ok = there & (far > rim)
        if tree is not None:
            d, i = tree.query(place[there])  # place by place, not point by point: along a straight crease the points stand a hand apart
            ok[there] &= d > wide[i] + 3.0 + STEP / 2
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
                if cm2 >= ROOM and not runs_on(F, there, y, x):
                    at = X[np.linalg.norm(U - (np.array([x, y]) * STEP + low), axis=1).argmin()]
                    found.append(dict(panel=str(name), kind=kind, deg=round(float(here.max()), 1), cm2=round(cm2), at_mm=np.round(at).astype(int).tolist()))
    if tree is not None and lanes:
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
