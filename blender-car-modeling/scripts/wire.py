"""Fast lines. Two or three clicks in one photo are enough: the edge is followed by itself, the known body gives the depth,
and every other photo is asked whether it shows the same edge at the same place of the car."""

import heapq
from fnmatch import fnmatchcase
import cv2 as cv
import numpy as np
from quality import check, flag, read, result, write
from snap import View, basis, trace
from tracer import cross, even, pack, shoot

FIELDS = {"cameras", "images", "body", "lines", "wires", "find", "take", "skip"}
WIRE = {"photo", "clicks", "closed", "edge", "side", "depth", "views", "corner_deg", "bow", "shape", "calm", "inside_mm", "inset_mm", "also"}
FIND = {"photos", "longest", "min_mm", "views", "box"}


class Body:
    """The skin as triangles, with fast rays: a small pixel buffer per camera instead of a search tree."""

    def __init__(self, points, tri, eye_side=None):
        self.p, self.tri = np.asarray(points, float), np.asarray(tri, int)
        a, b, c = (self.p[self.tri[:, k]] for k in range(3))
        self.n = np.cross(b - a, c - a)
        self.n /= np.linalg.norm(self.n, axis=1)[:, None] + 1e-12

    def seen(self, c, size, scale):
        """Which triangle each pixel shows, and how far away it is"""
        w, h = int(size[0] * scale), int(size[1] * scale)
        uv = shoot(c, size, self.p) * scale
        R = np.array(cv.Rodrigues(np.asarray(c[:3], float))[0])
        z = (self.p @ R.T + np.asarray(c[3:6]) * 1000)[:, 2]
        order = np.argsort(-z[self.tri].mean(1))
        ids = np.full((h, w), -1, np.int32)
        q = np.round(uv * 16).astype(np.int64)
        inside = (z[self.tri] > 100).all(1) & (np.abs(q[self.tri]) < 2**26).all((1, 2))
        T = q[self.tri].astype(np.int32)
        for i in order:
            if inside[i]:
                cv.fillConvexPoly(ids, T[i], int(i), cv.LINE_8, 4)
        return ids

    def hit(self, c, size, ids, scale, px):
        """Points where the rays of these pixels meet the skin. nan where the car is not hit."""
        px = np.asarray(px, float)
        R = np.array(cv.Rodrigues(np.asarray(c[:3], float))[0])
        eye, L = -R.T @ np.asarray(c[3:6]) * 1000, max(size)
        d = np.c_[(px - [size[0] / 2 + c[7] * L, size[1] / 2 + c[8] * L]) / np.exp(c[6]) / L, np.ones(len(px))] @ R
        out = np.full((len(px), 3), np.nan)
        h, w = ids.shape
        x, y = (np.clip((px[:, k] * scale).round().astype(int), 0, m - 1) for k, m in ((0, w), (1, h)))
        t = ids[y, x]
        for i in np.flatnonzero(t >= 0):
            a, n = self.p[self.tri[t[i], 0]], self.n[t[i]]
            k = n @ d[i]
            if abs(k) > 1e-6:
                out[i] = eye + d[i] * (n @ (a - eye)) / k
        return out


def scissors(cost, a, b):
    """Cheapest way between two pixels"""
    h, w = cost.shape
    a, b = (tuple(int(v) for v in np.clip(np.round(p), 0, (w - 1, h - 1))) for p in (a, b))
    best, last, todo = np.full((h, w), np.inf), {}, [(0.0, a)]
    best[a[1], a[0]] = 0
    step = [(x, y, float(np.hypot(x, y))) for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y]
    while todo:
        g, (x, y) = heapq.heappop(todo)
        if (x, y) == b:
            break
        if g > best[y, x]:
            continue
        for dx, dy, L in step:
            u, v = x + dx, y + dy
            if 0 <= u < w and 0 <= v < h:
                k = g + cost[v, u] * L
                if k < best[v, u]:
                    best[v, u] = k
                    last[(u, v)] = (x, y)
                    heapq.heappush(todo, (k, (u, v)))
    out = [b]
    while out[-1] != a:
        out.append(last[out[-1]])
    return np.array(out[::-1], float)


def slopes(file, lo, hi, zoom):
    """Brightness slope of every colour channel, so a red lens on a black one counts as an edge too"""
    im = cv.imdecode(np.fromfile(file, np.uint8), cv.IMREAD_COLOR)[lo[1] : hi[1], lo[0] : hi[0]].astype(np.float32)
    im = cv.GaussianBlur(cv.resize(im, None, fx=zoom, fy=zoom, interpolation=cv.INTER_CUBIC), (0, 0), 0.8 * zoom)
    return im, np.stack([cv.Sobel(im, cv.CV_32F, 1, 0), cv.Sobel(im, cv.CV_32F, 0, 1)], -1)


def follow(view, file, clicks, closed, edge, bow):
    """Follow the edge from click to click, then move it to a fraction of a pixel.

    A line keeps its dark side on the same side, and it does not leave the clicked way for a stronger neighbour."""
    P = np.array(clicks, float)
    P = np.vstack([P, P[:1]]) if closed else P
    if edge == "none":
        return even(P, max(24, int(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / 1.5))), 1.0
    pad = 14 + 0.12 * np.ptp(P, axis=0).max()
    lo = np.maximum(np.floor(P.min(0) - pad), 0).astype(int)
    hi = np.minimum(np.ceil(P.max(0) + pad), np.array(view.im.shape[::-1]) - 1).astype(int) + 1
    zoom = float(np.clip(420 / max(hi - lo), 1, 4))
    im, G = slopes(file, lo, hi, zoom)
    yy, xx = np.mgrid[0 : im.shape[0], 0 : im.shape[1]].astype(np.float32)
    parts = []
    for a, b in zip((P[:-1] - lo + 0.5) * zoom - 0.5, (P[1:] - lo + 0.5) * zoom - 0.5):
        L = max(float(np.linalg.norm(b - a)), 1.0)
        d = (b - a) / L
        across = (G @ np.array([-d[1], d[0]], np.float32)).transpose(2, 0, 1)
        t = np.clip((xx - a[0]) * d[0] + (yy - a[1]) * d[1], 0, L)
        away = np.hypot(xx - a[0] - t * d[0], yy - a[1] - t * d[1]) / (bow * L + 2.5 * zoom)
        if edge in ("gap", "ridge"):
            g = im.mean(2)
            wide = cv.GaussianBlur(g, (0, 0), 3 * zoom)
            s = np.maximum((wide - g) if edge == "gap" else (g - wide), 0)
            parts.append((a, b, away, s, s))
        else:
            k = np.abs(across).argmax(0)[None]
            whole = np.linalg.norm(G, axis=-1).max(-1)
            parts.append((a, b, away, np.take_along_axis(across, k, 0)[0], whole))

    def ways(sign):
        out, sums = [], []
        for a, b, away, s, whole in parts:
            v = np.abs(s) if sign == 0 else np.maximum(sign * s, 0) + 0.15 * np.abs(s)
            v = 0.75 * v + 0.25 * whole
            near = v[away < 1]
            v = np.clip(v / (np.percentile(near, 92) + 1e-6), 0, 0.8)  # strong is enough, stronger is not better
            w = scissors((1 + 0.6 * away**2) / (0.06 + v), a, b)
            out.append(w)
            x = w.astype(int)
            sums.append(s[x[:, 1], x[:, 0]])
        return out, np.concatenate(sums)

    way, tone = ways(0)
    if edge == "step" and abs(tone.sum()) > 0.25 * np.abs(tone).sum():
        way = ways(float(np.sign(tone.sum())))[0]
    q = np.vstack([w[(1 if i else 0) :] for i, w in enumerate(way)])
    q = (q + 0.5) / zoom - 0.5 + lo
    n = max(12, int(np.linalg.norm(np.diff(q, axis=0), axis=1).sum() / 1.5))
    q = even(q, n)
    k = np.ones(5) / 5
    q = np.stack([np.convolve(np.r_[c[-3:-1], c, c[1:3]] if closed else np.pad(c, 2, "edge"), k, "valid") for c in q.T], 1)
    if not closed:
        q[0], q[-1] = P[0], P[-1]
    got = trace(view if edge != "ridge" else ridge(view), q, dict(edge="gap" if edge in ("gap", "ridge") else "step"), 1.2)
    if got is None or got["part"] < 0.5:
        return q, 0.0
    t = np.linspace(0, 1, n)
    fine = q + np.stack([np.interp(t, got["t"], c) for c in (got["q"] - np.stack([np.interp(got["t"], t, x) for x in q.T], 1)).T], 1)
    return fine, float(got["part"])


def ridge(view):
    v = View.__new__(View)
    v.im, v.soft, v.scale = 255 - view.im, 255 - view.soft, view.scale
    return v


def pieces(q, closed, turn, tol, most=5):
    """Straight or calm runs and the rounded corners between them. Nothing shaky survives this step."""
    n = len(q)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    reach = max(5.0, min(16.0, s[-1] / 18))
    at = lambda t: np.stack([np.interp(t % s[-1] if closed else np.clip(t, 0, s[-1]), s, c) for c in q.T], -1)
    a, b, c = at(s - reach), at(s), at(s + reach)
    u, v = b - a, c - b
    ang = np.degrees(np.abs(np.arctan2(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0], (u * v).sum(1))))
    if not closed:
        ang[(s < reach) | (s > s[-1] - reach)] = 0
    marks = []
    for i in np.argsort(-ang):
        if ang[i] < turn:
            break
        gap = [min(abs(s[i] - s[j]), s[-1] - abs(s[i] - s[j]) if closed else 1e9) for j in marks]
        if all(g > 1.6 * reach for g in gap):
            marks.append(int(i))
    marks.sort()
    if closed and marks:  # start at a corner so that no run is broken by chance
        q = np.vstack([q[marks[0] : -1], q[: marks[0] + 1]])
        marks = [m - marks[0] for m in marks]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        cuts = [*marks, n - 1]
    else:
        cuts = [0, *marks, n - 1]
    out, sizes = [], []
    for i, j in zip(cuts[:-1], cuts[1:]):
        if j - i < 4:
            out.append(q[i : j + 1])
            sizes.append(2)
            continue
        x = (s[i : j + 1] - s[i]) / (s[j] - s[i])
        w = np.ones(len(x))
        near = 0.55 * reach / (s[j] - s[i])  # the corner itself is rounded and must not bend the run
        w[(x < near) & (closed or i > 0)] = 0.05
        w[(x > 1 - near) & (closed or j < n - 1)] = 0.05
        for k in range(2, max(3, most + 1)):
            B = basis(k, x)
            co = np.linalg.lstsq(B * w[:, None], q[i : j + 1] * w[:, None], rcond=None)[0]
            e = np.linalg.norm(B @ co - q[i : j + 1], axis=1)[w > 0.5]
            if len(e) == 0 or np.percentile(e, 92) < tol:
                break
        out.append(B @ co)
        sizes.append(k)
    # Neighbours meet where they cross, and the measured points between them give the rounding.
    line = []
    for i, r in enumerate(out):
        if i:
            m = cuts[i]
            t = np.linspace(0, 1, 9)[:, None]
            h = max(2, int(0.55 * reach / max(s[-1] / n, 1e-6)))
            a_, b_ = line[-1], r
            ka, kb = min(h, len(a_) // 2), min(h, len(b_) // 2)
            p0, p3, mid = a_[-ka - 1], b_[kb], q[m]
            c1 = (8 * mid - p0 - p3) / 6
            line[-1] = a_[: -ka - 1]
            line.append((1 - t) ** 3 * p0 + 3 * t * (1 - t) ** 2 * c1 + 3 * t * t * (1 - t) * c1 + t**3 * p3)
            line.append(b_[kb + 1 :])
        else:
            line.append(r)
    return np.vstack([x for x in line if len(x)]), len(marks), sizes


def ellipse(q):
    """Round parts such as sensors and fuel doors are ellipses in every photo"""
    q = np.asarray(q, float)
    if len(q) >= 6:
        (x, y), (a, b), turn = cv.fitEllipseDirect(q.astype(np.float32).reshape(-1, 1, 2))
    else:
        x, y = q.mean(0)
        a = b = 2 * np.linalg.norm(q - q.mean(0), axis=1).mean()
        turn = 0
    t, k = np.linspace(0, 2 * np.pi, 41), np.radians(turn)
    e = np.c_[a / 2 * np.cos(t), b / 2 * np.sin(t)]
    return e @ np.array([[np.cos(k), np.sin(k)], [-np.sin(k), np.cos(k)]]) + [x, y]


def lift(name, q, v, S, sides, slack, wanted, inset=0.0, also=None):
    """From one photo to the car: depth from the skin, corrected by every photo that shows the same edge"""
    c, size = S["c"][v], S["size"][v]
    X = S["body"].hit(c, size, S["ids"][v], S["scale"][v], q)
    ok = np.isfinite(X).all(1)
    if ok.mean() < 0.6:
        return None
    t = np.linspace(0, 1, len(q))
    X = np.stack([np.interp(t, t[ok], x) for x in X[ok].T], 1)
    R = np.array(cv.Rodrigues(np.asarray(c[:3], float))[0])
    eye = -R.T @ np.asarray(c[3:6]) * 1000
    far = np.linalg.norm(X - eye, axis=1)
    # A jump in depth means that the ray slipped past an edge of the body.
    med = np.array([np.median(far[max(0, i - 6) : i + 7]) for i in range(len(far))])
    good = np.abs(far - med) < 25
    far = np.interp(t, t[good], far[good]) if good.sum() > 3 else far
    k = max(3, len(far) // 14) | 1
    far = np.convolve(np.pad(far, k // 2, "edge"), np.ones(k) / k, "valid")
    if also or inset:  # behind a lens the surface is one calm shape, whatever step the ray met at its rim
        c0 = q - q.mean(0)
        a, w = (c0 @ np.linalg.svd(c0, full_matrices=False)[2].T / (np.abs(c0).max() + 1e-9)).T
        M = np.c_[np.ones(len(a)), a, a * a, w]
        weight = np.ones(len(a))
        for _ in range(12):
            co = np.linalg.solve((M * weight[:, None]).T @ M + np.diag([0, 0, 0.5, 0.5]), (M * weight[:, None]).T @ far)
            weight = 1 / (1 + ((M @ co - far) / 6) ** 2)
        far = M @ co
    ids = S["ids"][v]
    i = np.clip((q * S["scale"][v]).round().astype(int), 0, np.array(ids.shape[::-1]) - 1)
    n = S["body"].n[np.maximum(ids[i[:, 1], i[:, 0]], 0)]
    d = (X - eye) / np.linalg.norm(X - eye, axis=1)[:, None]
    deep = 1 / np.clip(np.abs((n * d).sum(1)), 0.35, 1)  # one mm below the skin, measured along the ray
    k2 = max(3, len(deep) // 5) | 1
    deep = np.convolve(np.pad(deep, k2 // 2, "edge"), np.ones(k2) / k2, "valid")
    far = far + inset * deep  # behind a lens: the same way below the skin everywhere
    ray = X - eye
    ray /= np.linalg.norm(ray, axis=1)[:, None]
    B = basis(4, t)
    place = lambda z: eye + ray * (far + B @ z)[:, None]
    found, mirror = [], np.array([1, -1, 1])
    for w in [] if also else S["c"]:
        for sg in sides:
            if (w == v and sg == 1) or not any(fnmatchcase(w, p) for p in wanted):
                continue
            Y = place(np.zeros(4)) * (mirror if sg < 0 else 1)
            p = shoot(S["c"][w], S["size"][w], Y)
            h, wd = S["ids"][w].shape
            i = (p * S["scale"][w]).round().astype(int)
            inside = (i >= 2).all(1) & (i[:, 0] < wd - 2) & (i[:, 1] < h - 2)
            if inside.mean() < 0.5:
                continue
            Z = S["body"].hit(S["c"][w], S["size"][w], S["ids"][w], S["scale"][w], p)
            see = inside & (np.linalg.norm(np.nan_to_num(Z, nan=1e9) - Y, axis=1) < 45)
            run = longest(see)
            if run is None or run[1] - run[0] < max(12, 0.4 * len(p)):
                continue
            a, b = run
            got = trace(S["view"][w] if S["edge"] != "ridge" else ridge(S["view"][w]), p[a:b], dict(edge="gap" if S["edge"] in ("gap", "ridge") else "step"), 4)
            if got is not None and got["part"] > 0.55 and lonely(S, w, p[a:b]):
                found.append((w, sg, a, b, got["q"], got["n"], max(S["size"][w]) / 1000))
    from scipy.optimize import least_squares

    known = []
    for w, Q in (also or {}).items():
        near = min(sides, key=lambda sg: np.linalg.norm(shoot(S["c"][w], S["size"][w], place(np.zeros(4)) * (mirror if sg < 0 else 1)).mean(0) - Q.mean(0)))
        known.append((w, near, Q, max(S["size"][w]) / 1000))

    def onto(z, w, sg, Q, sc):
        p = shoot(S["c"][w], S["size"][w], place(z) * (mirror if sg < 0 else 1))[:: max(1, len(q) // 40)]
        d = np.linalg.norm(p[:, None] - Q[None], axis=2)
        i = d.argmin(1)
        T = np.gradient(Q, axis=0)
        N = np.c_[-T[:, 1], T[:, 0]] / (np.linalg.norm(T, axis=1)[:, None] + 1e-9)
        return np.where((i > 0) & (i < len(Q) - 1), ((p - Q[i]) * N[i]).sum(1), 0) / sc

    def miss(z, one=None):
        Y, r = place(z), []
        for w, sg, a, b, g, n, sc in found if one is None else [one]:
            i = np.linspace(0, len(g) - 1, min(len(g), 24)).astype(int)
            p = shoot(S["c"][w], S["size"][w], Y[a:b] * (mirror if sg < 0 else 1))
            r.append(cross(p, g[i], n[i]) / sc)
        return r

    z = np.zeros(4)
    if found and slack > 0:
        fit = least_squares(lambda z: np.r_[np.concatenate(miss(z)) / 0.7, z / slack * 2, np.diff(z) / slack * 3], z, loss="soft_l1", x_scale=10.0)
        z = fit.x
    if known:  # a part behind a lens keeps its distance to it: one depth and a slight tilt, never a wave
        tilt = 0 * t if np.linalg.norm(q[0] - q[-1]) < 2 else t - 0.5
        place = lambda z: eye + ray * (far + deep * (z[0] + z[1] * tilt))[:, None]
        both = lambda z: np.r_[np.concatenate([onto(z, *k) for k in known]) / 0.5, z[0] / slack * 0.5, z[1] / 5]
        fits = [least_squares(both, [start, 0.0], loss="soft_l1", x_scale=10.0, bounds=([-5, -25], [max(90, slack), 25])) for start in (1.0, 0.5 * slack, slack)]
        z = min(fits, key=lambda f: f.cost).x
        B = np.c_[np.ones(len(t)), tilt]
        return place(z), [(k[0] + ("" if k[1] == 1 else " mirrored"), float(np.sqrt(np.mean(onto(z, *k) ** 2)))) for k in known], float(np.abs(B @ z).max()), True
    trusted = float(np.abs(B @ z).max()) <= 1.4 * max(slack, 1)
    if not trusted:  # parallel neighbours pulled it away, the body is the better guess
        z = np.zeros(4)
    agree = [(f[0] + ("" if f[1] == 1 else " mirrored"), float(np.sqrt(np.mean(miss(z, f)[0] ** 2)))) for f in found]
    return place(z), agree, float(np.abs(B @ z).max()), trusted


def lonely(S, w, p):
    """In a lamp or a grille there is an edge everywhere, so finding one there proves nothing"""
    if w not in S["dense"]:
        g = S["view"][w].soft
        S["dense"][w] = np.hypot(cv.Sobel(g, cv.CV_32F, 1, 0), cv.Sobel(g, cv.CV_32F, 0, 1))
    m, r = S["dense"][w], int(max(8, 0.011 * max(S["size"][w])))
    lo = np.maximum(np.floor(p.min(0)).astype(int) - 2 * r, 0)
    hi = np.minimum(np.ceil(p.max(0)).astype(int) + 2 * r, np.array(m.shape[::-1]))
    m = m[lo[1] : hi[1], lo[0] : hi[0]]
    i = np.clip(p.round().astype(int) - lo, 0, np.array(m.shape[::-1]) - 1)
    own = np.median(cv.dilate(m, np.ones((5, 5), np.uint8))[i[:, 1], i[:, 0]])
    d = cv.blur((m > 0.5 * own).astype(np.float32), (2 * r + 1, 2 * r + 1))
    return float(np.median(d[i[:, 1], i[:, 0]])) < 0.36


def longest(ok):
    best, start = None, None
    for i, x in enumerate([*ok, False]):
        if x and start is None:
            start = i
        elif not x and start is not None:
            if best is None or i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    return best


def chains(view, box, least):
    """Every long edge of a photo as a clean chain of pixels"""
    x0, y0, x1, y1 = box
    g = np.clip(cv.GaussianBlur(view.im, (0, 0), max(0.8, view.scale)), 0, 255).astype(np.uint8)
    top = np.percentile(np.hypot(cv.Sobel(g, cv.CV_32F, 1, 0), cv.Sobel(g, cv.CV_32F, 0, 1))[y0:y1, x0:x1], 90)
    e = cv.Canny(g, 0.45 * top, 1.1 * top, L2gradient=True)
    k = np.zeros_like(e)
    k[y0:y1, x0:x1] = e[y0:y1, x0:x1]
    around = cv.filter2D((k > 0).astype(np.uint8), -1, np.ones((3, 3), np.uint8))
    k[(k > 0) & (around > 3)] = 0  # cut at junctions
    n, lab = cv.connectedComponents(k, connectivity=8)
    ys, xs = np.nonzero(lab)
    groups = {}
    for x, y in zip(xs, ys):
        groups.setdefault(int(lab[y, x]), []).append((x, y))
    out = []
    for pts in groups.values():
        if len(pts) < least:
            continue
        have = set(pts)
        near = lambda p: [(p[0] + i, p[1] + j) for i, j in ((1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)) if (p[0] + i, p[1] + j) in have]
        ends = [p for p in pts if len(near(p)) == 1]
        p = ends[0] if ends else pts[0]
        path = [p]
        have.discard(p)
        while True:
            q = near(p)
            if not q:
                break
            p = q[0]
            have.discard(p)
            path.append(p)
        if len(path) >= least:
            out.append(np.array(path, float))
    return out


def distance(P, Q):
    return np.array([np.linalg.norm(Q - p, axis=1).min() for p in P])


def picture(S, v, rows, file, crop=True):
    im = cv.imdecode(np.fromfile(S["file"][v], np.uint8), cv.IMREAD_COLOR)
    f = max(1.0, 2600 / max(im.shape))
    im = cv.resize(im, None, fx=f, fy=f, interpolation=cv.INTER_CUBIC)
    rng = np.random.default_rng(5)
    for name, X, colour in rows:
        p = (shoot(S["c"][v], S["size"][v], X) + 0.5) * f
        col = colour or tuple(int(x) for x in rng.integers(90, 256, 3))
        cv.polylines(im, [np.round(p * 16).astype(int).reshape(-1, 1, 2)], False, col, 1, cv.LINE_AA, 4)
        if name:
            m = p[len(p) // 2]
            cv.putText(im, name, (int(m[0]) + 3, int(m[1]) - 3), 0, 0.42, (0, 0, 0), 3, cv.LINE_AA)
            cv.putText(im, name, (int(m[0]) + 3, int(m[1]) - 3), 0, 0.42, col, 1, cv.LINE_AA)
    cv.imencode(".jpg", im, [1, 90])[1].tofile(str(file))


def run(src, dst):
    spec = read(src)
    check(not set(spec) - FIELDS and spec.get("images") and spec.get("cameras") and spec.get("body"), "wire needs images, cameras and body, plus wires or find")
    near = lambda p: (src.parent / p).resolve(strict=True)
    cams = read(near(spec["cameras"]))["cameras"]
    with np.load(near(spec["body"])) as z:
        body = Body(z["points"], z["tri"])
    drawn = {}
    for f in [spec["lines"]] if isinstance(spec.get("lines"), str) else spec.get("lines", []):
        drawn.update({n: np.asarray(P["points_mm"] if isinstance(P, dict) else P, float) for n, P in read(near(f)).items()})
    S = dict(body=body, file={}, dense={}, c={}, size={}, view={}, ids={}, scale={}, edge="step")
    for v, f in spec["images"].items():
        check(v in cams, f"{v} has no camera")
        S["view"][v], S["c"][v], S["size"][v] = View(v, cams[v], near(f)), pack(cams[v]), (cams[v]["width"], cams[v]["height"])
        S["file"][v] = near(f)
        S["scale"][v] = min(2.0, 2400 / max(S["size"][v]))
        S["ids"][v] = body.seen(S["c"][v], S["size"][v], S["scale"][v])
    eye = {v: -np.array(cv.Rodrigues(c[:3])[0]).T @ c[3:6] for v, c in S["c"].items()}
    issues, made, rows = [], {}, []
    jobs = []
    for name, w in spec.get("wires", {}).items():
        check(not set(w) - WIRE and w.get("photo") in S["c"] and len(w.get("clicks", [])) >= 2, f"{name}: a wire needs photo and at least two clicks")
        check(w.get("edge", "step") in ("step", "gap", "ridge", "none") and w.get("side", "paired") in ("paired", "one", "across"), f"{name}: edge is step, gap, ridge or none, side is paired, one or across")
        q, part = follow(S["view"][w["photo"]], S["file"][w["photo"]], w["clicks"], bool(w.get("closed")), w.get("edge", "step"), float(w.get("bow", 0.05)))
        jobs.append((name, w, q, part))
    if spec.get("find"):
        find = {} if spec["find"] is True else spec["find"]
        check(not set(find) - FIND, "find uses " + ", ".join(sorted(FIND)))
        for v in find.get("photos", list(S["c"])):
            box = find.get("box", {}).get(v, [0, 0, *S["size"][v]])
            k = max(24, int(0.022 * max(S["size"][v])))
            for i, q in enumerate(sorted(chains(S["view"][v], [int(x) for x in box], k), key=len, reverse=True)[: int(find.get("longest", 160))]):
                jobs.append((f"{v}#{i + 1}", dict(photo=v, auto=True), even(q, max(16, len(q) // 2)), 1.0))
    known = [P * m for n, P in drawn.items() for m in ([1, 1, 1], [1, -1, 1])]
    known = np.vstack([even(P, 160) for P in known]) if known else np.full((1, 3), 1e9)
    seen_marks = {}
    for name, w, q, part in jobs:
        v, auto = w["photo"], w.get("auto")
        S["edge"] = w.get("edge", "step").replace("none", "step")
        tol = 0.55 * S["view"][v].scale
        if w.get("shape") == "ellipse":
            line, corners, sizes = ellipse(q if part > 0.3 else np.array(w["clicks"], float)), 0, [5]
        else:
            line, corners, sizes = pieces(q, bool(w.get("closed")), float(w.get("corner_deg", 26)), tol, int(w.get("calm", 5)))
        line = even(line, int(np.clip(len(q), 24, 260)))
        side = w.get("side", "paired")
        also = {}
        for k, c in w.get("also", {}).items():
            check(k in S["c"] and k != v and len(c) >= 2, f"{name}: also holds other photos with at least two clicks each")
            also[k] = follow(S["view"][k], S["file"][k], c, bool(w.get("closed")), w.get("edge", "step"), float(w.get("bow", 0.05)))[0]
        got = lift(name, line, v, S, (1,) if side == "one" else (1, -1), float(w.get("inside_mm", w.get("depth", 60 if also else 0 if "inset_mm" in w else 0 if w.get("edge") == "none" else 18 if auto else 25))), w.get("views", ["*"]), float(w.get("inset_mm", 0)), also)
        if got is None:
            if not auto:
                flag(issues, "OFF_THE_BODY", name, "The clicks do not lie on the body in this photo.", "REVIEW")
            continue
        X, agree, moved, trusted = got
        good = [a for a in agree if a[1] < (1.2 if auto else 1.6)]
        long = float(np.linalg.norm(np.diff(X, axis=0), axis=1).sum())
        if auto:
            need = int((spec["find"] if isinstance(spec["find"], dict) else {}).get("views", 2))
            if len({a[0].split()[0] for a in good}) < need or long < float((spec["find"] if isinstance(spec["find"], dict) else {}).get("min_mm", 90)):
                continue
            home = np.median(distance(X[::3], known))
            if home < 9:
                continue
            if any(np.median(distance(X[::3], Y)) < 9 or np.median(distance(X[::3] * [1, -1, 1], Y)) < 9 for Y in seen_marks.values()):
                continue
        if side == "paired" and np.median(X[:, 1]) < 0:
            X = X * [1, -1, 1]
        seen_marks[name] = X
        made[name] = np.vstack([X, X[:1]]) if w.get("closed") else X
        rows.append(dict(line=name, photo=v, on_edge=round(part, 2), corners=corners, points_per_run=sizes, length_mm=round(long), agrees=[dict(photo=a, px_per_1000=round(e, 2)) for a, e in agree],
                         depth_moved_mm=round(moved, 1), side=side, free=bool({"inside_mm", "inset_mm", "also"} & set(w)), closed=bool(w.get("closed"))))  # fmt: skip
        if not auto:
            if part < 0.6:
                flag(issues, "EDGE_FAINT", name, "Little contrast along the way. Add a click where the line left the edge.", "REVIEW", on_edge=round(part, 2))
            if not trusted:
                flag(issues, "DEPTH_NOT_CORRECTED", name, "The other photos pulled the line far off the body, so it stays on the body.", "REVIEW")
            if not good:
                flag(issues, "ONE_PHOTO_ONLY", name, "No other photo confirms it. The depth is the depth of the present body.", "REVIEW")
    write(dst / "lines.json", {n: np.round(P, 3).tolist() for n, P in made.items()})
    sheets = []
    for v in S["c"]:
        want = [(r["line"], made[r["line"]], None) for r in rows if r["photo"] == v]
        if want:
            other = [("", P * [1, m, 1], (120, 120, 60)) for P in drawn.values() for m in (np.sign(eye[v][1]) or 1,)]
            side = {r["line"]: r["side"] for r in rows}
            want = [(n, P * [1, np.sign(eye[v][1]) or 1, 1] if side[n] == "paired" else P, c) for n, P, c in want]
            picture(S, v, other + want, dst / f"wire-{v}.jpg")
            sheets.append(f"wire-{v}.jpg")
    data = dict(status=result(issues), scope="Lines followed along photo edges, placed on the body and compared with the other photos.", issues=issues, wires=rows, ready_for_panel_trial=False,
                brief=dict(lines=len(rows), confirmed_by_other_photos=sum(any(a["px_per_1000"] < 1.6 for a in r["agrees"]) for r in rows), look_at=sheets[:3],
                           next="Name the wanted ones and add them to the lines of live"))  # fmt: skip
    write(dst / "report.json", data)
    return data
