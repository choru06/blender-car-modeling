"""Draw the car like a CAD drawing: every line is a chain of simple runs that meet in rounded corners.

All photos, all cameras and all lines are solved together. A camera is held by thousands of edge samples instead of
a few clicked points, and a line is held by every photo that shows it.
"""

import json
from pathlib import Path
import cv2 as cv
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation
from quality import check, flag, read, result, write
from snap import View, basis, trace

FIELDS = {"images", "cameras", "lines", "clicks", "points", "joins", "known", "hold_cameras", "window_px", "previous", "rounding"}
LINE = {"runs", "edge", "closed", "across", "calm", "start_mm", "family", "type"}
EDGES = ("step", "gap", "ridge", "none")
SIGMA = 0.7  # px of a 1000 px wide picture
TRIMS = np.r_[2, 4, 7, 10, 14, 19, 25, 32, 40, 50, 62, 76, 92, 110, 132, 160, 190, 230]


def even(P, n):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    return np.stack([np.interp(np.linspace(0, s[-1], n), s, c) for c in P.T], 1)


def spread(k, n=49):
    return basis(k, np.linspace(0, 1, n))


def cross(C, q, n):
    """Signed distance from edge samples to a drawn curve along the edge normal. Ends run on straight."""
    a, b = C[:-1], C[1:]
    T = np.stack([n[:, 1], -n[:, 0]], 1)
    ua, ub = a[None] - q[:, None], b[None] - q[:, None]
    ta, tb = (ua * T[:, None]).sum(2), (ub * T[:, None]).sum(2)
    da, db = (ua * n[:, None]).sum(2), (ub * n[:, None]).sum(2)
    gap = np.where(np.abs(tb - ta) > 1e-9, tb - ta, 1)
    f = np.where(np.abs(tb - ta) > 1e-9, -ta / gap, 1)
    lo, hi = np.zeros(f.shape), np.ones(f.shape)
    lo[:, 0], hi[:, -1] = -1e3, 1e3
    L = np.linalg.norm(b - a, axis=1) + 1e-9
    over = np.zeros(f.shape)
    over[:, 0] = np.maximum(0, -f[:, 0]) * L[0]
    over[:, -1] += np.maximum(0, f[:, -1] - 1) * L[-1]
    d = da + f * (db - da)
    g = np.where((f >= lo) & (f <= hi), np.abs(d) + 0.3 * over, 1e9)
    j, r = g.argmin(1), np.arange(len(q))
    out, bad = d[r, j], g[r, j] > 1e8
    if bad.any():
        near = np.linalg.norm(q[bad][:, None] - C[None], axis=2).argmin(1)
        out[bad] = ((C[near] - q[bad]) * n[bad]).sum(1)
    return out


def pack(cam):
    """nine numbers: turn, place in metres, log focal by width, centre shift"""
    w = max(cam["width"], cam["height"])
    M = np.array(cam["matrix_world"], float)
    R = np.diag([1, -1, -1]) @ M[:3, :3].T
    pp = cam.get("principal", [cam["width"] / 2, cam["height"] / 2])
    return np.r_[Rotation.from_matrix(R).as_rotvec(), -R @ M[:3, 3], np.log(cam["f_px"] / w),
                 (pp[0] - cam["width"] / 2) / w, (pp[1] - cam["height"] / 2) / w]  # fmt: skip


def unpack(c, size):
    w = max(size)
    R = Rotation.from_rotvec(c[:3]).as_matrix()
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R.T @ np.diag([1, -1, -1]), -R.T @ c[3:6]
    return dict(width=int(size[0]), height=int(size[1]), f_px=float(np.exp(c[6]) * w),
                principal=[float(size[0] / 2 + c[7] * w), float(size[1] / 2 + c[8] * w)], matrix_world=M.tolist())  # fmt: skip


def shoot(c, size, X):
    Y = Rotation.from_rotvec(c[:3]).apply(X) + c[3:6] * 1000
    w = max(size)
    return Y[:, :2] / Y[:, 2:] * np.exp(c[6]) * w + [size[0] / 2 + c[7] * w, size[1] / 2 + c[8] * w]


class Net:
    def __init__(self, spec, folder):
        cams = spec["cameras"]
        cams = read((folder / cams).resolve(strict=True))["cameras"] if isinstance(cams, str) else cams
        self.views = [v for v in spec["images"]]
        check(len(self.views) >= 2 and all(v in cams for v in self.views), "Each of at least two images needs a start camera")
        self.size, self.im, self.c = [], [], []
        for v in self.views:
            view = View(v, cams[v], (folder / spec["images"][v]).resolve(strict=True))
            flipped = View.__new__(View)
            flipped.im, flipped.soft, flipped.scale = 255 - view.im, 255 - view.soft, view.scale
            view.flipped = flipped
            self.im.append(view)
            self.size.append((cams[v]["width"], cams[v]["height"]))
            self.c.append(pack(cams[v]))
        self.c = np.array(self.c)
        eye = [-(Rotation.from_rotvec(c[:3]).as_matrix().T @ c[3:6]) for c in self.c]
        self.near = [1 if e[1] >= 0 else -1 for e in eye]
        # From straight ahead or behind nobody can tell a near side. There the car's own left and right count.
        self.plain = [abs(e[1]) > 0.12 * np.linalg.norm(e) for e in eye]
        self.sc = np.array([max(s) / 1000 for s in self.size])
        self.lines, self.off, self.ix, n = {}, {}, {}, 0
        for name, d in spec["lines"].items():
            check(not set(d) - LINE and d.get("runs"), f"{name}: use " + ", ".join(sorted(LINE)))
            check(all(isinstance(k, int) and 2 <= k <= 9 for k in d["runs"]), f"{name}: runs are point counts from 2 (straight) to 9")
            check(d.get("edge", "step") in EDGES, f"{name}: edge is " + ", ".join(EDGES))
            check(d.get("across") in (None, "start", "end", "both"), f"{name}: across is start, end or both")
            m = sum(k - 1 for k in d["runs"]) + (0 if d.get("closed") else 1)
            self.lines[name], self.off[name], self.ix[name], a = dict(d, n=m), n, [], 0
            for k in d["runs"]:
                self.ix[name].append([(a + i) % m if d.get("closed") else a + i for i in range(k)])
                a += k - 1
            n += m
        self.n, self.obs, self.window = n, [], float(spec.get("window_px", 3))
        for v, rows in spec["clicks"].items():
            check(v in self.views, f"clicks: {v} has no image")
            for key, pts in rows.items():
                for p in pts if np.ndim(pts[0][0]) else [pts]:
                    self.obs.append(self.read(key, self.views.index(v), np.array(p, float)))
        for name, d in self.lines.items():
            seen = {o["r"] for o in self.obs if o["l"] == name}
            check(len(seen) == len(d["runs"]) or d.get("start_mm"), f"{name}: click every run at least once, or give start_mm")
        self.names = list(spec.get("points", {}))
        self.pts, self.marks, self.facts = [], [], []
        for i, name in enumerate(self.names):
            q = spec["points"][name]
            check(set(q) <= {"start_mm", "clicks", "known"} and len(q.get("start_mm", [])) == 3, f"{name}: points need start_mm and clicks")
            self.pts.append(q["start_mm"])
            for key, uv in q.get("clicks", {}).items():
                v, _, side = key.partition(" ")
                k = self.views.index(v)
                self.marks.append((i, k, 0 if side == "middle" else self.side(side, k, name) * self.near[k], np.array(uv, float)))
            for axis, (value, sigma) in q.get("known", {}).items():
                self.facts.append((i, "xyz".index(axis), float(value), float(sigma)))
        self.pts = np.array(self.pts, float).reshape(-1, 3)
        self.known = [(self.off[n] + (i % self.lines[n]["n"]), "xyz".index(a), float(v), float(s)) for n, i, a, v, s, *_ in spec.get("known", [])]
        self.joins = [(self.place(a), b, float(s)) for a, b, s in spec.get("joins", [])]

    def side(self, word, i, where):
        """1 is the near side of this photo, -1 the far one"""
        check(word in ("", "near", "far", "left", "right"), f"{where}: use near, far, left, right or middle")
        if word in ("left", "right"):
            return self.near[i] * (1 if word == "right" else -1)
        check(self.plain[i], f"{where} in {self.views[i]}: this photo looks along the car. Write left or right of the car instead of near and far.")
        return -1 if word == "far" else 1

    def place(self, text):
        name, _, end = text.partition("@")
        check(name in self.lines and end in ("start", "end"), f"{text}: write Line@start or Line@end")
        return self.off[name] + (0 if end == "start" else self.lines[name]["n"] - 1)

    def read(self, key, i, p):
        """'Fog.2 far part': run, side of the car, and part when the picture cuts the run off"""
        name, *words = key.split()
        name, _, r = name.rpartition(".")
        check(name in self.lines and r.isdigit() and int(r) < len(self.lines[name]["runs"]), f"{key}: write Line.0 for the first run")
        check(set(words) <= {"near", "far", "left", "right", "both", "part"} and len(p) >= 2, f"{key}: near, far, left, right, both or part, and at least two clicks")
        d = self.lines[name]
        side = [1, -1] if "both" in words else [self.side(next((w for w in words if w != "part"), ""), i, key)]
        o = dict(l=name, r=int(r), v=i, s=side, cut="part" in words, p=p, key=key)
        self.take(o, p, self.window)
        o["w"] = 1.0 if o["snapped"] else 0.45
        return o

    def take(self, o, P, wide):
        """Move rough clicks onto the edge. Without a clear edge the clicks themselves count, but less."""
        edge = self.lines[o["l"]].get("edge", "step")
        q = P
        if 2 < len(P) < 30:
            from scipy.interpolate import PchipInterpolator

            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            q = np.stack([PchipInterpolator(s, c)(np.linspace(0, s[-1], max(20, int(s[-1] / 4)))) for c in P.T], 1)
        elif len(P) == 2:
            q = even(P, 24)
        im = self.im[o["v"]]
        got = None if edge == "none" else trace(im.flipped if edge == "ridge" else im, q, dict(edge="gap" if edge in ("gap", "ridge") else "step"), wide)
        o["snapped"] = got is not None
        if got is None:
            i = np.linspace(0, len(q) - 1, min(len(q), max(6, len(P)))).astype(int)
            d = np.gradient(q, axis=0)
            d /= np.linalg.norm(d, axis=1)[:, None] + 1e-9
            o["q"], o["n"] = q[i], np.stack([-d[i, 1], d[i, 0]], 1)
        else:
            i = np.unique(np.linspace(0, len(got["q"]) - 1, min(len(got["q"]), 26)).astype(int))
            o["q"], o["n"] = got["q"][i], got["n"][i]
        return o["snapped"]

    def ids(self, o):
        return self.off[o["l"]] + np.array(self.ix[o["l"]][o["r"]])

    def seen(self, o, P, c, sg):
        return shoot(c, self.size[o["v"]], P * [1, sg * self.near[o["v"]], 1])

    def miss(self, o, P, c):
        """px of a 1000 px picture for each edge sample"""
        C, best = spread(len(P)) @ P, None
        for sg in o["s"]:
            d = cross(self.seen(o, C, c, sg), o["q"], o["n"])
            best = d if best is None else np.where(np.abs(d) < np.abs(best), d, best)
        return best / self.sc[o["v"]]

    def rows(self, o, P, c):
        r = np.clip(self.miss(o, P, c) / SIGMA, -60, 60) * o["w"] * np.sqrt(12 / len(o["q"]))
        if o["cut"]:
            return r
        # The ends of a run are only loosely known, but they must not slide away.
        g = o["p"][-1] - o["p"][0]
        g /= np.linalg.norm(g) + 1e-9
        E = np.vstack([self.seen(o, P[[0, -1]], c, sg) for sg in o["s"]]) @ g
        t = o["p"] @ g
        return np.r_[r, np.array([E.max() - t.max(), E.min() - t.min()]) / self.sc[o["v"]] / 6]

    def start(self, previous):
        """First guess: the clicked rays meet a rough body of the size the points or cameras suggest."""
        X, done = np.zeros((self.n, 3)), np.zeros(self.n, bool)
        for name, d in self.lines.items():
            i = slice(self.off[name], self.off[name] + d["n"])
            old = previous.get(name)
            if old is not None and np.shape(old) == (d["n"], 3):
                X[i], done[i] = old, True
            elif d.get("start_mm"):
                X[i], done[i] = even(np.array(d["start_mm"], float), d["n"]), True
        half = np.array([2130.0, 905.0, 860.0])
        for name, d in self.lines.items():
            if done[self.off[name]]:
                continue
            got = np.zeros(d["n"], bool)
            for r, k in enumerate(d["runs"]):
                o = max((o for o in self.obs if o["l"] == name and o["r"] == r), key=lambda o: (o["s"] != [-1], not o["cut"], len(o["p"])))
                c, (w, h), L = self.c[o["v"]], self.size[o["v"]], max(self.size[o["v"]])
                R = Rotation.from_rotvec(c[:3]).as_matrix()
                eye, H = -R.T @ c[3:6] * 1000, []
                for p in even(o["p"], 21):
                    ray = R.T @ np.r_[(p - [w / 2 + c[7] * L, h / 2 + c[8] * L]) / np.exp(c[6]) / L, 1]
                    ray /= np.linalg.norm(ray)
                    t = np.linspace(300, np.linalg.norm(eye) + 4000, 20000)
                    g = (np.abs((eye + t[:, None] * ray - [0, 0, 750]) / half) ** 4).sum(1)
                    H.append(eye + t[int(np.argmax(g < 1)) if (g < 1).any() else int(g.argmin())] * ray)
                H = np.array(H)
                H[:, 1] *= self.near[o["v"]] * o["s"][0]
                if len(o["s"]) == 2:
                    H = H[np.argsort(H[:, 1])]
                    y = np.linspace(0, max(-H[0, 1], H[-1, 1]), k)
                    y = y[::-1] if d.get("across") in ("end", "both") and r == len(d["runs"]) - 1 else y
                    Q = np.stack([np.interp(y, H[:, 1], H[:, 0]), y, np.interp(y, H[:, 1], H[:, 2])], 1)
                else:
                    Q = H[np.linspace(0, 20, k).astype(int)]
                for j, q in zip(self.ix[name][r], Q):
                    i = self.off[name] + j
                    X[i], got[j] = (X[i] + q) / 2 if got[j] else q, True
        return X


def solve(net, X, rounds, hold, trust=1.0, spread_of=False):
    """Levenberg steps on all cameras, points and lines at once"""
    nc, nv, np_ = 9, len(net.views), len(net.pts)
    F, G = nv * nc, nv * nc + 3 * np_
    size = G + 3 * net.n
    c0, X0, P0 = net.c.copy(), X.copy(), net.pts.copy()
    free = np.ones(size, bool)
    if hold:
        free[:F] = False

    def system(c, P, X, slope=True):
        res, I, J, V, at = [], [], [], [], 0

        def add(r, w, cols, D):
            nonlocal at
            r = np.atleast_1d(r)
            res.append(r * w)
            if slope:
                a, b = np.meshgrid(np.arange(len(r)) + at, cols, indexing="ij")
                I.append(a.ravel()), J.append(b.ravel()), V.append((D * np.reshape(w, (-1, 1))).ravel())
            at += len(r)

        soft = lambda r: np.where(np.abs(r) < 2, 1, np.sqrt(2 / np.maximum(np.abs(r), 1e-9)))
        for i, k, side, uv in net.marks:
            f = lambda cc, p: (shoot(cc, net.size[k], (p * [1, side, 1])[None])[0] - uv) / net.sc[k] * trust
            r = f(c[k], P[i])
            w = np.full(2, float(soft(np.array([np.linalg.norm(r)]))[0]))
            D = np.zeros((2, 12))
            if slope:
                for a in range(9):
                    e = np.zeros(9)
                    e[a] = 1e-6
                    D[:, a] = (f(c[k] + e, P[i]) - r) / 1e-6
                for a in range(3):
                    e = np.zeros(3)
                    e[a] = 0.01
                    D[:, 9 + a] = (f(c[k], P[i] + e) - r) / 1e-4
            add(r, w, np.r_[k * nc + np.arange(9), F + 3 * i + np.arange(3)], D)
        for o in net.obs:
            ids, k = net.ids(o), o["v"]
            Q = X[ids]
            r = net.rows(o, Q, c[k])
            D = np.zeros((len(r), 9 + 3 * len(ids)))
            if slope:
                if not hold:
                    for a in range(9):
                        e = np.zeros(9)
                        e[a] = 1e-6
                        D[:, a] = (net.rows(o, Q, c[k] + e) - r) / 1e-6
                for a in range(len(ids)):
                    for b in range(3):
                        q = Q.copy()
                        q[a, b] += 0.02
                        D[:, 9 + 3 * a + b] = (net.rows(o, q, c[k]) - r) / 2e-4
            add(r, soft(r), np.r_[k * nc + np.arange(9), (G + 3 * ids[:, None] + np.arange(3)).ravel()], D)

        def say(r, cols, vals):
            add(np.array([float(r)]), np.ones(1), np.asarray(cols), np.reshape(vals, (1, -1)))

        for i, a, value, s in net.facts:
            say((P[i, a] - value) / s, [F + 3 * i + a], [100 / s])
        for i in range(np_):
            for a in range(3):
                say((P[i, a] - P0[i, a]) / 600, [F + 3 * i + a], [100 / 600])
        for k in range(nv):
            for a, s in [*[(a, 0.2) for a in range(3)], *[(a, 0.15 * np.linalg.norm(c0[k, 3:6])) for a in (3, 4, 5)], (6, 0.6), (7, 0.05), (8, 0.05)]:
                base = 0 if a > 6 else c0[k, a]
                say((c[k, a] - base) / s, [k * nc + a], [1 / s])
        for i, a, value, s in net.known:
            say((X[i, a] - value) / s, [G + 3 * i + a], [100 / s])
        for i in range(net.n):
            for a in range(3):
                say((X[i, a] - X0[i, a]) / 250, [G + 3 * i + a], [100 / 250])
        for name, d in net.lines.items():
            for r, k in enumerate(d["runs"]):
                ids = net.off[name] + np.array(net.ix[name][r])
                s = d.get("calm", 0.12) * (np.linalg.norm(X[ids[-1]] - X[ids[0]]) + 1) / (k - 1)
                for a in range(1, k - 1):  # almost straight unless the photos bend it
                    for b in range(3):
                        say((X[ids[a - 1], b] - 2 * X[ids[a], b] + X[ids[a + 1], b]) / s, G + 3 * ids[[a - 1, a, a + 1]] + b, np.array([100, -200, 100]) / s)
                for end, e, n in (("start", 0, 1), ("end", -1, -2)):
                    if d.get("across") in (end, "both") and r == (0 if end == "start" else len(d["runs"]) - 1):
                        say(X[ids[e], 1] / 0.2, [G + 3 * ids[e] + 1], [500])
                        for b in (0, 2) if k > 2 else ():
                            say((X[ids[n], b] - X[ids[e], b]) / 0.5, [G + 3 * ids[e] + b, G + 3 * ids[n] + b], [-200, 200])
        for i, to, s in net.joins:
            if "@" in to:
                j = net.place(to)
                for b in range(3):
                    say((X[i, b] - X[j, b]) / s, [G + 3 * i + b, G + 3 * j + b], [100 / s, -100 / s])
                continue
            name, _, r = to.rpartition(".")
            check(name in net.lines, f"joins: {to} is no run or end")
            ids = net.off[name] + np.array(net.ix[name][int(r)])
            B = spread(len(ids), 201)
            w = B[np.linalg.norm(B @ X[ids] - X[i], axis=1).argmin()]
            for b in range(3):
                say((X[i, b] - w @ X[ids, b]) / s, np.r_[G + 3 * i + b, G + 3 * ids + b], np.r_[100 / s, -w * 100 / s])
        r = np.concatenate(res)
        return (r, coo_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (at, size)).tocsr()) if slope else r

    split = lambda z: (z[:F].reshape(-1, nc), z[F:G].reshape(-1, 3) * 100, z[G:].reshape(-1, 3) * 100)
    z, lam = np.r_[net.c.ravel(), net.pts.ravel() / 100, X.ravel() / 100], 1e-3
    for _ in range(rounds):
        r, J = system(*split(z))
        J = J[:, np.flatnonzero(free)]
        cost, A, g, better = (r**2).sum(), (J.T @ J).tocsc(), J.T @ r, False
        for _ in range(6):
            y = z.copy()
            y[free] -= splu((A + diags(lam * (A.diagonal() + 1e-6))).tocsc()).solve(g)
            new = (system(*split(y), slope=False) ** 2).sum()
            if np.isfinite(new) and new < cost * 1.0005:
                better, z, lam = new < cost * (1 - 1e-4), y, max(lam / 5, 1e-7)
                break
            lam *= 8
        if not better:
            break
    net.c, net.pts, X = split(z)
    if spread_of:  # how far each control point could move without the photos noticing
        _, J = system(*split(z))
        J = J[:, np.flatnonzero(free)]
        C = np.linalg.inv((J.T @ J).toarray() + 1e-9 * np.eye(int(free.sum())))
        C = C[-3 * net.n :, -3 * net.n :].reshape(net.n, 3, net.n, 3)
        net.loose = np.zeros((net.n, 3))
        for name, d in net.lines.items():
            for ids in [net.off[name] + np.array(i) for i in net.ix[name]]:
                t = np.gradient(X[ids], axis=0)
                t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9
                for i, u in zip(ids, t):  # sliding along the line itself changes nothing
                    A = np.eye(3) - np.outer(u, u)
                    w, V = np.linalg.eigh(A @ C[i, :, i] @ A)
                    m = V[:, -1] * np.sqrt(max(w[-1], 0)) * 100
                    if np.linalg.norm(m) > np.linalg.norm(net.loose[i]):
                        net.loose[i] = np.abs(m)
    return X


def errors(net, X):
    return [float(np.sqrt(np.mean(net.miss(o, X[net.ids(o)], net.c[o["v"]]) ** 2))) for o in net.obs]


def tidy(net, X):
    """A reading that disagrees with all others of the same run was misread. The photo is asked again without it."""
    e, groups = errors(net, X), {}
    for j, o in enumerate(net.obs):
        groups.setdefault((o["l"], o["r"]), []).append(j)
    bad = []
    for js in groups.values():
        if len(js) >= 3:
            m = np.median([e[j] for j in js])
            bad += [j for j in js if e[j] > max(2.2, 3 * m)]
    out = [dict(line=net.obs[j]["key"], view=net.views[net.obs[j]["v"]], px=round(e[j], 1)) for j in bad]
    net.obs = [o for j, o in enumerate(net.obs) if j not in bad]
    return out


def again(net, X, wide):
    """Read the edges once more from where the drawing now lies"""
    lost = 0
    for o in net.obs:
        P, best = X[net.ids(o)], None
        for sg in o["s"]:
            p = net.seen(o, spread(len(P), 121) @ P, net.c[o["v"]], sg)
            g = o["p"][-1] - o["p"][0]
            u, t = p @ g, o["p"] @ g
            k = np.flatnonzero((u >= t.min()) & (u <= t.max())) if len(o["s"]) == 2 or not o["cut"] else np.arange(
                *sorted(np.linalg.norm(p[:, None] - o["p"][[0, -1]][None], axis=2).argmin(0)))  # fmt: skip
            if len(k) < 8:
                continue
            old = {n: o[n] for n in ("q", "n")}
            if net.take(o, p[k[0] : k[-1] + 1], wide):
                best = (np.vstack([best[0], o["q"]]), np.vstack([best[1], o["n"]])) if best else (o["q"], o["n"])
            o.update(old)
        if best is None:
            o["w"], lost = 0.3, lost + 1
        else:
            i = np.unique(np.linspace(0, len(best[0]) - 1, min(30, len(best[0]))).astype(int))
            o["q"], o["n"], o["w"], o["snapped"] = best[0][i], best[1][i], 1.0, True
    return lost


def sampled(P, n=240):
    C = spread(len(P), n) @ P
    return C, np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]


def at(C, s, d):
    return np.array([np.interp(d, s, c) for c in C.T]).T


def blend(A, sa, B, sb, da, db, n=25):
    """A rounded corner: leaves one run da before the corner and enters the next db behind it, tangent at both ends"""
    p, q = at(A, sa, sa[-1] - da), at(B, sb, db)
    ta, tb = at(A, sa, sa[-1] - da + 1) - at(A, sa, sa[-1] - da - 1), at(B, sb, db + 1) - at(B, sb, max(db - 1, 0))
    ta, tb = ta / (np.linalg.norm(ta) + 1e-9), tb / (np.linalg.norm(tb) + 1e-9)
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 3 * p + 3 * t * (1 - t) ** 2 * (p + ta * da * 0.58) + 3 * t * t * (1 - t) * (q - tb * db * 0.58) + t**3 * q


def pairs(d):
    k = len(d["runs"])
    return [(r, (r + 1) % k) for r in range(k if d.get("closed") else k - 1)]


def rounds(net, X, given):
    """Follow the real edge through each corner in every photo, then take the rounding that fits all of them."""
    out, have = {}, {(o["l"], o["r"], o["v"], sg) for o in net.obs for sg in o["s"]}
    for name, d in net.lines.items():
        out[name] = []
        for no, (a, b) in enumerate(pairs(d)):
            A, sa = sampled(X[net.off[name] + np.array(net.ix[name][a])])
            B, sb = sampled(X[net.off[name] + np.array(net.ix[name][b])])
            la, lb = sa[-1], sb[-1]
            u, v = A[-1] - A[-8], B[7] - B[0]
            turn = float(np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))))
            own = (given.get(name) or [None] * 99)[no]
            if own is not None:
                out[name].append(dict(trim_mm=[float(own)] * 2 if np.isscalar(own) else [float(x) for x in own], turn_deg=round(turn), photos=0, source="given"))
                continue
            ga, gb = (TRIMS[TRIMS <= max(0.47 * L, 5)] for L in (la, lb))
            wa, wb = min(0.6 * la, 250), min(0.6 * lb, 250)

            def path(da, db):
                head = at(A, sa, la - np.linspace(max(wa, da + 1), da, 10)[:-1])
                return np.vstack([head, blend(A, sa, B, sb, da, db, 17), at(B, sb, np.linspace(db, max(wb, db + 1), 10)[1:])])

            seen = []
            for i in range(len(net.views)):
                for sg in (1, -1):
                    if (name, a, i, sg) not in have or (name, b, i, sg) not in have:
                        continue
                    see, best = lambda E, i=i, sg=sg: net.seen(dict(v=i), E, net.c[i], sg), None
                    for g in (12, 30, 60, 110, 170):
                        if g > 0.47 * max(la, lb):
                            break
                        P = see(path(min(g, 0.47 * la), min(g, 0.47 * lb)))
                        got = trace(net.im[i], P, dict(edge="gap" if d.get("edge") == "gap" else "step"), 2.5)
                        if got is None or ((got["t"] > 0.2) & (got["t"] < 0.8)).sum() < 6:
                            continue
                        score = got["part"] - 0.12 * np.mean(np.abs(np.diff(cross(P, got["q"], got["n"]))))
                        if best is None or score > best[0]:
                            best = (score, got)
                    if best and best[1]["part"] > 0.7:
                        seen.append((see, best[1]["q"], best[1]["n"], net.sc[i]))
            if not seen:
                t = [float(min(12, 0.4 * la)), float(min(12, 0.4 * lb))]
                out[name].append(dict(trim_mm=t, turn_deg=round(turn), photos=0, source="assumed"))
                continue
            M = np.zeros((len(ga), len(gb)))
            for x, da in enumerate(ga):
                for y, db in enumerate(gb):
                    E = path(da, db)
                    gap = [min(np.mean(np.minimum(np.abs(cross(see(E), q, n)), 6 * s)) / s, 4) for see, q, n, s in seen]
                    M[x, y] = np.mean(gap) + 0.03 * abs(np.log(da / db))
            x, y = np.unravel_index(M.argmin(), M.shape)
            out[name].append(dict(trim_mm=[float(ga[x]), float(gb[y])], turn_deg=round(turn), photos=len(seen), px=round(float(M.min()), 2), source="measured"))
    return out


def curves(net, X, corner):
    """Runs with their half of each rounded corner. Two runs share the middle of the corner."""
    out = {}
    for name, d in net.lines.items():
        R = [sampled(X[net.off[name] + np.array(i)]) for i in net.ix[name]]
        if len(R) == 1:
            out[name] = R[0][0]
            continue
        cut = {}
        for (a, b), row in zip(pairs(d), corner[name]):
            da, db = min(row["trim_mm"][0], 0.46 * R[a][1][-1]), min(row["trim_mm"][1], 0.46 * R[b][1][-1])
            cut[a] = (da, db, blend(*R[a], *R[b], da, db, 41))
        for r, (C, s) in enumerate(R):
            lo, hi, pre, post = 0, s[-1], [], []
            before = (r - 1) % len(R) if d.get("closed") else r - 1
            if before in cut and (d.get("closed") or r):
                lo, pre = cut[before][1], [cut[before][2][20:]]
            if r in cut:
                hi, post = s[-1] - cut[r][0], [cut[r][2][:21]]
            P = np.vstack([*pre, at(C, s, np.linspace(lo, hi, 80)), *post])
            out[f"{name}_{r}"] = P[np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 0.3]]
    return out


def sheets(net, C, folder):
    names = []
    for i, v in enumerate(net.views):
        im = cv.cvtColor(net.im[i].im.astype(np.uint8), cv.COLOR_GRAY2BGR)
        f = max(1.0, 2400 / max(im.shape))
        im = cv.resize(im, None, fx=f, fy=f, interpolation=cv.INTER_CUBIC)
        used = {(o["l"], sg) for o in net.obs if o["v"] == i for sg in o["s"]}
        for n, X in C.items():
            base = n if n in net.lines else n.rsplit("_", 1)[0]
            for sg in (1, -1):
                if (base, sg) not in used:
                    continue
                p = (net.seen(dict(v=i), X, net.c[i], sg) + 0.5) * f
                cv.polylines(im, [np.round(p * 16).astype(int).reshape(-1, 1, 2)], False, (0, 235, 255), 1, cv.LINE_AA, 4)
                if sg == 1:
                    cv.putText(im, n, tuple(int(x) for x in p[len(p) // 3] + [4, -4]), 0, 0.4, (255, 60, 255), 1, cv.LINE_AA)
        names.append(f"trace-{v}.jpg")
        cv.imencode(".jpg", im, [1, 90])[1].tofile(str(folder / names[-1]))
    return names


def run(src, dst):
    spec = read(src)
    check(not set(spec) - FIELDS and spec.get("images") and spec.get("lines") and spec.get("clicks"), "trace needs images, cameras, lines and clicks")
    net = Net(spec, src.parent)
    issues, assumed = [], []
    old = read((src.parent / spec["previous"]).resolve(strict=True))["control"] if spec.get("previous") else {}
    hold = bool(spec.get("hold_cameras"))
    c0 = net.c.copy()
    X = solve(net, net.start(old), 14, True)
    if not hold:
        X = solve(net, X, 12, False)
    misread = tidy(net, X)
    lost = 0
    for wide in (3.0, 2.0, 1.6):
        lost = again(net, X, wide)
        X = solve(net, X, 8, hold, 0.5, wide < 2)
    e = errors(net, X)
    groups = {}
    for x, o in zip(e, net.obs):
        groups.setdefault(o["l"], []).append((x, o))
    for name, rows in groups.items():
        worst = max(rows, key=lambda r: r[0])
        photos = {o["v"] for _, o in rows}
        if len(photos) < 2:
            flag(issues, "ONE_PHOTO_ONLY", name, "One picture cannot say how deep a line lies. Find a second one.", "REVIEW")
        if worst[0] > 2.5:
            flag(issues, "LINE_OFF_EDGE", name, "The drawing leaves the edge here. Check the clicks, or give the run one more point.", "REVIEW",
                 view=net.views[worst[1]["v"]], run=worst[1]["r"], px_per_1000=round(worst[0], 2))  # fmt: skip
    for v in net.views:
        n = sum(m["view"] == v for m in misread)
        if n > 3 and n > 0.35 * (n + sum(net.views[o["v"]] == v for o in net.obs)):
            flag(issues, "CAMERA_LOST", v, "Most lines of this photo disagree with all other photos. Left and right are swapped or the start camera is wrong.", dropped=n)
    for name, d in net.lines.items():
        L = net.loose[net.off[name] : net.off[name] + d["n"]]
        far = np.linalg.norm(L, axis=1)
        if far.max() > 15:
            i = int(far.argmax())
            a = int(L[i].argmax())
            flag(issues, "DEPTH_UNSURE", name, "The photos hardly see this direction. Add a photo from another height or side, or set known.", "REVIEW",
                 point=i, axis="xyz"[a], could_move_mm=round(float(far.max())))  # fmt: skip
    corner = rounds(net, X, spec.get("rounding", {}))
    for name, rows in corner.items():
        for k, r in enumerate(rows):
            if r["source"] == "assumed":
                flag(assumed, "ROUNDING_ASSUMED", f"{name} corner {k + 1}", "No photo shows this corner clearly.", "REVIEW")
    C = curves(net, X, corner)
    control = {n: X[net.off[n] : net.off[n] + d["n"]].tolist() for n, d in net.lines.items()}
    cams = {v: unpack(c, s) for v, c, s in zip(net.views, net.c, net.size)}
    own = lambda n: net.lines.get(n) or net.lines[n.rsplit("_", 1)[0]]
    paths = [dict(id=n, family=own(n).get("family", "body"),
                  type=own(n).get("type", "hard_edge"), side="paired", mirror=True, marks_mm=np.round(P, 3).tolist(),
                  source="trace, all photos solved together") for n, P in C.items()]  # fmt: skip
    write(dst / "lines.json", {n: np.round(P, 3).tolist() for n, P in C.items()})
    write(dst / "request.json", dict(cameras=cams, paths=paths))
    write(dst / "control.json", dict(control=control, corners=corner, cameras=cams, points={n: p.tolist() for n, p in zip(net.names, net.pts)}))
    moved = np.linalg.norm(net.c[:, 3:6] - c0[:, 3:6], axis=1) * 1000
    data = dict(
        status=result(issues), scope="Cameras and lines solved together. Small corners and end points without a photo are listed under assumed.",
        issues=issues, assumed=assumed, misread=misread, corners=corner,
        cameras={v: dict(focal_by_width=round(float(np.exp(c[6])), 3), centre_shift=c[7:9].round(3).tolist(), moved_mm=round(float(m))) for v, c, m in zip(net.views, net.c, moved)},
        readings=[dict(line=o["key"], view=net.views[o["v"]], px_per_1000=round(x, 2), on_edge=o["snapped"]) for x, o in zip(e, net.obs)], ready_for_panel_trial=False,
        brief=dict(lines=len(net.lines), readings=len(net.obs), median_px_per_1000=round(float(np.median(e)), 2), p90_px_per_1000=round(float(np.percentile(e, 90)), 2),
                   without_clear_edge=lost, misread=len(misread), corners_measured=sum(r["source"] == "measured" for q in corner.values() for r in q),
                   corners_assumed=len(assumed), look_at=sheets(net, C, dst)[0], next="live with lines.json"),
    )  # fmt: skip
    write(dst / "report.json", data)
    return data
