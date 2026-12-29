"""A whole car from photos and a few dozen named places. The neutral car of seed is bent as calmly as possible until it lies on the photos, and the
cameras are found in the same go. Nobody draws a line for that, nobody plans a panel.

fit.json: {"seed": "seed", "photos": {"P1": {"image": "a.jpg", "side": "right", "marks": {"ho": [812, 402], "wf": [640, 655], "left:hi": [300, 410]}}},
           "lens": {"P3": 2400}, "edges": true}
Names are those of nodes.png, and wf, wr for the wheel centres. side: the side of the car, as its driver sees it, that this photo shows; a mark on the
other one is written "left:name" or "right:name". edges: afterwards the lines look for their edges in all photos by themselves."""

from fnmatch import fnmatchcase
import json
import os
from pathlib import Path

import cv2
import numpy as np

import blueprint
import edit
import law
import rules
from rules import HELP
from quality import check, flag, read, result, write

NC = 9  # numbers of a camera
LEAST = 24.0  # mm between two lines of a panel that do not meet
TAUT = 5.0  # mm a line of the first draft may leave its reading to run straight or in one bow. Its places are known to a centimetre or two
TOPS = {"awf": "ArchF", "awr": "ArchR"}  # the highest point of a wheel opening is no corner of a panel, but anybody can click it
LEFT = -1  # the nose looks to -X and up is +Z, so the driver's left hand is at -Y


# ---------------------------------------------------------------------------------------------------------------------------------- cameras
def turn(r):
    return cv2.Rodrigues(np.asarray(r, float).reshape(3, 1))[0]


def shoot(cam, P, size):
    """cam: rotation vector, place of the eye in metres, log of the focal length in picture widths, and how far the picture was cut off centre"""
    q = (np.asarray(P, float) / 1000 - cam[3:6]) @ turn(cam[:3]).T
    f = np.exp(cam[6]) * size[0]
    z = np.maximum(q[:, 2], 1e-3)
    return np.stack([size[0] * (0.5 + cam[7]) + f * q[:, 0] / z, size[1] / 2 + size[0] * cam[8] + f * q[:, 1] / z], 1)


def as_world(cam, size):
    R = turn(cam[:3])
    M = np.eye(4)
    M[:3, :3] = R.T @ np.diag([1.0, -1, -1])
    M[:3, 3] = cam[3:6]
    return dict(width=int(size[0]), height=int(size[1]), f_px=float(np.exp(cam[6]) * size[0]), principal=[float(size[0] * (0.5 + cam[7])), float(size[1] / 2 + size[0] * cam[8])], matrix_world=M.tolist())


def from_world(c):
    M = np.array(c["matrix_world"], float)
    R = (M[:3, :3] @ np.diag([1.0, -1, -1])).T
    p = c.get("principal", [c["width"] / 2, c["height"] / 2])
    return np.r_[cv2.Rodrigues(R)[0].ravel(), M[:3, 3], np.log(c["f_px"] / c["width"]), p[0] / c["width"] - 0.5, (p[1] - c["height"] / 2) / c["width"]]


def first_camera(P, uv, size, lens=None):
    """Where the photo was taken from, for a car of roughly this shape"""
    best = None
    P = np.asarray(P, float) / 1000
    for f in [lens / size[0]] if lens else np.geomspace(0.55, 9.0, 22):
        K = np.array([[f * size[0], 0, size[0] / 2], [0, f * size[0], size[1] / 2], [0, 0, 1.0]])
        for how in (cv2.SOLVEPNP_SQPNP, cv2.SOLVEPNP_EPNP):
            try:
                ok, rs, ts, _ = cv2.solvePnPGeneric(P, np.asarray(uv, float), K, None, flags=how)
            except cv2.error:
                continue
            for r, t in zip(rs, ts) if ok else ():
                R = turn(r)
                eye = (-R.T @ t).ravel()
                cam = np.r_[np.ravel(r), eye, np.log(f), 0, 0]
                if ((P - eye) @ R.T)[:, 2].min() < 0.3 or eye[2] < -0.5:  # behind the lens, or under the road
                    continue
                e = np.linalg.norm(shoot(cam, P * 1000, size) - uv, axis=1)
                e = np.sqrt(np.mean(np.minimum(e, 0.06 * size[0]) ** 2)) * (1 + 0.02 * abs(np.log(f / 1.6)))
                if best is None or e < best[0]:
                    best = e, cam
    check(best is not None, "No viewpoint explains the marks of a photo. Give six or more, not all in one line, and check left and right")
    return best[1]


# ------------------------------------------------------------------------------------------------------------------------------------ shape
def skin_ways(P, X, reach=140.0):
    """The way the metal faces at every X, from the points P of all lines around: many points that lie nearly in one plane"""
    from scipy.spatial import cKDTree

    T, out = cKDTree(P), np.zeros((len(X), 3))
    for i, x in enumerate(X):
        r = reach
        for _ in range(5):
            Q = P[T.query_ball_point(x, 2.2 * r)] - x
            w = np.exp(-(Q**2).sum(1) / 2 / r**2)
            C = (Q * w[:, None]).T @ Q / max(w.sum(), 1e-9)
            val, way = np.linalg.eigh(C)
            if len(Q) > 12 and val[1] > (0.33 * r) ** 2 and val[0] < 0.25 * val[1]:
                break
            r *= 1.5
        out[i] = way[:, 0] * np.sign(way[:, 0] @ (x - [np.clip(x[0], -900, 1100), 0, 700]) or 1.0)
    return out


def ways_along(P, X, soft=110.0):
    """The same for every point of a line, and turning as calmly as the line itself"""
    s = edit.measure(X)
    u = np.linspace(0, s[-1], max(4, int(s[-1] / 45)))
    n = skin_ways(P, np.stack([np.interp(u, s, c) for c in X.T], 1))
    n *= np.sign((n * n[len(n) // 2]).sum(1))[:, None]
    w = np.exp(-(((s[:, None] - u[None]) / soft) ** 2) / 2)
    n = (w / w.sum(1)[:, None]) @ n
    return n / np.linalg.norm(n, axis=1)[:, None]


class Bend:
    """How a car may differ from the neutral one.

    The metal is bent like one piece of rubber, as a whole and in large parts, and so it stays calm whatever the photos seem to say. A named place may slide
    about in the metal as it likes, for every car cuts its panels elsewhere, but hardly out of it. A line follows the places on it as one calm curve in the metal,
    with at most one belly between two of them. A wheel opening stays a round thing about its wheel, and its corners slide along it. The other edge of a trim is
    not free at all: it is the first edge and one width.

    W tells how points follow from the numbers: (points, numbers, axis of space, part of the number)"""

    WAYS = ((220.0, 900.0), (60.0, 550.0))  # mm the metal may differ, over which distance
    SLIDE = 70.0  # mm a place may slide in the metal
    RISE = 12.0  # mm it may stand out of it
    BELLY = 0.014  # share of its length a piece of line may bow more or less, in the metal

    def __init__(self, N, L, panels, pairs=(), seen=()):
        """pairs: [(line, the line it runs beside)] of every trim with one width. seen: places two photos or more say something about"""
        self.names = list(N)
        self.P = np.array([N[n] for n in self.names], float)
        k = self.k = len(self.names)
        self.L, self.N, self.round = L, N, {}
        for line, X in L.items():
            if line.startswith("Arch"):
                self.round[line] = min(("wf", "wr"), key=lambda w: abs(N[w][0] - X[:, 0].mean()))
        at = self.at = {}
        for n, X in L.items():
            s = edit.measure(X)
            rows = []
            for q in (*_lines_at(panels, turned=True).get(n, ()), *(t for t, x in TOPS.items() if x == n)):
                if q in N:
                    _, gap, i = edit.near(X, N[q])
                    if gap < 12:
                        rows.append((float(np.interp(i, np.arange(len(X)), s)), self.names.index(q)))
            rows = sorted(set(rows))
            at[n] = [r for j, r in enumerate(rows) if j == 0 or r[0] - rows[j - 1][0] > 1]
        self.mids, m = {}, 0
        for n, rows in at.items():
            for (sa, a), (sb, b) in zip(rows[:-1], rows[1:]):
                if sb - sa > 90:
                    self.mids[n, a, b] = (m, sb - sa)
                    m += 1
        # numbers: rubber at the places, own way of the places, bellies, wheel openings, widths
        self.hubs = {h: 2 * k + m + 3 * i for i, h in enumerate(sorted(set(self.round.values())))}
        self.wide = {line: 2 * k + m + 3 * len(self.hubs) + i for i, (line, _) in enumerate(pairs)}
        self.size = 2 * k + m + 3 * len(self.hubs) + len(self.wide)
        self.beside = dict(pairs)
        K = self.kernel(self.P, self.P) + np.eye(k) * 2.0**2
        self.back = np.linalg.inv(K)
        body = np.vstack([X[::3] for n, X in L.items() if not n.startswith("F_")])
        body = np.vstack([body, body * [1, -1, 1]])
        self.faces = {n: ways_along(body, X) for n, X in L.items()}
        # own way of a place: two parts in the metal and one out of it
        self.own = np.zeros((k, 3, 3))
        self.own[:, :, 2] = skin_ways(body, self.P)
        self.ring = {i: self.round[n] for n, rows in at.items() if n in self.round and n not in self.beside for _, i in rows}
        round_ = {i for n, rows in at.items() if n in self.round for _, i in rows}
        for i in range(k):
            out = self.own[i, :, 2]
            first = np.array([1.0, 0, 0]) if abs(out[0]) < 0.8 else np.array([0, 1.0, 0])
            if i in self.ring:  # along the opening and away from its middle
                d = (self.P[i] - N[self.ring[i]]) * [1, 0, 1]
                first = np.cross([0, 1.0, 0], d / np.linalg.norm(d))
                out = self.own[i, :, 2] = np.array([0, np.sign(self.P[i, 1]) or 1.0, 0])
            first = first - (first @ out) * out
            self.own[i, :, 0] = first / np.linalg.norm(first)
            self.own[i, :, 1] = np.cross(out, self.own[i, :, 0])
        prior = np.zeros((self.size, 3))  # 1 / mm² for what stands alone
        prior[k : 2 * k] = [1 / self.SLIDE**2, 1 / self.SLIDE**2, 1 / self.RISE**2]
        for i in self.ring:
            prior[k + i] = [1 / 90.0**2, 1 / 0.7**2, 1 / 15.0**2]
        for (n, _, _), (i, long) in self.mids.items():
            sure = (0.004 if n in self.round else self.BELLY) * long
            prior[2 * k + i] = [1 / sure**2, 1.0, 1 / (0.12 * sure) ** 2 if n not in self.round else 1 / sure**2]
        for i in self.hubs.values():
            for j, sure in enumerate((70.0, 70.0, 25.0)):
                prior[i + j] = 1 / sure**2
        for i in self.wide.values():
            prior[i] = [1 / 12.0**2, 1.0, 1.0]
        self.prior = np.diag(prior.ravel())
        i = np.arange(k) * 3
        for a in range(3):
            self.prior[np.ix_(i + a, i + a)] += self.back
        self.seat = {}  # places on the second edge of a trim: which place or point of the first edge they stand beside
        for line, lead in self.beside.items():
            X = L[lead]
            for _, i in at[line]:
                q, gap, j = edit.near(X, self.P[i])
                mates = [(np.linalg.norm(self.P[a] - self.P[i]), a) for _, a in at[lead]]
                d, a = min(mates, default=(1e9, 0))
                self.seat[i] = (line, a if d < 1.35 * gap + 3 else None, j, (self.P[i] - q) / (gap + 1e-9))
        self.W = None
        W = self.places()

        def hold(w, sure):
            for e in range(3):
                x = w[:, e].ravel()
                self.prior += np.outer(x, x) / sure**2

        def alike(a, b, sure):
            for e in range(3):
                x = np.zeros((self.size, 3))
                x[a, e], x[b, e] = 1.0, -1.0
                self.prior += np.outer(x.ravel(), x.ravel()) / sure**2

        for i in self.hubs.values():  # as much wider as higher
            alike(i, i + 1, 14.0)
        for a, b in zip(list(self.hubs.values()), list(self.hubs.values())[1:]):  # and in front much as behind
            alike(a, b, 30.0), alike(a + 1, b + 1, 30.0)

        # what lies a hand's breadth apart with nothing between goes along with its neighbour, as long as no photo says where it is
        for sides in panels.values():
            for t in sides:
                for x in t if isinstance(t, list) else [t]:
                    a, b = (q.strip() for q in x.rpartition(":")[2].split(">"))
                    if a in N and b in N and not (a in seen and b in seen) and not {self.names.index(a), self.names.index(b)} & round_:  # a wheel opening is round about its wheel, wherever the lamp above it ends
                        far = float(np.linalg.norm(N[a] - N[b]))
                        if far < 190:
                            hold(W[self.names.index(a)] - W[self.names.index(b)], 4.0 + 0.10 * far)
        # and a place nobody has seen makes no bend of its own: it differs from the neutral car as its two neighbours on the line do
        for n, X in L.items():
            r = self.at[n]
            if n in self.round or n in self.beside or len(r) < 3:
                continue
            base = self.rubber(self.P[[a for _, a in r]])
            dev = [W[a] - base[j] for j, (_, a) in enumerate(r)]
            for j in range(1, len(r) - 1):
                ha, hb = r[j][0] - r[j - 1][0], r[j + 1][0] - r[j][0]
                if self.names[r[j][1]] not in seen:
                    hold(dev[j] - (dev[j - 1] * hb + dev[j + 1] * ha) / (ha + hb), 5.0 + 0.04 * ha * hb / (ha + hb))

    def kernel(self, A, B):
        d2 = ((A[:, None] - B[None]) ** 2).sum(-1)
        d2m = ((A[:, None] - B[None] * [1, -1, 1]) ** 2).sum(-1)  # both halves are one drawing
        K = sum(s * s * (np.exp(-d2 / 2 / w**2) + np.exp(-d2m / 2 / w**2)) / 2 for s, w in self.WAYS)
        return K + 60.0**2 * (1.0 + (A @ B.T) / 1500.0**2)  # longer, higher, shifted

    def rubber(self, X):
        """Written on the values at the places themselves"""
        W = np.zeros((len(X), self.size, 3, 3))
        W[:, : self.k] = (self.kernel(np.asarray(X, float), self.P) @ self.back)[:, :, None, None] * np.eye(3)
        return W

    def metal(self, X, D):
        """The finished sheets, bent with the car. That a panel is cut elsewhere does not change them"""
        X = np.asarray(X, float)
        return X + self.kernel(X, self.P) @ self.back @ D[: self.k]

    def about(self, X, hub):
        """The points of a wheel opening: they go with the wheel, and the circle may be larger, flatter or stand a little off"""
        X = np.asarray(X, float)
        W = self.rubber(X)
        W[:, : self.k, 0::2] = self.rubber(self.N[hub][None])[0, : self.k, 0::2]
        d, i, r = X - self.N[hub], self.hubs[hub], self.reach(hub)
        for j, share in enumerate((d[:, 0] / r, d[:, 2] / r, np.ones(len(X)))):
            W[:, i + j] = share[:, None, None] * np.eye(3)
        return W

    def places(self):
        """How the named places follow from the numbers"""
        if self.W is None:
            W = self.rubber(self.P)
            for i, h in self.ring.items():
                W[i] = self.about(self.P[i][None], h)[0]
            W[np.arange(self.k), self.k + np.arange(self.k)] += self.own
            self.W = W
            for i, (line, a, j, way) in self.seat.items():
                W[i] = W[a] if a is not None else _on(self.line(self.beside[line]), j)
                W[i, self.wide[line], :, 0] += way
        return self.W

    def reach(self, hub):
        """The mean radius of the opening, the same measure for its lines and its corners"""
        X = np.vstack([self.L[n] for n, h in self.round.items() if h == hub])
        return float(np.linalg.norm((X - self.N[hub])[:, [0, 2]], axis=1).mean())

    def line(self, n):
        X, k = self.L[n], self.k
        if n in self.beside:
            lead = self.beside[n]
            A, W = self.L[lead], self.line(lead)
            out = np.zeros((len(X), self.size, 3, 3))
            for t, x in enumerate(X):
                q, gap, j = edit.near(A, x)
                out[t] = _on(W, j)
                out[t, self.wide[n], :, 0] += (x - q) / (gap + 1e-9)
            return out
        ring, face = n in self.round, self.faces[n]
        W = self.about(X, self.round[n]) if ring else self.rubber(X)
        s, r, P = edit.measure(X), self.at[n], self.places()
        if not r:
            return W
        base = self.rubber(self.P[[a for _, a in r]])
        rows = []
        for j, (_, a) in enumerate(r):
            e = P[a] - base[j]
            if ring:  # corners slide along a wheel opening, they do not dent it
                e = np.zeros_like(e)
                e[k + a, :, 2] = self.own[a, :, 2]
            rows.append(e)
        full_s, full = [], []
        for j, ((sa, a), e) in enumerate(zip(r, rows)):
            full_s.append(sa), full.append(e)
            if j + 1 < len(r) and (n, a, r[j + 1][1]) in self.mids:
                m, sm = (e + rows[j + 1]) / 2, (sa + r[j + 1][0]) / 2
                i = int(np.searchsorted(s, sm).clip(1, len(X) - 2))
                along = X[i + 1] - X[i - 1]
                out = np.array([0, np.sign(X[i, 1]) or 1.0, 0]) if ring else face[i]
                across = np.cross(out, along / np.linalg.norm(along))
                c = 2 * k + self.mids[n, a, r[j + 1][1]][0]
                if not ring:
                    m[c, :, 0] += across / np.linalg.norm(across)
                m[c, :, 2] += out
                full_s.append(sm), full.append(m)
        if len(full) == 1:
            V = np.exp(-(((s - full_s[0]) / 200) ** 2))[:, None, None, None] * full[0][None]
        else:
            from scipy.interpolate import CubicSpline

            lo, hi = full_s[0], full_s[-1]
            # a line that ends on the middle of the car goes on in the other half as its own mirror, so it crosses the middle level
            other = np.array([1.0, -1, 1])[None, :, None]
            if abs(X[0, 1]) < 1e-6:
                full_s, full = [2 * lo - q for q in full_s[:0:-1]] + full_s, [e * other for e in full[:0:-1]] + full
            if abs(X[-1, 1]) < 1e-6:
                m = len(full_s) - 1
                full_s, full = full_s + [2 * hi - q for q in full_s[m - 1 :: -1]], full + [e * other for e in full[m - 1 :: -1]]
            f = CubicSpline(full_s, np.eye(len(full)), bc_type="natural")
            V = np.tensordot(f(np.clip(s, lo, hi)), np.array(full), 1)
        if not ring:  # what slides in the metal at one place slides in the metal everywhere, also where it has turned
            own = V[:, k : 2 * k]
            flat = np.einsum("na,nkab->nkb", face, own)[:, :, None, :] * face[:, None, :, None]
            own[..., :2] -= flat[..., :2]
            own[..., 2] = flat[..., 2]
        return W + V


def _on(W, j):
    i = int(np.clip(np.floor(j), 0, len(W) - 2))
    return W[i] * (1 - (j - i)) + W[i + 1] * (j - i)


def moved(W, D):
    """Points from the numbers: W (points, numbers, axes, parts), D (numbers, parts)"""
    return np.einsum("nkab,kb->na", W, D)


def visible(X, N, eye):
    v = eye * 1000 - X
    v /= np.linalg.norm(v, axis=1)[:, None]
    return (v * N).sum(1)


# -------------------------------------------------------------------------------------------------------------------------------- the solver
def solve(P0, W0, held, cams, sizes, marks, rows=(), lens=None, rounds=60, px=None, middle=(), known=(), outer=None, soft=3.0, off_centre=0.02, D=None, told=None):
    """All cameras and all places together. P0: places of the neutral car, W0: how they follow from the numbers of held (Bend).

    marks: {photo: [(index, mirrored, u, v, weight)]}. rows: {photo: (W, X0, mirrored, uv, normal, weight)} for points on lines, across the line only.
    known: [(index, axis, mm, how sure)]; instead of an index least or most: the outermost of the points outer = (X0, W) lies there. Returns places, cameras, the misses of the marks"""
    n = held.size
    D = np.zeros((n, 3)) if D is None else np.array(D, float)
    names = list(cams)
    cams = {v: np.array(c, float) for v, c in cams.items()}
    size = 3 * n + NC * len(names)
    prior = np.zeros((size, size))
    prior[: 3 * n, : 3 * n] = held.prior
    for i in middle:  # what lies on the middle of the car stays there
        w = W0[i][:, 1].ravel()
        prior[: 3 * n, : 3 * n] += np.outer(w, w) / 0.05**2
    lens = lens or {}
    damp, last = 1e-3, None
    for turn_ in range(rounds):
        A, b, cost = prior.copy(), np.zeros(size), 0.0
        b -= prior @ np.r_[D.ravel(), np.zeros(NC * len(names))]
        cost += D.ravel() @ prior[: 3 * n, : 3 * n] @ D.ravel()
        now = P0 + moved(W0, D)
        for i, axis, mm, sure in known:
            if i in ("least", "most"):
                far = outer[0][:, axis] + outer[1][:, :, axis].reshape(len(outer[0]), -1) @ D.ravel()
                i = int(far.argmin() if i == "least" else far.argmax())
                w, r = outer[1][i, :, axis].ravel(), mm - far[i]
            else:
                w, r = W0[i][:, axis].ravel(), mm - now[i, axis]
            A[: 3 * n, : 3 * n] += np.outer(w, w) / sure**2
            b[: 3 * n] += w * r / sure**2
            cost += r * r / sure**2
        for k, v in enumerate(names):
            c, j = cams[v], 3 * n + NC * k
            s = float(px[v]) if px else 0.0013 * sizes[v][0]
            step = np.array([1e-5] * 3 + [1e-4] * 3 + [1e-5] * 3)

            def add(X, W, flip, uv, normal, w):
                """X: places now. W: how they follow from the numbers"""
                nonlocal cost
                p = shoot(c, X, sizes[v])
                J = np.stack([(shoot(c + e, X, sizes[v]) - shoot(c - e, X, sizes[v])) / 2 / h for e, h in zip(np.diag(step), step)], 2)
                G = np.stack([(shoot(c, X + e, sizes[v]) - shoot(c, X - e, sizes[v])) for e in np.eye(3) * 0.5], 2)
                G[:, :, 1] *= flip[:, None]
                r = uv - p
                if normal is not None:
                    r, J, G = (r * normal).sum(1)[:, None], np.einsum("na,nab->nb", normal, J)[:, None], np.einsum("na,nab->nb", normal, G)[:, None]
                e = np.linalg.norm(r, axis=1) / s
                q = w / (1 + (e / soft) ** 2) / s**2  # one wrong click has to give way to the others
                cost += float((w * soft**2 * np.log1p((e / soft) ** 2)).sum())
                m = r.shape[1]
                J2, r2, q2 = J.reshape(-1, NC), r.ravel(), np.repeat(q, m)
                A[j : j + NC, j : j + NC] += J2.T @ (J2 * q2[:, None])
                b[j : j + NC] += J2.T @ (q2 * r2)
                F = np.einsum("nma,nkab->nmkb", G, W, optimize=True).reshape(-1, 3 * n)
                Fq = F * q2[:, None]
                A[: 3 * n, : 3 * n] += F.T @ Fq
                x = Fq.T @ J2
                A[: 3 * n, j : j + NC] += x
                A[j : j + NC, : 3 * n] += x.T
                b[: 3 * n] += Fq.T @ r2

            M = marks.get(v) or []
            if M:
                idx = np.array([m[0] for m in M], int)
                flip = np.array([-1.0 if m[1] else 1.0 for m in M])
                X = now[idx]
                X = X * np.stack([np.ones(len(M)), flip, np.ones(len(M))], 1)
                add(X, W0[idx], flip, np.array([m[2:4] for m in M], float), None, np.array([m[4] for m in M], float))
            if rows and v in rows:
                W, X0, flip, uv, normal, w = rows[v]
                X = X0 + moved(W, D)
                X = X * np.stack([np.ones(len(X)), flip, np.ones(len(X))], 1)
                add(X, W, flip, uv, normal, w)
            want = np.log(lens[v] / sizes[v][0]) if v in lens else np.log(1.8)
            sure = 0.01 if v in lens else 2.5
            A[j + 6, j + 6] += 1 / sure**2
            b[j + 6] += (want - c[6]) / sure**2
            cost += (want - c[6]) ** 2 / sure**2
            for a, sure in ((7, off_centre), (8, off_centre)):  # most pictures are whole, some were cut
                A[j + a, j + a] += 1 / sure**2
                b[j + a] += -c[a] / sure**2
                cost += c[a] ** 2 / sure**2
        if last is not None and cost > last[0] * (1 + 1e-9):
            D, cams = last[1].copy(), {v: c.copy() for v, c in last[2].items()}
            damp *= 8
            A, b = last[3], last[4]
            if damp > 1e5:
                break
        else:
            if last is not None and last[0] - cost < 1e-6 * cost:
                break
            last = (cost, D.copy(), {v: c.copy() for v, c in cams.items()}, A, b)
            damp = max(damp / 4, 1e-7)
        x = np.linalg.solve(A + np.diag(np.diag(A)) * damp, b)
        D = D + x[: 3 * n].reshape(n, 3)
        for k, v in enumerate(names):
            cams[v] = cams[v] + x[3 * n + NC * k : 3 * n + NC * k + NC]
    if last is not None:
        D, cams = last[1], last[2]
        if told is not None:
            told.update(cost=last[0], normal=last[3], rounds=turn_ + 1)
    miss, now = {}, P0 + moved(W0, D)
    for v in names:
        for m in marks.get(v) or []:
            X = now[m[0]] * [1, -1 if m[1] else 1, 1]
            miss.setdefault(v, []).append(float(np.linalg.norm(shoot(cams[v], X[None], sizes[v])[0] - np.array(m[2:4]))))
    return D, cams, miss


# ----------------------------------------------------------------------------------------------------------- lines look for their own edges
def facing(L, panels, nodes):
    """Which way the metal faces beside every line: from the panels it borders"""
    out = {n: np.zeros(3) for n in L}
    ways = {}
    for p, sides in panels.items():
        loop = []
        for s in sides:
            for x in s if isinstance(s, list) else [s]:
                a = x.rpartition(":")[2].split(">")[0].strip()
                if a in nodes:
                    loop.append(nodes[a])
        if len(loop) < 3:
            continue
        loop = np.array(loop, float)
        m = loop.mean(0)
        n = sum(np.cross(a - m, b - m) for a, b in zip(loop, np.roll(loop, -1, 0)))
        n = n / (np.linalg.norm(n) + 1e-9)
        if n @ (m - [np.clip(m[0], -900, 1100), 0, 700]) < 0:
            n = -n
        ways[p] = (n, m)
    beside = {}
    for p, sides in panels.items():
        for s in sides:
            for x in s if isinstance(s, list) else [s]:
                if ":" in x and p in ways:
                    beside.setdefault(x.partition(":")[0].strip(), []).append(ways[p][0])
    return {n: np.array(v) for n, v in beside.items() if n in L}


def blockers(panels, nodes, L):
    """The car as a few hundred triangles, enough to know what hides what"""
    from casing import between

    T = []
    for p, sides in panels.items():
        loop = []
        for s in sides:
            for x in s if isinstance(s, list) else [s]:
                n, _, ab = x.rpartition(":")
                a, b = (t.strip() for t in ab.split(">"))
                if a not in nodes or b not in nodes:
                    continue
                q = between(L[n.strip()], nodes[a], nodes[b])[:-1:4] if n.strip() in L else np.array([nodes[a]])
                loop.append(q)
        if len(loop) < 3:
            continue
        loop = np.vstack(loop)
        m = loop.mean(0)
        T += [[m, a, b] for a, b in zip(loop, np.roll(loop, -1, 0))]
    T = np.array(T)
    return np.vstack([T, T * [1, -1, 1]])


def depth_map(T, cam, size, k=0.25):
    """Distance to the nearest metal for every fourth pixel"""
    w, h = int(size[0] * k), int(size[1] * k)
    z = np.full((h, w), np.inf, np.float32)
    P = T.reshape(-1, 3)
    uv = shoot(cam, P, size).reshape(-1, 3, 2) * k
    d = ((P / 1000 - cam[3:6]) @ turn(cam[:3]).T)[:, 2].reshape(-1, 3)
    for i in np.argsort(-d.mean(1)):
        if d[i].min() > 0.2 and np.abs(uv[i]).max() < 1e5:
            cv2.fillConvexPoly(z, np.round(uv[i]).astype(np.int32), float(d[i].mean()))
    return z, k


def clicked(on, X, W, cams, sizes):
    """Clicks anywhere along a line: such a point only says how far the line lies to its side. on: {photo: [(line, mirrored, [[x, y], ..])]}, X: lines now"""
    rows = {}
    for v, some in on.items():
        out = []
        for n, flip, uv in some:
            q = shoot(cams[v], X[n] * [1, -1 if flip else 1, 1], sizes[v])
            t = np.gradient(q, axis=0)
            t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9
            for p in np.asarray(uv, float):
                i = int(np.linalg.norm(q - p, axis=1).argmin())
                out.append((W[n][i], X[n][i], -1.0 if flip else 1.0, p, [-t[i, 1], t[i, 0]], 1.0))
        if out:
            rows[v] = tuple(np.array(c) for c in zip(*out))
    return rows


def both(a, b):
    """Two sets of rows for solve as one"""
    return {v: tuple(np.concatenate([x, y]) for x, y in zip(a[v], b[v])) if v in a and v in b else a.get(v) or b.get(v) for v in {**a, **b}}


def at_line(at, a, q):
    """Where in the picture the line was before it looked for its edge"""
    i = np.clip(at - a, 0, len(q) - 1)
    return np.stack([np.interp(i, np.arange(len(q)), e) for e in q.T], 1)


def one_owner(out, near):
    """Two lines never lie on the same edge of a photo. The one that had to go farther for it was not meant"""
    keep = [np.ones(len(o[3]), bool) for o in out]
    for i, a in enumerate(out):
        for j, b in enumerate(out):
            if i == j or (a[6], a[7]) == (b[6], b[7]):
                continue
            d = np.linalg.norm(a[3][:, None] - b[3][None], axis=2)
            k = d.argmin(1)
            hit = d[np.arange(len(k)), k] < near
            was = np.linalg.norm(a[8] - b[8][k], axis=1)
            far_a, far_b = np.linalg.norm(a[3] - a[8], axis=1), np.linalg.norm(b[3][k] - b[8][k], axis=1)
            keep[i] &= ~(hit & (was > 1.6 * near) & (far_a > far_b))
    done = []
    for o, k in zip(out, keep):
        if k.mean() > 0.5 and k.sum() > 3:
            done.append((*(x[k] for x in o[:6]), *o[6:]))
    return done


def look(L, W, sides, T, cams, sizes, grey, reach, kinds, every=26.0):
    """For every line the photos show: where its edge runs, as points across the line. sides: normals beside each line"""
    rows, seen = {}, {}
    for v, cam in cams.items():
        z, k = depth_map(T, cam, sizes[v])
        size, R = sizes[v], turn(cam[:3])
        out = []
        for n, X in L.items():
            if n.startswith(("F_", "C_")) or n not in sides:
                continue
            for flip in (1.0, -1.0):
                X1 = X * [1, flip, 1]
                N = sides[n] * [1, flip, 1]
                eye = cam[3:6] * 1000 - X1
                eye /= np.linalg.norm(eye, axis=1)[:, None]
                best = (eye @ N.T).max(1)  # one of its panels has to look at the camera
                uv = shoot(cam, X1, size)
                d = ((X1 / 1000 - cam[3:6]) @ R.T)[:, 2]
                c = np.round(uv * k).astype(int)
                inside = (uv[:, 0] > reach + 4) & (uv[:, 1] > reach + 4) & (uv[:, 0] < size[0] - reach - 5) & (uv[:, 1] < size[1] - reach - 5) & (d > 0.3)
                front = np.zeros(len(X), bool)
                i = np.flatnonzero(inside)
                front[i] = d[i] < z[c[i, 1], c[i, 0]] + 0.10
                ok = inside & front & (best > 0.12)
                edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
                for a, b in zip(edges[::2], edges[1::2]):
                    if b - a < 5:
                        continue
                    q = uv[a:b]
                    long = np.linalg.norm(np.diff(q, axis=0), axis=1).sum()
                    if long < 24:
                        continue
                    p, good = blueprint.snap(grey[v], q, reach, kinds.get(n, "border"), step=max(3.0, long / 60), stiff=4.0, s=1.2)
                    if good.mean() < 0.55:
                        continue
                    # back to places on the line: the same share of its way in the picture
                    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
                    m = len(p)
                    at = np.interp(np.linspace(0, s[-1], m), s, np.arange(a, b))
                    t = np.gradient(np.stack([np.interp(np.linspace(0, s[-1], m), s, e) for e in q.T], 1), axis=0)
                    t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9
                    normal = np.stack([-t[:, 1], t[:, 0]], 1)
                    take = np.flatnonzero(good)[:: max(1, int(np.ceil(good.sum() / max(4, long / (every * 0.5)))))]
                    i0 = np.clip(at[take].astype(int), 0, len(X) - 2)
                    u = (at[take] - i0)[:, None]
                    out.append((W[n][i0] * (1 - u[:, None, None]) + W[n][i0 + 1] * u[:, None, None], X[i0] * (1 - u) + X[i0 + 1] * u, np.full(len(take), flip), p[take], normal[take], np.full(len(take), min(0.25, 4.0 / len(take))), n, flip, at_line(at[take], a, q)))
        out = one_owner(out, 0.45 * reach)
        for o in out:
            seen.setdefault(o[6], set()).add(v)
        if out:
            rows[v] = tuple(np.concatenate([o[j] for o in out]) for j in range(6))
    return rows, seen


# ------------------------------------------------------------------------------------------------------------------------------------- run
def named(text, side):
    """A mark: its node, and whether it lies on the other half of the drawing"""
    where, _, n = text.rpartition(":")
    where = where.strip() or side
    check(where in ("left", "right"), f"{text}: left or right, as the driver sees it")
    return n.strip(), where == "left"


def run(src, dst):
    import seed

    src, dst = Path(src), Path(dst)
    spec = read(src)
    base = src.parent
    check(isinstance(spec.get("photos"), dict) and spec["photos"], "Give photos with marks")
    check(not set(spec) - {"seed", "photos", "lens", "edges", "reach_px", "off_centre"}, "fit knows seed, photos, lens, edges, reach_px, off_centre")
    if isinstance(spec.get("seed"), dict):
        d = seed.plan(spec["seed"])
        L, N, panels, look_ = seed.draw(d)
        live, sheets_ = None, seed.metal(d, L, N, panels)
    else:
        home = (base / spec["seed"]).resolve(strict=True)
        d, live = read(home / "shape.json"), read(home / "live.json")
        L = {n: np.array(X, float) for n, X in read(home / live["lines"]).items()}
        N = {n: np.array(p, float) for n, p in live["nodes"].items()}
        panels, look_ = live["panels"], live["look"]
        sheets_ = {p: np.array(X, float) for p, X in read(home / "metal.json").items()} if (home / "metal.json").exists() else {}
    if live is None:
        live = seed.live_of(d, L, N, panels, look_)
    axle, hub = d["wheelbase"] / 2, d["width"] / 2 - 35
    N = {**N, "wf": np.array([-axle, hub, d["tyre"] / 2]), "wr": np.array([axle, hub, d["tyre"] / 2])}
    for t, h in TOPS.items():
        if h in L:
            N[t] = L[h][L[h][:, 2].argmax()].copy()
    names = list(N)
    held, middle = [N[n] for n in names], {i for i, n in enumerate(names) if abs(N[n][1]) < 1e-6}
    grey, sizes, marks, on, issues = {}, {}, {}, {}, []
    for v, o in spec["photos"].items():
        im = cv2.imread(str((base / o["image"]).resolve(strict=True)), 0)
        check(im is not None, f"{v}: no picture")
        grey[v], sizes[v] = im, (im.shape[1], im.shape[0])
        rows = []
        for t, uv in (o.get("marks") or {}).items():
            n, flip = named(t, o.get("side", "right"))
            check(n in N, f"{v}: no place is called {n}. See nodes.png of seed; wheels are wf and wr")
            check(len(uv) == 2, f"{v} {t}: [x, y] in pixels")
            rows.append((names.index(n), flip and abs(N[n][1]) > 1e-6, float(uv[0]), float(uv[1]), 1.0))
        check(len(rows) >= 6, f"{v}: six marks at least, better fifteen")
        for t, uv in (o.get("lines") or {}).items():
            n, flip = named(t, o.get("side", "right"))
            check(n in L and not n.startswith(HELP), f"{v}: no line is called {n}. See lines.json of seed")
            check(np.ndim(uv) == 2 and np.shape(uv)[1] == 2, f"{v} {t}: a list of [x, y] in pixels")
            on.setdefault(v, []).append((n, flip and np.abs(L[n][:, 1]).max() > 1e-6, uv))
        marks[v] = rows
    P0 = np.array(held)
    all_panels = {**panels, **{f: list(r["around"]) for f, r in (live.get("frames") or {}).items()}}
    L = {n: longer(X, N[min(("wf", "wr"), key=lambda w: abs(N[w][0] - X[:, 0].mean()))]) if n.startswith("Arch") else X for n, X in L.items()}
    pairs = [(f["line"], f["beside"]) for f in rules.widths(L, panels, look_)[1] if f["kind"] == "one" and f["material"] != "paint" and f["spread"] < 0.06]
    pairs = [(b, a) if a.startswith("Arch") and np.ptp(L[a][:, 2]) > np.ptp(L[b][:, 2]) else (a, b) for a, b in pairs]  # the larger ring leads
    often = [names[m[0]] for M in marks.values() for m in {m[0]: m for m in M}.values()]
    bend = Bend(N, L, all_panels, pairs, {n for n in often if often.count(n) > 1})
    W0 = bend.places()
    known = [(names.index("wf"), 0, -axle, 1.0), (names.index("wr"), 0, axle, 1.0), (names.index("wf"), 2, d["tyre"] / 2, 4.0), (names.index("wr"), 2, d["tyre"] / 2, 4.0)]
    # nothing stands out over the size the maker names, and something reaches it
    known += [("least", 0, -axle - d["front"], 12.0), ("most", 0, d["length"] - axle - d["front"], 12.0), ("most", 1, d["width"] / 2, 4.0), ("most", 2, float(np.vstack(list(L.values()))[:, 2].max()), 20.0)]
    W = {n: bend.line(n) for n in L}
    body = [n for n in L if not n.startswith(HELP)]
    outer = np.vstack([L[n][::4] for n in body]), np.concatenate([W[n][::4] for n in body])
    lens = {v: float(f) for v, f in (spec.get("lens") or {}).items()}
    cams = {}
    for v, M in marks.items():
        X = np.array([P0[m[0]] * [1, -1 if m[1] else 1, 1] for m in M])
        cams[v] = first_camera(X, np.array([m[2:4] for m in M], float), sizes[v], lens.get(v))
    off = float(spec.get("off_centre", 0.02))
    common = dict(lens=lens, middle=middle, known=known, outer=outer, off_centre=off)
    # first the marks may miss by a lot, so the cameras settle on a car that is still nearly neutral. Then they are taken at their word step by step
    D, anneal = None, ((10.0, 12.0), (4.0, 12.0), (2.0, 6.0), (1.0, 6.0))
    now = lambda D: {n: X + moved(W[n], D) for n, X in L.items()}
    pulled = lambda D, cams: {v: (r[0], r[1] - moved(r[0], D), *r[2:]) for v, r in clicked(on, now(D), W, cams, sizes).items()}  # for solve they are written on the neutral car
    for loose, soft in anneal:
        D, cams, miss = solve(P0, W0, bend, cams, sizes, marks, rows=pulled(D, cams) if D is not None else (), soft=soft, D=D, px={v: 0.0013 * sizes[v][0] * loose for v in marks}, **common)
    for _ in range(3):  # a camera may have settled on a wrong view of a car that was still the wrong shape: look for each anew
        better = {}
        for v, M in marks.items():
            P = P0 + moved(W0, D)
            X, uv = np.array([P[m[0]] * [1, -1 if m[1] else 1, 1] for m in M]), np.array([m[2:4] for m in M], float)
            c = first_camera(X, uv, sizes[v], lens.get(v))
            e = lambda c: float(np.mean(np.minimum(np.linalg.norm(shoot(c, X, sizes[v]) - uv, axis=1), 0.03 * sizes[v][0])))
            others = {w: x for w, x in marks.items() if w != v}
            if len(marks) > 2 and float(np.median(miss[v])) > 1.6 * float(np.median([np.median(miss[w]) / sizes[w][0] for w in others])) * sizes[v][0]:
                better[v] = None  # the others say what the car looks like, and this photo is asked again without its own opinion
            elif e(c) < 0.8 * e(cams[v]):
                better[v] = c
        if not better:
            break
        if any(c is None for c in better.values()):
            rest = {v: x for v, x in marks.items() if better.get(v, 0) is not None}
            if len(rest) < 2:
                break
            Q, _, _ = solve(P0, W0, bend, {v: cams[v] for v in rest}, sizes, rest, soft=6.0, **common)
            Q = P0 + moved(W0, Q)
            for v in [v for v, c in better.items() if c is None]:
                X, uv = np.array([Q[m[0]] * [1, -1 if m[1] else 1, 1] for m in marks[v]]), np.array([m[2:4] for m in marks[v]], float)
                better[v] = first_camera(X, uv, sizes[v], lens.get(v))
        cams = {**cams, **better}
        D2, cams2, miss2 = solve(P0, W0, bend, cams, sizes, marks, rows=pulled(D, cams), soft=6.0, **common)
        if sum(np.sum(np.minimum(m, 40)) for m in miss2.values()) >= 0.99 * sum(np.sum(np.minimum(m, 40)) for m in miss.values()):
            break
        D, cams, miss = D2, cams2, miss2
    told = {}
    for _ in range(2):
        D, cams, miss = solve(P0, W0, bend, cams, sizes, marks, rows=pulled(D, cams), soft=4.0, D=D, told=told, **common)
    # and now the lines themselves
    found = {}
    if spec.get("edges", True):
        kinds = {n: "gap" if any(fnmatchcase(n, g) for g in live["gaps"]) else "border" for n in L}
        wide = float(np.median([s[0] for s in sizes.values()]))
        for reach in spec.get("reach_px", [0.010 * wide, 0.007 * wide, 0.005 * wide, 0.0035 * wide]):
            C, P = now(D), P0 + moved(W0, D)
            nodes = {n: P[i] for i, n in enumerate(names)}
            T = blockers(panels, nodes, C)
            rows, found = look(C, W, facing(C, panels, nodes), T, cams, sizes, grey, float(reach), kinds)
            rows = {v: (r[0], r[1] - moved(r[0], D), *r[2:5], r[5]) for v, r in rows.items()}
            rows = both(rows, pulled(D, cams))
            D, cams, miss = solve(P0, W0, bend, cams, sizes, marks, rows=rows, soft=2.5, rounds=12, D=D, told=told, **common)
    C, P = now(D), P0 + moved(W0, D)
    for n in C:
        if n.startswith("C_") or np.abs(L[n][:, 1]).max() < 1e-6:
            C[n][:, 1] = 0
    nodes = {n: P[i] for i, n in enumerate(names)}
    C, nodes = knit(C, nodes, all_panels, bend.round)
    # a few mm less wriggle cost nothing here, for the clicks do not know better, and every line of a car is a straight one with a little bow in it
    from live import follow

    drawn = {n: X.copy() for n, X in C.items()}
    nodes = follow(nodes, drawn, C, set(law.strung(C, [n for n in sorted(C) if not n.startswith(HELP) and n not in bend.round], TAUT)))
    drawn = {n: X.copy() for n, X in C.items()}
    lost = apart(C, L, nodes, panels, bend.round, set(often))
    nodes = follow(nodes, drawn, C, {r["moved"] for r in lost})
    for r in lost:
        flag(issues, "PANEL_VANISHES", r["panel"], f"On this car {r['line']} and {r['other']} come within {r['mm']} mm of each other, on the neutral one {r['neutral_mm']} mm of metal lie between them. They were kept {LEAST:.0f} mm apart. If the photos show one line there, take the panel out of the plan and give both neighbours that line.", "REVIEW", at_mm=r["at_mm"], mm=r["mm"])
    # Report the saved solution after the edge pass and node reconciliation.
    # The solver residuals below still drive its uncertainty estimate.
    said = {}
    P = np.round(np.asarray([nodes[n] for n in names]), 3)
    for v, M in marks.items():
        X = np.asarray([P[m[0]] * [1, -1 if m[1] else 1, 1] for m in M])
        err = np.linalg.norm(shoot(cams[v], X, sizes[v]) - np.array([m[2:4] for m in M]), axis=1)
        s = max(0.0025 * sizes[v][0], 2.5 * float(np.median(err)))
        for m, e in zip(M, err):
            if e > 2.5 * s:
                flag(issues, "MARK_CONTRADICTS", f"{names[m[0]]}@{v}", "Recheck the final camera, point and side against the marked photo.", "REVIEW", px=round(float(e), 1), at=[round(m[2]), round(m[3])])
        said[v] = dict(px=round(float(np.median(err)), 1), p95_px=round(float(np.percentile(err, 95)), 1),
                       marks=len(M), eye_m=[round(float(x), 2) for x in cams[v][3:6]],
                       lens_px=round(float(np.exp(cams[v][6]) * sizes[v][0])))
    dst.mkdir(parents=True, exist_ok=True)
    write(dst / "landmarks.json", {n: p.tolist() for n, p in zip(names, P)})
    # the photos say well where a line runs in the picture and less well how deep it lies. There the calm sheet knows better
    live["surface"] = {k: x for k, x in (live.get("surface") or {}).items() if k not in ("fixed", "fixed_mm")}
    live["surface"]["certain"] = "certain.json"
    if sheets_:
        live["surface"]["metal"] = "metal.json"
        write(dst / "metal.json", {p: bend.metal(X, D).round(2).tolist() for p, X in sheets_.items()})
    rough = max(1.0, float(np.median([np.median(m) / (0.0013 * sizes[v][0]) for v, m in miss.items() if m])) / 1.18)
    write(dst / "certain.json", certain(told, W, L, bend.size, rough))
    live = dict(live, lines="lines.json", cameras="request.json", nodes={n: np.round(p, 3).tolist() for n, p in nodes.items() if n not in ("wf", "wr", *TOPS)})
    write(dst / "lines.json", {n: X.round(3).tolist() for n, X in C.items()})
    write(dst / "live.json", live)
    write(dst / "shape.json", d)
    write(dst / "parts.json", dict(body="../body1", draft=True, parts=wheels(d, nodes)))
    world = {v: as_world(c, sizes[v]) for v, c in cams.items()}
    images = {v: os.path.relpath((base / spec["photos"][v]["image"]).resolve(), dst.resolve()).replace(os.sep, "/") for v in world}
    write(dst / "request.json", dict(cameras=world, images=images, paths=[]))
    T, sides, at = blockers(panels, nodes, C), facing(C, panels, nodes), _lines_at(all_panels)
    there = {n: np.vstack([sides[x] for x in at.get(n, ()) if x in sides]) for n in names if any(x in sides for x in at.get(n, ()))}
    there.update({t: sides[x] for t, x in TOPS.items() if x in sides and t in names})
    # what stands beside the first edge of a trim is known with it, and where a helper line touches a wheel opening nothing is to be seen
    skip = {names[i] for i in bend.seat} | {n for n in names if any(x in bend.round for x in at.get(n, ())) and all(x in bend.round or x.startswith(HELP) for x in at[n])}
    ask = click_next(names, np.array([nodes[n] for n in names]), unsure(told, W0, bend.size), there, T, cams, sizes, marks, skip)
    for v in cams:
        cv2.imwrite(str(dst / f"{v}.jpg"), overlay(cv2.imread(str((base / spec["photos"][v]["image"]).resolve())), C, cams[v], sizes[v], marks[v], P, names, T, [(c["mark"], c["about_px"]) for a in ask for c in a["click"][:2] if c["photo"] == v]))
    brief = dict(photos=said, lines=len(C), seen_by_edges=len(found), contradicts=[i["where"] for i in issues][:12], click_next=[f"{a['place']} (±{a['unsure_mm']} mm): " + (", ".join(f"{c['photo']} {c['mark']} near {c['about_px']}" for c in a["click"][:2]) or "no photo shows it, find one") for a in ask], look_at=[f"{v}.jpg" for v in cams], next="car.py live live.json body")
    out = dict(status=result(issues), scope="The neutral car bent onto the photos. Lines no photo shows are carried along, not measured", brief=brief, found={n: sorted(v) for n, v in found.items()}, click_next=ask, issues=issues)
    write(dst / "report.json", out)
    return out


def apart(C, L, nodes, panels, round_, seen, rounds=6, fade=160.0):
    """Two lines on opposite sides of a panel never touch or cross. The one that fewer places tell about gives way, as far as the neutral car says which side it lies on, and calmly along its length. C is changed in place"""
    from casing import between

    out = {}
    for _ in range(rounds):
        again = False
        for p, sides in panels.items():
            runs = []
            for x in (x for t in sides for x in (t if isinstance(t, list) else [t])):
                n, _, ab = x.rpartition(":")
                a, b = (q.strip() for q in ab.split(">"))
                if n.strip() in C and a in nodes and b in nodes:
                    runs.append((n.strip(), a, b))
            for i, (n, a, b) in enumerate(runs):
                for m, c, d in runs[i + 1 :]:
                    if n == m or {a, b} & {c, d} or n in round_ and m in round_:
                        continue
                    one, two = sorted(((n, a, b), (m, c, d)), key=lambda r: (r[0] in round_, sum(q in seen for q in r[1:])))  # one gives way
                    k = [edit.near(C[one[0]], np.asarray(nodes[q], float))[2] for q in one[1:]]
                    lo, hi = int(np.ceil(min(k))), int(np.floor(max(k)))
                    if hi - lo < 3:
                        continue
                    A = between(C[two[0]], np.asarray(nodes[two[1]], float), np.asarray(nodes[two[2]], float))
                    need = np.zeros(len(C[one[0]]))
                    way, was, gaps = np.zeros((len(need), 3)), np.zeros(len(need)), np.full(len(need), np.inf)
                    for j in range(lo, hi + 1):
                        q0, w0, _ = edit.near(L[two[0]], L[one[0]][j])
                        if w0 < 1e-6:
                            continue
                        x = C[one[0]][j]
                        q, _, t = edit.near(A, x)
                        if not 0.01 < t < len(A) - 1.01 and abs(q[1]) > 1:  # past the end of the other line there is nothing to keep away from
                            continue
                        way[j], was[j] = (L[one[0]][j] - q0) / w0, w0
                        gaps[j] = float(np.linalg.norm(x - q)) * (1 if (x - q) @ way[j] > 0 or np.linalg.norm(x - q) > w0 else -1)
                        need[j] = max(0.0, min(LEAST, 0.6 * w0) - gaps[j])
                    if need.max() < 0.5:
                        continue
                    s, j = edit.measure(C[one[0]]), int(need.argmax())
                    push = np.array([(need * np.clip(1 - np.abs(s - u) / fade, 0, 1) ** 2).max() for u in s])
                    soft = np.exp(-(((s[:, None] - s[None]) / (fade / 3)) ** 2))
                    push = np.maximum(push, soft @ push / soft.sum(1))
                    C[one[0]] = C[one[0]] + push[:, None] * way[j]
                    key = p, one[0], two[0]
                    out.setdefault(key, dict(panel=p, line=one[0], other=two[0], moved=one[0], mm=round(float(gaps[j]), 1), neutral_mm=round(float(was[j])), at_mm=np.round(C[one[0]][j]).astype(int).tolist()))
                    again = True
        if not again:
            break
    return list(out.values())


def wheels(d, nodes, wide=215):
    """Four wheels and their wells, for without them nobody can tell whether the proportions are right. The photos have said where the hubs are, spokes and size follow later"""
    rim = max(14, round((d["tyre"] - 2 * 0.5 * wide) / 25.4))
    size = f"{wide}/{round((d['tyre'] - 25.4 * rim) / 2 / wide * 100)}R{rim}"
    out = []
    for name, hub, arch in (("front", "wf", "ArchFIn"), ("rear", "wr", "ArchRIn")):
        x, _, z = np.asarray(nodes[hub], float)
        out += [dict(type="wheel", name=f"Wheel {name}", centre_mm=[round(float(x)), round(d["width"] / 2 - wide / 2 - 20), round(float(z))], tyre=size, spokes=5), dict(type="well", name=f"Wheel well {name}", line=arch, to_mm=470)]
    return out


def longer(X, hub, by=16.0):
    """A wheel opening carried on as the circle it is, so that corners can slide past its ends"""
    d = X - hub
    out = []
    for e in (0, -1):
        a = np.unwrap(np.arctan2(d[:, 2], d[:, 0]))
        r = np.hypot(d[:, 0], d[:, 2])
        way = np.sign(a[e] - a[len(a) // 2])
        g = a[e] + way * np.radians(np.linspace(0.8, by, 16))
        j = 6 if e == 0 else -7
        y = X[e, 1] + (X[e, 1] - X[j, 1]) / abs(a[e] - a[j]) * np.abs(g - a[e]) * 0.7
        out.append(np.stack([hub[0] + r[e] * np.cos(g), y, hub[2] + r[e] * np.sin(g)], 1))
    return np.vstack([out[0][::-1], X, out[1]])


def knit(C, nodes, panels, ring):
    """Every line runs exactly through its corners. A corner on a wheel opening lies on the circle, where the other line reaches it"""
    from scipy.interpolate import PchipInterpolator

    at, on, P = _lines_at(panels), _lines_at(panels, turned=True), {}
    for n, p in nodes.items():
        mine = [k for k in at.get(n, ()) if k in C]
        rings, rest = [k for k in mine if k in ring], [k for k in mine if k not in ring]
        q = np.asarray(p, float)
        if rings:
            for _ in range(30):
                q = edit.near(C[rings[0]], np.mean([edit.near(C[k], q)[0] for k in rest] or [q], 0))[0]
        P[n] = q
    for n, X in C.items():
        s = edit.measure(X)
        rows = sorted((float(np.interp(edit.near(X, P[k])[2], np.arange(len(X)), s)), k) for k in on.get(n, ()) if k in P)
        rows = [r for j, r in enumerate(rows) if j == 0 or r[0] - rows[j - 1][0] > 1]
        if len(rows) < 2:
            continue
        t = np.array([r[0] for r in rows])
        d = np.array([P[k] - np.array([np.interp(u, s, c) for c in X.T]) for u, k in rows])
        a, b = t[0], t[-1]
        k = (s > a + 0.5) & (s < b - 0.5)
        Y = np.vstack([[np.interp(a, s, c) for c in X.T], X[k], [np.interp(b, s, c) for c in X.T]])
        u = np.r_[a, s[k], b]
        C[n] = Y + PchipInterpolator(t, d)(u)
    return C, P


def unsure(told, W0, size):
    """How far every place may still lie from where it was put, as (mm along the worst way, that way)"""
    cov = np.linalg.inv(told["normal"])[: 3 * size, : 3 * size]
    out = []
    for w in W0:
        F = w.transpose(0, 2, 1).reshape(3 * size, 3)
        val, way = np.linalg.eigh(F.T @ cov @ F)
        out.append((float(np.sqrt(max(val[-1], 0))), way[:, -1]))
    return out


def certain(told, W, L, size, rough=1.0, places=14):
    """How well the photos know every line, along all three ways at once: {line: [[share of its length, xx, yy, zz, xy, xz, yz], ..]} in mm²"""
    cov = np.linalg.inv(told["normal"])[: 3 * size, : 3 * size] * rough**2
    out = {}
    for n, X in L.items():
        if n.startswith(HELP):
            continue
        s = edit.measure(X)
        rows = []
        for i in np.unique(np.linspace(0, len(X) - 1, places).astype(int)):
            F = W[n][i].transpose(0, 2, 1).reshape(3 * size, 3)
            V = F.T @ cov @ F
            rows.append([round(float(s[i] / s[-1]), 4)] + [round(float(x), 2) for x in (V[0, 0], V[1, 1], V[2, 2], V[0, 1], V[0, 2], V[1, 2])])
        out[n] = rows
    return out


def click_next(names, P, far, sides_of, T, cams, sizes, marks, skip=(), least=14.0, most=12):
    """The places the photos say too little about, and in which photo a click would tell most"""
    out = []
    maps = {v: depth_map(T, c, sizes[v]) for v, c in cams.items()}
    for i in np.argsort([-f[0] for f in far]):
        mm, way = far[i]
        if names[i] in skip:
            continue
        if mm < least or len(out) >= most:
            break
        N = sides_of.get(names[i])
        if N is None:
            continue
        best = []
        for v, c in cams.items():
            z, k = maps[v]
            for flip in (1.0, -1.0) if abs(P[i][1]) > 1e-6 else (1.0,):
                if any(m[0] == i and bool(m[1]) == (flip < 0) for m in marks[v]):
                    continue
                X, w = P[i] * [1, flip, 1], way * [1, flip, 1]
                u, u2 = shoot(c, np.stack([X, X + w]), sizes[v])
                d = float(((X / 1000 - c[3:6]) @ turn(c[:3]).T)[2])
                eye = c[3:6] * 1000 - X
                a, b = int(u[1] * k), int(u[0] * k)
                if d < 0.3 or not (8 < u[0] < sizes[v][0] - 8 and 8 < u[1] < sizes[v][1] - 8 and a < z.shape[0] and b < z.shape[1]):
                    continue
                if d > z[a, b] + 0.12 or ((N * [1, flip, 1]) @ (eye / np.linalg.norm(eye))).max() < 0.2:
                    continue
                best.append((float(np.linalg.norm(u2 - u)) / sizes[v][0], v, "left" if flip < 0 else "right", [round(float(x)) for x in u]))
        best.sort(key=lambda b: -b[0])
        out.append(dict(place=names[i], unsure_mm=round(mm), click=[dict(photo=v, mark=f"{side}:{names[i]}" if abs(P[i][1]) > 1e-6 else names[i], about_px=u) for _, v, side, u in best[:3]]))
    return out


def _lines_at(panels, turned=False):
    """place -> lines that meet there, or line -> places on it"""
    out = {}
    for sides in panels.values():
        for s in sides:
            for x in s if isinstance(s, list) else [s]:
                n, _, ab = x.rpartition(":")
                if n.strip():
                    for a in ab.split(">"):
                        k, v = (n.strip(), a.strip()) if turned else (a.strip(), n.strip())
                        out.setdefault(k, set()).add(v)
    return out


def overlay(im, C, cam, size, M, P, names, T=None, ask=()):
    k = max(1.0, 1500 / size[0])
    a = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    hide = depth_map(T, cam, size) if T is not None else None
    for flip in (1, -1):
        for n, X in C.items():
            if n.startswith("F_"):
                continue
            q = X * [1, flip, 1]
            d = ((q / 1000 - cam[3:6]) @ turn(cam[:3]).T)[:, 2]
            if d.min() < 0.3:
                continue
            u = shoot(cam, q, size)
            if np.abs(u).max() > 1e5:
                continue
            ok = np.ones(len(u), bool)
            if hide is not None:
                z, kz = hide
                c = np.round(u * kz).astype(int)
                i = np.flatnonzero((c[:, 0] >= 0) & (c[:, 1] >= 0) & (c[:, 0] < z.shape[1]) & (c[:, 1] < z.shape[0]))
                ok[i] = d[i] < z[c[i, 1], c[i, 0]] + 0.10
            edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
            for i, j in zip(edges[::2], edges[1::2]):
                if j - i > 1:
                    cv2.polylines(a, [np.round(u[i:j] * k * 8).astype(np.int32).reshape(-1, 1, 2)], False, (0, 0, 255) if flip > 0 else (255, 120, 0), 1, cv2.LINE_AA, 3)
    for m in M:
        cv2.circle(a, (int(m[2] * k), int(m[3] * k)), 5, (0, 255, 255), 1, cv2.LINE_AA)
        u = shoot(cam, (P[m[0]] * [1, -1 if m[1] else 1, 1])[None], size)[0] * k
        cv2.line(a, (int(m[2] * k), int(m[3] * k)), (int(u[0]), int(u[1])), (0, 255, 255), 1, cv2.LINE_AA)
    for name, u in ask:
        u = (int(u[0] * k), int(u[1] * k))
        cv2.circle(a, u, 9, (255, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(a, name, (u[0] + 11, u[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2, cv2.LINE_AA)
    return a


if __name__ == "__main__":
    import sys

    print(json.dumps(run(*sys.argv[1:3])["brief"]))
