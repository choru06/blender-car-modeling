"""Bend the sheet until light runs over it as over the real car.

Shape from shading with a car's knowledge: lines hold the shape where photos see edges, paint brightness gives the slope
between them, fairness decides where neither speaks. The surroundings of every photo are worked out again in each round."""

from fnmatch import fnmatchcase
import time
import cv2 as cv
import numpy as np
from scipy.linalg import block_diag as dense
from scipy.sparse import csr_matrix, diags, identity, kron
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
import fairing
import shell_net as net
from gloss import eye_of, surroundings
from tracer import shoot

NARROW = 40.0  # mm, mean width of a panel that still tells how the sheet bends


def light(R, n):
    """Brightness of paint: what the clear coat mirrors, and what the flakes below it scatter"""
    x, y, z = n[..., 0], n[..., 1], n[..., 2]
    return np.concatenate([surroundings(R), np.stack([x, y, x * y, y * z, x * z, x * x - y * y], -1)], -1)


def mirrored(d, n):
    return d - 2 * (d * n).sum(-1, keepdims=True) * n


def shaded(n, R, lamp):
    """Brightness in a drawing: the light goes along with the eye, so it depends on nothing but the way the surface faces.
    Soft light from the front, a little from the side and from above, and one lamp with its gloss"""
    way = np.array([lamp[0], -lamp[1], -1.0]) @ R  # to the right, up and back towards the eye
    d = np.clip(n @ (way / np.linalg.norm(way)), 1e-6, 1)
    x, y, z = (n @ R.T * [1, -1, -1]).T
    return np.stack([np.ones_like(d), z, d ** np.exp(lamp[2]), x, y], -1)


AIDS = np.array([1e-6, 1e-6, 1e-6, 1e-2, 1e-2])  # light from the side must earn its place, or it explains away a leaning surface


def lamp_of(g, n, R):
    """Where the lamp of a drawing stands: usually a few degrees above the eye. From a body that is about right, before light may bend it"""
    from scipy.optimize import least_squares

    best = None
    for up in (-0.1, 0.0, 0.1):
        def off(t):
            A = shaded(n, R, t)
            k = np.ones(len(g))
            for _ in range(4):
                B = A * k[:, None] ** 2
                c = np.linalg.solve(B.T @ A + np.diag(AIDS) * len(g), B.T @ g)
                r = g - A @ c
                k = 1 / np.sqrt(1 + (r / 3) ** 2)
            return r

        z = least_squares(off, (0.0, up, 4.0), loss="soft_l1", f_scale=2.0, x_scale=(0.05, 0.05, 1), bounds=((-0.6, -0.6, 1.5), (0.6, 0.6, 6)), max_nfev=25)
        if best is None or z.cost < best.cost:
            best = z
    return best.x


LAMPS = {}


class Paint:
    """Where a photo shows paint, sampled at the points of the fine sheet"""

    def __init__(self, name, photo, c, size, X, Q, use, drawn=False):
        from wire import Body

        self.name, eye = name, eye_of(c)
        tri = np.vstack([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
        scale = min(1.0, 1400 / max(size))
        body = Body(X, tri)
        ids = body.seen(c, size, scale)
        uv = shoot(c, size, X)
        grey = cv.cvtColor(photo, cv.COLOR_BGR2GRAY).astype(np.float32)
        R = np.array(cv.Rodrigues(np.asarray(c[:3], float))[0])
        far = (X @ R.T + np.asarray(c[3:6]) * 1000)[:, 2]
        step = 14.0 * np.exp(c[6]) * max(size) / max(np.median(far), 1)  # blur as wide as the net is fine
        grey = cv.GaussianBlur(grey, (0, 0), max(1.0, 0.5 * step))
        n = net.normals(X, Q)
        d = X - eye
        d /= np.linalg.norm(d, axis=1)[:, None]
        w, h = size
        ok = use & ((d * n).sum(1) < -0.18) & (uv > 6).all(1) & (uv[:, 0] < w - 7) & (uv[:, 1] < h - 7)
        # Seen means that the pixel shows a triangle at the same distance.
        i = np.clip((uv * scale).round().astype(int), 0, np.array(ids.shape[::-1]) - 1)
        t = ids[i[:, 1], i[:, 0]]
        near = np.where(t >= 0, np.linalg.norm(X[tri[np.maximum(t, 0)]].mean(1) - eye, axis=1), 1e9)
        ok &= np.linalg.norm(X - eye, axis=1) < near + 45
        self.at = np.flatnonzero(ok)
        p = uv[self.at].astype(np.float32)
        look = lambda im: np.concatenate([cv.remap(im, q[None, :, 0], q[None, :, 1], cv.INTER_LINEAR)[0] for q in np.array_split(p, len(p) // 30000 + 1)]) if len(p) else np.zeros(0)  # a sheet may show nothing of a body that is only half there
        self.g = look(grey).astype(float)
        self.eye = eye
        self.co = None
        self.R, self.drawn = R, drawn
        if drawn:  # a line, a handle or a hole is no shade
            thin = cv.dilate(cv.morphologyEx(cv.GaussianBlur(cv.cvtColor(photo, cv.COLOR_BGR2GRAY), (0, 0), 0.7), cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8)), np.ones((5, 5), np.uint8))
            keep = look(thin.astype(np.float32)) < 12
            self.at, self.g = self.at[keep], self.g[keep]

    def light(self, d, n):
        return shaded(n, self.R, self.lamp) if self.drawn else light(mirrored(d, n), n)

    def fit(self, X, N):
        d = X[self.at] - self.eye
        d /= np.linalg.norm(d, axis=1)[:, None]
        n = N[self.at]
        if self.drawn:
            if self.name not in LAMPS:
                some = slice(None, None, max(1, len(n) // 4000))
                LAMPS[self.name] = lamp_of(self.g[some], n[some], self.R)
            self.lamp = LAMPS[self.name]
        A = self.light(d, n)
        k = np.ones(len(self.g))
        for _ in range(10):
            B = A * k[:, None]
            co = np.linalg.solve(B.T @ A + (np.diag(AIDS) if self.drawn else np.eye(A.shape[1]) * 2e-3) * len(k), B.T @ self.g)
            r = self.g - A @ co
            s = 1.4826 * np.median(np.abs(r)) + (0.8 if self.drawn else 1.5)
            k = 1 / (1 + (r / (2.5 * s)) ** 2)
        self.co, self.k, self.r, self.s, self.A = co, k, r, s, A
        # slope of brightness when the normal tips
        a = np.cross(n, [0, 0, 1.0])
        a /= np.linalg.norm(a, axis=1)[:, None] + 1e-9
        b = np.cross(n, a)
        G = np.zeros((len(n), 3))
        for t in (a, b):
            e = 0.01
            up, dn = n + e * t, n - e * t
            up /= np.linalg.norm(up, axis=1)[:, None]
            dn /= np.linalg.norm(dn, axis=1)[:, None]
            G += t * (((self.light(d, up) - self.light(d, dn)) @ co) / (2 * e))[:, None]
        self.G = G
        return float(np.corrcoef(self.g, A @ co)[0, 1])


def tipping(X, Q):
    """How the raw normal of each point answers to moving points: sparse 3n x 3n, and the raw normals"""
    n, f = len(X), len(Q)
    d1, d2 = X[Q[:, 2]] - X[Q[:, 0]], X[Q[:, 3]] - X[Q[:, 1]]
    raw = np.zeros_like(X)
    c = np.cross(d1, d2)
    for k in range(4):
        np.add.at(raw, Q[:, k], c)

    def hat(v):
        z = np.zeros(len(v))
        return np.stack([np.stack([z, -v[:, 2], v[:, 1]], 1), np.stack([v[:, 2], z, -v[:, 0]], 1), np.stack([-v[:, 1], v[:, 0], z], 1)], 1)

    part = {2: -hat(d2), 0: hat(d2), 3: hat(d1), 1: -hat(d1)}  # d(d1 x d2) = -[d2] dd1 + [d1] dd2
    I, J, V = [], [], []
    r, s = np.meshgrid(range(3), range(3), indexing="ij")
    for corner, M in part.items():
        for k in range(4):
            I.append((3 * Q[:, k][:, None, None] + r).ravel())
            J.append((3 * Q[:, corner][:, None, None] + s).ravel())
            V.append(M.ravel())
    return csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (3 * n, 3 * n)), raw


def halves(P):
    """Each point of the working half and its twin"""
    right = np.flatnonzero(P[:, 1] >= -1e-6)
    d, j = cKDTree(P).query(P[right] * [1, -1, 1])
    if d.max() > 0.5:
        raise ValueError(f"The sheet is not mirrored, {d.max():.1f} mm")
    return right, j


def solve(P, start, quads, folds, on, middle, W, paint_at, views, alpha=0.2, trust=0.05, rounds=6, keep=10.0, along=None, levels=2, log=None, knobs=None):
    """As fairing.solve, with photos. views: list of (name, photo, camera, size). paint_at(fine points, fine quads, parent face) -> mask"""
    n = len(P)
    sharp, fold = folds
    S, q, at, count = None, quads, dict(sharp), n
    parent = np.arange(len(quads))
    for _ in range(levels):
        M, fresh, child, edges, of = fairing.subdivide(q, count, at)
        index = {tuple(e): i for i, e in enumerate(edges.tolist())}
        half = set()
        for e in fold:
            i = index.get(e)
            if i is not None:
                half |= {tuple(sorted((v, count + i))) for v in e}
        S = M if S is None else M @ S
        q, count, at, fold = fresh, M.shape[0], child, half
        parent = np.repeat(parent, 4)
    Q, owner, edge = fairing.cut_open(q, count, fold)
    own = S[:n]
    right, twin = halves(P)
    N0 = net.normals(P, quads)
    I, J, V, col = [], [], [], 0
    flip = np.array([1.0, -1.0, 1.0])
    for v, t in zip(right, twin):
        if v in (knobs or {}).get("still", ()):  # its place is settled
            continue
        way = np.eye(3)[[0, 2]] if v in middle or t == v else np.eye(3) if v in W else N0[v][None]
        for w in way:
            for x, d in {v: w, t: w * flip}.items():
                I += [3 * x, 3 * x + 1, 3 * x + 2]
                J += [col] * 3
                V += d.tolist()
            col += 1
    B = csr_matrix((V, (I, J)), (3 * n, col))
    O, S3 = kron(own, identity(3), "csr"), kron(S, identity(3), "csr")
    knobs = knobs or {}
    wires, tame = fairing.threads(on, knobs.get("lines"))
    believe = fairing.spread(S, knobs.get("trust"))
    still = fairing.keeping(n, keep, knobs)
    bend = S3.T @ fairing.energy(Q, owner, edge, np.asarray(S @ start), way=fairing.spread_way(S, fairing.flow(P, quads, sharp)), calm=fairing.spread(S, knobs.get("calm"))) @ S3 * alpha
    if len(wires):
        bend = bend + O.T @ fairing.wire_energy(wires, np.asarray(own @ start), N0, calm=tame) @ O * alpha
    firm = np.ones(n)
    X = np.asarray(S @ start)
    creased = {v for e in fold for v in e}
    use = paint_at(X, q, parent)
    use[[v for v in creased if v < len(use)]] = False
    use[edge_points(q)] = False
    seen = [Paint(name, im, c, size, X, q, use) for name, im, c, size in views]
    seen = [s for s in seen if len(s.at) > 400]
    V, fit = start.copy(), []
    pull, push_, soft = csr_matrix((3 * n, 3 * n)), np.zeros(3 * n), fairing.spread(S, knobs.get("calm"))
    for turn in range(rounds):
        X = np.asarray(S @ V)
        if fairing.ONE and turn >= 2 and turn % 2 == 0 and turn < rounds - 1:
            E, e = fairing.single_bend(Q, owner, edge, X, soft)
            if E is not None:
                pull, push_ = S3.T @ E @ S3 * alpha * fairing.ONE, S3.T @ e * alpha * fairing.ONE
        T, raw = tipping(X, q)
        size = np.linalg.norm(raw, axis=1) + 1e-9
        N = raw / size[:, None]
        fit.append([round(s.fit(X, N), 3) for s in seen])
        H = []
        for v in range(n):
            if v in W:
                A = firm[v] * W[v] + (np.outer(along[v], along[v]) / 4.0 if along is not None and v in along else 0)
            else:
                A = np.outer(N0[v], N0[v]) / still[v] ** 2
            H.append(A)
        H = O.T @ fairing.blocks(H)
        K = bend + pull + H @ O
        rhs = H @ P.ravel() + push_ - K @ V.ravel()
        G = (B.T @ K @ B + identity(col) * 1e-9).tocsc()
        rhs = B.T @ rhs
        if turn < rounds - 1 and trust > 0:
            # Shape and surroundings are solved in one system. Taking turns gets stuck: each excuses the error of the other.
            side, low, tail = [], [], []
            for s in seen:
                g = (s.G - (s.G * N[s.at]).sum(1)[:, None] * N[s.at]) / size[s.at][:, None]
                m = len(s.at)
                D = csr_matrix((g.ravel(), (np.repeat(np.arange(m), 3), (s.at[:, None] * 3 + [0, 1, 2]).ravel())), (m, 3 * count))
                L = (D @ T @ S3 @ B).tocsr()
                w = trust * s.k / max(s.s, 4.0) ** 2 * (1.0 if believe is None else believe[s.at])
                G = G + (L.T @ diags(w) @ L).tocsc()
                rhs = rhs + L.T @ (w * s.r)
                side.append(np.asarray(L.T @ (s.A * w[:, None])))
                C = s.A.T @ (s.A * w[:, None])
                low.append(C + np.eye(len(C)) * 2e-3 * trust * m / max(s.s, 4.0) ** 2)
                tail.append(s.A.T @ (w * s.r) - 2e-3 * trust * m / max(s.s, 4.0) ** 2 * s.co)
            # eliminate the light: small dense blocks, so the sheet stays sparse
            U = np.hstack(side)
            lu = splu(G)
            Z = lu.solve(np.asfortranarray(U))
            M2 = dense(*low) - U.T @ Z
            y = lu.solve(rhs)
            u = y + Z @ np.linalg.solve(M2, U.T @ y - np.concatenate(tail))
        else:
            u = splu(G).solve(rhs)
        step = (B @ u).reshape(-1, 3)
        long = np.linalg.norm(step, axis=1)
        V = V + step * np.minimum(1, 12.0 / np.maximum(long, 1e-9))[:, None]
        d = np.asarray(own @ V) - P
        for v, w in W.items():
            firm[v] *= 1 + max(0.0, np.sqrt(d[v] @ w @ d[v]) / 1.5 - 1) ** 2
        if log:
            log(turn, fit[-1], float(np.percentile(long, 95)))
    return V, np.asarray(own @ V), dict(fits=fit, photos=[s.name for s in seen])


def edge_points(q, rows=2):
    """Points on the rim of a part and next to it. The joint, its shadow and the neighbour's colour lie there."""
    E = np.sort(np.stack([q, np.roll(q, -1, 1)], 2).reshape(-1, 2), 1)
    e, n = np.unique(E, axis=0, return_counts=True)
    on = np.zeros(q.max() + 1, bool)
    on[e[n == 1].ravel()] = True
    for _ in range(rows):
        f = on[q].any(1)
        on[q[f].ravel()] = True
    return np.flatnonzero(on)


class Sheet:
    """The fine sheet of a cage, the photos on it, and what one photo says about a shape"""

    def __init__(self, P, start, quads, folds, on, middle, W, along, owner, look, skip=(), hide=None, knobs=None):
        self.a = (P, start, quads, folds, on, middle, W)
        self.along, self.knobs = along, knobs or {}
        S, q, at, count, fold, parent = None, quads, dict(folds[0]), len(P), folds[1], np.arange(len(quads))
        for _ in range(2):
            M, q2, at, edges, _o = fairing.subdivide(q, count, at)
            index = {tuple(e): i for i, e in enumerate(edges.tolist())}
            fold = {tuple(sorted((v, count + index[e]))) for e in fold if e in index for v in e}
            S = M if S is None else M @ S
            q, count, parent = q2, M.shape[0], np.repeat(parent, 4)
        self.S, self.q, self.parent = S, q, parent
        self.creased = sorted({v for e in fold for v in e} | set(edge_points(q).tolist()))
        self.own = [str(o).split("~")[0].split(".")[0] for o in owner]
        X = P[quads]
        area = np.linalg.norm(np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 1]), axis=1) / 2
        self.skipped = set()
        for o in set(self.own):
            k = [i for i, x in enumerate(self.own) if x == o]
            half = [i for i in k if X[i, :, 1].mean() >= 0]
            pts = X[half].reshape(-1, 3) if half else X[k].reshape(-1, 3)
            # A strip is all edge: its brightness comes from gaps, lips and shadows, not from how the sheet bends.
            if area[half or k].sum() / np.linalg.norm(np.ptp(pts, axis=0)) < NARROW or any(fnmatchcase(o, p) for p in skip):
                self.skipped.add(o)
        paint = [next((c for p, c in look if fnmatchcase(o, p)), "paint") == "paint" for o in self.own]
        self.kind = np.array([a and o not in self.skipped for a, o in zip(paint, self.own)])
        lit = np.zeros(len(P), bool)
        lit[np.unique(np.asarray(quads)[self.kind])] = True
        self.knobs = {**self.knobs, "lit": lit}  # only where light speaks may the sheet leave its first shape by more than a few mm
        self.hide = cKDTree(np.vstack([hide, hide * [1, -1, 1]])) if hide is not None and len(hide) else None

    def paint_at(self, X, q, parent):
        ok = np.ones(len(X), bool)
        ok[q[~self.kind[parent]].ravel()] = False
        if self.hide is not None:
            ok &= self.hide.query(X)[0] > 45
        return ok

    def look_at(self, V, views):
        X = np.asarray(self.S @ V)
        use = self.paint_at(X, self.q, self.parent)
        use[self.creased] = False
        out = []
        for n, im, c, size, *only in views:
            here = use
            if only:  # a drawing speaks for the panels it shows as they are
                here = np.zeros(len(X), bool)
                ok = np.array([any(fnmatchcase(o, p) for p in only[0]) for o in self.own]) & ~np.array([any(fnmatchcase(o, p[1:]) for p in only[0] if p[0] == "!") for o in self.own])
                here[self.q[ok[self.parent]].ravel()] = True
                here[self.q[~ok[self.parent]].ravel()] = False
                here[self.creased] = False
                if self.hide is not None:
                    here &= self.hide.query(X)[0] > 45
            p = Paint(n, im, c, size, X, self.q, here, bool(only))
            if len(p.at) > (150 if only else 400):
                out.append(p)
        return X, out

    def face_of(self):
        """The square of the cage each fine point belongs to"""
        of = np.zeros(self.S.shape[0], int)
        for i in range(4):
            of[self.q[:, i]] = self.parent
        return of

    def score(self, V, views):
        """How well light on this shape explains each photo: likeness, and the typical error in grey levels"""
        X, seen = self.look_at(V, views)
        N, out = net.normals(X, self.q), {}
        for p in seen:
            like = p.fit(X, N)
            out[p.name] = dict(likeness=round(like, 3), error=round(float(np.sqrt(np.mean(np.minimum(np.abs(p.r), 40) ** 2))), 2))
        return out


class Lines:
    """Whole lines that may move in depth, and how the sheet between them follows"""

    def __init__(self, sheet):
        P, start, quads, folds, on, middle, W = sheet.a
        self.sheet, self.P, n = sheet, P, len(P)
        self.N = net.normals(P, quads)
        E = np.unique(np.sort(np.stack([quads, np.roll(quads, -1, 1)], 2).reshape(-1, 2), 1), axis=0)
        A = csr_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n))
        self.L = (diags(np.asarray(A.sum(1)).ravel()) - A).tocsr()
        right, twin = halves(P)
        tw = dict(zip(right, twin))
        painted = {v for f, k in zip(quads, sheet.kind) if k for v in f}
        self.lines, self.open, run = {}, {}, {}
        for names, seq in chains(on, P):
            k = "+".join(names)
            t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[seq], axis=0), axis=1))]
            t = t / max(t[-1], 1e-9) * 2 - 1
            here = {**{v: float(x) for v, x in zip(seq, t)}, **{tw[v]: float(x) for v, x in zip(seq, t) if v in tw}}
            for a in names:
                here |= {v: 0.0 for v in on.get(a + "~", []) if v not in here}
            run[k] = here
            self.open[k] = float(np.median([np.sqrt(self.N[v] @ np.linalg.solve(W[v], self.N[v])) if v in W else 9.0 for v in here]))
        drawn = set().union(*run.values()) if run else set()
        fixed = drawn | (set(range(n)) - painted)
        for k, here in run.items():
            if self.open[k] < 2.6 or len(here) < 4 or len(set(here) & painted) < 0.5 * len(here):
                continue
            for name, weight in ((k, dict.fromkeys(here, 1.0)), (k + "|tilt", here)):
                if name == k or len(here) > 12:
                    self.lines[name] = (set(here), self.field(weight, fixed))
                    self.open[name] = self.open[k] * (1 if name == k else 0.7)

    def field(self, weight, fixed):
        u = np.zeros(len(self.P))
        held = np.array(sorted(fixed))
        u[held] = [weight.get(v, 0.0) for v in held]
        rest = np.setdiff1d(np.arange(len(self.P)), held)
        if len(rest):
            u[rest] = splu(self.L[rest][:, rest].tocsc()).solve(-(self.L[rest][:, held] @ u[held]))
        return u[:, None] * self.N

    def find(self, name):
        """Which chain holds a line of this name"""
        return next((k for k in self.lines if not k.endswith("|tilt") and name in k.split("+")), None)

    def shift(self, amp):
        return sum((a * self.lines[k][1] for k, a in amp.items() if a), np.zeros_like(self.P))


class Search(Lines):
    """Whole lines move out or in, one by one and in pairs, and the sheet between them follows.

    The solver only walks downhill. Whether a groove goes in or stands out is another valley, so that is tried here first."""

    def __init__(self, sheet, views, seed=3):
        super().__init__(sheet)
        quads = sheet.a[2]
        self.X0, self.seen = sheet.look_at(sheet.a[1], views)
        rng = np.random.default_rng(seed)
        self.pick = [rng.permutation(len(o.g))[:1500] for o in self.seen]
        self.fine = {k: np.asarray(sheet.S @ f) for k, (_, f) in self.lines.items()}
        faces = [set(map(int, f)) for f in quads]
        touch = {k: {i for i, f in enumerate(faces) if f & s} for k, (s, _) in self.lines.items()}
        ks = list(self.lines)
        self.pairs = [(a, b) for i, a in enumerate(ks) for b in ks[i + 1 :] if a.endswith("|tilt") == b.endswith("|tilt") and touch[a] & touch[b]]

    def cost(self, X):
        N, out = net.normals(X, self.sheet.q), []
        for o, i in zip(self.seen, self.pick):
            a = o.at[i]
            d = X[a] - o.eye
            d /= np.linalg.norm(d, axis=1)[:, None]
            A, g, w = light(mirrored(d, N[a]), N[a]), o.g[i], np.ones(len(i))
            for _ in range(4):
                B = A * w[:, None]
                r = g - A @ np.linalg.solve(B.T @ A + np.eye(A.shape[1]) * 2e-3 * len(w), B.T @ g)
                s = 1.4826 * np.median(np.abs(r)) + 1.5
                w = 1 / (1 + (r / (2.5 * s)) ** 2)
            out.append(np.sqrt(np.mean(np.minimum(np.abs(r), 40) ** 2)))
        return float(np.mean(out))

    def price(self, amp):
        return 0.012 * sum((a / self.open[k]) ** 2 for k, a in amp.items())

    def descend(self, amp, end, step=8.0, least=2.0):
        amp = {**dict.fromkeys(self.lines, 0.0), **amp}
        X = self.X0 + sum((a * self.fine[k] for k, a in amp.items() if a), np.zeros_like(self.X0))
        now = self.cost(X) + self.price(amp)
        moves = [((k, 1),) for k in self.lines] + [((a, 1), (b, s)) for s in (-1, 1) for a, b in self.pairs]
        gain = dict.fromkeys(moves, 1.0)
        while step >= least and time.time() < end:
            for m in sorted(moves, key=lambda m: -gain[m]):
                got = []
                for way in (1, -1):
                    a, Xn = dict(amp), X
                    for k, d in m:
                        a[k] += way * step * d
                        Xn = Xn + way * step * d * self.fine[k]
                    if all(abs(a[k]) <= 2.2 * self.open[k] for k, _ in m):
                        got.append((self.cost(Xn) + self.price(a), a, Xn))
                if got:
                    best = min(got, key=lambda x: x[0])
                    gain[m] = now - best[0]
                    if best[0] < now - 0.002:
                        now, amp, X = best
                if time.time() > end:
                    break
            step /= 2
        return now, amp


def chains(on, P):
    """Lines that run on into each other move as one: a step between two doors is no design"""

    def way(s, e):
        d = P[s[0]] - P[s[1]] if e == 0 else P[s[-1]] - P[s[-2]]
        return d / (np.linalg.norm(d) + 1e-9)

    left = {k: list(v) for k, v in on.items() if not k.endswith("~") and not k.startswith("C_") and len(v) > 1}
    while left:
        k = next(iter(left))
        seq, names, grown = left.pop(k), [k], True
        while grown:
            grown = False
            for k2, s2 in list(left.items()):
                hit = next(((e, f) for e in (0, -1) for f in (0, -1) if s2[f] == seq[e] and way(seq, e) @ way(s2, f) < -np.cos(np.radians(25))), None)
                if hit:
                    r = (s2 if hit[1] == 0 else s2[::-1])[1:]
                    seq = seq + r if hit[0] == -1 else r[::-1] + seq
                    names.append(k2)
                    del left[k2]
                    grown = True
        yield names, seq


def mean_error(sheet, V, views):
    rows = sheet.score(V, views)
    return round(float(np.mean([r["error"] for r in rows.values()])), 3) if rows else None


def refine(sheet, views, held, strength=1.0, trust=4.0, seconds=90.0, hints=None, known=None, prove=False):
    """Search, solve, and prove it on photos that took no part. Returns control points, skin at the cage points and the record"""
    P, start, quads, folds, on, middle, W = sheet.a
    if known is not None:  # a trial of the polish loop: the search was done before, only the sheet is solved again
        lines = Lines(sheet)
        by = lines.shift({k: a for k, a in known.items() if k in lines.lines})
        mould = sheet.mold(P + by, W) if getattr(sheet, "mold", None) else None
        if mould:  # the big sheets first, then everything small between them
            Q, held_ = mould.fit().place()
            V0 = fairing.lay(Q, start + by, quads, folds, held_, mould.onto)
            for _ in range(2):
                X0, seen = sheet.look_at(V0, views)
                Q, held_ = mould.fit(seen, X0, sheet.face_of(), net.normals(X0, sheet.q), trust=sheet.form_trust).place()
                V0 = fairing.lay(Q, V0, quads, folds, held_, mould.onto)
            by = Q - P
            sheet.knobs["still"], start = held_, V0 - by
        V, X, info = solve(P + by, start + by, quads, folds, on, middle, W, sheet.paint_at, views, alpha=20.0 * strength, trust=trust, keep=15.0, along=sheet.along, rounds=9, knobs=sheet.knobs)
        if mould:
            V = fairing.lay(P + by, V, quads, folds, held_, mould.onto)
            X = fairing.skin(V, quads, folds)
        sheet.by, proof = by, {}
        if prove and held:  # photos that took no part, asked once at the very end
            plain = fairing.solve(P, start, quads, folds, on, middle, W, 2.0 * strength, along=sheet.along, knobs=sheet.knobs)[0]
            a, b = sheet.score(plain, held), sheet.score(V, held)
            proof = {k: dict(before=a[k], after=b[k]) for k in a if k in b}
        return V, X, dict(used=True, known=True, moved_lines_mm=known, photos=info["photos"], fit_error=mean_error(sheet, V, views), held_out=[h[0] for h in held], proof=proof, unsure=[])
    plain, Xp, _ = fairing.solve(P, start, quads, folds, on, middle, W, 2.0 * strength, along=sheet.along, knobs=sheet.knobs)
    search = Search(sheet, views)
    note = dict(photos=[o.name for o in search.seen], held_out=[h[0] for h in held], panels_not_used=sorted(sheet.skipped))
    if len(search.seen) < 3:
        return plain, Xp, dict(note, used=False, why="Fewer than three photos show enough paint")
    first, unknown = {}, []
    for name, mm in (hints or {}).items():
        k = search.find(name)
        if k:
            first[k] = float(np.clip(mm, -2.2 * search.open[k], 2.2 * search.open[k]))
        else:
            unknown.append(name)
    t = time.time()
    now, amp = search.descend(first, t + 0.5 * seconds)
    # A groove and a ridge can explain the same photos. The other way round is tried where lines moved most.
    unsure = []
    alone = [(k,) for k in search.lines if not k.endswith("|tilt")]
    lean = lambda a, p: a[p[0]] - a[p[1]] if len(p) == 2 else a[p[0]]
    order = sorted([p for p in search.pairs if not p[0].endswith("|tilt")] + alone, key=lambda p: -abs(lean(amp, p)) / len(p))
    for p in order[:3]:
        if time.time() - t > seconds or set(p) & set(first):
            continue
        way = -1.0 if lean(amp, p) > 0 else 1.0
        c, other = search.descend({**amp, **{k: way * s * 1.3 * search.open[k] for k, s in zip(p, (1, -1))}}, t + 1.3 * seconds, 4.0)
        if lean(other, p) * lean(amp, p) < 0 and abs(c - now) < 0.06:
            unsure.append(dict(lines=list(p), this_mm=[round(min((now, amp), (c, other), key=lambda x: x[0])[1][k], 1) for k in p], other_mm=[round(max((now, amp), (c, other), key=lambda x: x[0])[1][k], 1) for k in p], costs=sorted([round(now, 3), round(c, 3)])))
        if c < now:
            now, amp = c, other
    by = search.shift(amp)
    V, X, info = solve(P + by, start + by, quads, folds, on, middle, W, sheet.paint_at, views, alpha=20.0 * strength, trust=trust, keep=15.0, along=sheet.along, rounds=9, knobs=sheet.knobs)
    sheet.by = by
    note |= dict(moved_lines_mm={k: round(a, 1) for k, a in amp.items() if a}, unsure=unsure, hints_without_line=unknown)
    note["fit_error"] = mean_error(sheet, V, views)
    note["fitted"] = [float(np.mean(info["fits"][i])) for i in (0, -1)]
    if held:
        a, b = sheet.score(plain, held), sheet.score(V, held)
        both = [k for k in a if k in b]
        note["proof"] = {k: dict(before=a[k], after=b[k]) for k in both}
        gain = np.mean([a[k]["error"] - b[k]["error"] for k in both]) if both else 0.0
        if gain <= 0.2:
            sheet.by = 0.0
            return plain, Xp, dict(note, used=False, why="The photos that were held out are not explained better, so the shape found was thrown away")
    return V, X, dict(note, used=True)
