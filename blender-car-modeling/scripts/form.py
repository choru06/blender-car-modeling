"""The big sheets first, as a designer draws them: one calm surface around the car, creases laid into it, polygons set down on it.

A net that is smoothed point by point keeps the rhythm of its squares as waves. Here a whole side of the body is one function
with few numbers, height over a calm base shape, so it cannot ripple. A crease changes the slope along its line and nothing else.
The points of the net are then read off."""

from fnmatch import fnmatchcase
import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial import cKDTree
from quality import check
import turn_profile


ROUND = 0.05


def knots(a, b, step):
    n = max(1, int(np.ceil((b - a) / step)))
    return np.r_[[a] * 3, np.linspace(a, b, n + 1), [b] * 3]


def four(t, x):
    """The only four numbers that speak at a place, and the first of them (cubic B-spline after Cox and de Boor)"""
    x = np.clip(x, t[0] + 1e-6, t[-1] - 1e-6)
    i = np.clip(np.searchsorted(t, x, "right") - 1, 3, len(t) - 5)
    N = np.zeros((len(x), 4))
    N[:, 0] = 1.0
    for k in (1, 2, 3):
        keep = np.zeros(len(x))
        for r in range(k):
            right, left = t[i + r + 1] - x, x - t[i + 1 - k + r]
            part = N[:, r] / (right + left)
            N[:, r], keep = keep + right * part, left * part
        N[:, k] = keep
    return N, i - 3


def four_steep(t, x):
    """four, how fast each of the four changes there, and how fast that changes"""
    a, b = t[0] + 1e-6, t[-1] - 1e-6
    out = (x < a) | (x > b)
    x = np.clip(x, a, b)
    i = np.clip(np.searchsorted(t, x, "right") - 1, 3, len(t) - 5)
    N = np.zeros((len(x), 4))
    N[:, 0] = 1.0
    for k in (1, 2, 3):
        if k > 1:  # from the pieces one degree lower
            wide = [k / (t[i + r + 1] - t[i + r + 1 - k]) for r in range(k)]
            step = lambda M: np.stack([(M[:, r - 1] * wide[r - 1] if r else 0) - (M[:, r] * wide[r] if r < k else 0) for r in range(k + 1)], 1)
            D, E = step(N), step(D) if k == 3 else None
        keep = np.zeros(len(x))
        for r in range(k):
            right, left = t[i + r + 1] - x, x - t[i + 1 - k + r]
            part = N[:, r] / (right + left)
            N[:, r], keep = keep + right * part, left * part
        N[:, k] = keep
    D[out] = E[out] = 0
    return N, D, E, i - 3


def grams(t):
    """How the numbers of one direction work together: integrals of the products of value, slope, bend and change of bend. Lengths in 100 mm, any knots"""
    a = np.unique(t)
    g, w = np.polynomial.legendre.leggauss(4)
    x = ((a[:-1] + a[1:])[:, None] / 2 + np.diff(a)[:, None] / 2 * g).ravel()
    w = (np.diff(a)[:, None] / 2 * w).ravel() / 100
    B = BSpline(t, np.eye(len(t) - 4), 3)
    D = [B(x)] + [B.derivative(k)(x) * 100.0**k for k in (1, 2, 3)]
    return [(d * w[:, None]).T @ d for d in D]


def spans(t):
    """grams, but span by span: middles of the spans, number of the first basis function on each, and 4 x 4 products for value, slope, bend, change of bend"""
    a = np.unique(t)
    mid = (a[:-1] + a[1:]) / 2
    g, w = np.polynomial.legendre.leggauss(4)
    first = np.array([int(np.searchsorted(t, m, side="right")) - 4 for m in mid])
    B = BSpline(t, np.eye(len(t) - 4), 3)
    D = [B if k == 0 else B.derivative(k) for k in range(4)]
    out = np.zeros((4, len(mid), 4, 4))
    for s, (m, h, i) in enumerate(zip(mid, np.diff(a) / 2, first)):
        for k in range(4):
            d = D[k](m + h * g)[:, i : i + 4] * 100.0**k
            out[k, s] = (d * (h * w / 100)[:, None]).T @ d
    return mid, first, out


def basis(t, x):
    N, i = four(t, np.asarray(x, float))
    out = np.zeros((len(N), len(t) - 4))
    out[np.arange(len(N))[:, None], i[:, None] + np.arange(4)] = N
    return out


class Flat:
    """Heights over a plane: top looks down, side looks across, flat looks square on to the part itself"""

    def __init__(self, axes=None, P=None, way=None):
        if P is None:
            self.R, self.at = np.eye(3)[list(axes)], np.zeros(3)
        else:
            across = np.abs(P[:, 1]).min() < 1.0  # a pane that runs through the middle of the car
            self.at = P.mean(0) * [1, 0 if across else 1, 1]
            Q = P - self.at
            if across:
                Q = Q * [1, 0, 1]
            n = np.linalg.svd(Q, full_matrices=False)[2]
            n = np.linalg.svd(Q[:, [0, 2]], full_matrices=False)[2][1] if across else n[2]
            n = np.array([n[0], 0, n[1]]) if across else n
            if way is not None:  # which way the metal faces on the whole. A long thin strip does not tell that by its points
                n = np.asarray(way, float) * ([1, 0, 1] if across else 1)
                n = n / np.linalg.norm(n)
            v = np.array([0, 1.0, 0]) if across else np.cross(n, [1.0, 0, 0]) if abs(n[0]) < 0.8 else np.cross(n, [0, 0, 1.0])
            v /= np.linalg.norm(v)
            self.R = np.array([np.cross(v, n), v, n])
        self.even = 1 if abs(self.R[1, 1]) > 0.999 and abs(self.at[1]) < 1e-9 else None

    def __call__(self, p):
        q = (p - self.at) @ self.R.T
        return q[:, :2], q[:, 2]

    def steep(self, p):
        """uv, h, and how each of them changes with the place: h, u, v by x y z"""
        uv, h = self(p)
        return uv, h, *(np.broadcast_to(self.R[k], (len(p), 3)) for k in (2, 0, 1))


class Belt:
    """Heights over a smooth ring around the car, so nose, corner, side and tail are one sheet"""

    def __init__(self, P, power=4.0):
        x0, x1, y1 = P[:, 0].min(), P[:, 0].max(), np.abs(P[:, 1]).max()
        self.mid, a, b = (x0 + x1) / 2, (x1 - x0) / 2, y1
        t = np.linspace(0, np.pi, 6001)
        c, s = -np.cos(t), np.sin(t)
        r = (np.abs(c) ** power + np.abs(s) ** power) ** (-1 / power)
        self.ring = np.c_[self.mid + a * r * c, b * r * s]
        self.s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.ring, axis=0), axis=1))]
        d = np.gradient(self.ring, self.s, axis=0)
        self.out = np.c_[-d[:, 1], d[:, 0]] / np.linalg.norm(d, axis=1)[:, None]
        self.even = 0
        self.low, self.grid = self.ring.min(0) - [900, 0], 12.0  # which piece of the ring is nearest, once for every place of a coarse map
        self.high = self.ring.max(0) + [900, 900]
        x, y = (np.arange(a, b + 12.0, 12.0) for a, b in zip(self.low, self.high))
        self.table = cKDTree(self.ring).query(np.stack(np.meshgrid(x, y, indexing="ij"), -1))[1]
        self.half = (self.s[1:] + self.s[:-1]) / 2
        way = np.gradient(self.out, self.s, axis=0)
        self.round = way[:, 0] * self.out[:, 1] - way[:, 1] * self.out[:, 0]  # how fast the way out turns

    def __call__(self, p):
        return self.find(p)[:2]

    def find(self, p):
        q = p[:, :2] * [1, 1]
        neg = q[:, 1] < 0
        q = np.c_[q[:, 0], np.abs(q[:, 1])]
        k = np.clip(np.rint((q - self.low) / self.grid).astype(int), 0, np.array(self.table.shape) - 1)
        i, last = self.table[k[:, 0], k[:, 1]], len(self.s) - 2
        for turn in range(4):  # and from there straight down to it
            i = np.clip(i, 1, last)
            x, y = q[:, 0] - self.ring[i, 0], q[:, 1] - self.ring[i, 1]
            u = self.s[i] + (x * self.out[i, 1] - y * self.out[i, 0]) / np.maximum(1 + self.round[i] * (x * self.out[i, 0] + y * self.out[i, 1]), 0.2)
            if turn < 3:
                i = np.searchsorted(self.half, u)
        i = np.clip(np.searchsorted(self.s, u) - 1, 0, last)
        f = np.clip((u - self.s[i]) / (self.s[i + 1] - self.s[i]), 0, 1)
        n0, n1 = (self.out[i, k] + f * (self.out[i + 1, k] - self.out[i, k]) for k in (0, 1))
        n = np.stack([n0, n1], 1)
        h = (q[:, 0] - self.ring[i, 0] - f * (self.ring[i + 1, 0] - self.ring[i, 0])) * n0 + (q[:, 1] - self.ring[i, 1] - f * (self.ring[i + 1, 1] - self.ring[i, 1])) * n1
        far = self.s[-1]
        w = np.where(neg, np.where(u < far / 2, -u, 2 * far - u), u)
        return np.c_[w, p[:, 2]], h, n, self.round[i], neg

    def steep(self, p):
        uv, h, n, k, neg = self.find(p)
        self.bow = k  # of the places asked for last
        side = np.where(neg, -1.0, 1.0)
        up, du, dv = np.zeros((3, len(p), 3))
        up[:, 0], up[:, 1] = n[:, 0], n[:, 1] * side
        slow = 1 / np.maximum(1 + k * h, 0.2)
        du[:, 0], du[:, 1] = n[:, 1] * slow * side, -n[:, 0] * slow
        dv[:, 2] = 1
        return uv, h, up, du, dv


class Crease:
    """Beyond its line the sheet turns by a slope that changes calmly along the line and fades where the line fades"""

    def __init__(self, name, uv, fade, wide=380.0):
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(uv, axis=0), axis=1))]
        self.name, self.long, self.fade, self.wide = name, s[-1], fade, wide
        self.s = np.linspace(0, s[-1], max(8, int(s[-1] / 4)))
        self.at = np.stack([np.interp(self.s, s, c) for c in uv.T], 1)
        d = np.gradient(self.at, self.s, axis=0)
        self.side = np.c_[-d[:, 1], d[:, 0]] / (np.linalg.norm(d, axis=1)[:, None] + 1e-9)
        self.tree = cKDTree(self.at)
        self.t = knots(0, s[-1], max(220.0, s[-1] / 5))
        self.n = len(self.t) - 4

    def taper(self, s):
        w = np.ones(len(s))
        for f, x in zip(self.fade, (s, self.long - s)):
            if f > 0:
                k = np.clip(x / f, 0, 1)
                w *= k * k * (3 - 2 * k)
        return w

    def where(self, uv):
        d, i = self.tree.query(uv)
        return np.where(((uv - self.at[i]) * self.side[i]).sum(1) >= 0, d, -d), self.s[i]

    def rows(self, uv):
        d, s = self.where(uv)
        A = basis(self.t, s) * self.taper(s)[:, None]
        k = np.clip((np.abs(d) / self.wide - 0.4) / 0.6, 0, 1)
        near = 1 - k**3 * (10 - 15 * k + 6 * k * k)
        up = np.where(d > 0, d, 0) * near
        return np.hstack([A * up[:, None], A * (up * np.abs(d) / 150)[:, None]])  # another slope, and another roundness


def knots_where(a, b, step, u, angle, turn=18.0):
    """Knots a step apart, or closer where the section turns more than so many degrees within a step"""
    edges = np.linspace(a, b, max(8, int((b - a) / 60)) + 1)
    mid, which = (edges[:-1] + edges[1:]) / 2, np.clip(np.digitize(u, edges) - 1, 0, len(edges) - 2)
    full = np.array([k for k in range(len(mid)) if (which == k).any()], int)
    if len(full) < 4:
        return knots(a, b, step)
    way = np.interp(mid, mid[full], [np.median(angle[which == k]) for k in full])
    way = np.convolve(np.pad(way, 2, mode="edge"), np.ones(5) / 5, "valid")
    dense = 1 / step + np.abs(np.gradient(way, mid)) / turn
    s = np.r_[0, np.cumsum(dense * np.diff(edges))]
    n = max(1, int(np.ceil(s[-1] - 0.2)))
    inner = np.interp(np.linspace(0, s[-1], n + 1), s, edges)
    return np.r_[[inner[0]] * 3, inner, [inner[-1]] * 3]


class Form:
    """height = calm sheet + creases"""

    def __init__(self, chart, uv, creases, step=(230.0, 150.0), turning=None):
        self.chart, self.creases, self.even = chart, creases, chart.even
        lo, hi = uv.min(0) - 30, uv.max(0) + 30
        self.ends = [0.0, chart.s[-1]] if isinstance(chart, Belt) else [0.0]
        if self.even is not None:
            lo[self.even] = min(lo[self.even], -hi[1]) if self.even == 1 else -400.0 if lo[0] < 200 else lo[0]
            if isinstance(chart, Belt) and hi[0] > chart.s[-1] - 200:
                hi[0] = chart.s[-1] + 400
        self.t = [knots(a, b, s) for a, b, s in zip(lo, hi, step)]
        if turning is not None:  # where the sheet runs round a corner of the car it needs its numbers closer together than along the flank
            self.t[0] = knots_where(lo[0], hi[0], step[0], *turning)
        self.n0 = (len(self.t[0]) - 4) * (len(self.t[1]) - 4)

    def energy(self, soft=0.02):
        """What a designer calls fair: a surface may be round, but its roundness may not change quickly (minimum variation, third derivatives in every
        direction). A little of plain bending is added, so that a corner no line holds stays quiet"""
        U, V = grams(self.t[0]), grams(self.t[1])
        third = np.kron(U[3], V[0]) + 3 * np.kron(U[2], V[1]) + 3 * np.kron(U[1], V[2]) + np.kron(U[0], V[3])
        return third + soft * (np.kron(U[2], V[0]) + 2 * np.kron(U[1], V[1]) + np.kron(U[0], V[2]))

    def cells(self):
        """The patches between the knots: their middles on the chart, one row each"""
        u, v = (np.unique(t) for t in self.t)
        u, v = (u[:-1] + u[1:]) / 2, (v[:-1] + v[1:]) / 2
        return np.stack(np.meshgrid(u, v, indexing="ij"), -1).reshape(-1, 2)

    def uneven(self, give, soft=0.02):
        """energy with a say for every patch of cells(): 1 as stiff as ever, less where the metal may give way. A corner that turns tightly must not make
        the whole door soft"""
        (mu, iu, U), (mv, iv, V) = spans(self.t[0]), spans(self.t[1])
        give = np.asarray(give, float).reshape(len(mu), len(mv))
        third = ((3, 0, 1.0), (2, 1, 3.0), (1, 2, 3.0), (0, 3, 1.0), (2, 0, soft), (1, 1, 2 * soft), (0, 2, soft))
        E = sum(w * np.einsum("sab,tcd->stacbd", U[p], V[q]) for p, q, w in third) * give[:, :, None, None, None, None]
        nv = len(self.t[1]) - 4
        at = ((iu[:, None] + np.arange(4))[:, None, :, None] * nv + (iv[:, None] + np.arange(4))[None, :, None, :]).reshape(-1, 16)
        K = np.zeros((self.n0, self.n0))
        np.add.at(K, (at[:, :, None], at[:, None, :]), E.reshape(-1, 16, 16))
        return K

    def tile(self, uv):
        A, B = basis(self.t[0], uv[:, 0]), basis(self.t[1], uv[:, 1])
        return (A[:, :, None] * B[:, None, :]).reshape(len(uv), -1)

    def fold(self, uv):
        """The other half of the car is the same half again"""
        if self.even is None:
            return uv
        uv = uv.copy()
        k = self.even
        uv[:, k] = np.abs(uv[:, k])
        if len(self.ends) > 1:
            far = self.ends[1]
            uv[:, k] = np.where(uv[:, k] > far, 2 * far - uv[:, k], uv[:, k])
        return uv

    def shared(self, uv, e):
        """Mirrored at the middle of the car. A sheet laid flat across it is the same on both sides everywhere; one that runs round the car hands over
        calmly to its own numbers, or there would be a step in the metal where the mirror stops"""
        if not isinstance(self.chart, Belt):
            return np.full(len(uv), 0.5)
        w = 1 - np.clip((np.abs(uv[:, self.even] - e) - 60) / 330, 0, 1)
        return w * w * (3 - 2 * w) / 2

    def rows(self, uv):
        if not self.creases:
            return self.local(uv, 0)[0]
        A = self.tile(uv)
        if self.even is not None:
            for e in self.ends:
                m = uv.copy()
                m[:, self.even] = 2 * e - m[:, self.even]
                w = self.shared(uv, e)[:, None]
                near = w[:, 0] > 0
                if near.any():
                    A[near] = A[near] * (1 - w[near]) + self.tile(m[near]) * w[near]
        f = self.fold(uv)
        return np.hstack([A, *[c.rows(f) for c in self.creases]])

    def speak(self, uv, steep=1):
        """The few numbers that speak at each place, without the creases: which they are and how much each says. steep 1: and how that changes along u and along v. steep 2: and how that changes, uu uv vv"""
        nv = len(self.t[1]) - 4
        four_ = np.arange(4)

        def at(q):
            (A, dA, eA, i), (B, dB, eB, j) = four_steep(self.t[0], q[:, 0]), four_steep(self.t[1], q[:, 1])
            k = ((i[:, None, None] + four_[:, None]) * nv + j[:, None, None] + four_).reshape(len(q), 16)
            pairs = ((A, B), (dA, B), (A, dB), (eA, B), (dA, dB), (A, eB))[: (1, 3, 6)[steep]]
            return k, [(a[:, :, None] * b[:, None, :]).reshape(len(q), 16) for a, b in pairs]

        k, S = at(uv)
        parts = [(np.arange(len(uv)), k, S)]
        if self.even is not None:
            x, y = 1 + self.even, 2 - self.even  # the way across the middle, and the other
            xx, yy = (3, 5) if self.even == 0 else (5, 3)
            for e in self.ends:
                w, dw, ew = self.sharing(uv, e)
                near = np.flatnonzero(w > 0)
                if not len(near):
                    continue

                def share(M, w, dw, ew):
                    """The product of a part and the share it has, and its changes"""
                    if steep > 1:
                        M[xx] = M[xx] * w + 2 * M[x] * dw + M[0] * ew
                        M[4] = M[4] * w + M[y] * dw
                        M[yy] = M[yy] * w
                    if steep:
                        M[x] = M[x] * w + M[0] * dw
                        M[y] = M[y] * w
                    M[0] = M[0] * w
                    return M

                m = uv[near].copy()
                m[:, self.even] = 2 * e - m[:, self.even]
                k, M = at(m)
                if steep:
                    M[x] = -M[x]
                if steep > 1:
                    M[4] = -M[4]
                at_ = np.full(len(uv), -1)
                at_[near] = np.arange(len(near))
                for who, _, Z in parts:  # what was there before takes the rest
                    here = np.flatnonzero(at_[who] >= 0)
                    if len(here):
                        j = near[at_[who[here]]]
                        new = share([z[here] for z in Z], 1 - w[j, None], -dw[j, None], -ew[j, None])
                        for z, q in zip(Z, new):
                            z[here] = q
                parts.append((near, k, share(M, w[near, None], dw[near, None], ew[near, None])))
        return parts

    def sharing(self, uv, e):
        """shared, and how it changes along the way across the middle"""
        if not isinstance(self.chart, Belt):
            return np.full(len(uv), 0.5), np.zeros(len(uv)), np.zeros(len(uv))
        x = uv[:, self.even] - e
        z = (np.abs(x) - 60) / 330
        w, on = 1 - np.clip(z, 0, 1), (z > 0) & (z < 1)
        return w * w * (3 - 2 * w) / 2, np.where(on, -3 * w * (1 - w) * np.sign(x) / 330, 0.0), np.where(on, 3 * (1 - 2 * w) / 330**2, 0.0)

    def local(self, uv, steep=1):
        """rows(uv), and how they change along u and along v"""
        return self.spread(self.speak(uv, int(steep)), (1, 3, 6)[int(steep)], len(uv))

    def spread(self, said, many, n):
        out = np.zeros((many, n, self.n0))
        for who, k, S in said:
            for o, s in zip(out, S):
                o[who[:, None], k] += s  # sixteen numbers of one part are never the same one twice
        return out

    def stands(self, p):
        """How far points stand out of the sheet, and how that changes with x, y, z"""
        uv, h, up, du, dv = self.chart.steep(p)
        c, H = self.c[: self.n0], np.zeros((3, len(p)))
        for who, k, S in self.speak(uv):
            for o, s in zip(H, S):
                o[who] += np.einsum("ni,ni->n", s, c[k])
        return h - H[0], up - H[1][:, None] * du - H[2][:, None] * dv

    def rolls(self, said, up, du, dv):
        """How the way out of the sheet, not yet made one long, changes when a point is moved: 3 x 3 for every point. said: speak(uv, 2) there"""
        c, H = self.c[: self.n0], np.zeros((6, len(up)))
        for who, k, S in said:
            for o, s in zip(H, S):
                o[who] += np.einsum("ni,ni->n", s, c[k])
        cross = lambda a, b: a[:, :, None] * b[:, None, :]
        out = -H[3][:, None, None] * cross(du, du) - H[4][:, None, None] * (cross(du, dv) + cross(dv, du)) - H[5][:, None, None] * cross(dv, dv)
        if isinstance(self.chart, Belt):  # the ground it stands on is round itself
            slow = np.linalg.norm(du, axis=1)
            t = du / (slow[:, None] + 1e-12)
            k = self.chart.bow
            bow = (k * slow)[:, None, None] * cross(t, t)
            out += bow + (H[1] * k * slow**2)[:, None, None] * (cross(up, t) + cross(t, up))
        return out

    def height(self, uv):
        """rows(uv) @ c without the rows: thousands of places are asked for every line and corner"""
        c = self.c[: self.n0].reshape(len(self.t[0]) - 4, len(self.t[1]) - 4)

        def at(q):
            (A, i), (B, j) = four(self.t[0], q[:, 0]), four(self.t[1], q[:, 1])
            return np.einsum("ni,nj,nij->n", A, B, c[i[:, None, None] + np.arange(4)[:, None], j[:, None, None] + np.arange(4)])

        h = at(uv)
        if self.even is not None:
            for e in self.ends:
                w = self.shared(uv, e)
                near = w > 0
                if near.any():
                    m = uv[near].copy()
                    m[:, self.even] = 2 * e - m[:, self.even]
                    h[near] = h[near] * (1 - w[near]) + at(m) * w[near]
        if self.creases:
            f, n = self.fold(uv), self.n0
            for c_ in self.creases:
                R = c_.rows(f)
                h = h + R @ self.c[n : n + R.shape[1]]
                n += R.shape[1]
        return h

    def off(self, p):
        """How far points stand out of the sheet, measured across the base"""
        uv, h = self.chart(p)
        return h - self.height(uv)

    def slope(self, p, e=0.5):
        if not self.creases:
            return self.stands(p)[1]
        return np.stack([(self.off(p + d) - self.off(p - d)) / 2 / e for d in np.eye(3) * e], 1)

    def lean(self, p, e=1.0):
        """How the way across the sheet answers to the numbers: gradient of the height, and its change with every number"""
        if not self.creases:
            uv, _, up, du, dv = self.chart.steep(p)
            return up, du, dv, *self.local(uv)[1:]
        uv, _ = self.chart(p)
        g = lambda f: np.stack([(f(p + d) - f(p - d)) / 2 / e for d in np.eye(3) * e], 1)
        up = g(lambda x: self.chart(x)[1])
        du, dv = g(lambda x: self.chart(x)[0][:, 0]), g(lambda x: self.chart(x)[0][:, 1])
        Ru = (self.rows(uv + [e, 0]) - self.rows(uv - [e, 0])) / 2 / e
        Rv = (self.rows(uv + [0, e]) - self.rows(uv - [0, e])) / 2 / e
        return up, du, dv, Ru, Rv

    def stiff(self, uv, span=70.0, reach=300.0):
        """Change of bend over 300 mm, in mm, along four ways through every point, but never across a crease"""
        out = []
        for a in np.radians([0, 45, 90, 135]):
            way = np.array([np.cos(a), np.sin(a)])
            at = [uv + way * span * k for k in (-1.5, -0.5, 0.5, 1.5)]
            ok = np.ones(len(uv), bool)
            for c in self.creases:
                w = [c.where(self.fold(x)) for x in at]
                side = np.stack([x[0] for x in w])
                here = np.stack([(x[1] > 1) & (x[1] < c.long - 1) & (c.taper(x[1]) > 0.1) for x in w]).any(0)
                ok &= ~((side.min(0) < 0) & (side.max(0) > 0) & here & (np.abs(side).max(0) < 4 * span))
            if ok.any():
                x = [self.rows(u[ok]) for u in at]
                out.append((x[3] - 3 * x[2] + 3 * x[1] - x[0]) * (reach / span) ** 3 / np.sqrt(2 * len(uv)))
        return np.vstack(out)

    def rules(self, inside, stiff):
        """What a sheet does without being asked: calm between its creases, creases that change calmly"""
        S = self.stiff(inside) * np.sqrt(len(inside)) * stiff
        K = np.eye(S.shape[1]) * 1e-7
        i = self.n0
        for c in self.creases:
            for size, dear in ((0.5, 0.05), (0.25, ROUND)):  # a crease turns the sheet. That both sides are also round in different ways needs a reason
                D = np.diff(np.eye(c.n), axis=0)
                K[i : i + c.n, i : i + c.n] += (np.eye(c.n) * dear + D.T @ D) / size**2
                i += c.n
        return S, K


class Mold:
    """All forms of a car, fitted to the drawn lines and to the light in the photos, and the net set down on them"""

    def __init__(self, P, quads, owner, on, W, forms, folds, middle, keep=()):
        self.P0, self.quads, self.on, self.W, self.middle, self.spec, self.keep = P, quads, on, W, middle, forms, set(keep)
        who = np.array([str(o).split("~")[0].split(".")[0] for o in owner])
        half = np.array([P[q, 1].mean() > 0 for q in quads])
        self.of, self.real, self.made, self.data, self.log = {}, {}, {}, {}, {}
        for n, seq in on.items():
            if not n.startswith(("F_", "C_")) and not n.endswith("~"):
                for v in seq:
                    self.real.setdefault(int(v), set()).add(n)
        self.belongs = np.full(len(quads), "", object)
        for name, f in forms.items():
            check(isinstance(f, dict) and set(f) <= {"panels", "over", "step_mm", "stiff", "wide_mm", "free", "trust"} and f.get("over") in ("belt", "top", "side", "flat"), "forms: each needs panels, and over: belt, top, side or flat")
            mine = np.array([any(fnmatchcase(o, k) for k in f["panels"]) for o in who])
            face = mine & half
            check(face.any(), f"forms: no panel fits {name}")
            self.belongs[mine] = name
            ids = np.unique(quads[face])
            have = set(ids.tolist())
            lines = np.array([v for v in ids if v in self.real and v in W and not all(any(fnmatchcase(n, k) for k in f.get("free", ())) for n in self.real[v])])
            chart = Belt(P[half_ids(P)]) if f["over"] == "belt" else Flat(P=P[ids]) if f["over"] == "flat" else Flat((0, 1, 2) if f["over"] == "top" else (0, 2, 1))
            edges = {}
            for q in quads[face]:
                for i in range(4):
                    e = tuple(sorted((int(q[i]), int(q[(i + 1) % 4]))))
                    edges[e] = edges.get(e, 0) + 1
            creases = []
            for n, seq in on.items():
                fold = turn_profile.match(folds, n)
                if n.endswith("~") or fold is None:
                    continue
                run = [int(v) for v in seq]
                inner = [e for e in zip(run[:-1], run[1:]) if edges.get(tuple(sorted(e)), 0) == 2]
                if len(inner) < 2 or len(inner) < 0.6 * (len(run) - 1):  # a kink only where both sides of the line belong to this form
                    continue
                fade = np.atleast_1d(fold.get("fade_mm", [0, 0]) if isinstance(fold, dict) else [0, 0]).astype(float)
                creases.append((n, [v for v in run if v in have], fade if len(fade) == 2 else np.repeat(fade, 2)))
            uv, h = chart(P[lines])
            inside = np.vstack([chart(P[ids])[0], chart(P[quads[face]].mean(1))[0]])
            form = Form(chart, np.vstack([uv, inside]), [], tuple(f.get("step_mm", (230.0, 150.0))))
            form.creases = [Crease(n, form.fold(chart(P[run])[0]), t, float(f.get("wide_mm", 380.0))) for n, run, t in creases]
            self.made[name] = form
            self.data[name] = dict(lines=lines, uv=uv, h=h, A=form.rows(uv), K=form.rules(inside, float(f.get("stiff", 0.1))), some=len(inside), Cov=np.linalg.inv(np.array([W[v] for v in lines])), trust=float(f.get("trust", 1.0)))
            said, sure, i = np.zeros(self.data[name]["A"].shape[1]), np.zeros(self.data[name]["A"].shape[1]), form.n0
            for c in form.creases:  # a turn that was read off the photos is a fact
                seq = on[c.name]
                fold = turn_profile.automatic(turn_profile.match(folds, c.name), P, quads, zip(seq[:-1], seq[1:]))
                deg = turn_profile.degrees(fold, c.name)
                if deg is not None:
                    # The height axis of a fitted plane can face inwards (SVD
                    # has no preferred sign). A ridge always points outside.
                    if isinstance(chart, Flat):
                        F = P[quads[face]]
                        normal = np.cross(F[:, 2] - F[:, 0], F[:, 3] - F[:, 1]).sum(0)
                        if chart.R[2] @ normal < 0:
                            deg = -deg
                    said[i : i + c.n] = -np.tan(np.radians(np.interp(np.linspace(0, 1, c.n), np.linspace(0, 1, len(deg)), deg) if len(deg) > 1 else np.repeat(deg, c.n)))
                    sure[i : i + c.n], sure[i + c.n : i + 2 * c.n] = 1 / 0.01**2, 1 / 0.02**2
                i += 2 * c.n
            self.data[name]["said"] = (said, sure)
            for v in ids:
                self.of.setdefault(int(v), []).append(name)

    def fit(self, seen=(), X=None, face_of=None, others=None, trust=0.05, rounds=6):
        """seen: photos of the paint sampled at fine points X, face_of: the square each belongs to, others: how the rest of the sheet stands"""
        first = not hasattr(self, "c")
        for name, form in self.made.items():
            if not first:
                form.c = form.c.copy()
        at, n = {}, 0
        for name, form in self.made.items():
            m = self.data[name]["A"].shape[1]
            at[name] = slice(n, n + m)
            n += m
        if first:
            self.c = np.zeros(n)
        light = []
        for s in seen:  # which numbers tip the sheet at each point of this photo
            for name, form in self.made.items():
                i = np.flatnonzero(self.belongs[face_of[s.at]] == name)
                if len(i) > 60:
                    p = X[s.at[i]]
                    m = np.where(p[:, 1:2] < 0, [[1, -1, 1]], [[1, 1, 1]]).astype(float)
                    light.append((s, name, i, m, form.lean(p * m)))
        turns = rounds if len(light) else 8
        for turn in range(turns):
            if turn >= 2 and turn % 2 == 0:
                self.agree()
            K, b = np.zeros((n, n)), np.zeros(n)
            for name, form in self.made.items():
                d, k = self.data[name], at[name]
                if first and turn == 0:
                    e = 0.5
                    p = self.P0[d["lines"]]
                    G = np.stack([(form.chart(p + x)[1] - form.chart(p - x)[1]) / 2 / e for x in np.eye(3) * e], 1)
                else:
                    form.c = self.c[k]
                    G = form.slope(d.get("at", self.P0[d["lines"]]))
                sigma = np.sqrt(np.einsum("ni,nij,nj->n", G, d["Cov"], G) + 1.5**2)
                w = 1 / sigma**2
                if not (first and turn == 0):  # a line that is plainly wrong somewhere must not pull the whole side
                    w /= np.maximum(1, np.abs(d["h"] - d["A"] @ self.c[k]) / sigma / 4)
                d["sigma"] = sigma
                if "tight" in d:
                    w = np.where(d["tight"], 1 / 2.0**2, w)
                S, usual = d["K"]
                # A car is calm almost everywhere and turns quickly in few places, as at the tip of a bonnet. Few big turns are cheaper than many small ones.
                much = np.abs(S @ self.c[k])
                calm = 1 / np.maximum(1, much / max(np.median(much) * 2.5, 1e-3)) if much.any() else np.ones(len(S))
                K[k, k] += d["A"].T @ (d["A"] * w[:, None]) + (S * (calm / d["some"])[:, None]).T @ S + usual
                b[k] += d["A"].T @ (d["h"] * w)
                said, sure = d["said"]
                K[k, k] += np.diag(sure)
                b[k] += sure * said
            if light:
                N = {}
                for s, name, i, m, (up, du, dv, Ru, Rv) in light:
                    c = self.c[at[name]]
                    g = up - (Ru @ c)[:, None] * du - (Rv @ c)[:, None] * dv
                    N.setdefault(id(s), np.full((len(s.at), 3), np.nan))[i] = g * m
                rows = {}
                for s, name, i, m, (up, du, dv, Ru, Rv) in light:
                    raw = N[id(s)]
                    if id(s) not in rows:
                        gone = np.isnan(raw[:, 0])
                        raw[gone] = others[s.at[gone]]
                        size = np.linalg.norm(raw, axis=1)
                        full = raw / size[:, None]
                        every = np.zeros_like(X)
                        every[s.at] = full
                        s.fit(X, every)
                        rows[id(s)] = (s, np.zeros((len(s.at), n)), size, full, np.ones(len(raw)))
                    _, L, size, full, ok = rows[id(s)]
                    t = (s.G[i] - (s.G[i] * full[i]).sum(1)[:, None] * full[i]) / size[i][:, None] * m
                    ok[i] = self.data[name]["trust"]
                    L[i[:, None], np.arange(at[name].start, at[name].stop)[None]] = -((t * du).sum(1)[:, None] * Ru + (t * dv).sum(1)[:, None] * Rv)
                for s, L, size, full, ok in rows.values():
                    w = ok * trust * s.k / max(s.s, 4.0) ** 2
                    r = s.r + L @ self.c  # brightness as a line in the numbers around where they stand now
                    B = s.A * w[:, None]
                    C = np.linalg.inv(s.A.T @ B + np.eye(s.A.shape[1]) * 2e-3 * trust * ok.sum() / max(s.s, 4.0) ** 2)
                    LB = L.T @ B
                    tail = s.A.T @ (w * r)
                    K += L.T @ (L * w[:, None]) - LB @ C @ LB.T
                    b += L.T @ (w * r) - LB @ (C @ tail)
            new = np.linalg.solve(K, b)
            self.c = new if first and turn == 0 or not light else self.c + 0.7 * (new - self.c)
            for name, form in self.made.items():
                form.c = self.c[at[name]]
        for name, form in self.made.items():
            form.c = self.c[at[name]]
            d, by = self.data[name], {}
            for v, r, s in zip(d["lines"], d["h"] - d["A"] @ form.c, d["sigma"]):
                for x in self.real[int(v)]:
                    by.setdefault(x, []).append((r, s))
            self.log[name] = dict(numbers=len(form.c), points=len(d["lines"]), creases=[x.name for x in form.creases], off_mm={x: [round(float(np.mean([y[0] for y in r])), 1), round(float(np.sqrt(np.mean([y[0] ** 2 for y in r]))), 1), round(float(np.mean([y[1] for y in r])), 1)] for x, r in by.items()})
        return self

    def agree(self):
        """Two sheets meet in one line. Its place in the photos stands, so both have to come to it"""
        shared = {}
        for v, names in self.of.items():
            if len(names) > 1 and v in self.real and v in self.W:
                shared.setdefault(tuple(names), []).append(v)
        P = self.P0.copy()
        for names, vs in shared.items():
            vs = np.array(vs)
            K = np.linalg.inv(np.array([self.W[v] for v in vs]))
            for _ in range(3):
                G = np.stack([self.made[n].slope(P[vs]) for n in names], 1)
                r = np.stack([self.made[n].off(P[vs]) for n in names], 1) + np.einsum("nki,ni->nk", G, self.P0[vs] - P[vs])
                M = np.einsum("nki,nij,nlj->nkl", G, K, G) + np.eye(len(names)) * 9.0
                P[vs] = self.P0[vs] - np.einsum("nij,nkj,nk->ni", K, G, np.linalg.solve(M, r[:, :, None])[:, :, 0])
        for name, form in self.made.items():
            d = self.data[name]
            d["tight"] = np.array([len(self.of[int(v)]) > 1 and int(v) in self.W for v in d["lines"]])
            d["uv"], d["h"] = form.chart(P[d["lines"]])
            d["A"] = form.rows(d["uv"])
            d["at"] = P[d["lines"]]

    def place(self):
        """The net set down: corners on the lines, squares even, every point on its sheet"""
        P, W, made, groups = self.P0.copy(), self.W, self.made, {}
        for v, names in self.of.items():
            groups.setdefault(tuple(names), []).append(v)
        for names, vs in groups.items():
            vs = np.array(vs)
            K = np.zeros((len(vs), 3, 3))
            for i, v in enumerate(vs):
                K[i] = np.linalg.inv(W[v]) if v in self.real and v in W else np.nan
            for turn in range(6):
                G = np.stack([made[n].slope(P[vs]) for n in names], 1)
                r = np.stack([made[n].off(P[vs]) for n in names], 1)
                if turn == 0:  # a point on no line goes straight on to the sheet
                    g = G / np.linalg.norm(G, axis=2)[:, :, None]
                    free = np.isnan(K[:, 0, 0])
                    K[free] = np.einsum("nki,nkj->nij", g, g)[free] + np.eye(3) * 1e-4
                    for i, v in enumerate(vs):
                        if v in self.middle:
                            K[i, 1], K[i, :, 1] = 0, 0
                M = np.einsum("nki,nij,nlj->nkl", G, K, G) + np.eye(len(names)) * 1e-7
                P[vs] -= np.einsum("nij,nkj,nk->ni", K, G, np.linalg.solve(M, r[:, :, None])[:, :, 0])
        P = self.calm(P)
        fixed = [v for v in self.of if v in self.keep]
        P[fixed] = self.P0[fixed]
        P = spread(P, self.quads, self.on, self.middle, set(self.of) - self.keep, made, {v: tuple(n) for v, n in self.of.items()}, self.real)
        mine = list(self.of)
        far, twin = cKDTree(self.P0).query(self.P0[mine] * [1, -1, 1])
        held = set(mine)
        for v, t, d in zip(mine, twin, far):
            if d < 0.5 and int(t) not in self.of:
                P[t] = P[v] * [1, -1, 1]
                held.add(int(t))
        return P, held

    def calm(self, P):
        """A drawn line is one stroke. What the sheets moved it by is one stroke too, never a ripple of its own"""
        P1 = P.copy()
        for name, seq in self.on.items():
            seq = [int(v) for v in seq if int(v) in self.of]
            if name.endswith("~") or name.startswith(("F_", "C_")) or len(seq) < 5:
                continue
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.P0[seq], axis=0), axis=1))]
            if s[-1] < 1 or (np.diff(s) < 1e-3).any():
                continue
            t, d = s / s[-1], (P1 - self.P0)[seq]
            w = np.ones(len(seq))
            w[[0, -1]] = 4.0
            A = np.vander(t, min(4, len(seq) - 1)) * w[:, None]
            c = np.linalg.lstsq(A, d * w[:, None], rcond=None)[0]
            fine = (A / w[:, None]) @ c
            shut = len(self.on[name]) > 2 and self.on[name][0] == self.on[name][-1]
            if shut:
                continue
            P[seq[1:-1]] = self.P0[seq[1:-1]] + fine[1:-1]
        for v in self.middle:
            P[v, 1] = P1[v, 1]
        moved = [v for v in self.of if np.abs(P[v] - P1[v]).max() > 1e-6]
        for _ in range(4):  # and back on to the sheets, straight
            for v in moved:
                forms = [self.made[n] for n in self.of[v]]
                G = np.stack([f.slope(P[v : v + 1])[0] for f in forms])
                if v in self.middle:
                    G[:, 1] = 0
                r = np.array([f.off(P[v : v + 1])[0] for f in forms])
                P[v] -= G.T @ np.linalg.solve(G @ G.T + np.eye(len(forms)) * 1e-7, r)
        return P

    def onto(self, X, parent):
        """Where fine points of the skin belong, and the way across the sheet there. Points of other panels: nan"""
        T, N = np.full_like(X, np.nan), np.zeros_like(X)
        for name, form in self.made.items():
            i = np.flatnonzero(self.belongs[parent] == name)
            if len(i):
                m = np.where(X[i, 1:2] < 0, [[1, -1, 1]], [[1, 1, 1]])
                p = X[i] * m
                g = form.slope(p)
                L = np.linalg.norm(g, axis=1)
                N[i], T[i] = g / L[:, None] * m, (p - (form.off(p) / L**2)[:, None] * g) * m
        return T, N


def spread(P, quads, on, middle, held, made, names, real, rounds=150):
    """The points between the drawn lines slide on the sheet until the squares are even, and points on a line slide along it.
    Guessed lines are no reason for a crowd. Where drawn lines meet, nothing moves."""
    from scipy.interpolate import CubicSpline
    from scipy.sparse import coo_matrix, diags

    n = len(P)
    E = np.sort(np.stack([quads, np.roll(quads, -1, 1)], 2).reshape(-1, 2), 1)
    e, count = np.unique(E, axis=0, return_counts=True)
    A = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr()
    A = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    rim = set(e[count == 1].ravel().tolist())
    inside = {v for v in held if all(int(w) in held for w in A[v].indices)}
    free = np.array(sorted(v for v in inside if v not in real and v not in middle and len(names[v]) == 1), int)
    P = P.copy()
    tracks = []
    for name, seq in on.items():
        seq = [int(v) for v in seq]
        if name.endswith("~") or name.startswith(("F_", "C_")) or len(seq) < 4:
            continue
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[seq], axis=0), axis=1))]
        if (np.diff(s) < 1e-3).any():
            continue
        may = [i for i in range(1, len(seq) - 1) if seq[i] in held and len(real.get(seq[i], ())) == 1 and seq[i] not in middle and (seq[i] in inside or seq[i] in rim)]
        if may:
            tracks.append((np.array(seq), s, CubicSpline(s, P[seq]), np.array(may), s.copy()))
    form = np.array([names[v][0] for v in free])
    for k in range(rounds):
        if len(free):
            P[free] += 0.7 * ((A @ P)[free] - P[free])
        for seq, s, curve, may, now in tracks:
            t = curve(now[may], 1)
            pull = (A[seq[may]] @ P - P[seq[may]]) * t
            mid = (now[may - 1] + now[may + 1]) / 2 - now[may]
            new = now[may] + 0.35 * (pull.sum(1) / (t * t).sum(1) + mid)
            lo, hi = now[may - 1] * 0.7 + now[may] * 0.3, now[may + 1] * 0.7 + now[may] * 0.3
            now[may] = np.clip(new, lo, hi)
            P[seq[may]] = curve(now[may])
        if len(free) and (k % 10 == 9 or k == rounds - 1):
            for name in set(form):
                i = free[form == name]
                for _ in range(2):
                    g = made[name].slope(P[i])
                    P[i] -= (made[name].off(P[i]) / (g**2).sum(1))[:, None] * g
    return P


def half_ids(P):
    return np.flatnonzero(P[:, 1] >= -0.5)
