"""Lamps, grilles, windows, number plate pockets: chains of lines with rounded corners, each read as what a designer drew. A few sides, straight or in one calm bow, and a radius in every corner.

loops.json: {"plan": "live.json", "body": "body8", "cameras": "request.json", "images": "request.json", "model": {"P1": "render/P1.png"}}. If wanted loops ({name: [line, line, ...]} or patterns of
names, otherwise every chain the drawing holds), views, stay (lines that must not move), as ({"Clad": "moved"}: which of the three forms a line takes, where you have looked and know better).

Read point by point a corner with a radius of 50 mm pulls both lines into a hook, and every edge that runs into it sways. A lens sees that at once, a median of distances never does. So a chain has few
numbers: where its sides would cross without any rounding (the corner on the drawing board), how far each side bows, how large each radius is. These numbers are fitted to all photos at once: the light
across the line is laid beside the light across the same line of the finished body, and the shift between the two is what the line is off (model based tracking, Harris 1990, Drummond and Cipolla 2002).
Every photo may sit aside by a mm or so, as solved cameras do. Leaves live.json with lines and corners, loops.jpg and report.json"""

from collections import defaultdict
from fnmatch import fnmatchcase
import re

import cv2 as cv
import edit
import numpy as np
from quality import check, flag, read, result, write
from scipy.spatial import cKDTree
from tracer import shoot

RES = 1.0  # mm
U = np.arange(-24.0, 24.01, RES)  # mm across a line
FAR = 14.0  # mm a line may lie beside its edge and still be found
STEP = 4.0  # mm along a line
SIGMA = 0.7  # mm a clear edge is read to
ASIDE = 1.2  # mm a photo may sit beside the others
METAL = 0.3  # photos: how loud the finished metal says how deep a line lies
DEEP, WIDE = 2.5, 25.0  # mm a corner may move across the metal and along it, before a photo has spoken
EVEN = 0.7  # mm the edges of one small face may stand off one calm sheet
PART = 4.0  # mm lines that met may miss each other by, before one of them must be wrong
STRAIGHT = 14.0  # degrees below which two lines run on into each other and are one side


def poly(t, k):
    """t (1 - t) times Legendre's polynomials: the first is a bow, the second leans it to one side"""
    x = 2 * t - 1
    P = [np.ones_like(x), x, (3 * x * x - 1) / 2, (5 * x**3 - 3 * x) / 2]
    return 4 * t * (1 - t) * P[k]


class Chain:
    """Sides between corners. x holds the corners on the drawing board, the bows of every side and how far each rounding reaches"""

    def __init__(self, name, lines, C, closed):
        """lines: [(line, turned round)]"""
        self.name, self.lines, self.closed = name, lines, closed
        X = [np.asarray(C[n], float)[:: -1 if back else 1] for n, back in lines]
        way = lambda P, end: _way(P, end)
        self.long = [edit.measure(P)[-1] for P in X]
        # two lines that run on into each other are one side with a place in it where the one becomes the other
        sides = [[0]]
        for i in range(1, len(X)):
            turn = np.degrees(np.arccos(np.clip(way(X[i - 1], -1) @ way(X[i], 0), -1, 1)))
            (sides[-1].append(i) if turn < STRAIGHT else sides.append([i]))
        if closed and len(sides) > 1 and np.degrees(np.arccos(np.clip(way(X[-1], -1) @ way(X[0], 0), -1, 1))) < STRAIGHT:
            sides[0] = sides.pop() + sides[0]
        self.sides = sides
        self.P = [np.vstack([X[i][(1 if k else 0) :] for k, i in enumerate(s)]) for s in sides]
        self.hand = np.vstack([evenly(P) for P in X])
        self.first, self.last = X[0][0].copy(), X[-1][-1].copy()
        self.mirror = [not closed and abs(self.first[1]) < 0.5, not closed and abs(self.last[1]) < 0.5]  # it goes on as its own mirror image there
        self.order = [0] * len(sides)
        self.start()

    def start(self):
        """Corners, bows and roundings of the lines as they are"""
        n = len(self.P)
        core = [_core(P) for P in self.P]
        corners = []
        for i in range(n if self.closed else n + 1):
            a, b = i - 1, i
            if not self.closed and i == 0:
                corners.append(self.first)
            elif not self.closed and i == n:
                corners.append(self.last)
            else:
                corners.append(_cross(*core[a % n][1], *core[b % n][0], self.P[b % n][0]))
        self.C0 = np.array(corners)
        self.k = len(corners)
        size = [np.linalg.norm(self.C0[(i + 1) % self.k] - self.C0[i]) for i in range(n)]
        self.size = np.array(size)
        d = []
        for i in range(self.k):
            if not self.closed and i in (0, self.k - 1):
                d.append(0.0)
                continue
            gap = np.linalg.norm(self.P[i % n] - self.C0[i], axis=1).min()  # how far the line passes from the corner it cuts off
            a, b = self.C0[i - 1] - self.C0[i], self.C0[(i + 1) % self.k] - self.C0[i]
            half = 0.5 * np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))
            d.append(gap * np.cos(half) / max(1 - np.sin(half), 0.05))
        self.d0 = np.array(d)
        self.bows = [np.zeros((1, 3)) for _ in range(n)]
        for _ in range(2):
            for i, P in enumerate(self.P):
                self._bow(i, P)

    def _bow(self, i, P):
        a, b = self.C0[i], self.C0[(i + 1) % self.k]
        w = b - a
        t = np.clip((P - a) @ w / (w @ w), 0, 1)
        if self.half(i):
            return
        far = np.minimum(t * self.size[i] - self.d0[i], (1 - t) * self.size[i] - self.d0[(i + 1) % self.k])
        k = far > 0 if (far > 0).sum() > 5 else np.ones(len(P), bool)
        A = np.stack([poly(t[k], j) for j in range(self.order[i] + 1)], 1)
        R = P[k] - a - t[k][:, None] * w
        self.bows[i] = np.linalg.solve(A.T @ A + 1e-3 * np.eye(A.shape[1]) * k.sum(), A.T @ R)

    def pack(self):
        return np.concatenate([self.C0.ravel(), self.d0, *[b.ravel() for b in self.bows]])

    def unpack(self, x):
        n = 3 * self.k
        C, d, at, bows = x[:n].reshape(-1, 3), x[n : n + self.k], n + self.k, []
        for b in self.bows:
            bows.append(x[at : at + b.size].reshape(-1, 3))
            at += b.size
        return C, d, bows

    def half(self, i):
        """1 for a side that begins on the middle of the car, -1 for one that ends there, else 0"""
        return 1 if self.mirror[0] and i == 0 else -1 if self.mirror[1] and i == len(self.P) - 1 else 0

    def side(self, C, bows, i, t):
        a, b = C[i], C[(i + 1) % self.k]
        way = self.half(i)
        if not way:
            return a + t[:, None] * (b - a) + sum(poly(t, j)[:, None] * v for j, v in enumerate(bows[i]))
        if way < 0:
            a, b, t = b, a, 1 - t
        q = t**2  # over the middle a line runs on as its own mirror image, so there it is level
        X = a + q[:, None] * (b - a) + sum((4 * q * (1 - q) * (2 * q - 1) ** j)[:, None] * v for j, v in enumerate(bows[i]))
        X[:, 1] = t * b[1]
        return X

    def known(self, eyes):
        """What is known before a photo has spoken"""
        d, i = eyes.tree.query(self.C0, k=30)
        N = eyes.N[i].mean(1)
        N /= np.linalg.norm(N, axis=1)[:, None] + 1e-9
        prior = np.zeros((len(self.pack()),) * 2)
        for c in range(self.k):
            S = (np.eye(3) - np.outer(N[c], N[c])) / WIDE**2 + np.outer(N[c], N[c]) / DEEP**2
            if not self.closed and c in (0, self.k - 1):
                if self.mirror[0 if c == 0 else 1]:
                    S = S + np.diag([0, 1e6, 0])
                else:
                    P = self.P[0] if c == 0 else self.P[-1]
                    t = _way(P, 0 if c == 0 else -1)
                    S = S + np.outer(t, t) / 1.0**2  # no photo tells how far a line runs that only passes there
            prior[3 * c : 3 * c + 3, 3 * c : 3 * c + 3] = S
        a = 3 * self.k
        for c in range(self.k):
            prior[a + c, a + c] = 1 / 30.0**2 if self.closed or c not in (0, self.k - 1) else 1e6
        at = a + self.k
        for i_, b in enumerate(self.bows):
            n = 0.5 * (N[i_] + N[(i_ + 1) % self.k])
            n /= np.linalg.norm(n) + 1e-9
            L = self.size[i_]
            for j in range(len(b)):
                wide, deep = max(1.0, L * 0.05) / (1 + 2 * j), np.clip(L * 0.01, 0.6, 2.5) / (1 + j)
                prior[at : at + 3, at : at + 3] = (np.eye(3) - np.outer(n, n)) / wide**2 + np.outer(n, n) / deep**2
                if self.half(i_):
                    prior[at + 1, at + 1] += 1e6
                at += 3
        return prior

    def reach(self, C, d):
        """How far every rounding goes along the side before and after it, as a share of the side"""
        n = len(self.P)
        L = np.array([np.linalg.norm(C[(i + 1) % self.k] - C[i]) for i in range(n)])
        d = np.clip(d, 0, None)
        out = []
        for i in range(n):
            a, b = d[i] / L[i], d[(i + 1) % self.k] / L[i]
            more = max(1.0, (a + b) / 0.94)
            out.append((a / more, b / more))
        return out

    def draw(self, x, step=STEP):
        """-> points of the whole chain, which side each lies on, and where the middle of every corner is"""
        C, d, bows = self.unpack(x)
        n, cut = len(self.P), self.reach(C, d)
        out, of, middles = [], [], {}
        for i in range(n):
            a, b = cut[i]
            L = np.linalg.norm(C[(i + 1) % self.k] - C[i])
            m = max(6, int(L * (1 - a - b) / step) + 1)
            S = self.side(C, bows, i, np.linspace(a, 1 - b, m))
            out.append(S), of.append(np.full(len(S), i))
            j = (i + 1) % n
            if (i + 1) % self.k == 0 and not self.closed or not self.closed and i == n - 1:
                continue
            e = 1e-3
            A0, A1 = self.side(C, bows, i, np.array([1 - b - e, 1 - b]))
            B0, B1 = self.side(C, bows, j, np.array([cut[j][0], cut[j][0] + e]))
            u, v = (A1 - A0) / np.linalg.norm(A1 - A0), (B1 - B0) / np.linalg.norm(B1 - B0)
            top = _cross(A1, u, B0, v, C[(i + 1) % self.k])
            m = max(3, int((np.linalg.norm(top - A1) + np.linalg.norm(B0 - top)) / step) | 1)
            s = np.linspace(0, 1, m + 2)[:, None]
            w = np.cos(0.5 * np.arccos(np.clip(u @ v, -1, 1)))  # a rational curve of the second degree: a true arc where both ways are as long
            R = ((1 - s) ** 2 * A1 + 2 * s * (1 - s) * w * top + s**2 * B0) / ((1 - s) ** 2 + 2 * s * (1 - s) * w + s**2)
            out.append(R[1:-1]), of.append(np.full(m, n + i))
            middles[i] = R[(m + 1) // 2]
        return np.vstack(out), np.concatenate(of), middles

    def course(self):
        if not hasattr(self, "_course"):
            self._course, self._light = self.draw(self.pack())[0], {}
        return self._course

    def light(self, eyes, e, side):
        """How the light changes across this chain in the picture of the model. It lies still, so once is enough"""
        Q = self.course()
        if (e.name, side) not in self._light:
            if side not in self._light:
                self._light[side] = eyes.w.frame(Q * [1, side, 1], eyes.C, eyes.N, eyes.tree)[1]
            M, mm, ok = eyes.strips(e, Q * [1, side, 1], self._light[side], eyes.twins[e.name])
            self._light[e.name, side] = slopes(M, float(np.median(mm[ok])) if ok.any() else 3.0).astype(np.float32), ok
        return self._light[e.name, side]

    def points(self, x, small=22.0):
        """The corners whose rounding is so small that other lines end in their point"""
        d, at, turn = self.unpack(x)[1], self.draw(x)[2], {tuple(r["corner"]): r["turn_deg"] for r in self.radii(x)}
        return [p for i, p in at.items() if d[(i + 1) % self.k] < small and turn.get(tuple(p.round(1).tolist()), 90) > 30]

    def radii(self, x):
        C, d, _ = self.unpack(x)
        out = []
        for i in range(self.k):
            if not self.closed and i in (0, self.k - 1):
                continue
            a, b = C[i - 1] - C[i], C[(i + 1) % self.k] - C[i]
            half = 0.5 * np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))
            out.append(dict(corner=C[i].round(1).tolist(), radius_mm=round(float(d[i] * np.tan(half)), 1), turn_deg=round(float(180 - np.degrees(2 * half)))))
        return out

    def parts(self, x):
        """The chain cut into the lines it is made of -> {line: points in the way they were drawn}"""
        X, of, middles = self.draw(x, 2.5)
        s = edit.measure(X)
        cuts = {}  # where each line ends
        for i, side in enumerate(self.sides):
            if i in middles:
                cuts[side[-1]] = s[np.linalg.norm(X - middles[i], axis=1).argmin()]
            P = self.P[i]
            L = edit.measure(P)
            mine = np.flatnonzero((of == i))
            done = 0
            for a in side[:-1]:
                done += self.long[a]
                q = P[np.abs(L - done).argmin()]
                cuts[a] = s[mine[np.linalg.norm(X[mine] - q, axis=1).argmin()]]
        order = [a for side in self.sides for a in side]
        out, at = {}, 0.0
        total = s[-1]
        if self.closed:
            at = cuts[order[-1]] if order[-1] in cuts else total
            X = np.vstack([X, X[:1]])
            s = edit.measure(X)
            total = s[-1]
        for a in order:
            end = cuts.get(a, total)
            if self.closed and end <= at + 1e-6:
                k = (s > at + 0.4) & (s < total - 0.4)
                j = (s > 0.4) & (s < end - 0.4)
                Y = np.vstack([_at(s, X, at), X[k], X[:1], X[j], _at(s, X, end)])
            else:
                k = (s > at + 0.4) & (s < end - 0.4)
                Y = np.vstack([_at(s, X, at), X[k], _at(s, X, end)])
            at = end
            name, back = self.lines[a]
            out[name] = Y[::-1] if back else Y
        return out


def evenly(P, step=2.0):
    s = edit.measure(P)
    t = np.linspace(0, s[-1], max(3, int(s[-1] / step) + 1))
    return np.stack([np.interp(t, s, c) for c in P.T], 1)


def _at(s, X, x):
    return np.array([[np.interp(x, s, X[:, c]) for c in range(3)]])


def _way(P, end):
    """The way a line runs at its end, told by its middle part and not by the last hand's breadth"""
    s = edit.measure(P)
    a, b = (0.12, 0.5) if end == 0 else (0.5, 0.88)
    w = np.array([np.interp(b * s[-1], s, c) - np.interp(a * s[-1], s, c) for c in P.T])
    return w / (np.linalg.norm(w) + 1e-9)


def _core(P):
    """(place, way) of a side where it leaves its first corner and where it comes to its last one, without what the roundings bend it by"""
    s = edit.measure(P)
    at = lambda x: np.array([np.interp(x * s[-1], s, c) for c in P.T])
    out = []
    for a, b in ((0.25, 0.5), (0.75, 0.5)):
        p, q = at(a), at(b)
        w = p - q
        bend = at(0.5) - 0.5 * (at(0.25) + at(0.75))  # the bow goes on beyond the part that was looked at
        w = w - 2 * bend
        out.append((p, w / (np.linalg.norm(w) + 1e-9)))
    return out


def _cross(p, u, q, v, near):
    """Where two ways cross, or come closest"""
    A = np.stack([u, -v], 1)
    G = A.T @ A
    if np.linalg.det(G) < 0.02:
        return np.asarray(near, float).copy()
    s, t = np.linalg.solve(G, A.T @ (q - p))
    return 0.5 * (p + s * u + q + t * v)


def found(C, names=None, tie=1.0):
    """Chains of the drawing: lines called X_0, X_1 and so on that end where the next one begins"""
    groups = defaultdict(list)
    for n in C:
        m = re.fullmatch(r"(.+)_(\d+)", n)
        if m and not n.startswith(("F_", "C_")) and len(C[n]) > 3:
            groups[m[1]].append((int(m[2]), n))
    out = {}
    for stem, rows in groups.items():
        chain = [n for _, n in sorted(rows)]
        run, k = [[chain[0]]], 0
        for n in chain[1:]:
            ends = [np.linalg.norm(C[run[-1][-1]][a] - C[n][b]) for a in (0, -1) for b in (0, -1)]
            run[-1].append(n) if min(ends) < tie else run.append([n])
        for r in run:
            if len(r) > 1:
                out[stem if len(run) == 1 else f"{stem}.{k}"] = r
                k += 1
    # and lines of any name that end in each other where nothing else ends or passes: the four edges of a number plate pocket
    alone = {n for n in C if not n.startswith(("F_", "C_")) and len(C[n]) > 3 and not any(n in v for v in out.values())}
    every = {n: np.asarray(X, float) for n, X in C.items() if not n.startswith(("F_", "C_")) and len(X) > 3}
    beside = {n: {} for n in alone}
    for n in sorted(alone):
        for e in (0, -1):
            X = every[n][e]
            hit = [(m, f) for m, Y in every.items() if m != n and (np.abs(Y - X).sum(1).min() < 60) and edit.near(Y, X)[1] < tie for f in (min((0, -1), key=lambda f: np.linalg.norm(Y[f] - X)),)]
            if len(hit) == 1 and hit[0][0] in alone and np.linalg.norm(every[hit[0][0]][hit[0][1]] - X) < tie:
                beside[n][e] = hit[0][0]
    seen = set()
    for n in sorted(alone, key=lambda n: (len(beside[n]), n)):
        if n in seen or not beside[n]:
            continue
        run = [n]
        while True:
            ahead = [m for m in beside[run[-1]].values() if m not in run]
            if not ahead:
                break
            run.append(ahead[0])
        seen |= set(run)
        if len(run) > 2 and sum(edit.measure(every[m])[-1] for m in run) < 1600:  # longer than that it is a way around the car, not one opening
            out["+".join(run)] = run
    return {k: v for k, v in out.items() if names is None or any(fnmatchcase(k, p) for p in names)}


def strung(chain, C, tie=1.5):
    """[(line, turned round)] in one direction, and whether it closes"""
    if len(chain) == 1:
        return [(chain[0], False)], False
    a, b = C[chain[0]], C[chain[1]]
    back = min(np.linalg.norm(a[0] - b[0]), np.linalg.norm(a[0] - b[-1])) < min(np.linalg.norm(a[-1] - b[0]), np.linalg.norm(a[-1] - b[-1]))
    out, p = [(chain[0], back)], a[0] if back else a[-1]
    for n in chain[1:]:
        X = C[n]
        back = np.linalg.norm(X[-1] - p) < np.linalg.norm(X[0] - p)
        check(min(np.linalg.norm(X[-1] - p), np.linalg.norm(X[0] - p)) < tie, f"{n} does not begin where the line before it ends")
        out.append((n, back))
        p = X[0] if back else X[-1]
    start = a[-1] if out[0][1] else a[0]
    return out, len(chain) > 2 and np.linalg.norm(start - p) < tie


def slopes(I, mm, soft=1.2):
    """How the light changes across the line, by the same measure in photo and model: as a share of what it changes by at most nearby"""
    s = max(soft, 0.45 * mm) / RES
    G = np.stack([cv.GaussianBlur(np.log(np.maximum(c, 0) + 0.02), (0, 0), sigmaX=s, sigmaY=1.2) for c in I], 0)
    return np.gradient(G, RES, axis=2) * 0.5  # per half mm


LAGS = np.arange(-int(FAR / RES), int(FAR / RES) + 1)  # shifts that are tried, in steps of RES


def alike(photo, model):
    """At every place of the line and for every shift: how much the light of the photo, shifted so far, changes like that of the model"""
    w = np.exp(-((U / 7.0) ** 2))
    M = model * w
    m2 = np.sqrt((M**2).sum((0, 2)))
    k = -LAGS[0]
    wide = np.pad(photo, ((0, 0), (0, 0), (k, k)))
    S = np.lib.stride_tricks.sliding_window_view(wide, photo.shape[2], axis=2)  # colour, place, shift, across
    s2 = np.sqrt(np.lib.stride_tricks.sliding_window_view((wide**2).sum(0), photo.shape[2], axis=1) @ (w**2))
    both = sum((S[c] @ (M[c] * w)[..., None])[..., 0] for c in range(len(photo)))
    score = both / (s2 * m2[:, None] + 1e-9) * np.minimum(1, s2 / 0.03 * RES**0.5)
    return score * (m2 > 0.02 / RES**0.5)[:, None]


def edges(photo):
    """The same without a model: where the light changes most, whichever way. For a crease, that shows its other face when the sun stands elsewhere, and for one the model does not show yet"""
    G = np.sqrt((photo**2).sum(0))
    mid = len(U) // 2
    near = G[:, np.abs(U) <= FAR + 4]
    G = G / np.maximum(near.max(1), 0.012)[:, None]
    return G[:, mid + LAGS]


def shifts(score, ok, taken=None, home=None, lean=0.02):
    """-> how many mm the line lies beside its edge at every place, and how clear that is. taken: places that belong to other lines, True for each shift.
    home: how far the line that was drawn by hand lies beside this one. Of two edges that look alike the one near it is meant"""
    score = np.where(ok[:, None], score, 0)
    if taken is not None:
        score = np.where(taken, 0.0, score)
    score = cv.GaussianBlur(score, (0, 0), sigmaX=0.3 / RES, sigmaY=2.0)  # its neighbours along the line say nearly the same
    score = score - lean * np.abs(LAGS[None] * RES - (0.0 if home is None else np.where(np.isfinite(home), home, 0.0)[:, None]))
    j = score.argmax(1)
    e, r = np.clip(j, 1, len(LAGS) - 2), np.arange(len(j))
    a, b, c = score[r, e - 1], score[r, e], score[r, e + 1]
    sub = np.clip(0.5 * (a - c) / np.where(np.abs(a - 2 * b + c) < 1e-9, 1, a - 2 * b + c), -0.5, 0.5)
    rival = np.where(np.abs(LAGS[None] + LAGS[-1] - j[:, None]) * RES > 3, score, -1).max(1)  # a second place that is as good makes the first one doubtful
    sure = np.clip((b - 0.45) / 0.35, 0, 1) * np.clip((b - rival) / 0.12, 0.15, 1) * (ok & (j > 0) & (j < len(LAGS) - 1))
    return (e + sub + LAGS[0]) * RES, sure


def aside(P, sides, X, side, k=1):
    """How far another line lies beside every place of this one, in mm, + to the second side. inf where it is far away"""
    d, i = cKDTree(X * [1, side, 1]).query(P, k=[k], distance_upper_bound=FAR + 8)
    d, i = d[:, 0], i[:, 0]
    u, ok = np.full(len(P), np.inf), np.isfinite(d)
    v = (X * [1, side, 1])[i[ok]] - P[ok]
    a, b = (v * sides[0][1][ok]).sum(1), (v * sides[1][1][ok]).sum(1)
    u[ok] = np.where(b > a, b, -a)
    return u


def beside(P, sides, others, side, room=3.0):
    """Which shifts belong to another line that runs along beside this one: its edge is not the one that is looked for"""
    taken = np.zeros((len(P), len(LAGS)), bool)
    for X in others:
        taken |= np.abs(LAGS[None] * RES - aside(P, sides, X, side)[:, None]) < room
    return taken


class Eyes:
    """The photos, the pictures of the model through the same cameras, and the finished metal"""

    def __init__(self, folder, cams, photos, model):
        import witness

        self.w = witness
        X, q, owner, C, N = witness.metal(folder)
        self.C, self.N, self.tree = C, N, cKDTree(C)
        self.eyes, self.twins = [], {}
        for v, f in photos.items():
            im = cv.imread(str(f))
            check(im is not None and im.shape[1] == cams[v]["width"], f"{v}: the photo is not the one its camera was solved for")
            self.eyes.append(witness.Look(v, cams[v], im, X, q, owner))
            m, _ = witness.twin(model[v])
            check(m.shape[:2] == im.shape[:2], f"{v}: the picture of the model must be as large as the photo")
            self.twins[v] = witness.tones(m)

    def strips(self, e, P, sides, tones):
        keep, e.lin = e.lin, tones
        I, mm, ok = self.w.strip(e, P, sides, U)
        e.lin = keep
        return I.transpose(2, 0, 1), mm, ok


def known_to(chain, x, H, eyes, creased, own, others=(), loosely=8.0):
    """How well photos alone know every line of a chain, each way on its own: {line: [[share of its length, xx, yy, zz, xy, xz, yz in mm^2], ...]}.
    What the drawing said does not count: a depth nobody has seen is not known because it was drawn"""
    H = H - chain.known(eyes) + np.eye(len(x)) / loosely**2
    V = np.linalg.inv(H + np.eye(len(x)) * 1e-9)
    P, _, _ = chain.draw(x)
    J = np.zeros((len(P), 3, len(x)))
    for c in range(len(x)):
        y = x.copy()
        y[c] += 0.05
        J[:, :, c] = (chain.draw_at(y, x) - chain.draw_at(x, x)) / 0.05
    S = np.einsum("nik,kl,njl->nij", J, V, J)
    tree, out = cKDTree(P), {}
    for n, Y in chain.parts(x).items():
        s = edit.measure(Y)
        k = np.unique(np.linspace(0, len(Y) - 1, max(3, min(12, int(s[-1] / 60) + 2))).astype(int))
        M = S[tree.query(Y[k])[1]]
        out[n] = [[round(float(s[i] / s[-1]), 3), *(round(float(m[a, b]), 3) for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)))] for i, m in zip(k, M)]
    return out


def fit(chain, eyes, creased, own, rounds=9, skip=(), stay=1.0, others=(), x=None, wide=False, meets=(), lies=(), rooms=()):
    """The numbers of one chain from all photos. own: the same chain as it lies on the body whose pictures are looked at. meets: (corner, curve, mm) of other lines it has to cross there. lies: (weight, sheet, where) of small faces it is an edge of. rooms: (corner, curve, way there, mm): so far away the other edge of a strip has to stay. -> x, readings"""
    x0 = chain.pack()
    late = x is not None
    x = x0.copy() if x is None else x.copy()
    read_ = x.copy()
    prior = chain.known(eyes) / stay
    Q = own.course()
    seen = []
    for turn in range(rounds):
        P, of, _ = chain.draw(x)
        far = FAR if wide else 6.0 if late else FAR if turn < 3 else 8.0 if turn < 6 else 5.0
        J3 = np.zeros((len(P), 3, len(x)))
        for c in range(len(x)):  # what every number moves
            h = 0.05
            y = x.copy()
            y[c] += h
            J3[:, :, c] = (chain.draw_at(y, x) - chain.draw_at(x, x)) / h
        H, g, seen = prior.copy(), prior @ (x0 - x), []
        if meets or lies or rooms:  # where a line lies in space says nothing about how round its corners are. That was read already
            c = np.arange(3 * chain.k, 4 * chain.k)
            H[c, c] += 1 / 1.0**2
            g[c] += (read_[c] - x[c]) / 1.0**2
        # A line lies on the metal. Photos that all look along it see 13 mm of depth where there is none, only because their cameras are a pixel off, so the metal has a say as loud as that of a few photos
        dist, i = eyes.tree.query(P, k=8)
        w = np.exp(-((dist / (dist[:, :1] + 6.0)) ** 2))
        n = (eyes.N[i] * w[..., None]).sum(1)
        n /= np.linalg.norm(n, axis=1)[:, None] + 1e-9
        out = (np.einsum("ijk,ik->ij", P[:, None] - eyes.C[i], n) * w).sum(1) / w.sum(1)
        A = np.einsum("nj,njk->nk", n, J3)
        w = METAL * STEP / 25.0 / (1.5**2 + (np.maximum(dist[:, 0] - 8, 0) / 2) ** 2) / (1 + (out / 8.0) ** 2)
        H += (A * w[:, None]).T @ A
        g -= (A * w[:, None]).T @ out
        for X, curve, mm in meets:
            gap = passing(P, curve, X)
            if gap:
                k, n, r = gap
                a_ = n @ J3[k]
                w = max(0.0, 1 - (r / (4 * PART)) ** 2) ** 2 / mm**2  # what misses by more never met on the car: there the drawing lacks a corner, and no line is bent for that
                H += np.outer(a_, a_) * w
                g -= a_ * r * w
        for X, curve, way, least in rooms:
            k = int(np.linalg.norm(P - X, axis=1).argmin())
            lack = least - float((edit.near(curve, P[k])[0] - P[k]) @ way)
            if 0 < lack < 3 * least:
                a_ = way @ J3[k]
                H += np.outer(a_, a_) / 0.5**2
                g -= a_ * lack / 0.5**2
        for much, sheet, where in lies:
            k = np.flatnonzero(cKDTree(where).query(P)[0] < 9.0)
            if len(k):
                r, n = sheet(P[k])
                A = np.einsum("nj,njk->nk", n, J3[k])
                w = much * STEP / 25.0 / EVEN**2 / (1 + (r / 10.0) ** 2)
                H += (A * w[:, None]).T @ A
                g -= (A * w[:, None]).T @ r
        for side in (1, -1):
            m = np.array([1, side, 1])
            Ps, Qs = P * m, Q * m
            fr = eyes.w.frame(Ps, eyes.C, eyes.N, eyes.tree)[1]
            near = cKDTree(Qs).query(Ps)[1]
            taken, home = beside(Ps, fr, others, side) if len(others) else None, aside(Ps, fr, chain.hand, side)
            t = np.gradient(Ps, axis=0)
            t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9
            for e in eyes.eyes:
                if e.name in skip:
                    continue
                M, okq = own.light(eyes, e, side)
                I, mm, ok = eyes.strips(e, Ps, fr, e.tones)
                ok = ok & okq[near] & (mm < 6)
                if ok.sum() < 8:
                    continue
                px = float(np.median(mm[ok]))
                G_ = slopes(I, px)
                score = edges(G_) if creased else alike(G_, M[:, near])
                s, sure = shifts(score, ok, taken, home)
                k = np.flatnonzero((sure > 0.05) & (np.abs(s) < far))
                if len(k) < 6:
                    continue
                # mm across the line, as this photo sees it
                p = shoot(e.e.c, e.e.size, Ps[k])
                b = np.where(s[k][:, None] < 0, -fr[0][1][k], fr[1][1][k])  # to the second side is +
                q = shoot(e.e.c, e.e.size, Ps[k] + b * 1.0)
                n = q - p
                L = np.linalg.norm(n, axis=1)
                n /= L[:, None]
                G = np.zeros((len(k), 2, 3))
                for a_ in range(3):
                    G[:, :, a_] = (shoot(e.e.c, e.e.size, Ps[k] + np.eye(3)[a_] * m) - p)
                A = np.einsum("ni,nij,njk->nk", n / L[:, None], G, J3[k])
                r = s[k]
                w = sure[k] / (1 + (r / (2.0 if late or turn > 4 else 5.0)) ** 2) / (SIGMA**2 + (0.35 * px) ** 2)
                w = w * STEP / 25.0  # what lies within an inch errs together
                B = n / L[:, None]  # the photo as a whole may sit aside
                seen.append(dict(photo=e.name, side=side, k=k, of=of[k], many=len(P), s=r, sure=sure[k], px=px))
                V = np.linalg.inv(np.eye(2) / (ASIDE / px) ** 2 + B.T @ (B * w[:, None]))
                AW, BW = A * w[:, None], B * w[:, None]
                S = AW.T @ B
                H += AW.T @ A - S @ V @ S.T
                g += AW.T @ r - S @ (V @ (BW.T @ r))
        z = np.linalg.solve(H + 1e-9 * np.eye(len(H)), g)
        big = np.abs(z[: 3 * chain.k]).max() if chain.k else np.abs(z).max()
        x = x + z * min(1.0, 12.0 / max(big, 1e-9))
        a = 3 * chain.k
        x[a : a + chain.k] = np.clip(x[a : a + chain.k], 0.0, 0.6 * chain.size.max())
        if (late and turn > 1 or turn > 4) and np.abs(z).max() < 0.02:
            break
    return x, seen, H


def passing(P, Q, X, near=45.0):
    """How far two lines miss each other close to a corner, and the direction neither of them can close by running on: k of P, direction, mm"""
    a, b = (np.flatnonzero(np.linalg.norm(Y - X, axis=1) < near) for Y in (P, Q))
    if len(a) < 2 or len(b) < 2:
        return None
    d, j = cKDTree(Q[b]).query(P[a])
    i = int(d.argmin())
    k, m = int(np.clip(a[i], 1, len(P) - 2)), int(np.clip(b[j[i]], 1, len(Q) - 2))
    t, u, v = P[k + 1] - P[k - 1], Q[m + 1] - Q[m - 1], P[a[i]] - Q[b[j[i]]]
    t, u = t / (np.linalg.norm(t) + 1e-9), u / (np.linalg.norm(u) + 1e-9)
    n = np.cross(t, u)
    if np.linalg.norm(n) < 0.2:  # side by side: all that is not along them
        n = v - (v @ t) * t
        if np.linalg.norm(n) < 0.05:
            return None
    n = n / np.linalg.norm(n)
    return a[i], n, float(n @ v)


def draw_at(self, y, x):
    """The points draw(x) would give with other numbers: as many on every side and in every rounding, so that they can be told apart"""
    C, d, bows = self.unpack(x)
    n, cut = len(self.P), self.reach(C, d)
    counts = [max(6, int(np.linalg.norm(C[(i + 1) % self.k] - C[i]) * (1 - cut[i][0] - cut[i][1]) / STEP) + 1) for i in range(n)]
    arcs = {}
    X, of, _ = self.draw(x)
    for i in range(n):
        arcs[i] = int((of == n + i).sum())
    C, d, bows = self.unpack(y)
    cut, out = self.reach(C, d), []
    for i in range(n):
        a, b = cut[i]
        out.append(self.side(C, bows, i, np.linspace(a, 1 - b, counts[i])))
        if not arcs[i]:
            continue
        j, e = (i + 1) % n, 1e-3
        A0, A1 = self.side(C, bows, i, np.array([1 - b - e, 1 - b]))
        B0, B1 = self.side(C, bows, j, np.array([cut[j][0], cut[j][0] + e]))
        u, v = (A1 - A0) / np.linalg.norm(A1 - A0), (B1 - B0) / np.linalg.norm(B1 - B0)
        top = _cross(A1, u, B0, v, C[(i + 1) % self.k])
        s = np.linspace(0, 1, arcs[i] + 2)[1:-1, None]
        w = np.cos(0.5 * np.arccos(np.clip(u @ v, -1, 1)))
        out.append(((1 - s) ** 2 * A1 + 2 * s * (1 - s) * w * top + s**2 * B0) / ((1 - s) ** 2 + 2 * s * (1 - s) * w + s**2))
    return np.vstack(out)


Chain.draw_at = draw_at


def cost(chain, seen):
    """What the photos still miss, in squares of what an edge can be read to. An inch of line in one photo counts once"""
    return sum(float((r["sure"] * np.minimum((r["s"] / SIGMA) ** 2, 20)).sum()) for r in seen) * STEP / 25


def sways(chain, seen, least=0.7):
    """Sides that all photos together see beside the line in one stretch, not here and there"""
    if not seen:
        return []
    m = seen[0]["many"]
    of, a, w, n = np.full(m, -1), np.zeros(m), np.zeros(m), np.zeros(m)
    for r in seen:
        of[r["k"]] = r["of"]
        a[r["k"]] += r["s"] * r["sure"]
        w[r["k"]] += r["sure"]
        n[r["k"]] += r["sure"] > 0.2
    out = []
    for i in range(len(chain.P)):
        mine = np.flatnonzero(of == i)
        if len(mine) < 12:
            continue
        off = [a[b].sum() / w[b].sum() if w[b].sum() > 1 and np.median(n[b]) >= 2 else 0.0 for b in np.array_split(mine, max(3, len(mine) // 8))]
        if np.max(np.abs(off)) > least:
            out.append(i)
    return out


def drawn(chain, eyes, creased, own, others=(), most=3, **how):
    """As few numbers as do: every side begins as a straight line with a bow, and gets one more only where all photos ask for it"""
    x, seen, H = fit(chain, eyes, creased, own, others=others, **how)
    for _ in range(most):
        ask = [i for i in sways(chain, seen) if chain.order[i] < most]
        if not ask:
            break
        was, before = (x, seen, H, [b.copy() for b in chain.bows], list(chain.order)), cost(chain, seen)
        C, d, bows = chain.unpack(x)
        for i in ask:
            chain.order[i] += 1
            chain.bows[i] = np.vstack([chain.bows[i], np.zeros((1, 3))])
            bows[i] = np.vstack([bows[i], np.zeros((1, 3))])
        y = np.concatenate([C.ravel(), d, *[b.ravel() for b in bows]])
        x, seen, H = fit(chain, eyes, creased, own, others=others, x=y, rounds=5, **how)
        if cost(chain, seen) > before - max(6.0 * len(ask), (0.12 if max(chain.order) < 2 else 0.3) * before):  # it did not pay for the numbers it took. A third one lets a side sway, so it costs more
            x, seen, H, chain.bows, chain.order = was
            break
    return x, seen, H


def users(panels):
    """{line: panels that have an edge on it}"""
    out = defaultdict(set)

    def walk(p, x):
        if isinstance(x, list):
            for y in x:
                walk(p, y)
        elif isinstance(x, str) and ":" in x:
            out[x.split(":", 1)[0].strip()].add(p)

    for p, sides in panels.items():
        walk(p, sides)
    return out


def creases(plan):
    """Lines with the same material on both sides and no gap: there only the light tells the two faces apart"""
    look, gaps = plan.get("look") or [], plan.get("gaps") or {}
    of = lambda p: next((m for k, m in look if fnmatchcase(p, k)), "paint")
    out = set()
    for n, ps in users(plan["panels"]).items():
        gap = next((g for k, g in reversed(list(gaps.items())) if fnmatchcase(n, k)), "none") if isinstance(gaps, dict) else "none"
        if len(ps) > 1 and len({of(p) for p in ps}) == 1 and gap == "none":
            out.add(n)
    return out


class Carried(Chain):
    """A line no few numbers draw, like a wheel arch or a door edge that follows three panels: it keeps its form and is moved as a whole, turned, bowed and leaned a little"""

    def __init__(self, name, lines, C, closed, many=4):
        self.name, self.lines, self.closed = name, lines, closed
        X = [np.asarray(C[n], float)[:: -1 if back else 1] for n, back in lines]
        self.long = [edit.measure(P)[-1] for P in X]
        self.hand = np.vstack([evenly(P) for P in X])
        P = np.vstack([Y[(1 if k else 0) :] for k, Y in enumerate(X)])
        self.X = evenly(P, STEP)
        self.t = edit.measure(self.X) / edit.measure(self.X)[-1]
        self.first, self.last = P[0].copy(), P[-1].copy()
        self.mirror = [not closed and abs(self.first[1]) < 0.5, not closed and abs(self.last[1]) < 0.5]
        self.P, self.sides, self.order, self.bows = [P], [list(range(len(X)))], [many - 1], [np.zeros((many, 3))]
        x = 2 * self.t - 1
        if closed:
            a = 2 * np.pi * self.t
            self.B = np.stack([np.ones_like(a), np.cos(a), np.sin(a), np.cos(2 * a), np.sin(2 * a)][: many + 1], 1)
            self.bows = [np.zeros((self.B.shape[1], 3))]
        else:
            if self.mirror[0] != self.mirror[1]:  # it is half of a line that is its own mirror image: no lean and no half bow in the middle
                x = 2 * (self.t if self.mirror[0] else 1 - self.t) ** 2 - 1
            self.B = np.stack([np.ones_like(x), x, (3 * x * x - 1) / 2, (5 * x**3 - 3 * x) / 2][:many], 1)
        self.k = 0
        self.C0, self.size = P[[len(P) // 2]], np.array([edit.measure(P)[-1]])

    def pack(self):
        return self.bows[0].ravel().copy()

    def draw(self, x, step=STEP):
        D = self.B @ x.reshape(-1, 3)
        if self.mirror[0] or self.mirror[1]:  # over the middle it stays level
            for on, e in zip(self.mirror, (0, -1)):
                if on:
                    D[:, 1] *= np.minimum(1, np.abs(self.X[:, 1] - self.X[e, 1]) / 40.0)
        return self.X + D, np.zeros(len(self.X), int), {}

    def draw_at(self, y, x):
        return self.draw(y)[0]

    def radii(self, x):
        return []

    def points(self, x):
        return []

    def known(self, eyes):
        N = eyes.N[eyes.tree.query(self.X)[1]].mean(0)
        N /= np.linalg.norm(N) + 1e-9
        n = self.B.shape[1]
        P = np.zeros((3 * n, 3 * n))
        for j in range(n):
            S = (np.eye(3) - np.outer(N, N)) / (8.0 / (1 + j)) ** 2 + np.outer(N, N) / (2.0 / (1 + j)) ** 2
            if not self.closed and j == 0:
                t = _way(self.P[0], 0) + _way(self.P[0], -1)
                S = S + np.outer(t, t) / max(t @ t, 1e-9)
            P[3 * j : 3 * j + 3, 3 * j : 3 * j + 3] = S
        return P


def worth(seen):
    """One number for how well a line fits photos that had no say in it: the usual miss and half the worst tenth"""
    m = spread(seen)
    return (m[0] + 0.5 * m[1], m, len({r["photo"] for r in seen})) if m else (np.inf, None, 0)


def folds(eyes):
    """The photos in two halves that both go around the car"""
    away = {e.name: np.degrees(np.arctan2(e.e.eye[1], e.e.eye[0])) for e in eyes.eyes}
    order = sorted(away, key=away.get)
    return order[::2], order[1::2]


def proved(chain, x, eyes, creased, own, others=()):
    """The same line fitted to one half of the photos and held against the other, both ways round"""
    seen = []
    for mine, yours in (folds(eyes), folds(eyes)[::-1]):
        y, _, _ = fit(chain, eyes, creased, own, rounds=4, skip=mine, others=others, x=x)
        seen += fit(chain, eyes, creased, own, rounds=1, skip=yours, others=others, x=y, wide=True)[1]
    return worth(seen)


def choose(name, rows, C, M, eyes, creased, others=(), gain=0.93, only=None):
    """Few numbers, the old form moved a little, or the line as it was: whatever photos that had no say like best. Few numbers win a draw, for that is how cars are drawn"""
    lines, closed = strung(rows, C)
    metal = all(n in M and len(M[n]) > 3 for n in rows)
    tried = {}
    own_ = Carried(name, lines, M if metal else C, closed)
    as_is = Carried(name, lines, C, closed)
    zero = as_is.pack()
    tried["as drawn"] = (worth(fit(as_is, eyes, creased, own_, rounds=1, others=others, x=zero, wide=True)[1]), as_is, zero, None)
    for kind, make in (("few numbers", Chain), ("moved", Carried)):
        if make is Chain and any(hooked(np.asarray(C[n], float), 90.0 if len(rows) > 1 else 40.0) for n in rows):  # a line that turns a corner on its way is no side. Near its ends that is the rounding of its corner
            continue
        try:
            chain = make(name, lines, C, closed)
            x, seen, H = drawn(chain, eyes, creased, own_, others=others)
        except np.linalg.LinAlgError:
            continue
        tried[kind] = (proved(chain, x, eyes, creased, own_, others), chain, x, seen)
    base = tried["as drawn"][0][0]
    best = min((k for k in tried if k != "as drawn"), key=lambda k: tried[k][0][0] * (0.9 if k == "few numbers" else 1.0), default="as drawn")
    if only in tried:
        return only, tried, own_
    if best != "as drawn" and not tried[best][0][0] < gain * base:
        best = "as drawn"
    return best, tried, own_


def hooked(X, room=40.0, turn=35.0):
    """A line with a corner inside: much of a turn in a hand's breadth, away from its ends"""
    s = edit.measure(X)
    if s[-1] < 4 * room:
        return False
    t = np.arange(room, s[-1] - room + 1, 10.0)
    at = lambda u: np.stack([np.interp(u, s, c) for c in X.T], 1)
    a, b = at(t - 20) - at(t - 40), at(t + 40) - at(t + 20)
    c = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    return bool(np.degrees(np.arccos(np.clip(c, -1, 1))).max() > turn)


def spread(seen):
    """How far the line lies beside its edge: usual and worst tenth, in mm, over all photos"""
    s = np.concatenate([np.abs(r["s"]) for r in seen]) if seen else np.zeros(0)
    w = np.concatenate([r["sure"] for r in seen]) if seen else np.zeros(0)
    if len(s) < 5:
        return None
    o = np.argsort(s)
    c = np.cumsum(w[o]) / w.sum()
    return [round(float(s[o][np.searchsorted(c, q).clip(0, len(s) - 1)]), 2) for q in (0.5, 0.9)]


def longer(X, more=60.0):
    """The curve and what it would run on to at both ends, straight on. Not over the middle of the car"""
    out = [X]
    s = edit.measure(X)
    for e in (0, -1):
        if abs(X[e, 1]) < 0.5 or s[-1] < 1:
            continue
        k = np.searchsorted(s, min(15.0, 0.3 * s[-1])) if e == 0 else np.searchsorted(s, s[-1] - min(15.0, 0.3 * s[-1]))
        t = X[e] - X[min(k, len(X) - 2) if e else max(k, 1)]
        t = t / (np.linalg.norm(t) + 1e-9)
        ray = X[e] + np.linspace(more, 2, 30)[:, None] * t
        out = [ray, *out] if e == 0 else [*out, ray[::-1]]
    return np.vstack(out)


def crossing(X, curves, rounds=20, stay=0.02):
    """The place where curves meet, seen from a place near it. Where they run nearly side by side it stays where it is"""
    X0 = X = np.asarray(X, float)
    for _ in range(rounds):
        A, b = np.eye(3) * stay, X0 * stay
        for P, w in curves:
            foot, _, i = edit.near(P, X)
            k = int(np.clip(round(i), 1, len(P) - 2))
            t = P[k + 1] - P[k - 1]
            t /= np.linalg.norm(t) + 1e-9
            S = w * (np.eye(3) - np.outer(t, t))
            A += S
            b = b + S @ foot
        Y = np.linalg.solve(A, b)
        done = np.linalg.norm(Y - X) < 1e-3
        X = X + np.clip(Y - X, -25, 25)
        if done:
            break
    return X


def between(P, a, b):
    """The part of a curve from the place nearest to a to the place nearest to b"""
    s = edit.measure(P)
    at = [np.interp(edit.near(P, x)[2], np.arange(len(P)), s) for x in (a, b)]
    lo, hi = sorted(at)
    k = (s > lo + 0.3) & (s < hi - 0.3)
    Y = np.vstack([_at(s, P, lo), P[k], _at(s, P, hi)])
    return Y if at[0] <= at[1] else Y[::-1]


def pointed(Y, e, most=45.0, bend=18.0):
    """A line that ends in the point of a wedge, where its chain turns back on itself. The rounding there is smaller than a cell of the net: drawn as it is the line overshoots and comes back,
    and the faces beside it fold. It runs calmly into the point instead, and the bevel rounds it"""
    P = np.asarray(Y, float)[:: -1 if e == 0 else 1]
    s = edit.measure(P)
    unit = lambda v: v / (np.linalg.norm(v) + 1e-9)
    for back in np.arange(6.0, min(most, 0.5 * s[-1]), 1.0):
        a, t = _at(s, P, s[-1] - back), unit(_at(s, P, s[-1] - back) - _at(s, P, max(s[-1] - back - 6.0, 0.0)))[0]
        chord = P[-1] - a[0]
        if unit(chord) @ t > np.cos(np.radians(bend)):
            u = np.linspace(0, 1, max(4, int(back / 2)))[:, None]
            tail = (1 - u) ** 2 * a + 2 * u * (1 - u) * (a + 0.5 * np.linalg.norm(chord) * t) + u**2 * P[-1]
            P = np.vstack([P[s < s[-1] - back - 0.3], tail])
            break
    return P[:: -1 if e == 0 else 1]


def around(P, a, b, like):
    """The same on a closed curve. Of its two ways round the one that runs along the line as it was"""
    P = P[:-1]
    i, j = (int(np.linalg.norm(P - x, axis=1).argmin()) for x in (a, b))
    n = len(P)
    ways = [P[np.arange(i, i + (j - i) % n + 1) % n], P[np.arange(i, i - (i - j) % n - 1, -1) % n]]
    tree = cKDTree(like)
    return min((Y for Y in ways if len(Y) > 2), key=lambda Y: tree.query(Y)[0].mean())


def corners(C, nodes):
    """{corner: lines on it}, {line: {0 or -1: the corner it ends in}} of a drawing"""
    use, ends = defaultdict(set), defaultdict(dict)
    for k, X in nodes.items():
        if isinstance(X, str):
            continue
        X = np.asarray(X, float)
        for n, Y in C.items():
            Y = np.asarray(Y, float)
            if len(Y) < 3 or (Y.min(0) - 2 > X).any() or (Y.max(0) + 2 < X).any():
                continue
            for e in (0, -1):
                if np.linalg.norm(Y[e] - X) < 1.2:
                    ends[n][e] = k
            if edit.near(Y, X)[1] < 1.2:
                use[k].add(n)
    return use, ends


def faces(plan, C, wide=(220.0, 320.0)):
    """Small panels between drawn edges: {panel: (how much of a small face it is, [(line, corner, corner), ...])}"""
    nodes, out = plan.get("nodes", {}), {}
    for p, sides in plan["panels"].items():
        rows, X = [], []
        for text in (y for x in sides for y in (x if isinstance(x, list) else [x])):
            n, _, ab = str(text).rpartition(":")
            n, ends = n.strip(), [nodes.get(q.strip()) for q in ab.split(">")]
            if n in C and not n.startswith(("F_", "C_")) and len(ends) == 2 and not any(e is None or isinstance(e, str) for e in ends) and len(C[n]) > 2:
                a, b = (np.asarray(e, float) for e in ends)
                if min(np.linalg.norm(a - b), edit.near(np.asarray(C[n], float), a)[1] + 1) > 0.9:
                    rows.append((n, a, b))
                    X.append(evenly(between(np.asarray(C[n], float), a, b), 15.0))
        if len(rows) < 3:
            continue
        X = np.vstack(X)
        uv = (X - X.mean(0)) @ np.linalg.svd(X - X.mean(0), full_matrices=False)[2][:2].T
        t = float(np.clip((wide[1] - np.ptp(uv[:, 1])) / (wide[1] - wide[0]), 0, 1) * np.clip((900 - np.ptp(uv[:, 0])) / 300, 0, 1))  # a strip along the whole car turns more than once
        if t > 0:
            out[p] = t, rows
    return out


def sheet_of(X, radii=(3000.0, 2000.0, 700.0), mm=1.0):
    """The calmest piece of sheet through the edges of a small face. It may bend, but one way only. -> way out, function(points) = mm off it and how that grows"""
    mid = X.mean(0)
    V = np.linalg.svd(X - mid, full_matrices=False)[2]
    p, h = (X - mid) @ V[:2].T, (X - mid) @ V[2]
    M = lambda p: np.c_[np.ones(len(p)), p, p[:, 0] ** 2 / 2, p[:, 0] * p[:, 1], p[:, 1] ** 2 / 2]
    A, w = M(p), np.ones(len(p)) * 15.0 / 25.0 / mm**2
    K = np.zeros((6, 6))
    K[3, 3], K[4, 4], K[5, 5] = radii[2] ** 2, radii[2] ** 2, radii[2] ** 2
    for turn in range(3):
        q = np.linalg.solve((A * w[:, None]).T @ A + K + np.eye(6) * 1e-9, (A * w[:, None]).T @ h)
        w = 15.0 / 25.0 / mm**2 / (1 + ((h - A @ q) / 6.0) ** 2)
        e, R = np.linalg.eigh([[q[3], q[4]], [q[4], q[5]]])
        b, s = R[:, np.abs(e).argmax()], R[:, np.abs(e).argmin()]
        T = np.array([[s[0] ** 2, 2 * s[0] * s[1], s[1] ** 2], [s[0] * b[0], s[0] * b[1] + s[1] * b[0], s[1] * b[1]], [b[0] ** 2, 2 * b[0] * b[1], b[1] ** 2]])
        K[3:, 3:] = sum(np.outer(t, t) * r**2 for t, r in zip(T, (radii[0], radii[1], radii[2])))

    def off(Y):
        p = (Y - mid) @ V[:2].T
        du, dv = q[1] + q[3] * p[:, 0] + q[4] * p[:, 1], q[2] + q[4] * p[:, 0] + q[5] * p[:, 1]
        n = V[2] - du[:, None] * V[0] - dv[:, None] * V[1]
        long_ = np.linalg.norm(n, axis=1)
        return ((Y - mid) @ V[2] - M(p) @ q) / long_, n / long_[:, None]

    return off, float(np.sqrt(np.mean((h - A @ q) ** 2)))


def met(picked, C, plan, eyes, still, sweeps=3, mm=0.7, deaf=()):
    """Lines read one by one miss each other by a few mm in their corners, and the four edges of one small face stand here a cm before and there behind any sheet that could be pressed between them.
    Snapped together afterwards the last inch of a line is a hook, and the face between them a pillow. So every chain is read again with two wishes beside the photos: to cross its neighbours where it met
    them, and to lie on one calm sheet with the other edges of every small face it borders. Nor may the two edges of a narrow strip close in on each other. A photo says little about depth, a face says it all. Who is seen clearly moves little, who is not gives way with
    its whole length. picked: {name: (chain, x, own, creased, others)}, deaf: names whose photos have no say -> picked, {panel: [mm its edges stood off one sheet before, after]}"""
    use = corners(C, plan.get("nodes", {}))[0]
    home = {n: name for name, p in picked.items() for n, _ in p[0].lines}
    course = lambda c, x: (lambda P: np.vstack([P, P]) if c.closed else longer(P))(c.draw(x, 2.5)[0])
    whole_ = {name: course(p[0], p[1]) for name, p in picked.items()}
    small = faces(plan, C)
    ties = {tuple(sorted(q.strip() for q in str(x).split(">"))) for sides in plan["panels"].values() for s in sides for x in (s if isinstance(s, list) else [s]) if ":" not in str(x)}
    ties = sorted(t for t in ties if len(t) == 2 and all(k in plan.get("nodes", {}) and not isinstance(plan["nodes"][k], str) for k in t))
    edge = lambda n, a, b: evenly(around(whole_[home[n]][: len(whole_[home[n]]) // 2 + 1], a, b, np.asarray(C[n], float)) if n in home and picked[home[n]][0].closed else between(whole_[home[n]] if n in home else np.asarray(C[n], float), a, b), 15.0)
    sheets = lambda: {p: sheet_of(np.vstack([edge(*r) for r in rows])) for p, (_, rows) in small.items()}
    before = {p: s[1] for p, s in sheets().items()}
    for _ in range(sweeps):
        for name, (chain, x, own, creased, others) in picked.items():
            meets, seen = [], set()
            for k, names in use.items():
                if not any(home.get(n) == name for n in names):
                    continue
                X = np.asarray(plan["nodes"][k], float)
                P = whole_[name]
                X = P[int(np.linalg.norm(P - X, axis=1).argmin())]
                for n in names:
                    if n.startswith(("F_", "C_")) or home.get(n) == name or (k, home.get(n, n)) in seen:
                        continue
                    seen.add((k, home.get(n, n)))
                    if n in home:
                        meets.append((X, whole_[home[n]], mm))
                    elif n in still:
                        meets.append((X, longer(np.asarray(C[n], float)), 1.5 * mm))
            lies = []
            for p, (t, rows) in small.items():
                mine = [r for r in rows if home.get(r[0]) == name]
                if mine:
                    lies.append((t, sheet_of(np.vstack([edge(*r) for r in rows]))[0], np.vstack([edge(*r) for r in mine])))
            rooms = []
            for a, b in ties:
                for me, other in ((a, b), (b, a)):
                    if not any(home.get(n) == name for n in use.get(me, ())):
                        continue
                    way = np.asarray(plan["nodes"][other], float) - np.asarray(plan["nodes"][me], float)
                    wide = float(np.linalg.norm(way))
                    P = whole_[name]
                    X = P[int(np.linalg.norm(P - np.asarray(plan["nodes"][me], float), axis=1).argmin())]
                    rooms += [(X, whole_[home[n]] if n in home else np.asarray(C[n], float), way / wide, 0.75 * wide) for n in use.get(other, ()) if home.get(n) != name and not n.startswith(("F_", "C_")) and n not in use.get(me, ()) and 3 < wide < 40]
            if meets or lies or rooms:
                x = fit(chain, eyes, creased, own, rounds=4, skip=[e.name for e in eyes.eyes] if name in deaf else (), others=others, x=x, meets=meets, lies=lies, rooms=rooms)[0]
                picked[name] = (chain, x, own, creased, others)
                whole_[name] = course(chain, x)
    after = {p: s[1] for p, s in sheets().items()}
    return picked, {p: [round(before[p], 1), round(after[p], 1)] for p in small}


def joined(new, C, plan, whole, still, unsure=(), tips=None):
    """The drawing with its new lines. A corner lies where the curves that make it cross, however long each of them was drawn, and every line is cut there or runs on to it.
    What nobody read goes along with its neighbours. whole: {line: (curve it is a part of, closed)}, tips: {line: its corners with hardly any rounding}. What ends in such a corner ends in its point"""
    from pull import snug, together

    tips = tips or {}

    lines = {n: np.asarray(new.get(n, X), float).copy() for n, X in C.items()}
    nodes = {k: v if isinstance(v, str) else np.asarray(v, float) for k, v in plan.get("nodes", {}).items()}
    out, moved = together(lines, C, list(new), nodes, nodes, still)
    helper = lambda n: n.startswith(("F_", "C_"))
    curve = {n: whole[n][0] if n in whole and whole[n][1] else longer(whole[n][0] if n in whole else np.asarray(X, float)) for n, X in out.items() if len(X) > 2}
    (use, ends), apart, slid = corners(C, nodes), defaultdict(dict), set()
    for k, names in use.items():
        real = [n for n in names if not helper(n)] or list(names)
        groups = {}  # lines of one chain are one curve
        for n in real:
            groups.setdefault(id(whole[n][0]) if n in whole else n, n)
        if not any(n in new for n in real):
            continue
        X = moved[k] if not isinstance(moved[k], str) else nodes[k]
        mid = abs(nodes[k][1]) < 0.5
        if len(groups) > 1:
            def weight(n):
                """A curve that runs on through the corner keeps its place. What ends on it only says where along it"""
                Y = whole[n][0] if n in whole else np.asarray(C[n], float)
                inside = whole[n][1] or min(np.linalg.norm(Y[e] - X) for e in (0, -1)) > 25 if n in whole else len(ends[n]) < 2 and k not in ends[n].values() or k not in ends[n].values()
                return (12.0 if inside else 1.0) * (0.3 if n in unsure else 1.0)

            tip = [x for n in real if n in tips for x in tips[n] if np.linalg.norm(x - nodes[k]) < 40]
            X = crossing(X, [(curve[n], weight(n)) for n in groups.values()])
            tip = [x for x in tip if np.linalg.norm(x - X) < 14]  # further away it is a corner of its own
            X = min(tip, key=lambda x: np.linalg.norm(x - X)).copy() if tip else X
        else:
            n = next(iter(groups.values()))
            hit = [new[m][e] for m in real if m in new for e in (0, -1) if ends[m].get(e) == k]
            X = np.mean(hit, 0) if hit else edit.near(curve[n], X)[0]
        X = np.array(X, float)
        X[1] = 0.0 if mid else X[1]
        moved[k] = X
        for n in groups.values():
            d = edit.near(curve[n], X)[1]
            if d > PART and not any(np.linalg.norm(t - X) < 1 for t in tips.get(n, ())):  # its own corner without the rounding is off itself
                apart[k][n] = round(float(d), 1)
    # Where a chain only passes from one of its lines to the next its corner may lie anywhere along it. It belongs opposite the corner that a panel ties it to, or the strip between the two is cut askew
    alone = {k: {id(whole[n][0]) if n in whole else n for n in names if not helper(n)} for k, names in use.items()}
    for a, b in sorted({tuple(q.strip() for q in str(x).split(">")) for sides in plan["panels"].values() for s in sides for x in (s if isinstance(s, list) else [s]) if ":" not in str(x)}):
        if a not in moved or b not in moved or isinstance(moved[a], str) or isinstance(moved[b], str) or np.linalg.norm(moved[a] - moved[b]) > 90:
            continue
        for me, other in sorted(((a, b), (b, a)), key=lambda q: q[0] in slid):
            n = next((n for n in sorted(use.get(me, ())) if n in whole), None)
            mine = [m for m in use.get(me, ()) if not helper(m)]
            tip = len(mine) == 1 and mine[0] == n and me in ends[n].values()  # the free end of a line, which may as well end a little sooner or later
            if n is None or len(alone[me]) != 1 or len(mine) < 2 and not tip or me in slid or any(np.linalg.norm(t - moved[me]) < 2 for t in tips.get(n, ())) and not any(np.linalg.norm(t - moved[other]) < 2 for m in use.get(other, ()) for t in tips.get(m, ())):
                continue
            way = curve[n] if tip else whole[n][0]
            foot = edit.near(way, moved[other])[0]
            askew = lambda P, X, Y: np.linalg.norm(edit.near(P, Y)[0] - X) / max(np.linalg.norm(X - Y), 1.0)  # how far along the line the other corner lies, as a share of the way there
            before = min(askew(longer(np.asarray(C[m], float)) if tip else np.asarray(C[m], float), nodes[me], nodes[other]) for m in mine)
            if any(helper(m) for m in use[me]) or askew(way, moved[me], moved[other]) < max(0.6, before + 0.2):
                continue
            if np.linalg.norm(foot - moved[me]) < 60:
                moved[me] = foot
            slid.add(me)
            break
    for n in out:  # corners along one line keep their order and at least half their distance. Else a panel has an edge of nothing
        on_it = [k for k in use if n in use[k] and not isinstance(moved[k], str)] if not helper(n) and n in curve else []
        if len(on_it) < 2 or n in whole and whole[n][1]:
            continue
        place = lambda P, X: float(np.interp(edit.near(P, X)[2], np.arange(len(P)), edit.measure(P)))
        old, now = ({k: place(P, X[k]) for k in on_it} for P, X in ((np.asarray(C[n], float), nodes), (curve[n], moved)))
        on_it.sort(key=old.get)
        way = 1 if now[on_it[-1]] >= now[on_it[0]] else -1
        for a, b in zip(on_it[:-1], on_it[1:]):
            d0, d1 = old[b] - old[a], way * (now[b] - now[a])
            if d0 > 3 and d1 < 0.5 * d0:
                for k in (a, b):
                    for m in use[k]:
                        if m in new and m != n or n in new and m == n:
                            apart[k][m] = max(apart[k].get(m, 0.0), round(4 * PART + d0 - d1, 1))
    for n in out:
        if helper(n) or n not in curve or not ends[n]:
            continue
        a, b = (moved[ends[n][e]] if e in ends[n] and not isinstance(moved[ends[n][e]], str) else out[n][e] for e in (0, -1))
        if any(e in ends[n] and any(m in new for m in use[ends[n][e]]) for e in (0, -1)):
            Y = around(curve[n], a, b, out[n]) if n in whole and whole[n][1] else between(curve[n], a, b)
            if len(Y) > 2 and edit.measure(Y)[-1] > 0.4 * edit.measure(out[n])[-1]:
                out[n] = Y
    for n in [n for n in out if n in whole and n in tips and len(out[n]) > 5]:
        for e, k in ends[n].items():
            other = next((m for m in use[k] if m != n and m in whole and whole[m][0] is whole[n][0] and k in ends[m].values()), None)
            if other is None or isinstance(moved[k], str) or not any(np.linalg.norm(t - moved[k]) < 2 for t in tips[n]):
                continue
            mine, its = (_way(out[m], j) * (1 if j == 0 else -1) for m, j in ((n, e), (other, next(j for j, q in ends[other].items() if q == k))))
            if mine @ its > np.cos(np.radians(75)):  # both run off the same way: the point of a wedge
                out[n] = pointed(out[n], e)
    closed, told = snug(out, moved, plan["panels"])
    return out, {k: X if isinstance(X, str) else np.asarray(X, float).round(3).tolist() for k, X in closed.items()}, told, apart


def agreed(new, C, plan, whole, still, unsure, tips, trust, gain):
    """Lines that met on the drawing still meet. Where new ones miss each other by more than a few mm one of them was read off the wrong edge, whatever its own numbers say:
    the one photos trust least goes back to where it was drawn, all lines of its chain with it, until every corner closes. Unless it gained more by moving than that corner misses (gain: mm² between the line and its edge). -> lines, corners, what came together, {line: corner}"""
    new, back = dict(new), {}
    while True:
        out, nodes, told, apart = joined(new, C, plan, whole, still, unsure, tips)
        blame = defaultdict(float)
        for k, gaps in apart.items():
            X = np.asarray(plan["nodes"][k], float)
            here = [n for n in C if len(C[n]) > 2 and not n.startswith(("F_", "C_")) and edit.near(np.asarray(C[n], float), X)[1] < 1.2]
            least = max(here, key=lambda n: trust.get(n, 99.0))
            if least not in new and max(gaps.values()) > 3 * PART:  # a line where it was drawn gives way, but not that far
                least = max((n for n in here if n in new), key=lambda n: trust.get(n, 99.0))
            if least in new:
                over = max(gaps.values()) - PART  # what is bent to close a corner is a hand's breadth. What the line gained it gained over its whole length
                blame[least] += over if over > 3 * PART or over * 60.0 > gain.get(least, 0.0) else 0.0
        blame = {n: b for n, b in blame.items() if b > 0}
        if not blame:
            return out, nodes, told, back
        worst = max(blame, key=blame.get)
        gone = [n for n in new if n == worst or (worst in whole and n in whole and whole[n][0] is whole[worst][0])]
        for n in gone:
            new.pop(n)
            tips.pop(n, None)
            back[n] = next(k for k in sorted(apart, key=lambda k: -max(apart[k].values())) if any(edit.near(np.asarray(C[m], float), np.asarray(plan["nodes"][k], float))[1] < 1.2 for m in gone))
        whole = {n: w for n, w in whole.items() if n not in gone}


def picture(eyes, C, new, cams, photos, dst, most=6, side=900):
    """Every chain that was drawn anew in the photo that shows it largest, before (yellow) and after (green)"""
    rows = []
    for name, lines in new.items():
        X = np.vstack([lines[n] for n in lines])
        best = None
        for e in eyes.eyes:
            for s in (1, -1):
                ok = e.sees(X * [1, s, 1])
                if ok.mean() < 0.7:
                    continue
                p = shoot(e.e.c, e.e.size, X * [1, s, 1])
                size = np.ptp(p[ok], axis=0).max() * ok.mean()
                if best is None or size > best[0]:
                    best = size, e, s, p[ok]
        if best is None:
            continue
        size, e, s, p = best
        lo, hi = p.min(0) - 0.12 * size - 8, p.max(0) + 0.12 * size + 8
        im = cv.imread(str(photos[e.name]))
        x0, y0 = np.maximum(lo.astype(int), 0)
        x1, y1 = np.minimum(hi.astype(int) + 1, [im.shape[1], im.shape[0]])
        k = min(side / max(x1 - x0, 1), 420 / max(y1 - y0, 1), 6.0)
        A = cv.resize(im[y0:y1, x0:x1], None, fx=k, fy=k, interpolation=cv.INTER_CUBIC)
        for colour, L in (((0, 215, 255), {n: C[n] for n in lines}), ((0, 255, 0), lines)):
            for Y in L.values():
                q = (shoot(e.e.c, e.e.size, np.asarray(Y, float) * [1, s, 1]) - [x0, y0] + 0.5) * k
                cv.polylines(A, [np.round(q * 16).astype(np.int32)], False, colour, 1, cv.LINE_AA, 4)
        cv.putText(A, f"{name}  {e.name}", (6, 18), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv.LINE_AA)
        rows.append((size, A))
    if rows:
        wide = max(A.shape[1] for _, A in rows)
        cv.imwrite(str(dst / "loops.jpg"), np.vstack([cv.copyMakeBorder(A, 0, 4, 0, wide - A.shape[1], cv.BORDER_CONSTANT, value=(40, 40, 40)) for _, A in rows]), [cv.IMWRITE_JPEG_QUALITY, 88])


def run(src, dst):
    import witness
    from adjust import rebased

    spec, base = read(src), src.parent
    ok = {"plan", "body", "cameras", "images", "model", "loops", "views", "stay", "as"}
    check(not set(spec) - ok and {"plan", "body", "cameras", "images", "model"} <= set(spec), "loops.json holds plan, body, cameras, images, model (pictures of the body through the same cameras), and if needed loops, views, stay, as")
    there = lambda x: (base / x).resolve(strict=True)
    plan_file, folder = there(spec["plan"]), there(spec["body"])
    plan, cams = read(plan_file), read(there(spec["cameras"]))
    cams = cams.get("cameras", cams)
    check(isinstance(plan.get("lines"), str), "loops needs a plan with a drawing of its own")
    as_lines = lambda d: {n: np.asarray(X["points"] if isinstance(X, dict) else X, float) for n, X in d.items()}
    C, M = as_lines(read((plan_file.parent / plan["lines"]).resolve(strict=True))), as_lines(read(folder / "lines.json"))
    photos = witness.pictures(base, spec.get("views"), cams, spec["images"])
    model = witness.pictures(base, photos, cams, spec["model"])
    photos = {v: f for v, f in photos.items() if v in model}
    check(len(photos) > 1, "loops needs two photos and more, each with a picture of the body through its camera")
    eyes, soft = Eyes(folder, cams, photos, model), creases(plan)
    ask, stay, told_as = spec.get("loops"), spec.get("stay", []), spec.get("as") or {}
    check(isinstance(told_as, dict) and set(told_as.values()) <= {"few numbers", "moved", "as drawn"}, 'as: {name pattern: "few numbers", "moved" or "as drawn"}')
    if isinstance(ask, dict):
        check(all(isinstance(v, list) and v and set(v) <= set(C) for v in ask.values()), "loops: {name: [line, line, ...]} with lines of the drawing, in order")
        todo = {k: list(v) for k, v in ask.items()}
    else:
        chains, shaping = found(C), users(plan["panels"])
        in_chain = {n for v in chains.values() for n in v}
        todo = {**chains, **{n: [n] for n in C if n not in in_chain and n in shaping and not n.startswith(("F_", "C_")) and len(C[n]) > 3 and edit.measure(C[n])[-1] > 80}}
        todo = {k: v for k, v in todo.items() if ask is None or any(fnmatchcase(k, p) for p in ask)}
    bands = set(plan.get("bands") or {})  # what is laid beside another line has no say of its own
    todo = {k: v for k, v in todo.items() if not any(fnmatchcase(n, p) for n in v for p in stay) and not bands & set(v)}
    new, rows, picked, home, deaf, shown, still, vague, whole, tips, issues = {}, [], {}, {}, set(), {}, set(), set(), {}, {}, []
    for name, lines in sorted(todo.items(), key=lambda r: all(n in soft for n in r[1])):  # clear edges first. A crease beside one must know where that edge is
        soft_ = all(n in soft for n in lines)
        others = [new.get(n, X) for n, X in C.items() if n not in lines and not n.startswith(("F_", "C_")) and len(X) > 3] if soft_ else []
        best, tried, own = choose(name, lines, C, M, eyes, soft_, others, only=next((k for p, k in told_as.items() if fnmatchcase(name, p)), None))
        chain, x = tried[best][1:3]
        row = dict(name=name, lines=lines, kind="crease" if soft_ else "edge", taken=best, held_out_mm={k: v[0][1] for k, v in tried.items()}, photos=tried[best][0][2])
        if best != "as drawn":
            picked[name] = (chain, x, own, soft_, others)
            new.update(chain.parts(x))
        else:  # it stays where it was drawn, but for what its neighbours in corners and faces say of its depth
            home[name] = (chain, x, own, soft_, others)
            again = tried.get("moved")
            if not (again and again[0][1] and tried[best][0][1] and again[0][0] < 1.05 * tried[best][0][0]):  # moved to where most photos pull it the others like it less: they see different edges there
                deaf.add(name)
            if tried[best][0][1]:
                still |= set(lines)
        m = tried[best][0][1]
        if not m or m[0] > 3:
            vague |= set(lines)
        rows.append(row)
    was = {name: spread(fit(c, eyes, soft_, own, rounds=1, others=o, x=x)[1]) for name, (c, x, own, soft_, o) in home.items()}
    asked = {n for v in todo.values() for n in v}
    both, even = met({**picked, **home}, C, plan, eyes, still - vague | {n for n in C if n not in asked}, deaf=deaf)  # what nobody asked for stays, and what was asked for has to meet it
    for name, (chain, x, own, soft_, others) in both.items():
        row = next(r for r in rows if r["name"] == name)
        P = chain.draw(x, 2.5)[0]
        moved = round(float(np.percentile(np.linalg.norm(chain.hand - _nearest(P, chain.hand), axis=1), 95)), 1)
        if name in home:  # photos had the last word on where it was drawn
            now = spread(fit(chain, eyes, soft_, own, rounds=1, others=others, x=x)[1])
            if moved < 0.3 or moved > (3 if row["held_out_mm"]["as drawn"] and row["held_out_mm"]["as drawn"][0] < 1.5 else 8) or was[name] and (not now or now[0] > was[name][0] + 0.4 or now[1] > was[name][1] + 1.5):
                continue
            row["evened"] = True
        shown[name] = chain.parts(x)
        new.update(shown[name])
        whole.update({n: (np.vstack([P, P[:1]]) if chain.closed else P, chain.closed) for n, _ in chain.lines})
        tips.update({n: chain.points(x) for n, _ in chain.lines})
        row.update(moved_mm=moved, corners=chain.radii(x))
    trust = {n: (r["held_out_mm"][r["taken"]] or [9])[0] for r in rows for n in r["lines"]}  # mm the photos that had no say see it beside its place
    better = lambda r: r["held_out_mm"]["as drawn"][0] - r["held_out_mm"][r["taken"]][0] if r["held_out_mm"]["as drawn"] and r["held_out_mm"][r["taken"]] else 0.0
    gain = {n: better(r) * sum(edit.measure(np.asarray(C[m], float))[-1] for m in r["lines"]) for r in rows for n in r["lines"]}
    out, nodes, told, back = agreed(new, C, plan, whole, still, vague, tips, trust, gain)
    for r in rows:
        if any(n in back for n in r["lines"]):
            r["not_taken"], r["taken"] = f"it no longer met its neighbours in corner {back[next(n for n in r['lines'] if n in back)]}", "as drawn"
            shown.pop(r["name"], None)
    p = rebased(plan, plan_file.parent, dst)
    p["lines"], p["nodes"] = "lines.json", nodes
    write(dst / "lines.json", {n: X.round(3).tolist() for n, X in out.items()})
    write(dst / "live.json", p)
    picture(eyes, C, shown, cams, photos, dst)
    clear = lambda which: [r["held_out_mm"][which(r)] for r in rows if r["held_out_mm"][which(r)] and r["held_out_mm"]["as drawn"]]
    mid = lambda V: [round(float(np.median([v[i] for v in V])), 2) for i in (0, 1)] if V else None
    for r in rows:
        m = r["held_out_mm"][r["taken"]]
        if m and m[0] > 3:
            flag(issues, "LINE_UNSURE", r["name"], f"Photos that had no say see this line {m[0]} mm beside its place, the worst tenth {m[1]} mm. It may lie on another edge. Look at it with zoom and draw it anew.", "REVIEW", mm=m[0])
    apart = [(t["corner"], t.get("end_of") or t.get("onto") or " / ".join(t.get("crossing", ())), t["mm"]) for t in told if t["mm"] > PART]
    for k, n, mm in sorted((t for t in apart if not t[1].startswith(("F_", "C_"))), key=lambda t: -t[2]):
        flag(issues, "CORNER_APART", n, f"It was pulled {mm} mm to corner {k}, for the photos see it end or pass beside it. On the car the two most likely never meet there. Give the end a corner of its own, a short side from it to the other line, and name that side in both panels.", "REVIEW", mm=mm, corner=k)
    brief = dict(chains=len(rows), drawn_anew=sum(r["taken"] != "as drawn" for r in rows), evened=sum(bool(r.get("evened")) for r in rows), few_numbers=sum(r["taken"] == "few numbers" for r in rows), corners_apart=len({i["corner"] for i in issues if i["code"] == "CORNER_APART"}), before_mm=mid(clear(lambda r: "as drawn")), after_mm=mid(clear(lambda r: r["taken"])), picture="loops.jpg", next="live")
    report = dict(status=result(issues), issues=issues, lines=rows, came_together=told, edges_off_one_sheet_mm=dict(sorted(even.items(), key=lambda r: -r[1][0])), brief=brief)
    write(dst / "report.json", report)
    return report


def _nearest(X, P):
    s = evenly(X, 1.0)
    return s[cKDTree(s).query(P)[1]]
