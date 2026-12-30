"""Everything that is bolted to the body: wheels, lamps with something inside, grilles, handles, mirrors. Made from the drawn detail lines and few numbers.

Every part is polygons in clean rows with its own material and its own mesh. Nothing is painted on."""

from fnmatch import fnmatchcase
from pathlib import Path
import json
import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.spatial import cKDTree
import edit
import fairing
import shell_net as net
import thrift
from quality import check, flag, read, result, write

KINDS = {}


def kind(f):
    KINDS[f.__name__] = f
    return f


def even(X, n, closed=False):
    X = np.asarray(X, float)
    if closed:
        X = np.vstack([X, X[:1]])
    s = edit.measure(X)
    u = np.linspace(0, s[-1], n + (1 if closed else 0))[: n if closed else None]
    return np.stack([np.interp(u, s, c) for c in X.T], 1)


def rows(a, b, wrap=False):
    """Quads between two rows of points given by index"""
    a, b = list(a), list(b)
    if wrap:
        a, b = a + a[:1], b + b[:1]
    return [[a[i], a[i + 1], b[i + 1], b[i]] for i in range(len(a) - 1)]


def grid(X, wrap_u=False, wrap_v=False, flip=False):
    """X: rows x columns x 3 -> points and quads"""
    n, m = X.shape[:2]
    i = np.arange(n * m).reshape(n, m)
    if wrap_u:
        i = np.vstack([i, i[:1]])
    if wrap_v:
        i = np.hstack([i, i[:, :1]])
    q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    return X.reshape(-1, 3), (q[:, ::-1] if flip else q).tolist()


class Mesh:
    def __init__(self, name, material, bevel=0.0, smooth=0, sharp=35):
        self.name, self.material, self.bevel, self.smooth, self.sharp = name, material, bevel, smooth, sharp
        self.v, self.f = [], []

    def add(self, X, F):
        n = sum(len(x) for x in self.v)
        self.v.append(np.asarray(X, float).reshape(-1, 3))
        self.f += [[int(i) + n for i in f] for f in F]
        return self

    def out(self):
        X = np.vstack(self.v)
        F = [f for f in ([x for i, x in enumerate(f) if x != f[i - 1]] for f in self.f) if len(f) > 2]
        return dict(name=self.name, material=self.material, bevel=self.bevel, smooth=self.smooth, sharp=self.sharp, points=np.round(X, 3).tolist(), faces=F)


class Car:
    """The finished body: lines, panels and skin to set parts on"""

    def __init__(self, folder, cameras=None):
        self.lines, self.cameras = {}, cameras or {}
        for f in ("used.json", "details.json"):
            if (folder / f).is_file():
                d = read(folder / f)
                self.lines |= {n: np.asarray(X if isinstance(X, list) else X["points_mm"], float) for n, X in d.get("lines", d).items()}
        with np.load(folder / "skin.npz") as z:
            self.X, self.tri = z["points"], z["tri"]
        n = np.cross(self.X[self.tri[:, 1]] - self.X[self.tri[:, 0]], self.X[self.tri[:, 2]] - self.X[self.tri[:, 0]])
        N = np.zeros_like(self.X)
        for k in range(3):
            np.add.at(N, self.tri[:, k], n)
        self.N = N / (np.linalg.norm(N, axis=1)[:, None] + 1e-12)
        self.tree = cKDTree(self.X)
        with np.load(folder / "plan.npz") as z:
            V, q, owner = z["control"], z["quads"], np.array([str(o).split("~")[0].split(".")[0] for o in z["owner"]])
            at = {tuple(sorted(map(int, e))): float(w) ** 2 * 10 for e, w in zip(z["sharp"], z["strength"])} | {(int(v),): float(s) for v, s in zip(z["pin"], z["pin_steps"])}
        n = len(V)
        for _ in range(2 if len(q) > 5000 else 3):
            M, q, at, *_e = fairing.subdivide(q, n, at)
            V, n, owner = M @ V, M.shape[0], np.repeat(owner, 4)
        self.V, self.Q, self.owner = V, q, owner

    def line(self, name):
        """A detail or body line. name! runs backwards, a list joins lines"""
        if isinstance(name, dict) and "photo" in name:
            return self.cast(name)
        if isinstance(name, dict):  # {"panel", "yz" or "xz" or "xy": points seen square on}: set down on a panel of the body
            key = next(k for k in ("yz", "xz", "xy") if k in name)
            a, b = ("xyz".index(c) for c in key)
            c = 3 - a - b
            X, _, _ = self.panel(name["panel"], name.get("half", True))
            p = np.asarray(name[key], float)
            f, g = LinearNDInterpolator(X[:, [a, b]], X[:, c]), NearestNDInterpolator(X[:, [a, b]], X[:, c])
            h = f(p)
            out = np.zeros((len(p), 3))
            out[:, a], out[:, b], out[:, c] = p[:, 0], p[:, 1], np.where(np.isnan(h), g(p), h)
            return out
        if isinstance(name, list) and name and isinstance(name[0], (list, tuple)):
            return np.asarray(name, float)
        if isinstance(name, list):
            out = [self.line(n) for n in name]
            for i in range(1, len(out)):
                if np.linalg.norm(out[i - 1][-1] - out[i][0]) > np.linalg.norm(out[i - 1][-1] - out[i][-1]):
                    out[i] = out[i][::-1]
            return np.vstack(out)
        back = name.endswith("!")
        name = name.rstrip("!")
        check(name in self.lines, f"parts: no line named {name}")
        return self.lines[name][::-1] if back else self.lines[name]

    def cast(self, p):
        """{"photo", "px", "panel", "sink_mm"}: points clicked in a photo, thrown onto a panel. What lies sink_mm behind the glass is met behind the glass"""
        check(p["photo"] in self.cameras, "parts: no camera " + str(p["photo"]) + ". Give cameras: the solved camera file")
        cam = self.cameras[p["photo"]]
        M, f = np.asarray(cam["matrix_world"], float), cam["f_px"]
        c = cam.get("principal", [cam["width"] / 2, cam["height"] / 2])
        half = p.get("half", True)
        px = np.asarray(p["px"], float)
        D = np.c_[(px[:, 0] - c[0]) / f, -(px[:, 1] - c[1]) / f, -np.ones(len(px))] @ M[:3, :3].T
        O = M[:3, 3] * 1000
        if half and O[1] < 0:  # the photo shows the other half: look at it in the mirror
            O, D = O * [1, -1, 1], D * [1, -1, 1]
        X, q, N = self.panel(p["panel"], half)
        sink = float(p.get("sink_mm", 0.0))
        X = X - N * sink
        T = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        A, E, F = X[T[:, 0]], X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]
        out = []
        for d in D / np.linalg.norm(D, axis=1)[:, None]:
            h = np.cross(d, F)
            a = (E * h).sum(1)
            a = np.where(np.abs(a) < 1e-9, 1e-9, a)
            g = O - A
            u = (g * h).sum(1) / a
            k = np.cross(g, E)
            v, t = (k @ d) / a, (F * k).sum(1) / a
            # a point just beside the panel goes on in the plane of the nearest face
            miss = np.maximum(np.maximum(-u, -v), np.maximum(u + v - 1, 0)) * np.linalg.norm(E, axis=1) + np.where(t > 0, 0, 1e9)
            best = miss.min()
            check(best < 60, f"parts: a point in {p['photo']} does not meet {p['panel']}")
            i = np.flatnonzero(miss < best + 1e-6)
            i = i[np.argmin(t[i])]
            n = N[T[i, 0]] * (1 - u[i] - v[i]) + N[T[i, 1]] * u[i] + N[T[i, 2]] * v[i] if best < 1e-6 else N[T[i]].mean(0)
            out.append(O + d * t[i] + n / np.linalg.norm(n) * sink)
        return np.array(out)

    def seen(self, obs, y=None):
        """Where a point lies that was clicked in several photos: {"P1": [x, y], ..}. y: how far out it is, if that is known better. -> place on the +y half, mm by which the photos disagree"""
        rows, rhs, eyes = [], [], []
        for v, px in obs.items():
            check(v in self.cameras, "parts: no camera " + str(v) + ". Give cameras: the solved camera file")
            cam = self.cameras[v]
            M, c = np.asarray(cam["matrix_world"], float), cam.get("principal", [cam["width"] / 2, cam["height"] / 2])
            d = M[:3, :3] @ [(px[0] - c[0]) / cam["f_px"], -(px[1] - c[1]) / cam["f_px"], -1.0]
            side = [1, -1 if M[1, 3] < 0 else 1, 1]  # both sides of the car are alike
            o, d = M[:3, 3] * 1000 * side, d / np.linalg.norm(d) * side
            Q = np.eye(3) - np.outer(d, d)
            rows.append(Q), rhs.append(Q @ o), eyes.append((o, Q))
        if y is not None:
            rows.append(np.diag([0, 100.0, 0])), rhs.append([0, 100.0 * y, 0])
        check(len(obs) > 1 or y is not None, "parts: one photo does not say how far away a point is. Click it in a second one")
        X = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0]
        return X, max(float(np.linalg.norm(Q @ (X - o))) for o, Q in eyes)

    def on(self, P, k=10, rounds=3):
        """These points set down on the skin, each straight below where it stands. Not the mean of the points around: with wide squares they lie now on this side, now on that, and what follows them goes in waves"""
        P = np.asarray(P, float).copy()
        for _ in range(rounds):
            d, i = self.tree.query(P, k=k)
            w = 1 / (d**2 + (0.5 * d.mean(1, keepdims=True)) ** 2 + 1e-9)
            w /= w.sum(1, keepdims=True)
            n = self.N[i] * np.sign((self.N[i] * self.N[i[:, :1]]).sum(2, keepdims=True) + 1e-12)
            deep = (w * ((P[:, None] - self.X[i]) * n).sum(2)).sum(1)
            way = (w[..., None] * n).sum(1)
            P -= deep[:, None] * way / (np.linalg.norm(way, axis=1)[:, None] + 1e-12)
        return P

    def out(self, P, k=12):
        """Which way is out of the skin at these points"""
        _, i = self.tree.query(P, k=k)
        n = self.N[i].mean(1)
        n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
        away = P - [np.clip(P[:, 0].mean(), -1200, 1200), 0, 750]
        return n * np.where((n * away).sum(1) < 0, -1, 1)[:, None]

    def panel(self, names, half=True):
        """Fine quads of some panels, compact"""
        names = [names] if isinstance(names, str) else names
        on = np.array([any(fnmatchcase(o, k) for k in names) for o in self.owner])
        if half is True:
            c = self.V[self.Q].mean(1)[:, 1]
            on &= c > 0
        check(on.any(), "parts: no panel " + ", ".join(names))
        ids, q = np.unique(self.Q[on], return_inverse=True)
        X = self.V[ids].copy()
        q = q.reshape(-1, 4)
        N = net.normals(X, q)
        if (N * self.out(X)).sum() < 0:
            N, q = -N, q[:, ::-1]
        return X, q, N


def rim_of(q):
    """Closed rims of a piece of net, each walked around"""
    e = {}
    for f in np.asarray(q).tolist():
        for a, b in zip(f, f[1:] + f[:1]):
            e[(a, b)] = 1
    nxt = {a: b for a, b in e if (b, a) not in e}
    out = []
    while nxt:
        a = next(iter(nxt))
        run = [a]
        b = nxt.pop(a)
        while b != a and b in nxt:
            run.append(b)
            b = nxt.pop(b)
        out.append(run)
    return sorted(out, key=len, reverse=True)


def corners(L):
    """Four corners of a closed outline, in order, as positions on it"""
    c = L - L.mean(0)
    a, b, _ = np.linalg.svd(c, full_matrices=False)[2]
    u, v = c @ a, c @ b
    u, v = (u - (u.max() + u.min()) / 2) / np.ptp(u) * 2, (v - (v.max() + v.min()) / 2) / np.ptp(v) * 2
    at = [int(np.argmax(s * u + t * v)) for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    turn = (np.roll(L @ a, -1) @ (L @ b) - (L @ a) @ np.roll(L @ b, -1)) < 0
    return at if turn else at[::-1]


def pane(loop, n=20, k=5, crown=0.0, up=None):
    """A closed outline filled with even rows of quads between its four corners"""
    L = even(loop, 480, True)
    i = corners(L)
    if len(set(i)) < 4:
        i = [0, 120, 240, 360]
    run = lambda a, b, m: even(np.vstack([L, L])[a : (b if b > a else b + 480) + 1], m)
    if (i[1] - i[0]) % 480 > 240:
        i = i[::-1]
    low, right, high, left = run(i[0], i[1], n), run(i[1], i[2], k), run(i[2], i[3], n)[::-1], run(i[3], i[0], k)[::-1]
    s, t = np.linspace(0, 1, n)[:, None, None], np.linspace(0, 1, k)[None, :, None]
    X = low[:, None] * (1 - t) + high[:, None] * t + left[None] * (1 - s) + right[None] * s
    X = X - (low[0] * (1 - s) * (1 - t) + low[-1] * s * (1 - t) + high[0] * (1 - s) * t + high[-1] * s * t)
    if crown:
        X = X + (4 * t * (1 - t) * (1 - (2 * s - 1) ** 4)) * crown * up[None, None]
    return X


def slab_of(car, loop, out=2.0, deep=6.0, crown=0.0, n=24, k=5, sink=0.0):
    """A plate with an edge: top, wall, open back"""
    up = car.out(loop).mean(0)
    up /= np.linalg.norm(up)
    N = car.out(loop)
    L = loop + N * (out - sink)
    X = pane(L, n, k, crown, up)
    if sink <= 0 and out > 0:  # a plate on the skin follows the skin, it does not cut through it
        flat = X.reshape(-1, 3)
        _, i = car.tree.query(flat, k=8)
        w = 1 / (np.linalg.norm(car.X[i] - flat[:, None], axis=2) + 1.0)
        w /= w.sum(1, keepdims=True)
        way = (car.N[i] * w[..., None]).sum(1)
        way /= np.linalg.norm(way, axis=1)[:, None]
        way *= np.where(way @ up < 0, -1, 1)[:, None]
        high = (((flat[:, None] - car.X[i]) * way[:, None]).sum(2) * w).sum(1)
        X = (flat + way * np.clip(out - high, -25, 25)[:, None]).reshape(X.shape)
        if crown:
            s_, t_ = np.linspace(0, 1, n)[:, None], np.linspace(0, 1, k)[None]
            X = X + (4 * t_ * (1 - t_) * (1 - (2 * s_ - 1) ** 4))[..., None] * crown * up
    P, q = grid(X)
    i = np.arange(n * k).reshape(n, k)
    ring = [*i[:, 0], *i[-1, 1:], *i[::-1, -1][1:], *i[0, ::-1][1:-1]]
    low = P[ring] - up * deep
    c = np.cross(X[1:, 1:] - X[:-1, :-1], X[1:, :-1] - X[:-1, 1:]).reshape(-1, 3).sum(0)
    if c @ up < 0:
        q, ring, low = [f[::-1] for f in q], ring[::-1], low[::-1]
    m = len(P)
    return np.vstack([P, low]), q + [[f[1], f[0], f[3], f[2]] for f in rows(ring, range(m, m + len(ring)), True)]


@kind
def slab(car, p):
    """line: closed outline, out_mm, deep_mm, crown_mm, sink_mm behind the skin"""
    X, f = slab_of(car, car.line(p["line"]), p.get("out_mm", 2.0), p.get("deep_mm", 6.0), p.get("crown_mm", 0.0), p.get("steps", 24), p.get("rows", 5), p.get("sink_mm", 0.0))
    return [Mesh(p["name"], p["material"], p.get("bevel_mm", 0.8)).add(X, f)]


@kind
def bar(car, p):
    """between: two lines side by side. A body between them, out_mm in front, deep_mm thick"""
    n = p.get("steps", 28)
    a, b = even(car.line(p["between"][0]), n), even(car.line(p["between"][1]), n)
    if np.linalg.norm(a[0] - b[0]) + np.linalg.norm(a[-1] - b[-1]) > np.linalg.norm(a[0] - b[-1]) + np.linalg.norm(a[-1] - b[0]):
        b = b[::-1]
    N = car.out((a + b) / 2)
    o, d, c = p.get("out_mm", 0.0) - p.get("sink_mm", 0.0), p.get("deep_mm", 8.0), p.get("crown_mm", 0.0)
    X = np.stack([a + N * (o - d), a + N * o, (a + b) / 2 + N * (o + c), b + N * o, b + N * (o - d)], 1)
    P, f = grid(X, wrap_v=True)
    m = Mesh(p["name"], p["material"], p.get("bevel_mm", 0.6)).add(P, f)
    m.f += [list(range(5))[::-1], list(range((n - 1) * 5, n * 5))]
    return [m]


@kind
def tube(car, p):
    """line, wide_mm, high_mm: a round or flat rod that lies on the skin or sink_mm behind it"""
    L = car.line(p["line"])
    n = p.get("steps", max(8, int(edit.measure(L)[-1] / 30)))
    L = even(L, n)
    N = car.out(L) if p.get("on_skin", True) else np.tile([0, 0, 1.0], (n, 1))
    T = np.gradient(L, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    S = np.cross(T, N)
    S /= np.linalg.norm(S, axis=1)[:, None]
    N = np.cross(S, T)
    w, h, k = p.get("wide_mm", 8.0) / 2, p.get("high_mm", p.get("wide_mm", 8.0)) / 2, 10
    a = np.linspace(0, 2 * np.pi, k, endpoint=False)
    end = np.ones(n)
    if p.get("taper", True):
        end[[0, -1]] = 0.55
    X = L[:, None] + (S[:, None] * np.cos(a)[None, :, None] * w + N[:, None] * np.sin(a)[None, :, None] * h) * end[:, None, None] + N[:, None] * (p.get("out_mm", h) - p.get("sink_mm", 0.0))
    P, f = grid(X, wrap_v=True)
    m = Mesh(p["name"], p["material"], 0, 1).add(P, f)
    m.f += [list(range(k))[::-1], list(range((n - 1) * k, n * k))]
    return [m]


def framed(car, L):
    """Along a line on the skin: tangent, side, out"""
    N = car.out(L)
    T = np.gradient(L, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    S = np.cross(T, N)
    S /= np.linalg.norm(S, axis=1)[:, None]
    return T, S, np.cross(S, T)


@kind
def leds(car, p):
    """line, count, size_mm [along, across]: a row of small lenses, sink_mm behind the skin"""
    L = even(car.line(p["line"]), int(p["count"]))
    T, S, N = framed(car, L)
    w, h = (x / 2 for x in p.get("size_mm", [5.0, 9.0]))
    d, sink = p.get("deep_mm", 5.0), p.get("sink_mm", 12.0)
    m = Mesh(p["name"], p.get("material", "led"), 0.8)
    for c, t, s_, n in zip(L, T, S, N):
        c = c - n * sink
        X = [c + t * a * w * k + s_ * b * h * k + n * z for z, k in ((-d, 1.0), (0.0, 1.0), (d * 0.4, 0.6)) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        m.add(X, [f for j in (0, 4) for f in rows(range(j, j + 4), range(j + 4, j + 8), True)] + [[8, 9, 10, 11]])
    return [m]


@kind
def bowl(car, p):
    """line: closed outline, deep_mm: a mirror bowl with a small light at its bottom, ribs: how many facets around it"""
    n = p.get("steps", 48)
    L = even(car.line(p["line"]), n, True)
    up = car.out(L).mean(0)
    up /= np.linalg.norm(up)
    L = L - car.out(L) * p.get("sink_mm", 20.0)
    c, d = L.mean(0), p.get("deep_mm", 34.0)
    at = c + np.asarray(p.get("shift_mm", [0, 0, 0]), float)
    wave = 1 - 0.035 * (np.arange(n) % 2) if p.get("ribs", True) else np.ones(n)
    k = [1.0, 0.97, 0.86, 0.70, 0.52, 0.34, 0.20]
    X = np.stack([c * 0 + at * (1 - s) + L * s + 0 * L if i < 2 else at + (L - at) * (s * wave)[:, None] for i, s in enumerate(k)])
    X = X - up * (d * (1 - np.array(k) ** 2))[:, None, None] * 1.0
    P, f = grid(X, wrap_v=True)
    e = np.cross(L[n // 3] - L[0], L[2 * n // 3] - L[0]) @ up
    f = f if e < 0 else [q[::-1] for q in f]
    out = [Mesh(p["name"], p.get("material", "bowl"), 0, 0, 20).add(P, f)]
    r = p.get("light_mm", 9.0)
    a, b = np.cross(up, [0, 0, 1.0]), None
    a /= np.linalg.norm(a)
    b = np.cross(a, up)
    q = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ring = lambda s, z: at - up * (d - z) + (np.cos(q)[:, None] * a + np.sin(q)[:, None] * b) * s
    low = max(np.linalg.norm(X[-1] - X[-1].mean(0), axis=1).max(), r + 2)
    P, f = grid(np.stack([ring(low * 1.15, 0.2), ring(r, 1.0), ring(r * 0.96, r * 0.5), ring(r * 0.6, r * 0.85), ring(r * 0.05, r)]), wrap_v=True)
    out.append(Mesh(p["name"] + " light", p.get("light", "lens"), 0, 1).add(P, f))
    return out


@kind
def frame(car, p):
    """panel, wide_mm: a border that runs along the rim of a panel, sink_mm behind the skin"""
    X, q, N = car.panel(p["panel"], not p.get("whole", False))
    w, sink, d = p.get("wide_mm", 6.0), p.get("sink_mm", 4.0), p.get("deep_mm", 6.0)
    m = Mesh(p["name"], p["material"], p.get("bevel_mm", 0.5))
    for r in rim_of(q)[:1]:
        L, n = X[r], N[r]
        t = np.roll(L, -1, 0) - np.roll(L, 1, 0)
        s = np.cross(n, t)
        s /= np.linalg.norm(s, axis=1)[:, None] + 1e-9
        for _ in range(3):
            s = (np.roll(s, 1, 0) + 2 * s + np.roll(s, -1, 0)) / 4
        s /= np.linalg.norm(s, axis=1)[:, None] + 1e-9
        a = p.get("in_mm", 0.0)
        ring = [L + s * a - n * (sink + d), L + s * a - n * sink, L + s * (a + w) - n * sink, L + s * (a + w) - n * (sink + d)]
        m.add(*grid(np.stack(ring), wrap_v=True))
    return [m]


@kind
def wiper(car, p):
    """pivot, tip: points on the glass (or lines whose ends are used). A cap, an arm that narrows and a blade with its rubber"""
    a, b = (np.asarray(car.line(p[k]) if isinstance(p[k], dict) else p[k], float).reshape(-1, 3)[0] for k in ("pivot", "tip"))
    L = even(np.array([a, b]), 24)
    L = car.on(L)
    T, S, N = framed(car, L)
    if S[:, 2].mean() < 0:
        S = -S
    out = []
    t = np.linspace(0, 1, 24)
    h, w = 16 - 6 * t, (17 - 11 * t) / 2
    lift = 24 - 6 * t
    sec = [(-1, 0), (-0.8, 0.55), (0.8, 0.55), (1, 0), (0.8, -0.45), (-0.8, -0.45)]
    X = np.stack([L + S * (u * w)[:, None] + N * (lift + v * h)[:, None] for u, v in sec], 1)
    P, f = grid(X, wrap_v=True)
    arm = Mesh(p["name"] + " arm", p.get("material", "plastic"), 1.0).add(P, f)
    arm.f += [list(range(6))[::-1], list(range(23 * 6, 24 * 6))]
    out.append(arm)
    k = slice(4, 24)
    B, bs, bn = L[k] - S[k] * 9, S[k], N[k]
    end = np.interp(np.linspace(0, 1, 20), [0, 0.08, 0.92, 1], [0.45, 1, 1, 0.45])
    sec = [(-4.5, 6), (-3.5, 13), (0, 17), (3.5, 13), (4.5, 6), (0.8, 5), (0.5, 0.4), (-0.5, 0.4), (-0.8, 5)]
    X = np.stack([B + bs * (u * end)[:, None] + bn * (v * np.where(v > 6, end, 1))[:, None] for u, v in sec], 1)
    P, f = grid(X, wrap_v=True)
    blade = Mesh(p["name"] + " blade", "plastic", 0.4).add(P, f)
    blade.f += [list(range(9))[::-1], list(range(19 * 9, 20 * 9))]
    out.append(blade)
    q = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    r = p.get("cap_mm", 17.0)
    ring = lambda s, z: L[0] + (np.cos(q)[:, None] * T[0] + np.sin(q)[:, None] * S[0]) * s + N[0] * z
    P, f = grid(np.stack([ring(r, 0), ring(r, 30), ring(r * 0.86, 36), ring(r * 0.4, 38), ring(0.3, 38)]), wrap_v=True)
    out.append(Mesh(p["name"] + " cap", p.get("material", "plastic"), 0, 1).add(P, f))
    return out


@kind
def mast(car, p):
    """foot: a point on the roof, high_mm, lean_deg: an aerial on its base"""
    a = np.asarray(car.line(p["foot"]) if isinstance(p["foot"], dict) else p["foot"], float).reshape(-1, 3)[0]
    a = car.X[car.tree.query(a)[1]]
    h, g = p.get("high_mm", 180.0), np.radians(p.get("lean_deg", 25))
    d = np.array([np.sin(g), 0, np.cos(g)])
    q = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    ring = lambda c, x, y: c + np.c_[np.cos(q) * x, np.sin(q) * y, q * 0]
    P, f = grid(np.stack([ring(a + [0, 0, -4], 38, 21), ring(a + [2, 0, 7], 34, 18), ring(a + [6, 0, 18], 22, 12), ring(a + [9, 0, 24], 9, 7), ring(a + [10, 0, 26], 0.5, 0.5)]), wrap_v=True)
    foot = Mesh(p["name"] + " base", p.get("material", "plastic"), 0, 1).add(P, f)
    b = a + [6, 0, 14]
    P, f = grid(np.stack([ring(b, 4.5, 4.5), ring(b + d * 18, 4.2, 4.2), ring(b + d * 22, 3.4, 3.4), ring(b + d * h, 2.4, 2.4), ring(b + d * (h + 3), 0.4, 0.4)]), wrap_v=True)
    return [foot, Mesh(p["name"] + " rod", p.get("material", "plastic"), 0, 1).add(P, f)]


@kind
def recess(car, p):
    """panel: an opening. Walls go in by deep_mm and end on a floor. The panel itself can go, or stay as a clear cover"""
    X, q, N = car.panel(p["panel"], not p.get("whole", False))
    way = -N.mean(0)
    way /= np.linalg.norm(way)
    d, s = p.get("deep_mm", 60.0), p.get("narrow", 0.94)
    c = X.mean(0)
    flat = X - np.outer((X - c) @ way, way) * p.get("flatten", 0.6)
    F = c + (flat - c) * s + way * d
    floor = Mesh(p["name"] + " floor", p.get("floor", p["material"])).add(F, q.tolist())
    wall = Mesh(p["name"] + " wall", p["material"])
    for r in rim_of(q):
        lip = p.get("lip_mm", 0.0)
        A = X[r] - N[r] * lip
        wall.add(np.vstack([A, (A + F[r]) / 2 + (A - c) * 0.01, F[r]]), rows(range(len(r)), range(len(r), 2 * len(r)), True) + rows(range(len(r), 2 * len(r)), range(2 * len(r), 3 * len(r)), True))
    return [floor, wall]


def inside(poly, P):
    x, y = P.T
    a, b = poly, np.roll(poly, -1, 0)
    hit = np.zeros(len(P), bool)
    for (x0, y0), (x1, y1) in zip(a, b):
        c = (y0 > y) != (y1 > y)
        if c.any():
            hit[c] ^= x[c] < (x1 - x0) * (y[c] - y0) / (y1 - y0) + x0
    return hit


@kind
def honeycomb(car, p):
    """panel, cell_mm [wide, high], wall_mm, deep_mm: ribs on the surface of an opening, cut off at its rim"""
    X, q, N = car.panel(p["panel"], False)
    c = X.mean(0)
    way = N.mean(0) * [1, 0, 1]
    way /= np.linalg.norm(way)
    across, up = np.array([0, 1.0, 0]), np.cross(way, [0, 1.0, 0])
    if up[2] < 0:
        up = -up
    uv, h = np.c_[(X - c) @ across, (X - c) @ up], (X - c) @ way
    f, g = LinearNDInterpolator(uv, h), NearestNDInterpolator(uv, h)
    poly = uv[rim_of(q)[0]]
    w, t = p.get("cell_mm", [70.0, 34.0])
    lo, hi = uv.min(0), uv.max(0)
    seg = {}
    for i in range(int(lo[0] / w / 0.75) - 2, int(hi[0] / w / 0.75) + 3):
        for j in range(int(lo[1] / t) - 2, int(hi[1] / t) + 3):
            o = np.array([i * 0.75 * w, (j + 0.5 * (i % 2)) * t])
            H = o + np.array([[w / 2, 0], [w / 4, t / 2], [-w / 4, t / 2], [-w / 2, 0], [-w / 4, -t / 2], [w / 4, -t / 2]])
            for a, b in zip(H, np.roll(H, -1, 0)):
                k = tuple(sorted((tuple(np.round(a, 1)), tuple(np.round(b, 1)))))
                seg[k] = (a, b)
    m = Mesh(p["name"], p["material"], p.get("bevel_mm", 0.0))
    wall, deep, sink = p.get("wall_mm", 6.0), p.get("deep_mm", 26.0), p.get("sink_mm", 8.0)
    to = lambda u, z: c + u[:, :1] * across + u[:, 1:] * up + z[:, None] * way
    for a, b in seg.values():
        s = np.linspace(0, 1, 25)
        on = inside(poly, a + (b - a) * s[:, None])
        if on.sum() < 3:
            continue
        i = np.flatnonzero(on)
        a, b = a + (b - a) * s[i[0]], a + (b - a) * s[i[-1]]
        d = (b - a) / np.linalg.norm(b - a)
        side = np.array([-d[1], d[0]])
        e = np.array([a - d * wall / 4, b + d * wall / 4])
        z = f(e)
        z = np.where(np.isnan(z), g(e), z) - sink
        ring = []
        for x, y in ((-0.25, 0), (0.25, 0), (0.5, -deep), (-0.5, -deep)):
            ring.append(to(e + side * wall * x, z + y))
        P = np.stack(ring, 1).reshape(-1, 3)
        m.add(P, [[0, 4, 5, 1], [1, 5, 6, 2], [3, 7, 4, 0], [0, 1, 2, 3], [7, 6, 5, 4]])
    return [m]


@kind
def fins(car, p):
    """panel, at_mm: upright ribs across an opening"""
    X, q, N = car.panel(p["panel"], False)
    f = LinearNDInterpolator(X[:, 1:], X[:, 0])
    g = NearestNDInterpolator(X[:, 1:], X[:, 0])
    m = Mesh(p["name"], p["material"], 0.8)
    way = np.sign(N[:, 0].mean())
    for y in p["at_mm"]:
        near = np.abs(X[:, 1] - y) < 40
        z = np.linspace(X[near, 2].min() + 2, X[near, 2].max() - 2, 5)
        x = f(np.c_[z * 0 + y, z])
        x = np.where(np.isnan(x), g(np.c_[z * 0 + y, z]), x) - way * p.get("sink_mm", 10)
        t, d = p.get("wall_mm", 5) / 2, p.get("deep_mm", 30) * way
        P, F = grid(np.stack([np.c_[x, z * 0 + y - t, z], np.c_[x, z * 0 + y + t, z], np.c_[x - d, z * 0 + y + t, z], np.c_[x - d, z * 0 + y - t, z]], 1), wrap_v=True)
        m.add(P, F)
    return [m]


def lathe(profile, n=96):
    """profile: rows of [radius, along the axle]. The axle is y"""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    R = np.asarray(profile, float)
    return np.stack([R[None, :, 0] * np.cos(a)[:, None], np.broadcast_to(R[None, :, 1], (n, len(R))), R[None, :, 0] * np.sin(a)[:, None]], -1)


@kind
def wheel(car, p):
    """centre_mm, tyre "215/45R18", spokes: a real tyre section, a rim barrel, twin spokes, disc and caliper.
    hub: the middle of the cap clicked in two photos or more says where the wheel stands along the car and how high, centre_mm then only how far out.
    arm: the outline of one spoke as read off a photo from the side, in parts of the rim radius: r, left, right. fork: from which r on its groove opens like a V, deep_mm there,
    ridge: how much of the width stays high on each side of it, crease_mm: how deep the groove is before"""
    try:
        w, rest = p.get("tyre", "215/45R18").upper().split("/")
        asp, inch = rest.split("R")
        w, asp, rr = float(w), float(asp), float(inch) * 12.7
    except ValueError:
        check(False, 'wheel: write tyre as "215/45R18"')
    h, C, name = w * asp / 100, np.array(p["centre_mm"], float), p["name"]
    R, b = rr + h, w / 2
    if p.get("hub"):
        X, miss = car.seen(p["hub"], C[1] + b * p.get("face", 0.66) + 13)
        check(miss < 25, f"{name}: the photos disagree by {miss:.0f} mm about the middle of the wheel. Click the cap again")
        car.told.append(dict(wheel=name, centre_mm=[round(float(X[0]), 1), float(C[1]), round(float(X[2]), 1)], moved_mm=round(float(np.hypot(X[0] - C[0], X[2] - C[2])), 1), photos_disagree_mm=round(miss, 1)))
        C[[0, 2]] = X[[0, 2]]
    out = []
    half = [[rr + 10, b * 0.80], [rr + 15, b * 0.90], [rr + 0.21 * h, b * 0.965], [rr + 0.24 * h, b * 0.995], [rr + 0.27 * h, b * 0.985], [rr + 0.42 * h, b * 1.01], [rr + 0.62 * h, b * 1.005], [rr + 0.66 * h, b * 1.012], [rr + 0.69 * h, b * 0.998], [rr + 0.80 * h, b * 0.97], [rr + 0.92 * h, b * 0.90], [R - 3.5, b * 0.80], [R - 1.2, b * 0.68]]
    tread, g = [], b * 0.05
    for x in (0.50, 0.17):
        tread += [[R - 0.4, b * x + g], [R - 6.5, b * x + g * 0.7], [R - 6.5, b * x - g * 0.7], [R - 0.2, b * x - g]]
    half += tread
    prof = np.array(half + [[r, -a] for r, a in half[::-1]])
    n = 240
    X = lathe(prof, n)
    lug = [i for i, (r, a) in enumerate(prof) if 0.60 * b < abs(a) < 0.86 * b and r > R - 5]
    for i in lug:  # blocks at the shoulder
        cut = np.arange(n) % 4 == 0
        X[cut, i, 0] *= 1 - 2.2 / R
        X[cut, i, 2] *= 1 - 2.2 / R
    out.append(Mesh(name + " tyre", "tyre", 0, 0, 28).add(*grid(X, wrap_u=True)))
    lip = [[rr + 12, b * 0.78], [rr + 15, b * 0.88], [rr + 14, b * 0.925], [rr + 9, b * 0.93], [rr + 3, b * 0.90], [rr - 3, b * 0.80], [rr - 13, b * 0.66], [rr - 17, b * 0.25], [rr - 22, -b * 0.5], [rr - 4, -b * 0.8], [rr + 10, -b * 0.86]]
    out.append(Mesh(name + " rim", p.get("rim", "gloss black"), 0, 1).add(*grid(lathe(lip, 96), wrap_u=True)))
    # Spokes: a broad arm with sharp facets that opens like a Y, two ridges and a valley between them
    k, face = int(p.get("spokes", 5)), b * p.get("face", 0.66)
    fine = np.linspace(0, 1, 15)
    r = (0.17 + 0.815 * fine) * rr
    wide = np.interp(fine, [0, 0.35, 0.6, 1], [31, 33, 39, 66]) * rr / 228.6 * p.get("wide", 1.0)
    high = np.interp(fine, [0, 0.16, 0.6, 0.85, 1], [0, 3, -3, -5, -2]) + face
    dip = np.interp(fine, [0, 0.12, 0.45, 1], [1, 5, 13, 36]) * p.get("dip", 1.0)
    rim_w = np.interp(fine, [0, 0.45, 1], [0.60, 0.46, 0.26])  # how much of each side the ridge takes
    arm = Mesh(name + " spokes", p.get("rim", "gloss black"), 1.6, 0, 20)
    if p.get("arm"):
        q = p["arm"]
        check(set(q) >= {"r", "left", "right"} and len(q["r"]) == len(q["left"]) == len(q["right"]) > 1 and (np.diff(q["r"]) > 0).all(), f"{name}: arm holds r, left and right, equally long, r growing")
        at = np.unique(np.r_[q["r"], q.get("fork", 0.66), np.linspace(q["r"][0], q["r"][-1], 13)])
        L_, R_ = (np.interp(at, q["r"], q[n]) * rr for n in ("left", "right"))
        deep, open_ = float(q.get("deep_mm", 11.0)), np.clip((at - q.get("fork", 0.66)) / (at[-1] - q.get("fork", 0.66)), 0, 1)
        crease, g = float(q.get("crease_mm", 2.0)), float(q.get("crease_at", 0.0)) * rr
        top = np.interp(at, [at[0], at[0] + 0.1, 0.75, at[-1]], [2, 3, -3, -6]) + face
        rows_ = []
        for l, u, o, z in zip(L_, R_, open_, top):
            m = float(q.get("ridge", 0.2)) * (u - l)  # how much of the spoke stays high on both sides of the V
            a, c = (1 - o) * (g - 5) + o * (l + m), (1 - o) * (g + 5) + o * (u - m)
            d, s_ = crease + o * deep, 4 + 6 * o
            m_ = (a + c) / 2
            rows_.append([(l, z - 36), (l, z - 6), (l + 5, z), (a, z), (min(a + s_, m_ - 0.5), z - d), (m_, z - d), (max(c - s_, m_ + 0.5), z - d), (c, z), (u - 5, z), (u, z - 6), (u, z - 36)])
        for j in range(k):
            a = 2 * np.pi * (j / k) + np.radians(p.get("turn_deg", 90))
            e, s = np.array([np.cos(a), 0, np.sin(a)]), np.array([-np.sin(a), 0, np.cos(a)])
            arm.add(*grid(np.array([[e * x * rr + s * t + [0, z, 0] for t, z in row] for x, row in zip(at, rows_)])))
    for j in range(k if not p.get("arm") else 0):
        a = 2 * np.pi * (j / k) + np.radians(p.get("turn_deg", 90))
        e, s = np.array([np.cos(a), 0, np.sin(a)]), np.array([-np.sin(a), 0, np.cos(a)])
        X = []
        for i in range(len(r)):
            g = rim_w[i]
            sec = [(-1.0, -36, 0), (-1.0, -8, 0), (-0.86, 0, 0), (-1 + g + 0.05, -1, 0), (-1 + g + 0.16, 0, 0.8), (0, 0, 1), (1 - g - 0.16, 0, 0.8), (1 - g - 0.05, -1, 0), (0.86, 0, 0), (1.0, -8, 0), (1.0, -36, 0)]
            X.append([e * r[i] + s * wide[i] * u + np.array([0, high[i] + z - v * dip[i], 0]) for u, z, v in sec])
        arm.add(*grid(np.array(X)))
    out.append(arm)
    hub = Mesh(name + " hub", p.get("rim", "gloss black"), 0, 1)
    hub.add(*grid(lathe([[70, face - 32], [66, face - 6], [58, face + 0], [40, face + 1], [37, face + 1], [36, face + 9], [32, face + 12], [0.5, face + 13]], 40), wrap_u=True))
    out.append(hub)
    nuts = Mesh(name + " nuts", "metal", 0.8)
    for j in range(k):
        a = 2 * np.pi * ((j + 0.5) / k) + np.radians(p.get("turn_deg", 90))
        nuts.add(*grid(lathe([[9.5, face - 14], [9.5, face + 7], [7, face + 9], [0.3, face + 9]], 6) + [np.cos(a) * 54, 0, np.sin(a) * 54], wrap_u=True))
    out.append(nuts)
    out.append(Mesh(name + " knuckle", "liner", 0, 0).add(*grid(lathe([[rr - 24, -b * 0.62], [rr - 40, -b * 0.40], [120, -b * 0.30], [0.5, -b * 0.30]], 48), wrap_u=True)))
    dr = p.get("disc_mm", 300) / 2
    out.append(Mesh(name + " disc", "metal", 0.6).add(*grid(lathe([[70, 22], [dr, 22], [dr, 0], [70, 0]], 72), wrap_u=True, wrap_v=True)))
    a = np.radians(np.linspace(-24, 24, 7) + p.get("caliper_deg", 180))
    prof = np.array([[dr - 62, 48], [dr - 52, 56], [dr - 4, 56], [dr + 12, 44], [dr + 14, -14], [dr - 62, -14]])
    X = np.stack([prof[None, :, 0] * np.cos(a)[:, None], np.broadcast_to(prof[None, :, 1], (7, 6)), prof[None, :, 0] * np.sin(a)[:, None]], -1)
    P, f = grid(X, wrap_v=True)
    cal = Mesh(name + " caliper", p.get("caliper", "silver"), 3.0).add(P, f)
    cal.f += [list(range(6))[::-1], list(range(36, 42))]
    out.append(cal)
    for m in out:
        m.v = [v + C for v in m.v]
    return out


@kind
def well(car, p):
    """line: the inner edge of the arch, to_mm: how far in. The dark shell a wheel turns in"""
    L = even(car.line(p["line"]), 40)
    y = p.get("to_mm", 520.0)
    c = np.array([L[:, 0].mean(), 0, L[:, 2].min()])
    r = L - c
    far = c + r * [1.06, 1, 1.05]
    X = np.stack([L - [0, 6, 0], np.c_[far[:, 0], L[:, 1] - 40, far[:, 2]], np.c_[far[:, 0], L[:, 1] * 0 + y + 30, far[:, 2]], np.c_[(c + r * 0.97)[:, 0], L[:, 1] * 0 + y, (c + r * 0.97)[:, 2]], np.c_[(c + r * 0.4)[:, 0], L[:, 1] * 0 + y, (c + r * 0.4)[:, 2]], np.tile([c[0], y, c[2]], (40, 1))], 1)
    P, f = grid(X)
    return [Mesh(p["name"], p.get("material", "liner"), 0, 1).add(P, f)]


@kind
def box(car, p):
    """centre_mm, size_mm, turn_deg [x, y, z]: plates, floors, plain blocks"""
    s = np.asarray(p["size_mm"], float) / 2
    X = np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)], float) * s
    for ax, d in enumerate(p.get("turn_deg", [0, 0, 0])):
        a, i, j = np.radians(d), (ax + 1) % 3, (ax + 2) % 3
        M = np.eye(3)
        M[i, i], M[i, j], M[j, i], M[j, j] = np.cos(a), -np.sin(a), np.sin(a), np.cos(a)
        X = X @ M.T
    return [Mesh(p["name"], p["material"], p.get("bevel_mm", 2.0)).add(X + np.asarray(p["centre_mm"], float), [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]])]


@kind
def handle(car, p):
    """dish: the outline pressed into the door, grip: upper and lower edge of the bar. The dish is cut into the door for real"""
    D = even(car.line(p["dish"]), 48, True)
    c, N = D.mean(0), car.out(D).mean(0)
    N /= np.linalg.norm(N)
    U = np.cross([0, 0, 1.0], N)
    U /= np.linalg.norm(U)
    V = np.cross(N, U)
    # the skin around the handle as one calm sheet, so the dish starts exactly where the door ends
    i = np.array(car.tree.query_ball_point(c, np.linalg.norm(D - c, axis=1).max() + 45))
    i = i[(car.N[i] @ N) > 0.8]
    form = lambda u, v: np.stack([u * 0 + 1, u, v, u * u, u * v, v * v, u**3, u * u * v, u * v * v, v**3], -1)
    L = (car.X[i] - c) / 100
    k = np.linalg.lstsq(form(L @ U, L @ V), L @ N, rcond=None)[0]
    d = np.c_[(D - c) @ U, (D - c) @ V] / 100
    for _ in range(6):  # a calm outline
        d = (np.roll(d, 1, 0) + 2 * d + np.roll(d, -1, 0)) / 4
    t = np.roll(d, -1, 0) - np.roll(d, 1, 0)
    out = np.c_[t[:, 1], -t[:, 0]] / np.linalg.norm(t, axis=1)[:, None]
    if (out * d).sum() < 0:
        out = -out
    on = lambda e, o: c + 100 * (e[:, :1] * U + e[:, 1:] * V + (form(e[:, 0], e[:, 1]) @ k)[:, None] * N) + N * o
    skin = LinearNDInterpolator(np.c_[L @ U, L @ V], L @ N)

    def lie(e, o):  # the flange lies on the door as it is, creases and all
        h = skin(e)
        return c + 100 * (e[:, :1] * U + e[:, 1:] * V + np.where(np.isnan(h), form(e[:, 0], e[:, 1]) @ k, h)[:, None] * N) + N * o

    depth, edge = p.get("deep_mm", 22.0), p.get("flange_mm", 26.0) / 100
    ring = [lie(d + out * edge * x, o) for x, o in ((1.0, 0.0), (0.8, 0.3), (0.6, 0.3), (0.4, 0.3), (0.2, 0.3))] + [on(d, -0.6), on(d * 0.965, -depth * 0.12), on(d * 0.90, -depth * 0.42), on(d * 0.78, -depth * 0.78), on(d * 0.55, -depth * 0.97), on(d * 0.25, -depth)]
    P, f = grid(np.stack(ring, 0), wrap_v=True)
    m = len(d)
    P = np.vstack([P, P[-m:].mean(0)])
    f += [[len(P) - 1, len(P) - m - 1 + j, len(P) - m - 1 + (j + 1) % m] for j in range(m)]
    dish = Mesh(p["name"] + " dish", p.get("material", "paint"), 0, 1, 180).add(P, f)
    cut = Mesh(p["name"] + " opening", "cutter").add(np.vstack([on(d + out * edge * 0.36, 0), c[None]]), [[m, j, (j + 1) % m] for j in range(m)])
    n = 18
    calm = lambda X: np.stack([np.polyval(np.polyfit(np.linspace(-1, 1, n), x, 2), np.linspace(-1, 1, n)) for x in X.T], 1)
    a, b = calm(even(car.line(p["grip"][0]), n)), calm(even(car.line(p["grip"][1]), n))
    if np.linalg.norm(a[0] - b[0]) > np.linalg.norm(a[0] - b[-1]):
        b = b[::-1]
    t = np.linspace(0, 1, n)
    rise = 5 + p.get("rise_mm", 30.0) * np.sin(np.pi * np.clip(t * 1.0, 0, 1)) ** 0.55
    mid, up = (a + b) / 2, (a - b) / 2
    high = np.maximum(np.linalg.norm(up, axis=1), 6.0)
    up /= np.linalg.norm(up, axis=1)[:, None] + 1e-9
    q = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    s = lambda x: np.sign(x) * np.abs(x) ** 0.8
    X = mid[:, None] + up[:, None] * (s(np.sin(q))[None, :] * high[:, None])[..., None] + N[None, None] * (rise[:, None] + s(np.cos(q))[None, :] * p.get("thick_mm", 17.0) / 2)[..., None]
    P, f = grid(X, wrap_v=True)
    g = Mesh(p["name"] + " grip", p.get("grip_material", p.get("material", "paint")), 0, 1).add(P, f)
    g.f += [list(range(12))[::-1], list(range((n - 1) * 12, n * 12))]
    return [dish, g, cut]


@kind
def loft(car, p):
    """sections: outlines of equal point count, each a list of points. The body between them, closed at both ends"""
    X = np.array([np.asarray(s, float) for s in p["sections"]])
    P, f = grid(X, wrap_v=True)
    n, m = X.shape[:2]
    out = Mesh(p["name"], p["material"], p.get("bevel_mm", 0), p.get("smooth", 1)).add(P, f)
    if p.get("closed", True):
        out.f += [list(range(m))[::-1], list(range((n - 1) * m, n * m))]
    return [out]


def pillow(size, n=(6, 6, 4), full=0.55):
    """A soft block, the shape of a cushion: size x, y, z around the origin"""
    m = Mesh("", "")
    f = lambda x: np.sign(x) * np.abs(x) ** full
    u, v = np.linspace(-np.pi / 2, np.pi / 2, 9), np.linspace(0, 2 * np.pi, 16, endpoint=False)
    X = np.stack([f(np.cos(u))[:, None] * f(np.cos(v))[None], f(np.cos(u))[:, None] * f(np.sin(v))[None], np.repeat(f(np.sin(u))[:, None], 16, 1)], -1) * np.asarray(size, float) / 2
    return grid(X, wrap_v=True)


@kind
def seat(car, p):
    """centre_mm of the cushion top, width_mm, back_deg: cushion, back with side bolsters, headrest"""
    c, w, a = np.asarray(p["centre_mm"], float), p.get("width_mm", 500.0), np.radians(p.get("back_deg", 22))
    M = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    m, trim = Mesh(p["name"] + " cover", p.get("material", "fabric"), 0, 1), Mesh(p["name"] + " bolsters", p.get("trim", "leather"), 0, 1)
    put = lambda to, size, at, turn=np.eye(3): (lambda g: to.add((g[0] + at) @ turn.T + c, g[1]))(pillow(size))
    n = int(p.get("places", 1))
    for i in range(n):
        y = (i - (n - 1) / 2) * w / n
        put(m, [500, w / n * 0.78, 130], [0, y, -60])
        put(m, [115, w / n * 0.74, 600], [10, y, 300], M @ np.eye(3)) if False else m.add((pillow([115, w / n * 0.74, 610])[0] + [0, 0, 310]) @ M.T + [215, y, -20] + c, pillow([115, w / n * 0.74, 610])[1])
        m.add((pillow([85, 250, 165])[0] + [-5, 0, 720]) @ M.T + [215, y, -20] + c, pillow([85, 250, 165])[1])
        for k in (-1, 1):
            put(trim, [510, w / n * 0.17, 175], [0, y + k * w / n * 0.42, -50])
            trim.add((pillow([165, w / n * 0.17, 560])[0] + [-20, k * w / n * 0.41, 290]) @ M.T + [215, y, -20] + c, pillow([165, w / n * 0.17, 560])[1])
    return [m, trim]


@kind
def steering(car, p):
    """centre_mm, tilt_deg, radius_mm: rim, hub, three spokes and the column"""
    c, a, r0 = np.asarray(p["centre_mm"], float), np.radians(p.get("tilt_deg", 24)), p.get("radius_mm", 185.0)
    M = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])  # the axle points to the driver
    u, v = np.linspace(0, 2 * np.pi, 48, endpoint=False), np.linspace(0, 2 * np.pi, 10, endpoint=False)
    X = np.stack([15 * np.sin(v)[None] * np.ones((48, 1)), (r0 + 14 * np.cos(v))[None] * np.cos(u)[:, None], (r0 + 14 * np.cos(v))[None] * np.sin(u)[:, None]], -1)
    P, f = grid(X, wrap_u=True, wrap_v=True)
    rim = Mesh(p["name"] + " rim", "leather", 0, 1).add(P @ M.T + c, f)
    hub = Mesh(p["name"] + " hub", "plastic", 0, 1)
    P, f = pillow([70, 170, 130])
    hub.add((P + [-15, 0, -8]) @ M.T + c, f)
    for g in (0, 180, 270):
        d = np.array([0, np.cos(np.radians(g)), np.sin(np.radians(g))])
        P, f = pillow([20, r0 * 0.75 if g != 270 else 46, 40 if g != 270 else r0 * 0.75])
        hub.add((P + d * r0 * 0.6) @ M.T + c, f)
    P, f = pillow([330, 95, 95])
    hub.add((P + [-190, 0, 0]) @ M.T + c, f)
    return [rim, hub]


@kind
def mirror(car, p):
    """outline: the housing seen from behind, [[y, z], ...] around it. glass_x_mm, deep_mm, split_z_mm (paint above, black below), foot_mm: where the arm stands"""
    O = np.asarray(p["outline"], float)
    x0, deep, F = p["glass_x_mm"], p.get("deep_mm", 125.0), np.asarray(p["foot_mm"], float)
    L = even(O, 240, True)
    for _ in range(10):  # rounded like a moulding
        L = (np.roll(L, 1, 0) + 2 * L + np.roll(L, -1, 0)) / 4
    c = L.mean(0)
    if (np.roll(L[:, 0], -1) * L[:, 1] - L[:, 0] * np.roll(L[:, 1], -1)).sum() > 0:
        L = L[::-1]  # around the +x axis
    z = p.get("split_z_mm", c[1])
    cut = [i for i in range(240) if (L[i, 1] - z) * (L[(i + 1) % 240, 1] - z) <= 0 and L[i, 1] != L[(i + 1) % 240, 1]]
    a, b = sorted([max(cut, key=lambda i: L[i, 0]), min(cut, key=lambda i: L[i, 0])])
    A, B = L[a : b + 1], np.vstack([L[b:], L[: a + 1]])
    if A[:, 1].mean() < B[:, 1].mean():
        A, B = B, A
    n, m = 21, 17  # points over the painted half and under it
    ring = np.vstack([even(A, n)[:-1], even(B, m)[:-1]])
    k = len(ring)
    t = np.array([0.0, 0.03, 0.12, 0.28, 0.46, 0.64, 0.80, 0.92, 0.98])
    size = (1 - t**2.5) ** (1 / 2.5)
    nose = np.asarray(p.get("nose_yz_mm", [c[0] - 0.10 * np.ptp(L[:, 0]), c[1] - 0.10 * np.ptp(L[:, 1])]), float)
    turn = np.tan(np.radians(p.get("turn_deg", 8)))
    X = np.stack([np.c_[np.full(k, x0 - deep * u) + (ring[:, 0] * s_ + nose[0] * (1 - s_) - c[0]) * -turn, ring * s_ + nose * (1 - s_)] for u, s_ in zip(t, size)])
    P, f = grid(X, wrap_v=True)
    top = [q for q in f if max(i % k for i in q) < n and not (0 in [i % k for i in q] and k - 1 in [i % k for i in q])]
    under = [q for q in f if q not in top]
    out = [Mesh(p["name"] + " cap", p.get("material", "paint"), 0, 2).add(P, top), Mesh(p["name"] + " lower", p.get("lower", "gloss black"), 0, 2).add(P, under)]
    out[0].f.append([(len(t) - 1) * k + i for i in range(n)])
    out[1].f.append([(len(t) - 1) * k + i for i in [0, *range(k - 1, n - 2, -1)]][::-1])
    G = X[0]
    g = np.r_[G[:, 0].mean(), c]
    inner = [G, G + [3, 0, 0], g + (G - g) * 0.93 + [3, 0, 0], g + (G - g) * 0.90 + [-9, 0, 0]]
    out.append(Mesh(p["name"] + " frame", "gloss black", 0.6).add(*grid(np.stack(inner), wrap_v=True)))
    S = pane(inner[-1], 12, 8)
    out.append(Mesh(p["name"] + " glass", "chrome").add(*grid(S)))
    # the signal strip lies where paint and black meet, on the outer front
    far = X[:, 0] if X[0, 0, 1] > X[0, n - 1, 1] else X[:, n - 1]
    s = edit.measure(far)
    L = np.stack([np.interp(np.linspace(s[-1] * 0.04, s[-1] * 0.62, 14), s, q) for q in far.T], 1)
    d = L - np.r_[x0 - deep * 0.3, nose]
    d[:, 2] = 0
    d /= np.linalg.norm(d, axis=1)[:, None]
    h = np.interp(np.linspace(0, 1, 14), [0, 0.6, 1], [8.0, 7.0, 1.5])[:, None]
    up = np.array([0, 0, 1.0])
    P, f = grid(np.stack([L - d * 5 - up * h, L + d * 1.2 - up * h, L + d * 2.4, L + d * 1.2 + up * h, L - d * 5 + up * h], 1), wrap_v=True)
    out.append(Mesh(p["name"] + " signal", "lens", 0.5).add(P, f))
    # a broad foot, not a stick
    lowest = X[0][np.argsort(X[0][:, 2])[: k // 4]].mean(0)
    E = np.array([x0 - deep * 0.42, lowest[1] - 0.05 * np.ptp(ring[:, 0]), lowest[2] + 14])
    t = np.linspace(0, 1, 7)[:, None]
    L = F * (1 - t) + E * t + up * (np.sin(np.pi * t) * p.get("bow_mm", 6))
    q = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    e = lambda v: np.sign(v) * np.abs(v) ** 0.7
    w, h = np.linspace(p.get("arm_mm", 130), deep * 0.72, 7) / 2, np.linspace(p.get("arm_high_mm", 46), 40, 7) / 2
    P, f = grid(L[:, None] + np.c_[e(np.cos(q)), q * 0, e(np.sin(q))][None] * np.c_[w, w * 0, h][:, None], wrap_v=True)
    out.append(Mesh(p["name"] + " arm", p.get("lower", "gloss black"), 0, 1).add(P, f))
    return out


@kind
def structure(car, p):
    """The inner side of doors, hood and tailgate and the frames they close on. from: the folder that structure wrote"""
    out = []
    for r in read((car.home / p["from"]).resolve(strict=True) / "inner.json"):
        m = Mesh(r["name"], r["material"], 0, 0, 40).add(np.array(r["points"]), r["faces"])
        m.mirror = r["mirror"]
        # The collection and the moving part are distinct. Frames and seals stay fixed.
        if "part" in r:
            m.owner = r["part"] or "fixed"
        out.append(m)
    return out


def inherited_issue(issue, source):
    """Record which report supplied an issue without losing its own evidence source."""
    row = dict(issue, source=source)
    if "source" in issue and issue["source"] != source:
        row["upstream_source"] = issue["source"]
    return row


@kind
def spoiler(car, p):
    """edge: the line of its rear edge, from the side of the car to its middle, root: the end of the roof it grows out of. thick_mm at the edge, over_mm how far it lies on the roof, under_mm how far down the pane it comes back.
    It goes on from the roof without a step, so its upper face leaves the way the roof ends"""
    E, R = (np.asarray(car.line(p[k]), float) for k in ("edge", "root"))
    E, R = (X if X[0, 1] > X[-1, 1] else X[::-1] for X in (E, R))
    n, over, under, thick = int(p.get("steps", 22)), p.get("over_mm", 40.0), p.get("under_mm", 45.0), p.get("thick_mm", 26.0)
    last = min(E[0, 1], R[0, 1])
    y = last * (1 - np.linspace(0, 1, n) ** 1.6)[::-1]
    y = np.sort(y)[::-1]
    at = lambda X: np.stack([np.interp(-y, -X[:, 1], X[:, 0]), y, np.interp(-y, -X[:, 1], X[:, 2])], 1)
    E, R = at(E), at(R)
    out = E - R
    far = np.linalg.norm(out, axis=1)
    A = car.on(R - [over, 0, 0]) + [0, 0, 1.0]
    B = car.on(R - [2.0, 0, 0]) + [0, 0, 1.0]
    way = (B - A) / (np.linalg.norm(B - A, axis=1)[:, None] + 1e-9)
    G = car.on(R + np.array([0.55, 0, -0.83]) * under) - car.out(R + np.array([0.55, 0, -0.83]) * under) * 4.0
    thin = thick * np.clip(far / 70.0, 0.12, 1.0)[:, None]
    low = E + np.array([-0.18, 0, -1.0]) * thin
    t = np.array([0.25, 0.5, 0.78])[None, :, None]
    b, e, w = B[:, None], E[:, None], (way * far[:, None])[:, None]
    top = b * (1 - t) ** 2 * (1 + 2 * t) + e * t**2 * (3 - 2 * t) + w * t * (1 - t) ** 2 + (e - b) * t**2 * (t - 1)
    under_ = np.stack([low * (1 - u) + G * u + np.array([0, 0, 1.0]) * 0.18 * thin * np.sin(np.pi * u) for u in (0.35, 0.7)], 1)
    ring = np.concatenate([A[:, None], b, top, e, low[:, None], under_, G[:, None]], 1)
    half = ring[:-1] if abs(y[-1]) < 1 else ring
    ring = np.concatenate([half, ring[-1:] * [1, 0, 1] if abs(y[-1]) < 1 else ring[:0], half[::-1] * [1, -1, 1]])
    P, f = grid(ring, wrap_v=True)
    n, m = ring.shape[:2]
    out_ = Mesh(p["name"], p.get("material", "gloss black"), p.get("bevel_mm", 1.5), p.get("smooth", 1)).add(P, f)
    out_.f += [list(range(m))[::-1], list(range((n - 1) * m, n * m))]
    out_.mirror = False
    return [out_]


def small_where_cut(folder, made, dst):
    """The body has wide squares where it is plain, and a dish or a bowl is let in amid a door. -> the body again with all its small squares round every opening, as a file, or nothing"""
    cuts = [(np.asarray(m["points"], float), m["faces"]) for m in made if m["material"] == "cutter"]
    cuts += [(X * [1, -1, 1], f) for (X, f), m in zip(cuts, [m for m in made if m["material"] == "cutter"]) if m["mirror"]]
    if not cuts or not (folder / "light.npz").is_file():
        return []
    with np.load(folder / ("plain.npz" if (folder / "plain.npz").is_file() else "finished.npz"), allow_pickle=False) as f, np.load(folder / "light.npz", allow_pickle=False) as small:
        z = {k: f[k] for k in f.files}
        levels = [tuple(x) for x in small["levels"].tolist()] if "levels" in small.files else thrift.LEVELS
    out = thrift.light(z, levels, thrift.beside(z, cuts))
    if out is None:
        return []
    np.savez(dst / "body.npz", **out[0])
    return [dst / "body.npz"]


def run(src, dst, background):
    spec = read(src)
    check(set(spec) <= {"body", "parts", "materials", "drop", "cover", "cameras", "draft", "lines"}, "parts.json holds body, parts, and if needed lines, materials, drop, cover, cameras, draft")
    folder = (src.parent / spec["body"]).resolve(strict=True)
    body = read(folder / "report.json").get("issues", []) if (folder / "report.json").is_file() else []
    wobbly = [f"{i['where']} {i['deg']} deg" if i.get("deg") is not None else f"{i['where']} {i.get('mm')} mm"
              for i in body if i["code"] in ("SHEET_HOLLOW", "SHEET_WAVY", "SHEET_BLOTCHED", "SHEET_NICKED", "SHEET_CRUMPLED") and i["severity"] == "FAIL"]
    check(not wobbly or spec.get("draft"), "This body has wobbly faces: " + ", ".join(wobbly[:6]) + ". Cure them first (references/finish.md). To look at parts on it meanwhile say draft: true. A draft is never handed over")
    cams = read((src.parent / spec["cameras"]).resolve(strict=True)) if spec.get("cameras") else {}
    car, made, names = Car(folder, cams.get("cameras", cams)), [], set()
    car.home, car.told = src.parent, []
    for f in [spec["lines"]] if isinstance(spec.get("lines"), str) else spec.get("lines", ()):  # lines of what is bolted on, as draw writes them
        car.lines |= {n: np.asarray(X, float) for n, X in read((src.parent / f).resolve(strict=True)).items()}
    issues = [inherited_issue(i, "body") for i in body if i["severity"] == "FAIL" or i["code"].startswith("TURN_")]
    for p in spec["parts"]:
        k = p.get("type")
        check(k in KINDS, "parts: type is one of " + ", ".join(sorted(KINDS)))
        check(p.get("name") and p["name"] not in names, f"parts: every part needs a name of its own ({p.get('name')})")
        names.add(p["name"])
        try:
            if k == "structure":
                source = (car.home / p["from"]).resolve(strict=True) / "report.json"
                if source.is_file():
                    issues.extend(inherited_issue(i, "structure") for i in read(source).get("issues", []))
                else:
                    flag(issues, "STRUCTURE_UNCHECKED", p["name"], "Missing structure report. Verify the hinges and groups.", "REVIEW", source="structure")
            meshes = KINDS[k](car, p)
            got = [m.out() for m in meshes]
        except KeyError as e:
            check(False, f"{p['name']}: {k} needs {e}. {KINDS[k].__doc__}")
        for m, one in zip(got, meshes):
            y = np.array(m["points"])[:, 1]
            m["mirror"] = bool(p.get("mirror", getattr(one, "mirror", y.min() > -20 and y.max() > 40)))
            m["part"] = p["name"]
            m["owner"] = getattr(one, "owner", p.get("owner", p["name"]))
        made += got
    data = dst / "parts_built.json"
    data.write_text(json.dumps(dict(parts=made, materials=spec.get("materials", {}), drop=spec.get("drop", []), cover=spec.get("cover", {}))), encoding="utf8")
    background("parts_build.py", [folder / "Live.blend", data, dst / "Car.blend", *small_where_cut(folder, made, dst)], None)
    quads = sum(len(f) == 4 for m in made for f in m["faces"])
    faces = sum(len(m["faces"]) for m in made)
    report = dict(status=result(issues), scope="Parts bolted to the body, made from detail lines and numbers. Sizes that no photo shows are estimates.", issues=issues,
                  brief=dict(parts=len(spec["parts"]), meshes=len(made), faces=faces, **({"wheels": car.told} if car.told else {}), quads_percent=round(100 * quads / max(faces, 1)), result="Car.blend"))  # fmt: skip
    write(dst / "report.json", report)
    return report
