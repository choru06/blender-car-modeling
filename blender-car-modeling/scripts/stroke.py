"""A line drawn over two or more photos becomes one line in space. No point has to match a point: every photo only says where the line runs.

The agent reads the pixels off a ruled enlargement (zoom), types them, and gets the line, the error in each photo and how sure its depth is."""

from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import edit
from quality import check, read, write


LOG = None  # a list here collects what was tried: (numbers, changes too many, px)


def even(X, n):
    X = np.asarray(X, float)
    s = edit.measure(X)
    u = np.linspace(0, s[-1], n)
    return np.stack([np.interp(u, s, c) for c in X.T], 1)


def rounded(px, step=1.0):
    """The typed points as a calm curve: through every point, without a kink that nobody typed"""
    px = np.asarray(px, float)
    if len(px) < 3:
        return even(px, max(8, int(edit.measure(px)[-1] / step)))
    s = edit.measure(px)
    from scipy.interpolate import PchipInterpolator

    f = PchipInterpolator(s, px)
    return even(f(np.linspace(0, s[-1], 40 * len(px))), max(12, int(s[-1] / step)))


class View:
    """One photo, looked at as if everything lay on the right half of the car"""

    def __init__(self, cam, side):
        M = np.asarray(cam["matrix_world"], float)
        S = np.diag([1.0, -1.0, 1.0]) if side < 0 else np.eye(3)
        self.O, self.R = S @ (M[:3, 3] * 1000), S @ M[:3, :3]
        self.f, self.c = float(cam["f_px"]), np.asarray(cam.get("principal", [cam["width"] / 2, cam["height"] / 2]), float)

    def px(self, P):
        q = (np.asarray(P, float) - self.O) @ self.R
        return np.stack([self.c[0] - self.f * q[..., 0] / q[..., 2], self.c[1] + self.f * q[..., 1] / q[..., 2]], -1)

    def slope(self, P):
        """d px / d P, n x 2 x 3"""
        q = (P - self.O) @ self.R
        z = q[:, 2:]
        a = -self.f * (self.R[:, 0][None] / z - q[:, :1] * self.R[:, 2][None] / z**2)
        b = self.f * (self.R[:, 1][None] / z - q[:, 1:2] * self.R[:, 2][None] / z**2)
        return np.stack([a, b], 1)

    def fine(self, P=(0, 0, 700.0)):
        """Pixels per mm, for a drawing from above as well"""
        return float(np.linalg.norm(self.slope(np.array([P], float))[0], ord=2))

    def ray(self, px):
        d = np.c_[(px[:, 0] - self.c[0]) / self.f, -(px[:, 1] - self.c[1]) / self.f, -np.ones(len(px))] @ self.R.T
        return d / np.linalg.norm(d, axis=1)[:, None]


def solve(drawn, near=None, n=60, range_mm=(-260, 260), depth_mm=30.0, calm=1.0):
    """drawn: [(View, points in the photo)]. near(P) -> how far P lies outside a known skin and which way is out"""
    drawn = [(v, rounded(p)) for v, p in drawn]
    size = [v.fine() for v, _ in drawn]  # px per mm
    main = int(np.argmax([edit.measure(p)[-1] / s for (v, p), s in zip(drawn, size)]))
    V, p = drawn[main]
    q = even(p, n)
    d = V.ray(q)
    mid = np.linalg.norm(V.O - [0, 0, 700])
    t = np.linspace(-2600, 2600, 261) + mid
    X = V.O + d[:, None] * t[None, :, None]
    if near is not None:  # the skin that stands says roughly where to look
        h = np.abs(near(X.reshape(-1, 3))[0]).reshape(n, -1)
        first = np.array([t[np.flatnonzero(r < max(40, r.min() + 5))[0]] for r in h])
        first = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(first, 4, mode="edge"), 9), axis=1)
        t = first[:, None] + np.linspace(range_mm[0], range_mm[1], 131)[None]
    else:
        t = np.repeat(t[None], n, 0)
    X = V.O + d[:, None] * t[..., None]
    cost = np.zeros(t.shape)
    for i, (v, pp) in enumerate(drawn):
        if i != main:
            g = cKDTree(pp).query(v.px(X.reshape(-1, 3)))[0].reshape(t.shape) / size[i]
            cost += np.minimum(g, 60.0) ** 2 / 16
    if near is not None:
        cost += (near(X.reshape(-1, 3))[0].reshape(t.shape) / (4 * depth_mm)) ** 2
    # the cheapest calm path through all depths
    best, back = cost[0], []
    for i in range(1, n):
        jump = ((t[i][None] - t[i - 1][:, None]) / 5.0) ** 2 + best[:, None]
        back.append(jump.argmin(0))
        best = jump.min(0) + cost[i]
    k = [int(best.argmin())]
    for b in back[::-1]:
        k.append(int(b[k[-1]]))
    P = X[np.arange(n), k[::-1]]
    D3 = np.zeros((n - 3, n))
    for i in range(n - 3):
        D3[i, i : i + 4] = [-1, 3, -3, 1]
    D2 = np.zeros((n - 2, n))
    for i in range(n - 2):
        D2[i, i : i + 3] = [1, -2, 1]
    for turn in range(48):
        if turn < 40 and turn % 4 == 0:  # no point runs back past its neighbour
            K = np.eye(n) + (300.0 if turn == 0 else 1.0) * D2.T @ D2
            K[0], K[-1] = np.eye(n)[0], np.eye(n)[-1]
            Y = np.linalg.solve(K, P)
            Y[[0, -1]] = P[[0, -1]]
            P = even(Y, n)
        A, b = np.zeros((3 * n, 3 * n)), np.zeros(3 * n)
        gap = max(edit.measure(P)[-1] / (n - 1), 1e-3)
        T = np.gradient(P, axis=0)
        T /= np.linalg.norm(T, axis=1)[:, None] + 1e-9
        for (v, pp), s in zip(drawn, size):
            x, J = v.px(P), v.slope(P)
            dist, i = cKDTree(pp).query(x)
            tan = np.gradient(pp, axis=0)
            tan /= np.linalg.norm(tan, axis=1)[:, None] + 1e-9
            nor = np.stack([-tan[:, 1], tan[:, 0]], 1)
            r = ((x - pp[i]) * nor[i]).sum(1)
            over = np.abs(((x - pp[i]) * tan[i]).sum(1))
            w = np.where(over < 1.5, 1.0, 0.0) / (1 + (r / 3.0) ** 2) / 0.35**2
            g = np.einsum("nk,nkj->nj", nor[i], J)
            for m in range(n):
                A[3 * m : 3 * m + 3, 3 * m : 3 * m + 3] += w[m] * np.outer(g[m], g[m])
                b[3 * m : 3 * m + 3] -= w[m] * r[m] * g[m]
        for m in (0, n - 1):  # the ends stay the ends that were drawn in the main photo
            e = V.slope(P[m : m + 1])[0]
            r = V.px(P[m : m + 1])[0] - q[m]
            A[3 * m : 3 * m + 3, 3 * m : 3 * m + 3] += e.T @ e / 0.5**2
            b[3 * m : 3 * m + 3] -= e.T @ r / 0.5**2
        if near is not None:
            h, N = near(P)
            for m in range(n):
                A[3 * m : 3 * m + 3, 3 * m : 3 * m + 3] += np.outer(N[m], N[m]) / depth_mm**2
                b[3 * m : 3 * m + 3] -= N[m] * h[m] / depth_mm**2
        E = D3.T @ D3 * (calm * 6.0 / 1.0) ** 2 / 4 + D2.T @ D2 * 0.05 * calm
        for c in range(3):
            A[c::3, c::3] += E
            b[c::3] -= E @ P[:, c]
        for m in range(1, n - 1):  # even steps along the line
            r = ((P[m + 1] - 2 * P[m] + P[m - 1]) @ T[m]) / 2
            for j, z in ((m - 1, 0.5), (m, -1.0), (m + 1, 0.5)):
                b[3 * j : 3 * j + 3] -= 0.05 * r * z * T[m]
            A[3 * m : 3 * m + 3, 3 * m : 3 * m + 3] += 0.06 * np.outer(T[m], T[m])
        A[np.diag_indices(3 * n)] += 1e-3
        step = np.linalg.solve(A, b).reshape(-1, 3)
        step *= min(1.0, 25.0 / (np.linalg.norm(step, axis=1).max() + 1e-9))
        P = P + step
        if turn > 40 and np.abs(step).max() < 0.02:
            break
    C = np.linalg.inv(A)
    unsure = np.array([np.sqrt(np.linalg.eigvalsh(C[3 * m : 3 * m + 3, 3 * m : 3 * m + 3])[-1]) for m in range(n)])
    left = []
    for (v, pp), s in zip(drawn, size):
        dd = cKDTree(v.px(even(P, 400))).query(pp)[0]
        left.append(dict(median_px=round(float(np.median(dd)), 2), worst_px=round(float(dd.max()), 2), median_mm=round(float(np.median(dd) / s), 1)))
    return P, left, unsure


def as_rule(P, drawn, near=None, depth_mm=30.0, tol=0.6, most=7, bends=1, start=None, end=None, start_way=None, end_way=None, meets=()):
    """The same line with as few numbers as the photos allow. A level line seen from eye level has no depth of its own in the middle,
    so the free curve wanders there. A rule cannot.

    bends: how often the line may change the side it bends to. 0 for a bow, 1 for an S. More numbers may follow the clicks closer, but a rule that
    begins to sway for it is thrown away: the clicks are shaky, the car is not. start, end: places the line has to go through. start_way, end_way: its direction there.
    meets: lines it has to cross. A door gap is seen from the front and from the back and knows its depth to a millimetre. A level line knows its height only, and takes its depth from the gaps it crosses."""
    from scipy.optimize import least_squares
    import law

    drawn = [(v, rounded(p)[:: max(1, len(rounded(p)) // 60)]) for v, p in drawn]
    size = [v.fine() for v, _ in drawn]
    main = int(np.argmax([edit.measure(p)[-1] / s for (v, p), s in zip(drawn, size)]))
    t = np.linspace(0, 1, 81)
    P = np.asarray(P, float)
    ends = {0: start, -1: end}
    meets = [even(Y, 300) for Y in meets]
    unit = lambda a: np.asarray(a, float) / (np.linalg.norm(a) + 1e-12)
    found = []
    for d in range(2, most + 1):
        B = law.bezier(t, d)
        s = edit.measure(P) / edit.measure(P)[-1]
        A = law.bezier(s, d)
        first = np.linalg.solve(A.T @ A + 1e-3 * np.eye(d + 1), A.T @ P)
        # begin with calm depths: control points in even steps where the free line says little
        X0 = B @ first
        free = np.ones(d + 1, bool)
        for e, p in ends.items():
            if p is not None:
                first[e], free[e] = p, False

        def cost(x, full=False):
            C = first.copy()
            C[free] = x.reshape(-1, 3)
            X = B @ C
            if full == "line":
                return X
            out, px = [], []
            for (v, p), k in zip(drawn, size):
                u = v.px(X)
                e = np.linalg.norm(p[:, None] - u[None], axis=2)
                i = np.clip(e.argmin(1), 1, len(t) - 2)
                w = u[i + 1] - u[i - 1]
                w /= np.linalg.norm(w, axis=1)[:, None] + 1e-9
                q = p - u[i]
                off = q[:, 0] * -w[:, 1] + q[:, 1] * w[:, 0]
                edge = e.min(1)
                off = np.where((i == 1) | (i == len(t) - 2), edge, off)
                out.append(off / 0.4)
                px.append(np.abs(off))
            if bends == 0:  # a bow turns one way only, from the side, from above and from the front
                w3 = np.diff(X, axis=0)
                w3 /= np.linalg.norm(w3, axis=1)[:, None] + 1e-9
                for a, b in ((0, 2), (0, 1), (1, 2)):
                    w = w3[:, [a, b]]
                    long_ = np.linalg.norm(w, axis=1)
                    turn = np.degrees((w[:-1, 0] * w[1:, 1] - w[:-1, 1] * w[1:, 0]) / np.maximum(long_[1:] * long_[:-1], 0.2))
                    out.append(np.minimum(0, turn * np.sign(turn.sum())) * 20)
            v, p = drawn[main]
            for e in (0, -1):
                if ends[e] is None:
                    out.append((v.px(X[[e]]) - p[[e]]).ravel() / 0.8)
            for e, way in ((1, start_way), (-1, end_way)):
                if way is not None:
                    out.append((unit(C[1] - C[0] if e == 1 else C[-1] - C[-2]) - unit(way)) * 150)
            D = np.diff(C, 2, axis=0) if d > 1 else np.zeros((1, 3))
            out.append((np.diff(D, axis=0) if len(D) > 1 else D * 0).ravel() / 60.0)
            out.append((np.diff(C, axis=0) - np.diff(C, axis=0).mean(0)).ravel() / 250.0)
            if full:
                return px
            r = np.concatenate(out)
            r = np.sign(r) * 2 * np.sqrt(2 * (np.sqrt(1 + (r / 2) ** 2) - 1))  # what lies far away is a slip and pulls less
            sure = [near(X[::4])[0] / depth_mm] if near is not None else []  # but the depth is known
            for Y in meets:
                a, w = X[:-1], np.diff(X, axis=0)
                k = np.clip(((Y[:, None] - a) * w).sum(2) / ((w * w).sum(1) + 1e-12), 0, 1)
                gap = a + k[..., None] * w - Y[:, None]
                i = np.linalg.norm(gap, axis=2)
                i = np.unravel_index(i.argmin(), i.shape)
                sure.append(gap[i] * 3)
            return np.concatenate([r, *sure])

        z = least_squares(cost, first[free].ravel(), max_nfev=120)
        X = cost(z.x, "line")
        sway = {}
        for r in law.swings(X):
            sway[r["view"]] = sway.get(r["view"], 0) + 1
        T = np.diff(law.even(X, 41), axis=0)
        T /= np.linalg.norm(T, axis=1)[:, None] + 1e-12
        back = 9 * int((T[4:] * T[:-4]).sum(1).min() < 0)  # turns round within a tenth of its length: a loop, not a line
        found.append((back + max(0, max(sway.values(), default=0) - bends), float(np.mean([np.sqrt((a**2).mean()) for a in cost(z.x, True)])), X, d))
        if found[-1][0] == 0 and found[-1][1] <= tol:
            break
    if LOG is not None:
        LOG.append([(f[3] + 1, f[0], round(f[1], 2)) for f in found])
    calmest = min(f[0] for f in found)
    found = [f for f in found if f[0] == calmest]
    good = max(tol, 1.15 * min(f[1] for f in found))  # the fewest numbers that explain the clicks about as well as many would
    return next(f[1:] for f in found if f[1] <= good)


def as_section(P, drawn, breaks=(), numbers=4, calm=1.2, step=20.0):
    """A shut line that runs up the body side: a door gap, the rear edge of a wing. It is the only line that shows the section of the body in a photo.

    Seen from the side it is one calm curve with few numbers. Its depth is free and may break where character lines cross it (breaks: their heights in mm),
    so the hollow and the ridge of the side come out as they are. Every level line then takes its depth from here (meets)."""
    from scipy.optimize import least_squares

    P = np.asarray(P, float)
    P = P[np.argsort(P[:, 2])]
    z = np.linspace(P[0, 2], P[-1, 2], int(np.clip((P[-1, 2] - P[0, 2]) / step, 8, 60)) + 1)
    t = (z - z[0]) / (z[-1] - z[0])
    B = np.stack([t**i for i in range(numbers + 1)], 1)
    n = len(z)
    broken = sorted({int(np.abs(z - b).argmin()) for b in breaks} & set(range(1, n - 1)))
    whole = [i for i in range(1, n - 1) if i not in broken]
    line = lambda q: np.c_[B @ q[: numbers + 1], q[numbers + 1 :], z]

    def cost(q, full=False):
        X, px = line(q), []
        for v, p in drawn:
            u = v.px(X)
            a, d = u[:-1], np.diff(u, axis=0)
            s = np.clip(((p[:, None] - a) * d).sum(2) / ((d * d).sum(1) + 1e-9), 0, 1)
            g = a + s[..., None] * d - p[:, None]
            px.append(g[np.arange(len(p)), np.linalg.norm(g, axis=2).argmin(1)])
        if full:
            return X, [np.linalg.norm(g, axis=1) for g in px]
        bend = np.diff(q[numbers + 1 :], 2) * (20.0 / (z[1] - z[0])) ** 2
        return np.r_[np.vstack(px).ravel() / 0.4, bend[[i - 1 for i in whole]] * calm, bend[[i - 1 for i in broken]] * 0.1, q[2 : numbers + 1] * 0.004]

    drawn = [(v, rounded(p)[:: max(1, len(rounded(p)) // 60)]) for v, p in drawn]
    start = np.r_[np.linalg.lstsq(B, np.interp(z, P[:, 2], P[:, 0]), rcond=None)[0], np.interp(z, P[:, 2], P[:, 1])]
    X, px = cost(least_squares(cost, start, loss="soft_l1", f_scale=2.0, max_nfev=200).x, True)
    return X, px


def skin(folder):
    with np.load(folder / "skin.npz") as z:
        X, T = z["points"], z["tri"]
    n = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
    N = np.zeros_like(X)
    for k in range(3):
        np.add.at(N, T[:, k], n)
    N /= np.linalg.norm(N, axis=1)[:, None] + 1e-12
    away = X - np.c_[np.clip(X[:, 0], -1200, 1200), X[:, 1] * 0, X[:, 2] * 0 + 750]
    N *= np.where((N * away).sum(1) < 0, -1, 1)[:, None]
    tree = cKDTree(X)

    def near(P):
        d, i = tree.query(P)
        return ((P - X[i]) * N[i]).sum(1) + np.sign(((P - X[i]) * N[i]).sum(1)) * np.maximum(d - 60, 0), N[i]

    return near


def run(src, dst):
    spec = read(src)
    check(set(spec) <= {"cameras", "images", "body", "lines", "depth_mm"} and "lines" in spec, "strokes.json holds cameras, images, body, lines")
    base = src.parent
    cams = read(base / spec["cameras"])
    cams = cams.get("cameras", cams)
    near = skin((base / spec["body"]).resolve(strict=True)) if spec.get("body") else None
    out, rows, issues = {}, {}, []
    later = lambda p: 2 if p.get("meets") else 0 if p.get("section") is not None else 1  # gaps first, what crosses them last
    for name, p in sorted(spec["lines"].items(), key=lambda x: later(x[1])):
        views = {k: v for k, v in p.items() if k.split()[0] in cams}
        check(views, f"{name}: no photo of it is among the cameras")
        drawn = []
        for k, px in views.items():
            cam = cams[k.split()[0]]
            side = -1 if "left" in k.split() else 1 if "right" in k.split() else (1 if cam["matrix_world"][1][3] > 0 else -1)
            drawn.append((View(cam, side), px))
        P, left, unsure = solve(drawn, near, int(p.get("points", 60)), depth_mm=float(p.get("depth_mm", spec.get("depth_mm", 30.0))), calm=float(p.get("calm", 1.0)))
        unknown = [k for k in p.get("meets", []) if k not in out]
        check(not unknown, f"{name}: meets names lines of this file that do not wait for others: {', '.join(unknown)}")
        if p.get("section") is not None:
            check(np.ptp(P[:, 2]) > 0.5 * np.linalg.norm(np.ptp(P, 0)) and len(drawn) > 1, f"{name}: section is for a line that runs up the body, drawn in two photos or more")
            P, off = as_section(P, drawn, p["section"], int(p.get("numbers", 4)))
            left = [dict(median_px=round(float(np.median(e)), 2), worst_px=round(float(e.max()), 2)) for e in off]
        elif p.get("rule", True):
            off, P, _numbers = as_rule(P, drawn, near, float(p.get("depth_mm", spec.get("depth_mm", 30.0))), bends=int(p.get("bends", 1)), **{k: p[k] for k in ("start", "end", "start_way", "end_way") if k in p}, meets=[np.asarray(out[k]) for k in p.get("meets", [])])
            left = []
            for (v, q) in drawn:
                dd = cKDTree(v.px(even(P, 400))).query(rounded(q))[0]
                left.append(dict(median_px=round(float(np.median(dd)), 2), worst_px=round(float(dd.max()), 2)))
        if p.get("middle"):  # starts on the middle plane
            P[0 if p["middle"] == "start" else -1, 1] = 0
        out[name] = np.round(P, 3).tolist()
        rows[name] = dict(photos=dict(zip(views, left)), depth_unsure_mm=round(float(np.median(unsure)), 1))
        for k, e in zip(views, left):
            if e["worst_px"] > 3.0:
                issues.append(dict(code="PHOTOS_DISAGREE", severity="review", where=f"{name} in {k}", why=f"the line leaves what was drawn by {e['worst_px']} px. One of the drawings follows another edge"))
        if np.median(unsure) > 12:
            issues.append(dict(code="DEPTH_UNSURE", severity="review", where=name, why=f"could move {np.median(unsure):.0f} mm towards the photos without any of them noticing. Draw it in a photo from another side"))
    write(dst / "strokes.json", dict(lines=out))
    report = dict(status="REVIEW" if issues else "PASS", scope="Lines drawn over photos, solved in space", issues=issues, lines=rows, brief=dict(lines=len(out), result="strokes.json"))
    write(dst / "report.json", report)
    return report
