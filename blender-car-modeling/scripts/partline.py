"""Part drawings into lines in space, and the place of each part on the car.

marks.json: {"views": {"front": {"image": "bumper-front.png", "zero": [46.5, 0], "zoom": 1}, "right": {...}},
             "lines": {"Edge": {"front": [[u, v], ...], "right": [[u, v], ...], "kind": "border"}}}
A few points per line are enough, the edge between them is found in the picture. Give the same number of points in every view, then the first
belongs to the first and so on; otherwise the axis they share tells which place is which. One pixel at zoom 1 is the unit of the part.
The zeros of all views show the same place of the part. car.py partline marks.json outdir"""

import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import blueprint
import edit
import law
import stroke
from quality import flag, result, write

AXES = {v: [int(np.flatnonzero(np.array(r))[0]) for r in (R[0], R[1])] for v, R in blueprint.LOOK.items()}


def flat(view, zoom, zero):
    """The camera of a drawing in units of the part. Half a car has its left half at +Y: from the front and from above it lies left of the middle"""
    side = -1 if view in ("front", "top", "bottom") and zero[0] is not None and view != "bottom" else 1
    return stroke.View(blueprint.camera((10, 10), view, 1 / zoom, (0, 0, 0), zero), side)


def pair(a, b, n=160):
    """Two views of one line share one axis. Which place of the one is which place of the other: as level as possible, and in step where the line runs level.

    a, b: the shared axis along both lines (mm or px), evenly spaced. Returns two lists of indices"""
    f = np.linspace(0, 1, len(a))[:, None] - np.linspace(0, 1, len(b))[None]
    C = (np.asarray(a)[:, None] - np.asarray(b)[None]) ** 2 + (f * 12) ** 2
    D = np.full((len(a) + 1, len(b) + 1), np.inf)
    D[0, 0] = 0
    for i in range(len(a)):
        for j in range(len(b)):
            D[i + 1, j + 1] = C[i, j] + min(D[i, j], D[i, j + 1] + 0.02, D[i + 1, j] + 0.02)
    i, j, P = len(a), len(b), []
    while i and j:
        P.append((i - 1, j - 1))
        k = int(np.argmin([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]]))
        i, j = i - (k != 2), j - (k != 1)
    return np.array(P[::-1]).T


def curve(p, n=160):
    """A few points into an even line: straight where only two are given"""
    p = np.asarray(p, float)
    if len(p) == 2:
        return p[0] + np.linspace(0, 1, n)[:, None] * (p[1] - p[0])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    q = PchipInterpolator(s, p)(np.linspace(0, s[-1], 4 * n))
    return law.even(np.c_[q, q[:, 0] * 0], n)[:, :2]


def back(view, zoom, zero, uv):
    """Pixels of one view into the two axes it knows"""
    R = np.array(blueprint.LOOK[view], float)
    q = (np.asarray(uv, float) - zero) / zoom
    side = np.array([1, -1 if view in ("front", "top") else 1, 1.0])
    out = np.full((len(q), 3), np.nan)
    for a, x in ((R[0] * side, q[:, 0]), (R[1] * side, -q[:, 1])):
        i = int(np.abs(a).argmax())
        out[:, i] = a[i] * x
    return out


def doubt(g, uv, kind="border", wide=34.0):
    """A click beside the edge still finds something: the picture is never quite even. None, or how much stronger an edge lies how far beside it.
    Not every hit is a mistake, a soft crease may well run beside an outline. It is the place to look at once more"""
    E = blueprint.signal(g, kind, 1.0)
    there = lambda q: float(np.median(map_coordinates(E, [q[:, 1], q[:, 0]], order=1)))
    own, best = there(uv), blueprint.snap(g, uv, wide, kind, stiff=1.0)[0]
    far = float(np.median(cKDTree(law.even(np.c_[uv, uv[:, 0] * 0], 400)[:, :2]).query(best)[0]))
    more = there(best) / max(own, 1e-6)
    return dict(times=round(more, 1), px=round(far)) if own < 0.12 * np.percentile(E, 99.5) and more > 3 and far > 6 else None


def read(marks, root=".", say=print, unsure=None):
    """Lines of one part in its own units. Returns lines, and for every line how far it lies from the edges found (px)"""
    root = Path(root)
    V = {v: (cv2.imread(str(root / o["image"]), 0), float(o.get("zoom", 1)), np.array(o["zero"], float)) for v, o in marks["views"].items()}
    for v, (g, _, _) in V.items():
        if g is None:
            raise ValueError(f"{v}: no picture at {marks['views'][v]['image']}")
    out, fit = {}, {}
    for n, o in marks["lines"].items():
        drawn, G = [], []
        # the same number of points in every view: the first belongs to the first, the second to the second
        at = {v: np.asarray(o[v]["at"] if isinstance(o[v], dict) else o[v], float) for v in V if v in o}
        same = len(at) > 1 and len({len(p) for p in at.values()}) == 1 and len(next(iter(at.values()))) > 2
        if same:
            with np.errstate(all="ignore"):
                P = np.nanmean(np.stack([back(v, V[v][1], V[v][2], p) for v, p in at.items()]), 0)
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            whole = law.even(PchipInterpolator(s, P)(np.linspace(0, s[-1], 640)), 160)
        for v, (g, zoom, zero) in V.items():
            if v not in o:
                continue
            own = dict(o)
            p = own[v]
            if isinstance(p, dict):
                own.update(p)
                p = p["at"]
            uv = flat(v, zoom, zero).px(whole) if same else curve(p)
            if own.get("snap", True):
                q, ok = blueprint.snap(g, uv, own.get("reach", 6.0), own.get("kind", "border"), own.get("step", 3.0), own.get("stiff", 3.0), own.get("soft", 1.0), own.get("least", 0.15))
                if ok.sum() < max(4, 0.3 * len(ok)):
                    say(f"{n}: {v} shows no edge there, points taken as they are")
                    q, w = uv, np.full(len(uv), 0.5)
                else:  # where there is nothing to see the points hold it, but loosely
                    q, w = np.where(ok[:, None], q, law.even(np.c_[uv, uv[:, 0] * 0], len(q))[:, :2]), np.where(ok, 1.0, 0.25)
            else:
                q, w = uv, np.ones(len(uv))
            drawn.append((flat(v, zoom, zero), q, v, w))
            G.append(back(v, zoom, zero, uv))
            if not own.get("snap", True) and not same:
                drawn[-1] = (*drawn[-1][:3], np.full(len(uv), 0.6))
        if not G:
            continue
        # all views run the same way, and the same place of the line is found in each of them
        for k in range(1, 1 if same else len(G)):
            i = [a for a in range(3) if np.isfinite(G[0][0, a]) and np.isfinite(G[k][0, a])][0]
            d = (G[0][-1, i] - G[0][0, i]) * (G[k][-1, i] - G[k][0, i])
            if d < 0 and abs(G[0][-1, i] - G[0][0, i]) > 4:
                say(f"{n}: the views run in opposite directions, turned one round")
                G[k] = G[k][::-1]
                drawn[k] = (drawn[k][0], drawn[k][1][::-1], drawn[k][2], drawn[k][3][::-1])
            a, b = pair(G[0][:, i], G[k][:, i])
            G[0], G[k] = G[0][a], G[k][b]
            for m in range(1, k):
                G[m] = G[m][a]
        with np.errstate(all="ignore"):
            X = np.nanmean(np.stack(G), 0)
        if len(G) > 1:
            X = law.even(X, 160)
        lost = np.isnan(X).all(0)
        if lost.any():
            if "at" not in o:
                raise ValueError(f"{n}: seen from one side only, give 'at': the missing axis as a number")
            X[:, lost] = o["at"]
        if len(G) == 1:
            q = drawn[0][1]
            X0 = back(drawn[0][2], V[drawn[0][2]][1], V[drawn[0][2]][2], q)
            X0[:, lost] = o["at"]
            X = law.even(X0, 160)
        Z, d = rule(X, [(a, b, w) for a, b, _, w in drawn], o.get("bends", 1), o.get("most", 9), o.get("tol", 0.5), tuple(np.flatnonzero(lost)), whole[::8] if same else None)
        Z = law.even(Z, 160)
        if o.get("middle"):
            Z[0 if abs(Z[0, 1]) < abs(Z[-1, 1]) else -1, 1] = 0
        e = {}
        for a, b, v, w in drawn:
            r = cKDTree(a.px(law.even(Z, 500))).query(b[w > 0.4])[0]
            e[v] = (float(np.median(r)), float(np.percentile(r, 95)))
            own = {**o, **(o[v] if isinstance(o[v], dict) else {})}
            d_ = doubt(V[v][0], a.px(Z), own.get("kind", "border")) if own.get("snap", True) else None
            if d_:
                say(f"LOOK AGAIN {n}: hardly an edge where it was clicked in {v}, one {d_['times']} times as strong {d_['px']} px beside it")
                if unsure is not None:
                    unsure.append(dict(line=n, view=v, **d_))
        out[n], fit[n] = Z, e
        say(f"{n:14s} {d + 1} numbers | " + " | ".join(f"{v} {a:.1f}/{b:.1f} px" for v, (a, b) in e.items()))
    return out, fit


def rule(G, drawn, bends=1, most=9, tol=0.5, fixed=(), guide=None):
    """The curve with the fewest numbers that lies on the edges of all views at once and ends where they end.

    G: first guess, n x 3. drawn: [(View, places on the edge from the beginning to the end, how sure each is)]. fixed: axes that are known already.
    guide: the same line in space as the marks say it. A level line slides along itself in a view, only this tells how far back it lies"""
    t = np.linspace(0, 1, 121)
    s = edit.measure(G) / edit.measure(G)[-1]
    free = [i for i in range(3) if i not in fixed]
    size = edit.measure(G)[-1]
    best = None
    course = []
    for _, p, _ in drawn:
        p = law.even(np.c_[p, p[:, 0] * 0], 300)[:, :2]
        w = np.gradient(p, axis=0)
        course.append((cKDTree(p), p, w / (np.linalg.norm(w, axis=1)[:, None] + 1e-9)))
    for d in range(1 if bends == 0 else 2, most + 1):
        B, A = law.bezier(t, d), law.bezier(s, d)
        C0 = np.linalg.solve(A.T @ A + 1e-4 * np.eye(d + 1), A.T @ G)

        def line(x):
            C = C0.copy()
            C[:, free] = x.reshape(d + 1, -1)
            return C, B @ C

        def miss(X):
            out = []
            for v, p, _ in drawn:
                u = v.px(X)
                j = np.clip(np.linalg.norm(p[:, None] - u[None], axis=2).argmin(1), 1, len(u) - 2)
                w = u[j + 1] - u[j - 1]
                w /= np.linalg.norm(w, axis=1)[:, None] + 1e-9
                e = p - u[j]
                out.append(e[:, 0] * -w[:, 1] + e[:, 1] * w[:, 0])
            return out

        def stray(X):  # and no place of the curve may lie off the edge: no hooks, no overrun
            out = []
            for (v, _, _), (tree, p, w) in zip(drawn, course):
                u = v.px(X[::3])
                j = tree.query(u)[1]
                e = u - p[j]
                r = np.where((j == 0) | (j == len(p) - 1), np.hypot(*e.T), e[:, 0] * -w[j, 1] + e[:, 1] * w[j, 0])
                out.append(r / np.sqrt(len(r)) * 5)
            return out

        def res(x):
            C, X = line(x)
            r = [2 * np.sqrt(np.sqrt(1 + (e * h) ** 2) - 1) * np.sign(e) / np.sqrt(len(e)) * 8 for e, (_, _, h) in zip(miss(X), drawn)]
            r += stray(X)
            if guide is not None:
                e = guide[:, None] - X[None]
                e = e[np.arange(len(guide)), (e**2).sum(2).argmin(1)]
                far = np.linalg.norm(e, axis=1)[:, None]
                r.append((e * np.maximum(0, far - 3) / (far + 1e-9)).ravel() / np.sqrt(len(guide)) * 2.5)
            r += [(v.px(X[[k]]) - p[[k]]).ravel() * 1.5 * h[k] for v, p, h in drawn for k in (0, -1)]
            D = np.diff(C, 2, axis=0) if d > 1 else np.zeros((1, 3))
            r.append((np.diff(D, axis=0) if len(D) > 1 else D * 0).ravel() / size * 3)
            W = np.diff(C, axis=0)
            return np.concatenate(r + [(W - W.mean(0)).ravel() / size * 1.5])

        z = least_squares(res, C0[:, free].ravel(), max_nfev=60)
        X = line(z.x)[1]
        e = np.concatenate([np.abs(e)[h > 0.4] for e, (_, _, h) in zip(miss(X), drawn)])
        sways = max(0, len(law.swings(X)) - bends) if d > 2 else 0
        cost = np.sqrt((e**2).mean()) + 0.03 * d + 0.6 * sways
        if best is None or cost < best[0]:
            best = cost, X, d
        if np.median(e) < tol * 0.6 and np.percentile(e, 95) < 2 * tol and not sways:
            break
    return best[1], best[2]


def show(marks, L, root=".", k=2.0):
    """Every view as a relief: one colour is one way the metal faces, so a fold is a change of colour. White: the line found. Rings: the clicks"""
    o = []
    for v, w in marks["views"].items():
        a = blueprint.relief(cv2.imread(str(Path(root) / w["image"]), 0), k)
        c = flat(v, float(w.get("zoom", 1)), w["zero"])
        for n, X in L.items():
            own = marks["lines"].get(n, {}).get(v)
            if own is None:
                continue
            q = c.px(np.asarray(X)) * k + (k - 1) / 2
            for colour, wide in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                cv2.polylines(a, [np.round(q * 8).astype(int).reshape(-1, 1, 2)], False, colour, wide, cv2.LINE_AA, 3)
            cv2.putText(a, n, tuple(int(x) for x in q[len(q) // 2]), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            for x, y in own["at"] if isinstance(own, dict) else own:
                if np.isfinite(x) and np.isfinite(y):
                    cv2.circle(a, (int(x * k), int(y * k)), 4, (255, 0, 255), 1, cv2.LINE_AA)
        o.append(a)
    h = max(a.shape[0] for a in o)
    return np.hstack([np.pad(a, ((0, h - a.shape[0]), (0, 8), (0, 0))) for a in o])


def moved(cam, t):
    """A camera shifted (mm), turned (rad), zoomed (log) and with its centre moved (100 px)"""
    M = np.array(cam["matrix_world"], float)
    M[:3, :3] = Rotation.from_rotvec(t[3:6]).as_matrix() @ M[:3, :3]
    M[:3, 3] += np.asarray(t[:3]) / 1000
    return dict(cam, f_px=cam["f_px"] * float(np.exp(t[6])), principal=[cam["principal"][0] + t[7] * 100, cam["principal"][1] + t[8] * 100], matrix_world=M.tolist())


def put(X, seat):
    """Lines of a part on the car. seat: mm per unit, x, z, degrees nose up, y (0 where the sheet shows the middle of the car)"""
    s, x, z, a, y = [*seat, 0.0, 0.0][:5]
    c, w = np.cos(np.radians(a)), np.sin(np.radians(a))
    X = np.asarray(X, float) * s
    return np.stack([c * X[:, 0] + w * X[:, 2] + x, X[:, 1] + y, -w * X[:, 0] + c * X[:, 2] + z], 1)


def seat(known, parts, seats, seen, cams, say=print, held=(), soft=1.0, rounds=3, ties=(), pitch=0.5, aside=()):
    """Where every part sits and how large one of its units is, together with the cameras of the photos.

    known: lines in space that stand (mm). parts: {part: lines in its units}. seats: {part: [mm per unit, x, z, degrees nose up]} as a first guess.
    seen: {photo: [(line, side, points in the photo)]}; a line of a part is written part/line. held: photos whose camera stays.
    ties: [(part/line, other line, how sure in mm)] two lines that run along each other on the finished car. pitch: how far a sheet may be tilted (degrees)
    aside: parts whose sheet does not show the middle of the car, a lamp or a mirror. Their y is looked for too
    Returns seats, cameras and the misses in thousandths of the picture"""
    names = list(parts)
    B = {f"{p}/{n}": law.even(np.asarray(X, float), 100) for p in names for n, X in parts[p].items()}
    K = {n: law.even(np.asarray(X, float), 120) for n, X in known.items()}
    seen = {v: [(n, s, np.asarray(q, float)[:: max(1, len(q) // 24)]) for n, s, q in o if n in B or n in K] for v, o in seen.items()}
    free = [v for v in seen if v not in held]
    m = 5 * len(names)

    def place(n, x):
        if n in K:
            return K[n]
        i = 5 * names.index(n.split("/")[0])
        return put(B[n], x[i : i + 5])

    def tie(x):
        out = []
        for a, b, sure in ties:
            P, Q = place(a, x), place(b, x)
            d, i = cKDTree(Q).query(P[::6])
            j = np.clip(i, 1, len(Q) - 2)
            t = Q[j + 1] - Q[j - 1]
            t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9
            e = P[::6] - Q[j]
            e = e - (e * t).sum(1)[:, None] * t
            e[(i == 0) | (i == len(Q) - 1)] = 0
            out.append((e / sure).ravel())
        return out

    def miss(x, v, o):
        c = moved(cams[v], x[m + 9 * free.index(v) :][:9]) if v in free else cams[v]
        k = 1000 / max(c["width"], c["height"])
        V = {a: stroke.View(c, a) for a in (1, -1)}
        out = []
        for n, s, q in o:
            P = V[s].px(place(n, x))
            i = ((q[:, None] - P[None]) ** 2).sum(2).argmin(1)
            j = np.clip(i, 1, len(P) - 2)
            a = P[j + 1] - P[j - 1]
            a /= np.linalg.norm(a, axis=1)[:, None] + 1e-9
            e = q - P[j]
            r = e[:, 0] * -a[:, 1] + e[:, 1] * a[:, 0]
            out.append(np.where((i == 0) | (i == len(P) - 1), 0 * r, r) * k)
        return out

    x0 = np.r_[[a for p in names for a in [*seats[p], 0.0, 0.0][:5]], np.zeros(9 * len(free))]
    use = {v: list(o) for v, o in seen.items()}
    small = np.r_[np.tile([1e-4, 0.05, 0.05, 0.003, 0.05], len(names)), np.tile([1, 1, 1, 1e-4, 1e-4, 1e-4, 1e-3, 0.01, 0.01], len(free))]

    def calm(x):
        c = x[m:].reshape(-1, 9)
        return np.concatenate([c[:, 7] * 8, c[:, 8] * 8, c[:, 6] * 150, x[3:m:5] / pitch * 5, x[4:m:5] * [0.0 if p in aside else 100.0 for p in names]] + tie(x))

    def solve_(use, x, most=25):
        """Steps with a damped normal equation. A photo depends on its own camera and on the parts in it only, so its slopes cost few looks"""
        see = {v: [i for i, p in enumerate(names) if any(n.startswith(p + "/") for n, _, _ in o)] for v, o in use.items() if o}
        weigh = lambda r: 1 / np.sqrt(1 + (r / soft) ** 2)
        cost = lambda x: sum((2 * soft**2 * (np.sqrt(1 + (np.concatenate(miss(x, v, use[v])) / soft) ** 2) - 1)).sum() for v in see) + (calm(x) ** 2).sum()
        damp, now = 1e-3, cost(x)
        for _ in range(most):
            A, g = np.zeros((len(x), len(x))), np.zeros(len(x))
            for v, ps in see.items():
                col = [5 * i + k for i in ps for k in range(5)] + ([m + 9 * free.index(v) + k for k in range(9)] if v in free else [])
                r = np.concatenate(miss(x, v, use[v]))
                J = np.zeros((len(r), len(col)))
                for k, a in enumerate(col):
                    y = x.copy()
                    y[a] += small[a]
                    J[:, k] = (np.concatenate(miss(y, v, use[v])) - r) / small[a]
                J[np.abs(J) * small[col] > 3] = 0  # a place that jumped to another piece says nothing about the slope
                w = weigh(r)[:, None]
                A[np.ix_(col, col)] += J.T @ (J * w)
                g[col] += J.T @ (r * w[:, 0])
            r = calm(x)
            J = np.stack([(calm(x + small[a] * (np.arange(len(x)) == a)) - r) / small[a] for a in range(m)] + [np.zeros(len(r))] * (len(x) - m), 1)
            for j in range(len(free)):
                for b, (k, f) in enumerate(((7, 8), (8, 8), (6, 150))):
                    J[b * len(free) + j, m + 9 * j + k] = f
            A += J.T @ J
            g += J.T @ r
            for _ in range(8):
                y = x - np.linalg.solve(A + damp * np.diag(np.diag(A) + 1e-9), g)
                new = cost(y)
                if new < now:
                    break
                damp *= 6
            else:
                return x
            gain, x, now, damp = now - new, y, new, damp / 5
            if gain < 1e-4 * now:
                break
        return x

    for it in range(rounds):
        x0 = solve_(use, x0)
        M = {v: [float(np.median(np.abs(r))) for r in miss(x0, v, o)] for v, o in use.items()}
        if it + 1 < rounds:
            lim = max(1.5, 3 * np.median([a for o in M.values() for a in o]))
            use = {v: [t for t, e in zip(o, M[v]) if e < lim] for v, o in use.items()}
    seats = {p: [float(a) for a in x0[5 * i : 5 * i + 5]] for i, p in enumerate(names)}
    out = {v: (moved(cams[v], x0[m + 9 * free.index(v) :][:9]) if v in free else cams[v]) for v in seen}
    miss_ = {v: [(n, s, float(np.median(np.abs(r)))) for (n, s, _), r in zip(o, miss(x0, v, o))] for v, o in seen.items()}
    for p, (s, x, z_, a, _) in seats.items():
        say(f"{p}: one unit {s:.4f} mm, zero at x {x:.1f} z {z_:.1f}, {a:+.2f} degrees")
    for v, o in miss_.items():
        say(f"{v}: median {np.median([e for _, _, e in o]):.2f}, worst " + ", ".join(f"{n}{'' if s > 0 else '-'} {e:.1f}" for n, s, e in sorted(o, key=lambda t: -t[2])[:4]))
    return seats, out, miss_


def run(src, dst):
    src, dst = Path(src), Path(dst)
    marks = json.loads(src.read_text(encoding="utf-8-sig"))
    dst.mkdir(parents=True, exist_ok=True)
    said, unsure, issues = [], [], []
    L, fit = read(marks, src.parent, said.append, unsure)
    for r in unsure:
        flag(issues, "MARK_BESIDE_EDGE", f"{r['line']}@{r['view']}", "Hardly an edge runs where this line was clicked, a much stronger one beside it. Look at marks.png: does the line lie on a change of colour? If not, click it again.", "REVIEW", times=r["times"], px=r["px"])
    for n, e in fit.items():
        for v, (mid, far) in e.items():
            if far > 4:
                flag(issues, "VIEWS_DISAGREE", f"{n}@{v}", "The line in space misses the edge found in this view. The clicks of the views do not belong together point by point, or one view shows another edge.", "REVIEW", mm=round(far, 1))
        for r in law.turns_back(L[n]):
            flag(issues, "LINE_TURNS_BACK", n, "This line runs back the way it came. Click it in one go.", "REVIEW", at_mm=r["at"], turn_deg=r["deg"])
    write(dst / "lines.json", {n: X.round(3).tolist() for n, X in L.items()})
    write(dst / "fit.json", {n: {v: dict(median_px=round(a, 2), p95_px=round(b, 2)) for v, (a, b) in e.items()} for n, e in fit.items()})
    cv2.imwrite(str(dst / "marks.png"), show(marks, L, src.parent))
    brief = dict(lines=len(L), views=list(marks["views"]), look_again=[f"{r['line']}@{r['view']}" for r in unsure], look_at="marks.png", next="partline.seat puts the part on the car: references/designs.md")
    out = dict(status=result(issues), scope="Lines of one part in its own units, from its drawings", said=said, brief=brief, issues=issues)
    write(dst / "report.json", out)
    return out


if __name__ == "__main__":
    print(json.dumps(run(*sys.argv[1:3])["brief"]))
