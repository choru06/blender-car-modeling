"""The body set down straight from its lines. A line is a rule and stays one: the sheet says how deep it lies, nothing else may move it.

No search and no trade between neighbours, so nothing can start to wander, and a whole car takes seconds."""

from collections import defaultdict
import numpy as np
from numpy.polynomial import legendre
from scipy.interpolate import PchipInterpolator
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
import edit
import fairing
import law

TWIN = np.array([1, -1, 1])


def onto(form, p, middle=None, rounds=6):
    """Straight on to a sheet"""
    p = p.copy()
    for _ in range(rounds):
        g = form.slope(p)
        if middle is not None:
            g[middle, 1] = 0
        p -= (form.off(p) / np.maximum((g * g).sum(1), 1e-9))[:, None] * g
    return p


def sweep(t, d, w, level, bends=()):
    """One calm sweep through displacements d at t in 0..1, with a corner allowed where the line crosses a crease"""
    base = lambda u: np.hstack([legendre.legvander(2 * np.asarray(u) - 1, level), *[np.maximum(np.asarray(u) - b, 0)[:, None] for b in bends]])
    A = base(t)
    dear = np.r_[1e-3 * (1.0 + np.arange(level + 1) ** 4), np.full(len(bends), 1e-4)]
    k = np.linalg.solve(A.T @ (A * w[:, None]) + np.diag(dear), A.T @ (d * w[:, None]))
    return lambda u: base(np.atleast_1d(u)) @ k


def spread_out(quads, n, P0, P, known):
    """Points nobody placed go along with their neighbours: the calmest field that joins what is known"""
    e = np.unique(np.sort(np.stack([quads, np.roll(quads, -1, 1)], 2).reshape(-1, 2), 1), axis=0)
    w = 1 / np.maximum(np.linalg.norm(P0[e[:, 0]] - P0[e[:, 1]], axis=1), 1.0)
    A = coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr()
    L = diags(np.asarray(A.sum(1)).ravel()) - A
    free = np.array(sorted(set(range(n)) - known), int)
    if not len(free):
        return P
    k = np.array(sorted(known), int)
    d = np.zeros_like(P)
    d[k] = (P - P0)[k]
    # neighbours of neighbours: a sheet that bends as little as it can
    B = (L @ diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1e-9)) @ L + 1e-6 * diags(np.ones(n))).tocsr()
    if len(k):
        d[free] = splu(B[free][:, free].tocsc()).solve(-np.asarray(B[free][:, k] @ d[k]))
    out = P.copy()
    out[free] = P0[free] + d[free]
    return out


def place(P0, quads, made, pairs, side, C, done, middle):
    """Every net point and every line on its sheet. Lines are rewritten in C as wholes.

    made: form.Mold already fitted, or None"""
    n = len(P0)
    P, known = P0.copy(), set()
    rows = defaultdict(list)
    for v, name, u in pairs:
        if side[v] > 0:
            rows[name].append((v, u))
    settled = {v for name, r in rows.items() if name in done for v, _ in r}
    known |= settled
    where = {}
    if made:
        for name, form in made.made.items():
            ids = np.array([v for v, names in made.of.items() if name in names], int)
            late = np.array([v for v in ids if v not in known], int)
            early = np.array([v for v in ids if v in known], int)
            mid = np.array([v in middle for v in late], bool)
            Q = onto(form, P[late], mid)
            if len(early):  # what an earlier sheet settled stands, and this sheet runs up to it
                rest = P[early] - onto(form, P[early], np.array([v in middle for v in early], bool))
                far, i = cKDTree(P[early]).query(Q, k=min(4, len(early)))
                far, i = far.reshape(len(Q), -1), i.reshape(len(Q), -1)
                w = 1 / np.maximum(far, 1.0) ** 2
                Q += (rest[i] * (w / w.sum(1, keepdims=True))[..., None]).sum(1) * np.exp(-((far[:, 0] / 120.0) ** 2))[:, None]
                Q[mid, 1] = 0
            P[late] = Q
            known |= set(late.tolist())
            for v in late:
                where.setdefault(int(v), name)
    # whole lines go to the sheet they lie on
    went = {}
    for name, r in rows.items():
        if name in done:
            continue
        X = C[name]
        count = defaultdict(int)
        for v, _ in r:
            if v in where:
                count[where[v]] += 1
        t = edit.measure(X)
        t = t / t[-1]
        if count and max(count.values()) >= max(2, 0.6 * len(r)):
            Y = onto(made.made[max(count, key=count.get)], X, np.abs(X[:, 1]) < 1e-6)
        else:
            moved = [(u, P[v] - P0[v]) for v, u in r if v in known]
            if not moved:
                continue
            u, d = np.array([m[0] for m in moved]), np.array([m[1] for m in moved])
            level = int(np.clip(len(np.unique(np.round(u, 3))) - 1, 0, 3))
            Y = X + sweep(u, d, np.ones(len(u)), level)(t)
            Y[np.abs(X[:, 1]) < 1e-6, 1] = 0
        went[name] = float(np.linalg.norm(Y - X, axis=1).max())
        C[name] = Y
    # net points on a line lie on that line, where two cross they share the place
    at = defaultdict(list)
    for name, r in rows.items():
        for v, u in r:
            at[v].append(name)
    for v, names in at.items():
        real = [k for k in names if not k.startswith("F_")] or names
        fixed = [k for k in real if k in done]
        p = P[v] if v in known else P0[v]
        for _ in range(12):
            p = np.mean([edit.near(C[k], p)[0] for k in (fixed or real)], 0)
        if v in middle:
            p[1] = 0
        P[v] = p
        known.add(v)
    far, twin = cKDTree(P0).query(P0 * TWIN)
    for v in range(n):  # the other half
        if side[v] < 0 and far[v] < 0.5 and int(twin[v]) in known:
            P[v] = P[twin[v]] * TWIN
            known.add(v)
    P = spread_out(quads, n, P0, P, known)
    return P, went


def control(P, quads, folds, V=None):
    """Control points whose finished skin passes through every net point"""
    n = len(P)
    S, q, at, count = None, quads, dict(folds[0]), n
    for _ in range(2):
        M, q, at, *_e = fairing.subdivide(q, count, at)
        S, count = M if S is None else M @ S, M.shape[0]
    own = S.tocsr()[:n]
    return splu(own.tocsc()).solve(P)


def even_shift(s, d, w, bends=(), wide=22.0):
    """The calmest shift along a line that agrees with what is wanted point by point. It may turn a corner only at bends"""
    n = len(s)
    if n < 4 or not w.any():
        return np.zeros_like(d)
    h = np.maximum(np.diff(s), 1e-6)
    a, b = h[:-1], h[1:]
    D = diags([2 / a / (a + b), -2 / a / b, 2 / b / (a + b)], [0, 1, 2], shape=(n - 2, n))
    free = np.ones(n - 2)
    for x in bends:
        free[np.argmin(np.abs(s[1:-1] - x))] = 1e-4
    step = np.median(h)
    M = diags(w.astype(float) + 1e-6) + wide**4 * D.T @ diags(free * ((a + b) / 2 / step)) @ D
    return splu(M.tocsc()).solve(d * w[:, None])


def set_on_sheets(P0, quads, made, pairs, side, C, done, middle):
    """The same for sheets.Sheets: lines went where the sheets meet, everything between lies on its own sheet"""
    n = len(P0)
    P = P0.copy()
    went_to = made.points()
    rows = defaultdict(list)
    for v, name, u in pairs:
        if side[v] > 0:
            rows[name].append((v, u))
    went, share = {}, {}
    for name, r in rows.items():
        if name in done:
            continue
        moved = [(u, went_to[v] - P0[v]) for v, u in r if v in went_to]
        if not moved:
            continue
        u, d = np.array([m[0] for m in moved]), np.array([m[1] for m in moved])
        X = C[name]
        t = edit.measure(X)
        t = share[name] = t / t[-1]
        bends = sorted({round(u_, 4) for v, u_ in r if made.crossed[v] - {name} and 0.06 < u_ < 0.94})
        order_ = np.argsort(u)
        u, d = u[order_], d[order_]
        first = np.r_[True, np.diff(u) > 1e-4]
        u, d = u[first], d[first]
        Y = X + (PchipInterpolator(u, d)(np.clip(t, u[0], u[-1])) if len(u) > 1 else d[:1])
        # and now to where its sheets are, as one calm shift of the whole line
        order = sorted(r, key=lambda x: x[1])
        want, trust = np.zeros_like(Y), np.zeros(len(Y))
        for (a, ua), (b, ub) in zip(order[:-1], order[1:]):
            gs = made.beside.get(tuple(sorted((a, b))))
            if not gs or len(gs) > 2 or a in made.given or b in made.given:
                continue
            i = np.flatnonzero((t >= ua - 1e-9) & (t <= ub + 1e-9))
            if len(i):
                Z = made.meet(Y[i], gs, np.abs(X[i, 1]) < 1e-6)
                far_ = np.linalg.norm(Z - Y[i], axis=1)
                want[i], trust[i] = Z - Y[i], far_ < (60 if len(gs) == 1 else 25)
        Y += even_shift(t * edit.measure(X)[-1], want, trust, [b * edit.measure(X)[-1] for b in bends])
        Y[np.abs(X[:, 1]) < 1e-6, 1] = 0
        went[name] = float(np.linalg.norm(Y - X, axis=1).max())
        C[name] = Y
    at = defaultdict(list)
    for name, r in rows.items():
        for v, _ in r:
            at[v].append(name)
    known = set()
    for v, names in at.items():
        fixed = [k for k in names if k in done]
        p = went_to.get(v, P0[v])
        if fixed or len(names) == 1 or v not in went_to:  # where lines meet the sheets have said where, and the lines come there
            for _ in range(12):
                p = np.mean([edit.near(C[k], p)[0] for k in (fixed or names)], 0)
        if v in middle:
            p[1] = 0
        gs = made.of.get(v, ())
        if not fixed and v not in made.given and 0 < len(gs) < 3:  # a point between two others that lie on the sheet has to lie on it too, or the sheet gets a bump there
            q = made.meet(p[None], gs, np.array([v in middle]))[0]
            if np.linalg.norm(q - p) < 12:
                p = q
        P[v] = p
        known.add(v)
    # lines that meet in a point meet there exactly, and the difference runs out along each of them
    for name, r in rows.items():
        if name in done:
            continue
        X = C[name]
        t = share.get(name)
        if t is None:
            t = edit.measure(X)
            t = t / t[-1]
        spots = {}
        for v, u in r:
            if len(at[v]) > 1:
                spots[round(float(u), 5)] = P[v] - np.array([np.interp(u, t, X[:, c]) for c in range(3)])
        if spots:
            u = np.array(sorted(spots))
            d = np.array([spots[x] for x in u])
            if len(u) == 1:
                shift = d * np.exp(-((np.abs(t - u[0]) * edit.measure(X)[-1] / 150.0) ** 2))[:, None]
            else:
                shift = PchipInterpolator(u, d)(np.clip(t, u[0], u[-1]))
            C[name] = X + shift
    far, twin = cKDTree(P0).query(P0 * TWIN)
    both = set(known)
    for v in range(n):
        if side[v] < 0 and far[v] < 0.5 and int(twin[v]) in known:
            P[v] = P[twin[v]] * TWIN
            both.add(v)
    P = spread_out(quads, n, P0, P, both)
    for g, f in made.made.items():
        ids = np.array(sorted({int(v) for v, gs in made.of.items() if g in gs}), int)
        rim = np.array([v for v in ids if v in known], int)
        mine = np.array([v for v in ids if v not in known], int)
        if not len(mine):
            continue
        mid = np.array([v in middle for v in mine], bool)
        Q = onto(f, P[mine], mid)
        if len(rim):
            rest = P[rim] - onto(f, P[rim], np.array([v in middle for v in rim], bool))
            d, i = cKDTree(P[rim]).query(Q, k=min(6, len(rim)))
            d, i = d.reshape(len(Q), -1), i.reshape(len(Q), -1)
            w = 1 / np.maximum(d, 1.0) ** 2
            Q += (rest[i] * (w / w.sum(1, keepdims=True))[..., None]).sum(1) * np.exp(-((d[:, 0] / 90.0) ** 2))[:, None]
            Q[mid, 1] = 0
        P[mine] = Q
        for v, q in zip(mine, Q):
            if far[v] < 0.5:
                P[twin[v]] = q * TWIN
    return P, went
