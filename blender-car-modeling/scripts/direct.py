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
import turn_profile
from together import balanced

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
        d[free] = balanced(B[free][:, free]).solve(-np.asarray(B[free][:, k] @ d[k]))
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


def crosses(X):
    """Does the line end in the middle of the car, at its start, at its end? One that runs along the middle does not"""
    return (False, False) if np.abs(X[:, 1]).max() < 1 else tuple(bool(abs(X[e, 1]) < 1e-6) for e in (0, -1))


def doubled(t, d, long, ends):
    """A line that ends in the middle of the car goes on there as its own mirror image, and what moves it has to know that, or roof, glass and grille come to a point there.
    ends: does it end there at its start, at its end -> places and shifts with the other half, and how many came in front"""
    n, flip = 0, np.array([1.0, -1.0, 1.0]) if np.ndim(d) == 2 else 1.0
    if ends[0] and t[0] < 1e-6:
        n = len(t) - 1
        t, d = np.r_[-t[:0:-1], t], np.concatenate([d[:0:-1] * flip, d])
    if ends[1] and t[-1] > long - 1e-6:
        t, d = np.r_[t, 2 * long - t[-2::-1]], np.concatenate([d, d[-2::-1] * flip])
    return t, d, n


def even_shift(s, d, w, bends=(), wide=22.0):
    """The calmest shift along a line that agrees with what is wanted point by point. It may turn a corner only at bends"""
    n = len(s)
    if n < 4 or not w.any():
        return np.zeros_like(d)
    h = np.maximum(np.diff(s), 0.05)  # two points in one place would bend a line without end
    a, b = h[:-1], h[1:]
    D = diags([2 / a / (a + b), -2 / a / b, 2 / b / (a + b)], [0, 1, 2], shape=(n - 2, n))
    free = np.ones(n - 2)
    for x in bends:
        free[np.argmin(np.abs(s[1:-1] - x))] = 1e-4
    step = np.median(h)
    M = diags(w.astype(float) + 1e-6) + wide**4 * D.T @ diags(free * ((a + b) / 2 / step)) @ D
    return balanced(M).solve(d * w[:, None])


class Blend:
    """A line lies a mm or two off its calm sheet. The sheet meets it there and is itself again a hand's breadth further in, without a ripple for every net point"""

    def __init__(self, P, rest, edges, fade=90.0):
        u = np.linspace(0, 1, 7)[:, None]
        rows = [(P[a] * (1 - u) + P[b] * u, rest[a] * (1 - u) + rest[b] * u) for a, b in edges] or [(P[list(rest)], np.array(list(rest.values())))]
        self.at, self.off, self.fade = np.vstack([r[0] for r in rows]), np.vstack([r[1] for r in rows]), fade
        self.tree = cKDTree(self.at)

    def __call__(self, p):
        d, i = self.tree.query(p, k=min(90, len(self.at)))
        d, i = d.reshape(len(p), -1), i.reshape(len(p), -1)
        near = d[:, :1]
        w = np.exp(-((d**2 - near**2) / (2 * (22.0 + 0.6 * near) ** 2)))
        return (self.off[i] * (w / w.sum(1, keepdims=True))[..., None]).sum(1) * np.exp(-((near / self.fade) ** 2))


def calm_way(t, total, nodes, half_wave=120.0, ends=(False, False)):
    """A drawn line keeps the character it was drawn with. What the sheets move it by may bend it once in 120 mm, not more, so a short line stays as straight as it was"""
    if any(ends):
        long = float(t[-1])
        full, more, n = doubled(t, total, long, ends)
        nodes = [x for x in nodes if not (ends[0] and x < 1) and not (ends[1] and x > long - 1)]
        nodes = nodes + [-x for x in nodes if ends[0]]
        nodes = nodes + [2 * long - x for x in nodes if ends[1]]
        return calm_way(full, more, nodes, half_wave)[n : n + len(t)]
    nodes = sorted({float(t[0]), float(t[-1]), *nodes})
    nodes = [nodes[0], *[b for a, b in zip(nodes[:-1], nodes[1:]) if b - a > 2.0]]
    at = np.stack([np.interp(nodes, t, total[:, c]) for c in range(3)], 1)
    out = PchipInterpolator(nodes, at)(np.clip(t, nodes[0], nodes[-1])) if len(nodes) > 2 else at[0] + (at[-1] - at[0]) * (t / max(t[-1], 1e-9))[:, None]
    rest = total - out
    for a, b in zip(nodes[:-1], nodes[1:]):
        i = np.flatnonzero((t >= a) & (t <= b))
        k = int((b - a) / half_wave)
        if k < 1 or len(i) < 4:
            continue
        A = np.sin(np.pi * np.outer((t[i] - a) / (b - a), np.arange(1, k + 1)))
        out[i] += A @ np.linalg.solve(A.T @ A + 1e-6 * len(i) * np.eye(k), A.T @ rest[i])
    return out


def meeting(C, names, p, reach=25.0):
    """Where finished lines meet: an end of one that lies on the others. Two lines at ten degrees come close long before they meet, so going to and fro between them stops too early"""
    ends = [C[k][e] for k in names for e in (0, -1) if np.linalg.norm(C[k][e] - p) < reach]
    ends = [x for x in ends if all(edit.near(C[k], x)[1] < 0.7 for k in names)]
    return min(ends, key=lambda x: np.linalg.norm(x - p)).copy() if ends else None


def pinned(P0, rows, C, side, reach=1.0):
    """A helper line ends in a corner that belongs to drawn lines. It says nothing about where that corner lies, but it has to end there"""
    ids = np.array(sorted({v for r in rows.values() for v, _ in r}), int)
    if not len(ids):
        return set()
    tree, held = cKDTree(P0[ids]), set()
    for name in [n for n in rows if n.startswith(("F_", "C_"))]:
        for e, u in ((0, 0.0), (-1, 1.0)):
            d, i = tree.query(C[name][e])
            v = int(ids[i])
            if d < reach and v not in {x for x, _ in rows[name]}:
                rows[name].append((v, u))
                held.add((v, name))
    return held


def set_on_sheets(P0, quads, made, pairs, side, C, done, middle, slack=()):
    """The same for sheets.Sheets: lines went where the sheets meet, everything between lies on its own sheet. slack: lines that keep their drawn place but for so many mm"""
    n = len(P0)
    P = P0.copy()
    drawn = {name: X.copy() for name, X in C.items()}
    went_to = made.points()

    sure = {v: w for v, w in getattr(made, "W", {}).items() if v not in made.given}

    def lay(p, gs, mid, helper, *known):
        """Two sheets that hardly turn cross each other anywhere along a hand's breadth. A drawn line is that crossing; a helper line only has to lie on the metal, so it goes straight down to it.
        known: points of the net between which it lies. How well the photos know them says which way it may give, see sheets.meet"""
        if helper and len(gs) == 2:
            return (made.meet(p, [gs[0]], mid) + made.meet(p, [gs[1]], mid)) / 2
        W = [sure[v] for v in known if v in sure]
        return made.meet(p, gs, mid, W=np.repeat(np.mean(W, 0)[None], len(p), 0)) if W and not helper else made.meet(p, gs, mid)

    rows = defaultdict(list)
    for v, name, u in pairs:
        if side[v] > 0:
            rows[name].append((v, u))
    held = pinned(P0, rows, C, side)
    went, share = {}, {}
    for name, r in rows.items():
        if name in done:
            continue
        helper = name.startswith(("F_", "C_"))
        moved = [(u, (lay(P0[v][None], list(made.of[v]), np.array([v in middle]), True)[0] if helper and len(made.of.get(v, ())) == 2 else went_to[v]) - P0[v]) for v, u in r if v in went_to]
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
        ends = crosses(X)
        Y = X + (PchipInterpolator(*doubled(u, d, 1.0, ends)[:2])(np.clip(t, u[0], u[-1])) if len(u) > 1 else d[:1])
        # and now to where its sheets are, as one calm shift of the whole line
        order = sorted(r, key=lambda x: x[1])
        want, trust = np.zeros_like(Y), np.zeros(len(Y))
        for (a, ua), (b, ub) in zip(order[:-1], order[1:]):
            gs = made.beside.get(tuple(sorted((a, b))))
            if not gs or len(gs) > 2 or (name not in slack and (a in made.given or b in made.given)):
                continue
            i = np.flatnonzero((t >= ua - 1e-9) & (t <= ub + 1e-9))
            if len(i):
                Z = lay(Y[i], list(gs), np.abs(X[i, 1]) < 1e-6, helper, a, b)
                far_ = np.linalg.norm(Z - Y[i], axis=1)
                want[i], trust[i] = Z - Y[i], far_ < (60 if len(gs) == 1 else 25)
        long = edit.measure(X)[-1]
        s_, want, n_ = doubled(t * long, want, long, ends)
        bends = [b * long for b in bends]
        bends = [x for b in bends for x in (b, *([-b] if ends[0] else ()), *([2 * long - b] if ends[1] else ()))]
        Y += even_shift(s_, want, doubled(t * long, trust, long, ends)[1], bends)[n_ : n_ + len(t)]
        Y[np.abs(X[:, 1]) < 1e-6, 1] = 0
        if name in slack:
            D = Y - X
            far_ = np.linalg.norm(D, axis=1)
            Y = X + D * (slack[name] * np.tanh(far_ / slack[name]) / np.maximum(far_, 1e-9))[:, None]
        went[name] = float(np.linalg.norm(Y - X, axis=1).max())
        C[name] = Y
    at = defaultdict(list)
    for name, r in rows.items():
        for v, _ in r:
            if (v, name) not in held:
                at[v].append(name)
    both_ = lambda v, name: len(at[v]) > 1 or (v, name) in held
    known = set()
    for v, names in at.items():
        fixed = [k for k in names if k in done] or [k for k in names if k in slack]
        p = went_to.get(v, P0[v])
        if fixed or len(names) == 1 or v not in went_to:  # where lines meet the sheets have said where, and the lines come there
            meet = meeting(C, fixed, p) if len(fixed) > 1 else None
            for _ in range(12 if meet is None else 0):
                p = np.mean([edit.near(C[k], p)[0] for k in (fixed or names)], 0)
            p = p if meet is None else meet
        if v in middle:
            p[1] = 0
        gs = made.of.get(v, ())
        if (not fixed or v in getattr(made, "inside", ())) and v not in made.given and 0 < len(gs) < 3:  # a point between two others that lie on the sheet has to lie on it too, or the sheet gets a bump there
            q = lay(p[None], list(gs), np.array([v in middle]), all(n.startswith(("F_", "C_")) for n in names), v)[0]
            if np.linalg.norm(q - p) < (4 if fixed else 12):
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
            if both_(v, name):
                spots[round(float(u), 5)] = P[v] - np.array([np.interp(u, t, X[:, c]) for c in range(3)])
        if spots:
            u = np.array(sorted(spots))
            d = np.array([spots[x] for x in u])
            if len(u) == 1:
                shift = d * np.exp(-((np.abs(t - u[0]) * edit.measure(X)[-1] / 150.0) ** 2))[:, None]
            else:
                shift = PchipInterpolator(*doubled(u, d, 1.0, crosses(X))[:2])(np.clip(t, u[0], u[-1]))
            C[name] = X + shift
    # Those shifts took the lines along, so their points between go after them. An edge of the sheet stays on its line, because the part beside it is laid to the same line.
    # Inside a sheet the metal says how deep a line lies, and the line follows its points.
    count = defaultdict(int)
    for q in quads.tolist():
        for i in range(4):
            count[tuple(sorted((q[i], q[(i + 1) % 4])))] += 1
    rim = {v for e, k in count.items() if k == 1 for v in e}
    for name, r in sorted(rows.items(), key=lambda x: x[0].startswith(("F_", "C_"))):  # helper lines end on drawn ones, so those stand first
        if name in done:
            continue
        X = C[name]
        if len(X) == len(drawn[name]):
            along_ = edit.measure(drawn[name])
            X = drawn[name] + calm_way(along_, X - drawn[name], [u * along_[-1] for v, u in r if both_(v, name)], ends=crosses(drawn[name]))
            X[np.abs(drawn[name][:, 1]) < 1e-6, 1] = 0
        t = share.get(name)
        if t is None:
            t = edit.measure(X)
            t = t / t[-1]
        spots = {}
        for v, u in r:
            here = np.array([np.interp(u, t, X[:, c]) for c in range(3)])
            if not both_(v, name):
                p = edit.near(X, P[v])[0]
                p = p if np.linalg.norm(p - here) > 40 else here
                gs = made.of.get(v, ())
                if v not in rim and v not in made.given and 0 < len(gs) < 3:
                    q = lay(p[None], list(gs), np.array([v in middle]), name.startswith(("F_", "C_")), v)[0]
                    p = q if np.linalg.norm(q - p) < (12 if len(gs) == 1 else 3) else p  # where two sheets hardly turn, their crossing wanders. There the line has the say
                if v in middle:
                    p[1] = 0
                P[v] = p
            spots[round(float(u), 5)] = P[v] - here
        u = np.array(sorted(spots))
        d = np.array([spots[x] for x in u])
        if len(u) > 1 and np.linalg.norm(d, axis=1).max() > 0.02:
            C[name] = X + PchipInterpolator(*doubled(u, d, 1.0, crosses(X))[:2])(np.clip(t, u[0], u[-1]))
    far, twin = cKDTree(P0).query(P0 * TWIN)
    both = set(known)
    for v in range(n):
        if side[v] < 0 and far[v] < 0.5 and int(twin[v]) in known:
            P[v] = P[twin[v]] * TWIN
            both.add(v)
    P = spread_out(quads, n, P0, P, both)
    made.blend = {}
    for g, f in made.made.items():
        ids = np.array(sorted({int(v) for v, gs in made.of.items() if g in gs}), int)
        rim = np.array([v for v in ids if v in known], int)
        mine = np.array([v for v in ids if v not in known], int)
        if not len(mine):
            continue
        mid = np.array([v in middle for v in mine], bool)
        Q = onto(f, P[mine], mid)
        if len(rim):
            rest = dict(zip(rim.tolist(), P[rim] - onto(f, P[rim], np.array([v in middle for v in rim], bool))))
            E = {tuple(sorted((int(q[i]), int(q[(i + 1) % 4])))) for q in quads[(made.belongs == g) & (P[quads][:, :, 1].mean(1) > -1e-6)] for i in range(4)}
            made.blend[g] = Blend(P, rest, [e for e in E if e[0] in rest and e[1] in rest])
            Q += made.blend[g](Q)
            Q[mid, 1] = 0
        P[mine] = Q
        for v, q in zip(mine, Q):
            if far[v] < 0.5:
                P[twin[v]] = q * TWIN
    return P, went



class Turned:
    """The turn a line was given. A calm sheet turns at its lines as much as two big sheets happen to; a car's line is drawn harder than that.
    Both sheets bend towards their own line: the line stays where it is, the metal beside it falls away (a ridge, +) or rises (a valley, -) by a few mm"""

    def __init__(self, P, quads, pairs, side, folds, made, middle, reach=130.0, own=None):
        still = set((getattr(made, "spec", None) or {}).get("bowls") or ())  # these bend one way only, see below
        own = np.array([str(o).split("~")[0].split(".")[0] for o in own]) if own is not None else None
        self.reach, self.fields, self.report = reach, [], {}
        rows, where = defaultdict(list), defaultdict(set)
        for v, n, u in pairs:
            where[v].add(n)
            if side[v] > 0:
                rows[n].append((float(u), int(v)))
        self.where, self.side, self.middle, self.quads = where, side, middle, quads
        rule = {n: turn_profile.match(folds, n) for n in rows}
        asked = [n for n, f in sorted(rule.items()) if turn_profile.degrees(f, n) is not None]
        if not asked:
            return
        faces = defaultdict(list)
        for f, q in enumerate(quads.tolist()):
            for i in range(4):
                faces[tuple(sorted((q[i], q[(i + 1) % 4])))].append(f)
        hard = {n for n, f in rule.items() if f is not None}
        wall = {e for e in faces if len(faces[e]) == 1 or (where.get(e[0], set()) & where.get(e[1], set()) & hard)}
        centre = P[quads].mean(1)
        N = self.across(P)
        self.far, self.twin = cKDTree(P).query(P * TWIN)
        d, self.other = cKDTree(centre).query(centre * TWIN)
        self.other = np.where(d < 1.0, self.other, -1)
        held = np.array([v for v in where if side[v] > 0], int)
        for n in asked:
            seq = [v for _, v in sorted(rows[n])]
            E = [(a, b) for a, b in zip(seq[:-1], seq[1:]) if len(faces.get(tuple(sorted((a, b))), ())) == 2]
            if not E:
                continue
            X = P[seq]
            s = edit.measure(X)
            at = {v: s[i] / s[-1] for i, v in enumerate(seq)}
            L = law.even(X, 400)
            tree = cKDTree(L)
            def beside(front):  # the squares on one side or on both, as far as no other hard line stops them
                mask = np.zeros(len(quads), bool)
                while front:
                    f = front.pop()
                    if mask[f] or tree.query(centre[f])[0] > reach + 40:
                        continue
                    mask[f] = True
                    q = quads[f].tolist()
                    for i in range(4):
                        e = tuple(sorted((q[i], q[(i + 1) % 4])))
                        if e not in wall:
                            front += [g for g in faces[e] if not mask[g]]
                return mask

            mask = beside([f for e in E for f in faces[tuple(sorted(e))]])
            got = []
            for a, b in E:
                f, g = faces[tuple(sorted((a, b)))]
                gs, m = made.beside.get(tuple(sorted((a, b))), ()), (P[a] + P[b]) / 2
                bend = 0.0
                if len(gs) == 2:
                    two = [made.made[made.belongs[k]].slope(m[None])[0] for k in (f, g)]
                    two = [w / (np.linalg.norm(w) + 1e-9) * np.sign(w @ N[k]) for w, k in zip(two, (f, g))]
                    bend = np.degrees(np.arccos(np.clip(two[0] @ two[1], -1, 1))) * np.sign((centre[g] - centre[f]) @ (two[1] - two[0]))
                got.append(((at[a] + at[b]) / 2, bend))
            got = np.array(got)
            t, fold = np.linspace(0, 1, 400), rule[n]
            ask = turn_profile.degrees(turn_profile.automatic(fold, P, quads, E), n)
            goal = np.interp(t, np.linspace(0, 1, len(ask)), ask) if len(ask) > 1 else np.full(400, ask[0])
            fade = np.atleast_1d(fold.get("fade_mm", 0)).astype(float)
            for f, m in zip(fade if len(fade) == 2 else np.repeat(fade, 2), (t * s[-1], (1 - t) * s[-1])):
                if f > 0 and len(ask) == 1:
                    k = np.clip(m / f, 0, 1)
                    goal = goal * k * k * (3 - 2 * k)
            more = np.clip(goal - np.interp(t, got[:, 0], got[:, 1]), -30, 30)
            w = np.exp(-(((np.arange(-60, 61)) / 400 * s[-1] / 45.0) ** 2))
            more = np.convolve(np.pad(more, 60, "edge"), w / w.sum(), "valid")
            part = 1.0 - np.array([getattr(made, "small", {}).get(g, 0.0) for g in made.belongs])  # a small face stays one calm piece of sheet. The large one beside it bends
            calm = part.copy()
            if own is not None and still and more.max() > 0:
                # A sheet that bends one way does not fall away from a ridge below or beside it, for then it would have to come up again to reach it: a dent all along, and no line around it is wrong.
                # The narrow face on the other side turns, and what is still missing it gives in the last ironing, see finish.beside_lines
                firm = {f for a, b in E for f in faces[tuple(sorted((a, b)))] if own[f] in still and (centre[f] - (P[a] + P[b]) / 2)[2] > -0.5 * np.linalg.norm(centre[f] - (P[a] + P[b]) / 2)}
                part[beside(sorted(firm))] = 0.0
            rest = np.array([v for v in held if n not in where[v]], int)
            self.fields.append(dict(part=part, calm=calm, mask=mask, tree=tree, more=np.radians(more) / 2, L=L, rest=cKDTree(P[rest]) if len(rest) else None))
            self.report[n] = dict(sheets_deg=round(float(np.median(got[:, 1])), 1), asked_deg=np.round(ask, 1).tolist())

    def across(self, P):
        N = np.cross(P[self.quads[:, 2]] - P[self.quads[:, 0]], P[self.quads[:, 3]] - P[self.quads[:, 1]])
        return N / (np.linalg.norm(N, axis=1)[:, None] + 1e-9)

    def depth(self, p, face):
        """How far below its calm sheet the metal lies at points p of the working half, which belong to these squares"""
        by = np.zeros(len(p))
        for f in self.fields:
            k = np.flatnonzero(f["mask"][face])
            if not len(k):
                continue
            d, i = f["tree"].query(p[k])
            x = np.clip(d / self.reach, 0, 1)
            shape = d * (1 - x) ** 2 * (1 + 2 * x)
            if f["rest"] is not None:
                shape *= np.clip(f["rest"].query(p[k])[0] / 60.0, 0, 1)
            tip = (i == 0) | (i == len(f["L"]) - 1)
            along = f["L"][np.where(i == 0, 1, -2)] - f["L"][np.where(i == 0, 0, -1)]
            along /= np.linalg.norm(along, axis=1)[:, None] + 1e-9
            past = np.where(tip, np.maximum(-((p[k] - f["L"][i]) * along).sum(1), 0), 0)
            by[k] += f["more"][i] * np.where(f["more"][i] > 0, f["part"][face[k]], f["calm"][face[k]]) * shape * np.exp(-((past / 50.0) ** 2))
        return by

    def corners(self, P):
        if not self.fields:
            return P
        P = P.copy()
        N, V, own = self.across(P), np.zeros_like(P), np.zeros(len(P), int)
        for k in range(4):
            np.add.at(V, self.quads[:, k], N)
        V /= np.linalg.norm(V, axis=1)[:, None] + 1e-9
        for f in self.fields:  # a point belongs to a square the field knows, if it has one
            own[self.quads[f["mask"]].ravel()] = np.repeat(np.flatnonzero(f["mask"]), 4)
        free = np.array([v for v in range(len(P)) if v not in self.where and self.side[v] > 0], int)
        P[free] -= V[free] * self.depth(P[free], own[free])[:, None]
        for v in free:
            if v in self.middle:
                P[v, 1] = 0
            if self.far[v] < 0.5:
                P[self.twin[v]] = P[v] * TWIN
        return P

    def onto(self, sheet, P0):
        """The same for the fine points between the corners"""
        if not self.fields:
            return sheet
        N0 = self.across(P0)

        def laid(X, parent):
            T, N = sheet(X, parent)
            left = X[:, 1] < 0
            face = np.where(left, self.other[parent], parent)
            by = self.depth(np.where(left[:, None], X * TWIN, X), np.maximum(face, 0)) * (face >= 0)
            sign = np.sign((N * N0[parent]).sum(1))
            return T - N * (sign * by)[:, None], N

        return laid
