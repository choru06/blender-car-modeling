"""From the cage to the finished metal, without Blender: subdivide, roll every character line, open every shut line, fold the lips in.

A bevel or a gap that is cut into a finished mesh has to guess: which way does this short edge run, where do three strips meet, whose tooth is this? Here
nothing is cut. The rows of the net slide to where the metal needs them, the way a modeller slides an edge loop, and every lip is laid at its distance from
the drawn line itself. Both sides of a gap measure from the same line, so a gap has one width by construction and a lip cannot have teeth."""

from collections import defaultdict
from fnmatch import fnmatchcase

import fairing
import iron
import numpy as np
from iron import lean, unit
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

GLASS = ("glass", "privacy")
NEAR = 0.5  # mm from the drawn line, where a part keeps its edge there and the other one gives way
LIP = 1.2  # mm, radius a panel edge rolls in with, where nothing says what kind of edge it is
HEM = 1.5  # mm of wall below the roll of a hem: the skin folded around the inner panel. Behind it the metal goes back
TUCK = 2.0  # mm it goes back there
ROUND = 3.0  # mm, radius of a panel corner seen from outside
WAVY = 4.0  # degrees the light may leave its steady bend. What the eye calls wobbly begins here
RING = 0.5  # degrees. A closed ring in the reflection that is deeper than this is seen as a blotch
LINE = 5.0  # how stiff a character line is when its sheet pushes it, a gap is 40. At 1 the lines came out of the ironing with waves of 60 mm that nobody had drawn
BLOTCH = 1.5  # and deeper than this no body goes out
NICK = 12.0  # mm. No body goes out with a place wider than this where the net folds over itself or kinks
WAY = np.pi / 2 * np.arange(1, 5) / 4  # the roll of a lip in four steps
MIRROR = np.array([1.0, -1.0, 1.0])
ease = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))


class Net:
    """The cage and its finer copies. Every fine point knows its place in its own quad of the cage"""

    def __init__(self, quads, V, sharp):
        self.cage = self.q = np.asarray(quads, int)
        self.X, self.sharp, self.level = np.asarray(V, float), dict(sharp), 0
        self.st = np.tile(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float), (len(self.q), 1, 1))

    def finer(self):
        M, self.q, self.sharp, *_e = fairing.subdivide(self.q, len(self.X), self.sharp)
        self.X, self.level = M @ self.X, self.level + 1
        c, e = self.st, (self.st + np.roll(self.st, -1, 1)) / 2
        f = np.broadcast_to(self.st.mean(1, keepdims=True), self.st.shape)
        self.st = np.stack([c, e, f, np.roll(e, 1, 1)], 2).reshape(-1, 4, 2)
        k = 2**self.level
        self.g = np.zeros((len(self.cage), k + 1, k + 1), int)  # [quad][row][column], corner 0 to 1 along a row and 0 to 3 along a column
        ij = np.rint(self.st * k).astype(int)
        self.g[np.repeat(np.arange(len(self.cage)), 4 * 4**self.level), ij[..., 1].ravel(), ij[..., 0].ravel()] = self.q.ravel()
        return self


def grids(quads, n, sharp, V, level):
    """-> fine points, and for every quad of the cage its own grid of them"""
    net = Net(quads, V, sharp)
    for _ in range(level):
        net.finer()
    return net.X, net.g


def row(g, f, side, r):
    """Row r of the grid counted from that side of the quad inwards, in the direction the quad runs"""
    n = g.shape[1] - 1
    f, side = np.asarray(f, int), np.asarray(side, int)
    out = np.empty((len(f), n + 1), int)
    for s in range(4):
        i = side == s
        a = f[i]
        out[i] = g[a, r, :] if s == 0 else g[a, :, n - r] if s == 1 else g[a, n - r, ::-1] if s == 2 else g[a, ::-1, r]
    return out


def small(g):
    """The fine quads"""
    return np.stack([g[:, :-1, :-1], g[:, :-1, 1:], g[:, 1:, 1:], g[:, 1:, :-1]], -1).reshape(-1, 4)


def on_lines(X, g, quads, edges):
    """All fine points that lie on one of these edges of the cage, and the way each edge runs there"""
    f, k = np.nonzero([[tuple(sorted((q[i], q[(i + 1) % 4]))) in edges for i in range(4)] for q in quads.tolist()])
    ids = row(g, f, k, 0)
    return [(ids.ravel(), unit(np.gradient(X[ids], axis=1)).reshape(-1, 3))]


def chains(edges):
    """Edges -> runs through points where exactly two meet, each a list of (edge, forward)"""
    at = defaultdict(list)
    for i, (a, b) in enumerate(edges):
        at[a].append(i), at[b].append(i)
    left, runs = set(range(len(edges))), []

    def walk(v, i):
        out = []
        while i in left:
            left.discard(i)
            a, b = edges[i]
            out.append((i, a == v))
            v = b if a == v else a
            if len(at[v]) != 2:
                break
            i = at[v][0] if at[v][1] == i else at[v][1]
        return out

    for v in [v for v, two in at.items() if len(two) != 2]:
        for i in list(at[v]):
            if i in left:
                runs.append(walk(v, i))
    while left:
        i = min(left)
        runs.append(walk(edges[i][0], i))
    return runs


def evened(x, s, width, weight=None):
    """Running mean over that many mm along a run"""
    w = np.exp(-(((s[:, None] - s[None]) / width) ** 2)) * (1 if weight is None else np.asarray(weight)[None])
    return (w @ x) / np.maximum(w.sum(1), 1e-9)


def roll(X, g, quads, edges, radius, share, stops=(), marked=()):
    """Character lines. Beside each the first two rows of the net come close, one on the roll and one where it ends, and the metal between them bends on an arc.

    radius in mm and share (1 full, 0 gone) are per edge. Where a line fades its radius opens until the edge has melted into the sheet, as on a real panel"""
    n = g.shape[1] - 1
    beside = defaultdict(list)
    for f, q in enumerate(quads.tolist()):
        for k in range(4):
            beside[tuple(sorted((q[k], q[(k + 1) % 4])))].append((f, k, q[k]))
    edges = [tuple(sorted(map(int, e))) for e in edges]
    drawn_ = np.unique(np.concatenate([ids for ids, _ in marked])) if len(marked) else np.zeros(0, int)
    held, runs, meets = [], [], np.bincount(np.array(edges, int).ravel(), minlength=1) if len(edges) else []
    for run in chains(edges):
        ids, sides, r, w = [], ([], []), [], []
        for i, forward in run:
            two = beside.get(edges[i], [])
            if len(two) != 2:
                ids = None
                break
            start = edges[i][0] if forward else edges[i][1]
            two = sorted(two, key=lambda t: t[2] != start)  # first the quad that runs with us, it lies on our left
            for j, (f, k, _) in enumerate(two):
                rows_ = np.stack([row(g, [f], [k], x)[0] for x in range(n + 1)])
                sides[j].append(rows_ if j == 0 else rows_[:, ::-1])
            r.append(radius[i]), w.append(share[i])
        if ids is None:
            continue
        join = lambda many: np.concatenate([many[0], *[m[:, 1:] for m in many[1:]]], 1)
        A, B = join(sides[0]), join(sides[1])
        line = A[0]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X[line], axis=0), axis=1))]
        k = np.linspace(0, len(r), len(line))
        mids = np.arange(len(r)) + 0.5
        r, w = np.interp(k, mids, r), np.interp(k, mids, w)
        runs.append(dict(edges=run, line=line, A=A, B=B, s=s, r=r, w=w))
    for R in runs:
        line, s = R["line"], R["s"]
        t = unit(np.gradient(X[line], axis=0))
        out, far = [], []
        for M in (R["A"], R["B"]):
            d1, d2 = X[M[1]] - X[line], X[M[2]] - X[line]
            d1, d2 = (d - (d * t).sum(1)[:, None] * t for d in (d1, d2))
            way = 2 * d1 - d2 / 2  # the way the sheet leaves the line. Where a row runs off almost along the crease it says little of that, and its neighbours say it
            sure = np.linalg.norm(way, axis=1) / np.maximum(np.linalg.norm(X[M[1]] - X[line], axis=1) + np.linalg.norm(X[M[2]] - X[line], axis=1) / 2, 1e-9)
            out.append(unit(np.stack([evened(c, s, 10.0, np.clip(sure, 0, 1) ** 2 + 1e-6) for c in unit(way).T], 1)))
            far.append(Line(X[M[-1]]).near(X[line])[1])
        a = np.arccos(np.clip(-(out[0] * out[1]).sum(1), -1, 1))
        up = -unit(out[0] + out[1])  # out of the edge, whether it stands up or runs in
        a = np.minimum(a, np.radians(120))
        slow = np.array([np.median(a[np.abs(s - x) < 45]) for x in s])  # the last squares before another line may be askew. The line itself does not turn sharper there
        a = evened(np.minimum(a, 1.25 * slow + np.radians(2)), s, 12.0)
        open_ = R["r"] / np.clip(R["w"], 0.12, 1)
        d = open_ * np.tan(a / 2)
        room = 0.42 * evened(np.minimum(*far), s, 25.0)
        d = evened(np.minimum(d, room), s, 25.0)
        # At an end where nothing else begins the rows open again before the line is gone, or the squares beyond it would be torn askew
        whole = np.ones(len(s))
        for end, far_ in ((0, s), (-1, s[-1] - s)):
            i, forward = R["edges"][end]
            v = edges[i][0 if forward == (end == 0) else 1]
            if meets[v] == 1 and v not in stops and X[line[end], 1] > -1:  # beyond the middle of the car it goes on, though the half that is worked on ends there
                whole = np.minimum(whole, ease(far_ / min(60.0, 0.5 * s[-1])))
        whole = np.minimum(whole, ease(R["w"] / 0.35))  # no edge, no rows beside it. Where it has faded before it comes to a gap, they would only lie in a heap there
        room = np.minimum(room, 0.42 * np.minimum(*far))  # in the tip between two lines there is room for less and less
        R.update(d=np.minimum(d, room), up=up, a=a, whole=whole)
        for side_, M in enumerate((R["A"], R["B"])):
            # Two rows of points that keep one distance from the line and lie square to it, each beside its own point of the line, like the holding loops of a modeller. Rows that ran off askew, half along the crease,
            # stretched long crooked squares over the narrow bend, and in a corner every one of them caught the light. Only where the row is itself a drawn line does it leave the way that line goes
            C = X[M[:3]]
            on = np.isin(M[1], drawn_) | np.isin(M[2], drawn_)
            keep = np.exp(-np.abs(s[:, None] - s[on][None]).min(1) / 12.0) if on.any() else np.zeros(len(s))
            way = out[side_]
            for k, much in ((1, 0.5), (2, 1.0)):
                v = C[k] - C[0]
                own = np.linalg.norm(v - (v * t).sum(1)[:, None] * t, axis=1)
                far_ = np.minimum(own, much * np.maximum(R["d"], 0.6))
                there = way * far_[:, None]
                as_it_is = v * (far_ / np.maximum(own, 1e-6))[:, None]
                move = (there + keep[:, None] * (as_it_is - there) - v) * R["whole"][:, None]
                held += [(M[k][~on], move[~on], None), (M[k][on], move[on], t[on])]
        held.append((line, np.zeros((len(line), 3)), t))
    if not runs:
        return X, runs
    for ids, t in marked:  # points on any drawn line stay on it and may slide along
        held.append((ids, np.zeros((len(ids), 3)), t))
    return X + follow(X, small(g), held, 18.0), runs


def arcs(X, runs):
    """The bend itself. Points within the roll sink on to its arc, those on the line the most. How far a point lies from the line is told from the nearest place of it: in a bend
    a row that runs askew comes nearer to the line again than where it left it, and told from there every row sank by an amount of its own"""
    top, weight = np.zeros_like(X), np.zeros(len(X))
    for R in runs:
        line, m = R["line"], np.tan(R["a"] / 2)
        ids = np.unique(np.concatenate([M[1:].ravel() for M in (R["A"], R["B"])]))
        ids = np.r_[line, np.setdiff1d(ids, line)]
        at, x = Line(X[line]).near(X[ids])
        at[: len(line)], x[: len(line)] = R["s"], 0.0
        d, m = np.interp(at, R["s"], R["d"]), np.interp(at, R["s"], m)
        up = unit(np.stack([np.interp(at, R["s"], c) for c in R["up"].T], 1))
        h = np.where(x < d, m * (d - np.minimum(x, d)) ** 2 / (2 * np.maximum(d, 1e-6)), 0)
        k = h > 1e-5
        top[ids[k]] -= up[k] * h[k, None] ** 3
        weight[ids[k]] += h[k] ** 2
    return X + top / np.maximum(weight, 1e-12)[:, None]


def with_room(X, g, quads, runs, much=1.3, most=0.46):
    """The same metal for a net without rolls: its character lines are plain edges, and the roll is a feature that is laid on last, see fillets. The rows beside a line make room for that. The first one stands
    clear of where the roll will end and the others share what is left, all along the sheet"""
    X = X.copy()
    for R in runs:
        for M in (R["A"], R["B"]):
            P = X[M]
            s = np.concatenate([np.zeros((1, M.shape[1])), np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=2), axis=0)])
            first, far = s[1], s[-1]
            clear = np.minimum(much * R["d"], most * far)
            go = clear + (far - clear) * (s - first) / np.maximum(far - first, 1e-6)
            go = np.where((clear > first)[None] & (np.arange(len(s)) > 0)[:, None], go, s)
            for j in np.flatnonzero(clear > first):
                X[M[1:-1, j]] = np.stack([np.interp(go[1:-1, j], s[:, j], P[:, j, c]) for c in range(3)], 1)
    return X


def fillets(quads, first, root, ring, runs, lines):
    """Which edges of the finished net are character lines, and how far the roll of each reaches for every mm of its radius. Beyond the rim of a panel the edge runs on down its lip.
    lines: for every run the line each of its edges lies on and the radius that line has -> edges, line of each, reach at both ends, names, radii"""
    names = sorted({n for run in lines for n, _ in run})
    radius = {n: float(np.median([r for run in lines for m, r in run if m == n])) for n in names}
    reach, pairs = {}, {}
    for R, run in zip(runs, lines):
        n = (len(R["line"]) - 1) // len(run)
        for j, (name, _) in enumerate(run):
            for p in range(n * j, n * j + n):
                a, b = int(R["line"][p]), int(R["line"][p + 1])
                pairs[min(a, b), max(a, b)] = names.index(name)
                for q in (p, p + 1):
                    reach[int(R["line"][q]), names.index(name)] = float(R["d"][q]) / radius[name]
    E = np.unique(np.sort(np.concatenate([quads[:, [k, (k + 1) % 4]] for k in range(4)]), axis=1), axis=0)
    on = np.zeros(int(first.max()) + 1, bool)
    on[[v for e in pairs for v in e]] = True
    E = E[on[first[E]].all(1)]
    a, b = E.T
    flat = (ring[a] == 0) & (ring[b] == 0)
    who = np.array([pairs.get((min(u, v), max(u, v)), -1) for u, v in first[E].tolist()], int) if len(E) else np.zeros(0, int)
    line = np.where(flat, who, -1)
    of = {}
    for (u, v), k in zip(root[E[line >= 0]].tolist(), line[line >= 0].tolist()):
        of[u] = of[v] = k
    down = (root[a] == root[b]) & (ring[a] != ring[b])
    line[down] = [of.get(u, -1) for u in root[a[down]].tolist()]
    E, line = E[line >= 0], line[line >= 0]
    return dict(edge=E, line=line, reach=np.array([[reach.get((v, k), 0.0) for v in e] for e, k in zip(first[E].tolist(), line.tolist())]).reshape(-1, 2), names=names, radius=[radius[n] for n in names])


def ways(P, quads, kind, N, edge):
    """The way out at every corner of every square. At a plain edge the metal has two, one for each side of it"""
    out = N[quads].astype(float)
    if not len(edge):
        return out
    n = len(P)
    code = lambda e: np.minimum(e[..., 0], e[..., 1]).astype(np.int64) * n + np.maximum(e[..., 0], e[..., 1])
    at = np.zeros(n, bool)
    at[np.unique(edge)] = True
    fs = np.flatnonzero(at[quads].any(1))
    q, m = quads[fs], len(fs)
    side = np.stack([q, np.roll(q, -1, 1)], 2)
    key = code(side)
    o = np.argsort(key.ravel(), kind="stable")
    k = key.ravel()[o]
    same = np.flatnonzero((k[1:] == k[:-1]) & ~np.isin(k[1:], code(np.asarray(edge))))
    A, B = o[same], o[same + 1]  # a side is corner i to corner i + 1 of its square
    nxt = lambda c: c - c % 4 + (c + 1) % 4
    v = q.ravel()
    A2, B2 = nxt(A), nxt(B)
    swap = v[A] != v[B]
    links = np.concatenate([np.c_[A, np.where(swap, B2, B)], np.c_[A2, np.where(swap, B, B2)]])
    group = connected_components(coo_matrix((np.ones(len(links)), (links[:, 0], links[:, 1])), (4 * m, 4 * m)), False)[1]
    f = np.cross(P[q[:, 2]] - P[q[:, 0]], P[q[:, 3]] - P[q[:, 1]])
    total = np.zeros((2, group.max() + 1, 3))
    skin_ = np.repeat(np.asarray(kind)[fs] == 0, 4)
    for t, k_ in ((0, skin_), (1, ~skin_)):
        np.add.at(total[t], group[k_], np.repeat(f, 4, 0)[k_])
    has = np.linalg.norm(total[0], axis=1) > 0
    best = unit(np.where(has[:, None], total[0], total[1]))[group]
    use = at[v]
    out[fs] = np.where(use[:, None], best, out[fs].reshape(-1, 3)).reshape(m, 4, 3)
    return out


class Line:
    """A drawn line, asked for its nearest place and the way it runs there"""

    def __init__(self, P):
        P = np.asarray(P, float)
        P = P[np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-6]]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        self.curve = CubicSpline(s, P)
        self.s = np.linspace(0, s[-1], max(2, int(s[-1] / 0.5)))
        self.P = self.curve(self.s)
        self.tree = cKDTree(self.P)

    def near(self, x):
        d, i = self.tree.query(x)
        s = self.s[i]
        for _ in range(3):
            v, t = x - self.curve(s), self.curve(s, 1)
            s = np.clip(s + (v * t).sum(-1) / np.maximum((t * t).sum(-1), 1e-9), 0, self.s[-1])
        return s, np.linalg.norm(x - self.curve(s), axis=-1)

    def way(self, s, reach=2.0):
        a, b = np.clip(s - reach, 0, self.s[-1]), np.clip(s + reach, 0, self.s[-1])
        return unit(self.curve(b) - self.curve(a))


def opened(g, quads, n_fine, part):
    """Every part on its own: points on an opening edge exist once per side. -> grids with their own points, where each came from, and the open rim"""
    quads = np.asarray(quads, int)
    corner, owner, _ = fairing.cut_open(quads, quads.max() + 1, part)
    on = {v for e in part for v in e}
    G, k = g.copy(), g.shape[1] - 1
    come, new = [np.arange(n_fine)], n_fine
    sheet = {}
    spots = [(0, 0), (0, k), (k, k), (k, 0)]
    count = defaultdict(int)
    for q in quads.tolist():
        for i in range(4):
            count[tuple(sorted((q[i], q[(i + 1) % 4])))] += 1
    rim = []
    for f, q in enumerate(quads.tolist()):
        for i in range(4):
            e = tuple(sorted((q[i], q[(i + 1) % 4])))
            if e in part:
                rim.append((f, i))
                a = np.arange(1, k)
                ids = np.arange(new, new + k - 1)
                r, c = ((np.zeros(k - 1, int), a), (a, np.full(k - 1, k)), (np.full(k - 1, k), k - a), (k - a, np.zeros(k - 1, int)))[i]
                come.append(G[f, r, c].copy())
                G[f, r, c] = ids
                new += k - 1
            if q[i] in on:
                c = int(corner[f, i])
                if c not in sheet:
                    sheet[c] = new
                    come.append(np.array([g[(f, *spots[i])]]))
                    new += 1
                G[(f, *spots[i])] = sheet[c]
    return G, np.concatenate(come), rim


def lips(X, drop, N, G, quads, rim, spec, lines, told, down, rounds=()):
    """Where the edge of every panel runs: at half the gap plus its own roll from the drawn line, corners rounded. -> goal per rim point, way out of the panel"""
    ids = row(G, [f for f, _ in rim], [k for _, k in rim], 0)
    after = {int(r[0]): i for i, r in enumerate(ids)}
    left, loops = set(range(len(ids))), []
    before = {int(r[-1]): i for i, r in enumerate(ids)}
    while left:
        i = min(left)
        first = i
        while int(ids[i][0]) in before and before[int(ids[i][0])] in left and before[int(ids[i][0])] != first:
            i = before[int(ids[i][0])]
        loop = []
        while i in left:
            left.discard(i)
            loop.append(i)
            i = after.get(int(ids[i][-1]), -1)
        loops.append(loop)
    goal, out, wide, deep, centre, above = {}, {}, {}, {}, {}, {}
    n = ids.shape[1] - 1
    for loop in loops:
        closed = ids[loop[-1]][-1] == ids[loop[0]][0]
        # each edge on its drawn line: place, way and half the gap. An edge without a name lies on the line of its neighbours
        E, told_ = [], [spec[rim[i]]["lines"] for i in loop]
        for x, i in enumerate(loop):
            e = spec[rim[i]]
            P, best = X[ids[i]], None
            more = [n for y in (1, -1, 2, -2) if closed or 0 <= x + y < len(loop) for n in told_[(x + y) % len(loop)]] if not told_[x] else []
            for name in [*told_[x], *more]:
                s = lines[name].near(P)[0]
                v = P - lines[name].curve(s)
                h = (v * N[ids[i]]).sum(1)  # how far above or below the line the sheet lies here, as beside a pressed step
                d = np.linalg.norm(v - h[:, None] * N[ids[i]], axis=1).max()
                runs_along = abs(s[-1] - s[0]) > 0.5 * np.linalg.norm(P[-1] - P[0])
                if d < 5.0 and np.abs(h).max() < 45 and runs_along and (best is None or d < best[0]):
                    best = (d, name, s, h)
            if best:
                s, l_, h = best[2], lines[best[1]], best[3]
                q, t = l_.curve(s) + (h * ease((np.abs(h) - 0.8) / 1.5))[:, None] * N[ids[i]], l_.way(s)
                t *= np.sign((t * np.gradient(P, axis=0)).sum(1).sum() or 1)
            else:
                q, t = P, unit(np.gradient(P, axis=0))
            # Where two parts meet at an angle the gap is as wide as asked when one looks down into it, not along either sheet
            d = np.array([down[v] for v in ids[i].tolist()])
            open_ = np.maximum(np.abs((unit(np.cross(N[ids[i]], t)) * unit(np.cross(d, t))).sum(1)), 0.62)
            E.append(dict(q=q, t=t, D=e["mm"] / 2 / open_ + e.get("lip", LIP), mm=e["mm"], deep=e["deep"], ids=ids[i], line=best and best[1], high=best[3] if best else np.zeros(len(P)), low=best[3] * ease((np.abs(best[3]) - 0.8) / 1.5) if best else np.zeros(len(P))))
        turn = []
        m = len(E)
        for i in range(m if closed else m - 1):
            a, b = E[i], E[(i + 1) % m]
            v = N[a["ids"][-1]]
            flat = lambda t: unit(t - (t @ v) * v)
            ta, tb = flat(a["t"][-1]), flat(b["t"][0])
            turn.append(float(np.degrees(np.arctan2(np.cross(ta, tb) @ v, ta @ tb))))
        cuts = [i for i, t in enumerate(turn) if abs(t) > 14]
        order = list(range(m))
        if closed and cuts:
            order = order[cuts[-1] + 1 :] + order[: cuts[-1] + 1]
        runs, now = [], [order[0]]
        for a, b in zip(order[:-1], order[1:]):
            if a in cuts:
                runs.append(now)
                now = []
            now.append(b)
        runs.append(now)
        whole = closed and not cuts
        R = []
        for r in runs:
            j = lambda k: np.concatenate([E[r[0]][k], *[E[i][k][1:] for i in r[1:]]])
            q, t, D, v = j("q"), j("t"), j("D"), j("ids")
            for a, b in zip(range(len(r) - 1), r[1:]):  # where one line hands over to the next both say where the point lies
                x = (a + 1) * n
                q[x], t[x] = (E[r[a]]["q"][-1] + E[b]["q"][0]) / 2, unit(E[r[a]]["t"][-1] + E[b]["t"][0])
            step = np.linalg.norm(np.diff(q, axis=0), axis=1)
            s = np.r_[0, np.cumsum(np.maximum(step, max(1e-4, 0.05 * step.mean())))]
            D = evened(D, s, 10.0)
            nn = N[v]
            t = unit(np.stack([evened(t[:, c], s, 3.0) for c in range(3)], 1))
            o = unit(np.cross(nn, t))  # into the panel
            R.append(dict(q=q, t=t, D=D, high=j("high"), low=j("low"), ids=v, s=s, o=o, n=nn, edges=r, mm=j_mm(E, r, n), deep=j_deep(E, r, n)))
        k = len(R)
        for i, a in enumerate(R):
            a["bend"] = [None, None]
        if not whole:
            for i in range(k if closed else k - 1):
                a, b = R[i], R[(i + 1) % k]
                v = a["n"][-1]
                flat = lambda t: unit(t - (t @ v) * v)
                ta, tb = flat(a["t"][-1]), flat(b["t"][0])
                inner = np.pi - np.arctan2(np.cross(ta, tb) @ v, ta @ tb)
                inner = np.clip(inner, np.radians(7), np.radians(353))
                Da, Db = a["D"][-1], b["D"][0]
                sin = np.sin(inner) if abs(np.sin(inner)) > 0.05 else 0.05 * np.sign(np.sin(inner) or 1)
                ma, mb = (Db + Da * np.cos(inner)) / sin, (Da + Db * np.cos(inner)) / sin
                blunt = -1.5 * max(Da, Db)  # around a pointed neighbour the lip turns at its tip and does not run on beyond it
                r_ = min(((float(np.linalg.norm(a["q"][-1] - p)), r) for p, r in rounds), default=(1e9, 0))
                r_ = r_[1] if r_[0] < 15 else 0.0
                if r_ and inner > np.pi:  # what lies around a round corner has the gap more
                    r_ += (a["mm"][-1] + b["mm"][0]) / 2
                a["bend"][1], b["bend"][0] = (max(ma, blunt), r_ or ROUND, inner), (max(mb, blunt), r_ or ROUND, inner)
        for a in R:  # how far along its lip each point comes to lie: it keeps its stride and the corner takes what it needs
            s, L = a["s"], a["s"][-1]
            u, a["arc"] = s.copy(), [None, None]
            for end in (0, 1):
                if a["bend"][end] is None:
                    continue
                m_, round_, inner = a["bend"][end]
                m_ = float(np.clip(m_, -0.3 * L, 0.25 * L))
                bend = abs(np.degrees(np.pi - inner))
                wish = max(round_ / max(abs(np.tan(inner / 2)), 0.35), 8.0 * float(ease((75 - bend) / 50)))  # a slight corner is a wide round, never a nick
                tau = float(min(wish, 0.1 * L + 0.3 * max(0.0, 0.25 * L - abs(m_)), 9.0)) if round_ <= ROUND else float(min(wish, 0.6 * L))
                bow = tau * (0.55 + 0.45 * min(1.0, abs(np.cos(inner / 2)) + abs(np.pi - inner) / np.pi * 0.0))  # half the length of the rounded corner
                far = s if end == 0 else L - s
                order_ = np.arange(len(far)) if end == 0 else np.arange(len(far))[::-1]
                c = m_ + tau - bow
                R_ = float(np.clip(3.2 * abs(c), 20.0, 0.5 * L)) if L > 40 else 0.5 * L
                y = far - c * ease(far / max(R_, 1e-6))
                if len(far) > 5:
                    two = float(y[order_ == 2][0])
                    if two > bow:  # two points at least make the round
                        k_ = bow - two
                        more = np.where(order_ == 0, 0, np.where(order_ == 1, bow / 2 - y, k_ * (1 - ease((y - two) / max(R_, 3.2 * abs(k_) if L > 40 else 0.4 * L)))))
                        y = y + np.where(order_ <= 2, np.where(order_ == 2, k_, more), more)
                a["arc"][end] = dict(y=y, bow=bow, m=m_, tau=tau)
                new = m_ + tau + (y - bow)
                half_ = far <= L / 2
                u = np.where(half_, new if end == 0 else L - new, u)
            f = [CubicSpline(s, a[k_]) for k_ in ("q", "o", "D")]

            def at(u, a=a, f=f, L=L):
                u = np.atleast_1d(np.asarray(u, float))
                c = np.clip(u, 0, L)
                o = unit(f[1](c))
                return f[0](c) + o * f[2](c)[:, None] + (u - c)[:, None] * a["t"][np.where(u < c, 0, -1)], o

            a["Y"], a["o2"] = at(u)
            a["u"], a["at"], a["mid"] = u, at, f[0](np.clip(u, 0, L))
        if not whole:
            for i in range(k if closed else k - 1):
                a, b = R[i], R[(i + 1) % k]
                A, B = a["arc"][1], b["arc"][0]
                La = a["s"][-1]
                T1, T2 = a["at"](La - A["m"] - A["tau"])[0][0], b["at"](B["m"] + B["tau"])[0][0]
                top = (a["at"](La - A["m"])[0][0] + b["at"](B["m"])[0][0]) / 2
                v = a["n"][-1]
                for row_, arc_, sign in ((a, A, -1), (b, B, 1)):
                    for j in np.flatnonzero(arc_["y"] < arc_["bow"] - 1e-9):
                        x = 0.5 + sign * 0.5 * float(np.clip(arc_["y"][j] / arc_["bow"], 0, 1))
                        row_["Y"][j] = (1 - x) ** 2 * T1 + 2 * x * (1 - x) * top + x * x * T2
                        way_ = (1 - x) * (top - T1) + x * (T2 - top)
                        row_["o2"][j] = unit(np.cross(v, way_)) if np.linalg.norm(way_) > 1e-6 else row_["o2"][j]
                b["Y"][0], b["o2"][0] = a["Y"][-1], a["o2"][-1]
        for a in R:
            a["Y"] = a["Y"] + drop[a["ids"]]
        for a in R:
            for x, v in enumerate(a["ids"].tolist()):
                goal[v], out[v], centre[v] = a["Y"][x], -a["o2"][x], a["mid"][x]
                wide[v] = max(wide.get(v, 0), a["mm"][x])
                deep[v] = min(deep.get(v, 99.0), a["deep"][x])
                above[v] = (float(a["high"][x]), float(a["low"][x]))
        told["loops"].append([dict(a, line=[E[i]["line"] for i in a["edges"]], X0=X[a["ids"]], pan=spec[rim[loop[a["edges"][0]]]]["panel"]) for a in R])
    told["centre"], told["above"] = centre, above
    return goal, out, wide, deep, ids


def j_mm(E, r, n):
    return np.concatenate([np.full(n + 1, E[r[0]]["mm"]), *[np.full(n, E[i]["mm"]) for i in r[1:]]])


def j_deep(E, r, n):
    return np.concatenate([np.full(n + 1, E[r[0]]["deep"]), *[np.full(n, E[i]["deep"]) for i in r[1:]]])


def follow(X, q, held, reach=14.0, firm=300.0):
    """The sheet gives way calmly, less and less with the distance. held: (points, how far each moves, along) and along is None where a point goes exactly there,
    or a way in which it may still slide: a row beside one line may run along it when a second line crosses"""
    n = len(X)
    e = iron.edges(q)
    w = 1 / np.maximum(np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1), 0.3) ** 2
    A = coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr()
    size = np.asarray(A.sum(1)).ravel()
    block, b = np.zeros((n, 3, 3)), np.zeros((n, 3))
    for ids, move, along in held:
        M = np.broadcast_to(np.eye(3), (len(ids), 3, 3)) if along is None else np.eye(3) - along[:, :, None] * along[:, None, :]
        M = M * (firm * size[ids])[:, None, None]
        np.add.at(block, ids, M), np.add.at(b, ids, np.einsum("nij,nj->ni", M, move))
    near = np.zeros(n, bool)
    near[np.concatenate([h[0] for h in held])] = True
    ask = A.astype(bool).astype(np.float32)
    for _ in range(24):
        near |= ask @ near.astype(np.float32) > 0
    i = np.flatnonzero(near)
    A, block, b, size = A[i][:, i], block[i], b[i], size[i]
    own = size + 1 / reach**2
    pre = np.linalg.inv(block + own[:, None, None] * np.eye(3))
    act = lambda D: own[:, None] * D - A @ D + np.einsum("nij,nj->ni", block, D)
    D = np.einsum("nij,nj->ni", pre, b)
    r = b - act(D)
    z = np.einsum("nij,nj->ni", pre, r)
    p, rz = z.copy(), (r * z).sum()
    if rz < 1e-20:  # everything stays
        return np.zeros((n, 3))
    stop = 1e-9 * max(rz, 1e-12)
    for _ in range(400):
        y = act(p)
        a = rz / (p * y).sum()
        D, r = D + a * p, r - a * y
        z = np.einsum("nij,nj->ni", pre, r)
        rz, old = (r * z).sum(), rz
        if rz < stop:
            break
        p = z + rz / old * p
    out = np.zeros((n, 3))
    out[i] = D
    return out


def made_room(X, D, F, rims, stand):
    """The metal once its gaps are open. X: where it was, D: how far each point goes, see follow, rims: the edges of the gaps, stand: points that only do as D says, like a crease. -> points

    What slid is laid back into the metal, see iron.glide. But an edge may have to lie deeper or higher than the metal there, a pane as deep as its frame. When the last row alone went that way a rim
    of 8 degrees ran round every window. So the metal beside it goes along, less and less with the distance"""
    to = X + D
    lain = iron.glide(to, X, F, iron.sheets_of(F, np.zeros((0, 2), int)), stand)
    edge = np.flatnonzero(rims)
    return lain + follow(lain, F, [(edge, (to - lain)[edge], None)]) if len(edge) else lain


def crests(X, ids, way, moved, room=4.0):
    """Cutting a gap does not push the crease beside it aside. Points of a crease may slide along it (way) and nothing else: on a real car the fold beside the rear glass went 1.7 mm over with the metal
    that made room, was then the only row that did not lie on the sheet, and stood out all along like a wire. Only where the edge of the gap comes up to the crease itself does it give way.

    ids: points of creases, moved: what the gap moves, as in follow. -> one more entry for follow"""
    ids = ids[np.linalg.norm(way[ids], axis=1) > 0.5]
    if len(ids) and len(moved[0]):
        ids = ids[cKDTree(X[moved[0]] + moved[1]).query(X[ids])[0] > room]
    return ids, np.zeros((len(ids), 3)), way[ids]


def yields(X, places, good, over=60.0):
    """How far each point goes over to a newly drawn sheet that came out better at some places (good) and worse at the others: 1 around the first, 0 around the others, and an even slope of about so many mm (over) in between.
    Each point used to go with the place that was nearest. Where a good and a bad one lay side by side the two sheets met along a step, and a pale streak ran right across a tailgate that was smooth in both"""
    far = lambda k: cKDTree(places[k]).query(X)[0] if k.any() else np.full(len(X), np.inf)
    a, b = far(good), far(~good)
    if np.isinf(a).all() or np.isinf(b).all():
        return np.full(len(X), float(np.isinf(b).all()))
    return ease(0.5 + (b - a) / (2 * over))


def far_side(plan):
    """The parting edges of the other side of the car, each named by its mirror image on this side"""
    E, P, Q = np.asarray(plan["part"], int).reshape(-1, 2), np.asarray(plan["points"], float), np.asarray(plan["quads"], int)
    if not len(E):
        return E
    c = P[Q].mean(1)
    if (c[:, 1] > 0).all():  # only one half was given
        return E
    _, pair = cKDTree(c).query(c * MIRROR)  # parts that lie apart have points of their own at one and the same place. Their squares do not
    d = np.linalg.norm(P[Q][:, :, None] * MIRROR - P[Q[pair]][:, None], axis=3)
    twin = np.arange(len(P))
    twin[Q.ravel()] = np.take_along_axis(Q[pair], d.argmin(2), 1).ravel()
    out = twin[E]
    out[P[E].mean(1)[:, 1] > 0.6] = 0  # that side has been read already
    return out


def one_half(plan):
    """The half with y > 0 and a strip of its mirror image across the middle, so that both halves are the same to the last digit"""
    V, Q, P = np.asarray(plan["control"], float), np.asarray(plan["quads"], int), np.asarray(plan["points"], float)
    mine = np.flatnonzero(P[Q].mean(1)[:, 1] > 0)
    used, q = np.unique(Q[mine], return_inverse=True)
    q = q.reshape(-1, 4)
    V, P = V[used].copy(), P[used]
    mid = (np.abs(V[:, 1]) < 0.3) & (np.abs(P[:, 1]) < 4)  # solving may leave a point of the middle a little off it. Taken for a point of this side it would tear the car in two there
    V[mid, 1] = 0
    ring = np.flatnonzero(mid[q].any(1))
    for _ in range(2):
        ring = np.flatnonzero(np.isin(q, q[ring]).any(1))
    n = len(V)
    pts = np.setdiff1d(np.unique(q[ring]), np.flatnonzero(mid))
    twin = np.arange(n)
    twin[pts] = n + np.arange(len(pts))
    quads = np.vstack([q, twin[q[ring]][:, [0, 3, 2, 1]]])
    return dict(V=np.vstack([V, V[pts] * MIRROR]), quads=quads, mine=len(q), ring=ring, twin=twin, used=used, owner=np.array([str(o) for o in plan["owner"]])[mine][np.r_[np.arange(len(q)), ring]])


def shut(plan, look, reach=2.5, turn=15.0):
    """The metal as it leaves the press. The side of a car is one sheet, and doors, fender and quarter are cut out of it when its form is finished. Here every part has a net of its own, and ironed one by one
    a door ends in a free edge that gives way like the end of a ruler: a character line stood out by 3 mm on both sides of each gap, and both doors dipped into it. So along the lines that only cut (plan["pressed"])
    the rims of two parts of one material are sewn up again. They are parted when the sheet is done, see opened. -> plan, how many edges were sewn"""
    names = {str(n) for n in plan.get("pressed", ())}
    if not names:
        return plan, 0
    Q, P = np.asarray(plan["quads"], int), np.asarray(plan["points"], float)
    side = defaultdict(list)
    for f, q in enumerate(Q.tolist()):
        for i in range(4):
            side[tuple(sorted((q[i], q[(i + 1) % 4])))].append(f)
    called = [str(n) for n in plan["on_name"]]
    rims = sorted({tuple(sorted(map(int, r[:2]))) for r in np.asarray(plan["on_edge"], int) if called[r[2]] in names} & {e for e, f in side.items() if len(f) == 1})
    if not rims:
        return plan, 0
    N = unit(np.cross(P[Q[:, 2]] - P[Q[:, 0]], P[Q[:, 3]] - P[Q[:, 1]]))
    made = [stuff(str(o), look) for o in plan["owner"]]
    tree, to, sewn = cKDTree(P[np.array(rims)].mean(1)), np.arange(len(P)), 0

    def first(v):
        while to[v] != v:
            v = to[v]
        return v

    for i, (a, b) in enumerate(rims):
        for j in tree.query_ball_point(P[[a, b]].mean(0), reach):
            c, d = rims[j]
            if np.linalg.norm(P[a] - P[c]) + np.linalg.norm(P[b] - P[d]) > np.linalg.norm(P[a] - P[d]) + np.linalg.norm(P[b] - P[c]):
                c, d = d, c
            f, g = side[rims[i]][0], side[rims[j]][0]
            if j <= i or {a, b} & {c, d} or made[f] != made[g] or N[f] @ N[g] < np.cos(np.radians(turn)) or max(np.linalg.norm(P[a] - P[c]), np.linalg.norm(P[b] - P[d])) > reach:
                continue
            for v, w in ((a, c), (b, d)):
                v, w = sorted((first(v), first(w)))
                to[w] = v
            sewn += 1
    if not sewn:
        return plan, 0
    to = np.array([first(v) for v in range(len(P))])
    out, many = dict(plan), np.bincount(to, minlength=len(P)).clip(1)[:, None]
    for k in ("points", "control", "joint_way"):
        if len(plan.get(k, ())) == len(P):
            X = np.asarray(plan[k], float)
            out[k] = (np.stack([np.bincount(to, c, len(P)) for c in X.T], 1) / many)[to]
    out["quads"] = to[Q]
    for k in ("sharp", "part", "roll_edge", "pin", "lip_edge", "keep_edge", "turn_edge"):
        if len(plan.get(k, ())):
            out[k] = to[np.asarray(plan[k], int)]
    # Where one side has two edges for one of the other a slit stays open. Its ends are corners. Taken for a rim that runs round them, they were pulled into the slit and folded
    whole = defaultdict(int)
    for q in out["quads"].tolist():
        for i in range(4):
            whole[tuple(sorted((q[i], q[(i + 1) % 4])))] += 1
    ends = [{v for e in rims if whole[k := tuple(sorted(to[list(e)].tolist()))] == n for v in k} for n in (1, 2)]
    ends = np.array(sorted(ends[0] & ends[1]), int)
    out["pin"], out["pin_steps"] = np.r_[np.asarray(out["pin"], int), ends], np.r_[np.asarray(plan["pin_steps"], float), np.full(len(ends), 9.0)]
    out["on_edge"] = np.asarray(plan["on_edge"], int).copy()
    out["on_edge"][:, :2] = to[out["on_edge"][:, :2]]
    deep = defaultdict(float)  # both walls of a gap go down as far as the deeper of the two
    keys = [tuple(sorted(map(int, e))) for e in out["part"]]
    for e, x in zip(keys, plan["part_deep"]):
        deep[e] = max(deep[e], float(x))
    out["part_deep"] = np.array([deep[e] for e in keys], float)
    return out, sewn


def twins(g, H):
    """(point beyond the middle, the same point on this side) on a fine net"""
    a, b = g[H["mine"] :], g[H["ring"]].transpose(0, 2, 1)
    p = np.unique(np.stack([a.ravel(), b.ravel()], 1), axis=0)
    return p[p[:, 0] != p[:, 1]]


def on_the_lines(X, g, quads, on, lines, far=4.0, flat=False, net=None):
    """Points on a drawn line lie on it to the last hundredth. The sheet beside it comes along. flat: only within the sheet, whose depth has been settled.

    far keeps an edge away from a line that it only passes. net are the points of the net as they were drawn: where both ends of an edge sat on the line it belongs there, however far the finer net has shrunk away from it.
    Without that, a door gap in the middle of one pressed sheet, with wide squares on one side and narrow ones on the other, left its line by 7 mm half way down and came back to it with a kink"""
    go, times = np.zeros_like(X), np.zeros(len(X))
    N = lean(X, small(g)) if flat else None
    for f, q in enumerate(quads.tolist()):
        for k in range(4):
            for name in on.get(tuple(sorted((q[k], q[(k + 1) % 4]))), ()):
                if name in lines and not name.startswith(("F_", "C_")):
                    ids = row(g, [f], [k], 0)[0]
                    v = lines[name].curve(lines[name].near(X[ids])[0]) - X[ids]
                    if flat:
                        v = v - (v * N[ids]).sum(1)[:, None] * N[ids]
                    ends = net[[q[k], q[(k + 1) % 4]]] if net is not None else None
                    sits = ends is not None and np.linalg.norm(lines[name].curve(lines[name].near(ends)[0]) - ends, axis=1).max() < 1.0
                    if np.linalg.norm(v, axis=1).max() < (max(far, 0.5 * np.linalg.norm(ends[1] - ends[0])) if sits else far):
                        go[ids] += v
                        times[ids] += 1
    ids = np.flatnonzero(times)
    if not len(ids):
        return X
    return X + follow(X, small(g), [(ids, go[ids] / times[ids][:, None], None)], 40.0)


def settled(X, g, quads, mine, on, drawn, lines):
    """The drawn lines as they lie on the finished metal: where the sheet had its say about their depth, they went with it"""
    found = defaultdict(list)
    for e, names in on.items():
        for n in names:
            if n in drawn and not n.startswith(("F_", "C_")):
                found[n].append(e)
    where = {tuple(sorted((q[k], q[(k + 1) % 4]))): (f, k) for f, q in enumerate(np.asarray(quads).tolist()) if mine[f] for k in range(4)}
    out = {}
    for n, edges in found.items():
        ids = np.unique(np.concatenate([row(g, [where[e][0]], [where[e][1]], 0)[0] for e in edges if e in where] or [np.zeros(0, int)]))
        if len(ids) < 2:
            continue
        s, _ = drawn[n].near(X[ids])
        go = X[ids] - drawn[n].curve(s)
        t = drawn[n].way(s)
        far = (go * t).sum(1)
        go -= (far - np.clip(far, -2.0, 2.0))[:, None] * t  # the squares of the next line may carry this name as well. What lies past its end does not make it longer
        o = np.argsort(s)
        P = np.asarray(lines[n], float)
        at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        out[n] = P + np.stack([np.interp(at, s[o], evened(go[o, c], s[o], 12.0)) for c in range(3)], 1)
        out[n][np.abs(P[:, 1]) < 1e-6, 1] = 0
    return out


def pocketed(X, g, quads, own, pockets, part=()):
    """A floor pushed in as it stands, like the place for the number plate or the bowl behind a door handle. The panels named as its walls lean over to it from their other edges.
    part: edges that open. What lies beyond a gap holds nothing: there a wall slopes freely from one end of its edge to the other.
    -> how far and which way each point goes, and the squares of the cage that take part"""
    go, part_of = np.zeros_like(X), np.zeros(len(quads), bool)
    name = np.array([o.rstrip("~").split(".")[0] for o in own])
    of = lambda pats: np.array([any(fnmatchcase(n, p) for p in pats) for n in name])
    beside = defaultdict(list)
    for f, q in enumerate(np.asarray(quads).tolist()):
        for k in range(4):
            beside[tuple(sorted((q[k], q[(k + 1) % 4])))].append(f)
    for floor, how in pockets.items():
        a, w = of([floor]), of(how["walls"])
        both_ = a | w
        sunk = np.unique(g[a])
        rest = np.zeros(len(X), bool)
        rest[rail(g, quads, {e for e, fs in beside.items() if e not in part and any(both_[f] for f in fs) and (len(fs) == 1 or not all(both_[f] for f in fs))})] = True  # the outer edge of a wall stays, also where nothing goes on beyond it
        rest[sunk] = False
        F = small(g[both_])
        used, F = np.unique(F, return_inverse=True)
        F = F.reshape(-1, 4)
        low = np.zeros(len(X), bool)
        low[sunk] = True
        ids = np.flatnonzero(low[used] | rest[used])
        down = iron.spread_out(X[used], F, ids, np.where(low[used[ids]], float(how["deep_mm"]), 0.0))
        way = unit(lean(X, small(g))[sunk].mean(0))
        if (np.abs(X[sunk, 1]) < 0.1).any():
            way = unit(way * [1, 0, 1])
        go[used] -= down[:, None] * way
        part_of |= a | w
    return go, part_of


def seat(P, N, rim, most, edge=150.0, slack=0.0):
    """A windscreen is one bowl of glass that lies behind its mouldings, not between them: the lines of the mouldings rise and turn as they like, the glass does not.
    So the bowl is told by what lies well inside the pane, stays round both ways, never stands in front of a moulding and lies no more than `most` mm behind it.
    P, N: points of the whole pane with the way each faces, rim: which of them lie on its rim -> how far each point goes back, mm, and what is left of the bowl's wishes: mm in front, mm too deep"""
    n = unit(N.sum(0))
    two = np.abs(P[:, 1]).min() < 2 and P[:, 1].min() < -20 < 20 < P[:, 1].max()  # it runs over the middle of the car and is the same on both sides
    if two:
        n = unit(n * [1, 0, 1])
    u = np.array([0.0, 1.0, 0.0]) if abs(n[1]) < 0.7 else np.array([1.0, 0.0, 0.0])
    u = unit(u - (u @ n) * n)
    v, c = np.cross(n, u), P.mean(0) * ([1, 0, 1] if two else [1, 1, 1])
    size = [max(np.abs((P - c) @ x).max(), 1.0) for x in (u, v)]
    powers = [(i, j) for i in range(5) for j in range(5) if i + j <= 4 and not (two and i % 2)]
    at = lambda Q: ((Q - c) @ u / size[0], (Q - c) @ v / size[1])
    row_ = lambda a, b: np.stack([a**i * b**j for i, j in powers], 1)
    D = lambda x, i, k: (np.prod([i - q for q in range(k)]) if k else 1.0) * (x ** max(i - k, 0) if i >= k else 0 * x)
    a, b = at(P)
    h, B = (P - c) @ n, row_(a, b)
    far = cKDTree(P[rim]).query(P)[0]
    trust = ease(far / min(edge, 0.7 * far.max()))
    trust[rim] = 0
    w = trust / max(trust.sum(), 1e-9) ** 0.5
    lean_ = np.diag([{0: 0, 1: 0, 2: 0, 3: 0.15, 4: 0.3}[i + j] for i, j in powers])  # the higher a term, the less it is believed: beyond the trusted middle it would run away
    R, low = B[rim], h[rim] - slack
    t = np.linspace(-1, 1, 9)
    A_, B_ = (x.ravel() for x in np.meshgrid(t, t))
    inside = cKDTree(np.c_[a, b]).query(np.c_[A_, B_])[0] < 0.12
    A_, B_ = A_[inside], B_[inside]
    uu, vv, uv = (np.stack([D(A_, i, k) * D(B_, j, m) for i, j in powers], 1) / f for k, m, f in ((2, 0, size[0] ** 2), (0, 2, size[1] ** 2), (1, 1, size[0] * size[1])))
    bends = 5e3 * np.vstack([uu, vv, (uu + vv) / 2 + uv, (uu + vv) / 2 - uv])  # mm over 100 mm, all of them less than 0
    rows, goal = [B * w[:, None], lean_, R * 0.03 / len(R) ** 0.5], [h * w, np.zeros(len(powers)), low * 0.03 / len(R) ** 0.5]
    x = np.linalg.lstsq(np.vstack(rows), np.concatenate(goal), rcond=None)[0]
    for _ in range(60):  # what must not be is asked for ever harder, and only where it is broken
        over, under, hump = R @ x > low - 1e-3, R @ x < low - most + 1e-3, bends @ x > -1e-3
        more = [(R[over], low[over], 30.0 / len(R) ** 0.5), (R[under], low[under] - most, 30.0 / len(R) ** 0.5), (bends[hump], np.zeros(hump.sum()), 30.0 / len(bends) ** 0.5)]
        new = np.linalg.lstsq(np.vstack([*rows, *(m * k for m, _, k in more)]), np.concatenate([*goal, *(g_ * k for _, g_, k in more)]), rcond=None)[0]
        calm_ = np.abs(new - x).max() < 1e-3
        x = 0.5 * (x + new)
        if calm_:
            break
    back = np.zeros(len(P))
    steep = N @ n < 0.5  # a point in a folded corner of the net faces anywhere. Sent that way it found no bowl, and the pane grew a horn of ten metres
    N[steep] = n
    far = 2 * most + 60
    for _ in range(6):  # each point goes back the way it faces, so the pane keeps its outline as one looks at it
        Q = P - back[:, None] * N
        a, b = (np.clip(t, -1.05, 1.05) for t in at(Q))  # beyond the pane nobody asked the bowl how it goes on
        back = np.clip(back + ((Q - c) @ n - row_(a, b) @ x) / (N @ n), -far, far)
    return back, dict(in_front_mm=round(float(np.maximum(-back[rim], 0).max()), 2), too_deep_mm=round(float(np.maximum(back[rim] - most, 0).max()), 2))


def hinge(X, g, quads, edges):
    """How many degrees the sheet turns across each of these edges of the cage, along the edge. A free rim counts as 180"""
    two, out = defaultdict(list), {}
    for f, q in enumerate(np.asarray(quads).tolist()):
        for k in range(4):
            e = tuple(sorted((q[k], q[(k + 1) % 4])))
            if e in edges:
                two[e].append((f, k, q[k]))
    for e, sides in two.items():
        if len(sides) != 2:
            out[e] = np.full(g.shape[1], 180.0)
            continue
        face = []
        for f, k, first in sides:
            a, b = X[row(g, [f], [k], 0)[0]], X[row(g, [f], [k], 1)[0]]
            n = unit(np.cross(np.gradient(a, axis=0), b - a))
            face.append(n if first == e[0] else n[::-1])
        out[e] = np.degrees(np.arccos(np.clip((face[0] * face[1]).sum(1), -1, 1)))
    return out


def both_rims(X, N, g, quads, rims, pane, reach=7.0):
    """Points on the rim of one part, each with its place on the rim of the part beside it. Rims that meet at a sharp angle belong together only as far as they face one way"""
    f, k = np.array([r[0] for r in rims], int), np.array([r[1] for r in rims], int)
    ids = row(g, f, k, 0)
    link = coo_matrix((np.ones(3 * len(quads)), (np.repeat(quads[:, 0], 3), quads[:, 1:].ravel())), (quads.max() + 1,) * 2)
    lump = connected_components(link, False)[1][quads[:, 0]][f]
    a, b = ids[:, :-1].ravel(), ids[:, 1:].ravel()
    who = np.repeat(lump, ids.shape[1] - 1)
    tree, out, angled = cKDTree((X[a] + X[b]) / 2), {}, []
    long = np.linalg.norm(X[a] - X[b], axis=1).max()
    for v, c in {(int(v), int(c)) for r, c in zip(ids, lump) for v in r}:
        near = np.array([i for i in tree.query_ball_point(X[v], reach + long / 2) if who[i] != c], int)
        if not len(near):
            continue
        p, d = X[a[near]], X[b[near]] - X[a[near]]
        x = np.clip(((X[v] - p) * d).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
        far = np.linalg.norm(p + x[:, None] * d - X[v], axis=1)
        i = int(np.argmin(far))
        if far[i] < reach:
            if N[v] @ N[a[near[i]]] > (0.3 if pane[v] and pane[a[near[i]]] else 0.75 if pane[v] or pane[a[near[i]]] else 0.92):
                out[v] = (v, int(a[near[i]]), int(b[near[i]]), 1 - float(x[i]))
            else:
                angled.append(v)
    return out, np.array(angled, int)


def rail(g, quads, edges):
    f, k = np.nonzero([[tuple(sorted((q[i], q[(i + 1) % 4]))) in edges for i in range(4)] for q in np.asarray(quads).tolist()])
    return row(g, f, k, 0)


def strings(g, quads, edges):
    """Fine points in order along each run of these edges"""
    side = {}
    for f, q in enumerate(np.asarray(quads).tolist()):
        for k in range(4):
            e = tuple(sorted((q[k], q[(k + 1) % 4])))
            if e in edges and e not in side:
                side[e] = (f, k, q[k])
    E, out = list(side), []
    for run in chains(E):
        ids = []
        for i, forward in run:
            f, k, first = side[E[i]]
            r = row(g, [f], [k], 0)[0]
            r = r if (first == E[i][0]) == forward else r[::-1]
            ids += r.tolist() if not ids else r[1:].tolist()
        out.append(np.array(ids))
    return out


def beside_lines(X, g, quads, edges, turn, own=None, still=()):
    """For iron.press: each point on a character line with its neighbour on either side, and the turn that is wished for. still: panels that bend one way only, see surface.bowls. Such a sheet looks
    ever less to the sky on its way down. It does not curl up again towards the ledge below it to make that edge look sharp: the narrow face on the other side leans, as it does on the car"""
    two = defaultdict(list)
    for f, q in enumerate(np.asarray(quads).tolist()):
        for k in range(4):
            two[tuple(sorted((q[k], q[(k + 1) % 4])))].append((f, k, q[k]))
    out = []
    for e, (a, b, *direction) in turn.items():
        if len(two[e]) != 2:
            continue
        (f1, k1, v1), (f2, k2, v2) = two[e]
        one, other = [row(g, [f1], [k1], r)[0] for r in (0, 1)], row(g, [f2], [k2], 1)[0][::-1]
        x = np.linspace(0, 1, len(other))
        x = x if v1 == e[0] else x[::-1]
        d = np.linalg.norm(np.diff(X[one[0]], axis=0), axis=1)
        piece = np.r_[d[0] / 2, (d[1:] + d[:-1]) / 2, d[-1] / 2]
        middle, up = X[one[0]].mean(0), [X[g[f]].reshape(-1, 3).mean(0) for f in (f1, f2)]
        firm = [own is not None and own[f].rstrip("~").split(".")[0] in still and a + b > 0 and (c - middle)[2] > -0.5 * np.linalg.norm(c - middle) for f, c in zip((f1, f2), up)]
        gives = np.tile([[0.0 if firm[0] and not firm[1] else 1.0], [0.0 if firm[1] and not firm[0] else 1.0]], len(x))
        out.append((one[0], one[1], other, a * (1 - x) + b * x, piece, np.full(len(x), direction[0] if direction else 0), gives))
    if not out:
        return []
    out = [np.concatenate([o[i] for o in out], -1) for i in range(7)]
    return [tuple(out if out[6].min() < 1 else out[:6])]  # without such a sheet both sides lean, and nothing need be said


def skin(plan, lines, look, level=3, calm=True, flush=(), pockets=None, rounds=(), seats=None):
    """The finished half and its mirror image: points, quads, the way each point faces, material, panel and what it is (0 sheet, 1 lip, 2 flange, 3 seal).

    flush: patterns of panels that lie in one form with the glass, like the black frames of side windows
    pockets: floor panel -> how deep it goes in and which panels are its walls
    rounds: (place, radius) of panel corners that are rounder than a pressed corner, as on every pane of glass
    seats: pane -> how far behind its mouldings it may lie, mm"""
    plan, sewn = shut(plan, look)
    H = one_half(plan)
    small_q, twin, own = H["quads"], H["twin"], H["owner"]
    mine = np.arange(len(small_q)) < H["mine"]
    new = np.full(len(plan["control"]), -1)
    new[H["used"]] = np.arange(len(H["used"]))
    edges_ = {tuple(sorted((q[i], q[(i + 1) % 4]))) for q in small_q.tolist() for i in range(4)}

    def both(E):
        """An edge of the plan as it is called here, on this side and in the strip beyond the middle"""
        for i, e in enumerate(np.asarray(E, int)):
            a, b = new[e[0]], new[e[1]]
            if a >= 0 and b >= 0:
                k = tuple(sorted((int(a), int(b))))
                if k in edges_:
                    yield k, i
                m = tuple(sorted((int(twin[a]), int(twin[b]))))
                if m != k and m in edges_:
                    yield m, i

    part = {e: (float(plan["part_mm"][i]), float(plan["part_deep"][i])) for e, i in both(plan["part"])}
    other = {e: (float(plan["part_mm"][i]), float(plan["part_deep"][i])) for e, i in both(far_side(plan))}  # what opens on the other side of the car, told on this side
    alike = set(other) == set(part)  # a fuel door is on one side only
    sides = [part] if alike else [part, other]
    part = {**other, **part}
    axis = {e for e in edges_ if abs(H["V"][e[0], 1]) < 1e-3 and abs(H["V"][e[1], 1]) < 1e-3}

    def middle_of(g, n):
        """The points where the two halves of the car meet, known by their place in the net and not by what they have drifted to"""
        out = np.zeros(n, bool)
        out[rail(g, small_q, axis)] = True
        return out

    rolled = {e: (float(plan["roll_mm"][i]), float(plan["roll_share"][i])) for e, i in both(plan["roll_edge"]) if plan["roll_mm"][i] > 0 and e not in part}
    sharp = {e: 10 * float(plan["strength"][i]) ** 2 for e, i in both(plan["sharp"])}
    sharp |= {e: 9.0 for e in rolled}  # its own roll is laid on later, so the line itself is an edge
    for v, w in zip(plan["pin"], plan["pin_steps"]):
        if new[v] >= 0:
            sharp[(int(new[v]),)] = sharp[(int(twin[new[v]]),)] = float(w)
    # What anatomy.py says of each side of an opening: how round its edge is, how far it stands proud, and what kind of edge it is
    sort = {}
    if len(plan.get("lip_edge", ())):
        for e, i in both(plan["lip_edge"]):
            sort.setdefault((e, str(plan["lip_panel"][i])), (float(plan["lip_mm"][i]), float(plan["lip_up"][i]), str(plan["lip_kind"][i])))
    stays = {}  # whose edge lies on the drawn line itself, so that all of the gap is on the other side
    for e, i in both(plan["keep_edge"]) if len(plan.get("keep_edge", ())) else ():
        stays[e, str(plan["keep_panel"][i])] = bool(plan["keep_stays"][i])

    def width(e, panel):
        """Twice the way from the drawn line to the edge of this panel"""
        w = part[e][0]
        near = min(w, 2 * NEAR)
        return {None: w, True: near, False: 2 * w - near}[stays.get((e, panel))]

    names = [str(n) for n in plan["on_name"]]
    on = defaultdict(list)
    for e, i in both(np.asarray(plan["on_edge"], int)[:, :2]):
        if max(e) < len(new) and max(e) < H["V"].shape[0] - (len(H["V"]) - len(H["used"])):
            on[e].append(names[int(plan["on_edge"][i][2])])
    drawn = {n: Line(P_) for n, P_ in lines.items() if len(P_) > 1}
    count = defaultdict(int)
    for q in small_q.tolist():
        for i in range(4):
            count[tuple(sorted((q[i], q[(i + 1) % 4])))] += 1
    rails = {e for e, c in count.items() if c == 1} | set(part) | set(rolled) | {e for e in sharp if len(e) == 2 and sharp[e] > 0.3}
    told = dict(loops=[], sewn=sewn)
    as_drawn = np.asarray(plan["points"], float)[H["used"]]
    net = Net(small_q, H["V"], sharp)
    for _ in range(level - 1):
        net.finer()
    if calm:
        net.X = on_the_lines(net.X, net.g, small_q, on, drawn, net=as_drawn)
        fine = small(net.g)
        fixed = np.zeros(len(net.X), bool)
        fixed[rail(net.g, small_q, rails)] = True
        same, mid = twins(net.g, H), middle_of(net.g, len(net.X))

        def level_out(X, same=same, mid=mid):
            X[same[:, 0]] = X[same[:, 1]] * MIRROR
            X[mid, 1] = 0

        level_out(net.X)
        net.X, told["folds"] = iron.unfold(net.X, fine, fixed)
        level_out(net.X)
        lines_ = strings(net.g, small_q, rails)
        ends = np.bincount(np.array([v for r in lines_ if r[0] != r[-1] for v in (r[0], r[-1])], int), minlength=len(net.X)) > 0
        for r in lines_:  # and where a line turns a corner
            a, b = unit(np.diff(net.X[r], axis=0))[:-1], unit(np.diff(net.X[r], axis=0))[1:]
            ends[r[1:-1][(a * b).sum(1) < np.cos(np.radians(12))]] = True
        ends[rail(net.g, small_q, {e for e, c in count.items() if c == 1})] = True  # two parts that meet keep their matching strides
        net.X = iron.spread(net.X, fine, lines_, ends | mid)
        net.X = on_the_lines(net.X, net.g, small_q, on, drawn, flat=True, net=as_drawn)
        net.X, told["knots"] = iron.straighten(net.X, fine, fixed | mid)
        net.X, told["knots_left"] = iron.untangle(net.X, fine, fixed | mid | (net.X[:, 1] < 0))
        level_out(net.X)
        # Glass is drawn over one big form, bent evenly from edge to edge, and whatever holds it follows. Of all sheets it may keep the least of what the lines alone said
        pane_q = np.array([stuff(o, look) in GLASS or any(fnmatchcase(o.rstrip("~").split(".")[0], p) for p in flush) for o in own])
        pane = np.zeros(len(net.X), bool)
        pane[fine[np.repeat(pane_q, 4**net.level)]] = True
        clear = np.zeros(len(net.X), bool)
        clear[fine[np.repeat(np.array([stuff(o, look) in GLASS for o in own]), 4**net.level)]] = True
        beside_ = defaultdict(list)
        for f, q in enumerate(small_q.tolist()):
            for i in range(4):
                beside_[tuple(sorted((q[i], q[(i + 1) % 4])))].append(f)
        # Light runs on across a shut line in one sheet. Only where the metal really turns there is it an edge
        turns_by = hinge(net.X, net.g, small_q, rails)
        one_form = {e for e in rails if e not in rolled and count[e] == 2 and all(pane_q[f] for f in beside_[e])}
        big = net.X[np.stack([net.g[:, 0, 0], net.g[:, 0, -1], net.g[:, -1, -1], net.g[:, -1, 0]], 1)]
        big = unit(np.cross(big[:, 2] - big[:, 0], big[:, 3] - big[:, 1]))  # a narrow sheet may twist until it lies level with its neighbour right at the gap. As a whole it still looks another way
        apart = lambda e: len(beside_[e]) == 2 and big[beside_[e][0]] @ big[beside_[e][1]] < np.cos(np.radians(35))
        edgy = {e for e, t in turns_by.items() if e not in one_form and (e in rolled or np.median(t) > 11 or apart(e))}
        cut = np.zeros(len(net.X), bool)
        cut[rail(net.g, small_q, edgy)] = True
        seam = np.zeros(len(net.X), bool)  # where parts were sewn up, see shut. The gap is not there yet: it neither holds the sheet nor keeps it straight
        only = {str(n) for n in plan.get("pressed", ())}
        seam[rail(net.g, small_q, {e for e in part if count[e] == 2 and e not in edgy and only & set(on.get(e, ()))})] = True
        seam &= ~cut
        rim_ = np.zeros(len(net.X), bool)
        rim_[rail(net.g, small_q, {e for e, c in count.items() if c == 1 and e not in axis} | (set(part) & edgy))] = True
        net.X, trimmed = iron.trim(net.X, fine, cut | rim_, rim_, pane | (cKDTree(net.X[pane]).query(net.X, distance_upper_bound=30.0)[0] < 30 if pane.any() else False))
        level_out(net.X)
        told["trimmed_mm"] = np.percentile(np.abs(trimmed[rim_]), [50, 90, 99, 100]).round(2).tolist()
        N = lean(net.X, fine)
        free = [(f, k) for f, q in enumerate(small_q.tolist()) for k in range(4) if count[tuple(sorted((q[k], q[(k + 1) % 4])))] == 1]
        pairs, angled = both_rims(net.X, N, net.g, small_q, free, pane)
        beside_glass, angled = np.intersect1d(angled, np.flatnonzero(pane)), np.setdiff1d(angled, np.flatnonzero(pane))
        firm = np.zeros(len(net.X))
        length = np.linalg.norm(net.X[fine[:, 0]] - net.X[fine[:, 1]], axis=1).mean()
        firm[fixed] = 9.0 * length
        lone = np.setdiff1d(np.unique(rail(net.g, small_q, {e for e, c in count.items() if c == 1})), np.array(list(pairs), int))
        firm[seam] = 0.0
        firm[angled] = 400.0 * length  # two parts that meet at an angle can only meet on their line
        lone = np.setdiff1d(lone, angled)
        firm[lone] *= 14  # a rim with nothing beside it is an outline, and outlines are well seen
        firm[pane] *= 0.05
        firm[beside_glass] = 40.0 * length  # the pane ends where the metal ends that it meets at an angle
        turn = {}
        if "turn_edge" in plan:
            signs = plan.get("turn_sign", np.zeros(len(plan["turn_edge"]), np.int8))
            if signs.shape != (len(plan["turn_edge"]),) or not np.isin(signs, (-1, 0, 1)).all():
                raise ValueError("Invalid turn_sign in control plan")
            for e, i in both(plan["turn_edge"]):
                prior = turn.get(e)
                if prior is not None and prior[2] * signs[i] < 0:
                    raise ValueError(f"Opposite signed creases share edge {e}. Split the line.")
                if prior is None or signs[i] or not prior[2]:
                    # both() sorts the original and mirrored vertex ids independently.
                    # Keep each angle on its own endpoint, including at the centre seam.
                    first = new[plan["turn_edge"][i][0]]
                    a, b = plan["turn_deg"][i]
                    turn[e] = (a, b, signs[i]) if e[0] in (first, twin[first]) else (b, a, signs[i])
        still = {str(p) for p in plan.get("bowls", ())} - {""}
        was = iron.waves(net.X, fine, cut)
        shut_ = np.zeros(len(net.X), bool)
        shut_[rail(net.g, small_q, {e for e, c in count.items() if c == 1} | set(part))] = True
        hold = np.where(pane, np.where(clear, 0.005, 0.08), 1.0)
        most = np.where(pane, 12.0, np.where(fixed, 6.0, 16.0))
        stiff = [(r, 40.0 if shut_[r].mean() > 0.8 else LINE) for r in lines_ if seam[r].mean() < 0.8]
        start, name, told["calmed"] = net.X.copy(), np.empty(len(net.X), object), []
        name[fine.ravel()] = np.repeat(own, 4 * 4**net.level)
        here_ = (net.X[:, 1] > -1) & ~cut
        net.X, moved, told["turns"] = iron.press(net.X, fine, cut, same, firm=firm, hold=hold, most=most, runs=stiff, pairs=list(pairs.values()), turns=beside_lines(net.X, net.g, small_q, on, turn, own, still))
        now, blot = iron.waves(net.X, fine, cut), iron.rings(net.X, fine, cut)
        insist = np.ones(len(net.X))
        told["rings"] = [int((here_ & (blot > RING)).sum())]
        held_glass = np.array([v for v, (_v, a, b, _x) in pairs.items() if pane[v] or pane[a] or pane[b]], int)
        held_glass = np.unique(np.r_[held_glass, np.array([w for v in held_glass.tolist() for w in pairs[v][:3]], int)])
        for again in range(4):  # No wobbly face goes out. Where one is left the sheet is drawn once more from where it lies now, and what still wobbles then may leave the depth of its lines a little further
            bad = np.flatnonzero((np.maximum(now / (0.75 * WAVY), blot / RING) > 1) & ~cut)
            told["calmed"].append(int((here_ & (now > WAVY)).sum()))
            if not len(bad) or again == 3:
                break
            tree, seen = cKDTree(net.X[bad]), net.X.copy()
            e = tree.query_pairs(70.0, output_type="ndarray")
            place = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(bad), len(bad))), False)[1]
            d, i = tree.query(net.X, distance_upper_bound=110.0)
            i = np.minimum(i, len(bad) - 1)
            near_ = np.where(np.isfinite(d) & ((N * N[bad[i]]).sum(1) > 0.3), ease((110.0 - np.minimum(d, 110.0)) / 60.0), 0.0)
            near_[pane] = 0.0  # panes stand in their one form, and so does what holds them
            near_[held_glass] = 0.0
            near_[same[:, 0]] = near_[same[:, 1]]
            if again:
                firm = firm * 0.4**near_
            loose = np.zeros(len(net.X))
            if (blot > RING).any():
                d_ = cKDTree(net.X[blot > RING]).query(net.X, distance_upper_bound=90.0)[0]
                loose = np.where(near_ > 0, ease((90.0 - np.minimum(d_, 90.0)) / 60.0), 0.0)
            # A blotch is wider than a ripple. Either the ironing itself made it, because an edge that leans wrongly was carried on into the sheet: then the sheet goes back to what it was, or stays closer to it.
            # Or it came with the form: then the sheet between the lines, which no photo shows, lets go of that form. A line that asks for more turn than the sheet beside it can take asks less loudly
            # Or the edge itself stands out by a millimetre or two: then the edge gives way, not the metal
            tried = [(30.0, True, 1.0), (30.0, False, 0.01), (30.0, False, 1.0)] if not again and loose.any() else []
            any_good = False
            for factor, back, yield_ in [*tried, (0.3 ** (again + 1), False, 1.0)]:
                firm_, hold_, insist_ = firm * yield_**loose, hold * factor**loose, insist * 0.1 ** (loose * (again + 1))
                if back:
                    X, turns_ = start, told["turns"]
                else:
                    X0 = iron.straighten(net.X, fine, fixed | mid)[0]
                    level_out(X0)
                    asks = [(*a[:4], a[4] * insist_[a[0]], *a[5:]) for a in beside_lines(X0, net.g, small_q, on, turn, own, still)]
                    X, _, turns_ = iron.press(X0, fine, cut, same, firm=firm_, hold=hold_, most=most, runs=stiff, pairs=list(pairs.values()), turns=asks, start=start)
                then, blot_ = iron.waves(X, fine, cut), iron.rings(X, fine, cut)
                # each place is judged for itself: where it came out worse it stays as it was
                over = lambda w, most_: np.bincount(place[i], np.where(here_ & np.isfinite(d), np.maximum(w / most_ - 1, 0), 0), place.max() + 1)
                wave0, wave1, ring0, ring1 = over(now, 0.75 * WAVY), over(then, 0.75 * WAVY), over(blot, RING), over(blot_, RING)
                peaks = np.zeros((4, place.max() + 1))
                for peak, w in zip(peaks, (now, then, blot, blot_)):
                    np.maximum.at(peak, place[i], np.where(here_ & np.isfinite(d), w, 0))
                good = (wave1 + ring1 < 0.9 * (wave0 + ring0)) & (wave1 < 1.05 * wave0 + 0.2) & (ring1 < 1.3 * ring0 + 2)  # neither may be bought with the other
                good &= (peaks[1] < np.maximum(1.1 * peaks[0], 0.75 * WAVY)) & (peaks[3] < np.maximum(1.1 * peaks[2], 2 * RING))
                if not again:
                    good |= wave1 + ring1 < 0.3 * (wave0 + ring0)  # save for a great gain at the start. The rounds to come still iron the ripple beside the edge
                if not good.any():
                    continue
                any_good = True
                goes = yields(seen, seen[bad], good[place])
                goes[same[:, 0]] = goes[same[:, 1]]
                firm, hold, insist = (old * (new / np.where(old == 0, 1.0, old)) ** goes for new, old in ((firm_, firm), (hold_, hold), (insist_, insist)))
                net.X = net.X + (X - net.X) * (near_ * goes)[:, None]
                level_out(net.X)
                now, blot, told["turns"] = iron.waves(net.X, fine, cut), iron.rings(net.X, fine, cut), turns_
                told["rings"].append(int((here_ & (blot > RING)).sum()))
            if not any_good and again > 1:
                break
        moved = ((net.X - start) * N).sum(1)
        told["waves_deg"] = dict(before=np.percentile(was[here_], [50, 90, 99]).round(2).tolist(), after=np.percentile(now[here_], [50, 90, 99]).round(2).tolist())
        told["wavy"] = iron.places(net.X, np.where(here_, now, 0), 2.5, name)
        told["ringed"] = iron.places(net.X, np.where(here_, blot, 0), RING, name, apart=90.0)
        level_out(net.X)
        told["net"] = dict(X=net.X.copy(), q=fine, cut=cut, waves=now, was=was, moved=moved, panel=np.repeat(own, 4**net.level).astype(str))
        told["ironed_mm"] = dict(sheet=np.percentile(np.abs(moved[~fixed]), [50, 90, 99, 100]).round(2).tolist(), lines=np.percentile(np.abs(moved[fixed]), [50, 90, 99, 100]).round(2).tolist())
    net.finer()
    X, g = net.X, net.g
    mid = middle_of(g, len(X))
    if calm:
        X = on_the_lines(X, g, small_q, on, drawn, flat=True, net=as_drawn)
        fixed = np.zeros(len(X), bool)
        fixed[rail(g, small_q, rails)] = True
        X, told["knots_fine"] = iron.untangle(X, small(g), fixed | mid | (X[:, 1] < 0))
    fall, sinks = pocketed(X, g, small_q, own, pockets or {}, set(part))
    held = np.zeros(len(X), bool)  # on a gap the other side stays where it is. There the floor goes down once the gap is open
    held[rail(g, small_q, set(part))] = True
    X = X + np.where(held[:, None], 0.0, fall)
    same = twins(g, H)
    X[same[:, 0]] = X[same[:, 1]] * MIRROR
    X[mid, 1] = 0
    fine = small(g)
    crease = [r[k : k + 2] for r in row(g, *(np.array(x, int) for x in zip(*[(f, k) for f, q in enumerate(small_q.tolist()) for k in range(4) if tuple(sorted((q[k], q[(k + 1) % 4]))) in rails])), 0) for k in range(len(r) - 1)]
    sheet, flat_ = iron.sheets_of(fine, crease), X
    stay_ = mid.copy()
    stay_[rail(g, small_q, rails)] = True
    level_ = X
    X, runs = roll(X, g, small_q, list(rolled), [r[0] for r in rolled.values()], [r[1] for r in rolled.values()], {v for e in part for v in e}, on_lines(X, g, small_q, set(part) | set(sharp)))
    X = iron.glide(X, flat_, fine, sheet, stay_)  # the rows went along the sheet to lie beside their crease, and the sheet is not flat
    X[mid, 1] = 0
    X = laid(X, g, small_q, own, [str(n) for n in plan.get("carve", ())])
    bent = arcs(X, runs)
    bent[mid, 1] = 0
    told["runs"] = runs
    N = lean(bent, fine)
    told["whole"] = dict(points=bent, middle=mid, quads=small(g[mine]), panel=np.repeat(np.array([o.rstrip("~") for o in own[mine]]), 4**level))
    told["lines"] = settled(bent, g, small_q, mine, on, drawn, lines)
    joint = np.asarray(plan["joint_way"], float)[H["used"]] if len(plan.get("joint_way", ())) else np.zeros((len(H["used"]), 3))
    twin_of = np.arange(len(H["V"]))
    twin_of[H["twin"]] = np.arange(len(H["twin"]))

    def cut_open(part, X, bent, N):
        """One half with every part of it opened: points, ways, squares, what they are, and which points lie on the middle of the car"""
        G, come, rim = opened(g, small_q, len(X), set(part))
        rim = [(f, k) for f, k in rim if mine[f]]
        X, bent, N = X[come], bent[come], N[come]
        if sinks.any():
            low = np.zeros(len(X), bool)
            low[np.unique(G[sinks])] = True
            low &= held[come] & (np.linalg.norm(fall[come], axis=1) > 0.01)
            X, bent = X + low[:, None] * fall[come], bent + low[:, None] * fall[come]
            F_ = small(G)
            near_ = np.unique(F_[low[F_].any(1)])
            N[near_] = lean(bent, F_)[near_]
        spec = {}
        for f, k in rim:
            e = tuple(sorted((int(small_q[f, k]), int(small_q[f, (k + 1) % 4]))))
            lip, up, way_ = sort.get((e, own[f].rstrip("~").split(".")[0]), (LIP, 0.0, ""))
            spec[f, k] = dict(lines=[n for n in on.get(e, ()) if n in drawn], mm=width(e, own[f].rstrip("~").split(".")[0]), deep=part[e][1], panel=own[f], lip=lip, up=up, kind=way_)
        of_rim = lambda f_: [(ids_, f_(spec[r])) for ids_, r in zip(row(G, [r[0] for r in rim], [r[1] for r in rim], 0), rim)]

        def along(rows, rounds):
            """One number per point of the rim out of one per edge, calm from edge to edge"""
            if not rows:
                return np.zeros(0, int), np.zeros(0)
            v = np.array(sorted({i for ids_, _ in rows for i in ids_.tolist()}), int)
            at = {i: k for k, i in enumerate(v.tolist())}
            I = np.array([[at[i] for i in ids_.tolist()] for ids_, _ in rows]).reshape(len(rows), -1)
            x = np.repeat(np.array([float(y) for _, y in rows]), I.shape[1])
            x = np.bincount(I.ravel(), x, len(v)) / np.maximum(np.bincount(I.ravel(), minlength=len(v)), 1)
            a, b = I[:, :-1].ravel(), I[:, 1:].ravel()
            for _ in range(rounds):
                x = 0.5 * x + 0.5 * np.bincount(np.r_[a, b], np.r_[x[b], x[a]], len(v)) / np.maximum(np.bincount(np.r_[a, b], minlength=len(v)), 1)
            return v, x

        if any(np.nan_to_num(s["up"]) for s in spec.values()):  # who stands proud and who lies lower: each part goes as a whole, calmly from one edge to the other
            v, x = along([r for r in of_rim(lambda s: s["up"]) if np.isfinite(r[1])], 30)
            beyond = twins(G, H)
            to = np.arange(len(X))
            to[beyond[:, 0]] = beyond[:, 1]
            rise = iron.spread_out(bent, small(G), v, x, to)
            X, bent = X + rise[:, None] * N, bent + rise[:, None] * N
            X[mid[come], 1] = bent[mid[come], 1] = 0
            told["rise_mm"] = [round(float(rise.min()), 1), round(float(rise.max()), 1)]
        behind = np.zeros(len(X))
        for pane_, most_ in (seats or {}).items():
            f_ = np.array([o.rstrip("~").split(".")[0] == pane_ for o in own])
            r_ = np.array([(f, k) for f, k in rim if f_[f]], int).reshape(-1, 2)
            if not len(r_):
                continue
            ids_ = np.unique(G[f_])
            ids_ = ids_[np.isin(ids_, np.unique(G[f_ & mine]))]
            edge_ = np.isin(ids_, np.unique(row(G, r_[:, 0], r_[:, 1], 0)))
            P_, N_ = bent[ids_], N[ids_]
            two = np.abs(P_[:, 1]).min() < 2
            whole_ = (np.vstack([P_, P_ * MIRROR]), np.vstack([N_, N_ * MIRROR]), np.r_[edge_, edge_]) if two else (P_, N_, edge_)
            back, left_ = seat(*whole_, float(most_))
            behind[ids_], N[ids_] = back[: len(ids_)], whole_[1][: len(ids_)]
            told.setdefault("seats", {})[pane_] = dict(behind_mm=[round(float(x), 1) for x in np.percentile(back[whole_[2]], [0, 50, 100])], **left_)
        if behind.any():
            beyond = twins(G, H)
            behind[beyond[:, 0]] = behind[beyond[:, 1]]
            X, bent = X - behind[:, None] * N, bent - behind[:, None] * N
            X[mid[come], 1] = bent[mid[come], 1] = 0
            F_ = small(G)
            near_ = np.unique(F_[(behind[F_] != 0).any(1)])
            N[near_] = lean(bent, F_)[near_]
            deepest = {}  # what holds the pane reaches down to it
            for f, k in rim:
                e = tuple(sorted((int(small_q[f, k]), int(small_q[f, (k + 1) % 4]))))
                deepest[e] = max(deepest.get(e, 0.0), float(behind[row(G, [f], [k], 0)[0]].max()))
            for f, k in rim:
                e = tuple(sorted((int(small_q[f, k]), int(small_q[f, (k + 1) % 4]))))
                if deepest[e] > 0.5:
                    spec[f, k]["deep"] = max(spec[f, k]["deep"], deepest[e] + 7.0)
        sure = iron.healthy(bent, small(G))
        upside = (N * sure).sum(1) < 0.5
        N[upside] = sure[upside]
        down, share = {}, np.linspace(0, 1, g.shape[1])[:, None]
        for (f, s), r in zip(rim, row(G, [r[0] for r in rim], [r[1] for r in rim], 0)):
            a, b = joint[twin_of[small_q[f, s]]], joint[twin_of[small_q[f, (s + 1) % 4]]]
            d = a * (1 - share) + b * share
            size = np.linalg.norm(d, axis=1)
            for v, d_, z in zip(r.tolist(), d, size):
                down[v] = down.get(v, 0) + (d_ / z if z > 0.4 else N[v])
        down = {v: d / (np.linalg.norm(d) + 1e-9) for v, d in down.items()}
        common = {**drawn, **{n: Line(P_) for n, P_ in told["lines"].items()}}  # both sides of a gap measure from one and the same line on the finished metal
        goal, out, wide, deep, ids = lips(X, bent - X, N, G, small_q, rim, spec, common, told, down, [(np.asarray(p, float) * k, r) for p, r in rounds for k in (1, MIRROR)])
        middle = mid[come]
        for v in goal:
            if middle[v]:
                goal[v], out[v] = goal[v] * [1, 0, 1], unit(out[v] * [1, 0, 1])
        F, X = small(G), bent
        here = np.array(list(goal), int)
        go = np.array([goal[v] for v in here.tolist()], float).reshape(-1, 3) - X[here]
        beyond = twins(G, H)
        where = np.full(len(X), -1)
        where[here] = np.arange(len(here))
        b = beyond[where[beyond[:, 1]] >= 0]
        rims_ = np.zeros(len(X), bool)
        rims_[here] = rims_[b[:, 0]] = True
        marks = np.zeros(g.max() + 1, bool)
        marks[rail(g, small_q, set(rolled))] = True
        moved_ = (np.r_[here, b[:, 0]], np.vstack([go, go[where[b[:, 1]]] * MIRROR]), None)
        way_of = np.zeros((g.max() + 1, 3))
        for R in told["runs"]:
            way_of[R["line"]] = unit(np.gradient(told["whole"]["points"][R["line"]], axis=0))
        D = follow(X, F, [moved_, crests(X, np.flatnonzero(marks[come] & ~rims_), way_of[come], moved_)])
        D[middle, 1] = 0
        X = made_room(X, D, F, rims_, marks[come] & ~rims_ | middle)
        X[middle, 1] = 0
        lies, was_ = X, rims_ | marks[come] | middle | (X[:, 1] < 0) | (np.linalg.norm(D, axis=1) < 0.3)  # only where the gap pushed rows together. The narrow rows of a roll are meant to be narrow
        X, told["knots_open"] = iron.untangle(X, F, was_)
        X = iron.glide(X, lies, F, iron.sheets_of(F, np.zeros((0, 2), int)), was_)
        before = X
        X, sharp_, S_, told["nicks_healed"] = iron.heal(X, F, rims_ | marks[come] | middle | (X[:, 1] < 0), marks[come], rim=rims_ | middle | (X[:, 1] < 0))
        left = iron.nicked(X, F, sharp_, S_, np.repeat(own, (g.shape[1] - 1) ** 2))
        told["nicked"] = [*told.get("nicked", []), *(r for r in left if r not in told.get("nicked", []))]  # the other half, where it opens elsewhere
        new = np.zeros(len(X), bool)
        new[F[(np.linalg.norm(X - before, axis=1) > 1e-6)[F].any(1)]] = True
        N[new] = lean(X, F)[new]
        N = np.where((lean(X, F) * N).sum(1)[:, None] < 0.5, lean(X, F), N)
        k = g.shape[1] - 1
        of = np.repeat(np.arange(len(small_q)), k * k)
        v = np.array(sorted(goal), int)
        where = np.full(len(X), -1)
        where[v] = np.arange(len(v))
        way, dn = np.array([out[i] for i in v.tolist()], float).reshape(-1, 3), unit(np.array([down[i] for i in v.tolist()], float).reshape(-1, 3))
        mm, dp = np.array([wide[i] for i in v.tolist()]), np.array([deep[i] for i in v.tolist()])
        half = mm / 2
        known = lambda f_: (lambda t: np.array([t[i] for i in v.tolist()]))(dict(zip(*(a.tolist() for a in along(of_rim(f_), 6)))))
        lip = known(lambda s: s["lip"])
        is_ = {k: known(lambda s, k=k: s["kind"] == k) for k in ("under", "over", "hem", "free", "")}
        by_width = np.maximum(9 * half, 23 * half - 14)
        go = np.minimum(28.0, np.where(dp < 98, dp, by_width))
        a_, b_ = where[ids[:, :-1].ravel()], where[ids[:, 1:].ravel()]
        for _ in range(30):  # the bottom of a gap rises and falls calmly
            near = np.bincount(np.r_[a_, b_], np.r_[go[b_], go[a_]], len(go)) / np.maximum(np.bincount(np.r_[a_, b_], minlength=len(go)), 1)
            go = np.minimum(go, 0.5 * go + 0.5 * near)
        # How far each side goes down is told from the drawn line, so that both reach the same bottom though one of them stands proud
        high, lift = (np.array([told["above"][i][x] for i in v.tolist()]) * (N[v] * dn).sum(1) for x in (0, 1))
        go = np.maximum(go + LIP + high - lip, 0.6)
        go = go + is_["over"] * (np.maximum(high - lip + 0.4, 0.6) - go)  # a part that lies on the panel ends where the panel is
        hem = is_["hem"] * (go > HEM + 1.5)
        wall = lambda down_, back: X[v] + lip[:, None] * way - (lip + down_)[:, None] * dn - back[:, None] * way
        rings, faces = [X[v]], [N[v]]
        for k_, a in enumerate(WAY):
            roll_ = X[v] + lip[:, None] * (np.sin(a) * way - (1 - np.cos(a)) * dn)
            below = X[v] + (k_ + 1) * way - (0.05, 0.4, 1.0, 1.8)[k_] * dn  # the panel goes on under what lies on it
            u_ = is_["under"][:, None]
            rings.append(roll_ * (1 - u_) + below * u_), faces.append(unit(np.cos(a) * N[v] + np.sin(a) * way) * (1 - u_) + N[v] * u_)
        for down_, back in ((hem * HEM + (1 - hem) * go / 3, 0 * go), (hem * (HEM + 0.3) + (1 - hem) * go * 2 / 3, hem * TUCK), (go, hem * TUCK)):
            u_ = is_["under"][:, None]
            rings.append(wall(down_, back) * (1 - u_) + (rings[4] - (0.6 * (len(rings) - 4)) * dn) * u_), faces.append(way)
        dark = np.where(is_[""] > 0.5, half > 1.0, (half > 0.35) & (is_["free"] + is_["over"] + is_["under"] < 0.5))
        # The seal closes the gap in its middle, where the one of the other side meets it
        closed = np.array([told["centre"][i] for i in v.tolist()], float).reshape(-1, 3) - lift[:, None] * N[v] - dn * (go - high + lip)[:, None]
        closed[middle[v], 1] = 0
        rings.append(np.where(dark[:, None], closed, rings[-1] - way * 6.0)), faces.append(np.where(dark[:, None], N[v], -dn))
        kinds = [1, 1, 1, 1, 1, 2, 2, 3]
        start = [None] + [len(X) + i * len(v) for i in range(len(rings) - 1)]
        A = where[ids]
        at = lambda i, j: ids[:, j] if i == 0 else start[i] + A[:, j]
        pts, nor = np.vstack([X, *rings[1:]]), np.vstack([N, *faces[1:]])
        centre = np.r_[middle, np.tile(middle[v], len(rings) - 1)]
        F_, of_, kind = [F], [of], [np.zeros(len(F), int)]
        who = np.array([f for f, _ in rim], int)
        # Which field of the cage a small square belongs to, and its row and column there, so that a coarser model is had by leaving out every other row: the points that stay are the same
        r_, c_ = (x.ravel() for x in np.meshgrid(np.arange(k), np.arange(k), indexing="ij"))
        field, cell = [of], [np.c_[np.tile(r_, len(small_q)), np.tile(c_, len(small_q))]]
        for i in range(len(rings) - 1):
            for j in range(k):
                F_.append(np.stack([at(i, j + 1), at(i, j), at(i + 1, j), at(i + 1, j + 1)], 1)), of_.append(who)
                field.append(len(small_q) + np.arange(len(who))), cell.append(np.tile([(0, 1, 2, 3, 8, 16, 24, 32)[i], k - 1 - j], (len(who), 1)))
                kind.append(np.where(dark[A[:, j]] | (i < len(kinds) - 1), kinds[i], 2))
        F, of, kind, field, cell = (np.concatenate(x) for x in (F_, of_, kind, field, cell))
        ok = mine[of]
        F, of, kind, field, cell = F[ok], of[ok], kind[ok], field[ok], cell[ok]
        used_, F = np.unique(F, return_inverse=True)
        F = F.reshape(-1, 4)
        pts, nor = pts[used_], nor[used_]
        centre = centre[used_]
        pts[centre, 1] = 0
        nor[centre] = unit(nor[centre] * [1, 0, 1])
        # Every point of the middle by its place in the net: which fine point it was, which ring, and the panel it belongs to there
        whose = np.empty(len(pts), object)
        whose[F.ravel()] = np.repeat(own[of], 4)
        ring = np.r_[np.zeros(len(X), int), np.repeat(np.arange(1, len(rings)), len(v))][used_]
        first = np.r_[come, np.tile(come[v], len(rings) - 1)][used_]
        root = np.r_[np.arange(len(X)), np.tile(v, len(rings) - 1)][used_]
        trace.append((first, root, ring))
        return pts, nor, F, of, kind, field, cell, centre, {(int(first[i]), int(ring[i]), str(whose[i]).split(".")[0]): i for i in np.flatnonzero(centre)}

    panels = np.array([o.rstrip("~") for o in own])

    def whole_car(X, bent, N):
        trace.clear()
        return both_halves([cut_open(p, X, bent, N) for p in sides])

    def both_halves(halves_):
        """The half that was worked on and its mirror image, or the other half where that opens elsewhere"""
        pts, nor, F, of, kind, field, cell, centre, here1 = halves_[0]
        n = len(pts)
        first, root, ring = trace[0]
        if alike:
            twin = np.where(centre, np.arange(n), n + np.cumsum(~centre) - 1)
            rest = ~centre
            P2, N2, F2, of2, kind2, field2, cell2 = pts, nor, twin[F], of, kind, field, cell
            told_of = [np.r_[x, x[rest]] for x in (first, root + 0, ring)]
            told_of[1] = np.r_[root, root[rest] + root.max() + 1]
        else:  # the other side opens elsewhere, so it is a half of its own. Both meet along the middle
            P2, N2, F2, of2, kind2, field2, cell2, _, here2 = halves_[1]
            twin, rest = np.full(len(P2), -1), np.ones(len(P2), bool)
            for key, i in here2.items():
                if key in here1:
                    twin[i], rest[i] = here1[key], False
            twin[rest] = n + np.arange(rest.sum())
            F2 = twin[F2]
            told_of = [np.r_[x, y[rest]] for x, y in zip(trace[0], trace[1])]
            told_of[1] = np.r_[root, trace[1][1][rest] + root.max() + 1]
        pts, nor = np.vstack([pts, P2[rest] * MIRROR]), np.vstack([nor, N2[rest] * MIRROR])
        F, of, kind = np.vstack([F, F2[:, ::-1]]), np.r_[of, of2], np.r_[kind, kind2]
        field = np.r_[field, field2 + field.max() + 1]
        cell = np.vstack([cell, [39, 0] + cell2 * [-1, 1]])  # 39: whole eights, and no row of the seal below 0
        return dict(points=pts, quads=F, normal=nor, panel=panels[of], kind=kind.astype(np.int8), square=of, field=field, cell=cell[:, 0] + 64 * cell[:, 1]), told_of

    trace = []
    out, _ = whole_car(X, bent, N)
    out["told"] = told
    if len(rolled):  # the same body once more with every character line a plain edge. Its roll is no part of the net: it is a radius, and whoever opens the car can change it
        kept = dict(told)
        plain = iron.glide(with_room(level_, g, small_q, runs), flat_, fine, sheet, stay_)
        plain[same[:, 0]] = plain[same[:, 1]] * MIRROR
        plain[mid, 1] = 0
        plain = laid(plain, g, small_q, own, [str(n) for n in plan.get("carve", ())])
        told["whole"] = dict(told["whole"], points=plain)
        bare, (first, root, ring) = whole_car(plain, plain, lean(plain, fine))
        told.clear()
        told.update(kept)
        edges = list(rolled)
        called = lambda e: next((n for n in on.get(e, ()) if n in drawn and not n.startswith(("F_", "C_"))), "edge")
        F_ = fillets(bare["quads"], first, root, ring, runs, [[(called(tuple(sorted(edges[i]))), rolled[edges[i]][0]) for i, _ in R["edges"]] for R in runs])
        bare["corner_normal"] = ways(bare["points"], bare["quads"], bare["kind"], bare["normal"], F_["edge"])
        out["plain"] = dict(bare, fillets=F_)
    return out


def stuff(panel, look):
    """What a panel is made of. The first pattern that fits counts"""
    name = str(panel).split("~")[0].split(".")[0]
    return next((m for p, m in look if fnmatchcase(name, p)), "paint")


def laid(X, g, quads, own, names, proud=1.6):
    """A small part that is laid on to a panel, like a reflector, follows the metal below it at one height. Two nets of different size would otherwise cut through each other"""
    link = coo_matrix((np.ones(3 * len(quads)), (np.repeat(quads[:, 0], 3), quads[:, 1:].ravel())), (quads.max() + 1,) * 2)
    lump = connected_components(link, False)[1][quads[:, 0]]
    X = X.copy()
    for name in names:
        me = np.array([o.rstrip("~").split(".")[0] == name for o in own])
        for c in set(lump[me].tolist()):
            these = lump == c
            if not me[these].all():
                continue  # woven into the panel itself
            ids = np.unique(g[these])
            others = small(g[~these])
            a, b, c_ = X[others[:, 0]], X[others[:, 1]], X[others[:, 2]]
            d_ = X[others[:, 3]]
            T = np.stack([np.concatenate([a, a]), np.concatenate([b, c_]), np.concatenate([c_, d_])], 1)
            mids = T.mean(1)
            near = np.linalg.norm(mids - X[ids].mean(0), axis=1) < np.linalg.norm(X[ids] - X[ids].mean(0), axis=1).max() + 60
            T, mids = T[near], mids[near]
            if not len(T):
                continue
            n = unit(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]))
            i = cKDTree(mids).query(X[ids], k=min(24, len(T)))[1].reshape(len(ids), -1)
            best, height = np.full(len(ids), 1e9), np.zeros(len(ids))
            foot, face = X[ids].copy(), np.zeros((len(ids), 3))
            for j in range(i.shape[1]):
                t, m = T[i[:, j]], n[i[:, j]]
                h = ((X[ids] - t[:, 0]) * m).sum(1)
                p = X[ids] - h[:, None] * m
                e1, e2, w = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0], p - t[:, 0]
                d11, d12, d22, dw1, dw2 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1), (w * e1).sum(1), (w * e2).sum(1)
                det = np.maximum(d11 * d22 - d12**2, 1e-12)
                y, z = (d22 * dw1 - d12 * dw2) / det, (d11 * dw2 - d12 * dw1) / det
                inside = (y > -1e-3) & (z > -1e-3) & (y + z < 1 + 1e-3) & (np.abs(h) < best)
                best[inside], height[inside], foot[inside], face[inside] = np.abs(h[inside]), h[inside], p[inside], m[inside]
            for k in np.flatnonzero(best >= 30):  # between two squares that do not quite meet: the metal of the nearest one goes on
                t, m = T[i[k, 0]], n[i[k, 0]]
                h = float((X[ids[k]] - t[0]) @ m)
                best[k], foot[k], face[k] = abs(h), X[ids[k]] - h * m, m
            hit = best < 30
            X[ids[hit]] = foot[hit] + face[hit] * proud
    return X


def save(file, skin_, look, whole=None, plain=None):
    """As triangles with one way per corner for closeup.py, and as quads for Blender. plain: another file, for the same body with its character lines as edges and the radius of each beside it"""
    mats = [stuff(p, look) for p in np.unique(skin_["panel"])]
    names = [*sorted(set(mats)), "seal"]
    by = dict(zip(np.unique(skin_["panel"]).tolist(), [names.index(m) for m in mats]))
    mat = np.array([by[p] for p in skin_["panel"].tolist()])
    mat[skin_["kind"] == 3] = len(names) - 1
    if whole:
        w = skin_["told"]["whole"]
        n, mid = len(w["points"]), w["middle"]
        twin = np.where(mid, np.arange(n), n + np.arange(n))
        q = np.vstack([w["quads"], twin[w["quads"]][:, ::-1]])
        used, q = np.unique(q, return_inverse=True)
        P, q, m = np.vstack([w["points"], w["points"] * MIRROR])[used], q.reshape(-1, 4), np.array([by[p] for p in w["panel"].tolist()])
        np.savez(whole, points=P, tri=np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]), mat=np.r_[m, m, m, m], names=np.array(names))
    q = skin_["quads"]
    tri = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    np.savez(file, points=skin_["points"], quads=q, tri=tri, mat=np.r_[mat, mat], normal=skin_["normal"][tri].astype(np.float32), point_normal=skin_["normal"].astype(np.float32), names=np.array(names), kind=skin_["kind"], panel=skin_["panel"], square=skin_["square"], field=skin_["field"].astype(np.int32), cell=skin_["cell"].astype(np.int32))
    bare = skin_.get("plain")
    if plain and bare:
        q, c, f = bare["quads"], bare["corner_normal"].astype(np.float32), bare["fillets"]
        mat = np.array([by[p] for p in bare["panel"].tolist()])
        mat[bare["kind"] == 3] = len(names) - 1
        np.savez(plain, points=bare["points"], quads=q, tri=np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]), mat=np.r_[mat, mat], normal=np.vstack([c[:, [0, 1, 2]], c[:, [0, 2, 3]]]), point_normal=bare["normal"].astype(np.float32), corner_normal=c, names=np.array(names), kind=bare["kind"], panel=bare["panel"],
                 square=bare["square"], field=bare["field"].astype(np.int32), cell=bare["cell"].astype(np.int32), fold_edge=f["edge"], fold_line=f["line"], fold_reach=f["reach"].astype(np.float32), fold_names=np.array(f["names"]), fold_radius=np.array(f["radius"], np.float32))  # fmt: skip


if __name__ == "__main__":
    import json
    import sys
    import time
    from pathlib import Path

    t = time.time()
    d = Path(sys.argv[1])
    with np.load(d / "plan.npz", allow_pickle=False) as z:
        plan = {k: z[k] for k in z.files}
    r = skin(plan, json.loads((d / "used.json").read_text()), json.loads((d / "look.json").read_text()), int(sys.argv[3]) if len(sys.argv) > 3 else 3)
    save(sys.argv[2], r, json.loads((d / "look.json").read_text()))
    print({k: v for k, v in r["told"].items() if k not in ("loops", "runs", "turns")})
    print(len(r["points"]), "points", len(r["quads"]), "quads", round(time.time() - t, 1), "s")
