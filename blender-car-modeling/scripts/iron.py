"""The sheet between the lines, ironed on the finished net: no fold, no pit, no ripple, and the shape a photo can see stays.

The cage has a point every few centimetres. Beside corners, line ends and places where rows meet it cannot do better than a ripple of a few tenths of a millimetre,
and that is what the light shows as wobbly metal. Here every point of the subdivided sheet may move along its own way out, and the bend may change as little as possible
along the sheet (the least variation of curvature, after Moreton and Sequin). Drawn lines are rails: they stay, and across them nothing is smoothed.

Concave corners need a hand of their own: the usual subdivision rules fold the sheet over there, whatever the cage looks like (Biermann, Levin and Zorin)."""

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.optimize import minimize
from scipy.sparse import coo_matrix, csr_matrix, diags, identity
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu, spsolve
from scipy.spatial import cKDTree

REACH = 34.0  # mm. A ripple shorter than about six times this goes, a crown longer than that stays
SWAY = 5.0  # degrees. A nick of a mm is no reason to lay a hand's breadth of good sheet another way: on a real car the wall of a pocket came out crumpled by that, and no nick was left
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def lean(X, q, n=None):
    """Which way the metal faces at each point. Wide faces have the say"""
    a = cross(X[q[:, 2]] - X[q[:, 0]], X[q[:, 3]] - X[q[:, 1]])
    N = np.zeros((n or len(X), 3))
    for k in range(3):
        N[:, k] = np.bincount(q.ravel(), np.repeat(a[:, k], 4), len(N))
    return unit(N)


def cross(a, b):
    """np.cross for tables of 3, without its detours. A finish asks for it half a million times"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    out = np.empty(np.broadcast_shapes(a.shape, b.shape))
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        out[..., i] = a[..., j] * b[..., k] - a[..., k] * b[..., j]
    return out


def edges(q, count=False):
    """Every edge of the squares once, the smaller point first, in order"""
    e = np.sort(np.vstack([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]]).astype(np.int64), 1)
    n = int(e.max()) + 1 if len(e) else 1
    k = np.unique(e[:, 0] * n + e[:, 1], return_counts=count)
    k, times = k if count else (k, None)
    e = np.stack([k // n, k % n], 1)
    return (e, times) if count else e


def most_of(rows, share):
    """np.nanpercentile along each row, for many short rows at once"""
    n, v = np.isfinite(rows).sum(1), np.sort(rows, axis=1)  # what is missing goes to the end
    at = share * np.maximum(n - 1, 0)
    i = np.floor(at).astype(int)
    a, b = (np.take_along_axis(v, np.minimum(k, np.maximum(n - 1, 0))[:, None], 1)[:, 0] for k in (i, i + 1))
    return np.where(n > 0, a + (b - a) * (at - i), np.nan)


def folded(X, q, limit=0.35):
    """Quads that lie over their neighbours, or are twisted within themselves"""
    p = X[q]
    c = np.stack([cross(p[:, (i + 1) % 4] - p[:, i], p[:, (i + 3) % 4] - p[:, i]) for i in range(4)], 1)
    mean = unit(c.sum(1))
    own = (unit(c) * mean[:, None]).sum(2).min(1)
    n = len(X)
    N = np.zeros((n, 3))
    np.add.at(N, q.ravel(), np.repeat(mean, 4, 0))  # every face one vote, a flap has few
    around = unit(N[q].sum(1))
    return ((mean * around).sum(1) < limit) | (own < -0.05)


def graph(q, n):
    e = edges(q)
    return e, coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr()


def unfold(X, q, fixed, rounds=4, first=5):
    """Lay the net anew where it folds: evenly spread, smooth into its surroundings, on the same rails"""
    X, n, told = X.copy(), len(X), []
    e, A = graph(q, n)
    U = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A - identity(n)
    U = U.tocsr()
    for turn in range(rounds):
        bad = folded(X, q)
        told.append(int(bad.sum()))
        if not bad.any():
            break
        near = np.zeros(n, bool)
        near[q[bad]] = True
        for _ in range(first + 3 * turn):
            near |= A @ near > 0
        free = np.flatnonzero(near & ~fixed)
        if not len(free):
            break
        rows_ = np.flatnonzero((A @ near > 0) & ~fixed)  # beside a rail nothing is asked of the rail itself
        S = U[rows_]
        rest = S @ np.where(np.isin(np.arange(n), free)[:, None], 0, X)
        M = S[:, free]
        K = (M.T @ M + identity(len(free)) * 1e-9).tocsc()
        X[free] = splu(K, permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True)).solve(-(M.T @ rest))
    return X, told


def healthy(X, q, bad=None, rings=4):
    """Which way the metal faces, asked from the good quads some rows around. Coarse, but never turned over"""
    bad = folded(X, q, 0.5) if bad is None else bad
    n, p = len(X), X[q]
    a = cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]) * ~bad[:, None]
    N = np.zeros((n, 3))
    np.add.at(N, q.ravel(), np.repeat(a, 4, 0))
    ring = graph(q, n)[1] + identity(n)
    for _ in range(rings):
        N = ring @ N
    return unit(N)


def untangle(X, q, fixed, rounds=40):
    """The last knots, point by point: each point of a bad quad goes where the worst corner around it is best. -> X, bad quads before and after"""
    X, n = X.copy(), len(X)
    e, A = graph(q, n)
    faces = csr_matrix((np.ones(q.size), (q.ravel(), np.repeat(np.arange(len(q)), 4))), (n, len(q)))
    bad = folded(X, q, 0.5)
    first = int(bad.sum())
    if not first:
        return X, [0, 0]
    N = healthy(X, q, bad)

    def worst(P, v, fs):
        """The worst corner of each quad around v when v lies at each of P: sine of the corner, less than 0 when turned over"""
        c = X[q[fs]][None].repeat(len(P), 0)
        c[:, q[fs] == v] = P[:, None]
        k = np.stack([cross(c[:, :, (i + 1) % 4] - c[:, :, i], c[:, :, (i + 3) % 4] - c[:, :, i]) @ N[v] for i in range(4)], 2)
        l_ = np.linalg.norm(c - np.roll(c, 1, 2), axis=3)
        return (k / np.maximum(l_ * np.roll(l_, -1, 2), 1e-9)).min((1, 2))

    angle, idle = np.arange(8) * np.pi / 4, np.zeros(n, int)
    for turn in range(rounds):
        bad = folded(X, q, 0.5)
        near = np.zeros(n, bool)
        near[q[bad]] = True
        near |= A @ near > 0
        moved = 0
        for v in np.flatnonzero(near & ~fixed & (idle < 3)):
            idle[v] += 1
            fs, to = faces.indices[faces.indptr[v] : faces.indptr[v + 1]], A.indices[A.indptr[v] : A.indptr[v + 1]]
            d = X[to] - X[v]
            step = np.linalg.norm(d, axis=1).mean() * 0.5 * 0.93**turn
            t = unit(cross(N[v], d[0]) if np.linalg.norm(cross(N[v], d[0])) > 1e-9 else d[0])
            s = cross(N[v], t)
            P = np.vstack([X[v], X[to].mean(0), X[v] + step * (np.cos(angle)[:, None] * t + np.sin(angle)[:, None] * s)])
            w = worst(P, v, fs)
            i = int(np.argmax(w))
            if i and w[i] > w[0] + 0.01 and w[0] < 0.5:
                X[v], idle[v] = P[i], 0
                moved += 1
        if not moved:
            break
    return X, [first, int(folded(X, q, 0.5).sum())]


def corner_sines(X, q, N):
    """Of each quad the sine of its worst corner, seen from outside. Under 0 it is turned over there"""
    p = X[q]
    a, b = np.roll(p, -1, 1) - p, np.roll(p, 1, 1) - p
    d = (cross(a, b) * N[q]).sum(2)
    return (d / np.maximum(np.linalg.norm(a, axis=2) * np.linalg.norm(b, axis=2), 1e-9)).min(1)


def straighten(X, q, fixed, poor=0.25, rings=8, steps=(0.3, 0.1, 0.03, 0.01)):
    """Places where squares lie over each other or are pinched are laid anew within the sheet, all their points at once. -> X, poor squares before and after

    The measure is how far each square is from its own even shape, and it grows without end as a corner closes. A square that is turned over is let through first at a price that rises
    round by round, until none is left turned (Escobar and others 2003, Garanzha and others 2021). A point beside a corner that points into the sheet comes back to its own side this way,
    where smoothing alone would leave it across the edge"""
    N, far = healthy(X, q), healthy(X, q, rings=16)
    over = (N * far).sum(1) < 0.2  # a whole row may lie turned over at a corner. Seen from farther off it is a flap
    N[over] = far[over]
    n, worst = len(X), corner_sines(X, q, N)
    bad = worst < poor
    before = int(bad.sum())
    if not before:
        return X, [0, 0]
    A = graph(q, n)[1]
    near = np.zeros(n, bool)
    near[q[bad]] = True
    for _ in range(rings):
        near |= A @ near > 0
    free = np.flatnonzero(near & ~fixed)
    if not len(free):
        return X, [before, before]
    Q = q[near[q].any(1)]
    side = np.linalg.norm(X[np.roll(Q, -1, 1)] - X[Q], axis=2)
    size = np.stack([(side[:, 0] + side[:, 2]) / 2, (side[:, 1] + side[:, 3]) / 2], 1)
    size = np.maximum(size, size.max(1)[:, None] / 6)
    own = np.sqrt(size.prod(1))  # squares that were squeezed into a corner may grow to what lies around them
    round_, hits = own, np.maximum(np.bincount(Q.ravel(), minlength=n), 1)
    for _ in range(6):
        round_ = (np.bincount(Q.ravel(), np.repeat(round_, 4), n) / hits)[Q].mean(1)
    size *= np.clip(round_ / own, 1.0, 4.0)[:, None] ** 0.8
    one = np.where(np.arange(4) % 2 == 0, size[:, :1], size[:, 1:])  # length of the edge that leaves corner i, and of the one that comes in
    two = np.where(np.arange(4) % 2 == 0, size[:, 1:], size[:, :1])
    first = np.where(np.abs(N[free][:, :1]) < 0.8, [[1.0, 0, 0]], [[0, 1.0, 0]])
    u = unit(cross(N[free], first))
    v = cross(N[free], u)
    M, start, scale = N[Q], X[free], np.zeros(n)
    np.maximum.at(scale, Q.ravel(), np.repeat(size.mean(1), 4))
    scale = scale[free]
    Y = X.copy()

    def price(z, eps):
        z = z.reshape(-1, 2) * scale[:, None]
        Y[free] = start + z[:, :1] * u + z[:, 1:] * v
        p = Y[Q]
        a, b = (np.roll(p, -1, 1) - p) / one[..., None], (np.roll(p, 1, 1) - p) / two[..., None]
        d = (cross(a, b) * M).sum(2)
        root = np.sqrt(d * d + eps * eps)
        x = (d + root) / 2
        top = (a * a).sum(2) + (b * b).sum(2)
        slope = top / x**2 * (1 + d / root) / 2
        ga = (2 * a / x[..., None] - slope[..., None] * cross(b, M)) / one[..., None]
        gb = (2 * b / x[..., None] - slope[..., None] * cross(M, a)) / two[..., None]
        ids = np.concatenate([np.roll(Q, -1, 1).ravel(), np.roll(Q, 1, 1).ravel(), Q.ravel()])
        G = np.stack([np.bincount(ids, np.concatenate([ga[..., c].ravel(), gb[..., c].ravel(), -(ga + gb)[..., c].ravel()]), n) for c in range(3)], 1)[free]
        keep = 0.02 * z / scale[:, None]
        return float((top / x).sum() + 0.01 * ((z / scale[:, None]) ** 2).sum()), (np.stack([(G * u).sum(1), (G * v).sum(1)], 1) * scale[:, None] + keep).ravel()

    z = np.zeros(2 * len(free))
    for eps in steps:
        z = minimize(price, z, args=(eps,), jac=True, method="L-BFGS-B", options=dict(maxiter=60, maxcor=12)).x
    price(z, steps[-1])
    after = int((corner_sines(Y, q, N) < poor).sum())
    return (Y, [before, after]) if after < before else (X, [before, before])


def spread(X, q, runs, corners, rounds=300):
    """Even strides. Points slide within the sheet until the quads beside each other are of one kind, points on a line slide along it, corners stay.

    Two points of the cage a few mm apart leave a knot of needles in the finished net, and a knot shines like a pimple however well the points lie"""
    X, n = X.copy(), len(X)
    _, A = graph(q, n)
    A = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    line = np.zeros(n, bool)
    i, a, b = [], [], []
    for r in runs:
        line[r] = True
        i.append(r[1:-1]), a.append(r[:-2]), b.append(r[2:])
    i, a, b = (np.concatenate(x) if x else np.zeros(0, int) for x in (i, a, b))
    ok = ~corners[i]
    i, a, b = i[ok], a[ok], b[ok]
    free = ~line & ~corners
    for turn in range(rounds):
        if turn % 25 == 0:
            N = lean(X, q)
        go = A @ X - X
        go -= (go * N).sum(1)[:, None] * N
        t = unit(X[b] - X[a])
        along = (((X[a] + X[b]) / 2 - X[i]) * t).sum(1)[:, None] * t
        X[free] += 0.6 * go[free]
        X[i] += 0.6 * along
    return X


def stiffness(X, q):
    """Cotangent weights over both diagonals of every quad, and the metal that belongs to each point"""
    n = len(X)
    T = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]], q[:, [1, 2, 3]], q[:, [1, 3, 0]]])
    p = X[T]
    I, J, W = [], [], []
    area = np.linalg.norm(cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) / 2
    for k in range(3):
        a, b = p[:, (k + 1) % 3] - p[:, k], p[:, (k + 2) % 3] - p[:, k]
        cot = np.clip((a * b).sum(1) / np.maximum(2 * area, 1e-9), -1.0, 8.0) / 4  # two diagonals, two triangles beside an edge
        I.append(T[:, (k + 1) % 3]), J.append(T[:, (k + 2) % 3]), W.append(cot)
    I, J, W = np.concatenate(I), np.concatenate(J), np.concatenate(W)
    K = coo_matrix((np.r_[W, W], (np.r_[I, J], np.r_[J, I])), (n, n)).tocsr()
    K.data = np.maximum(K.data, 0.0)
    mass = np.zeros(n)
    for k in range(3):
        mass += np.bincount(T[:, k], area / 6, n)
    return diags(np.asarray(K.sum(1)).ravel()) - K, K, np.maximum(mass, 1e-3)


def spread_out(X, q, ids, value, same=None):
    """Numbers that are known at some points, as calm as can be everywhere between. Parts that know none get 0"""
    n = len(X)
    if not len(ids):
        return np.zeros(n)
    to = np.arange(n) if same is None else same
    e, _ = graph(q, n)
    lump = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), False)[1]
    known = np.zeros(lump.max() + 1, bool)
    known[lump[ids]] = True
    L = stiffness(X, q)[0]
    M = coo_matrix((np.ones(n), (np.arange(n), to)), (n, n)).tocsr()
    w = np.bincount(to[ids], minlength=n).astype(float) * 1e4
    b = np.bincount(to[ids], np.asarray(value, float) * 1e4, n)
    loose = ~known[lump] | (np.bincount(to, minlength=n) == 0)
    d = spsolve((M.T @ L @ M + diags(w + np.where(loose, 1.0, 1e-9))).tocsc(), b)
    d[loose] = 0
    return d[to]


def bends(X, q, N, ids):
    """How the sheet bends at each of these points, both ways and in twist, read off a paraboloid through the points around it.
    -> matrix from heights to bends (three rows a point: along one, twist, along two), the bends now, and the two ways along the sheet they are told in"""
    n = len(X)
    pairs = np.unique(np.vstack([q[:, [a, b]] for a in range(4) for b in range(4) if a != b]), axis=0)
    ring = csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), (n, n))
    ring.sort_indices()
    first = np.where(np.abs(N[:, :1]) < 0.8, [[1.0, 0, 0]], [[0, 1.0, 0]])
    one = unit(cross(N, first))
    two = cross(N, one)
    size = np.diff(ring.indptr)[ids]
    I, J, W, now = [], [], [], np.zeros((n, 3))
    for k in np.unique(size):
        v = ids[size == k]
        if k < 5:
            continue
        near = ring.indices[ring.indptr[v][:, None] + np.arange(k)]
        d = X[near] - X[v][:, None]
        x, y, h = ((d * f[v][:, None]).sum(2) for f in (one, two, N))
        far = np.sqrt((x**2 + y**2).mean(1))[:, None]
        x, y = x / far, y / far
        w = 1 / np.maximum(x**2 + y**2, 0.05)
        A = np.stack([x, y, x * x / 2, x * y, y * y / 2], 2)
        M = np.einsum("vki,vk,vkj->vij", A, w, A) + np.eye(5) * 1e-7
        R = np.linalg.solve(M, np.einsum("vki,vk->vik", A, w))[:, 2:] / far[:, :, None] ** 2  # v x 3 x k
        now[v] = np.einsum("vik,vk->vi", R, h)
        lean_ = np.einsum("vkc,vc->vk", N[near], N[v])  # a neighbour moves along its own way out
        for c in range(3):
            I += [np.repeat(3 * v + c, k), 3 * v + c]
            J += [near.ravel(), v]
            W += [(R[:, c] * lean_).ravel(), -R[:, c].sum(1)]
    return csr_matrix((np.concatenate(W), (np.concatenate(I), np.concatenate(J))), (3 * n, n)), now, one, two


def change(i, j, w, N, one, two, n):
    """Differences of the bends of neighbours, each pair told in one frame. The frame is carried over from one to the other without turning, so a cylinder has none"""
    axis = cross(N[j], N[i])
    c = (N[i] * N[j]).sum(1)
    carry = lambda t: t * c[:, None] + cross(axis, t) + axis * ((axis * t).sum(1) / (1 + np.maximum(c, -0.9)))[:, None]
    t = carry(one[j])
    x, y = (t * one[i]).sum(1), (t * two[i]).sum(1)
    size = np.hypot(x, y) + 1e-12
    x, y = x / size, y / size
    r2 = np.sqrt(2.0)
    e = np.arange(len(i))
    # one[j] = x one + y two, two[j] = -y one + x two
    turn = [[x * x, -2 * x * y, y * y], [x * y, x * x - y * y, -x * y], [y * y, 2 * x * y, x * x]]
    I, J, W = [], [], []
    for a in range(3):
        k = w * (r2 if a == 1 else 1)
        I.append(3 * e + a), J.append(3 * i + a), W.append(k)
        for b in range(3):
            I.append(3 * e + a), J.append(3 * j + b), W.append(-k * turn[a][b])
    return csr_matrix((np.concatenate(W), (np.concatenate(I), np.concatenate(J))), (3 * len(i), 3 * n))


def halves(A, P, least=48):
    """An order for the points in which a big calm system is solved quickly: cut the car in two, first the one half, then the other, then what lies between"""
    A = A.tocsr()
    A.sort_indices()
    out, todo = [], [np.arange(len(P))]
    side = np.zeros(len(P), np.int8)
    while todo:
        ids = todo.pop()
        if len(ids) <= least:
            out.append(ids)
            continue
        c = int(np.argmax(np.ptp(P[ids], axis=0)))
        x = P[ids, c]
        far = ids[x > np.median(x)]
        if not len(far) or len(far) == len(ids):
            out.append(ids)
            continue
        side[far] = 1
        near = ids[side[ids] == 0]
        at = A.indptr[near]
        n = A.indptr[near + 1] - at
        to = A.indices[np.repeat(at - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())]
        touch = np.zeros(len(near), bool)
        touch[np.repeat(np.arange(len(near)), n)[side[to] == 1]] = True
        side[far] = 0
        out.append(near[touch])
        todo += [near[~touch], far]
    return np.concatenate(out[::-1])


def solve(A, y, P):
    """A symmetric system whose unknowns lie at P"""
    A = A.tocsr()
    o = halves(A, P)
    x = np.empty_like(y)
    x[o] = splu(A[o][:, o].tocsc(), permc_spec="NATURAL", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True)).solve(y[o])
    return x


def trim(X, q, cut, rim, skip=None, inner=12.0, outer=48.0, most=4.0):
    """Edges that lie on their sheet. -> X, how far each point went

    A panel is pressed as one calm sheet and cut afterwards, so its edge lies on that sheet. Here the edge was a line of its own, known to a pixel across but not in depth, and the sheet was made to
    pass through it: where the line is a millimetre or two off the metal curls up along it. So the metal from inner to outer mm off the edge says where the edge lies, and what is closer than that follows.
    More than most mm is no error of depth but a shape, and stays. So does the edge of a narrow strip, and of metal that is not calm itself"""
    n, N = len(X), healthy(X, q, rings=6)
    e, _ = graph(q, n)
    e = e[~cut[e].any(1)]
    lump = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), False)[1]
    # a point on an edge belongs to the sheet beside it. Between two sheets it stays
    pairs = np.vstack([q[:, [a, b]] for a in range(4) for b in range(4) if a != b])
    pairs = pairs[cut[pairs[:, 0]] & ~cut[pairs[:, 1]]]
    low, high = np.full(n, n), np.full(n, -1)
    np.minimum.at(low, pairs[:, 0], lump[pairs[:, 1]])
    np.maximum.at(high, pairs[:, 0], lump[pairs[:, 1]])
    sheet = np.where(cut, np.where(low == high, low, -1), lump)
    rim = rim & (sheet >= 0)
    gone = np.zeros(n)
    if not rim.any():
        return X, gone
    d = cKDTree(X[rim]).query(X, distance_upper_bound=2 * inner)[0]
    todo = np.flatnonzero((d < 2 * inner) & (sheet >= 0) & (~cut | rim) & (True if skip is None else ~skip))
    wide = width(X, cut)
    firm = np.flatnonzero(~cut & (d >= inner))
    tree = cKDTree(X[firm])
    for v in todo.tolist():
        near = firm[np.array(tree.query_ball_point(X[v], outer), int)]
        near = near[(sheet[near] == sheet[v]) & (N[near] @ N[v] > 0.7)]
        if len(near) < 14 or np.median(wide[near]) < 90:
            continue
        a = unit(cross(N[v], [1.0, 0, 0] if abs(N[v, 0]) < 0.8 else [0, 1.0, 0]))
        b, off = cross(N[v], a), X[near] - X[v]
        x, y, h = off @ a / outer, off @ b / outer, off @ N[v]
        if min(np.ptp(x), np.ptp(y)) < 0.4:
            continue
        w = 1 / (0.15 + x * x + y * y)
        A = np.stack([np.ones(len(x)), x, y, x * x, x * y, y * y], 1)
        held = np.diag([0, 0, 0, 1, 1, 1]) * 0.02 * w.sum()  # a bend is believed only as far as the points tell it. That costs a quarter of a millimetre on a strong crown and saves many wild guesses
        c = np.linalg.solve((A * w[:, None]).T @ A + held, (A * w[:, None]).T @ h)
        rough = np.sqrt((w * (h - A @ c) ** 2).sum() / w.sum())
        gone[v] = c[0] * np.clip((0.5 - rough) / 0.3, 0, 1) * np.clip((1.5 * most - abs(c[0])) / (0.5 * most), 0, 1) * np.clip((2 * inner - d[v]) / inner, 0, 1)
    return X + gone[:, None] * N, gone


def width(X, cut, most=150.0, near=48):
    """How wide the sheet is at each point, from the nearest edge to the one on the other side of it. Wide sheets count as most"""
    out, ids, edge = np.full(len(X), most), np.flatnonzero(~cut), np.flatnonzero(cut)
    if len(edge) < 2 or not len(ids):
        return out
    tree = cKDTree(X[edge])
    d, i = tree.query(X[ids], k=min(near, len(edge)), distance_upper_bound=most)
    ok = np.isfinite(d)
    j = tree.query(X[edge], k=min(3, len(edge)))[1]
    run = unit(X[edge[j[:, -1]]] - X[edge])  # how each edge runs. Only one that lies square across is the other side, not the next one around a corner
    i = np.where(ok, i, 0)
    way = unit(X[edge[i]] - X[ids][:, None])
    square = np.abs((way * run[i]).sum(2)) < 0.4
    across = np.where(ok & square & ((way * way[:, :1]).sum(2) < -0.7), d, np.inf).min(1)
    out[ids] = np.minimum(np.where(ok[:, 0], d[:, 0], most) + across, most)
    return out


def press(X, q, cut, same=None, reach=REACH, most=6.0, firm=None, hold=None, turns=(), runs=(), pairs=(), start=None):
    """X with every point moved along its own way out so that the bend changes calmly. -> X, how far each point went, what became of the turns

    cut: points on an edge. The sheet does not bend across them, but they are no rock: a line is seen in photos to a pixel and its depth is the least known thing about it.
    Where a line would pull a dent into the sheet, the line gives way a little instead (firm: how much each point resists, in mm of metal beside it).
    hold: factor per point on how firmly the sheet keeps the form it came with.
    same: (point, its mirror image) across the middle.
    runs: (points in order along each line, how stiff), so a line that gives way stays one calm curve. An edge the eye sees against a dark gap is stiffer than a crease.
    pairs: (point on the rim of one part, two points on the rim of its neighbour, share of the first): both rims go together.
    turns: (points on a line, their neighbours on one side, on the other, signed degrees, mm of line each stands for[, direction[, which side gives]]). A character line is as
    strong as the angle its two sheets meet at, so the sheets lean towards the line until they do. Farther off they stay where the photos have them.
    start: where the points were before an earlier round. hold, firm, runs and most count from there, so rounds come closer to the answer and do not drift"""
    n = len(X)
    N = lean(X, q)
    L, K, mass = stiffness(X, q)
    index = np.arange(n)
    if same is not None and len(same):
        index[same[:, 0]] = same[:, 1]
    own = index == np.arange(n)
    f = np.flatnonzero(own)
    at = np.full(n, -1)
    at[f] = np.arange(len(f))
    put = csr_matrix((np.ones(n), (np.arange(n), at[index])), (n, len(f)))
    half = own & ~cut  # the bend is asked once, on one half
    B, S0, one, two = bends(X, q, N, np.flatnonzero(~cut))
    B = B @ put
    Kc = K.tocoo()
    keep = ~cut[Kc.row] & ~cut[Kc.col] & (Kc.row < Kc.col) & (own[Kc.row] | own[Kc.col])
    i, j, w = Kc.row[keep], Kc.col[keep], np.sqrt(Kc.data[keep])
    D = change(i, j, w, N, one, two, n)
    G, g = D @ B, D @ S0.ravel()
    e, _ = graph(q, n)
    e = e[~cut[e].any(1)]
    count, lump = connected_components(coo_matrix((np.ones(len(e)), (index[e[:, 0]], index[e[:, 1]])), (n, n)), False)
    area = np.bincount(lump, np.where(half, mass, 0), count)
    size = np.sqrt(area)[lump]  # a small sheet has only small ripples
    # The same bend all over costs nothing, so a strip of 15 mm between two edges would curl up like a gutter. The narrower it is, the flatter it lies
    wide = width(X, cut)
    m = np.repeat(np.where(half, mass, 0) / np.clip(3.5 * wide * np.maximum(wide / 60, 1), 40.0, 900.0) ** 2, 3)
    r = np.where(cut, reach, np.clip(0.35 * size, 8.0, reach))
    k = mass * (1 if hold is None else hold) / r**6 + (0 if firm is None else firm / reach**6)
    A_ = G.T @ G + B.T @ diags(m) @ B + diags(k[f])
    y = -(G.T @ g) - B.T @ (m * S0.ravel())
    gone = np.zeros(n) if start is None else ((X - start) * N).sum(1)
    gone = np.bincount(index, gone, n) / np.maximum(np.bincount(index, minlength=n), 1)
    y = y - k[f] * gone[f]

    def also(S, W, rest):
        nonlocal A_, y
        S = S @ put
        A_ = A_ + S.T @ diags(W) @ S
        y = y + S.T @ (W * rest)
        return S

    row_ = lambda ids: np.arange(len(ids))
    for run, stiff in runs:  # third differences: a line may shift or tilt or bow, it may not wriggle
        if len(run) < 4:
            continue
        s = np.linalg.norm(np.diff(X[run], axis=0), axis=1)
        h = np.maximum((s[:-2] + s[1:-1] + s[2:]) / 3, 1.0)
        t = [run[c : len(run) - 3 + c] for c in range(4)]
        S = csr_matrix((np.repeat([-1.0, 3.0, -3.0, 1.0], len(h)), (np.tile(np.arange(len(h)), 4), np.concatenate(t))), (len(h), n))
        also(S, 60.0 * stiff / h**5, -(S @ gone))
    if len(pairs):
        v, a, b, x = (np.asarray(c) for c in zip(*pairs))
        v, a, b = v.astype(int), a.astype(int), b.astype(int)
        S = csr_matrix((np.r_[np.ones(len(v)), -x, x - 1], (np.tile(np.arange(len(v)), 3), np.r_[v, a, b])), (len(v), n))
        also(S, np.full(len(v), 2e5 / reach**6), np.zeros(len(v)))
    told, rows_ = dict(before=[], asked=[], after=[]), []
    for v, one, two, goal, piece, *direction in turns:
        gives = np.ones((2, len(v)))  # which of the two sheets leans until the turn is there
        if len(direction) == 2:
            *direction, gives = direction
        da, db = X[one] - X[v], X[two] - X[v]
        ha, hb = np.linalg.norm(da, axis=1), np.linalg.norm(db, axis=1)
        up = unit(N[one] + N[two])
        now = -(np.arcsin(np.clip((da * up).sum(1) / ha, -1, 1)) + np.arcsin(np.clip((db * up).sum(1) / hb, -1, 1)))  # a ridge turns more than 0, a hollow less
        # Native goals are signed. A separate ridge/hollow sign applies to the
        # magnitude only, even when a caller has already signed the profile.
        want = np.broadcast_to(np.radians(goal), now.shape)
        if not np.isfinite(want).all():
            raise ValueError("Nonfinite turn_deg in turn constraint")
        if direction:
            sign = np.broadcast_to(direction[0], now.shape)
            if len(direction) != 1 or not np.isin(sign, (-1, 0, 1)).all():
                raise ValueError("Invalid turn_sign in turn constraint")
            if ((sign > 0) & (want < 0)).any():
                raise ValueError("Negative turn_deg conflicts with a ridge")
            want = np.where(sign, sign * np.abs(want), want)
        W = 60.0 * piece / r[one] ** 3
        S = csr_matrix((np.r_[gives[0] / ha, gives[1] / hb, -gives[0] / ha - gives[1] / hb], (np.tile(row_(v), 3), np.r_[one, two, v])), (len(v), n))
        rows_.append((also(S, W, now - want), now, want))
    u = solve(A_, y, X[f]) + gone[f]
    most = np.broadcast_to(np.asarray(most, float), (n,))[f]
    far = np.abs(u) - 0.6 * most  # free for the most part of its way, then ever harder
    u = np.where(far < 0, u, np.sign(u) * (0.6 * most + 0.4 * most * np.tanh(far / (0.4 * most))))
    u = u - gone[f]
    for S, now, want in rows_:
        told["before"].append(np.degrees(now)), told["asked"].append(np.degrees(want)), told["after"].append(np.degrees(now - S @ u))
    move = put @ u
    return X + move[:, None] * N, move, told


def beyond(X, N, i, J, seg, reach):
    """Which of the points J[k] cannot be seen from point i[k] along the sheet, because an edge crosses the straight way to them. seg: pairs of points along the edges"""
    if not len(seg):
        return np.zeros(J.shape, bool)
    m, x = N[i], X[i]
    t = unit(cross(m, np.where(np.abs(m[:, :1]) < 0.8, [[1.0, 0, 0]], [[0, 1.0, 0]])))
    s = cross(m, t)
    flat = lambda Y: np.stack([((Y - x[:, None]) * t[:, None]).sum(2), ((Y - x[:, None]) * s[:, None]).sum(2)], 2)
    k = min(48, len(seg))
    near = cKDTree(X[seg].mean(1)).query(x, k, distance_upper_bound=reach)[1].reshape(len(i), k)
    there = near < len(seg)
    near = np.where(there, near, 0)
    A, B, C = flat(X[seg[near, 0]]), flat(X[seg[near, 1]]), flat(X[J])
    turn = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    far = turn(B - A, -A)[:, None]  # on which side of the edge the point itself lies
    other = turn((B - A)[:, None], C[:, :, None] - A[:, None])
    a, b = turn(C[:, :, None], A[:, None]), turn(C[:, :, None], B[:, None])
    return ((far * other < 0) & (a * b <= 0) & there[:, None]).any(2)


def waves(X, q, cut, span=30.0, most=36):
    """Degrees by which the light leaves a steady bend around each point: how far the ways the metal faces within so many mm are from changing evenly.
    0 for a sheet, a cylinder or a ball, however strongly they bend. Another sheet beyond an edge has no say"""
    n, N = len(X), lean(X, q)
    e, _ = graph(q, n)
    seg = e[cut[e].all(1)]
    reach = float(np.percentile(np.linalg.norm(X[seg[:, 0]] - X[seg[:, 1]], axis=1), 95)) if len(seg) else 0.0
    e = e[~cut[e].any(1)]
    lump = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), False)[1]
    ids = np.flatnonzero(~cut)
    tree, pick = cKDTree(X[ids]), np.random.default_rng(1)
    out = np.zeros(n)
    for part in np.array_split(ids, max(1, len(ids) // 6000)):
        near = tree.query_ball_point(X[part], span)
        J, ok = np.zeros((len(part), most), int), np.zeros((len(part), most), bool)
        for i, found in enumerate(near):
            found = ids[np.array(found, int)]
            found = found[(lump[found] == lump[part[i]]) & (N[found] @ N[part[i]] > 0.88)]
            if len(found) > most:
                found = pick.choice(found, most, False)
            J[i, : len(found)], ok[i, : len(found)] = found, True
        out[part] = _unsteady(X, N, part, J, ok, span)
        k = np.flatnonzero(out[part] > 1.0)  # around the end of an edge the sheets on its two sides are one. Yet what lies beyond the edge has no say
        if len(k):
            hidden = beyond(X, N, part[k], J[k], seg, span + reach) & ok[k]
            k, hidden = k[hidden.any(1)], hidden[hidden.any(1)]
            seen = ok[k] & ~hidden
            k, seen = k[seen.sum(1) >= 9], seen[seen.sum(1) >= 9]
            if len(k):
                out[part[k]] = np.minimum(out[part[k]], _unsteady(X, N, part[k], J[k], seen, span))
    return out


def _unsteady(X, N, at, J, ok, span):
    d = X[J] - X[at][:, None]
    m = N[at]
    t = unit(cross(m, np.where(np.abs(m[:, :1]) < 0.8, [[1.0, 0, 0]], [[0, 1.0, 0]])))
    A = np.stack([np.ones(J.shape), (d * t[:, None]).sum(2) / span, (d * cross(m, t)[:, None]).sum(2) / span], 2) * ok[..., None]
    Y = N[J] * ok[..., None]
    C = np.linalg.solve(np.einsum("nki,nkj->nij", A, A) + np.eye(3) * 1e-6, np.einsum("nki,nkj->nij", A, Y))
    rest = np.linalg.norm(Y - A @ C, axis=2)
    return np.degrees(np.sqrt((rest**2).sum(1) / np.maximum(ok.sum(1), 1)))


def rings(X, q, cut, least=0.4, sizes=(20.0, 220.0), ways=4):
    """Blotches: places where the way the metal faces has a top or a bottom of its own amid the sheet, so that every light over it closes to a ring there.
    -> for each point how deep in degrees the ring is that it lies in, 0 outside

    A sheet with a crown, a hollow or a saddle has none of these, however strongly it bends: the light runs over it from edge to edge. The measure is how far one must go down
    from the top until the sheet is open again, to its edge or to a higher top. Rings wider than the greatest size are shapes that somebody drew, smaller ones than the least are ripples and counted as those"""
    n, N = len(X), lean(X, q)
    e, _ = graph(q, n)
    e = e[~cut[e].any(1)]
    A = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr()
    U = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(2):
        N = np.where(cut[:, None], N, unit((N + U @ N) / 2))
    lump, mass = connected_components(A, False)[1], stiffness(X, q)[2]
    edge = np.bincount(q.ravel(), minlength=n) < 4
    edge[q[cut[q].any(1)]] = True
    whole = unit(np.stack([np.bincount(lump, N[:, c] * mass) for c in range(3)], 1))[lump]
    a = np.where(np.abs(whole[:, 2:]) < 0.8, [[0, 0, 1.0]], [[1.0, 0, 0]])
    one = unit(a - (a * whole).sum(1)[:, None] * whole)
    two = cross(whole, one)
    first, to, open_at, size, ids, depth = A.indptr.tolist(), A.indices.tolist(), edge.tolist(), mass.tolist(), np.flatnonzero(~cut), np.zeros(n)
    for turn in range(ways):
        t = np.pi * turn / ways
        tilt = np.degrees(np.arcsin(np.clip((N * (np.cos(t) * one + np.sin(t) * two)).sum(1), -1, 1)))
        for f in (tilt, -tilt):
            height, up, top, area, members = f.tolist(), [-1] * n, {}, {}, {}
            for i in ids[np.argsort(-f[ids])].tolist():  # the water falls, islands rise and grow together
                near = set()
                for j in to[first[i] : first[i + 1]]:
                    if up[j] >= 0:
                        while up[j] != j:
                            up[j] = up[up[j]]
                            j = up[j]
                        near.add(j)
                if not near:
                    up[i], top[i], area[i], members[i] = i, np.inf if open_at[i] else height[i], size[i], [i]
                    continue
                main = max(near, key=top.get)
                shore = open_at[i] or top[main] == np.inf
                for j in near:
                    d = top[j] - height[i]
                    if (j != main or shore) and least < d < np.inf and sizes[0] < area[j] ** 0.5 < sizes[1]:
                        m = np.array(members[j])
                        depth[m] = np.maximum(depth[m], d)
                for j in near - {main}:
                    up[j] = main
                    area[main] += area[j]
                    if len(members[j]) > len(members[main]):
                        members[main], members[j] = members[j], members[main]
                    members[main] += members.pop(j)
                up[i] = main
                area[main] += size[i]
                members[main].append(i)
                if shore:
                    top[main] = np.inf
    return depth


def places(X, value, limit, names=None, apart=70.0, most=40):
    """The worst places, one row each"""
    at = np.flatnonzero(value > limit)
    at, rows = at[np.argsort(-value[at])], []
    while len(at) and len(rows) < most:
        i = at[0]
        near = np.linalg.norm(X[at] - X[i], axis=1) < apart
        rows.append(dict(at_mm=X[i].round().astype(int).tolist(), deg=round(float(value[i]), 1), points=int(near.sum()), **({} if names is None else dict(panel=str(names[i])))))
        at = at[~near]
    return rows


def seams(q):
    """Every edge between two squares -> its two points, the one square, the other"""
    e = np.sort(np.vstack([q[:, [i, (i + 1) % 4]] for i in range(4)]), 1)
    f = np.tile(np.arange(len(q)), 4)
    o = np.lexsort((e[:, 1], e[:, 0]))
    e, f = e[o], f[o]
    k = np.flatnonzero((e[1:] == e[:-1]).all(1))
    return e[k], f[k], f[k + 1]


def nicks(X, q, line, S, least=25.0):
    """Degrees by which the metal turns at every edge where it should not, else 0. line: points on drawn creases.

    A crease turns along its line, and here about as much as a little farther on. What turns any other way, far more than the crease beside it, or folds back over itself is a nick:
    the narrow rows beside a crease that were pushed over their neighbours, a fan of squares that ends right on a line. A few mm each, and every light catches on them"""
    e, a, b = S
    p, turn = X[q], np.zeros(len(e))
    n = cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    turn = np.degrees(np.arccos(np.clip((n[a] * n[b]).sum(1), -1, 1)))
    k = np.flatnonzero(turn > 3)
    out = np.zeros(len(e))
    if not len(k):
        return out
    m, w = X[e[k]].mean(1), unit(X[e[k, 1]] - X[e[k, 0]])
    g = e[line[e].all(1)]
    beside = np.zeros(len(k), bool)
    if len(g):
        d, i = cKDTree(X[g].mean(1)).query(m)
        beside = (d < 25) & (np.abs((w * unit(X[g[i, 1]] - X[g[i, 0]])).sum(1)) > 0.9)
    sharp = (turn[k] > least) & ~line[e[k]].all(1)
    out[k[sharp & ~beside]] = turn[k[sharp & ~beside]]
    j, c = np.flatnonzero(sharp & beside), np.flatnonzero(beside)
    if len(j):
        d, i = cKDTree(m[c]).query(m[j], np.arange(1, min(80, len(c)) + 1), distance_upper_bound=45.0)
        usual = most_of(np.where(np.isfinite(d), np.append(turn[k[c]], np.nan)[i], np.nan), 0.85)  # a row that turns as much all along is the crease itself
        odd = (turn[k[j]] > 140) | (turn[k[j]] > np.maximum(least, 1.5 * usual))
        out[k[j[odd]]] = turn[k[j[odd]]]
    return out


def hollows(X, q, panel, which, step=20.0, rim=30.0):
    """A roof is pressed and a pane is bent to one bowl. How far each of these sheets sinks below a straight edge laid across it, along it and slantwise, away from its rolled rim.
    Waves this long pass under the nose of everything that looks at 30 mm at a time. -> panel, mm, where, how long the straight edge is there"""
    panel, out = np.array([str(p).split("~")[0].split(".")[0] for p in panel]), []
    for name in which:
        f = q[panel == name]
        if len(f) < 20:
            continue
        P = X[np.unique(f)]
        n = cross(X[f[:, 2]] - X[f[:, 0]], X[f[:, 3]] - X[f[:, 1]]).sum(0)
        if np.abs(P[:, 1]).min() < 2:  # it runs over the middle of the car
            P, n = np.vstack([P[P[:, 1] >= -0.1], P[P[:, 1] >= -0.1] * [1, -1, 1]]), n * [1, 0, 1]
        n /= np.linalg.norm(n) + 1e-12
        c, u = P.mean(0), np.linalg.svd(P - P.mean(0), full_matrices=False)[2][0]
        u = unit((u - (u @ n) * n)[None])[0]
        v = cross(n, u)
        T, h = np.stack([(P - c) @ u, (P - c) @ v], 1), (P - c) @ n
        a, b = (np.arange(T[:, k].min() + rim, T[:, k].max() - rim, step) for k in (0, 1))
        if len(a) < 5 or len(b) < 5:
            continue
        G = np.stack(np.meshgrid(a, b, indexing="ij"), -1)
        H = LinearNDInterpolator(T, h)(G)
        e, times = edges(f, True)
        edge = X[np.unique(e[times == 1])]
        edge = edge[np.abs(edge[:, 1]) > 2] if np.abs(P[:, 1]).min() < 2 else edge
        edge = np.vstack([edge, edge * [1, -1, 1]]) if np.abs(P[:, 1]).min() < 2 else edge
        edge = np.stack([(edge - c) @ u, (edge - c) @ v], 1)
        H[(cKDTree(edge).query(G.reshape(-1, 2))[0] < rim).reshape(H.shape)] = np.nan
        worst = (0.0, None, 0.0)
        ways = [[(i, j) for j in range(len(b))] for i in range(len(a))] + [[(i, j) for i in range(len(a))] for j in range(len(b))]
        ways += [[(i, i + k) for i in range(len(a)) if 0 <= i + k < len(b)] for k in range(-len(a) + 5, len(b) - 4)] + [[(i, k - i) for i in range(len(a)) if 0 <= k - i < len(b)] for k in range(4, len(a) + len(b) - 5)]
        for way in ways:
            I, J = np.array(way).T
            z = H[I, J]
            ok = np.isfinite(z)
            if ok.sum() < 5:
                continue
            t, z = np.linalg.norm(G[I, J][ok] - G[I, J][ok][0], axis=1), z[ok]
            top = []
            for p in zip(t, z):  # the straight edge rests on what stands highest
                while len(top) > 1 and (top[-1][0] - top[-2][0]) * (p[1] - top[-2][1]) >= (top[-1][1] - top[-2][1]) * (p[0] - top[-2][0]):
                    top.pop()
                top.append(p)
            top = np.array(top)
            deep = np.interp(t, *top.T) - z
            k = int(deep.argmax())
            if deep[k] > worst[0]:
                j = np.searchsorted(top[:, 0], t[k])
                worst = (float(deep[k]), G[I, J][ok][k], float(top[min(j, len(top) - 1), 0] - top[max(j - 1, 0), 0]))
        if worst[1] is not None:
            i = cKDTree(T).query(worst[1])[1]
            out.append(dict(panel=name, mm=round(worst[0], 2), at_mm=(P[i] * [1, np.sign(P[i, 1]) or 1, 1]).round().astype(int).tolist(), over_mm=round(worst[2])))
    return sorted(out, key=lambda r: -r["mm"])


def on_to(P, X, q, most=14):
    """The nearest place on a sheet of squares for each point -> places, how far"""
    t = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    a, b, c = (X[t[:, i]] for i in range(3))
    k = min(most, len(t))
    i = cKDTree((a + b + c) / 3).query(P, k)[1].reshape(len(P), k)
    p, A, B, C = P[:, None], a[i], b[i], c[i]
    n = unit(cross(B - A, C - A))
    r = p - ((p - A) * n).sum(2, keepdims=True) * n
    within = lambda U, V: (cross(V - U, r - U) * n).sum(2) >= 0

    def side(U, V):
        d = V - U
        return U + np.clip(((p - U) * d).sum(2) / np.maximum((d * d).sum(2), 1e-12), 0, 1)[..., None] * d

    inside = within(A, B) & within(B, C) & within(C, A)
    K = np.stack([side(A, B), side(B, C), side(C, A), np.where(inside[..., None], r, 1e9)], 2).reshape(len(P), -1, 3)
    d = np.linalg.norm(K - p, axis=2)
    j = d.argmin(1)
    return K[np.arange(len(P)), j], d[np.arange(len(P)), j]


def sheets_of(q, cut, own=None):
    """Which sheet each square belongs to: squares hang together over every edge that is no crease. cut: edges (pairs of points) where one sheet ends"""
    S = seams(q)
    n = int(q.max()) + 1
    key = lambda e: np.sort(np.asarray(e, np.int64).reshape(-1, 2), 1) @ np.array([n, 1])
    k = ~np.isin(key(S[0]), key(cut)) if len(cut) else np.ones(len(S[0]), bool)
    return connected_components(coo_matrix((np.ones(k.sum()), (S[1][k], S[2][k])), (len(q), len(q))), False)[1]


def glide(P, X, q, sheet, keep, least=1e-4):
    """Points that were slid along the metal lie in it again. P: where they are now, X: where they were, q: squares, sheet: which sheet each square belongs to, see sheets_of, keep: points that stay as they are.

    A point that is slid by a few mm goes straight on, and the metal does not: on a radius of 60 mm it stands 0.8 mm out after 10 mm. Its neighbour was slid less, and so each row of a net
    came out of the sheet in its own way. That is what streaks and crumples beside a corner are made of. The place on the old squares is taken with the ways of their corners, so that no flat facet shows through"""
    out, go = P.copy(), (np.linalg.norm(P - X, axis=1) > least) & ~keep
    order = np.argsort(sheet, kind="stable")
    for f in np.split(order, np.flatnonzero(np.diff(sheet[order])) + 1):
        ids, small = np.unique(q[f], return_inverse=True)
        small = small.reshape(-1, 4)
        move = np.flatnonzero(go[ids])
        if not len(move):
            continue
        S, p = X[ids], X[ids][small]
        n = cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
        N = np.zeros_like(S)
        for c in range(4):
            np.add.at(N, small[:, c], n)
        N = unit(N)
        near = np.zeros(len(ids), bool)
        near[move] = True
        ask = near[small].any(1)
        for _ in range(4):
            near[small[ask]] = True
            ask = near[small].any(1)
        t = np.vstack([small[ask][:, [0, 1, 2]], small[ask][:, [0, 2, 3]]])
        K = on_to(P[ids[move]], S, small[ask])[0]
        k = min(6, len(t))
        i = cKDTree(S[t].mean(1)).query(K, k)[1].reshape(len(K), k)
        A, B, C = (S[t[i, c]] for c in range(3))
        u, v, w = B - A, C - A, K[:, None] - A
        uu, uv, vv, wu, wv = ((x * y).sum(2) for x, y in ((u, u), (u, v), (v, v), (w, u), (w, v)))
        size = np.maximum(uu * vv - uv**2, 1e-12)
        b, c = (vv * wu - uv * wv) / size, (uu * wv - uv * wu) / size
        W = np.stack([1 - b - c, b, c], 2)
        flat = np.linalg.norm((W[..., None] * S[t[i]]).sum(2) - K[:, None], axis=2)
        best = (np.maximum(-W.min(2), 0) * 10 + flat).argmin(1)
        r = np.arange(len(K))
        W, T = np.clip(W[r, best], 0, 1), t[i[r, best]]
        W /= W.sum(1, keepdims=True)
        far = ((K[:, None] - S[T]) * N[T]).sum(2)  # how far each corner's own plane lies off: the metal bends towards all three (Boubekeur and Alexa, Phong tessellation)
        round_ = K - ((W * far)[..., None] * N[T]).sum(1)
        out[ids[move]] = K + 0.5 * (round_ - K)  # half of it is the arc through both ends
    return out


def swayed(X, Y, q, line, S, clear=8.0, crease=5.0):
    """By how many degrees does the sheet from X to Y face another way beside what was broken? Told on its squares farther than `clear` mm from any nick and `crease` mm from the creases, 95 of 100 below it.
    Metal that lies back over itself is no metal: where that is to be cured nothing beside it counts, and it is 0"""
    now = nicks(X, q, line, S)
    if now.max(initial=0) > 90:
        return 0.0
    moved = (np.linalg.norm(Y - X, axis=1) > 0.05)[q].any(1)
    bad = X[S[0][now > 0]].mean(1)
    f = np.flatnonzero(moved)
    for from_, far in ((bad, clear), (X[line], crease)):
        if len(from_) and len(f):
            f = f[cKDTree(from_).query(Y[q[f]].mean(1))[0] > far]
    if not len(f):
        return 0.0
    way = lambda P: unit(cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]))
    d, i = cKDTree(X[q].mean(1)).query(Y[q[f]].mean(1), 4)
    was = unit((way(X[q])[i] / (d + 0.5)[..., None]).sum(1))
    return float(np.percentile(np.degrees(np.arccos(np.clip((was * way(Y[q[f]])).sum(1), -1, 1))), 95))


def heal(X, q, hard, line, apart=15.0, reach=75.0, rim=None):
    """Lays the sheet anew around every nick, place by place. rim: of the hard points those that are no crease, like the edge of a panel. With it the places that are left after that are melted, see _melt. -> X, degrees of the nicks that are left per edge, the edges, how many edges before and after"""
    X, S, was = X.copy(), seams(q), X
    now = nicks(X, q, line, S)
    told = [int((now > 0).sum())]
    for turn in range(3 if rim is None else 5):
        melt = turn > 2 or (rim is not None and turn > 0 and told[-1] == told[-2])
        k = np.flatnonzero(now > 0)
        if not len(k):
            break
        m = X[S[0][k]].mean(1)
        e = cKDTree(m).query_pairs(apart, output_type="ndarray")
        of = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(k), len(k))), False)[1]
        c, moved = X[q].mean(1), 0
        for place in range(of.max() + 1):
            at = m[of == place]
            f = np.flatnonzero((np.abs(c - at.mean(0)) < reach + np.ptp(at, axis=0) / 2 + 1).all(1))
            f = f[cKDTree(at).query(c[f])[0] < reach]
            if len(f) < 12:
                continue
            ids, small = np.unique(q[f], return_inverse=True)
            small = small.reshape(-1, 4)
            e_, count = edges(small, True)
            edge = np.zeros(len(ids), bool)
            edge[e_[count == 1]] = True
            new = _melt(X[ids], small, rim[ids] | edge, line[ids], was[ids], at, apart) if melt else _heal(X[ids], small, hard[ids] | edge, line[ids], was[ids], at, apart, line[ids] & ~edge)
            if new is not None:
                X[ids], moved = new, moved + 1
        now = nicks(X, q, line, S)
        told.append(int((now > 0).sum()))
        if not moved and (rim is None or melt):
            break
    return X, now, S, told


def _heal(X, q, hard, line, was, at, apart, free_line, most=2.5):
    """One place: a few rows on one side of the crease, smooth into what lies around, without passing over a line. Where that does not do, the points of the crease itself are crowded:
    then they are spread along it, and both sides are laid anew. The best of all tries is taken if it is much better than before and lies within most mm of where the metal was, else None"""
    n, S = len(X), seams(q)
    e, A = graph(q, n)
    A = A.tocsr()
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    L = (diags(1 / deg) @ A - identity(n)).tocsr()
    g = e[line[e].all(1)]
    B = coo_matrix((np.ones(2 * len(g)), (np.r_[g[:, 0], g[:, 1]], np.r_[g[:, 1], g[:, 0]])), (n, n)).tocsr()  # the creases alone
    glide = free_line & (np.asarray(B.sum(1)).ravel() == 2)  # corners and ends stay
    now = nicks(X, q, line, S)
    here = (now > 0) & (cKDTree(at).query(X[S[0]].mean(1))[0] < apart)
    before, best = now.sum(), (0.7 * now.sum(), None)  # all of them count, also those that a try makes farther on
    if not here.any():
        return None
    beside = line.copy()  # the narrow rows along a crease carry its roll. They are touched right at the nick only, or a clean edge gets ragged
    for _ in range(2):
        beside |= (A @ beside.astype(float)) > 0
    beside &= cKDTree(at).query(X)[0] > 6.0
    for slide in (0, 1):
        for wide in (1, 2, 3, 4, 6, 8):
            zone = np.zeros(n, bool)
            zone[q[S[1][here]]] = zone[q[S[2][here]]] = True
            wall = (hard & ~line) | (line & ~glide) if slide else hard
            for _ in range(wide):
                zone |= ((A @ (zone & ~wall).astype(float)) > 0) & ~beside
            zone &= ~beside
            free, V0 = np.flatnonzero(zone & ~hard), X.copy()
            slid = np.flatnonzero(zone & glide) if slide else np.zeros(0, int)
            if not len(free) or (slide and not len(slid)):
                continue
            if len(slid):
                C, rest = B[slid], np.setdiff1d(np.arange(n), slid)
                goal = splu((2.0 * identity(len(slid)) - C[:, slid] + 1e-9 * identity(len(slid))).tocsc()).solve(C[:, rest] @ X[rest])
                a, b = was[g[:, 0]], was[g[:, 1]]
                i = cKDTree((a + b) / 2).query(goal, np.arange(1, min(16, len(g)) + 1))[1]
                d = b[i] - a[i]
                K = a[i] + np.clip(((goal[:, None] - a[i]) * d).sum(2) / np.maximum((d * d).sum(2), 1e-12), 0, 1)[..., None] * d
                V0[slid] = K[np.arange(len(slid)), np.linalg.norm(K - goal[:, None], axis=2).argmin(1)]
            rows, kept = np.zeros(n, bool), np.ones(n, bool)
            rows[free], kept[free] = True, False
            rows |= ((A @ rows.astype(float)) > 0) & ~hard
            fixed = np.flatnonzero(kept)
            M = L[np.flatnonzero(rows)]
            Mf, eps = M[:, free], 1e-9 * identity(len(free))
            Y, Z = V0.copy(), V0.copy()
            Y[free] = splu((Mf.T @ Mf + eps).tocsc()).solve(-(Mf.T @ (M[:, fixed] @ V0[fixed])))
            # The same place with its points spread as evenly as can be and laid on to that sheet: it does not overshoot where narrow rows begin
            G = A[free]
            Z[free] = splu((diags(deg[free]) - G[:, free] + eps).tocsc()).solve(G[:, fixed] @ V0[fixed])
            Z[free] = on_to(Z[free], Y, q[rows[q].any(1)])[0]
            moves = np.r_[free, slid]
            for W in (Y, Z, None):
                if W is None:  # what still lies askew goes point by point to where its worst corner is best
                    W = untangle(Z, q, kept, 25)[0]
                then = nicks(W, q, line, S).sum()
                if then < best[0] and on_to(W[moves], was, q)[1].max() < most and swayed(X, W, q, line, S) < SWAY:
                    best = (then, W)
            if best[0] < 0.35 * before:  # the smallest place that does: the crease keeps its roll all around it
                return best[1]
    return best[1]


def _melt(X, q, wall, line, was, at, apart, most=4.0, reach=(18.0, 27.0, 36.0)):
    """What is left where creases meet at a slant or one runs out in a corner: three rolls in one place have no room. On a car they melt into each other there. The points of the creases are free
    here as well, for as few rows as will do and never farther than `reach` mm, or the tip of a ledge would be gone, and one calm sheet goes over the place. Only what no longer has a nick is taken"""
    n, S = len(X), seams(q)
    _, A = graph(q, n)
    A = A.tocsr()
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    L = (diags(1 / deg) @ A - identity(n)).tocsr()
    now = nicks(X, q, line, S)
    here = (now > 0) & (cKDTree(at).query(X[S[0]].mean(1))[0] < apart)
    if not here.any():
        return None
    first = np.zeros(n, bool)
    first[q[S[1][here]]] = first[q[S[2][here]]] = True
    best, away = (0.4 * now.sum(), None), cKDTree(at).query(X)[0]
    for far in reach:
        zone = first.copy()
        for _ in range(5):
            zone |= ((A @ zone.astype(float)) > 0) & (away < far)
            free = np.flatnonzero(zone & ~wall)
            if not len(free):
                continue
            rows, kept = np.zeros(n, bool), np.ones(n, bool)
            rows[free], kept[free] = True, False
            rows |= ((A @ rows.astype(float)) > 0) & ~wall
            fixed = np.flatnonzero(kept)
            M, eps = L[np.flatnonzero(rows)], 1e-9 * identity(len(free))
            Mf, Y, Z = M[:, free], X.copy(), X.copy()
            Y[free] = splu((Mf.T @ Mf + eps).tocsc()).solve(-(Mf.T @ (M[:, fixed] @ X[fixed])))
            G = A[free]
            Z[free] = splu((diags(deg[free]) - G[:, free] + eps).tocsc()).solve(G[:, fixed] @ X[fixed])
            Z[free] = on_to(Z[free], Y, q[rows[q].any(1)])[0]
            for W in (Y, Z):
                then = nicks(W, q, line, S).sum()
                if then < best[0] and on_to(W[free], was, q)[1].max() < most and swayed(X, W, q, line, S) < SWAY:
                    best = (then, W)
            if best[1] is not None and best[0] <= 0.05 * now.sum():
                return best[1]
    return best[1]


def nicked(X, q, now, S, names=None, apart=12.0):
    """The places of nicks that are left, the widest first: how far each reaches, how sharply it turns and how far the metal stands out there"""
    k = np.flatnonzero((now > 0) & (X[S[0], 1].mean(1) > 0))
    if not len(k):
        return []
    m = X[S[0][k]]
    p = X[q]
    area = np.linalg.norm(cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]), axis=1) / 2
    wide = np.minimum(area[S[1][k]], area[S[2][k]]) / np.maximum(np.linalg.norm(m[:, 1] - m[:, 0], axis=1), 1e-6)
    lift = wide * np.sin(np.radians(np.minimum(now[k], 90)))  # how far the smaller square stands out
    e = cKDTree(m.mean(1)).query_pairs(apart, output_type="ndarray")
    of = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(k), len(k))), False)[1]
    rows = []
    for c in range(of.max() + 1):
        i = np.flatnonzero(of == c)
        p = m[i].reshape(-1, 3)
        rows.append(dict(panel=str(names[S[1][k[i[0]]]]).split("~")[0] if names is not None else None, mm=round(float(np.linalg.norm(np.ptp(p, axis=0))), 1), deg=round(float(now[k[i]].max())), out_mm=round(float(lift[i].max()), 2), at_mm=np.round(p.mean(0)).astype(int).tolist()))
    return sorted(rows, key=lambda r: -r["mm"])
