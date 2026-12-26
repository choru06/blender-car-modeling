"""The sheet between the lines, ironed on the finished net: no fold, no pit, no ripple, and the shape a photo can see stays.

The cage has a point every few centimetres. Beside corners, line ends and places where rows meet it cannot do better than a ripple of a few tenths of a millimetre,
and that is what the light shows as wobbly metal. Here every point of the subdivided sheet may move along its own way out, and the bend may change as little as possible
along the sheet (the least variation of curvature, after Moreton and Sequin). Drawn lines are rails: they stay, and across them nothing is smoothed.

Concave corners need a hand of their own: the usual subdivision rules fold the sheet over there, whatever the cage looks like (Biermann, Levin and Zorin)."""

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import coo_matrix, csr_matrix, diags, identity
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu, spsolve
from scipy.spatial import cKDTree

REACH = 34.0  # mm. A ripple shorter than about six times this goes, a crown longer than that stays
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def lean(X, q, n=None):
    """Which way the metal faces at each point. Wide faces have the say"""
    a = np.cross(X[q[:, 2]] - X[q[:, 0]], X[q[:, 3]] - X[q[:, 1]])
    N = np.zeros((n or len(X), 3))
    for k in range(3):
        N[:, k] = np.bincount(q.ravel(), np.repeat(a[:, k], 4), len(N))
    return unit(N)


def folded(X, q, limit=0.35):
    """Quads that lie over their neighbours, or are twisted within themselves"""
    p = X[q]
    c = np.stack([np.cross(p[:, (i + 1) % 4] - p[:, i], p[:, (i + 3) % 4] - p[:, i]) for i in range(4)], 1)
    mean = unit(c.sum(1))
    own = (unit(c) * mean[:, None]).sum(2).min(1)
    n = len(X)
    N = np.zeros((n, 3))
    np.add.at(N, q.ravel(), np.repeat(mean, 4, 0))  # every face one vote, a flap has few
    around = unit(N[q].sum(1))
    return ((mean * around).sum(1) < limit) | (own < -0.05)


def graph(q, n):
    e = np.unique(np.sort(np.vstack([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]]), 1), axis=0)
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
    a = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]) * ~bad[:, None]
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
        k = np.stack([np.cross(c[:, :, (i + 1) % 4] - c[:, :, i], c[:, :, (i + 3) % 4] - c[:, :, i]) @ N[v] for i in range(4)], 2)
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
            t = unit(np.cross(N[v], d[0]) if np.linalg.norm(np.cross(N[v], d[0])) > 1e-9 else d[0])
            s = np.cross(N[v], t)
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
    d = (np.cross(a, b) * N[q]).sum(2)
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
    u = unit(np.cross(N[free], first))
    v = np.cross(N[free], u)
    M, start, scale = N[Q], X[free], np.zeros(n)
    np.maximum.at(scale, Q.ravel(), np.repeat(size.mean(1), 4))
    scale = scale[free]
    Y = X.copy()

    def price(z, eps):
        z = z.reshape(-1, 2) * scale[:, None]
        Y[free] = start + z[:, :1] * u + z[:, 1:] * v
        p = Y[Q]
        a, b = (np.roll(p, -1, 1) - p) / one[..., None], (np.roll(p, 1, 1) - p) / two[..., None]
        d = (np.cross(a, b) * M).sum(2)
        root = np.sqrt(d * d + eps * eps)
        x = (d + root) / 2
        top = (a * a).sum(2) + (b * b).sum(2)
        slope = top / x**2 * (1 + d / root) / 2
        ga = (2 * a / x[..., None] - slope[..., None] * np.cross(b, M)) / one[..., None]
        gb = (2 * b / x[..., None] - slope[..., None] * np.cross(M, a)) / two[..., None]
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
    area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) / 2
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
    one = unit(np.cross(N, first))
    two = np.cross(N, one)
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
    axis = np.cross(N[j], N[i])
    c = (N[i] * N[j]).sum(1)
    carry = lambda t: t * c[:, None] + np.cross(axis, t) + axis * ((axis * t).sum(1) / (1 + np.maximum(c, -0.9)))[:, None]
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
        a = unit(np.cross(N[v], [1.0, 0, 0] if abs(N[v, 0]) < 0.8 else [0, 1.0, 0]))
        b, off = np.cross(N[v], a), X[near] - X[v]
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
    turns: (points on a line, their neighbours on one side, on the other, the degrees the sheet should turn there, mm of line each stands for). A character line is as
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
    for v, one, two, goal, piece in turns:
        da, db = X[one] - X[v], X[two] - X[v]
        ha, hb = np.linalg.norm(da, axis=1), np.linalg.norm(db, axis=1)
        up = unit(N[one] + N[two])
        now = -(np.arcsin(np.clip((da * up).sum(1) / ha, -1, 1)) + np.arcsin(np.clip((db * up).sum(1) / hb, -1, 1)))  # a ridge turns more than 0, a hollow less
        want = np.radians(goal) * np.where(np.abs(now) > np.radians(0.7), np.sign(now), np.sign(now.sum() or 1))
        W = 60.0 * piece / r[one] ** 3
        S = csr_matrix((np.r_[1 / ha, 1 / hb, -1 / ha - 1 / hb], (np.tile(row_(v), 3), np.r_[one, two, v])), (len(v), n))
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
    t = unit(np.cross(m, np.where(np.abs(m[:, :1]) < 0.8, [[1.0, 0, 0]], [[0, 1.0, 0]])))
    s = np.cross(m, t)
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
    t = unit(np.cross(m, np.where(np.abs(m[:, :1]) < 0.8, [[1.0, 0, 0]], [[0, 1.0, 0]])))
    A = np.stack([np.ones(J.shape), (d * t[:, None]).sum(2) / span, (d * np.cross(m, t)[:, None]).sum(2) / span], 2) * ok[..., None]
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
    two = np.cross(whole, one)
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
