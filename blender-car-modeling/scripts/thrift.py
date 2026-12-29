"""Squares where the metal bends, and only there.

The finish works on a skin divided eight times each way, everywhere alike: the middle of a door as fine as the roll of its edge. That is right for calculating and wrong for handing over.
A square of the cage is crossed by seven inner rows each way. A row runs on through the next square, over the next panel and over the gap, until it closes or ends at an edge of the metal.
So rows are taken out as a whole, one after the other, as long as what is left between the others leaves neither its place nor its way out by more than is allowed. All stays squares, no point moves,
nothing ends in the middle of a face, and both sides of a parting line keep the same rows."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

LEVELS = ((0.35, 0.7, 9.0), (1.0, 2.5, 20.0), (3.0, 8.0, 40.0))  # from fine to rough. mm that a straight stretch between two rows may leave the metal: a car that fills a 4K picture has 1.2 mm to a pixel.
# Then degrees that light on a sheet may be sent astray, and the same on lips and in gaps, which are a millimetre wide and dark
FEW, FAR = 0.04, 3.0  # share of all places along a row that may be off by more, and by how many times. One tight corner may not keep seven rows alive over a whole door
ACROSS_MM = 14.0  # as far apart two edges of one gap may lie


def grids(q):
    """The squares of the skin as fields of 8 by 8, one for each square of the cage and of its lips -> point numbers (field, 9, 9), or None if something was cut out"""
    f, c = np.unique(q["field"], return_inverse=True)
    cell = q["cell"].astype(int)
    a, b = cell % 64, cell // 64
    if (np.bincount(c) != 64).any():
        return None
    o = np.lexsort((b, a, c))
    Q = q["quads"][o].reshape(len(f), 8, 8, 4)
    G = np.empty((len(f), 9, 9), int)
    G[:, :8, :8], G[:, :8, 8], G[:, 8, 8], G[:, 8, :8] = Q[..., 0], Q[:, :, 7, 1], Q[:, 7, 7, 2], Q[:, 7, :, 3]
    if (Q[:, :, :7, 1] != G[:, :8, 1:8]).any() or (Q[:, :7, :, 3] != G[:, 1:8, :8]).any():
        return None
    return G, o.reshape(len(f), 64)[:, 0]


def rows_of(G, P, kind):
    """Which fields share their inner rows. Every field has two families, rows counted along its second and along its first direction -> family -> class, and whether it counts the other way round there"""
    n = len(G)
    sides = np.concatenate([G[:, 0], G[:, 8], G[:, :, 0], G[:, :, 8]])
    who = np.concatenate([2 * np.arange(n), 2 * np.arange(n), 2 * np.arange(n) + 1, 2 * np.arange(n) + 1])
    field = np.tile(np.arange(n), 4)
    turn = sides[:, 0] > sides[:, 8]
    S = np.where(turn[:, None], sides[:, ::-1], sides)
    _, key = np.unique(S[:, [0, 4, 8]], axis=0, return_inverse=True)
    key = key.ravel()
    links = []  # (family, family, other way round)
    o = np.argsort(key, kind="stable")
    same = np.flatnonzero(key[o][1:] == key[o][:-1])
    links += [(who[o[i]], who[o[i + 1]], turn[o[i]] != turn[o[i + 1]]) for i in same]
    X = P[sides]
    # one car, two halves: the same rows left and right
    tree = cKDTree(X[:, [0, 4, 8]].reshape(len(X), 9))
    M = X * [1, -1, 1]
    for back in (False, True):
        d, i = tree.query(M[:, [8, 4, 0] if back else [0, 4, 8]].reshape(len(X), 9), distance_upper_bound=0.02)
        k = np.flatnonzero(np.isfinite(d))
        links += [(who[a], who[b], back) for a, b in zip(k, i[k])]
    # the edge across the gap. Rims are the sides where the metal goes over into its lip
    sheet = kind[field] == 0
    lip_keys = set(key[~sheet].tolist())
    rim = np.flatnonzero(sheet & np.array([k in lip_keys for k in key.tolist()], bool))
    if len(rim):
        R = X[rim][:, [0, 4, 8]].reshape(len(rim), 9)
        T = np.vstack([R, R.reshape(-1, 3, 3)[:, ::-1].reshape(-1, 9)])
        d, i = cKDTree(T).query(R, k=6, distance_upper_bound=ACROSS_MM * np.sqrt(3))
        long_ = np.linalg.norm(X[rim][:, 8] - X[rim][:, 0], axis=1)
        for a in range(len(rim)):
            for dist, j in zip(d[a], i[a]):
                if not np.isfinite(dist):
                    break
                b, back = j % len(rim), j >= len(rim)
                if b != a and abs(long_[a] - long_[b]) < 0.35 * max(long_[a], long_[b]) and key[rim[a]] != key[rim[b]] and dist < 1.2 * long_[a]:
                    links.append((who[rim[a]], who[rim[b]], back))
                    break
    A, B, W = (np.array(x) for x in zip(*links))
    m = 2 * n
    # a family and its mirror image as two knots each, so that counting the other way round is just another knot
    a = np.concatenate([A, A + m])
    b = np.concatenate([np.where(W, B + m, B), np.where(W, B, B + m)])
    lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (2 * m, 2 * m)), False)[1]
    here, there = lab[:m], lab[m:]
    return np.minimum(here, there), here > there, here == there


def spare(P, N, both, mm, deg, keep=range(9), few=FEW, far=FAR):
    """The rows that stay, first and last always. keep: those that are left. P, N: (lines, 9, 3) places and ways out along every line that crosses them. deg: allowed for each line. both: they count from either end, so they go in pairs"""
    keep = list(keep)
    sin = 2 * np.sin(np.radians(deg) / 2)

    def off(rows):
        """1: as much as is allowed"""
        worst = np.zeros(len(P))
        for a, b in zip(rows[:-1], rows[1:]):
            if b - a < 2:
                continue
            A, B = P[:, a], P[:, b]
            d = B - A
            L = np.maximum((d * d).sum(1), 1e-9)
            for k in range(a + 1, b):
                t = np.clip(((P[:, k] - A) * d).sum(1) / L, 0, 1)[:, None]
                n = N[:, a] * (1 - t) + N[:, b] * t
                n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
                worst = np.maximum(worst, np.maximum(np.linalg.norm(A + t * d - P[:, k], axis=1) / mm, np.linalg.norm(n - N[:, k], axis=1) / sin))
        return max(float(np.quantile(worst, 1 - few)), float(worst.max()) / far)

    while len(keep) > 2:
        tries = []
        for k in keep[1:-1]:
            go = {k, 8 - k} if both else {k}
            left = [r for r in keep if r not in go]
            tries.append((off(left), -len(go), left))
        best = min(tries)
        if best[0] > 1:
            break
        keep = best[2]
    return keep


def grid_ways(z, G):
    """The way out at every point of every field, as that field has it -> (field, 9, 9, 3)"""
    if "corner_normal" not in z:
        return z["point_normal"].astype(float)[G]
    f, c = np.unique(z["field"], return_inverse=True)
    cell = z["cell"].astype(int)
    N = z["corner_normal"][np.lexsort((cell // 64, cell % 64, c.ravel()))].reshape(len(f), 8, 8, 4, 3).astype(float)
    W = np.empty((len(f), 9, 9, 3))
    W[:, :8, :8], W[:, :8, 8], W[:, 8, 8], W[:, 8, :8] = N[:, :, :, 0], N[:, :, 7, 1], N[:, 7, 7, 2], N[:, 7, :, 3]
    return W


def folds(z, used, E):
    """The character lines on the points that are left. used: which points of z these are, E: the edges between fields -> fold_edge, fold_line, fold_reach"""
    edge, line, reach = [], [], []
    for k in range(len(z["fold_names"])):
        on = z["fold_line"] == k
        far = np.full(len(z["points"]), np.nan)
        far[z["fold_edge"][on].ravel()] = z["fold_reach"][on].ravel()
        x = far[used][E]
        ok = np.isfinite(x).all(1)
        edge.append(E[ok]), reach.append(x[ok]), line.append(np.full(ok.sum(), k))
    return dict(fold_edge=np.vstack(edge), fold_line=np.concatenate(line).astype(np.int32), fold_reach=np.vstack(reach).astype(np.float32)) if edge else dict(fold_edge=np.zeros((0, 2), int), fold_line=np.zeros(0, np.int32), fold_reach=np.zeros((0, 2), np.float32))


def beside(z, shapes, near=12.0):
    """Fields an opening is cut through: shapes are meshes, points in mm and faces, and whatever lies within a few mm of one counts. There all small squares are needed, a wide one would leave a gap beside the part that is let in"""
    ids, field = np.unique(z["field"], return_inverse=True)
    C, hit = z["points"][z["quads"]].mean(1), np.zeros(len(ids), bool)
    for X, faces in shapes:
        X = np.asarray(X, float)
        dots = [X]
        for f in faces:
            a, b, c = X[f[0]], X[f[1]], X[f[-1]]
            n = max(1, int(max(np.linalg.norm(b - a), np.linalg.norm(c - a)) / near))
            s, t = (x.ravel() for x in np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1)))
            k = s + t <= 1
            dots.append(a + s[k, None] * (b - a) + t[k, None] * (c - a))
        hit[field[cKDTree(np.vstack(dots)).query(C, distance_upper_bound=1.5 * near)[0] < 1.5 * near]] = True
    return np.flatnonzero(hit)


def light(z, levels=LEVELS, whole=()):
    """finished.npz with fewer squares: the same keys, the same points and ways out, only fewer of them -> arrays, what was left out. None where something was cut out of the fields.
    cell holds the first row and column of a square as before, span how many it covers, rows1 and rows0 which rows are left in the two rougher models: bits 0 to 8 along the first direction, 9 to 17 along the second.
    whole: fields that keep all their rows, see beside. The rows run on through the next fields as they always do, so nothing is left open"""
    P = z["points"].astype(float)
    grid = grids(z)
    if grid is None:
        return None
    G, first = grid
    W = grid_ways(z, G)  # at a plain edge the metal has two ways out, so every field brings its own
    n, kind = len(G), z["kind"][first]
    cls, turn, both = rows_of(G, P, kind)
    mirror_, group = set(cls[both].tolist()), {}
    full = {int(cls[2 * i + k]) for i in np.asarray(whole, int).tolist() for k in (0, 1)}
    for i, c in enumerate(cls.tolist()):
        group.setdefault(c, []).append(i)
    rows = []
    for c, who in group.items():
        who = np.array(who)
        f, along = who // 2, who % 2 == 0
        L = np.concatenate([G[f[along]].reshape(-1, 9), G[f[~along]].transpose(0, 2, 1).reshape(-1, 9)])
        back = np.concatenate([np.repeat(turn[who[along]], 9), np.repeat(turn[who[~along]], 9)])
        L = np.where(back[:, None], L[:, ::-1], L)
        O = np.concatenate([W[f[along]].reshape(-1, 9, 3), W[f[~along]].transpose(0, 2, 1, 3).reshape(-1, 9, 3)])
        O = np.where(back[:, None, None], O[:, ::-1], O)
        k = np.concatenate([np.repeat(kind[f[along]], 9), np.repeat(kind[f[~along]], 9)])
        keep = range(9)
        for l, (mm, deg, lip) in enumerate(levels):
            keep = keep if c in full and l == 0 else spare(P[L], O, c in mirror_, mm, np.where(k == 0, deg, lip), keep)
            rows.append((l, c, keep))
    rows = {(l, c): keep for l, c, keep in rows}
    of = lambda l, family: [8 - x for x in reversed(rows[l, cls[family]])] if turn[family] else rows[l, cls[family]]  # counted as this field counts
    bits = lambda r: sum(1 << x for x in r)
    left = np.array([[bits(of(l, 2 * i + 1)) | bits(of(l, 2 * i)) << 9 for l in range(len(levels))] for i in range(n)])
    F, src, at, C = [], [], [], []
    for b in np.unique(left[:, 0]):
        r, s = ([x for x in range(9) if b >> x + d & 1] for d in (0, 9))
        ids = np.flatnonzero(left[:, 0] == b)
        H = G[np.ix_(ids, r, s)]
        F.append(np.stack([H[:, :-1, :-1], H[:, :-1, 1:], H[:, 1:, 1:], H[:, 1:, :-1]], -1).reshape(-1, 4))
        H = W[np.ix_(ids, r, s)]
        C.append(np.stack([H[:, :-1, :-1], H[:, :-1, 1:], H[:, 1:, 1:], H[:, 1:, :-1]], 3).reshape(-1, 4, 3))
        src.append(np.repeat(ids, (len(r) - 1) * (len(s) - 1)))
        lo, wide = (np.array([[[u[i], v[j]] for j in range(len(v))] for i in range(len(u))]).reshape(-1, 2) for u, v in ((r[:-1], s[:-1]), (np.diff(r).tolist(), np.diff(s).tolist())))
        at.append(np.tile(np.c_[lo, wide], (len(ids), 1)))
    F, src, at, C = np.vstack(F), np.concatenate(src), np.vstack(at), np.vstack(C)
    o = np.argsort(src, kind="stable")
    F, src, at, C = F[o], src[o], at[o], C[o]
    used, F = np.unique(F, return_inverse=True)
    F = F.reshape(-1, 4).astype(z["quads"].dtype)
    was = first[src]
    mat = z["mat"][: len(z["quads"])][was]
    tri = np.vstack([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])
    # the lines of the cage as they run over the finished metal: what one looks at to judge the flow. All rows between them only hide it
    E = np.sort(np.concatenate([F[:, [k, (k + 1) % 4]] for k in range(4)]), axis=1)
    border = np.concatenate([at[:, 0] == 0, at[:, 1] + at[:, 3] == 8, at[:, 0] + at[:, 2] == 8, at[:, 1] == 0])
    main = np.unique(E[border & np.tile(kind[src] == 0, 4)], axis=0)
    out = dict(points=z["points"][used], quads=F, tri=tri, mat=np.r_[mat, mat], normal=np.vstack([C[:, [0, 1, 2]], C[:, [0, 2, 3]]]).astype(np.float32), point_normal=z["point_normal"][used], names=z["names"], levels=np.array(levels, float), kind=z["kind"][was], panel=z["panel"][was],
               field=src.astype(z["field"].dtype), cell=(at[:, 0] + 64 * at[:, 1]).astype(np.int32), span=(at[:, 2] + 64 * at[:, 3]).astype(np.int32), main=main, **{f"rows{2 - l}": left[src, l].astype(np.int32) for l in range(1, len(levels))})  # fmt: skip
    if "fold_edge" in z:
        out |= dict(corner_normal=C.astype(np.float32), fold_names=z["fold_names"], fold_radius=z["fold_radius"], **folds(z, used, np.unique(E[border], axis=0)))
    size = np.array([[bin(int(x) & 511).count("1") - 1, bin(int(x) >> 9).count("1") - 1] for x in left.T.ravel()]).reshape(len(levels), n, 2).prod(2)
    sheet = kind == 0
    return out, dict(cage=int(sheet.sum()), finished=int(len(z["quads"])), light=len(F), sheet=int(size[0][sheet].sum()), lips=int(size[0][~sheet].sum()), rougher=[int(x.sum()) for x in size[1:]], off_mm=levels[0][0], off_deg=levels[0][1])


def off(z, small, most=200000):
    """How far the points that went lie from the squares that stayed, mm: usual, worst hundredth, worst"""
    P, X, Q = z["points"].astype(float), small["points"].astype(float), small["quads"]
    sheet = small["kind"] == 0
    gone = np.unique(z["quads"][z["kind"] == 0])
    gone = gone[:: max(1, len(gone) // most)]
    T = np.vstack([Q[sheet][:, [0, 1, 2]], Q[sheet][:, [0, 2, 3]]])
    A, U, V = X[T[:, 0]], X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]
    tree = cKDTree(X[T].mean(1))
    uu, uv, vv = (U * U).sum(1), (U * V).sum(1), (V * V).sum(1)
    det = np.maximum(uu * vv - uv * uv, 1e-12)

    def far(p, many):
        best = np.full(len(p), np.inf)
        for j in tree.query(p, k=min(many, len(T)))[1].reshape(len(p), -1).T:
            w = p - A[j]
            a, b = (w * U[j]).sum(1), (w * V[j]).sum(1)
            s, t = np.clip((vv[j] * a - uv[j] * b) / det[j], 0, 1), np.clip((uu[j] * b - uv[j] * a) / det[j], 0, 1)
            over = np.maximum(s + t, 1)
            best = np.minimum(best, np.linalg.norm(w - (s / over)[:, None] * U[j] - (t / over)[:, None] * V[j], axis=1))
        return best

    best = far(P[gone], 16)
    k = best > 0.5  # a wide square may be the nearest and its middle far away
    if k.any():
        best[k] = far(P[gone[k]], 400)
    return [round(float(x), 3) for x in np.percentile(best, [50, 99, 100])]


def write(folder, levels=LEVELS):
    """light.npz beside finished.npz -> what to say about it. Where the body lies there with its character lines as plain edges, plain.npz, that one is thinned out: no row is spent on a roll"""
    with np.load(folder / ("plain.npz" if (folder / "plain.npz").exists() else "finished.npz"), allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    made = light(z, levels)
    if made is None:
        return None
    np.savez(folder / "light.npz", **made[0])
    return dict(made[1], leaves_mm=off(z, made[0]))
