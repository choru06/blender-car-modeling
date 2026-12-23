"""Lines and sheet are made fair together. What photos show stays, what they cannot show becomes as calm as possible.

A traced line is exact across the view and vague along it. Holding it rigid turns that vagueness into worms in the
lines and dents in the sheet. So every line point gets the certainty its photos really give, direction by direction."""

from collections import defaultdict
import cv2 as cv
import numpy as np
from scipy.sparse import block_diag, csr_matrix, diags, identity, kron, vstack
from scipy.sparse.linalg import splu
import shell_net as net


def certainty(P, N, ids, cams, px=0.6, floor=1.0, vague=20.0, ways=None):
    """How well photos fix each line point: a 3x3 weight per point, in 1/mm²"""
    from tracer import pack

    W = {}
    eyes = []
    for c in cams.values():
        k = pack(c)
        R = np.array(cv.Rodrigues(np.asarray(k[:3], float))[0])
        eyes.append((-R.T @ k[3:6] * 1000, np.exp(k[6])))
    for v in ids:
        A = np.eye(3) / vague**2
        for m in (np.array([1, 1, 1]), np.array([1, -1, 1])):
            for e, f in eyes:
                d = P[v] - e * m
                L = np.linalg.norm(d)
                d /= L
                if -(d @ N[v]) < 0.12:
                    continue
                s = max(floor, px / 1000 / f * L)
                # A line in a photo only tells how far it lies to its own side, never where a point sits along it.
                # A level line seen from eye level therefore says next to nothing about how far it stands out.
                for t in ways.get(v, ()) if ways else (None,):
                    side = np.cross(d, t) if t is not None else np.zeros(3)
                    far = np.linalg.norm(side)
                    seen = np.outer(side, side) / far**2 if far > 0.05 else np.zeros((3, 3)) if ways else np.eye(3) - np.outer(d, d)
                    A += seen / s**2 / 2.5  # neighbouring photos share their errors
        W[v] = A
    return W


def subdivide(quads, n, sharp):
    """One Catmull-Clark step as a matrix. sharp: (a, b) -> how many steps the edge stays sharp, (v,) the same for a corner"""
    F = len(quads)
    ends = np.sort(np.stack([quads, np.roll(quads, -1, 1)], 2).reshape(-1, 2), 1)
    edges, of = np.unique(ends, axis=0, return_inverse=True)
    of = of.reshape(F, 4)
    E, face = len(edges), np.repeat(np.arange(F), 4)
    count = np.bincount(of.ravel(), minlength=E)
    s = np.array([sharp.get((int(a), int(b)), 0.0) for a, b in edges])
    s[count != 2] = 99.0
    faces = csr_matrix((np.full(4 * F, 0.25), (face, quads.ravel())), (F, n))
    mids = csr_matrix((np.full(2 * E, 0.5), (np.repeat(np.arange(E), 2), edges.ravel())), (E, n))
    beside = csr_matrix((np.ones(4 * F), (of.ravel(), face)), (E, F))
    soft = 0.5 * mids + diags(0.5 / np.maximum(count, 1)) @ beside @ faces
    k = np.clip(s, 0, 1)
    edge = diags(k) @ mids + diags(1 - k) @ soft
    # corners of the cage
    star = csr_matrix((np.ones(2 * E), (edges.ravel(), np.repeat(np.arange(E), 2))), (n, E))
    val = np.asarray(star.sum(1)).ravel()
    fan = csr_matrix((np.ones(4 * F), (quads.ravel(), face)), (n, F))
    near = np.asarray(fan.sum(1)).ravel()
    I = csr_matrix((np.ones(n), (np.arange(n), np.arange(n))), (n, n))
    inv = 1 / np.maximum(val, 1)
    smooth = diags(inv / np.maximum(near, 1)) @ fan @ faces + diags(2 * inv * inv) @ star @ mids + diags((val - 3) * inv) @ I
    crease = star @ diags((s > 0).astype(float))
    many = np.asarray(crease.sum(1)).ravel()
    line = 0.5 * I + 0.25 * crease @ mids  # two halves of the sharp line: 6/8 own, 1/8 each neighbour
    how = np.asarray((crease @ np.clip(s, 0, 1)[:, None])).ravel() / np.maximum(many, 1)
    on2, corner = many == 2, (many > 2) | ((near == 1) & (val == 2))
    on2 &= ~corner
    how = np.where(corner | on2, how, 0)
    pin = np.array([sharp.get((v,), 0.0) for v in range(n)])  # a corner in a fold that must not be drawn as a sweep
    corner, on2 = corner | (pin > 0), on2 & ~(pin > 0)
    how = np.maximum(how, np.clip(pin, 0, 1))
    hard = diags(on2.astype(float)) @ line + diags(corner.astype(float)) @ I
    point = diags(how) @ hard + diags(1 - how) @ smooth
    M = vstack([point, edge, faces]).tocsr()
    fresh = np.stack([quads, n + of, np.broadcast_to((n + E + np.arange(F))[:, None], (F, 4)), n + np.roll(of, 1, 1)], 2).reshape(-1, 4)
    child = {}
    for i in np.flatnonzero((s > 1) & (s < 50)):
        for v in edges[i]:
            child[tuple(sorted((int(v), int(n + i))))] = s[i] - 1
    child.update({(int(v),): float(pin[v] - 1) for v in np.flatnonzero(pin > 1)})
    return M, fresh, child, edges, of


def cut_open(quads, n, fold):
    """Corner -> sheet point. A point on a fold belongs to each side separately, so no bend is asked across it."""
    faces = defaultdict(list)
    for f, q in enumerate(quads.tolist()):
        for i in range(4):
            faces[tuple(sorted((q[i], q[(i + 1) % 4])))].append((f, i))
    parent = np.arange(4 * len(quads))

    def top(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    rim = []
    for e, two in faces.items():
        if len(two) != 2 or e in fold:
            rim += [(4 * f + i, 4 * f + (i + 1) % 4) for f, i in two]
            continue
        (f, i), (g, j) = two
        for x in e:
            a = 4 * f + (i if quads[f, i] == x else (i + 1) % 4)
            b = 4 * g + (j if quads[g, j] == x else (j + 1) % 4)
            parent[top(a)] = top(b)
    root = np.array([top(x) for x in range(len(parent))])
    names, corner = np.unique(root, return_inverse=True)
    owner = np.empty(len(names), int)
    owner[corner] = quads.ravel()
    edge = np.zeros(len(names), bool)
    for a, b in rim:
        edge[corner[a]] = edge[corner[b]] = True
    return corner.reshape(-1, 4), owner, edge


ALONG = 10.0  # how much slower a section changes along the lines than across them
RINGS = 4  # fine rows in one quad of the cage, two subdivisions
LEAN = 0.0  # share of plain bending beside the change of bending
KEEP = 4.0  # mm a point between the lines may leave the first sheet: enough for waves, too little to change the volume
MEANT = 100.0  # bends tighter than this radius in mm are taken for design


def across(N):
    """n x 3n: the part of a vector per point that stands on the sheet"""
    m = len(N)
    return csr_matrix((N.ravel(), (np.repeat(np.arange(m), 3), np.arange(3 * m))), (m, 3 * m))


def rows_through(Q, edge):
    """Straight rows of the fine net: (before, point, after), how many steps the row is from a rim, and which rows lie side by side"""
    step = defaultdict(dict)
    for q in Q.tolist():
        for i in range(4):
            step[q[i]][q[(i + 1) % 4]] = q[i - 1]
    through, row_of, rows = {}, {}, []

    def add(v, a, b):
        through[(a, v)], through[(b, v)] = b, a
        row_of[(v, a)] = row_of[(v, b)] = len(rows)
        rows.append((a, v, b))

    for v, turn in step.items():
        if edge[v]:
            ends = [x for x in turn if x not in turn.values()] + [x for x in turn.values() if x not in turn]
            if len(ends) == 2 and len(turn) == 2:
                add(v, *ends)
        elif len(turn) == 4:
            a = next(iter(turn))
            b = turn[a]
            c = turn[b]
            add(v, a, c), add(v, b, turn[c])
    A = np.array(rows, int).reshape(-1, 3)
    far, inner, total = np.full(len(A), float(RINGS)), np.arange(len(A)), np.zeros(len(A))
    for k, (a, v, b) in enumerate(rows):
        if edge[v]:
            continue  # along the rim the sheet bends freely
        for x in (a, b):
            back, now, d = v, x, 1
            while d < 2 * RINGS and not edge[now] and (back, now) in through:
                back, now, d = now, through[(back, now)], d + 1
            total[k] += d if edge[now] else 9 * RINGS
            if edge[now] and d < far[k]:
                far[k] = d
                # the row where the ramp ends, on the other side of this point
                back, now, m = x, v, d
                while m < RINGS and (back, now) in through and not edge[now]:
                    back, now, m = now, through[(back, now)], m + 1
                inner[k] = row_of.get((now, back), k)
    pairs = []
    for (v, x), k in row_of.items():
        if v < x and (x, v) in row_of:
            pairs.append((k, row_of[(x, v)], v, x))
        if (x, v) in row_of and v < x:
            cross_v = [m for m in {row_of.get((v, y), -1) for y in step[v]} if m >= 0 and m != k]
            cross_x = [m for m in {row_of.get((x, y), -1) for y in step[x]} if m >= 0 and m != row_of[(x, v)]]
            if len(cross_v) == 1 and len(cross_x) == 1:
                pairs.append((cross_v[0], cross_x[0], v, x))
    # from an inner point to the rim: the rim row runs beside the rows of the sheet
    for (v, x) in list(row_of):
        if not edge[v] and edge[x] and (x, v) not in row_of:
            other = [m for m in {row_of.get((v, y), -1) for y in step[v]} if m >= 0 and m != row_of[(v, x)]]
            rim = [m for m in {row_of.get((x, y), -1) for y in [*step[x], *step[x].values()]} if m >= 0]
            if len(other) == 1 and len(rim) == 1:
                pairs.append((other[0], rim[0], v, x))
    # a strip one quad wide between two creases is flat across, whatever its neighbours do
    far[(total > 0) & (total <= RINGS + 1)] = np.nan
    return A, far / RINGS, inner, np.array(pairs, int).reshape(-1, 4)


def flow(P, quads, sharp):
    """Which way the design runs at every cage point, taken from the folds around it: 3x3 per point, trace 1.

    On a car a section changes slowly along its lines. Highlights then run straight from end to end."""
    n = len(P)
    T, hold = np.zeros((n, 3, 3)), np.zeros(n)
    for e, w in sharp.items():
        if len(e) == 2 and w > 0.5:
            d = P[e[1]] - P[e[0]]
            size = np.linalg.norm(d)
            if size > 1:
                for v in e:
                    T[v] += np.outer(d, d) / size
                    hold[v] += size
    if not hold.any():
        return None
    on = hold > 0
    T[on] /= hold[on, None, None]
    E = np.unique(np.sort(np.stack([quads, np.roll(quads, -1, 1)], 2).reshape(-1, 2), 1), axis=0)
    w = 1 / np.maximum(np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1), 3.0)
    A = csr_matrix((np.r_[w, w], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n))
    K = diags(np.asarray(A.sum(1)).ravel() + on * 1.0 + 1e-6) - A
    F = splu(K.tocsc()).solve((T * on[:, None, None]).reshape(n, 9)).reshape(n, 3, 3)
    return F / (np.trace(F, axis1=1, axis2=2)[:, None, None] + 1e-12)


def spread_way(S, F):
    return None if F is None else np.asarray(S @ F.reshape(len(F), 9))


def energy(Q, owner, edge, X, reach=160.0, way=None):
    """Minimum variation: along every row of the net the bend may be anything, but it changes slowly. 3n x 3n.

    The bend is measured as a number along the normal. As a vector it would turn with the sheet, and the calmest
    shape would be a flat one: every crowned panel would sink. It is measured along both directions of the net,
    so the bend of the lines around a sheet is carried across it."""
    Y = X[owner]
    A, ramp, inner, pairs = rows_through(Q, edge)
    N = net.normals(Y, Q)
    pairs = pairs[~np.isnan(ramp[pairs[:, 0]]) & ~np.isnan(ramp[pairs[:, 1]])]
    ramp = np.nan_to_num(ramp, nan=1.0)
    a, v, b = A.T
    h, g = np.maximum(np.linalg.norm(Y[v] - Y[a], axis=1), 3.0), np.maximum(np.linalg.norm(Y[b] - Y[v], axis=1), 3.0)
    r = np.arange(len(A))
    D = csr_matrix((np.r_[2 / h / (h + g), -2 / h / g, 2 / g / (h + g)], (np.r_[r, r, r], np.r_[a, v, b])), (len(A), len(Y)))
    # A subdivision sheet cannot bend across its own rim or across a crease: over the first quad its bend grows evenly
    # from nothing. That is no wave, so it is read as if the ramp were not there.
    size = (h + g) / 2
    even = np.where(ramp < 1, np.clip((size / size[inner]) ** 2, 0.2, 5), 1)  # the ramp is even in steps, not in mm
    K = diags(even / ramp) @ across(N[v]) @ kron(D, identity(3), "csr")
    bend = np.asarray(K @ Y.ravel())
    k, m, p, q = pairs.T
    gap = np.maximum(np.linalg.norm(Y[p] - Y[q], axis=1), 3.0)
    area = np.zeros(len(Y))
    d1, d2 = Y[Q[:, 2]] - Y[Q[:, 0]], Y[Q[:, 3]] - Y[Q[:, 1]]
    for i in range(4):
        np.add.at(area, Q[:, i], np.linalg.norm(np.cross(d1, d2), axis=1) / 8)
    w = (area[p] + area[q]) / 2 / gap**2 * (ramp[k] * ramp[m]) ** 1.5
    w /= 1 + (np.abs(bend[k] - bend[m]) * MEANT) ** 2  # a tight roll is meant, a slight wave is not
    if way is not None:  # stepping along the design the section keeps its shape, stepping across it may change
        d = (Y[q] - Y[p]) / gap[:, None]
        a = np.clip(np.einsum("ij,ijk,ik->i", d, way[owner[p]].reshape(-1, 3, 3), d), 0, 1)
        w *= 1 + (ALONG - 1) * a**2
    j = np.arange(len(k))
    G = diags(reach * np.sqrt(w)) @ csr_matrix((np.r_[np.ones(len(k)), -np.ones(len(k))], (np.r_[j, j], np.r_[k, m])), (len(k), len(A)))
    E = (G @ K).T @ (G @ K)
    if LEAN:
        E = E + LEAN * K.T @ diags(area[v] / (1 + (np.abs(bend) * MEANT) ** 2)) @ K
    W = kron(csr_matrix((np.ones(len(Y)), (np.arange(len(Y)), owner)), (len(Y), len(X))), identity(3), "csr")
    return W.T @ E @ W


def wire_energy(A, X, normals, reach=160.0, meant=90.0):
    """The same for a line on its own: straight or one calm bend, never a worm. 3n x 3n"""
    a, v, b = A.T
    h, g = np.maximum(np.linalg.norm(X[v] - X[a], axis=1), 3.0), np.maximum(np.linalg.norm(X[b] - X[v], axis=1), 3.0)
    r = np.arange(len(A))
    Q = csr_matrix((np.r_[2 / h / (h + g), -2 / h / g, 2 / g / (h + g)], (np.r_[r, r, r], np.r_[a, v, b])), (len(A), len(X)))
    calm = 1 / (1 + (np.linalg.norm(Q @ X, axis=1) * meant) ** 2)  # a rounded corner of the drawing stays
    k = np.flatnonzero((a[1:] == v[:-1]) & (v[1:] == b[:-1]))
    c = reach * np.sqrt(60.0 / g[k] * np.minimum(calm[k], calm[k + 1]))
    t = X[b] - X[a]
    t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9
    up = normals[v] - (normals[v] * t).sum(1)[:, None] * t
    up /= np.linalg.norm(up, axis=1)[:, None] + 1e-9
    K = kron(Q, identity(3), "csr")
    D = csr_matrix((np.r_[c, -c], (np.r_[range(len(k)), range(len(k))].astype(int), np.r_[k, k + 1])), (len(k), len(A)))
    return sum(((D @ across(w) @ K).T @ (D @ across(w) @ K) for w in (up, np.cross(t, up))), csr_matrix((3 * len(X), 3 * len(X))))


def line_chains(pairs, C):
    by = defaultdict(list)
    for v, n, t in pairs:
        by[n].append((t, v))
    return {n: [v for _, v in sorted(x)] for n, x in by.items()}


def sharpness(quads, P, edges, radius):
    """Subdivision steps an edge has to stay sharp until it rolls with this radius, and the angle it turns.

    Semi-sharp creases after DeRose, Kass and Truong. A corner in a cubic B-spline with spacing h rolls with
    h cos²(t/2) / (2 sin(t/2)), and every sharp step halves h."""
    beside = defaultdict(list)
    for f, q in enumerate(quads.tolist()):
        for i in range(4):
            beside[tuple(sorted((q[i], q[(i + 1) % 4])))].append((f, q[i - 1], q[(i + 2) % 4], q[i], q[(i + 1) % 4]))
    steps, turn = [], []
    for e, r in zip(edges, radius):
        two = beside[tuple(sorted(map(int, e)))]
        if len(two) != 2:
            steps.append(10.0), turn.append(0.0)
            continue
        along = P[e[1]] - P[e[0]]
        along /= np.linalg.norm(along) + 1e-9
        out = []
        for _, a, b, x, y in two:
            d = ((P[a] - P[x]) + (P[b] - P[y])) / 2
            out.append(d - (d @ along) * along)
        h = np.mean([np.linalg.norm(d) for d in out])
        t = np.arccos(np.clip(-(out[0] @ out[1]) / (np.linalg.norm(out[0]) * np.linalg.norm(out[1]) + 1e-9), -1, 1))
        turn.append(float(np.degrees(t)))
        t = np.clip(t, np.radians(3), np.radians(90))  # a sheet that folds back still needs its edge
        steps.append(float(np.clip(np.log2(max(h * np.cos(t / 2) ** 2 / (2 * np.sin(t / 2)) / r, 1e-3)), 0, 10)))
    return np.array(steps), np.array(turn)


def solve(P, start, quads, folds, on, middle, W, alpha=60.0, rounds=5, along=None, levels=2):
    """Control points of the subdivision surface. P is where the finished skin should pass at the cage points.

    folds: how sharp each edge is in subdivision steps, and which edges separate two sheets. on: line -> its points in order. W: certainty of the points on lines."""
    n = len(P)
    sharp, fold = folds
    S, q, at = None, quads, dict(sharp)
    count = n
    for _ in range(levels):
        M, fresh, child, edges, of = subdivide(q, count, at)
        halves = {}
        index = {tuple(e): i for i, e in enumerate(edges.tolist())}
        for e in fold:
            i = index.get(e)
            if i is not None:
                for v in e:
                    halves[tuple(sorted((v, count + i)))] = 1
        S = M if S is None else M @ S
        q, count, at, fold = fresh, M.shape[0], child, set(halves)
    Q, owner, edge = cut_open(q, count, fold)
    own = S[:n]  # after two steps the cage points lie within a hair of the finished skin
    wires = [(a, v, b) for seq in on.values() for a, v, b in zip(seq[:-2], seq[1:-1], seq[2:]) if len({a, v, b}) == 3]
    wire = np.array(wires, int).reshape(-1, 3)
    V = start.copy()
    N = net.normals(P, quads)
    # A point inside a sheet only rises or sinks, so nothing can slide or fold. A point on a line moves as its photos allow.
    I, J, B, col = [], [], [], 0
    for v in range(n):
        way = np.eye(3)[[0, 2]] if v in middle else np.eye(3) if v in W else N[v][None]
        for w in way:
            I += [3 * v, 3 * v + 1, 3 * v + 2]
            J += [col] * 3
            B += w.tolist()
            col += 1
    B = csr_matrix((B, (I, J)), (3 * n, col))
    O = kron(own, identity(3), "csr")
    firm = np.ones(n)
    # Judged once, on the first sheet. Judging again after every round would forgive each new spike and let it grow.
    S3 = kron(S, identity(3), "csr")
    bend = S3.T @ energy(Q, owner, edge, np.asarray(S @ start), way=spread_way(S, flow(P, quads, sharp))) @ S3 * alpha
    if len(wire):  # lines on their own, so none of them worms along the sheet
        bend = bend + O.T @ wire_energy(wire, np.asarray(own @ start), N) @ O * alpha
    for turn in range(rounds):
        H = []
        for v in range(n):
            if v in W:
                A = firm[v] * W[v] + (np.outer(along[v], along[v]) / 4.0 if along is not None and v in along else 0)
            else:
                A = np.outer(N[v], N[v]) / KEEP**2
            H.append(csr_matrix(A))
        H = O.T @ block_diag(H, "csr") 
        K = bend + H @ O
        rest = H @ P.ravel() - K @ start.ravel()
        u = splu((B.T @ K @ B + identity(col) * 1e-9).tocsc()).solve(B.T @ rest)
        V = start + (B @ u).reshape(-1, 3)
        d = np.asarray(own @ V) - P
        for v, w in W.items():  # nothing leaves what its photos allow, however much calmer it would be
            firm[v] *= 1 + max(0.0, np.sqrt(d[v] @ w @ d[v]) / 1.5 - 1) ** 2
    return V, np.asarray(own @ V), dict(fine=count, sheet_points=len(owner))
