"""Lines and sheet are made fair together. What photos show stays, what they cannot show becomes as calm as possible.

A traced line is exact across the view and vague along it. Holding it rigid turns that vagueness into worms in the
lines and dents in the sheet. So every line point gets the certainty its photos really give, direction by direction."""

from collections import defaultdict
import cv2 as cv
import numpy as np
from scipy.sparse import block_diag, csr_matrix, diags, identity, kron, vstack
from scipy.sparse.linalg import splu
import shell_net as net


def certainty(P, N, ids, cams, px=0.6, floor=1.0, vague=5.0):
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
                A += (np.eye(3) - np.outer(d, d)) / s**2 / 2.5  # neighbouring photos share their errors
        W[v] = A
    return W


def subdivide(quads, n, sharp):
    """One Catmull-Clark step as a matrix. sharp: (a, b) -> how many steps the edge stays sharp"""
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
    hard = diags(on2.astype(float)) @ line + diags(corner.astype(float)) @ I
    point = diags(how) @ hard + diags(1 - how) @ smooth
    M = vstack([point, edge, faces]).tocsr()
    fresh = np.stack([quads, n + of, np.broadcast_to((n + E + np.arange(F))[:, None], (F, 4)), n + np.roll(of, 1, 1)], 2).reshape(-1, 4)
    child = {}
    for i in np.flatnonzero((s > 1) & (s < 50)):
        for v in edges[i]:
            child[tuple(sorted((int(v), int(n + i))))] = s[i] - 1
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


LEAN = 0.25  # share of plain bending beside the change of bending
KEEP = 4.0  # mm a point between the lines may leave the first sheet: enough for waves, too little to change the volume
MEANT = 100.0  # bends tighter than this radius in mm are taken for design


def energy(Q, owner, edge, X, reach=160.0):
    """Thin plate and minimum variation energy with cotangent weights, which do not care how unevenly points are spaced"""
    Y = X[owner]
    m = len(Y)
    T = np.vstack([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]], Q[:, [0, 1, 3]], Q[:, [1, 2, 3]]])  # both ways to split a quad, half each
    I, J, V, M = [], [], [], np.zeros(m)
    for i in range(3):
        a, b, c = T[:, i], T[:, (i + 1) % 3], T[:, (i + 2) % 3]
        u, w = Y[a] - Y[c], Y[b] - Y[c]
        area = np.linalg.norm(np.cross(u, w), axis=1)
        cot = (u * w).sum(1) / np.maximum(np.maximum(area, 0.06 * np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1)), 1e-3) / 4
        I += [a, b, a, b]
        J += [b, a, a, b]
        V += [cot, cot, -cot, -cot]
        np.add.at(M, a, area / 12)
    L = csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (m, m))
    M = np.maximum(M, 25.0)
    keep = (~edge).astype(float)
    H = diags(keep / M) @ L
    pick = diags(keep)
    bend = np.asarray(H @ Y)
    near = (pick @ L @ pick).tocoo()  # slope of the bend, inside each sheet only
    ok = near.row != near.col
    r, c, w = near.row[ok], near.col[ok], near.data[ok]
    w = np.clip(w, 0.02, 4.0) / (1 + (np.linalg.norm(bend[r] - bend[c], axis=1) * MEANT) ** 2)  # a tight roll is meant, a slight wave is not
    G = csr_matrix((w, (r, c)), (m, m))
    G = diags(np.asarray(G.sum(1)).ravel()) - G
    E = LEAN * H.T @ diags(M / (1 + (np.linalg.norm(bend, axis=1) * MEANT) ** 2)) @ H + reach**2 * H.T @ G @ H
    W = csr_matrix((np.ones(m), (np.arange(m), owner)), (m, len(X)))
    return W.T @ E @ W


def wire_energy(A, X, reach=160.0, meant=90.0):
    """The same for a line on its own: straight or one calm bend, never a worm"""
    a, v, b = A.T
    h, g = np.maximum(np.linalg.norm(X[v] - X[a], axis=1), 3.0), np.maximum(np.linalg.norm(X[b] - X[v], axis=1), 3.0)
    r = np.arange(len(A))
    Q = csr_matrix((np.r_[2 / h / (h + g), -2 / h / g, 2 / g / (h + g)], (np.r_[r, r, r], np.r_[a, v, b])), (len(A), len(X)))
    calm = 1 / (1 + (np.linalg.norm(Q @ X, axis=1) * meant) ** 2)  # a rounded corner of the drawing stays
    k = np.flatnonzero((a[1:] == v[:-1]) & (v[1:] == b[:-1]))
    c = reach * np.sqrt(60.0 / g[k] * np.minimum(calm[k], calm[k + 1]))
    T = csr_matrix((np.r_[c, -c], (np.r_[range(len(k)), range(len(k))].astype(int), np.r_[k, k + 1])), (len(k), len(A))) @ Q
    return T.T @ T


def certainty(P, N, ids, cams, px=0.6, floor=1.0, vague=5.0):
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
                A += (np.eye(3) - np.outer(d, d)) / s**2 / 2.5  # neighbouring photos share their errors
        W[v] = A
    return W


def subdivide(quads, n, sharp):
    """One Catmull-Clark step as a matrix. sharp: (a, b) -> how many steps the edge stays sharp"""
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
    hard = diags(on2.astype(float)) @ line + diags(corner.astype(float)) @ I
    point = diags(how) @ hard + diags(1 - how) @ smooth
    M = vstack([point, edge, faces]).tocsr()
    fresh = np.stack([quads, n + of, np.broadcast_to((n + E + np.arange(F))[:, None], (F, 4)), n + np.roll(of, 1, 1)], 2).reshape(-1, 4)
    child = {}
    for i in np.flatnonzero((s > 1) & (s < 50)):
        for v in edges[i]:
            child[tuple(sorted((int(v), int(n + i))))] = s[i] - 1
    return M, fresh, child, edges, of


def rings(quads):
    """Neighbours of every point in turning order, and whether the ring closes"""
    step = defaultdict(dict)
    for q in quads.tolist():
        for i in range(4):
            step[q[i]][q[(i + 1) % 4]] = q[i - 1]  # from the next corner over this face to the previous one
    out = {}
    for v, go in step.items():
        start = [x for x in go if x not in go.values()]
        x = start[0] if start else next(iter(go))
        ring = [x]
        while x in go and len(ring) <= len(go) + 1:
            x = go[x]
            if x == ring[0]:
                break
            ring.append(x)
        out[v] = ring, not start
    return out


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
    bend = S.T @ energy(Q, owner, edge, np.asarray(S @ start)) @ S * alpha
    if len(wire):  # lines on their own, so none of them worms along the sheet
        bend = bend + own.T @ wire_energy(wire, np.asarray(own @ start)) @ own * alpha
    for turn in range(rounds):
        H = []
        for v in range(n):
            if v in W:
                A = firm[v] * W[v] + (np.outer(along[v], along[v]) / 4.0 if along is not None and v in along else 0)
            else:
                A = np.outer(N[v], N[v]) / KEEP**2
            H.append(csr_matrix(A))
        H = O.T @ block_diag(H, "csr") 
        K = kron(bend, identity(3), "csr") + H @ O
        rest = H @ P.ravel() - K @ start.ravel()
        u = splu((B.T @ K @ B + identity(col) * 1e-9).tocsc()).solve(B.T @ rest)
        V = start + (B @ u).reshape(-1, 3)
        d = np.asarray(own @ V) - P
        for v, w in W.items():  # nothing leaves what its photos allow, however much calmer it would be
            firm[v] *= 1 + max(0.0, np.sqrt(d[v] @ w @ d[v]) / 1.5 - 1) ** 2
    return V, np.asarray(own @ V), dict(fine=count, sheet_points=len(owner))
