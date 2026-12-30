"""Lines and sheet are made fair together. What photos show stays, what they cannot show becomes as calm as possible.

A traced line is exact across the view and vague along it. Holding it rigid turns that vagueness into worms in the
lines and dents in the sheet. So every line point gets the certainty its photos really give, direction by direction."""

from collections import defaultdict
import cv2 as cv
import numpy as np
from scipy.sparse import bsr_matrix, csr_matrix, diags, identity, kron, vstack
from scipy.optimize import isotonic_regression
from scipy.sparse.linalg import splu
import shell_net as net
from together import balanced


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
ONE = 300.0  # how strongly the sheet is drawn to a single bend between folds
RINGS = 4  # fine rows in one quad of the cage, two subdivisions
LEAN = 0.0  # share of plain bending beside the change of bending
KEEP = 4.0  # mm a point between the lines may leave the first sheet: enough for waves, too little to change the volume
MEANT = 100.0  # bends tighter than this radius in mm are taken for design


def across(N):
    """n x 3n: the part of a vector per point that stands on the sheet"""
    m = len(N)
    return csr_matrix((N.ravel(), (np.repeat(np.arange(m), 3), np.arange(3 * m))), (m, 3 * m))


def remembered(f):
    """The net stays the same while its points move, so its rows are looked up only once"""
    known = {}

    def g(Q, edge):
        k = (hash(np.ascontiguousarray(Q).tobytes()), hash(np.asarray(edge).tobytes()), len(Q))
        if k not in known:
            if len(known) >= 6:
                known.pop(next(iter(known)))
            known[k] = f(Q, edge)
        return known[k]

    return g


def blocks(H):
    """3 x 3 matrices down the diagonal"""
    H = np.ascontiguousarray(H, float)
    return bsr_matrix((H, np.arange(len(H)), np.arange(len(H) + 1))).tocsr()


@remembered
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
    F = balanced(K).solve((T * on[:, None, None]).reshape(n, 9)).reshape(n, 3, 3)
    return F / (np.trace(F, axis1=1, axis2=2)[:, None, None] + 1e-12)


def spread(S, x):
    return None if x is None else np.maximum(np.asarray(S @ x), 1e-3)


def spread_way(S, F):
    return None if F is None else np.asarray(S @ F.reshape(len(F), 9))


def energy(Q, owner, edge, X, reach=160.0, way=None, calm=None):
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
    if calm is not None:  # an agent may ask for more calm in one place, or for less where a real edge was ironed out
        w *= np.sqrt(calm[owner[p]] * calm[owner[q]])
    j = np.arange(len(k))
    G = diags(reach * np.sqrt(w)) @ csr_matrix((np.r_[np.ones(len(k)), -np.ones(len(k))], (np.r_[j, j], np.r_[k, m])), (len(k), len(A)))
    E = (G @ K).T @ (G @ K)
    if LEAN:
        E = E + LEAN * K.T @ diags(area[v] / (1 + (np.abs(bend) * MEANT) ** 2)) @ K
    W = kron(csr_matrix((np.ones(len(Y)), (np.arange(len(Y)), owner)), (len(Y), len(X))), identity(3), "csr")
    return W.T @ E @ W


def one_hump(k, h):
    """The nearest run with a single hump (or hollow) of the bend, and how far, in radians, the sheet leans off it"""
    if len(k) < 5:
        return k.copy(), np.zeros(len(k))
    best = None
    for s in (1, -1):
        y = s * k
        p = int(np.argmax(y))
        f = np.concatenate([isotonic_regression(y[: p + 1], weights=h[: p + 1]).x, isotonic_regression(y[p + 1 :], weights=h[p + 1 :], increasing=False).x if p + 1 < len(y) else []])
        run = np.cumsum(h) / h.sum()
        ways = [f] if f[0] >= 0 or f[-1] >= 0 else [np.minimum(f, 0.0), np.maximum(f, 0.0)]  # round, hollow, round again is no single bend, however smooth
        for g in ways:
            c = np.cumsum((y - g) * h)
            r = np.abs(c - c[-1] * run)
            if best is None or (r * h).sum() < (best[1] * h).sum():
                best = (s * (g + c[-1] / h.sum()), r)  # the crown as a whole is not in question, only how it runs
    return best


def one_bend(k, h):
    """How far the sheet leans off, in radians, from the calmest run with a single hump (or hollow) of the bend.

    The fit keeps the mean of the bend in every stretch, so the lean comes back to zero after each wave.
    A car panel without folds is round or hollow, and changes from one to the other at most once."""
    return one_hump(k, h)[1]


def windows(n, s, most=900.0):
    """A long row is read in pieces: over the whole flank a car may bend more than once. Shorter pieces would let the long waves of a door pass"""
    long = s[-1] - s[0]
    if long <= most:
        return [(0, n)] if n >= 6 else []
    first = np.linspace(s[0], s[-1] - most, int(np.ceil((long - most) / (most / 2))) + 1)  # half over half, or a wave hides at the seam
    cut = [(int(np.searchsorted(s, a - 1e-6)), int(np.searchsorted(s, a + most + 1e-6))) for a in first]
    return [(a, b) for a, b in cut if b - a >= 6]


@remembered
def rows_of(Q, edge):
    """Straight rows of points from fold to fold"""
    A, _, _, _ = rows_through(Q, edge)
    nxt = {}
    for a, v, b in A.tolist():
        if not edge[v]:
            nxt[(a, v)], nxt[(b, v)] = b, a
    out, seen = [], set()
    for a, v in list(nxt):
        if (a, v) in seen or ((nxt[(a, v)], v) in seen):
            continue
        back, now = v, a  # walk to one end first
        guard = 0
        while (back, now) in nxt and guard < 5000:
            back, now, guard = now, nxt[(back, now)], guard + 1
        row, back, now, guard = [now], now, back, 0
        while guard < 5000:
            row.append(now)
            if (back, now) not in nxt:
                break
            seen.add((back, now))
            seen.add((nxt[(back, now)], now))
            back, now, guard = now, nxt[(back, now)], guard + 1
        out.append(row)
    return out


def single_bend(Q, owner, edge, X, calm=None):
    """Pulls the bend of every row towards its nearest run with one hump. (matrix 3n x 3n, right side)

    Slow change alone lets a sheet ring between lines that are a little off: round, hollow, round. This says what a car sheet does instead."""
    Y = X[owner]
    N = net.normals(Y, Q)
    area = np.zeros(len(Y))
    d1, d2 = Y[Q[:, 2]] - Y[Q[:, 0]], Y[Q[:, 3]] - Y[Q[:, 1]]
    for i in range(4):
        np.add.at(area, Q[:, i], np.linalg.norm(np.cross(d1, d2), axis=1) / 8)
    A, goal = [], []
    for row in rows_of(Q, edge):
        r = np.array(row)
        a = RINGS if edge[r[0]] else 1
        b = len(r) - (RINGS if edge[r[-1]] else 1)
        if b - a < 7:
            continue
        P = Y[r]
        h = np.maximum(np.linalg.norm(np.diff(P, axis=0), axis=1), 3.0)
        l, g = h[:-1], h[1:]
        k = ((2 / l / (l + g))[:, None] * P[:-2] - (2 / l / g)[:, None] * P[1:-1] + (2 / g / (l + g))[:, None] * P[2:])
        k = (k * N[r[1:-1]]).sum(1)[a - 1 : b - 1]
        w = ((l + g) / 2)[a - 1 : b - 1]
        s = np.cumsum(w)
        if s[-1] - s[0] < 120:
            continue
        total, count = np.zeros(len(k)), np.zeros(len(k))
        for i, j in windows(len(k), s):
            total[i:j] += one_hump(k[i:j], w[i:j])[0]
            count[i:j] += 1
        ok = count > 0
        A.append(np.stack([r[a - 1 : b - 1], r[a:b], r[a + 1 : b + 1]], 1)[ok])
        goal.append((total / np.maximum(count, 1))[ok])
    if not A:
        return None, None
    A, goal = np.vstack(A), np.concatenate(goal)
    a, v, b = A.T
    h, g = np.maximum(np.linalg.norm(Y[v] - Y[a], axis=1), 3.0), np.maximum(np.linalg.norm(Y[b] - Y[v], axis=1), 3.0)
    n = np.arange(len(A))
    D = csr_matrix((np.r_[2 / h / (h + g), -2 / h / g, 2 / g / (h + g)], (np.r_[n, n, n], np.r_[a, v, b])), (len(A), len(Y)))
    K = across(N[v]) @ kron(D, identity(3), "csr")
    w = area[v] * (1.0 if calm is None else calm[owner[v]])
    W = kron(csr_matrix((np.ones(len(Y)), (np.arange(len(Y)), owner)), (len(Y), len(X))), identity(3), "csr")
    K = K @ W
    return K.T @ diags(w) @ K, K.T @ (w * goal)


def wire_energy(A, X, normals, reach=160.0, meant=90.0, calm=None):
    """The same for a line on its own: straight or one calm bend, never a worm. 3n x 3n"""
    a, v, b = A.T
    h, g = np.maximum(np.linalg.norm(X[v] - X[a], axis=1), 3.0), np.maximum(np.linalg.norm(X[b] - X[v], axis=1), 3.0)
    r = np.arange(len(A))
    Q = csr_matrix((np.r_[2 / h / (h + g), -2 / h / g, 2 / g / (h + g)], (np.r_[r, r, r], np.r_[a, v, b])), (len(A), len(X)))
    bent = 1 / (1 + (np.linalg.norm(Q @ X, axis=1) * meant) ** 2)  # a rounded corner of the drawing stays
    k = np.flatnonzero((a[1:] == v[:-1]) & (v[1:] == b[:-1]))
    c = reach * np.sqrt(60.0 / g[k] * np.minimum(bent[k], bent[k + 1]) * (1.0 if calm is None else calm[k]))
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


def keeping(n, keep, knobs):
    """How far, in mm, each point between the lines may rise or sink"""
    out = np.full(n, float(keep))
    if knobs.get("lit") is not None:
        out[~knobs["lit"]] = min(keep, KEEP)
    if knobs.get("hold") is not None:
        out = out / knobs["hold"]
    return out


def threads(on, lines=None):
    """Every line as triples of points, and how calm each has to be"""
    rows = [((a, v, b), (lines or {}).get(n.rstrip("~"), 1.0)) for n, seq in on.items() for a, v, b in zip(seq[:-2], seq[1:-1], seq[2:]) if len({a, v, b}) == 3]
    return np.array([r[0] for r in rows], int).reshape(-1, 3), np.array([r[1] for r in rows], float)


def solve(P, start, quads, folds, on, middle, W, alpha=60.0, rounds=5, along=None, levels=2, knobs=None):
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
    knobs = knobs or {}
    wire, tame = threads(on, knobs.get("lines"))
    V = start.copy()
    still = keeping(n, KEEP, dict(knobs, lit=None))
    N = net.normals(P, quads)
    # A point inside a sheet only rises or sinks, so nothing can slide or fold. A point on a line moves as its photos allow.
    I, J, B, col = [], [], [], 0
    for v in range(n):
        if v in knobs.get("still", ()):
            continue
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
    bend = S3.T @ energy(Q, owner, edge, np.asarray(S @ start), way=spread_way(S, flow(P, quads, sharp)), calm=spread(S, knobs.get("calm"))) @ S3 * alpha
    if len(wire):  # lines on their own, so none of them worms along the sheet
        bend = bend + O.T @ wire_energy(wire, np.asarray(own @ start), N, calm=tame) @ O * alpha
    soft = spread(S, knobs.get("calm"))
    pull, push_ = csr_matrix((3 * n, 3 * n)), np.zeros(3 * n)
    for turn in range(rounds + (3 if ONE else 0)):  # the last rounds only choose the single bends
        if ONE and turn >= rounds:  # any earlier and it would freeze a crown that has not risen yet
            E, e = single_bend(Q, owner, edge, np.asarray(S @ V), soft)
            if E is not None:
                pull, push_ = S3.T @ E @ S3 * alpha * ONE, S3.T @ e * alpha * ONE
        H = []
        for v in range(n):
            if v in W:
                A = firm[v] * W[v] + (np.outer(along[v], along[v]) / 4.0 if along is not None and v in along else 0)
            else:
                A = np.outer(N[v], N[v]) / still[v] ** 2
            H.append(A)
        H = O.T @ blocks(H)
        K = bend + pull + H @ O
        rest = H @ P.ravel() + push_ - K @ start.ravel()
        u = balanced(B.T @ K @ B + identity(col) * 1e-9).solve(B.T @ rest)
        V = start + (B @ u).reshape(-1, 3)
        d = np.asarray(own @ V) - P
        for v, w in W.items():  # nothing leaves what its photos allow, however much calmer it would be
            firm[v] *= 1 + max(0.0, np.sqrt(d[v] @ w @ d[v]) / 1.5 - 1) ** 2
    return V, np.asarray(own @ V), dict(fine=count, sheet_points=len(owner))


def finished(n, quads, folds, levels=2):
    """The finished skin at the points of the cage, as a matrix"""
    S, q, at, count = None, quads, dict(folds[0]), n
    for _ in range(levels):
        M, q, at, *_e = subdivide(q, count, at)
        S, count = M if S is None else M @ S, M.shape[0]
    return S[:n].tocsr()


def skin(V, quads, folds):
    return np.asarray(finished(len(V), quads, folds) @ V)


def lay(T, V, quads, folds, held, onto, given=(), rounds=3):
    """Control points so that the whole finished skin lies on the sheet, not only the corners of the squares.

    T: where the corners belong. onto: fine points, parent square -> where they belong and the way across"""
    n, h = len(V), np.array(sorted(held))
    S, q, at, count, parent = None, quads, dict(folds[0]), n, np.arange(len(quads))
    for _ in range(2):
        M, q, at, *_e = subdivide(q, count, at)
        S, count, parent = M if S is None else M @ S, M.shape[0], np.repeat(parent, 4)
    S = S.tocsr()
    rest = np.setdiff1d(np.arange(n), h)
    V = V.copy()
    own = S[:n]
    V[h] = splu(own[h][:, h].tocsc()).solve(np.asarray(T[h] - own[h][:, rest] @ V[rest]))
    of = np.zeros(count, int)
    for i in range(4):
        of[q[:, i]] = parent
    fine = np.arange(n, count)
    A3 = kron(own[h][:, h], identity(3), "csr")
    firm = diags(np.repeat(np.where(np.isin(h, list(given)), 400.0, 0.1), 3))  # rims another part has settled are not touched
    for _ in range(rounds):
        X = np.asarray(S @ V)
        Y, N = onto(X[fine], of[fine])
        ok = ~np.isnan(Y[:, 0])
        i, N, r = fine[ok], N[ok], ((Y - X[fine])[ok] * N[ok]).sum(1)
        D = across(N) @ kron(S[i][:, h], identity(3), "csr")
        K = D.T @ D + A3.T @ firm @ A3 + identity(3 * len(h)) * 1e-6
        b = D.T @ r + A3.T @ (firm @ (T[h] - X[h]).ravel())
        V[h] += balanced(K).solve(b).reshape(-1, 3)
    return V


def lay_even(T, quads, folds, onto, on_line, curves, middle, rounds=4, slide=0.3):
    """Control points that make the finished skin lie on the sheet and its edges on their lines, and are a good net themselves.

    A point of the net only has to be right across the sheet and across its line. Along them it stays where the net wants it. Asking for more
    pulls the control points of uneven squares far past each other, and what is modelled is no longer what the net was made for.
    on_line: edges of the net -> the lines they lie on. T: where the points belong"""
    n = len(T)
    S, q, at, count, parent = None, quads, dict(folds[0]), n, np.arange(len(quads))
    step = []
    for _ in range(2):
        M, q, at, edges, _of = subdivide(q, count, at)
        step.append((count, {(int(a), int(b)): i for i, (a, b) in enumerate(edges)}))
        S, count, parent = M if S is None else M @ S, M.shape[0], np.repeat(parent, 4)
    S = S.tocsr()
    of = np.zeros(count, int)
    for i in range(4):
        of[q[:, i]] = parent
    new = lambda k, a, b: step[k][0] + step[k][1][min(a, b), max(a, b)]
    names, rail = defaultdict(set), {}  # helpers only divide the sheet. A point on them needs the sheet and nothing else
    for (a, b), found in on_line.items():
        a, b = int(a), int(b)
        real = sorted(k for k in found if not k.startswith(("F_", "C_")) and k in curves)
        if not real or (min(a, b), max(a, b)) not in step[0][1]:
            continue
        X = np.asarray(curves[real[0]], float) * [1, -1 if T[a, 1] + T[b, 1] < 0 else 1, 1]
        c = new(0, a, b)
        for v in (a, b, c, new(1, a, c), new(1, c, b)):
            rail[v] = X
        names[a] |= set(real)
        names[b] |= set(real)
    sure = np.array(sorted({v for v, k in names.items() if len(k) > 1} | {k[0] for k in folds[0] if len(k) == 1}), int)
    met = defaultdict(int)
    for (a, b), found in on_line.items():
        if any(not k.startswith(("F_", "C_")) and k in curves for k in found):
            met[int(a)] += 1
            met[int(b)] += 1
    tips = np.array(sorted({v for v, k in met.items() if k == 1} - set(sure.tolist()) - set(middle)), int)  # a line that runs out keeps its end, but may give a little
    loose = np.setdiff1d(np.arange(n), sure)
    mid = np.array(sorted(middle), int)
    anchors = set(sure.tolist())
    bare = np.array([v for v in rail if v >= n or v not in anchors], int)
    big = lambda A: kron(A, identity(3), "csr")
    own = big(S[:n])
    fine = np.arange(n, count)
    V = np.array(T, float)
    N0 = net.normals(T, quads)
    sheet, line = big(S[fine]), big(S[bare])
    sidew = csr_matrix((np.ones(len(mid)), (np.arange(len(mid)), 3 * mid + 1)), (len(mid), 3 * n))
    fixed = own[np.repeat(3 * sure, 3) + np.tile(np.arange(3), len(sure))]
    ends = own[np.repeat(3 * tips, 3) + np.tile(np.arange(3), len(tips))]
    lone = defaultdict(int)
    for f in np.asarray(quads).tolist():
        for i in range(4):
            lone[min(f[i], f[i - 1]), max(f[i], f[i - 1])] += 1
    lip = np.array(sorted({v for e, k in lone.items() if k == 1 for v in e if v in rail} - set(sure.tolist()) - set(middle) - set(tips.tolist())), int)  # on a gap a point has one across from it, so it keeps its place there
    lips = own[np.repeat(3 * lip, 3) + np.tile(np.arange(3), len(lip))]
    # These two projectors depend only on the starting cage.
    free = blocks(np.eye(3) - (N0[loose, :, None] * N0[loose, None, :]) * 0.99) if len(loose) else csr_matrix((0, 0))
    free.eliminate_zeros()
    pick = csr_matrix((np.ones(3 * len(loose)), (np.arange(3 * len(loose)), np.repeat(3 * loose, 3) + np.tile(np.arange(3), len(loose)))), (3 * len(loose), 3 * n))
    sliding = slide * free @ pick
    # Rail sampling is constant across solver steps. Evaluate all points on one rail together.
    rails = defaultdict(list)
    for i, v in enumerate(bare):
        rails[id(rail[v])].append(i)
    segments = []
    for indices in rails.values():
        curve = rail[bare[indices[0]]]
        d = np.diff(curve, axis=0)
        length2 = (d * d).sum(1)
        chunk = max(1, 65536 // len(d))
        for first in range(0, len(indices), chunk):
            segments.append((np.array(indices[first:first + chunk]), curve[:-1], d, length2 + 1e-12))
    for _ in range(rounds):
        X = np.asarray(S @ V)
        Y, N = onto(X[fine], of[fine])
        ok = ~np.isnan(Y[:, 0])
        rows = [across(np.where(ok[:, None], N, 0)) @ sheet]
        want = [np.where(ok, (np.nan_to_num(Y - X[fine]) * np.nan_to_num(N)).sum(1), 0)]
        G, along = np.zeros((len(bare), 3)), np.zeros((len(bare), 3))
        for ii, a, d, denom in segments:
            xe = X[bare[ii], None]
            t = np.clip(((xe - a) * d).sum(2) / denom, 0, 1)
            g = a + t[:, :, None] * d - xe
            k = (g * g).sum(2).argmin(1)
            delta = g[np.arange(len(k)), k]
            # Keep the original 3-vector arithmetic. Tiny changes in normals can
            # change discrete decisions downstream when a crease is nearly flat.
            for i, step, shift in zip(ii, d[k], delta):
                along[i] = step / (np.linalg.norm(step) + 1.e-12)
                G[i] = shift - (shift @ along[i]) * along[i]
        A = blocks(np.eye(3) - along[:, :, None] * along[:, None, :]) if len(bare) else csr_matrix((0, 3 * n))
        A.eliminate_zeros()
        rows.append(6 * A @ line if len(bare) else A)
        want.append(6 * G.ravel())
        rows.append(20 * fixed), want.append(20 * (T[sure] - X[sure]).ravel())
        rows.append(20 * sidew), want.append(-20 * V[mid, 1])
        rows.append(lips), want.append((T[lip] - X[lip]).ravel())
        rows.append(0.5 * ends), want.append(0.5 * (T[tips] - X[tips]).ravel())
        # along the sheet a point stays where the net has it
        rows.append(sliding), want.append(slide * np.asarray(free @ (T - V)[loose].ravel()))
        D, r = vstack(rows).tocsr(), np.concatenate(want)
        V = V + balanced(D.T @ D + identity(3 * n) * 1e-6).solve(D.T @ r).reshape(-1, 3)
    return V


def settle(P, V, quads, folds, lines, middle, rounds=6):
    """The sheet has its shape, now every line slides along it until it lies where it was drawn.

    Shaping trades a few mm of a line's place for calm. A shut line or a fuel door shows that as a kink, although the metal is smooth.
    Sliding along the sheet leaves its shape alone. P: where the lines were drawn. Returns control points, skin at the cage points, mm slid"""
    n = len(P)
    sharp, fold = folds
    S, q, at, count = None, quads, dict(sharp), n
    for _ in range(2):
        M, q, at, *_e = subdivide(q, count, at)
        S, count = M if S is None else M @ S, M.shape[0]
    own = S[:n]
    way, meets = {}, defaultdict(int)
    for seq in lines:
        for a, v, b in zip([seq[0], *seq[:-1]], seq, [*seq[1:], seq[-1]]):
            t = P[b] - P[a]
            way[v] = t / (np.linalg.norm(t) + 1e-9)
            meets[v] += 1
    V, k = V.copy(), np.array(sorted(way), int)
    if not len(k):
        return V, np.asarray(own @ V), 0.0
    T, node = np.array([way[v] for v in k]), np.array([meets[v] > 1 for v in k])
    for _ in range(rounds):
        X = np.asarray(own @ V)
        N = net.normals(X, quads)[k]
        d = P[k] - X[k]
        d -= (d * N).sum(1)[:, None] * N
        u = T - (T * N).sum(1)[:, None] * N
        u /= np.linalg.norm(u, axis=1)[:, None] + 1e-9
        d -= np.where(node, 0.0, (d * u).sum(1))[:, None] * u  # along itself a line may slip
        V[k] += d
        mid = [v for v in k if v in middle]
        V[mid, 1] = 0.0
    slid = np.linalg.norm(np.asarray(own @ V)[k] - X[k], axis=1)
    return V, np.asarray(own @ V), float(slid.max())
