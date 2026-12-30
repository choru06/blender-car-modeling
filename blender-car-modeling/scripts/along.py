"""Which way the rows of a panel should run: along its edges.

A modeller lays the first row beside the shut line and the next beside that one. Between two edges that are not parallel the rows turn over slowly from one to the other.
That is a cross field: at every edge and every drawn line it is square to it, and in between it changes as little as it can
(Knoeppel 2013, Bommes 2009, Panozzo 2014). It knows nothing of the squares that lie there now, so it also says where they run against the edges."""

from collections import defaultdict

import numpy as np
from scipy.sparse import csr_matrix, diags
from together import balanced

HOLD = 6.0  # how much more an edge counts than one step between two squares
AGAINST = 25.0  # degrees. Halfway between along and across is 45, and nothing is worse
PINCH = 0.45  # a row narrower than this share of what its place asks for is there because of somebody else


BOOK = {}  # what follows from the squares alone, however they lie. The same net is asked about again and again while it settles


def once(what, Q, more, work):
    Q = np.asarray(Q)
    key = what, Q.shape, Q.astype(np.int64).tobytes(), more
    if key not in BOOK:
        if len(BOOK) > 400:
            BOOK.clear()
        BOOK[key] = work()
    return BOOK[key]


def _sides(Q):
    """{edge: squares on it}. To be read, not to be changed"""
    return once("sides", Q, None, lambda: _sides_of(Q))


def _sides_of(Q):
    by = defaultdict(list)
    for f, q in enumerate(np.asarray(Q).tolist()):
        for k in range(4):
            a, b = q[k], q[(k + 1) % 4]
            by[(a, b) if a < b else (b, a)].append(f)
    return by


def field(P, Q, lines=()):
    """One direction for every square, a unit vector in its plane. The other one stands square to it. Second: how sure it is, 0 to 1"""
    P, Q = np.asarray(P, float), np.asarray(Q, int)
    m, C = len(Q), P[Q]
    n = np.cross(C[:, 2] - C[:, 0], C[:, 3] - C[:, 1])
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
    e1 = C[:, 1] - C[:, 0] + C[:, 2] - C[:, 3]
    e1 -= (e1 * n).sum(1)[:, None] * n
    e1 /= np.linalg.norm(e1, axis=1)[:, None] + 1e-12
    e2, mid = np.cross(n, e1), C.mean(1)
    turn = lambda f, d: np.exp(4j * np.arctan2((d * e2[f]).sum(1), (d * e1[f]).sum(1)))
    by, lines = _sides(Q), set(lines)
    inner = [(e, f) for e, f in by.items() if len(f) == 2]
    edge = [(e, g) for e, f in by.items() if len(f) == 1 or e in lines for g in f]
    A, b = csr_matrix((m, m), dtype=complex), np.zeros(m, complex)
    if inner:
        E, F = np.array([e for e, _ in inner]), np.array([f for _, f in inner])
        d = P[E[:, 1]] - P[E[:, 0]]
        w = np.linalg.norm(d, axis=1) / (np.linalg.norm(mid[F[:, 0]] - mid[F[:, 1]], axis=1) + 1e-9)
        t = turn(F[:, 0], d) * np.conj(turn(F[:, 1], d))  # the same direction, seen from the one square and from the other
        A = csr_matrix((np.r_[w, w, -w * t, -w * np.conj(t)], (np.r_[F[:, 0], F[:, 1], F[:, 0], F[:, 1]], np.r_[F[:, 0], F[:, 1], F[:, 1], F[:, 0]])), (m, m))
    E, F = np.array([e for e, _ in edge], int).reshape(-1, 2), np.array([f for _, f in edge], int)
    d = P[E[:, 1]] - P[E[:, 0]]
    long = np.linalg.norm(d, axis=1)
    w = HOLD * long / (np.linalg.norm(mid[F] - P[E].mean(1), axis=1) + 1e-9)
    hold = np.bincount(F, w, m)
    np.add.at(b, F, w * turn(F, d))
    z = balanced(A + diags(hold + 1e-6)).solve(b)
    a = np.angle(z) / 4
    return np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2, np.minimum(np.abs(z), 1)


def nearest(a, n, F):
    """The one of the four ways of the field that lies closest to a direction"""
    G = np.cross(n, F)
    x, y = (a * F).sum(1), (a * G).sum(1)
    return np.where((np.abs(x) >= np.abs(y))[:, None], np.sign(x)[:, None] * F, np.sign(y)[:, None] * G)


def off(P, Q, F):
    """How far the rows and columns through every square turn away from the field, in degrees: 0 along the edges, 45 the worst there is"""
    C = np.asarray(P, float)[np.asarray(Q, int)]
    n = np.cross(C[:, 2] - C[:, 0], C[:, 3] - C[:, 1])
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
    out = np.zeros(len(C))
    for a in (C[:, 1] - C[:, 0] + C[:, 2] - C[:, 3], C[:, 3] - C[:, 0] + C[:, 2] - C[:, 1]):
        a = a / (np.linalg.norm(a, axis=1)[:, None] + 1e-12)
        out = np.maximum(out, np.degrees(np.arccos(np.clip((a * nearest(a, n, F)).sum(1), -1, 1))))
    return np.minimum(out, 45.0)


def first_rows(Q, lines=(), edges=False):
    """See _first_rows. To be read, not to be changed"""
    return once("rows", Q, (frozenset(lines), edges), lambda: _first_rows(Q, lines, edges))


def _first_rows(Q, lines=(), edges=False):
    """The rows that lie right along an edge or a drawn line. Returns (squares, 0 where their width is measured along the first way, 1 along the second, and pairs of them that follow each other)"""
    Q = np.asarray(Q, int)
    by, lines = _sides(Q), {tuple(sorted(map(int, e))) for e in lines}
    on = {e for e, f in by.items() if len(f) == 1} | (lines & set(by))
    at = {}
    for e in on:
        for f in by[e]:
            q = Q[f].tolist()
            k = next(k for k in range(4) if {q[k], q[(k + 1) % 4]} == set(e))
            at[f, k % 2, k] = len(at)  # an edge along the first way: the width is the second
    after = []
    for (f, _w, k), i in at.items():
        q = Q[f].tolist()
        for v, w in ((q[(k + 1) % 4], q[(k + 2) % 4]), (q[k], q[(k + 3) % 4])):  # the rung at either end, and the square behind it
            e = (v, w) if v < w else (w, v)
            for g in by[e] if e not in on else ():
                if g == f:
                    continue
                r = Q[g].tolist()
                j = next(j for j in range(4) if {r[j], r[(j + 1) % 4]} == set(e))
                j = (j + 1) % 4 if r[(j + 1) % 4] == v else (j + 3) % 4  # its edge that goes on from v
                if (g, j % 2, j) in at and at[g, j % 2, j] > i:
                    after.append((i, at[g, j % 2, j]))
    if edges:
        return [tuple(sorted((int(Q[f][k]), int(Q[f][(k + 1) % 4])))) for f, _, k in at]
    return np.array([f for f, *_ in at], int), np.array([1 - w for _, w, _ in at], int), np.array(after, int).reshape(-1, 2)


HOLDS, CLOSE = 6.0, 0.45  # the first row beside a crease is this many times its radius wide, and never slimmer than this share of a plain square


def by_crease(P, on_line, curves, creases, want):
    """How wide the first row beside a crease should be: {edge: mm}. A row close by holds the edge sharp, a wide one lets it round over, so the row says how strong the crease is.
    Where a crease dies away the row opens as slowly as the crease does. creases: {line: {"radius_mm": 8, "fade_mm": [at its start, at its end]}}"""
    out, along_ = {}, {}
    for e, names in on_line.items():
        for n in names & set(creases):
            if n not in curves:
                continue
            if n not in along_:
                X = np.asarray(curves[n], float)
                along_[n] = X, np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
            X, s = along_[n]
            mid = (np.asarray(P[e[0]]) + np.asarray(P[e[1]])) / 2
            t = s[int(np.linalg.norm(X - mid, axis=1).argmin())]
            rule = creases[n]
            r = rule.get("radius_mm")
            r = float(np.mean(r)) if isinstance(r, (list, tuple)) else float(r or 8.0)
            fade = rule.get("fade_mm") or 0
            f0, f1 = fade if isinstance(fade, (list, tuple)) and len(fade) == 2 else (fade, fade)
            left = min(1.0, *(d / f for d, f in ((t, f0), (s[-1] - t, f1)) if f)) if f0 or f1 else 1.0
            plain = float(want(mid))
            mm = float(np.clip(HOLDS * r, CLOSE * plain, plain))
            mm += (1 - left) * (plain - mm)
            key = tuple(sorted(map(int, e)))
            out[key] = min(out.get(key, np.inf), mm)
    return out


def one_width(lu, lv, f, way, after, stiff=60.0, aim=None):
    """The widths of the first rows, evened out along each of them. A row between two edges that are not parallel still opens slowly.
    aim: mm for each of them where a crease asks for a width of its own, else nan"""
    return widths(f, way, after, stiff, aim)(lu, lv)


def widths(f, way, after, stiff=60.0, aim=None):
    """one_width for rows that are asked again and again"""
    if not len(f):
        return lambda lu, lv: (lu, lv)
    n, (i, j) = len(f), after.T
    L = csr_matrix((np.r_[np.full(2 * len(i), -stiff), np.full(2 * len(i), stiff)], (np.r_[i, j, i, j], np.r_[j, i, i, j])), (n, n))
    own, asked = np.ones(n), np.isfinite(aim) if aim is not None else np.zeros(n, bool)
    own[asked] = 4.0
    solve, wish = balanced(L + diags(own)).solve, np.log(aim[asked]) if asked.any() else 0.0

    def calm(lu, lv):
        b = np.log(np.maximum(np.where(way == 0, lu[f, 0], lv[f, 0]), 1e-6))
        b[asked] = 0.5 * b[asked] + 0.5 * np.minimum(wish, b[asked])  # it comes closer to a sharp crease. A soft one does not push it away: in a slim strip that would squeeze the row beside it
        w = np.exp(solve(own * b))
        lu, lv = lu.copy(), lv.copy()
        for k, x in ((0, lu), (1, lv)):
            x[f[way == k], 0] = w[way == k]
        return lu, lv

    return calm


def uneven(P, Q, lines=()):
    """How steady the first rows are: for every one of them the largest step off its own calm width, as a share. Returns (squares, share)"""
    f, way, after = first_rows(Q, lines)
    C = np.asarray(P, float)[np.asarray(Q, int)]
    u, v = C[:, 1] - C[:, 0] + C[:, 2] - C[:, 3], C[:, 3] - C[:, 0] + C[:, 2] - C[:, 1]
    lu, lv = (np.linalg.norm(x, axis=1)[:, None] / 2 + 1e-9 for x in (u, v))
    a, b = one_width(lu, lv, f, way, after, 12.0)
    now, calm = (np.where(way == 0, x[f, 0], y[f, 0]) for x, y in ((lu, lv), (a, b)))
    return f, np.abs(now / np.maximum(calm, 1e-9) - 1)


def pinched(P, Q, want, owner=None):
    """Rows that run on into a place where they are not needed: of three side by side in one panel every one is far narrower than the place asks for, and together they would make one.
    That is density handed on by a neighbour. want: mm for every square. A single slim row beside an edge is meant so and does not count"""
    P, Q = np.asarray(P, float), np.asarray(Q, int)
    C, by = P[Q], _sides(Q)
    l = np.linalg.norm(np.roll(C, -1, 1) - C, axis=2)
    out, name = np.zeros(len(Q), bool), [str(o).split("~")[0].split(".")[0] for o in owner] if owner is not None else [""] * len(Q)
    key = lambda a, b: (a, b) if a < b else (b, a)
    for f, q in enumerate(Q.tolist()):
        for k in (0, 1):  # the row runs across edges k and k + 2, its width is theirs
            wide = lambda g, i: (l[g][i % 4] + l[g][(i + 2) % 4]) / 2
            three = [wide(f, k)]
            for i in (k + 1, k + 3):
                e = key(q[i % 4], q[(i + 1) % 4])
                g = [x for x in by[e] if x != f]
                if not g or name[g[0]] != name[f]:
                    break
                r = Q[g[0]].tolist()
                j = next(j for j in range(4) if key(r[j], r[(j + 1) % 4]) == e)
                three.append(wide(g[0], j + 1))
            if len(three) == 3 and max(three) < PINCH * want[f] and sum(three) < 1.2 * want[f]:
                out[f] = True
    return out


def three_sided(P, Q, lines=()):
    """Squares that are triangles to the eye: one corner is all but flat, or one side is all but gone. Second: which of them stand at an edge or a line, where the light shows them most"""
    P, Q = np.asarray(P, float), np.asarray(Q, int)
    C = P[Q]
    e = np.roll(C, -1, 1) - C
    l = np.linalg.norm(e, axis=2) + 1e-9
    u = e / l[..., None]
    corner = np.degrees(np.arccos(np.clip(-(np.roll(u, 1, 1) * u).sum(2), -1, 1)))
    two = np.minimum(l[:, 0] + l[:, 2], l[:, 1] + l[:, 3]) / 2  # a slim square is no triangle: its short sides are both short
    out = (corner.max(1) > 152) | (l.min(1) < 0.15 * two)
    lines = {tuple(sorted(map(int, x))) for x in lines}
    at = {v for x, f in _sides(Q).items() if len(f) == 1 or x in lines for v in x}
    return out, out & np.isin(Q, list(at)).any(1)


def report(P, Q, owner, lines, want):
    """The rows against the edges, and the rows that crowd, in numbers and places. On the half with y > 0"""
    P, Q = np.asarray(P, float), np.asarray(Q, int)
    C = P[Q]
    area = np.linalg.norm(np.cross(C[:, 2] - C[:, 0], C[:, 3] - C[:, 1]), axis=1) / 200  # cm2
    F, _sure = field(P, Q, lines)
    turn, tight, half = off(P, Q, F), pinched(P, Q, want, owner), C.mean(1)[:, 1] >= -1e-6
    name = np.array([str(o).split("~")[0].split(".")[0] for o in owner])
    o = np.argsort(turn[half])
    front, off_width = uneven(P, Q, lines)
    mine = half[front] if len(front) else np.zeros(0, bool)
    three, at_edge = three_sided(P, Q, lines)
    corner = [dict(panel=str(p), at_mm=np.round(C[i].mean(0)).astype(int).tolist()) for i, p in zip(np.flatnonzero(at_edge & half), name[at_edge & half])]
    at = np.cumsum(area[half][o]) / max(area[half].sum(), 1e-9)
    worst = []
    for p in np.unique(name[half]):
        i = np.flatnonzero(half & (name == p))
        bad = i[turn[i] > AGAINST]
        if area[bad].sum() > 20 and area[bad].sum() > 0.1 * area[i].sum():
            worst.append(dict(panel=str(p), cm2=round(float(area[bad].sum())), share=round(float(area[bad].sum() / area[i].sum()), 2), degrees=round(float(turn[bad].mean())), at_mm=np.round(np.average(C[bad].mean(1), axis=0, weights=area[bad])).astype(int).tolist()))
    crowd = [dict(panel=str(p), squares=int(tight[half & (name == p)].sum()), at_mm=np.round(C[tight & half & (name == p)].reshape(-1, 3).mean(0)).astype(int).tolist()) for p in np.unique(name[half & tight])]
    return dict(
        off_deg=[round(float(turn[half][o][min(np.searchsorted(at, s), len(o) - 1)]), 1) for s in (0.5, 0.9)] if len(o) else [0.0, 0.0],
        like_triangles=int((three & half).sum()), like_triangles_at_edges=int((at_edge & half).sum()), corners=corner[:20], front_row_uneven=round(float((off_width[mine] > 0.2).mean()) if mine.any() else 0.0, 3), against_share=round(float(area[half & (turn > AGAINST)].sum() / max(area[half].sum(), 1e-9)), 3), against=sorted(worst, key=lambda x: -x["cm2"]), crowded=int((tight & half).sum()), crowds=sorted(crowd, key=lambda x: -x["squares"]),
    )  # fmt: skip
