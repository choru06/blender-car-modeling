"""What one sees when a door stands open: the inner side of the door with its hem and shut face, and the frame in the body it closes on.

A door is two sheets. The outer one is folded around the edge of the inner one, the inner one goes back a finger's width from the edge, down some 30 mm and across.
The body answers with a step on which the seal lies, goes on inward and ends in a flange. Everything here is laid along one clean line, the outline of the part
that opens, taken off the finished metal. Nothing of the outer skin is touched."""

from collections import defaultdict

import anatomy
import numpy as np
from finish import ease, evened
from iron import unit
from scipy.spatial import cKDTree

# rows of the shut face, from the edge inward: (mm from the edge, mm below the skin)
FACE = {
    "door": [(2.2, 2.7), (8.5, 2.9), (10.5, 3.6), (11.6, 5.5), (13.0, 29.0), (14.0, 31.5), (16.5, 33.0), (45.0, 34.6)],
    "hood": [(2.2, 2.7), (8.5, 2.9), (10.5, 3.4), (12.5, 5.0), (17.0, 15.0), (19.5, 17.0), (62.0, 18.4)],
    "gate": [(2.2, 2.7), (8.5, 2.9), (10.5, 3.6), (11.8, 5.5), (14.0, 25.0), (15.5, 27.5), (45.0, 29.6)],
}
CARD = {"door": 32.0, "hood": 16.2, "gate": 26.8}  # mm below the skin, the sheet that closes the inside. Its ragged border hides behind the shut face and the window frame, which reach a little further into the car
COARSE = {"door": 2, "hood": 4, "gate": 2}  # squares of the skin that make one of this sheet, each way
# the frame in the body: (mm from the outline of the door inward, mm below the skin). The first two go down behind the neighbour's flange
FRAME = {
    "door": [(-4.4, 24.0), (-4.2, 40.0), (-2.0, 42.0), (19.0, 43.0), (22.0, 45.5), (23.5, 72.0), (26.0, 75.0), (38.0, 76.0)],
    "hood": None,
    "gate": [(-4.4, 24.0), (-4.2, 35.0), (-2.0, 37.0), (18.0, 38.0), (21.0, 40.0), (23.0, 62.0), (36.0, 64.0)],
}
KIND = {"front_door": "door", "rear_door": "door", "hood": "hood", "gate": "gate"}
STEP = 9.0  # mm between two points along an outline


def loop_of(P, N, edges, bridge=70.0):
    """Edges in any order -> one closed line, evenly spaced, with the way out of the metal along it"""
    near = defaultdict(list)
    for a, b in edges:
        near[a].append(b), near[b].append(a)
    left, runs = {tuple(sorted(e)) for e in edges}, []
    while left:
        a, b = next((e for e in left if len(near[e[0]]) == 1 or len(near[e[1]]) == 1), next(iter(left)))
        if len(near[a]) != 1 and len(near[b]) == 1:
            a, b = b, a
        left.discard(tuple(sorted((a, b))))
        run = [a, b]
        for _ in range(2):
            while True:
                nxt = next((c for c in near[run[-1]] if tuple(sorted((run[-1], c))) in left), None)
                if nxt is None:
                    break
                left.discard(tuple(sorted((run[-1], nxt))))
                run.append(nxt)
            run = run[::-1]
        runs.append(run)
    size = lambda r: np.linalg.norm(np.diff(P[r], axis=0), axis=1).sum()
    runs = [r for r in runs if size(r) > 12]
    if not runs:
        return None
    line = runs.pop(int(np.argmax([size(r) for r in runs])))
    while runs:  # corners are open where one part hands over to the next
        d = [(np.linalg.norm(P[line[-1]] - P[r[e]]), k, e) for k, r in enumerate(runs) for e in (0, -1)]
        far, k, e = min(d)
        if far > bridge:
            break
        r = runs.pop(k)
        line += r if e == 0 else r[::-1]
    if np.linalg.norm(P[line[0]] - P[line[-1]]) > bridge:
        return None
    X, n = P[line + line[:1]], N[line + line[:1]]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
    keep = np.r_[True, np.diff(s) > 1e-6]
    X, n, s = X[keep], n[keep], s[keep]
    m = max(24, int(s[-1] / STEP))
    u = np.linspace(0, s[-1], m + 1)[:-1]
    at = lambda Y: np.stack([np.interp(u, s, c) for c in Y.T], 1)
    return at(X), unit(calm(unit(at(n)), 5))


def calm(x, rounds):
    for _ in range(rounds):
        x = 0.5 * x + 0.25 * (np.roll(x, 1, 0) + np.roll(x, -1, 0))
    return x


def inward(X, N):
    """The way from the outline into the part, along its skin"""
    t = unit(np.roll(X, -1, 0) - np.roll(X, 1, 0))
    o = unit(np.cross(N, t))
    c, m = X.mean(0), unit(N.mean(0))
    turn = (np.cross(X - c, np.roll(X, -1, 0) - c) @ m).sum()
    return o if turn > 0 else -o


def inset(X, N, o, s):
    """The outline moved by s mm along the skin. Where a corner is tighter than that, points that would cross are spread between their neighbours"""
    if abs(s) < 1e-6:
        return X.copy()
    m = len(X)
    fine = np.concatenate([X + (np.roll(X, -1, 0) - X) * k / 4 for k in range(4)])
    Y = X + o * s
    ok = cKDTree(fine).query(Y)[0] > abs(s) - 0.35 * min(abs(s), 3.0) - 0.2
    if ok.sum() < 8:
        return Y
    i = np.flatnonzero(ok)
    k = np.r_[i - m, i, i + m]
    return np.stack([np.interp(np.arange(m), k, Y[k % m, c]) for c in range(3)], 1)


def ribbon(rows):
    """Closed rows of points -> quads between them"""
    m, n = len(rows[0]), len(rows)
    a = np.arange(m)
    Q = np.vstack([np.stack([a + k * m, (a + 1) % m + k * m, (a + 1) % m + (k + 1) * m, a + (k + 1) * m], 1) for k in range(n - 1)])
    return np.vstack(rows), Q


def facing(mesh, row, way):
    """The same quads, turned over if need be, so that the strip of this row looks the given way"""
    P, Q = mesh
    m = len(way)
    q = Q[row * m : (row + 1) * m]
    n = np.cross(P[q[:, 2]] - P[q[:, 0]], P[q[:, 3]] - P[q[:, 1]])
    return (P, Q) if (n * way).sum() > 0 else (P, Q[:, ::-1])


def tube(X, r, n=8):
    """A round seal along a closed line"""
    t = unit(np.roll(X, -1, 0) - np.roll(X, 1, 0))
    a = unit(np.cross(t, unit(X - X.mean(0))))
    b = np.cross(t, a)
    return ribbon([X + r * (np.cos(w) * a + np.sin(w) * b) for w in np.linspace(0, 2 * np.pi, n + 1)])


def _outward(mesh):
    P, Q = mesh
    c = P.reshape(9, -1, 3)[:8].mean(0)
    m = len(c)
    return facing(mesh, 0, P[:m] - c)


def blocks(body, keep, step=4):
    """The sheet squares of some panels, taken together four by four or two by two -> quads"""
    k = np.flatnonzero(keep & (body["kind"] == 0))
    f, c, Q = body["field"][k], body["cell"][k], body["quads"][k]
    a, b = c % 64, c // 64
    _, g, count = np.unique(np.stack([f, a // step, b // step], 1), axis=0, return_inverse=True, return_counts=True)
    g = g.ravel()
    out = np.full((len(count), 4), -1)
    for j, (x, y) in enumerate(((0, 0), (0, step - 1), (step - 1, step - 1), (step - 1, 0))):
        i = np.flatnonzero((a % step == x) & (b % step == y))
        out[g[i], j] = Q[i, j]
    return out[(count == step * step) & (out >= 0).all(1)]


def outline(body, own, moving, half, others):
    """Edges of the sheets of a part beside something that does not go with it"""
    Q, P = body["quads"], body["points"]
    y = P[Q].mean(1)[:, 1]
    sheet = (body["kind"] == 0) & ((y > 0) if half else True)
    m = sheet & np.isin(own, list(moving))
    q = Q[m]
    E = np.sort(np.vstack([q[:, [i, (i + 1) % 4]] for i in range(4)]), 1)
    E, count = np.unique(E, axis=0, return_counts=True)
    E = E[count == 1]
    other = np.unique(Q[sheet & np.isin(own, list(others))])
    d = cKDTree(P[other]).query(P[E].mean(1), distance_upper_bound=45)[0]
    same = cKDTree(P[np.unique(q)])  # an edge between two parts of the same door has the other part closer than the car
    ids = np.unique(q)
    comp = _lumps(q)
    k = same.query_ball_point(P[E].mean(1), 14.0)
    beside = np.array([min((np.linalg.norm(P[ids[j]] - P[e].mean(0)) for j in js if comp[ids[j]] != comp[e[0]]), default=99.0) for e, js in zip(E, k)])
    mid = np.abs(P[E][:, :, 1]).max(1) < 0.05
    return E[(d < 36) & (d < beside + 1.0) & ~mid]


def _lumps(q):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = q.max() + 1
    return connected_components(coo_matrix((np.ones(3 * len(q)), (np.repeat(q[:, 0], 3), q[:, 1:].ravel())), (n, n)), False)[1]


def panes_of(body, own, names, half):
    """The outlines of the glass in a part"""
    out = []
    for n in names:
        Q = body["quads"][(body["kind"] == 0) & (own == n) & ((body["points"][body["quads"]].mean(1)[:, 1] > 0) if half else True)]
        if len(Q):
            E = np.sort(np.vstack([Q[:, [i, (i + 1) % 4]] for i in range(4)]), 1)
            E, count = np.unique(E, axis=0, return_counts=True)
            got = loop_of(body["points"], body["normal"], E[count == 1].tolist())
            if got:
                out.append(got)
    return out


def spread(P, q, mm):
    """Every piece of a sheet a little wider at its border, so that pieces that lie side by side overlap instead of leaving a slit"""
    e = np.vstack([q[:, [i, (i + 1) % 4]] for i in range(4)])
    f = np.tile(np.arange(len(q)), 4)
    _, k, count = np.unique(np.sort(e, 1), axis=0, return_index=True, return_counts=True)
    k = k[count == 1]
    out, way = np.zeros_like(P), P[e[k]].mean(1) - P[q[f[k]]].mean(1)
    for i in (0, 1):
        np.add.at(out, e[k, i], unit(way))
    long = np.linalg.norm(out, axis=1)
    return P + mm * out / np.maximum(long, 1.0)[:, None]


def build(body, roles, sets):
    """-> pieces: name, points, quads, material, closure it belongs to ("" for the car), left side only"""
    own = np.array([anatomy.base(p) for p in body["panel"]])
    out, missed = [], []
    for role, moving in sets.items():
        kind, half = KIND[role], role in anatomy.DOORS
        E = outline(body, own, moving, half, set(roles) - set(moving))
        got = loop_of(body["points"], body["normal"], E.tolist()) if len(E) else None
        if got is None:
            missed.append(role)
            continue
        X, N = got
        o = inward(X, N)
        lay = lambda s, z: inset(X, N, o, s) - N * z
        name = role.replace("_", " ")
        dense = lambda L: np.concatenate([L + (np.roll(L, -1, 0) - L) * k / 3 for k in range(3)])
        glass = {p for p in moving if roles[p] in ("door_glass", "rear_glass", "fixed_glass")}
        holes = panes_of(body, own, glass, half)
        rows, (s, z) = [lay(s, z) for s, z in FACE[kind]], FACE[kind][-1]
        room = np.min([cKDTree(dense(Y)).query(X)[0] for Y, _ in holes], axis=0) if holes else np.full(len(X), 99.0)
        rows[-1] = rows[-1] + (lay(s + 20.0, z) - rows[-1]) * calm(np.clip((room - s - 4.0) / 20.0, 0, 1), 3)[:, None]  # further in where no window is near
        out.append(dict(name=f"{name} shut face", part=role, mat="paint", mesh=facing(ribbon(rows), 0, -N)))
        if FRAME[kind]:
            # what lies deeper in the car takes the corners of the outline wider: a body frame has no hooks
            frame = [calm(lay(s, z), r) for (s, z), r in zip(FRAME[kind], (0, 0, 2, 8, 10, 14, 18, 22))]
            out.append(dict(name=f"{name} frame", part="", mat="paint", mesh=facing(ribbon(frame), 2, N)))
            s, z = FRAME[kind][3]
            out.append(dict(name=f"{name} seal", part="", mat="rubber", mesh=_outward(tube(calm(lay(s - 6.0, z - 2.5), 3), 3.4))))
        here = (body["points"][body["quads"]].mean(1)[:, 1] > 0) if half else True
        slim = {p for p in moving if roles[p] == "trim"}  # the squares of a narrow strip are long, so they are not joined
        q = np.vstack([blocks(body, np.isin(own, list(set(moving) - glass - slim)) & here, COARSE[kind]), blocks(body, np.isin(own, list(slim)) & here, 1)])
        used, q = np.unique(q, return_inverse=True)
        q, P, M = q.reshape(-1, 4), body["points"][used], unit(body["normal"][used])
        far = cKDTree(dense(X)).query(P)[0]
        ok = far > 20
        for Y, _ in holes:
            ok &= cKDTree(dense(Y)).query(P)[0] > 7
        # creases of the skin do not come through to the inside, and where the skin folds at a border of two panels both go the same way in. Each on its own would leave a slit there
        tree = cKDTree(P)
        e = tree.query_pairs(45.0, output_type="ndarray")
        for _ in range(2):
            M = unit(M + np.stack([np.bincount(e[:, 0], M[e[:, 1], c], len(P)) + np.bincount(e[:, 1], M[e[:, 0], c], len(P)) for c in range(3)], 1))
        q = q[ok[q].all(1)]
        if len(q):
            ids, q = np.unique(q, return_inverse=True)
            deep = CARD[kind] * np.ones(len(ids))
            back = P[ids] - M[ids] * deep[:, None]
            q = q.reshape(-1, 4)
            back = spread(back, q, 5.0)
            n = np.cross(back[q[:, 2]] - back[q[:, 0]], back[q[:, 3]] - back[q[:, 1]])
            out.append(dict(name=f"{name} inner panel", part=role, mat="interior" if kind != "hood" else "paint", mesh=(back, q if (n * M[ids][q].mean(1)).sum() < 0 else q[:, ::-1])))
        for k, (Y, NY) in enumerate(holes):
            oy = inward(Y, NY)
            z0 = FACE[kind][-1][1] + 0.4  # in front of both sheets, seen from inside
            ring = [inset(Y, NY, oy, s) - NY * z for s, z in ((-3.0, 7.0), (-3.4, z0 - 3.0), (-5.0, z0 - 0.4), (-7.0, z0))]
            wide = calm(np.clip(cKDTree(dense(X)).query(Y)[0] - 15.0, 20.0, 60.0), 3)  # as wide as there is room: narrow around the glass, broad below it
            ring.append(Y - oy * wide[:, None] - NY * (z0 + 0.2))
            out.append(dict(name=f"{name} window frame" + (f" {k + 1}" if k else ""), part=role, mat="interior", mesh=facing(ribbon(ring), 2, -NY)))
    return out, missed


def shading(P, Q):
    """The way each point faces, soft across the sheet"""
    n = np.cross(P[Q[:, 2]] - P[Q[:, 0]], P[Q[:, 3]] - P[Q[:, 1]])
    out = np.zeros_like(P)
    for i in range(4):
        np.add.at(out, Q[:, i], n)
    return unit(out + 1e-12)
