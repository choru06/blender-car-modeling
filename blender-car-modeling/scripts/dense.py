"""How wide the squares are meant to be, place by place. One size for the whole car, front wing and rear wing alike. Only where the metal bends, a face is narrow or a corner is tight they are smaller,
the smaller the detail the more so, and a few squares further on the common size is back.

That is a sizing field, as mesh generators have it: bounded by the curvature of the metal, by the room a face leaves, and by how fast squares may grow from one to the next (Persson 2006, Borouchaki 1998)."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

SAG = 3.0  # mm that the edge of a square of the cage may cut off a bend. Subdivision rounds it again, but only as well as this
ROOM, SLIM = 2.6, 40.0  # squares of a narrow face may be so many times longer than it is wide. A strip slimmer than this many mm is a bevel or a lip: one long square after the other is just what it needs, and turns() minds its bends
GROW = 0.6  # a square may be so much of the distance wider than the one it is away from
LEAST = 26.0  # mm
THIN = 0.04  # of the width of a face that a straight edge may cut off its rim
LID = 0.3  # of its width: squares round a lid


class Wide(float):
    """A number for whoever wants one, the widest square of all, and a map for whoever asks at a place"""

    def __new__(cls, widest, X, h):
        made = float.__new__(cls, widest)
        made.X, made.h, made.tree = np.asarray(X, float), np.asarray(h, float), cKDTree(X)
        return made

    def __deepcopy__(self, memo):
        return self

    def __getnewargs__(self):
        return float(self), self.X, self.h

    def at(self, P):
        d, i = self.tree.query(np.asarray(P, float), k=min(4, len(self.X)))
        w = 1 / (d + 3.0)
        return np.minimum((self.h[i] * w).sum(-1) / w.sum(-1), float(self))

    def upto(self, most, stretch=1.0):
        return self if most >= float(self) and stretch == 1 else Wide(most * stretch, self.X, np.minimum(self.h, most) * stretch)


def at(size, P):
    """What a size is at these places, whether it is one number or a map"""
    return size.at(P) if isinstance(size, Wide) else np.full(len(P), float(size))


def bends(P, Q, owner):
    """1/mm at every corner of every square: how sharply its own face bends there. Folds between two faces do not count, they have lines of their own"""
    who = np.unique(np.asarray(owner, str), return_inverse=True)[1].ravel()
    _, v = np.unique(np.c_[np.repeat(who, 4), Q.ravel()], axis=0, return_inverse=True)  # a point of its own for each face
    v = v.ravel().reshape(-1, 4)
    X = np.zeros((v.max() + 1, 3))
    X[v.ravel()] = P[Q.ravel()]
    n = np.zeros_like(X)
    f = np.cross(X[v[:, 2]] - X[v[:, 0]], X[v[:, 3]] - X[v[:, 1]])
    for k in range(4):
        np.add.at(n, v[:, k], f)
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
    E = np.unique(np.sort(np.concatenate([v[:, [k, (k + 1) % 4]] for k in range(4)] + [v[:, [0, 2]], v[:, [1, 3]]]), axis=1), axis=0)
    a, b = E.T
    k = np.linalg.norm(n[a] - n[b], axis=1) / np.maximum(np.linalg.norm(X[a] - X[b], axis=1), 6.0)
    out, much = np.zeros(len(X)), np.zeros(len(X))
    for x, y in ((a, b), (b, a)):  # not the mean, or a bend one way drowns in the straight way beside it. Not the most either, that is noise
        np.add.at(out, x, k**4), np.add.at(much, x, 1)
    out = (out / np.maximum(much, 1)) ** 0.25
    return X, out, v


def room(P, Q, owner):
    """mm that every face is wide: twice its area over its rim"""
    out = np.zeros(len(Q))
    area = np.linalg.norm(np.cross(P[Q[:, 2]] - P[Q[:, 0]], P[Q[:, 3]] - P[Q[:, 1]]), axis=1) / 2
    name = np.array([str(o) for o in owner])
    for p in np.unique(name):
        k = np.flatnonzero(name == p)
        q = Q[k]
        lump = connected_components(coo_matrix((np.ones(3 * len(q)), (np.repeat(q[:, 0], 3), q[:, 1:].ravel())), (len(P),) * 2), False)[1][q[:, 0]]
        for c in np.unique(lump):
            m = lump == c
            E, n = np.unique(np.sort(np.concatenate([q[m][:, [i, (i + 1) % 4]] for i in range(4)]), axis=1), axis=0, return_counts=True)
            rim = np.linalg.norm(P[E[n == 1][:, 0]] - P[E[n == 1][:, 1]], axis=1).sum()
            out[k[m]] = 2 * area[k[m]].sum() / max(rim, 1e-6)
    return out


def turns(P, Q, owner, wide):
    """At the rim of every face: how large a square may be so that its straight edge cuts off no more than a small part of the face where the rim bends. On a door that is nothing, on a spoiler lip
    30 mm wide the two edges cut off differently and the lip between them creases. -> places, mm"""
    out, mm, name = [], [], np.array([str(o) for o in owner])
    for p in np.unique(name):
        k = np.flatnonzero(name == p)
        E, n = np.unique(np.sort(np.concatenate([Q[k][:, [i, (i + 1) % 4]] for i in range(4)]), axis=1), axis=0, return_counts=True)
        near = {}
        for a, b in E[n == 1].tolist():
            near.setdefault(a, []).append(b), near.setdefault(b, []).append(a)
        bend = {}
        for v, two in near.items():
            if len(two) == 2:
                d, e = P[v] - P[two[0]], P[two[1]] - P[v]
                x, y = np.linalg.norm(d), np.linalg.norm(e)
                t = np.arccos(np.clip(d @ e / max(x * y, 1e-9), -1, 1))
                bend[v] = t / max((x + y) / 2, 6.0) if t < 0.6 else 0.0  # more than that is a corner, and corners have points of their own
        w = float(wide[k].min())
        for v, b in bend.items():
            b = np.mean([b, b, *(bend.get(x, b) for x in near[v])])
            out.append(P[v]), mm.append(np.sqrt(8 * THIN * w / max(b, 1e-7)))
    return np.array(out).reshape(-1, 3), np.array(mm, float)


def field(meshes, widest, least=LEAST, sag=SAG, lids=()):
    """The map for a whole car. meshes: (points, squares, face of every square) of the nets the sheets were worked out on. lids: closed lines set into a face, like a fuel door, that need a grid around them"""
    Xs, hs = [np.asarray(X, float) for X in lids], [np.full(len(X), LID * 2 * np.linalg.norm(X - X.mean(0), axis=1).mean()) for X in (np.asarray(x, float) for x in lids)]
    for P, Q, owner in meshes:
        P, Q = np.asarray(P, float), np.asarray(Q, int)
        X, k, v = bends(P, Q, owner)
        h = np.sqrt(8 * sag / np.maximum(k, 1e-7))
        w = np.full(len(X), np.inf)
        wide = room(P, Q, owner)
        at_rim, mm = turns(P, Q, owner, wide)
        Xs.append(at_rim), hs.append(mm)
        wide = np.repeat(wide, 4)
        np.minimum.at(w, v.ravel(), wide)
        Xs.append(X), hs.append(np.minimum(h, np.where(w < SLIM, np.inf, ROOM * w)))
    X, h = np.vstack(Xs), np.clip(np.concatenate(hs), least, widest)
    tree = cKDTree(X)
    d, i = tree.query(X, k=min(14, len(X)))
    for _ in range(60):
        new = np.minimum(h, (h[i] + GROW * d).min(1))
        if np.abs(new - h).max() < 0.1:
            break
        h = new
    return Wide(widest, X, h)
