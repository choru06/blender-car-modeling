"""All sheets and all lines of a car in one system of equations, quickly.

A sheet speaks through few numbers and knows only its own lines, so nearly all of the system is empty, and which part is not hardly changes while the lines
move by millimetres. What has to be worked out for every step is written down sheet by sheet, in whole blocks."""

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.sparse import coo_matrix, identity
from scipy.sparse.linalg import splu

SMALL = 500  # up to so many unknowns it is quicker to take the system as if it were full


def balanced(A):
    """The solver for a system that is the same mirrored at its diagonal and pulls every number somewhere. Told so it takes a fifth of the time, for a whole car a tenth"""
    return splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))


class System:
    """Blocks between sheets, between sheets and points, and single numbers between points. The order of the numbers: every sheet's own, then x, y, z of every point"""

    def __init__(self, at, size, free=None, now=None):
        """free: which numbers may change, the others stay as now has them"""
        self.at, self.size, self.free, self.now = at, size, free, now

    def start(self):
        self.D, self.E, self.i, self.j, self.w, self.b, self.cost = {}, {}, [], [], [], np.zeros(self.size), 0.0

    def sheets(self, g, h, M):
        """M counts between the numbers of g and those of h. Of g and h, and h and g, only one is told"""
        if (g, h) in self.D:
            self.D[g, h] += M
        elif g != h and (h, g) in self.D:
            self.D[h, g] += M.T
        else:
            self.D[g, h] = np.array(M)

    def points(self, i, j, w):
        self.i.append(np.asarray(i).ravel()), self.j.append(np.asarray(j).ravel()), self.w.append(np.asarray(w, float).ravel())

    def close(self):
        """All blocks laid into one, once everything has been said"""
        r, c, v = list(self.i), list(self.j), list(self.w)
        for (g, h), M in self.D.items():
            y, x = np.nonzero(M)  # a place of a sheet knows sixteen numbers. The rest of a block is empty
            z = M[y, x]
            y, x = y + self.at[g].start, x + self.at[h].start
            r.append(y), c.append(x), v.append(z)
            if g != h:
                r.append(x), c.append(y), v.append(z)
        for g, (k, M) in self.E.items():
            y, x = np.nonzero(M)
            z = M[y, x]
            y, x = y + self.at[g].start, k[x]
            r += [y, x]
            c += [x, y]
            v += [z, z]
        r, c, v = (np.concatenate(x) for x in (r, c, v))
        b, n = self.b, self.size
        if self.free is not None:
            mine = self.free[r]
            r, c, v = r[mine], c[mine], v[mine]
            to = self.free[c]
            b = (b - np.bincount(r[~to], v[~to] * self.now[c[~to]], n))[self.free]
            number = np.cumsum(self.free) - 1
            r, c, v, n = number[r[to]], number[c[to]], v[to], len(b)
        if n <= SMALL:
            A = np.bincount(r * n + c, v, n * n).reshape(n, n)
        else:
            A = coo_matrix((v, (r.astype(np.int32), c.astype(np.int32))), shape=(n, n)).tocsr().tocsc()  # there and back puts every column in order
            A.sum_duplicates()
        return A, b, self.now

    def solve(self, told, slow=0.0):
        """The numbers that do best. told: what close gave. slow: how much every number minds leaving its place (1/mm², Levenberg 1944). What the lines hold firmly hardly notices, what nobody holds goes step by step"""
        A, b, now = told
        x0 = now if self.free is None else now[self.free]
        b = b + slow * x0
        if len(b) <= SMALL:
            A = A + np.eye(len(b)) * slow
            try:
                x = cho_solve(cho_factor(A, check_finite=False), b, check_finite=False)
            except LinAlgError:
                x = np.linalg.solve(A, b)
        else:
            A = A + identity(len(b), format="csc") * slow
            try:
                x = balanced(A).solve(b)
            except RuntimeError:
                x = np.linalg.solve(A.toarray(), b)
        if self.free is None:
            return x
        out = now.copy()
        out[self.free] = x
        return out


def turned(n, across, deg, J):
    """Ways out turned about the line, each towards the sheet across it, and their rows with them"""
    k = np.cross(n, across)
    k /= np.linalg.norm(k, axis=1)[:, None] + 1e-9
    K = np.zeros((len(n), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 2], k[:, 1], k[:, 2], -k[:, 0], -k[:, 1], k[:, 0]
    t = np.radians(deg)[:, None, None]
    R = np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
    return np.einsum("nab,nb->na", R, n), R @ J
