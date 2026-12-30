"""The net itself: rows that end where they are no longer needed, a round lid set into the grid, squares that are square.

Patches alone cannot make a calm net. Opposite sides of a patch need the same count, so three rows that a 15 mm corner asks for
run on through the whole car, and a round lid drags fifty rows into a circle. An artist ends such rows with a small pattern
(three become one, two poles inside and two beside it) in a flat place. The same is done here, by numbers:

carve   a closed line takes the place of a block of the grid and gets as many points as that block has around it
thin    three narrow rows become one, over the stretch where one is enough
split   one row that is far too wide becomes three
relax   every square turns towards a rectangle and its row towards equal steps. Points on lines slide along their line, corners stay
score   what a wire view shows: angles, proportions, jumps in size, poles in bad places
"""

from collections import defaultdict
from fnmatch import fnmatchcase

import math

import along as course
import dense
import numpy as np
from scipy.sparse import coo_matrix

import edit
import shell_net as net
from quality import squareness
from together import balanced

MATCH = 12.0  # what one square too many on one side of a gap is worth
AT_EDGE, AT_LINE = 200.0, 15.0  # a row that ends right beside an edge of the part, or beside a line drawn on it. The first rows there carry the light along the edge, so rows end further in or not at all
POLE, ON_LINE, AT_GAP = 30.0, 5.0, 6.0  # what a row that ends inside a panel costs, in the same measure as the squares it saves: a row that runs on costs nothing where it is needed. Where it only crowds a place that asks for wide squares, it ends. What more if a pole of it stands on a line,
# and what it costs to end at a gap, where the points of the neighbour should stand opposite


def edges_of(quads):
    by = defaultdict(list)
    for f, q in enumerate(quads):
        for k in range(4):
            by[tuple(sorted((q[k], q[(k + 1) % 4])))].append(f)
    return by


def key(a, b):
    return (a, b) if a < b else (b, a)


def base(name):
    return str(name).split("~")[0].split(".")[0]


class Net:
    """One half of the sheet while its rows are being sorted"""

    def __init__(self, P, quads, owner, on_line, size, curves=None, gaps=(), creases=None):
        self.curves, self.turns, self.gaps = {} if curves is None else curves, {}, gaps
        self.P = [np.asarray(p, float) for p in P]
        self.Q = [tuple(int(v) for v in q) for q in quads]
        self.owner = list(owner)
        self.line = {key(*map(int, e)): set(n) for e, n in on_line.items()}
        self.size, self.wide_ = size, {}
        self.done = []
        self.creases = creases or {}
        self.need = None  # edge on a gap -> how many squares its stretch lacks against the other side
        self.look()

    def look(self):
        self.by = edges_of(self.Q)
        self.touch, self.faces = defaultdict(set), defaultdict(set)
        for (a, b), f in self.by.items():
            self.touch[a].add(b), self.touch[b].add(a)
            self.faces[a].update(f), self.faces[b].update(f)
        self.rim = {v for e, f in self.by.items() if len(f) == 1 for v in e}
        names = defaultdict(set)
        for e, n in self.line.items():
            for v in e:
                names[v] |= n
        self.names = dict(names)

    def across(self, f, a, b):
        """The other side of a square: the edge a-b as it stands one step on"""
        q = self.Q[f]
        i, j = q.index(a), q.index(b)
        return (q[(i - 1) % 4], q[(j + 1) % 4]) if (i + 1) % 4 == j else (q[(i + 1) % 4], q[(j - 1) % 4])

    def other(self, f, a, b):
        return next((g for g in self.by.get(key(a, b), ()) if g != f), None)

    def strips(self):
        """Every row of squares once: its rungs in order, and the squares between them"""
        seen = set()
        for e in list(self.by):
            if e in seen:
                continue
            rungs, between = [e], []
            seen.add(e)
            ring = False
            for turn in range(2):
                a, b = rungs[-1]
                f = next((g for g in self.by[e] if turn == 0 or g not in between[:1]), None) if not between or turn == 1 else None
                if turn == 1:
                    rungs, between = rungs[::-1], between[::-1]
                    a, b = rungs[-1]
                    f = next((g for g in self.by[key(a, b)] if g not in between[-1:]), None)
                while f is not None:
                    a, b = self.across(f, a, b)
                    if key(a, b) in seen:
                        ring = key(a, b) == key(*rungs[0])
                        if ring:
                            between.append(f)
                        break
                    seen.add(key(a, b))
                    rungs.append((a, b)), between.append(f)
                    f = self.other(f, a, b)
                if ring:
                    break
            yield rungs, between, ring

    def len(self, a, b):
        (x, y, z), (u, v, w) = self.P[a].tolist(), self.P[b].tolist()  # asked for a million times, and there this is four times as fast
        return math.sqrt((x - u) ** 2 + (y - v) ** 2 + (z - w) ** 2)

    def regular(self, v):
        return len(self.touch[v]) == (3 if v in self.rim else 4)

    def bend(self, *ids):
        """How far the way along these points turns, in degrees"""
        d = np.diff(np.array([self.P[i] for i in ids]), axis=0)
        d /= np.linalg.norm(d, axis=1)[:, None] + 1e-9
        return float(np.degrees(np.arccos(np.clip((d[1:] * d[:-1]).sum(1), -1, 1))).sum())

    def turn_on(self, name, a, b, more=10.0):
        """How far the drawn line turns between two of its points, in degrees, with a little on both sides. A corner asks for its points"""
        if name not in self.curves:
            return 0.0
        if name not in self.turns:
            X = np.asarray(self.curves[name], float)
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
            t = np.linspace(0, s[-1], max(3, int(s[-1] / 6) + 1))
            Y = np.stack([np.interp(t, s, c) for c in X.T], 1)
            d = np.diff(Y, axis=0)
            d /= np.linalg.norm(d, axis=1)[:, None] + 1e-9
            self.turns[name] = Y, t, np.r_[0, np.degrees(np.arccos(np.clip((d[1:] * d[:-1]).sum(1), -1, 1))), 0]
        Y, t, k = self.turns[name]
        u, v = sorted(t[int(np.linalg.norm(Y - self.P[x], axis=1).argmin())] for x in (a, b))
        return float(k[(t >= u - more) & (t <= v + more)].sum())

    def by_edge(self, *ids):
        """Would a row that ends among these points spoil the first row along an edge, a crease or another line? The light breaks on a crease as it does on an edge"""
        ids = [v for v in ids if v is not None and v >= 0]
        return AT_EDGE if any(v in self.rim or not self.names.get(v, set()).isdisjoint(self.creases) for v in ids) else AT_LINE if any(v in self.names for v in ids) else 0.0

    def beside(self, rungs, between, which):
        """The row next to a row, rung by rung. None where there is none or where it does not run along"""
        n = len(rungs)
        out, face = [None] * n, [None] * max(n - 1, 0)
        for i in range(n - 1):
            a, b = rungs[i][which], rungs[i + 1][which]
            g = self.other(between[i], a, b)
            if g is None:
                continue
            x, y = self.across(g, a, b)
            face[i] = g
            for k, v in ((i, x), (i + 1, y)):
                if out[k] is None:
                    out[k] = v
                elif out[k] != v:
                    out[k] = -1  # a pole: the row beside it goes elsewhere
        return [None if v == -1 else v for v in out], face

    def end(self, rung, change=0):
        """What it costs that a gap gets more or fewer squares there. Once the other side is known: a win where it brings both to the same count"""
        if abs(self.P[rung[0]][1]) < 1 and abs(self.P[rung[1]][1]) < 1:  # on the middle of the car the rows meet their own mirror image. A change of steps there is a diamond on the bonnet
            return POLE
        if self.need is not None and change:
            d = self.need.get(key(*rung))
            return 0.0 if d is None else MATCH * (abs(d - change) - abs(d))
        return AT_GAP * any(fnmatchcase(n, k) for n in self.line.get(key(*rung), ()) for k in self.gaps)

    def here(self, v):
        """How wide a square is meant to be at this point"""
        got = self.wide_.get(v)
        if got is None:
            got = self.wide_[v] = float(dense.at(self.size, self.P[v][None])[0]) if isinstance(self.size, dense.Wide) else float(self.size)
        return got

    def cost(self, w, v):
        return math.log2(max(w, 1e-6) / self.here(v)) ** 2

    # three rows into one
    def thin_place(self):
        best = (0.0, None)
        for rungs, between, ring in self.strips():
            n = len(rungs)
            if n < 2 or ring:
                continue
            Z, L = self.beside(rungs, between, 0)
            Y, R = self.beside(rungs, between, 1)
            gain, ok, clean, extra = np.full(n, -1e9), np.zeros(n, bool), np.zeros(n, bool), np.zeros(n)
            for i, (a, b) in enumerate(rungs):
                z, y = Z[i], Y[i]
                if z is None or y is None or len({z, a, b, y}) < 4:
                    continue
                end = i in (0, n - 1)
                if not (self.regular(a) and self.regular(b)) or (not end and (a in self.rim or b in self.rim)):
                    continue
                w = self.len(z, a) + self.len(a, b) + self.len(b, y)
                names = [self.line.get(key(*e), set()) for e in ((z, a), (a, b), (b, y))]
                if names[0] != names[1] or names[1] != names[2] or self.names.get(a, set()) != names[0] or self.names.get(b, set()) != names[0]:
                    continue
                if self.bend(z, a, b, y) > 40 or any(self.turn_on(k, z, y) > 20 for k in names[0]):
                    continue
                ok[i] = True
                gain[i] = self.cost(self.len(z, a), a) + self.cost(self.len(a, b), a) + self.cost(self.len(b, y), a) - self.cost(w, a)
                clean[i] = not names[0] and self.regular(z) and self.regular(y)
                extra[i] = ON_LINE * sum(v in self.names or v in self.rim for v in (z, y))
            row = np.zeros(n - 1, bool)
            for i in range(n - 1):
                if L[i] is None or R[i] is None:
                    continue
                mine = base(self.owner[between[i]])
                row[i] = mine == base(self.owner[L[i]]) == base(self.owner[R[i]]) and key(rungs[i][0], rungs[i + 1][0]) not in self.line and key(rungs[i][1], rungs[i + 1][1]) not in self.line and None not in (Z[i], Z[i + 1], Y[i], Y[i + 1])
            run = lambda i: 0.5 * (self.len(*[r[0] for r in rungs[i : i + 2]]) + self.len(*[r[1] for r in rungs[i : i + 2]])) / self.here(rungs[i][0])
            for i0 in range(n):
                if not ok[i0]:
                    continue
                first = i0 == 0 and len(self.by[key(*rungs[0])]) == 1
                if not first and not (i0 >= 1 and row[i0 - 1] and clean[i0] and self.regular(rungs[i0 - 1][0]) and self.regular(rungs[i0 - 1][1])):
                    continue
                total = -(self.end(rungs[0], -2) if first else POLE + extra[i0] + self.by_edge(Z[i0], Y[i0], Z[i0 - 1], Y[i0 - 1], *rungs[i0], *rungs[i0 - 1]))
                for i1 in range(i0 + 1, n):
                    if not (row[i1 - 1] and ok[i1]):
                        break
                    total += (gain[i1 - 1] + gain[i1]) / 2 * run(i1 - 1)
                    last = i1 == n - 1 and len(self.by[key(*rungs[-1])]) == 1
                    if not last and not (i1 < n - 1 and row[i1] and clean[i1] and self.regular(rungs[i1 + 1][0]) and self.regular(rungs[i1 + 1][1])):
                        continue
                    if not (first or last) and i1 - i0 < 2:
                        continue
                    got = total - (self.end(rungs[-1], -2) if last else POLE + extra[i1] + self.by_edge(Z[i1], Y[i1], Z[i1 + 1], Y[i1 + 1], *rungs[i1], *rungs[i1 + 1]))
                    if got > best[0]:
                        best = (got, (rungs, between, Z, Y, L, R, i0, i1, first, last))
        return best

    def thin(self):
        got, at = self.thin_place()
        if at is None:
            return False
        rungs, between, Z, Y, L, R, i0, i1, first, last = at
        gone, made, owner = set(), [], []
        for i in range(i0, i1):  # the rows between: one square each
            gone |= {between[i], L[i], R[i]}
            made.append((Z[i], Y[i], Y[i + 1], Z[i + 1]))
            owner.append(self.owner[between[i]])
        for i in range(i0, i1 + 1):
            found = self.line.get(key(*rungs[i]))
            if found:
                for e in ((Z[i], rungs[i][0]), rungs[i], (rungs[i][1], Y[i])):
                    self.line.pop(key(*e), None)
                self.line[key(Z[i], Y[i])] = set(found)
        for turn, (here, out) in enumerate(((i0, i0 - 1), (i1, i1 + 1))):
            if (first, last)[turn]:
                continue
            f = min(here, out)
            gone |= {between[f], L[f], R[f]}
            (a, b), (p, q) = rungs[here], rungs[out]
            z, y, z_, y_ = Z[here], Y[here], Z[out], Y[out]
            third = lambda s, k: self.P[s[0]] * (1 - k) + self.P[s[1]] * k
            self.P[a] = 0.5 * third((z, y), 0.36) + 0.5 * self.P[p]
            self.P[b] = 0.5 * third((z, y), 0.64) + 0.5 * self.P[q]
            made += [(z_, p, a, z), (p, q, b, a), (q, y_, y, b), (a, b, y, z)]
            owner += [self.owner[between[f]]] * 4
        self.swap(gone, made, owner)
        self.done.append(dict(kind="three into one", ends=int(not first) + int(not last), rows=int(i1 - i0), at_mm=np.round(self.P[Z[(i0 + i1) // 2]]).astype(int).tolist()))
        return True

    # one row into three
    def split_place(self):
        best = (0.0, None)
        for rungs, between, ring in self.strips():
            n = len(rungs)
            if n < 2 or ring:
                continue
            w = np.array([self.len(a, b) for a, b in rungs])
            gain = np.array([self.cost(x, r[0]) - 3 * self.cost(x / 3, r[0]) for x, r in zip(w, rungs)])
            clean = np.array([self.regular(a) and self.regular(b) and len(self.by[key(a, b)]) == 2 for a, b in rungs])
            extra = np.array([ON_LINE * sum(v in self.names or v in self.rim for v in e) for e in rungs])
            for i0 in range(n):
                first = i0 == 0 and len(self.by[key(*rungs[0])]) == 1
                if not first and not (i0 >= 1 and clean[i0 - 1]):
                    continue
                total = -(self.end(rungs[0], 2) if first else POLE + extra[i0 - 1] + self.by_edge(*rungs[i0], *rungs[i0 - 1]))
                for i1 in range(i0 + 1, n):
                    total += (gain[i1 - 1] + gain[i1]) / 2 * 0.5 * (self.len(rungs[i1 - 1][0], rungs[i1][0]) + self.len(rungs[i1 - 1][1], rungs[i1][1])) / self.here(rungs[i1][0])
                    last = i1 == n - 1 and len(self.by[key(*rungs[-1])]) == 1
                    if not last and not (i1 < n - 1 and clean[i1 + 1]):
                        continue
                    got = total - (self.end(rungs[-1], 2) if last else POLE + extra[i1 + 1] + self.by_edge(*rungs[i1], *rungs[i1 + 1]))
                    if got > best[0]:
                        best = (got, (rungs, between, i0, i1, first, last))
        return best

    def split(self):
        got, at = self.split_place()
        if at is None:
            return False
        rungs, between, i0, i1, first, last = at
        new = {}
        for i in range(i0, i1 + 1):
            a, b = rungs[i]
            new[i] = (len(self.P), len(self.P) + 1)
            self.P += [self.P[a] * 2 / 3 + self.P[b] / 3, self.P[a] / 3 + self.P[b] * 2 / 3]
            found = self.line.pop(key(a, b), None)
            if found:
                for e in ((a, new[i][0]), new[i], (new[i][1], b)):
                    self.line[key(*e)] = set(found)
        gone, made, owner = set(), [], []
        for i in range(i0, i1):
            gone.add(between[i])
            (a, b), (c, d), (m, n_), (o, p) = rungs[i], rungs[i + 1], new[i], new[i + 1]
            made += [(a, m, o, c), (m, n_, p, o), (n_, b, d, p)]
            owner += [self.owner[between[i]]] * 3
        for turn, (here, out) in enumerate(((i0, i0 - 1), (i1, i1 + 1))):
            if (first, last)[turn]:
                continue
            f = between[min(here, out)]
            gone.add(f)
            (a, b), (m, n_), (c, d) = rungs[here], new[here], rungs[out]
            u, v = len(self.P), len(self.P) + 1
            self.P += [0.5 * self.P[m] + 0.5 * (self.P[c] * 0.64 + self.P[d] * 0.36), 0.5 * self.P[n_] + 0.5 * (self.P[c] * 0.36 + self.P[d] * 0.64)]
            made += [(a, m, u, c), (m, n_, v, u), (n_, b, d, v), (u, v, d, c)]
            owner += [self.owner[f]] * 4
        self.swap(gone, made, owner)
        self.done.append(dict(kind="one into three", ends=int(not first) + int(not last), rows=int(i1 - i0), at_mm=np.round(self.P[rungs[(i0 + i1) // 2][0]]).astype(int).tolist()))
        return True

    # a whole row more or less, from one edge of the part to another
    def row_place(self):
        """Best row to double or to take out: (win, how, rungs, squares)"""
        best = (0.0, None)
        for rungs, between, ring in self.strips():
            n = len(rungs)
            if n < 2 or ring or len({v for r in rungs for v in r}) < 2 * n or any(len(self.by[key(*r)]) != 1 for r in (rungs[0], rungs[-1])):
                continue
            w = np.array([self.len(a, b) for a, b in rungs])
            run = np.array([0.5 * (self.len(rungs[i][0], rungs[i + 1][0]) + self.len(rungs[i][1], rungs[i + 1][1])) / self.here(rungs[i][0]) for i in range(n - 1)])
            mean = lambda c: float(((c[1:] + c[:-1]) / 2 * run).sum())
            cost = np.array([self.cost(x, r[0]) for x, r in zip(w, rungs)])
            more = -self.end(rungs[0], 1) - self.end(rungs[-1], 1) - mean(np.array([2 * self.cost(x / 2, r[0]) for x, r in zip(w, rungs)]) - cost)
            if more > best[0] and not self.undoes("double", rungs):
                best = (more, ("double", rungs, between))
            less = -self.end(rungs[0], -1) - self.end(rungs[-1], -1)
            if less > best[0] and not self.undoes("take out", rungs) and all(self.may_meet(*r) for r in rungs):
                Z, Y = self.beside(rungs, between, 0)[0], self.beside(rungs, between, 1)[0]
                side = [[self.len(r[k], v) if v is not None else self.here(r[k]) for r, v in zip(rungs, V)] for k, V in enumerate((Z, Y))]
                less -= mean(np.array([sum(self.cost(x + d / 2, r[0]) - self.cost(x, r[0]) for x in (p, q)) for p, q, d, r in zip(*side, w, rungs)]) - cost)
                if less > best[0]:
                    best = (less, ("take out", rungs, between))
        return best

    def undoes(self, how, rungs):
        """A row that was put in here is not taken out again, or the two would go on for ever"""
        a, b = rungs[len(rungs) // 2]
        p = (self.P[a] + self.P[b]) / 2
        return any(was != how and np.linalg.norm(q - p) < 1.5 * self.here(a) for was, q in getattr(self, "rows_done", ()))

    def may_meet(self, a, b):
        """Can these two points become one? Not two corners, not two lines, and no pole with six or with two"""
        A, B = self.names.get(a, set()), self.names.get(b, set())
        if A and B and (A != B or key(a, b) not in self.line) and not (key(a, b) in self.line and (A <= B or B <= A)):
            return False
        if len(self.touch[a]) == 2 or len(self.touch[b]) == 2:  # the corner of a part
            return False
        rim = (a in self.rim) + (b in self.rim)
        if rim == 2 and len(self.by[key(a, b)]) != 1 or rim == 1:
            return False
        k = len(self.touch[a]) + len(self.touch[b])
        return k == 6 if rim else 7 <= k <= 9

    def row(self, how, rungs, between):
        n = len(rungs)
        a, b = rungs[n // 2]
        self.rows_done = [*getattr(self, "rows_done", ()), (how, (self.P[a] + self.P[b]) / 2)]
        if how == "double":
            new = [len(self.P) + i for i in range(n)]
            self.P += [(self.P[a] + self.P[b]) / 2 for a, b in rungs]
            for (a, b), m in zip(rungs, new):
                found = self.line.pop(key(a, b), None)
                if found:
                    self.line[key(a, m)], self.line[key(m, b)] = set(found), set(found)
            made, owner = [], []
            for i, f in enumerate(between):
                (a, b), (c, d) = rungs[i], rungs[i + 1]
                made += [(a, new[i], new[i + 1], c), (new[i], b, d, new[i + 1])]
                owner += [self.owner[f]] * 2
            self.swap(set(between), made, owner)
        else:
            to = {}
            for a, b in rungs:
                A, B = len(self.names.get(a, ())), len(self.names.get(b, ()))
                keep, drop = (a, b) if A >= B else (b, a)
                if A == B:
                    self.P[keep] = (self.P[a] + self.P[b]) / 2
                to[drop] = keep
            go = lambda v: to.get(v, v)
            self.Q = [tuple(go(v) for v in q) for q in self.Q]
            line = defaultdict(set)
            for (a, b), found in self.line.items():
                if go(a) != go(b):
                    line[key(go(a), go(b))] |= found
            self.line = dict(line)
            self.swap(set(between), [], [])
        self.done.append(dict(kind="a row more" if how == "double" else "a row less", at_mm=np.round(self.P[rungs[n // 2][0]]).astype(int).tolist()))

    def swap(self, gone, made, owner):
        keep = [i for i in range(len(self.Q)) if i not in gone]
        way = self.winding()
        self.Q = [self.Q[i] for i in keep] + made
        self.owner = [self.owner[i] for i in keep] + owner
        self.Q = [tuple(int(v) for v in q) for q in net.unify(np.array(self.Q))]
        self.look()
        if way is not None and self.winding() is not None and way @ self.winding() < 0:
            self.Q = [q[::-1] for q in self.Q]

    def winding(self):
        P, Q = np.array(self.P), np.array(self.Q)
        n = np.cross(P[Q[:, 2]] - P[Q[:, 0]], P[Q[:, 3]] - P[Q[:, 1]])
        return n[:50].sum(0) if len(n) else None

    def room_for(self, panel, curves):
        """One row more through the place where a lid is to be set in, for a grid too wide to leave a block around it"""
        X = np.vstack([c[:-1] for c in curves])
        middle = X.mean(0)
        wide = 2 * np.linalg.norm(X - middle, axis=1).mean()
        best = (1e9, None)
        for rungs, between, ring in self.strips():
            if ring or len({v for r in rungs for v in r}) < 2 * len(rungs) or any(len(self.by[key(*r)]) != 1 for r in (rungs[0], rungs[-1])):
                continue
            near = [i for i, f in enumerate(between) if base(self.owner[f]) == panel]
            if not near:
                continue
            c = np.array([sum(self.P[v] for v in self.Q[between[i]]) / 4 for i in near])
            far = np.linalg.norm(c - middle, axis=1)
            j = near[int(far.argmin())]
            if far.min() < 0.75 * wide:  # the widest row that passes the lid
                price = -self.len(*rungs[j]) + 0.2 * far.min()
                if price < best[0]:
                    best = (price, (rungs, between))
        if best[1] is None:
            return False
        self.row("double", *best[1])
        return True

    # a round lid in the grid
    def carve(self, name, panel, curves, ring_share=0.32):
        """curves: the closed line in four pieces, corner to corner. A block of the grid around it is taken out, and the line gets exactly as many points as the block has around it"""
        X = np.vstack([c[:-1] for c in curves])
        middle = X.mean(0)
        wide = 2 * np.linalg.norm(X - middle, axis=1).mean()
        mine = {f for f, o in enumerate(self.owner) if base(o) == panel}
        if not mine:
            return False
        P = np.array(self.P)
        ways = curves[0][0] - curves[2][0], curves[1][0] - curves[3][0]
        across, up = (np.linalg.norm(curves[k][0] - curves[k][-1]) for k in (0, 1))
        best = (1e9, None)
        for f in sorted(mine, key=lambda f: np.linalg.norm(P[list(self.Q[f])].mean(0) - middle))[:70]:
            q = self.Q[f]
            for m in range(1, 9):
                for n in range(1, 9):
                    if m + n < 5 or m + n > 12:
                        continue
                    G = self.block(q[0], q[1], q[3], m, n, mine)
                    if G is None:
                        continue
                    inner = {int(v) for v in G[1:-1, 1:-1].ravel()}
                    if any(v in self.names or v in self.rim for v in inner):
                        continue
                    ring = [*G[0, :-1], *G[:-1, -1], *G[-1, :0:-1], *G[:0:-1, 0]]
                    if any(v in self.rim for v in ring):
                        continue
                    R = P[ring]
                    away = np.linalg.norm(R[:, None] - X[None], axis=2).min(1) * np.where(np.linalg.norm(R - middle, axis=1) > 0.45 * wide, 1, 0)
                    D = (R - middle) / (np.linalg.norm(R - middle, axis=1)[:, None] + 1e-9)
                    if away.min() < 0.04 * wide or (D @ D.T).min(1).max() > -0.5:  # it has to lie around the lid, not beside it
                        continue
                    want = ring_share * wide
                    price = np.linalg.norm(R.mean(0) - middle) / wide * 2 + np.abs(np.log(away / want)).mean() + 0.6 * np.abs(np.log(away / want)).max()
                    step = 3.1416 * wide / len(ring)
                    price += 0.8 * abs(np.log(step / (0.55 * float(dense.at(self.size, middle[None])[0]))))
                    if price < best[0]:
                        best = (price, G)
        if best[1] is None:
            return False
        G = best[1]
        corner = [int(G[0, 0]), int(G[0, -1]), int(G[-1, -1]), int(G[-1, 0])]
        C = np.array([c[0] for c in curves])
        flat = lambda Y: (Y - middle) / (np.linalg.norm(Y - middle, axis=1)[:, None] + 1e-9)
        A, B = flat(P[corner]), flat(C)
        fits = [(sum(A[k] @ B[(r + s * k) % 4] for k in range(4)), r, s) for r in range(4) for s in (1, -1)]
        _, r, s = max(fits)
        sides = [G[0, :], G[:, -1], G[-1, ::-1], G[::-1, 0]]
        m, n = G.shape[1] - 1, G.shape[0] - 1
        lid = np.full(G.shape, -1)
        put = [lid[0, :], lid[:, -1], lid[-1, ::-1], lid[::-1, 0]]
        # even steps all the way round, turned so that the corners of the block meet it squarely
        ring_ids = [int(v) for side in sides for v in side[:-1]]
        T = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([X, X[:1]]), axis=0), axis=1))]
        round_ = lambda u: np.stack([np.interp(u % T[-1], T, np.r_[c, c[0]]) for c in X.T], 1)
        ways = flat(P[ring_ids])
        step = np.arange(len(ring_ids)) / len(ring_ids) * T[-1] * (1 if s > 0 else -1)
        turn = max(np.linspace(0, T[-1], 145)[:-1], key=lambda t: float((flat(round_(t + step)) * ways).sum()))
        Y = round_(turn + step)
        first = len(self.P)
        self.P += list(Y)
        ends = np.r_[0, np.cumsum([len(side) - 1 for side in sides])]
        for k in range(4):
            ids = [first + (i % len(Y)) for i in range(ends[k], ends[k + 1] + 1)]
            put[k][:] = ids
            fine = np.linspace(step[ends[k]], step[ends[k]] + (ends[k + 1] - ends[k]) * (step[1] - step[0]), 60)
            self.curves[f"{name}_{k}"] = round_(turn + fine)
            for a, b in zip(ids[:-1], ids[1:]):
                self.line[key(a, b)] = {f"{name}_{k}"}
        at = lambda ids: np.array([self.P[int(v)] for v in ids])
        top, low, left, right = at(lid[0]), at(lid[-1]), at(lid[:, 0]), at(lid[:, -1])
        for i in range(1, n):
            for j in range(1, m):
                u, v = j / m, i / n
                self.P.append((1 - v) * top[j] + v * low[j] + (1 - u) * left[i] + u * right[i] - ((1 - u) * (1 - v) * top[0] + u * (1 - v) * top[-1] + (1 - u) * v * low[0] + u * v * low[-1]))
                lid[i, j] = len(self.P) - 1
        cells = {tuple(sorted(int(v) for v in (G[i, j], G[i, j + 1], G[i + 1, j + 1], G[i + 1, j]))) for i in range(n) for j in range(m)}
        gone = {f for f, q in enumerate(self.Q) if tuple(sorted(q)) in cells}
        made = [tuple(int(v) for v in (lid[i, j], lid[i, j + 1], lid[i + 1, j + 1], lid[i + 1, j])) for i in range(n) for j in range(m)]
        owner = [name] * len(made)
        host = self.owner[next(iter(gone))]
        for side, own in zip(sides, put):
            for j in range(len(side) - 1):
                made.append(tuple(int(v) for v in (side[j], side[j + 1], own[j + 1], own[j])))
                owner.append(host)
        self.swap(gone, made, owner)
        self.done.append(dict(kind="set into the grid", line=name, block=[m, n], points=2 * (m + n)))
        return True

    def block(self, a, b, d, m, n, mine):
        """Ids of a grid of m by n squares whose first square has the corners a, b (along) and d (down). None if it is not a plain grid there"""
        G = np.full((n + 1, m + 1), -1)
        G[0, 0], G[0, 1], G[1, 0] = a, b, d
        row0 = next((g for g in self.by.get(key(a, b), ()) if d in self.Q[g]), None)
        for i in range(n):
            if i:
                row0 = self.other(row0, G[i, 0], G[i, 1])
            f = row0
            for j in range(m):
                if f is None or f not in mine:
                    return None
                x, y = self.across(f, int(G[i, j]), int(G[i, j + 1])) if G[i, j + 1] >= 0 else (None, None)
                if x is None:
                    return None
                if G[i + 1, j] not in (-1, x) or G[i + 1, j + 1] not in (-1, y):
                    return None
                G[i + 1, j], G[i + 1, j + 1] = x, y
                if j + 1 < m:
                    g = self.other(f, int(G[i, j + 1]), int(G[i + 1, j + 1]))
                    if g is None or g not in mine:
                        return None
                    p, _ = self.across(g, int(G[i, j + 1]), int(G[i + 1, j + 1]))
                    if G[i, j + 2] not in (-1, p):
                        return None
                    G[i, j + 2] = p
                    f = g
        return G if (G >= 0).all() and len(set(G.ravel().tolist())) == G.size else None


def along(path, p):
    a, d = path[:-1], np.diff(path, axis=0)
    u = np.clip(((p - a) * d).sum(1) / ((d * d).sum(1) + 1e-9), 0, 1)
    q = a + u[:, None] * d
    i = int(np.linalg.norm(q - p, axis=1).argmin())
    return q[i]


class Pace:
    """How many steps a line asks for up to each of its places: one per square's length, and one more for every 50 degrees it turns.

    Points that share this evenly stand close where the line bends and wide where it runs straight, on both sides of a gap alike.
    Many lines in one table: a place is a line's number and mm from its start"""

    def __init__(self, lines, step, per_turn=50.0):
        self.first, self.gap, self.last, X, S, T, L = [], [], [], [], [], [], []
        for n, line in enumerate(lines):
            line = np.asarray(line, float)
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
            t = np.linspace(0, s[-1], max(3, int(s[-1] / 2.5) + 1))
            x = np.stack([np.interp(t, s, c) for c in line.T], 1)
            i = np.arange(len(t))
            d = x[np.minimum(i + 3, i[-1])] - x[np.maximum(i - 3, 0)]  # directions over 15 mm, so the grain of a drawn line does not count as bends
            d /= np.linalg.norm(d, axis=1)[:, None] + 1e-9
            turn = np.degrees(np.arccos(np.clip((d[1:] * d[:-1]).sum(1), -1, 1)))
            turn = np.r_[0, np.cumsum(np.where(turn > 0.3, turn, 0))]
            self.first.append(sum(map(len, X))), self.gap.append(t[1]), self.last.append(s[-1])
            X.append(x), S.append(t), T.append(turn), L.append((np.r_[0, np.cumsum(np.diff(t) / dense.at(step, (x[1:] + x[:-1]) / 2))] if isinstance(step, dense.Wide) else t / step) + turn / per_turn + 1e5 * n)
        self.first, self.gap, self.last = map(np.array, (self.first, self.gap, self.last))
        self.X, self.turn, self.load, self.s = (np.concatenate(k) if k else np.zeros(0) for k in (X, T, L, S))
        self.of, self.tree = np.repeat(np.arange(len(X)), [len(x) for x in X]) if X else np.zeros(0, int), None

    def cell(self, k, u):
        r = np.clip(u, 0, self.last[k]) / self.gap[k]
        i = np.minimum(r.astype(int), np.rint(self.last[k] / self.gap[k]).astype(int) - 1)
        return self.first[k] + i, r - i

    def place(self, k, u):
        """Position and direction"""
        i, f = self.cell(k, u)
        d = self.X[i + 1] - self.X[i]
        return self.X[i] + f[:, None] * d, d / self.gap[k][:, None]

    def half(self, k, a, b):
        """The place where half the steps from a to b are done"""
        i, f = self.cell(k, a)
        j, g = self.cell(k, b)
        x = (self.load[i] + f * (self.load[i + 1] - self.load[i]) + self.load[j] + g * (self.load[j + 1] - self.load[j])) / 2
        i = np.clip(np.searchsorted(self.load, x) - 1, self.first[k], self.first[k] + np.rint(self.last[k] / self.gap[k]).astype(int) - 1)
        return self.s[i] + (x - self.load[i]) / np.maximum(self.load[i + 1] - self.load[i], 1e-9) * self.gap[k]

    def find(self, k, p):
        X = self.X[self.first[k] : self.first[k] + int(np.rint(self.last[k] / self.gap[k])) + 1]
        a, d = X[:-1], np.diff(X, axis=0)
        u = np.clip(((p - a) * d).sum(1) / ((d * d).sum(1) + 1e-9), 0, 1)
        i = int(np.linalg.norm(a + u[:, None] * d - p, axis=1).argmin())
        return (i + u[i]) * self.gap[k]

    def finds(self, k, P):
        """find for many points at once, each on its own line"""
        if self.tree is None:
            from scipy.spatial import cKDTree

            self.tree = cKDTree(np.c_[self.X, 1e6 * self.of])
        i = self.tree.query(np.c_[P, 1e6 * np.asarray(k)])[1] - self.first[k]
        last = np.rint(self.last[k] / self.gap[k]).astype(int)
        best, far = None, None
        for a in (np.maximum(i - 1, 0), np.minimum(i, last - 1)):  # the nearest of the points 2.5 mm apart, and the pieces on both sides of it
            A = self.X[self.first[k] + a]
            d = self.X[self.first[k] + a + 1] - A
            u = np.clip(((P - A) * d).sum(1) / ((d * d).sum(1) + 1e-9), 0, 1)
            g = np.linalg.norm(A + u[:, None] * d - P, axis=1)
            best, far = (a + u, g) if best is None else (np.where(g < far, a + u, best), np.minimum(g, far))
        return best * self.gap[k]

    def bends_(self, k, u, reach=8.0):
        """bends for many places at once"""
        t = []
        for w in (u - reach, u + reach):
            i, f = self.cell(k, w)
            t.append(self.turn[i] + f * (self.turn[i + 1] - self.turn[i]))
        return t[1] - t[0]

    def bends(self, k, u, reach=8.0):
        i, f = self.cell(np.array([k, k]), np.array([u - reach, u + reach]))
        t = self.turn[i] + f * (self.turn[i + 1] - self.turn[i])
        return float(t[1] - t[0])


EFFORT = 1.0  # less than 1 while nets are only laid to be compared, see cage.choose
CALM = 0.002  # of the size of its squares a point may still move when a net is taken to be at rest
FRONT = 1.7  # how much more the first row along an edge weighs than the squares behind it
FLOW = 0.7  # how much of the way to the edges' own direction a square is turned, against the way it lies in already


def upright(X, Q, N, held, along_, pairs, back, middle=(), rounds=40, even=0.35, lines=(), aim=None):
    """All squares set upright at once. Pushing each point a little towards its neighbours never moves a long strip whose two edges have slipped against each other: that takes one shift of the whole row.
    So the best rectangle is found for every square by itself, and then all points for all rectangles in one system (local and global, Bouaziz 2012, Sorkine 2007).
    The rectangle lies along the edges of the panel, not as the square happens to lie: a whole field of squares can be upright and still cross the panel askew. along.py says which way that is.

    held: points that stay. along_: {point: way it can slide}. pairs: (point, neighbour, neighbour) that want even steps. back: brings moved points home to their lines and sheets"""
    from scipy.sparse import csr_matrix, identity

    n, m = len(X), len(Q)
    # what every point may do: slide along its line, or move within its sheet
    rows, cols, vals, k = [], [], [], 0
    ref = np.eye(3)[np.abs(N).argmin(1)]
    A_ = np.cross(N, ref)
    A_ /= np.linalg.norm(A_, axis=1)[:, None] + 1e-12
    B_ = np.cross(N, A_)
    for v in range(n):
        for d in () if held[v] else (along_[v],) if v in along_ else (A_[v], B_[v]):
            rows += [3 * v, 3 * v + 1, 3 * v + 2]
            cols += [k] * 3
            vals += d.tolist()
            k += 1
    if not k:
        return X
    G = csr_matrix((vals, (rows, cols)), (3 * n, k))
    # each corner against the middle of its square
    r = np.repeat(np.arange(4 * m), 4)
    c = np.repeat(Q, 4, axis=0).ravel()
    w = np.tile((np.eye(4) - 0.25).ravel(), m)
    S = csr_matrix((w, (r, c)), (4 * m, n))
    E = csr_matrix((np.tile([1.0, -0.5, -0.5], len(pairs)), (np.repeat(np.arange(len(pairs)), 3), pairs.ravel())), (len(pairs), n))
    from scipy.sparse import diags, kron, vstack

    # a row crosses the middle of the car square, or both halves meet in a kink there
    by = edges_of(Q.tolist())
    cross = [(a, b) if a in middle else (b, a) for a, b in by if (a in middle) != (b in middle)] if middle else []
    cross = [(v, w) for v, w in cross if v in along_]
    D = csr_matrix((np.concatenate([[*(-along_[v]), *along_[v]] for v, _ in cross]) if cross else [], (np.repeat(np.arange(len(cross)), 6), np.array([[3 * v, 3 * v + 1, 3 * v + 2, 3 * w, 3 * w + 1, 3 * w + 2] for v, w in cross], int).ravel())), (len(cross), 3 * n))
    front = course.first_rows(Q, lines)  # the row beside an edge keeps one width from end to end. What has to give does so further in
    wish = np.array([aim.get(e, np.nan) for e in course.first_rows(Q, lines, edges=True)]) if aim else None
    evenly = course.widths(*front, aim=wish)
    heavy = np.ones(m)
    if len(front[0]):
        heavy[front[0]] = FRONT
    edge_ = {int(v) for a, b in by if (a, b) in lines or len(by[a, b]) == 1 for v in (a, b)} if len(front[0]) else set()
    loose = np.array([0.3 if int(v) not in edge_ and (int(a) in edge_) != (int(b) in edge_) else 1.0 for v, a, b in pairs])  # a strip two rows wide is shared by both
    M = vstack([kron(diags(np.repeat(heavy, 4)) @ S, identity(3)), even * kron(diags(loose) @ E, identity(3)) if len(pairs) else even * kron(E, identity(3)), 1.5 * D]).tocsr()
    H = M @ G
    solve = balanced(H.T @ H + 1e-3 * identity(k)).solve
    way, _sure = course.field(X, Q, lines) if FLOW else (None, None)
    askew = lambda Y: float(((course.off(Y, Q, way) / 45) ** 2).sum()) * FLOW if FLOW else 0.0
    def rows_off(Y):
        """How far the first rows are from the one width they should have"""
        if not len(front[0]):
            return 0.0
        q = Y[Q]
        u, v = (q[:, 1] - q[:, 0] + q[:, 2] - q[:, 3]) / 2, (q[:, 3] - q[:, 0] + q[:, 2] - q[:, 1]) / 2
        lu, lv = (np.linalg.norm(x, axis=1)[:, None] + 1e-9 for x in (u, v))
        return 0.5 * float((np.log(np.concatenate(evenly(lu, lv)) / np.concatenate((lu, lv))) ** 2).sum())

    rounds = max(4, round(rounds * EFFORT))
    worst = squareness(X, Q)
    lean = lambda s, Y: askew(Y) + rows_off(Y) + float((np.clip(1 - s, 0, 2) ** 2).sum()) + 0.02 * float(((D @ Y.ravel()) ** 2).sum()) / (np.linalg.norm(X[Q[:, 0]] - X[Q[:, 1]], axis=1).mean() ** 2 + 1e-9)
    cost = lean(worst, X)
    for _ in range(rounds):
        q = X[Q]
        u, v = (q[:, 1] - q[:, 0] + q[:, 2] - q[:, 3]) / 2, (q[:, 3] - q[:, 0] + q[:, 2] - q[:, 1]) / 2
        lu, lv = np.linalg.norm(u, axis=1)[:, None] + 1e-9, np.linalg.norm(v, axis=1)[:, None] + 1e-9
        a, b = u / lu, v / lv
        s, d = a + b, a - b
        s, d = s / (np.linalg.norm(s, axis=1)[:, None] + 1e-9), d / (np.linalg.norm(d, axis=1)[:, None] + 1e-9)
        a, b = (s + d) / np.sqrt(2), (s - d) / np.sqrt(2)
        if FLOW:
            n_ = np.cross(a, b)
            a = a + FLOW * (course.nearest(a, n_, way) - a)
            a /= np.linalg.norm(a, axis=1)[:, None] + 1e-9
            b = np.cross(n_, a)
        lu, lv = evenly(lu, lv)
        a, b = a * lu / 2, b * lv / 2
        goal = (np.stack([-a - b, a - b, a + b, b - a], 1) * heavy[:, None, None]).reshape(-1, 3)
        rest = np.r_[goal.ravel(), np.zeros(3 * len(pairs) + len(cross))] - M @ X.ravel()
        go = (G @ solve(H.T @ rest)).reshape(-1, 3)
        short = np.full(n, np.inf)
        edge = np.linalg.norm(q - np.roll(q, -1, 1), axis=2)
        for j in range(4):
            np.minimum.at(short, Q[:, j], np.minimum(edge[:, j], edge[:, j - 1]))
        go *= np.minimum(1.0, 0.5 * short / np.maximum(np.linalg.norm(go, axis=1), 1e-9))[:, None]
        for share in (1.0, 0.5, 0.25):
            Y = back(X + share * go)
            now = squareness(Y, Q)
            for _ in range(4):  # whatever would be folded by this stays where it was
                bad = (now < 0.2) & (now < worst - 1e-4)
                if not bad.any():
                    break
                stay = np.unique(Q[bad])
                Y[stay] = X[stay]
                now = squareness(Y, Q)
            got = lean(now, Y)
            if not ((now < 0.2) & (now < worst - 1e-4)).any() and got < cost - 1e-4:
                break
        else:
            break
        done = cost - got < 0.002 * cost
        X, worst, cost = Y, now, got
        if done:
            break
    return X


def relax(P, quads, on_line, curves, middle, rounds=90, still=(), size=None, creases=None):
    """Every square turns towards a rectangle, every row towards equal steps. The sheet itself stays where it is."""
    size_ = size
    rounds = max(6, round(rounds * EFFORT)) if EFFORT < 1 else rounds
    P, Q = np.asarray(P, float), np.asarray(quads, int)
    n = len(P)
    topo = course.once("topology", Q, n, lambda: net.Topology(Q, n))
    P = unfold(P, Q, topo, {int(v) for e in on_line for v in e} | {v for e in topo.border for v in e})
    X = P.copy()
    names = defaultdict(set)
    for e, found in on_line.items():
        for v in e:
            names[int(v)] |= found
    degree = defaultdict(int)
    for e in on_line:
        for v in e:
            degree[int(v)] += 1
    rim = {v for e in topo.border for v in e}
    slide, hold = {}, np.zeros(n, bool)
    hold[list(still)] = True
    known = sorted({k for found in names.values() if len(found) == 1 for k in found if k in curves})
    steps, beside_, line_of = {}, defaultdict(list), {k: i for i, k in enumerate(known)}
    for a, b in on_line:
        beside_[int(a)].append(int(b)), beside_[int(b)].append(int(a))
    step_ = size if isinstance(size, dense.Wide) else usual_step(P, Q)
    pace = course.once("pace", np.zeros(0), (id(step_) if isinstance(step_, dense.Wide) else step_, *(np.asarray(curves[k]).tobytes() for k in known)), lambda: Pace([curves[k] for k in known], step_))
    at_ = [(v, line_of[next(iter(found))]) for v, found in names.items() if len(found) == 1 and next(iter(found)) in line_of]
    turns_ = dict(zip((v for v, _ in at_), pace.bends_(np.array([k for _, k in at_]), pace.finds(np.array([k for _, k in at_]), X[[v for v, _ in at_]])).tolist())) if at_ else {}
    for v, found in names.items():
        both = [curves[k] for k in found if k in curves]
        if len(found) != 1 or degree[v] != 2 or not both or v in middle:
            hold[v] = True
            continue
        slide[v] = both[0]
        k = line_of[next(iter(found))]
        steps[v] = k, *beside_[v][:2]
        if turns_[v] > 40:
            hold[v] = True  # it stands on a small corner, and that is where a point belongs
    for v in rim - set(names):
        if v not in middle:
            hold[v] = True
    for v in middle:
        if len(topo.vf[v]) == 1:
            hold[v] = True
    across_ = course.once("through", Q, n, lambda: [topo.through(v) for v in range(n)])
    pairs = [(v, a, b) for v in np.flatnonzero(~hold).tolist() if v not in rim for a, b in across_[v]]
    for v in list(slide) + list(middle):  # along its own line or the car's middle
        if hold[v]:
            continue
        two = [w for w in topo.nbr[v] if (w in middle if v in middle else key(v, w) in on_line)]
        if len(two) == 2:
            pairs.append((v, *two))
    pairs = np.array(pairs, int).reshape(-1, 3)
    poles = np.array([v for v in range(n) if not hold[v] and v not in slide and v not in middle and len(topo.nbr[v]) != 4 and v not in rim], int)
    count, seen = np.zeros(n), np.zeros(n)
    np.add.at(count, Q.ravel(), 1)
    np.add.at(seen, pairs[:, 0], 1)
    mid = np.array(sorted(middle), int)
    slow = np.array(sorted(v for v in slide if not hold[v]), int)
    inside = np.array([v for v in range(n) if v not in slide and v not in middle and not hold[v]], int)
    size, u_ = np.zeros(n), np.zeros(n)
    lk, la, lb = (np.array([steps[v][i] for v in slow], int) for i in range(3))
    ua, ub = (pace.finds(lk, X[w]) if len(lk) else np.zeros(0) for w in (la, lb))  # where the neighbours stand on the same line
    if len(lk):
        u_[slow] = pace.finds(lk, X[slow])
    glide_a, glide_b = np.isin(la, slow), np.isin(lb, slow)
    near = np.isin(Q, poles).any(1)[:, None]
    tri = net.triangles(Q)
    from scipy.spatial import cKDTree
    search = cKDTree(P[tri].mean(1)) if len(inside) else None
    by_crease = False
    if (rounds >= 10 or EFFORT < 1 and rounds > 6) and len(slow):
        ways = pace.place(lk, u_[slow])[1]
        go_ = {int(v): ways[i] for i, v in enumerate(slow)}
        for v in middle:
            two = [w for w in topo.nbr[v] if w in middle]
            if not hold[v] and len(two) == 2:
                d = X[two[1]] - X[two[0]]
                d[1] = 0
                go_[int(v)] = d / (np.linalg.norm(d) + 1e-9)
            else:
                hold[v] = hold[v] or len(two) != 2

        def home(Y):
            Y = Y.copy()
            Y[slow] = pace.place(lk, pace.finds(lk, Y[slow]))[0]
            if search is not None and len(inside):
                Y[inside] = onto(P, tri, Y[inside], search=search)
            return Y

        by_crease = course.by_crease(X, on_line, curves, creases, lambda p: dense.at(size_, p[None])[0]) if creases and size_ is not None else None
        X = upright(X, Q, net.normals(X, Q), hold, go_, pairs, home, middle, lines=on_line, aim=by_crease)
        u_[slow] = pace.finds(lk, X[slow])
    from scipy.sparse import csr_matrix

    m, flat = len(Q), Q.T.ravel()
    order = np.argsort(flat, kind="stable")
    used, first = np.unique(flat[order], return_index=True)
    give = csr_matrix((1 / np.maximum(count, 1)[flat], (flat, np.arange(4 * m))), (n, 4 * m))  # the mean over all squares around a point
    half = csr_matrix((np.repeat(0.5 / np.maximum(seen, 1)[pairs[:, 0]], 2), (np.repeat(pairs[:, 0], 2), pairs[:, 1:].ravel())), (n, n)) if len(pairs) else csr_matrix((n, n))
    many, root = np.maximum(count, 1), np.sqrt(0.5)
    sees = seen[:, None] > 0
    length = lambda x: np.sqrt(np.einsum("ij,ij->i", x, x))[:, None] + 1e-9
    size[:] = np.inf
    round_poles = csr_matrix((np.concatenate([np.full(len(topo.nbr[v]), 1 / len(topo.nbr[v])) for v in poles]), (np.repeat(np.arange(len(poles)), [len(topo.nbr[v]) for v in poles]), np.concatenate([list(topo.nbr[v]) for v in poles]))), (len(poles), n)) if len(poles) else None
    for turn in range(rounds):
        q = X[Q]
        c = (q[:, 0] + q[:, 1] + q[:, 2] + q[:, 3]) / 4
        e, f = (q[:, 2] - q[:, 0]) / 2, (q[:, 3] - q[:, 1]) / 2
        u, v = e - f, e + f
        lu, lv = length(u), length(v)
        a, b = u / lu, v / lv
        s, d = a + b, a - b  # the two halves of the angle stand square to each other, whatever the angle is
        s, d = s * (root / length(s)), d * (root / length(d))
        a_, b_ = s + d, s - d
        size[used] = np.minimum.reduceat(np.tile(np.minimum(lu, lv)[:, 0], 4)[order], first)
        wide = (np.bincount(flat, np.tile((lu + lv)[:, 0] / 2, 4), n) / many)[Q].mean(1)[:, None]  # and a little towards the size of the squares around it
        tu, tv = lu * (wide / lu) ** 0.2, lv * (wide / lv) ** 0.2
        a, b = np.where(near, 0.5 * a_ + 0.5 * a, a_) * (tu / 2), np.where(near, 0.5 * b_ + 0.5 * b, b_) * (tv / 2)
        step = give @ np.concatenate([c - a - b, c + a - b, c + a + b, c - a + b]) - X
        even = np.where(sees, half @ X - X, 0)
        if len(slow):
            us = u_[slow]
            aim = pace.half(lk, np.where(glide_a, u_[la], ua), np.where(glide_b, u_[lb], ub)) - us
        move = 0.55 * step + 0.3 * even
        if len(poles):  # a pole stands in the middle of its neighbours
            move[poles] = 0.6 * (round_poles @ X - X[poles])
        move[slow] = 0
        move[hold] = 0
        N = net.normals(X, Q)
        move -= np.einsum("ij,ij->i", move, N)[:, None] * N
        far = np.sqrt(np.einsum("ij,ij->i", move, move))
        move *= np.minimum(1, 0.25 * size / np.maximum(far, 1e-9))[:, None]
        was = X.copy()
        X += move
        if len(slow):  # a line keeps its own even steps, or its points would crowd into a corner
            go = 0.35 * (step[slow] * pace.place(lk, us)[1]).sum(1) + 0.5 * aim
            go = np.clip(go, -0.25 * size[slow], 0.25 * size[slow])
            pa, pb = np.where(glide_a, u_[la], ua), np.where(glide_b, u_[lb], ub)
            low, high = np.minimum(pa, pb), np.maximum(pa, pb)
            slack = 0.42 * (high - low)  # and no step is much shorter than the next one, or a row would vanish in a corner
            u_[slow] = np.clip(np.where(high - low > 1e-6, np.clip(us + go, np.minimum(low + slack, us + np.abs(go)), np.maximum(high - slack, us - np.abs(go))), us + go), 0, pace.last[lk])
            X[slow] = pace.place(lk, u_[slow])[0]
        if len(mid):
            X[mid, 1] = P[mid, 1]
        prior_square = None
        for _ in range(4):  # a step that folds a square is not taken
            now = squareness(X, Q)
            if now.min() >= 0.25:
                break
            if prior_square is None:
                prior_square = squareness(was, Q)
            bad = (now < 0.25) & (now < prior_square - 1e-4)
            if not bad.any():
                break
            back = np.unique(Q[bad])
            X[back] = was[back]
            if len(slow):
                u_[slow] = np.where(np.isin(slow, back), us, u_[slow])
        calm = turn > 4 and (np.abs(X - was).max(1) < CALM * np.minimum(size, 1e3)).all()  # nothing goes anywhere any more
        if search is not None and (turn % 6 == 5 or turn == rounds - 1 or calm):
            X[inside] = onto(P, tri, X[inside], search=search)
        if calm:
            break
    if (rounds >= 10 or EFFORT < 1) and len(slow) and by_crease is not False:  # what went on step by step has let the long rows slip back a little
        ways = pace.place(lk, u_[slow])[1]
        X = upright(X, Q, net.normals(X, Q), hold, {**go_, **{int(v): ways[i] for i, v in enumerate(slow)}}, pairs, home, middle, rounds=12, lines=on_line, aim=by_crease)
    for k in np.unique(lk):
        mine = slow[lk == k]
        X[mine] = edit.nears(curves[known[k]], X[mine])[0]
    return X


def usual_step(P, Q):
    return float(np.median(np.linalg.norm(P[Q] - P[np.roll(Q, -1, 1)], axis=2)))


def unfold(P, Q, topo, fixed):
    """A patch with a hollow side may lie over itself in the middle. There its points first hang between their neighbours like a net"""
    from scipy.sparse import coo_matrix

    P = P.copy()
    for rings in (2, 4, 7):
        bad = squareness(P, Q) < 0.08
        if not bad.any():
            break
        free = set(Q[bad].ravel().tolist())
        for _ in range(rings):
            free |= {w for v in free for w in topo.nbr[v]}
        free = np.array(sorted(free - fixed), int)
        if not len(free):
            break
        at = np.full(len(P), -1)
        at[free] = np.arange(len(free))
        I, J, V, b = [], [], [], np.zeros((len(free), 3))
        for i, v in enumerate(free):
            w = topo.nbr[v]
            I.append(i), J.append(i), V.append(len(w))
            for x in w:
                if at[x] >= 0:
                    I.append(i), J.append(at[x]), V.append(-1)
                else:
                    b[i] += P[x]
        A = coo_matrix((V, (I, J)), (len(free), len(free))).tocsr()
        Y = P.copy()
        Y[free] = balanced(A).solve(b)
        if (squareness(Y, Q) < 0.08).sum() <= bad.sum():
            P = Y
    return P


def onto(P, tri, X, near=20, search=None):
    """Closest place on the sheet as it was"""
    from scipy.spatial import cKDTree

    T = P[tri]
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    if search is None:
        search = cKDTree(T.mean(1))
    count = min(near, len(T))
    out = X.copy()
    batch = max(1, 32768 // count)
    for start in range(0, len(X), batch):
        x = X[start:start + batch]
        idx = np.asarray(search.query(x, k=count)[1]).ravel()
        q = closest(np.repeat(x, count, 0), a[idx], b[idx], c[idx]).reshape(len(x), count, 3)
        d = np.linalg.norm(q - x[:, None], axis=2)
        out[start:start + batch] = q[np.arange(len(x)), d.argmin(1)]
    return out


def closest(p, a, b, c):
    """Closest point of a triangle, for many pairs at once"""
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
    q = p - ((p - a) * n).sum(1)[:, None] * n
    side = lambda x, y: (np.cross(y - x, q - x) * n).sum(1)
    inside = (side(a, b) >= 0) & (side(b, c) >= 0) & (side(c, a) >= 0)
    best, out = np.full(len(p), np.inf), q.copy()
    for x, y in ((a, b), (b, c), (c, a)):
        d = y - x
        t = np.clip(((p - x) * d).sum(1) / ((d * d).sum(1) + 1e-12), 0, 1)
        e = x + t[:, None] * d
        g = np.linalg.norm(e - p, axis=1)
        w = ~inside & (g < best)
        best[w], out[w] = g[w], e[w]
    return out


def score(P, quads, on_line=(), sharp=(), owner=None):
    """What a wire view shows, in numbers"""
    P, Q = np.asarray(P, float), np.asarray(quads, int)
    q, square = P[Q], squareness(P, Q)
    l = np.linalg.norm(np.roll(q, -1, 1) - q, axis=2) + 1e-9
    long = np.maximum(l[:, 0] + l[:, 2], l[:, 1] + l[:, 3]) / np.minimum(l[:, 0] + l[:, 2], l[:, 1] + l[:, 3])
    area = np.linalg.norm(np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]), axis=1) / 2 + 1e-9
    by = edges_of(Q.tolist())
    jump = [(max(area[f[0]], area[f[1]]) / min(area[f[0]], area[f[1]]), f) for x, f in by.items() if len(f) == 2 and x not in on_line]
    link, rim = defaultdict(set), set()
    for (a, b), f in by.items():
        link[a].add(b), link[b].add(a)
        if len(f) == 1:
            rim |= {a, b}
    hard = {int(v) for x in sharp for v in x}
    poles = {v: len(w) for v, w in link.items() if v not in rim and len(w) != 4}
    half = P[Q].mean(1)[:, 1] >= -1e-6
    j = np.array([x for x, _ in jump]) if jump else np.ones(1)
    return dict(
        quads=int(len(Q)), square_mean=round(float(square[half].mean()), 3), square_p5=round(float(np.percentile(square[half], 5)), 3), folded=int((square[half] < 0.05).sum()),
        long_p95=round(float(np.percentile(long[half], 95)), 2), jump_p95=round(float(np.percentile(j, 95)), 2), poles=len(poles), poles_on_folds=sum(v in hard for v in poles), high_poles=sum(k > 5 for k in poles.values()),
        worst=[dict(at_mm=np.round(q[i].mean(0)).astype(int).tolist(), square=round(float(square[i]), 2), long=round(float(long[i]), 1), panel=base(owner[i]) if owner is not None else None) for i in np.argsort(square + np.where(half, 0, 9))[:12]],
    )  # fmt: skip


def price(P, quads, owner, size, on_line=None, curves=None):
    """What each panel's squares cost: leaning, too narrow, too long, poles, and corners cut short. The same measure for every way to divide it"""
    P, Q = np.asarray(P, float), np.asarray(quads, int)
    q, wide = P[Q], size
    size = dense.at(size, q.mean(1))
    l = np.linalg.norm(np.roll(q, -1, 1) - q, axis=2) + 1e-9
    w, h = (l[:, 0] + l[:, 2]) / 2, (l[:, 1] + l[:, 3]) / 2
    c = 6 * np.clip(1 - squareness(P, Q), 0, 1.5) ** 2 + 0.4 * np.clip(np.log2(w / size) ** 2, 0, 9) + 0.4 * np.clip(np.log2(h / size) ** 2, 0, 9)
    c += 3 * (course.off(P, Q, course.field(P, Q, on_line or ())[0]) / 45) ** 2  # and rows that run askew to the edges
    three, at_edge = course.three_sided(P, Q, on_line or ())
    c += 2.0 * three + 4.0 * at_edge  # a square that is a triangle to the eye, and right at an edge
    c += 4 * np.clip(-np.log2(l.min(1) / size) - 2.6, 0, 3) ** 2  # an edge a sixth as long as the others or shorter pinches everything around it
    out, who = defaultdict(float), [base(o) for o in owner]
    for o, x in zip(who, c):
        out[o] += float(x)
    by, link, touch = edges_of(Q.tolist()), defaultdict(set), defaultdict(list)
    rim = {v for e, f in by.items() if len(f) == 1 for v in e}
    for a, b in by:
        link[a].add(b), link[b].add(a)
    for i, f in enumerate(Q.tolist()):
        for v in f:
            touch[v].append(who[i])
    for v, n in link.items():
        if v not in rim and len(n) != 4:
            for o in touch[v]:
                out[o] += 1.5 * abs(len(n) - 4) / len(touch[v])
    edges = [(e, next(iter(found))) for e, found in (on_line or {}).items() if len(found) == 1 and next(iter(found)) in curves and key(*e) in by]
    known = sorted({n for _, n in edges})
    if known:  # one square that goes round a bend of 90 degrees is a chopped corner, whatever its own angles are
        pace, at = Pace([curves[n] for n in known], wide), {n: i for i, n in enumerate(known)}
        for e, n in edges:
            i, f = pace.cell(np.array([at[n]] * 2), np.array([pace.find(at[n], P[v]) for v in e]))
            t = pace.turn[i] + f * (pace.turn[i + 1] - pace.turn[i])
            over = max(abs(t[1] - t[0]) - 45, 0) / 30
            for g in by[key(*e)] if over else ():
                out[who[g]] += min(4 * over**2, 16)
            long = float(np.log2(max(np.linalg.norm(P[e[0]] - P[e[1]]), 1e-6) / dense.at(wide, P[list(e)].mean(0)[None])[0])) - 0.7  # a drawn line is held by its points. One long edge among short ones leaves the metal beside it to itself
            for g in by[key(*e)] if long > 0 else ():
                out[who[g]] += min(3 * long**2, 16)
    return dict(out)


def improve_angles(points, quads, locks, target=0.60, rounds=8):
    """Improve acute corners on the scaffold without moving rails, poles or open borders.

    Differentiate the signed corner sine in the local tangent plane. Accept a slide
    only if the worst corner and the total deficit improve on the original surface.
    The final sheet and rail fit is still evaluated separately by live.
    """
    P, Q = np.asarray(points, float), np.asarray(quads, int)
    quality = squareness(P, Q)
    if quality.min() >= target:
        return P
    by = edges_of(Q.tolist())
    fixed = set(locks) | {v for edge, faces in by.items() if len(faces) != 2 for v in edge}
    degree = np.bincount(Q.ravel(), minlength=len(P))
    fixed.update(np.flatnonzero(degree != 4))
    tri = net.triangles(Q)
    incident = defaultdict(list)
    for i, (a, b, c) in enumerate(tri.tolist()):
        for v in (a, b, c):
            incident[v].append(i)
    # A vertex can slide only on its incident triangles, never to the opposite side of a fold.
    step = np.full(len(P), np.inf)
    for a, b in by:
        length = np.linalg.norm(P[a] - P[b])
        step[a], step[b] = min(step[a], length), min(step[b], length)
    X = P.copy()
    energy = lambda s: float((np.minimum(s - target, 0) ** 2).sum())
    for _ in range(rounds):
        choose = Q[quality < target]
        free = np.array(sorted(set(choose.ravel()) - fixed), int)
        if not len(free):
            break
        p = X[choose]
        normal = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
        n = normal[:, None]
        a, b = np.roll(p, -1, 1) - p, np.roll(p, 1, 1) - p
        u, v = (np.linalg.norm(x, axis=2, keepdims=True) + 1e-9 for x in (a, b))
        s = (np.cross(a, b) * n).sum(2, keepdims=True) / (u * v)
        w = np.maximum(target - s, 0)
        da = w * (np.cross(b, n) / (u * v) - s * a / u**2)
        db = w * (np.cross(n, a) / (u * v) - s * b / v**2)
        grad = np.zeros_like(X)
        np.add.at(grad, choose, np.roll(da, 1, 1) + np.roll(db, -1, 1) - da - db)
        move = grad[free] * step[free, None]**2
        move *= np.minimum(1, 0.16 * step[free] / (np.linalg.norm(move, axis=1) + 1e-12))[:, None]
        ii = np.repeat(np.arange(len(free)), [len(incident[i]) for i in free])
        a, b, c = P[tri[[f for i in free for f in incident[i]]]].transpose(1, 0, 2)
        for fraction in (1.0, 0.5, 0.25, 0.125):
            y = X[free] + fraction * move
            delta = y - P[free]
            y = P[free] + delta * np.minimum(1, 0.35 * step[free] / (np.linalg.norm(delta, axis=1) + 1e-12))[:, None]
            q = closest(y[ii], a, b, c)
            distance = ((q - y[ii]) ** 2).sum(1)
            idx = np.lexsort((distance, ii))
            chosen = idx[np.r_[True, np.diff(ii[idx]) > 0]]
            trial = X.copy()
            trial[free] = q[chosen]
            now = squareness(trial, Q)
            if (now.min() >= quality.min() - 1e-8 and not ((now <= 0) & (quality > 0)).any()
                    and energy(now) < energy(quality) - 1e-8):
                X, quality = trial, now
                break
        else:
            break
    return X


def weave(P, quads, owner, on_line, curves, size, carve=(), middle_tol=1.0, thin=True, rounds=90, gaps=(), creases=None):
    """All of it, on one half. Returns the new net and what was done to it"""
    before = score(P, quads, on_line, owner=owner)
    W = Net(P, quads, owner, on_line, size, curves, gaps, creases)

    def smooth(rounds):
        X, Q = np.array(W.P), np.array(W.Q)
        middle = {v for v in W.rim if abs(X[v, 1]) <= middle_tol}
        used = set(Q.ravel().tolist())
        ids = np.array(sorted(used))
        to = np.full(len(X), -1)
        to[ids] = np.arange(len(ids))
        lines = {key(int(to[a]), int(to[b])): n for (a, b), n in W.line.items() if a in used and b in used}
        Y = relax(X[ids], to[Q], lines, curves, {int(to[v]) for v in middle}, rounds, size=size, creases=creases)
        for i, y in zip(ids, Y):
            W.P[i] = y

    smooth(rounds // 2)
    left = [job[0] for job in carve]
    for turn in range(3):
        did = 0
        for step in ((W.thin, W.split) if turn == 0 else (W.thin,)) if thin else ():  # what was made one stays one
            for _k in range(200):
                if not step():
                    break
                did += 1
        smooth(rounds // 2)
        if turn == 0:  # a lid goes into a grid that is already in order
            for job in carve:
                for more in range(5):
                    if W.carve(*job):
                        left.remove(job[0])
                        smooth(rounds // 3)
                        break
                    if more == 4 or not W.room_for(*job[1:]):
                        break
                    smooth(rounds // 3)
        elif not did:
            break
    smooth(rounds)
    X, Q = np.array(W.P), np.array(W.Q)
    ids = np.array(sorted(set(Q.ravel().tolist())))
    to = np.full(len(X), -1)
    to[ids] = np.arange(len(ids))
    lines = defaultdict(set, {key(int(to[a]), int(to[b])): n for (a, b), n in W.line.items() if to[a] >= 0 and to[b] >= 0 and key(a, b) in W.by})
    X, Q = X[ids], to[Q]
    # Keep the default surface. improve_angles is an explicit local experiment.
    # Better corner angles on a cage can increase intersections after rolling.
    return X, Q, list(W.owner), lines, dict(before=before, after=score(X, Q, lines, owner=W.owner), done=W.done, left_out=left)


def stands(X, points):
    """Where points lie on a line, in mm from its start"""
    X = np.asarray(X, float)
    a, d = X[:-1], np.diff(X, axis=0)
    long = np.linalg.norm(d, axis=1)
    s = np.r_[0, np.cumsum(long)]
    out = []
    for p in np.asarray(points, float).reshape(-1, 3):
        t = np.clip(((p - a) * d).sum(1) / (long * long + 1e-9), 0, 1)
        i = int(np.linalg.norm(a + t[:, None] * d - p, axis=1).argmin())
        out.append(s[i] + t[i] * long[i])
    return np.array(out), s


def apart(u, least):
    """Places on a line, sorted, with those that stand on the same spot taken as one"""
    u = np.sort(np.asarray(u, float).ravel())
    return u[np.r_[True, np.diff(u) > least]] if len(u) else u


def pair_up(A, B, fa, fb, reach=2.5, skip=0.7):
    """Two rows of places along one gap. Which stand across from each other: [(i, j, place)], ends included.

    As many as possible are paired, in order. Where one side has a step more, it is left over in one spot, and all the others still meet.
    A corner keeps its place, and the other side comes to it"""
    n, m = len(A), len(B)
    if n < 2 or m < 2 or n + m == 4:
        return []
    pitch = min((A[-1] - A[0]) / (n - 1), (B[-1] - B[0]) / (m - 1))
    both = np.full((n, m), np.inf)
    both[0, 0], come = 0, {}
    for i in range(1, n):
        for j in range(1, m):
            far = abs(A[i] - B[j]) / pitch
            if far > reach or (fa[i] and fb[j] and far * pitch > 6 and (i, j) != (n - 1, m - 1)):
                continue
            for di, dj in ((1, 1), (1, 2), (2, 1), (1, 3), (3, 1)):
                if i < di or j < dj or not np.isfinite(both[i - di, j - dj]):
                    continue
                c = both[i - di, j - dj] + 0.12 * far * far + skip * (di + dj - 2)
                if c < both[i, j]:
                    both[i, j], come[i, j] = c, (i - di, j - dj)
    if not np.isfinite(both[-1, -1]):
        return []
    at, out = (n - 1, m - 1), []
    while at:
        i, j = at
        a, b = A[i], B[j]
        out.append((i, j, a if fa[i] and not fb[j] else b if fb[j] and not fa[i] else (a + b) / 2))
        at = come.get(at)
    out = out[::-1]
    return out if len(out) > 2 and all(y[2] - x[2] > 4 for x, y in zip(out[:-1], out[1:])) else []


def along_gaps(P, lines_of, curves, gaps, beside=None, banks=()):
    """Every line with a gap: who has points along it. {line: [(net or None, points, places in mm, is it a corner)]}"""
    want = defaultdict(list)
    for k, lines in enumerate(lines_of):
        names, at, degree = defaultdict(set), defaultdict(set), defaultdict(int)
        for e, found in lines.items():
            for v in e:
                names[v] |= found
            for n in found:
                if n in curves and (any(fnmatchcase(n, g) for g in gaps) or n in (beside or {}) or any(n in b for b in banks)):
                    at[n] |= set(e)
                    for v in e:
                        degree[n, v] += 1
        for n, ids in at.items():
            ids = np.array(sorted(ids))
            u = stands(curves[n], P[k][ids])[0]
            order = np.argsort(u)
            want[n].append((k, ids[order], u[order], np.array([len(names[v]) > 1 or degree[n, v] == 1 for v in ids[order]])))
    for n, others in (beside or {}).items():
        if n in want:
            E = np.asarray(others, float).reshape(-1, 2, 4)
            u = stands(curves[n], E[:, :, :3])[0].reshape(-1, 2)
            corner = apart(u[E[:, :, 3] > 0.5], 4.0)
            u = np.sort(u, axis=1)
            u = u[np.argsort(u[:, 0])]
            for run in np.split(u, np.flatnonzero(u[1:, 0] > np.maximum.accumulate(u[:, 1])[:-1] + 6) + 1):  # where it breaks off, something else begins
                v = apart(run, 4.0)
                f = np.array([len(corner) > 0 and np.abs(corner - x).min() < 4 for x in v])
                f[[0, -1]] = True
                want[n].append((None, None, v, f))
    for a, b in banks:  # what stands on the other bank is seen from this one
        if a in want and b in want and a in curves and b in curves:
            far = []
            for k, ids, u, f in want[b]:
                if k is not None:
                    v = stands(curves[a], P[k][ids])[0]
                    order = np.argsort(v)
                    far.append((k, ids[order], v[order], f[order], b))
            want[a, b] = [(*x, a) for x in want[a] if x[0] is not None] + far
    return want


def stretches(want):
    """The pieces of a gap between two corners that both sides know: (line, one side, other side, from, to on each)"""
    for n, sides in want.items():
        for i in range(len(sides)):
            for j in range(i + 1, len(sides)):
                a, b = sides[i], sides[j]
                if a[0] is None and b[0] is None or (a[0] == b[0] if len(a) == 4 else a[4] == b[4]):
                    continue
                near_ = 6 if len(a) == 4 else 25
                pins = [(x, y) for x in np.flatnonzero(a[3]) for y in np.flatnonzero(b[3]) if abs(a[2][x] - b[2][y]) < near_]
                for one, two, turn in ((a, b, 1), (b, a, -1)):  # one side ends where the other runs on: a T. The nearest point of the other side belongs there
                    for x in (0, len(one[2]) - 1):
                        y = int(np.abs(two[2] - one[2][x]).argmin())
                        if len(two[2]) > 2 and not any(p[::turn][0] == x or p[::turn][1] == y for p in pins) and abs(two[2][y] - one[2][x]) < 0.6 * (two[2][-1] - two[2][0]) / (len(two[2]) - 1):
                            pins.append((x, y)[::turn])
                pins = sorted(set(pins))
                pins = [p for k, p in enumerate(pins) if k == 0 or p[0] > pins[k - 1][0] and p[1] > pins[k - 1][1]]
                for p, q in zip(pins[:-1], pins[1:]):
                    yield n, a, b, p, q


def balance(nets, curves, gaps, size, middle_tol=1.0, beside=None, banks=(), most=80, creases=None):
    """Both sides of a gap get the same number of squares. A row is added or taken out from edge to edge, or three become one a little way in,
    whichever is cheapest for the net. What a gap needs weighs more than an even step, and less than a net that breaks.

    banks: pairs of lines with a slim part between them, one row wide. Both sides of it need the same steps too"""
    nets = [Net(X, Q, own, lines, size, curves, gaps, creases) for X, Q, own, lines, _ in nets]
    did = 0

    def tidy(W, rounds):
        X, Q = np.array(W.P), np.array(W.Q)
        ids = np.array(sorted(set(Q.ravel().tolist())))
        to = np.full(len(X), -1)
        to[ids] = np.arange(len(ids))
        lines = {key(int(to[a]), int(to[b])): n for (a, b), n in W.line.items() if to[a] >= 0 and to[b] >= 0}
        for i, y in zip(ids, relax(X[ids], to[Q], lines, curves, {int(to[v]) for v in W.rim if abs(X[v, 1]) <= middle_tol}, rounds, size=size, creases=creases)):
            W.P[i] = y

    while did < most:
        for W in nets:
            W.need = {}
        for n, (ka, ia, *_a), (kb, ib, *_b), (a0, b0), (a1, b1) in stretches(along_gaps([np.array(W.P) for W in nets], [W.line for W in nets], curves, gaps, beside, banks)):
            d = (b1 - b0) - (a1 - a0)
            for k, ids, lack in ((ka, None if ka is None else ia[a0 : a1 + 1], d), (kb, None if kb is None else ib[b0 : b1 + 1], -d)):
                if k is not None:
                    for v, w in zip(ids[:-1], ids[1:]):
                        nets[k].need[key(int(v), int(w))] = lack
        best = (0.5, None, None)
        for W in nets:
            if not any(W.need.values()):
                continue
            want = frozenset(W.need.items())
            if getattr(W, "offers", (None,))[0] != want:  # a net that was not touched, with the same wishes, has the same to offer
                W.offers = want, (("thin", W.thin_place()), ("split", W.split_place()), ("row", W.row_place()))
            for how, (win, at) in W.offers[1]:
                if at is not None and win > best[0]:
                    best = (win, W, (how, at))
        if best[1] is None:
            break
        W, (how, at) = best[1:]
        W.thin() if how == "thin" else W.split() if how == "split" else W.row(*at)
        W.offers = (None,)
        tidy(W, 10)
        did += 1
    out = []
    for W in nets:
        W.need = None
        tidy(W, 40 if did else 4)
        X, Q = np.array(W.P), np.array(W.Q)
        ids = np.array(sorted(set(Q.ravel().tolist())))
        to = np.full(len(X), -1)
        to[ids] = np.arange(len(ids))
        lines = defaultdict(set, {key(int(to[a]), int(to[b])): n for (a, b), n in W.line.items() if to[a] >= 0 and to[b] >= 0 and key(a, b) in W.by})
        out.append((X[ids], to[Q], list(W.owner), lines, W.done))
    return out


def match(nets, curves, gaps, middle_tol=1.0, beside=None, banks=(), size=None, creases=None):
    """Both sides of a gap: between two corners with the same number of points on either side they come to stand face to face.

    beside: {line: edges as pairs of points} of parts that are finished. They stay, and this net comes to them"""
    P = [np.array(n[0]) for n in nets]
    want = along_gaps(P, [n[3] for n in nets], curves, gaps, beside, banks)
    still, same, whole, pairs, ways, straight = defaultdict(set), 0, 0, [], {}, {}
    rims = []
    for k, (_, Q, *_r) in enumerate(nets):
        rim = {v for e, f in edges_of(Q.tolist()).items() if len(f) == 1 for v in e}
        rims.append({v for v in rim if abs(P[k][v, 1]) <= middle_tol})

    def settle(k, X, hold, rounds):
        return relax(X, nets[k][1], nets[k][3], curves, rims[k], rounds, hold, size=size, creases=creases)

    def carried(k, X):
        """What lies behind a moved edge goes along, less and less the further away it is"""
        Q, n = nets[k][1], len(X)
        D = X - P[k]
        fast = np.zeros(n, bool)
        fast[[v for e in nets[k][3] for v in e]] = True
        fast[[v for e, f in edges_of(Q.tolist()).items() if len(f) == 1 for v in e]] = True
        E = np.array(list(edges_of(Q.tolist())), int)
        M = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)).tocsr()
        w = np.asarray(M.sum(1)).ravel()[:, None] + 1e-9
        for _ in range(60):
            D = np.where(fast[:, None], D, M @ D / w)
        return P[k] + D

    def spoiled(k, X, ids):
        """Would the squares beside these points come out clearly worse than they are now?"""
        Q = nets[k][1]
        near = np.isin(Q, list(ids)).any(1)
        near = np.isin(Q, np.unique(Q[near])).any(1)
        old, new = squareness(P[k], Q[near]), squareness(X, Q[near])
        if new.min() < min(old.min(), 0.3) - 0.05 or new.mean() < old.mean() - 0.12:
            return True
        if k not in ways:  # points face to face are worth a little lean, not rows that cross the panel. A tail lamp between three finished parts ended up in diamonds
            ways[k] = course.field(P[k], Q, nets[k][3])[0]
            straight[k] = course.off(P[k], Q, ways[k])
        turn = course.off(X, Q, ways[k])
        return turn.mean() > max(straight[k].mean() + 5, 11)

    def moves(n, a, b, p, q):
        """Who has to go where along one stretch: {net: {point: place}}, and how many pairs that makes"""
        (ka, ia, ua, fa, *la), (kb, ib, ub, fb, *lb), (a0, b0), (a1, b1) = a, b, p, q
        bank = isinstance(n, tuple)  # both sides of a slim part: each point goes to its own line, straight across from the other
        X = np.asarray(curves[n[0] if bank else n], float)
        s = stands(X, X[:1])[1]
        own_line = [np.asarray(curves[x[0]], float) if x else X for x in (la, lb)]
        at = lambda to, k: (lambda p: along(own_line[k], p) if bank else p)(np.array([np.interp(to, s, X[:, c]) for c in range(3)]))
        fixed = np.ones(b1 - b0 + 1, bool) if kb is None else fb[b0 : b1 + 1]
        got = pair_up(ua[a0 : a1 + 1], ub[b0 : b1 + 1], fa[a0 : a1 + 1] & ((kb is not None) | np.isin(np.arange(a1 - a0 + 1), (0, a1 - a0))), fixed)
        go = defaultdict(dict)
        for x, y, to in got:
            if x in (0, a1 - a0) and (fa[a0 + x] and (kb is None or fb[b0 + y])):  # a corner on both sides, or against a part that stands
                continue
            for k, v, side in ((ka, ia[a0 + x], 0), (kb, ib[b0 + y] if kb is not None else 0, 1)):
                if k is not None:
                    go[k][int(v)] = at(to, side), True
        for k, ids, side in ((ka, ia, 0), (kb, ib, 1)):  # what is left over goes halfway between its two neighbours
            for g, h in zip(got[:-1], got[1:]) if k is not None else ():
                for x in range(g[side] + 1, h[side]):
                    go[k][int(ids[(a0, b0)[side] + x])] = at(np.interp(x, (g[side], h[side]), (g[2], h[2])), side), False
        return go, len(got)

    def take(go):
        """Put the points there and let the net behind them settle. Taken back where that spoils it"""
        trial, held = {}, {}
        for k, where in go.items():
            Y = P[k].copy()
            for v, (p, _) in where.items():
                Y[v] = p
            held[k] = {v for v, (_, hold) in where.items() if hold}
            trial[k] = settle(k, carried(k, Y), still[k] | held[k], 40)
        if any(spoiled(k, Y, held[k] or {0}) for k, Y in trial.items()):
            return False
        for k, Y in trial.items():
            P[k] = Y
            still[k] |= held[k]
        return True

    every, taken = list(stretches(want)), set()
    for k in range(len(nets)):  # a part between finished ones first goes to all of them at once. One edge after the other would lean a narrow part over
        mine = [i for i, x in enumerate(every) if x[2][0] is None and x[1][0] == k]
        if len(mine) > 1:
            go = defaultdict(dict)
            for i in mine:
                for net_, where in moves(*every[i])[0].items():
                    go[net_].update(where)
            if go and take(go):
                taken |= set(mine)
    for i, (n, a, b, (a0, b0), (a1, b1)) in enumerate(every):
        bank, most = isinstance(n, tuple), max(a1 - a0, b1 - b0)
        go, count = moves(n, a, b, (a0, b0), (a1, b1))
        ok = bool(count) and (i in taken or take(go))
        if bank:
            continue
        whole += most - 1
        same += max(count - 2, 0) if ok else 0
        if most > 1 and (not ok or most + 1 > count):
            pairs.append(dict(line=n, steps=[int(a1 - a0), int(b1 - b0)], from_mm=round(float(a[2][a0])), to_mm=round(float(a[2][a1])), **(dict(left_over=int(most + 1 - count)) if ok else {})))
    out = []
    for k, (_, Q, own, lines, told) in enumerate(nets):
        X = P[k]
        if still[k]:
            X = settle(k, X, still[k], 30)
        out.append((X, Q, own, lines, told))
    return out, dict(points=int(whole), face_to_face=int(same), not_matched=pairs)
