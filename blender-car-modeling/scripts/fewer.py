"""Rows nobody asked for go, all the way round the car.

A panel gets a row more because a corner of it needs one. The parting line hands it on to the next panel, that one to the next, and in the end there are twice as many squares as the metal asks for,
and no single panel can let go of one without breaking the match with its neighbour. A modeller picks the whole loop, over doors and wings alike, and takes it out. So does this:
a row is followed across every gap to the row that stands opposite, and either all of it goes or none.

What it never does: bring two lines, or two corners, down on each other, end a row anywhere (no pole comes out of it that was not there), or leave squares that lean more than before."""

import json
import math
from collections import defaultdict
from copy import copy

import along
import numpy as np
import shell_net as net
import weave
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

EACH = 0.12  # what a square costs just for being there, in the measure of weave: 1 for half or twice the size it should have
ALONE = 12.0, 5.0  # what it costs if a row goes on one side of a gap only: in one metal, between two materials
REACH = 3  # squares to each side of a row that share its room when it is gone
STRAY = 2.0  # mm the round line through the points of the net may run beside the drawn one. What is more counts
LONG = 2.6  # no square becomes so many times longer than it is wide, unless it was already


class Part(weave.Net):
    """One half of one part of the car"""

    def opposite(self, a, b):
        """The point on the other side of a, straight on from b"""
        if len(self.touch[a]) != (3 if a in self.rim else 4):
            return None
        mine = self.by.get(weave.key(a, b), ())
        far = [w for w in self.touch[a] if w != b and not any(f in mine for f in self.by[weave.key(a, w)])]
        return far[0] if len(far) == 1 else None

    def room(self, a, b):
        """The widths of the rows beside this one that would share its room, itself included"""
        on = self.line.get(weave.key(a, b), set())
        out = [self.len(a, b)]
        for here, back in ((a, b), (b, a)):
            for _ in range(REACH):
                if self.names.get(here, set()) - on:
                    break
                w = self.opposite(here, back)
                if w is None:
                    break
                out.append(self.len(here, w))
                here, back = w, here
        return out

    def price(self, k, wide, want):
        return k * (math.log2(max(wide / k, 1e-6) / want) ** 2 + EACH)

    def rows(self):
        """Every row that could go: its rungs, the squares between them, what it would save"""
        for rungs, between, ring in self.strips():
            n = len(rungs)
            if n < 2 or not ring and len({v for r in rungs for v in r}) < 2 * n or ring and len({v for r in rungs for v in r}) < 2 * n:
                yield dict(rungs=rungs, between=between, ring=ring, win=None)
                continue
            if not all(self.may_go(*r) for r in rungs):
                yield dict(rungs=rungs, between=between, ring=ring, win=None)
                continue
            gain, high = np.zeros(n), np.zeros(n)
            for i, (a, b) in enumerate(rungs):
                w, want = self.room(a, b), (self.here(a) + self.here(b)) / 2
                if len(w) < 2:
                    gain[i] = -30.0
                    continue
                gain[i] = self.price(len(w), sum(w), want) - self.price(len(w) - 1, sum(w), want)
                high[i] = sum(w) / (len(w) - 1)
            nxt = [(i, (i + 1) % n) for i in range(n if ring else n - 1)]
            run = np.array([0.5 * (self.len(rungs[i][0], rungs[j][0]) + self.len(rungs[i][1], rungs[j][1])) for i, j in nxt])
            flat = [max(high[i], high[j]) / max(r, 1e-6) for (i, j), r in zip(nxt, run)]
            win = sum((gain[i] + gain[j]) / 2 * r / self.here(rungs[i][0]) for (i, j), r in zip(nxt, run))
            win -= sum(2.0 * max(0.0, x - LONG) for x in flat)
            a = sum(abs(len(self.touch[v]) - (3 if v in self.rim else 4)) for r in rungs for v in r)
            win += 0.15 * min(a, 6)
            yield dict(rungs=rungs, between=between, ring=ring, win=float(win))

    def may_go(self, a, b):
        """Can these two points become one?"""
        A, B, on = self.names.get(a, set()), self.names.get(b, set()), self.line.get(weave.key(a, b), set())
        if A and B and not (on and (A <= B or B <= A)):
            return False
        ka, kb, ra, rb = len(self.touch[a]), len(self.touch[b]), a in self.rim, b in self.rim
        if ra and rb:
            if len(self.by[weave.key(a, b)]) != 1:  # two edges of the part would touch
                return False
            return min(ka, kb) <= 3 and max(ka, kb) == 3 and ka + kb >= 5
        if ra or rb:
            k = kb if ra else ka
            return k == 4  # the edge keeps the count it has
        return 3 <= ka + kb - 4 <= 5

    def without(self, gone, rungs):
        """The net without these squares, each pair of points across them one. None if that is no net any more"""
        up = {}

        def top(v):
            while up.get(v, v) != v:
                v = up[v]
            return v

        for a, b in rungs:
            a, b = top(a), top(b)
            if a != b:
                up[b] = a
        groups = defaultdict(list)
        for v in {v for r in rungs for v in r}:
            groups[top(v)].append(v)
        to, place = {}, {}
        for vs in groups.values():
            rank = lambda v: (len(self.names.get(v, ())), len(self.touch[v]) == 2, v in self.rim)
            best = max(vs, key=rank)
            if any(not self.names.get(v, set()) <= self.names.get(best, set()) for v in vs):
                return None
            same = [v for v in vs if rank(v) == rank(best)]
            if len(same) > 1 and len(self.touch[best]) == 2:
                return None
            for v in vs:
                to[v] = best
            place[best] = np.mean([self.P[v] for v in same], 0)
        go = lambda v: to.get(v, v)
        Q, owner = [], []
        for f, q in enumerate(self.Q):
            if f in gone:
                continue
            q = tuple(go(v) for v in q)
            if len(set(q)) < 4:
                return None
            Q.append(q), owner.append(self.owner[f])
        if not Q or {weave.base(o) for o in self.owner} != {weave.base(o) for o in owner}:
            return None
        by = weave.edges_of(Q)
        if max(len(f) for f in by.values()) > 2:
            return None
        line = defaultdict(set)
        for (a, b), found in self.line.items():
            if go(a) != go(b):
                line[weave.key(go(a), go(b))] |= found
        new = Part.__new__(Part)
        new.__dict__.update(self.__dict__)
        new.P = [p for p in self.P]
        for v, p in place.items():
            new.P[v] = p
        new.Q, new.owner, new.line, new.wide_ = Q, owner, {e: n for e, n in line.items() if e in by}, dict(self.wide_)
        for v in place:
            new.wide_.pop(v, None)
        new.look()
        ways = {v: len(w) for v, w in new.touch.items() if v not in new.rim}
        if min(ways.values(), default=4) < 3:
            return None
        return new

    def table(self):
        """Points and squares without what is no longer used: points, quads, lines, and where each point went"""
        Q = np.array(self.Q, int)
        ids = np.unique(Q)
        to = np.full(len(self.P), -1)
        to[ids] = np.arange(len(ids))
        lines = defaultdict(set, {weave.key(int(to[a]), int(to[b])): set(n) for (a, b), n in self.line.items() if to[a] >= 0 and to[b] >= 0})
        return np.array(self.P)[ids], to[Q], lines, ids

    def calm(self, rounds):
        X, Q, lines, ids = self.table()
        middle = {int(v) for v in np.flatnonzero(np.abs(X[:, 1]) <= 1.0) if int(ids[v]) in self.rim}
        for i, y in zip(ids.tolist(), weave.relax(X, Q, lines, self.curves, middle, rounds, size=self.size, creases=self.creases)):
            self.P[i] = y
        self.spaced()

    def along(self, n):
        """mm along a line at each of its points"""
        mm = self.__dict__.setdefault("mm", {})
        if n not in mm:
            mm[n] = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.asarray(self.curves[n], float), axis=0), axis=1))]
        return mm[n]

    def drawn(self):
        """Every line of the plan with the points that stand on it, in order: name, points, mm along it"""
        on = defaultdict(set)
        for e, found in self.line.items():
            for n in found:
                if n in self.curves:
                    on[n].add(e)
        for n, edges in sorted(on.items()):
            ids = np.array(sorted({v for e in edges for v in e}))
            t = weave.stands(np.asarray(self.curves[n], float), np.array([self.P[v] for v in ids]))[0]
            o = np.argsort(t, kind="stable")
            ids, t = ids[o].tolist(), t[o]
            start = 0
            for i in range(1, len(ids) + 1):
                if i < len(ids) and weave.key(ids[i - 1], ids[i]) in edges:
                    continue
                if i - start > 1 and np.diff(t[start:i]).min() > 1e-3:
                    yield n, ids[start:i], t[start:i]
                start = i

    def beside_line(self, n, u):
        """mm between a line and the round curve through its places u, step by step"""
        X, s = np.asarray(self.curves[n], float), self.along(n)
        at = lambda u: np.stack([np.interp(u, s, c) for c in X.T], -1)
        w = np.linspace(u[:-1], u[1:], 7).T.ravel()
        Y = CubicSpline(u, at(u))(w) if len(u) > 2 else np.stack([np.interp(w, u, c) for c in at(u).T], -1)
        return np.linalg.norm(Y - at(w), axis=1).reshape(-1, 7).max(1)

    def strays(self):
        """mm by which the lines lose their shape where too few points stand on them: a round corner needs more of them than a straight sill"""
        return float(sum(np.clip(self.beside_line(n, u) - STRAY, 0, None).sum() for n, _, u in self.drawn()))

    def spaced(self, least=0.35):
        """No point of a line crowds the next one or a corner: each step is at least so much of an even one"""
        on = defaultdict(lambda: defaultdict(set))
        for (a, b), found in self.line.items():
            for n in found:
                if n in self.curves:
                    on[n][a].add(b), on[n][b].add(a)
        for n, beside in on.items():
            free = {v for v, w in beside.items() if len(w) == 2 and len(self.names[v]) == 1}
            X, done = np.asarray(self.curves[n], float), set()
            s = self.along(n)
            for v0 in sorted(set(beside) - free):
                for v in sorted(beside[v0]):
                    run = [v0, v]
                    while run[-1] in free:
                        run.append(next(w for w in beside[run[-1]] if w != run[-2]))
                    if len(run) < 3 or run[-1] in done and v0 in done and frozenset(run) in done:
                        continue
                    done.add(frozenset(run))
                    t = weave.stands(X, np.array([self.P[v] for v in run]))[0]
                    turn = 1 if t[-1] >= t[0] else -1
                    t = t * turn
                    m = least * (t[-1] - t[0]) / (len(run) - 1)
                    if m <= 0 or np.diff(t).min() >= m:
                        continue
                    k = np.arange(len(t))
                    u = np.maximum.accumulate(np.clip(t, t[0] + m * k, t[-1] - m * k[::-1]) - m * k) + m * k
                    u = np.minimum.accumulate((u + m * k[::-1])[::-1])[::-1] - m * k[::-1]
                    for v, x in zip(run[1:-1], (u * turn)[1:-1]):
                        self.P[v] = np.array([np.interp(x, s, c) for c in X.T])

    def judged(self):
        """How well it lies: how far the lines stray from their course, how much the squares lean, how far the rows turn from the edges"""
        X, Q, lines, _ = self.table()
        s = weave.squareness(X, Q)
        told = along.off(X, Q, along.field(X, Q, [e for e, n in lines.items() if any(not i.startswith(("F_", "C_")) for i in n)])[0])
        area = np.linalg.norm(np.cross(X[Q[:, 2]] - X[Q[:, 0]], X[Q[:, 3]] - X[Q[:, 1]]), axis=1)
        return dict(strays=self.strays(), folded=float(np.clip(0.3 - s, 0, None).sum()), askew=float((told * area).sum() / area.sum()), across=float(area[told > along.AGAINST].sum() / area.sum()))


def halved(P, quads, owner, on_line):
    """The right half of a net that has both"""
    P, Q = np.asarray(P, float), np.asarray(quads, int)
    mine = P[Q].mean(1)[:, 1] >= -1e-6
    ids = np.unique(Q[mine])
    to = np.full(len(P), -1)
    to[ids] = np.arange(len(ids))
    lines = {weave.key(int(to[a]), int(to[b])): set(n) for (a, b), n in on_line.items() if to[a] >= 0 and to[b] >= 0}
    return P[ids], to[Q[mine]], [str(o) for o, m in zip(owner, mine) if m], lines


def links(parts):
    """Which rung on the rim of a part stands opposite which one of another part: {(part, edge): [(part, edge)]}"""
    at, mid, long_ = [], [], []
    for k, W in enumerate(parts):
        for e, f in W.by.items():
            if len(f) == 1 and e in W.line and max(abs(W.P[v][1]) for v in e) > 1:
                at.append((k, e)), mid.append((W.P[e[0]] + W.P[e[1]]) / 2), long_.append(W.len(*e))
    out = defaultdict(list)
    if not at:
        return out
    tree, mid = cKDTree(np.array(mid)), np.array(mid)
    for i, near in enumerate(tree.query_ball_point(mid, [min(0.3 * x, 12.0) for x in long_])):
        near = [j for j in near if at[j][0] != at[i][0] and parts[at[i][0]].line[at[i][1]] & parts[at[j][0]].line[at[j][1]] and 0.6 < long_[i] / long_[j] < 1.7]
        for k in {at[j][0] for j in near}:
            j = min((j for j in near if at[j][0] == k), key=lambda j: np.linalg.norm(mid[i] - mid[j]))
            out[at[i]].append(at[j])
    return out


def loops(parts, kinds, table=None):
    """Whole rows, across every gap: [(win, [(part, row)])], the best first"""
    table = table or [list(W.rows()) for W in parts]
    where = {(k, weave.key(*r)): i for k, rows in enumerate(table) for i, x in enumerate(rows) for r in x["rungs"]}
    over = links(parts)
    seen, out = set(), []
    for k, rows in enumerate(table):
        for i, x in enumerate(rows):
            if (k, i) in seen or x["win"] is None:
                continue
            seen.add((k, i))
            group, todo, cost = [], [(k, i)], 0.0
            while todo:
                a, j = todo.pop()
                group.append((a, j))
                y = table[a][j]
                for r in () if y["ring"] else (y["rungs"][0], y["rungs"][-1]):
                    for b, e in over.get((a, weave.key(*r)), ()):
                        h = where.get((b, e))
                        if h is None:
                            continue
                        if table[b][h]["win"] is None:
                            cost += ALONE[kinds[a] != kinds[b]]
                        elif (b, h) not in seen:
                            seen.add((b, h)), todo.append((b, h))
            out.append((sum(table[a][j]["win"] for a, j in group) - cost, group))
    return sorted(out, key=lambda x: -x[0]), table


def taken(parts, kinds, still=(), least=0.5, most=600, tell=None):
    """Rows go one after the other, the one that saves most first, as long as one is worth it. still: parts that keep what they have. -> the parts, what went"""
    refused, told = set(), []
    name = lambda W, y: tuple(np.round(np.mean([W.P[v] for v in y["rungs"][len(y["rungs"]) // 2]], 0) / 12).astype(int).tolist())
    states = []
    offered = lambda k: [dict(x, win=None) if k in still else x for x in parts[k].rows()]
    table = [offered(k) for k in range(len(parts))]
    for W in parts:  # some of the lean comes from settling anew, not from the row that went
        same = copy(W)
        same.P = list(W.P)
        same.calm(10)
        a, b = W.judged(), same.judged()
        states.append({k: max(a[k], b[k]) for k in a})
    for _ in range(most):
        offers, table = loops(parts, kinds, table)
        done = False
        for win, group in offers:
            if win < least:
                break
            sign = frozenset((k, name(parts[k], table[k][i])) for k, i in group)
            if sign in refused:
                continue
            new = {}
            for k in {k for k, _ in group}:
                mine = [table[k][i] for a, i in group if a == k]
                W = parts[k].without({f for y in mine for f in y["between"]}, [r for y in mine for r in y["rungs"]])
                if W is None:
                    break
                W.calm(10)
                was, now = states[k], W.judged()  # always against the first one, or it would get a little worse with each row
                if now["folded"] > was["folded"] + 0.05 or now["askew"] > max(was["askew"] + 0.6, 4.0) or now["across"] > was["across"] + 0.01 or now["strays"] > was["strays"] + 1.0:
                    break
                new[k] = W
            if len(new) < len({k for k, _ in group}):
                refused.add(sign)
                continue
            size = sum(len(table[k][i]["between"]) for k, i in group)
            told.append(dict(win=round(win, 1), squares=size, at_mm=np.round(parts[group[0][0]].P[table[group[0][0]][group[0][1]]["rungs"][0][0]]).astype(int).tolist(), parts=len(new)))
            for k, W in new.items():
                parts[k] = W
                table[k] = offered(k)
            done = True
            if tell:
                tell(told[-1], sum(len(W.Q) for W in parts), len(refused))
            break
        if not done:
            break
    return parts, told


def opened(z):
    """A net as stay keeps it, with its words read"""
    said = json.loads(str(z["said"]))
    curves = {n: np.asarray(z["line"][z["of"] == i], float) for i, n in enumerate(said["names"])}
    return said, curves, {tuple(map(int, e)): set(x) for e, x in zip(z["edges"], said["on"])}


def faced(parts, middle_tol=1.0):
    """Both sides of a gap come to stand face to face again, whatever they are made of"""
    tables = [W.table() for W in parts]
    lies = defaultdict(set)
    for k, (_, _, lines, _) in enumerate(tables):
        for found in lines.values():
            for n in found:
                lies[n].add(k)
    shared = tuple(sorted(n for n, k in lies.items() if len(k) > 1))
    curves = {n: X for W in parts for n, X in W.curves.items()}
    if not shared:
        return parts, None
    nets, told = weave.match([(X, Q, list(W.owner), lines, {}) for W, (X, Q, lines, _) in zip(parts, tables)], curves, shared, middle_tol, size=max((W.size for W in parts), key=float))
    for W, (X, *_), (*_, ids) in zip(parts, nets, tables):
        for i, x in zip(ids.tolist(), X):
            W.P[i] = x
        W.spaced(0.25)
    return parts, told


def run(nets, sizes, folds, creases=None):
    """nets: what stay.pack made, one for each material. sizes: mm a square should have there, a number or a map. folds: lines that are creased
    -> the same nets with fewer rows, and what went. A net is asked once: it carries a mark afterwards"""
    parts, kinds, read = [], [], [opened(z) for z in nets]
    for k, (z, (said, curves, on)) in enumerate(zip(nets, read)):
        P, Q, owner, lines = halved(z["points"], z["quads"], said["owner"], on)
        lump = _lumps(Q, len(P))
        for c in np.unique(lump):
            fs = np.flatnonzero(lump == c)
            ids = np.unique(Q[fs])
            to = np.full(len(P), -1)
            to[ids] = np.arange(len(ids))
            mine = {(int(to[a]), int(to[b])): x for (a, b), x in lines.items() if to[a] >= 0 and to[b] >= 0}
            parts.append(Part(P[ids], to[Q[fs]], [owner[i] for i in fs], mine, sizes[k], curves, (), {n: r for n, r in (creases or {}).items() if n in curves}))
            kinds.append(k)
    was = [len(W.Q) for W in parts]
    slim = lambda k, W: {weave.base(o) for o in W.owner} <= set(read[k][0].get("slim", ()))  # it has been through this. Each time a little more, and in the end the doors are waves
    parts, told = taken(parts, kinds, {i for i, (W, k) in enumerate(zip(parts, kinds)) if slim(k, W)})
    marked = lambda z, said: dict(z, said=np.array(json.dumps(dict(said, slim=sorted({weave.base(o) for o in said["owner"]})))))
    if not told:
        return [marked(z, said) for z, (said, *_) in zip(nets, read)], []
    parts, _ = faced(parts)
    out = []
    for k, (z, (said, curves, _)) in enumerate(zip(nets, read)):
        mine = [W for W, i in zip(parts, kinds) if i == k]
        if sum(len(W.Q) for W in mine) == sum(n for n, i in zip(was, kinds) if i == k):
            out.append(marked(z, said))
            continue
        X, Q, owner, lines, n = [], [], [], defaultdict(set), 0
        for W in mine:
            x, q, on, _ = W.table()
            X.append(x), Q.append(q + n)
            owner += list(W.owner)
            for (a, b), found in on.items():
                lines[a + n, b + n] |= found
            n += len(x)
        P, Q, owner, _, other, _ = net.mirror(np.vstack(X), np.vstack(Q), owner, {}, 1.0, False)
        for (a, b), found in list(lines.items()):
            lines[weave.key(int(other[a]), int(other[b]))] |= found
        rim = {e for e, f in weave.edges_of(Q.tolist()).items() if len(f) == 1}
        sharp = [e for e, found in lines.items() if found & set(folds) and e not in rim]
        order = list(lines)
        said = dict(said, on=[sorted(lines[e]) for e in order], owner=[str(o) for o in owner], counts={})
        out.append(dict(marked(z, said), points=P, quads=Q, edges=np.array(order, int).reshape(-1, 2), sharp=np.array(sharp, int).reshape(-1, 2)))
    return out, told


def _lumps(Q, n):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    return connected_components(coo_matrix((np.ones(3 * len(Q)), (np.repeat(Q[:, 0], 3), Q[:, 1:].ravel())), (n, n)), False)[1][Q[:, 0]]
