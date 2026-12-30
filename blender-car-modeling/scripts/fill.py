"""Lines in, panels out. Whoever draws a car draws lines. Which cells they close, which four sides a cell has and what it is made of follows from them, so nobody writes panels by hand.

fill.json: {"plan": "fit1/live.json"}. The lines and nodes of the plan are taken, its old panels only lend their names and materials. If wanted
"open": [names of lines or patterns]: a cell with nothing but these around it is a hole and gets no metal,
"inside": {"Grille*": "mesh", "RoofRear SpoilLow": "gloss black"}: a cell with nothing but these lines around it is made of that,
"look": {"Roof": "gloss black"}: what a panel is made of, by its name in cells.jpg or a pattern of it,
"keep": false forgets the edges without a line that somebody has written, and finds all of them anew.
live.json, lines.json and cells.jpg come out. Cells that could not be closed are named with the line whose end hangs free."""

from collections import defaultdict
from fnmatch import fnmatchcase
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import edit
from kept import ask
from quality import check, flag, read, result, write

TIE = 3.5  # mm. Closer than this two ends are one place
SHORT = 7.0  # mm. A piece of line shorter than this is no side of anything
THIN = 6.0  # mm from the middle of a cell to its edge. Less holds no square
HELP = ("F_",)  # lines that shape nothing and only lead the squares


def even(X, step=4.0):
    s = edit.measure(X)
    u = np.linspace(0, s[-1], max(2, int(np.ceil(s[-1] / step)) + 1))
    return np.stack([np.interp(u, s, c) for c in X.T], 1), u


def place(X, s):
    m = edit.measure(X)
    return np.array([np.interp(s, m, c) for c in X.T])


def run_of(X, s):
    """place, for many at once"""
    m = edit.measure(X)
    return np.stack([np.interp(s, m, c) for c in X.T], 1)


def where(X, p):
    """-> distance along the line and gap, of the place nearest to p"""
    _, gap, i = edit.near(X, p)
    return float(np.interp(i, np.arange(len(X)), edit.measure(X))), gap


def where_all(X, P):
    """where, for many places at once"""
    P = np.asarray(P, float).reshape(-1, 3)
    a, d = X[:-1], X[1:] - X[:-1]
    v = P[:, None] - a
    u = np.clip(np.einsum("pij,ij->pi", v, d) / (np.einsum("ij,ij->i", d, d) + 1e-9), 0, 1)
    v -= u[..., None] * d
    g = np.einsum("pij,pij->pi", v, v)
    i = g.argmin(1)
    k = np.arange(len(P))
    m = edit.measure(X)
    return m[i] + u[k, i] * (m[i + 1] - m[i]), np.sqrt(g[k, i])


def apart(X, keep=(), least=0.4):
    """No two points of a line in one place. Its ends and the places others meet it at stay"""
    fixed = {0, len(X) - 1} | {int(np.linalg.norm(X - p, axis=1).argmin()) for p in keep}
    out = []
    for i, p in enumerate(X):
        if out and np.linalg.norm(p - X[out[-1]]) < least:
            if i not in fixed:
                continue
            if out[-1] not in fixed:
                out.pop()
        out.append(i)
    return X[out]


def crossings(C, tie=TIE):
    """Where two lines pass through each other: [(line, at mm, line, at mm)]"""
    names = [n for n in C if len(C[n]) > 1]
    box = {n: (C[n].min(0) - tie - 4, C[n].max(0) + tie + 4) for n in names}
    own, fine, tree, out = {n: C[n].tobytes() for n in names}, {}, {}, []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if (box[a][0] < box[b][1]).all() and (box[b][0] < box[a][1]).all():
                for n in (a, b):
                    if n not in fine:
                        fine[n] = even(C[n])
                if a not in tree:
                    tree[a] = cKDTree(fine[a][0])
                out += [(a, s, b, t) for s, t in ask(("crossed", own[a], own[b], tie), lambda: crossed(C[a], C[b], fine[a][0], tree[a], fine[b][0], tie))]
    return out


def crossed(X, Y, A, T, B, tie):
    """The same for one line and another. A, B: both in steps of 4 mm, T: a tree of A"""
    lo, hi = A.min(0) - tie - 4, A.max(0) + tie + 4
    k, out = ((B > lo) & (B < hi)).all(1), []
    if not k.any():
        return out
    d, j = T.query(B)
    d = np.where(k, d, np.inf)
    here = np.flatnonzero(d < tie + 4)
    for run in np.split(here, np.flatnonzero(np.diff(here) > 3) + 1) if len(here) else []:
        m = run[d[run].argmin()]
        u, v = A[min(j[m] + 1, len(A) - 1)] - A[max(j[m] - 1, 0)], B[min(m + 1, len(B) - 1)] - B[max(m - 1, 0)]
        cos = abs(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
        p, gap, _ = edit.near(X, B[m])
        for _ in range(6):  # down to the narrowest place between the two
            q, gap, _ = edit.near(Y, p)
            p, gap, _ = edit.near(X, q)
        off = [B[i] - edit.near(X, B[i])[0] for i in (max(run[0] - 1, 0), min(run[-1] + 1, len(B) - 1))]
        if gap < tie and (cos < 0.985 or len(run) * 4 < 40 or off[0] @ off[1] < 0):  # even two that run nearly alongside: whoever changes sides has crossed
            out.append((where(X, p)[0], where(Y, p)[0]))
    return out


class Graph:
    """The lines as a map: places where they meet, and the pieces between"""

    def __init__(self, C, nodes, centre=True, tie=TIE, bridges=(), told=None):
        self.told = [] if told is None else told  # places where the way the metal faces is known better than any rule could say
        C = {**C, **{f"~{k}": even(np.array(pair, float), 20.0)[0] for k, pair in enumerate(bridges)}}  # helpers that were found here are lines like the others, but have no name
        self.C, self.tie = C, tie
        stops = defaultdict(list)  # line -> places along it
        ends = [(n, e) for n in C for e in (0, -1)]
        for n, e in ends:
            stops[n].append(0.0 if e == 0 else edit.measure(C[n])[-1])
        tip = np.array([C[n][e] for n, e in ends])
        for m in C:
            s, gap = where_all(C[m], tip)
            stops[m] += [float(s[k]) for k in np.flatnonzero(gap < tie) if ends[k][0] != m]
        long = {n: edit.measure(X)[-1] for n, X in C.items()}
        tips = {(ends[i][0], ends[i][1]) for i in range(len(ends)) for j in np.flatnonzero(np.linalg.norm(tip - tip[i], axis=1) < tie) if ends[j][0] != ends[i][0]}
        # two lines that leave one corner side by side cross once more a few mm on, and an old place may lie there. The corner is one place all the same
        again = lambda n, s: any((n, e) in tips and 0.5 < x < 2 * SHORT < long[n] / 3 for e, x in ((0, s), (-1, long[n] - s)))
        for a, s, b, t in crossings(C, tie):
            if not (again(a, s) and again(b, t)):
                stops[a].append(s), stops[b].append(t)
        old = np.array([np.asarray(p, float) for p in nodes.values()]).reshape(-1, 3)
        for m in C:
            s, gap = where_all(C[m], old)
            stops[m] += [float(x) for x in s[gap < tie] if not again(m, x)]
        P = np.vstack([run_of(C[n], np.array(sorted(stops[n]))) for n in stops])
        group = list(range(len(P)))

        def top(i):
            while group[i] != i:
                group[i] = group[group[i]]
                i = group[i]
            return i

        for i, j in cKDTree(P).query_pairs(1.6 * tie):
            group[top(i)] = top(j)
        near, i = defaultdict(set), 0
        for n in stops:  # two lines that both run from the one place to the other, a finger apart: one corner
            row = sorted(stops[n])
            for k, (s, t) in enumerate(zip(row[:-1], row[1:])):
                if t - s < 3 * tie and top(i + k) != top(i + k + 1):
                    near[frozenset((top(i + k), top(i + k + 1)))].add(n)
            i += len(row)
        for two, who in near.items():
            if len(who) > 1:
                a, b = two
                group[top(a)] = top(b)
        named = {k: np.asarray(p, float) for k, p in nodes.items()}
        self.at, of, count = {}, {}, 0
        taken = set()
        for g in sorted({top(i) for i in range(len(P))}):
            mine = [i for i in range(len(P)) if top(i) == g]
            m = P[mine].mean(0)
            close = sorted((np.linalg.norm(p - m), k) for k, p in named.items() if k not in taken and np.linalg.norm(p - m) < 1.6 * tie)
            if close:
                name = close[0][1]
                taken.add(name)
                m = named[name]
            else:
                count += 1
                while f"n{count}" in named:
                    count += 1
                name = f"n{count}"
            if abs(m[1]) < 3.0 or np.abs(P[mine, 1]).min() < 0.01:  # what one of them has in the middle of the car is in the middle
                m = m * [1, 0, 1]
            self.at[name] = m
            of.update({i: name for i in mine})
        self.edges = []  # (line or "", place, place, points)
        self.raw = []  # what the pieces were cut from
        self.stops = {}  # line -> [(mm along it, place)]
        i = 0
        seen = {}
        for n in stops:
            row = [(s, of[i + k]) for k, s in enumerate(sorted(stops[n]))]
            i += len(row)
            self.stops[n] = row
            for (s, a), (t, b) in zip(row[:-1], row[1:]):
                if a == b or t - s < 0.5:
                    continue
                u = np.unique(np.r_[s, [x for x in edit.measure(C[n]) if s < x < t], t])
                X = run_of(C[n], u)
                twin = seen.get(frozenset((a, b)), [])
                if any(max(edit.near(Y, x)[1] for x in X[:: max(1, len(X) // 12)]) < 2.5 * tie for Y in twin):
                    continue  # the same way drawn twice
                seen.setdefault(frozenset((a, b)), []).append(X)
                self.edges.append(("" if n[0] == "~" else n, a, b, X)), self.raw.append(n)
        if centre:
            self.close_the_middle()

    def through(self, fade=90.0):
        """The lines, led exactly through the places they share. They miss them by a mm or two at most"""
        from scipy.interpolate import PchipInterpolator

        out = {}
        for n, X in self.C.items():
            if n[0] == "~":
                continue
            s, rows = edit.measure(X), {}
            for t, k in self.stops[n]:
                rows.setdefault(k, []).append(t)
            t = np.array([np.mean(v) for v in rows.values()])
            d = np.array([self.at[k] - place(X, x) for k, x in zip(rows, t)])
            if len(X) < 3 or np.abs(d).max() < 1e-4:
                out[n] = apart(X, [self.at[k] for k in rows])
                continue
            k = np.argsort(t)
            t, d = t[k], d[k]
            still = [x for a, b in zip(np.r_[-1e9, t], np.r_[t, 1e9]) for x in ((a + fade, b - fade) if b - a > 3 * fade else ()) if 0 < x < s[-1]]
            t, d = np.r_[t, still], np.vstack([d, np.zeros((len(still), 3))])
            k = np.argsort(t)
            t, first = np.unique(np.round(t[k], 2), return_index=True)
            d = d[k][first]
            u = np.unique(np.r_[s, np.clip(t, 0, s[-1])])  # each shared place is a point of the line
            Y = run_of(X, u)
            out[n] = apart(Y + (PchipInterpolator(t, d)(np.clip(u, t[0], t[-1])) if len(t) > 1 else d[:1]), [self.at[k] for k in rows])
        return out

    def close_the_middle(self):
        """Half a car ends on its middle. What lies there between two lines is an edge as well"""
        on = [k for k, p in self.at.items() if abs(p[1]) < 1.0]
        if len(on) < 2:
            return
        P = np.array([self.at[k] for k in on])
        m = np.array([(P[:, 0].min() + P[:, 0].max()) / 2, 0, P[:, 2].min() + 0.25 * np.ptp(P[:, 2])])
        order = np.argsort(np.arctan2(P[:, 2] - m[2], P[:, 0] - m[0]) * -1 % (2 * np.pi) - 0)
        turn = np.arctan2(P[:, 2] - m[2], P[:, 0] - m[0])  # from the tail (0) over the roof to the nose (pi), what lies under the middle belongs to the end it is on
        turn = np.where(turn < -np.pi / 2, turn + 2 * np.pi, turn)
        order = np.argsort(turn)
        rank = {on[i]: r for r, i in enumerate(order)}
        # a middle line of the draft that runs past places where new lines end now is out of date: the way goes through them
        stale = {k for k, (n, a, b, _) in enumerate(self.edges) if n.startswith("C_") and a in rank and b in rank and abs(rank[a] - rank[b]) > 1}
        self.edges, self.raw = ([x for k, x in enumerate(row) if k not in stale] for row in (self.edges, self.raw))
        have = {frozenset((a, b)) for _, a, b, _ in self.edges}
        # Between two places where lines of the car end there is one middle line, not three pieces of old ones
        real = {x for n, a, b, _ in self.edges if n[:2] != "C_" and n for x in (a, b) if x in rank}
        order = [on[i] for i in order]
        ends = [i for i, k in enumerate(order) if k in real]
        for i, j in list(zip(ends[:-1], ends[1:]))[::-1]:
            if j - i < 2:
                continue
            way = []
            for a, b in zip(order[i:j], order[i + 1 : j + 1]):
                k = next((k for k, (_, u, v, _) in enumerate(self.edges) if {u, v} == {a, b}), None)
                X = np.array([self.at[a], self.at[b]]) if k is None else self.edges[k][3] if self.edges[k][1] == a else self.edges[k][3][::-1]
                if k is not None:
                    self.edges.pop(k), self.raw.pop(k)
                way.append(X)
            X = even(np.vstack(way)[np.r_[True, np.linalg.norm(np.diff(np.vstack(way), axis=0), axis=1) > 0.5]], 15.0)[0]
            if len(X) > 6:  # the pieces were drawn for another car and meet in corners
                from scipy.ndimage import gaussian_filter1d

                line = np.linspace(X[0], X[-1], len(X))
                X = line + gaussian_filter1d(np.vstack([(X - line)[0] * 0 - (X - line)[::-1], X - line, -(X - line)[::-1]]), 5, axis=0)[len(X) : 2 * len(X)]
            X = X * [1.0, 0.0, 1.0]
            X[0], X[-1] = self.at[order[i]], self.at[order[j]]
            name = next(f"C_mid{k}" for k in range(1, 999) if f"C_mid{k}" not in self.C)
            self.C[name], self.stops[name] = X, [(0.0, order[i]), (edit.measure(X)[-1], order[j])]
            self.edges.append((name, order[i], order[j], X)), self.raw.append(name)
            have.add(frozenset((order[i], order[j])))
            del order[i + 1 : j]
        for a, b in zip(order[:-1], order[1:]):
            if frozenset((a, b)) not in have:
                name = next(f"C_mid{k}" for k in range(1, 999) if f"C_mid{k}" not in self.C)  # a line of its own, or a corner on it would be free to leave the middle of the car
                X = even(np.array([self.at[a], self.at[b]]), 20.0)[0] * [1.0, 0.0, 1.0]
                self.C[name], self.stops[name] = X, [(0.0, a), (edit.measure(X)[-1], b)]
                self.edges.append((name, a, b, X)), self.raw.append(name)

    # ------------------------------------------------------------------------------------------------------------------------------ cells
    def loose(self):
        """Ends that hang in the metal"""
        count = defaultdict(list)
        for k, (_, a, b, _) in enumerate(self.edges):
            count[a].append(k), count[b].append(k)
        return [(self.edges[k[0]][0], n) for n, k in count.items() if len(k) == 1]

    def cells(self, ways):
        """Every ring of edges that has metal in it and none that crosses it -> [[(edge, forward)]], and the rings that go around something"""
        half = []  # (edge, forward) from a place, and the way it leaves
        leave = defaultdict(list)
        for k, (_, a, b, X) in enumerate(self.edges):
            long = edit.measure(X)[-1]
            r = min(14.0, 0.45 * long)
            leave[a].append((k, True, place(X, r) - X[0]))
            leave[b].append((k, False, place(X, long - r) - X[-1]))
        after, unit = {}, {n: np.array([d / (np.linalg.norm(d) + 1e-9) for *_, d in rows]) for n, rows in leave.items()}
        for n, D in unit.items():  # two that leave nearly side by side are told apart farther out
            tight = (np.triu(D @ D.T, 1) > 0.88).any()
            for i, (k, w, _) in enumerate(leave[n] if tight else ()):
                X = self.edges[k][3] if w else self.edges[k][3][::-1]
                d = place(X, min(50.0, 0.7 * edit.measure(X)[-1])) - X[0]
                D[i] = d / (np.linalg.norm(d) + 1e-9)
        ways = self.facing(ways, unit)
        for p, w in self.told:  # see righted
            n = min(ways, key=lambda k: np.linalg.norm(self.at[k] - p))
            if np.linalg.norm(self.at[n] - p) < TIE:
                ways[n] = w
        self.unit, self.ways = unit, ways
        for n, rows in leave.items():
            D, up = unit[n], ways[n]
            e = D[0] - (D[0] @ up) * up
            if np.linalg.norm(e) < 0.2:
                e = np.cross(up, [0.0, 0, 1] if abs(up[2]) < 0.9 else [1.0, 0, 0])
            e /= np.linalg.norm(e)
            f = np.cross(up, e)
            a = np.arctan2(D @ f, D @ e)
            order = np.argsort(a)
            for i, j in zip(order, np.roll(order, 1)):  # whoever comes in on i goes out on the next one to the right
                after[rows[i][0], not rows[i][1]] = rows[j][0], rows[j][1]
        half = [(k, w) for k in range(len(self.edges)) for w in (True, False)]
        done, rings = set(), []
        for h in half:
            if h in done:
                continue
            ring = []
            while h not in done:
                done.add(h)
                ring.append(h)
                h = after[h]
            rings.append(ring)
        inner, outer = [], []
        for ring in rings:
            X = self.outline(ring)
            area = np.cross(X, np.roll(X, -1, 0)).sum(0) / 2
            up = np.mean([ways[self.start(h)] for h in ring], 0)
            (inner if area @ up > 0 else outer).append(ring)
        return inner, outer

    def twice(self, ways):
        """How much line has one and the same cell on both sides, mm, and how many cells there are"""
        inner, _ = self.cells(ways)
        both = {h[0] for ring in inner for h in ring if (h[0], not h[1]) in ring and not self.edges[h[0]][0].startswith(HELP)}
        return sum(edit.measure(self.edges[k][3])[-1] for k in both), -len(inner), both

    def righted(self, ways, rounds=6):
        """At a corner that points out into the air, like the end of a spoiler, five edges leave in all directions and no rule about them says surely which way the metal faces.
        One wrong guess and the edges are walked in the wrong order: cells flow into each other. There every other order is tried, and the one that leaves the fewest lines with one cell on both sides stays"""
        for _ in range(rounds):
            bad, _few, both = self.twice(ways)
            if bad < 3 * SHORT:
                return
            unit, now, best = self.unit, dict(self.ways), None
            for n in sorted({x for k in both for x in self.edges[k][1:3]}):
                D = unit[n]
                if len(D) < 3:
                    continue

                def order(up):
                    e = D[0] - (D[0] @ up) * up
                    if np.linalg.norm(e) < 0.2:
                        return None
                    e = e / np.linalg.norm(e)
                    a = np.argsort(np.arctan2(D @ np.cross(up, e), D @ e)).tolist()
                    i = a.index(0)
                    return tuple(a[i:] + a[:i])

                seen = {order(now[n])}
                around = [(np.array(v, float) - 1) / np.linalg.norm(np.array(v) - 1) for v in np.ndindex(3, 3, 3) if v != (1, 1, 1)]
                for v in sorted(around, key=lambda v: -float(v @ now[n])):
                    o = order(v)
                    if v @ ways[n] < -0.35 or o is None or o in seen:
                        continue
                    seen.add(o)
                    self.told.append((self.at[n], v))
                    got = self.twice(ways)[:2]
                    self.told.pop()
                    if got[0] < bad - SHORT and (best is None or got < best[0]):
                        best = got, self.at[n], v
            if best is None:
                return
            self.told.append(best[1:])

    def facing(self, ways, unit):
        """Which way the metal faces at every place. The lines around say it roughly. At a lip or in a recess the edges that meet there know better, and which side of them is outside is handed on along the lines"""
        out, unsure = {}, {}
        for n, D in unit.items():
            up, w = ways[n], None
            if len(D) > 2:
                val, vec = np.linalg.eigh(D.T @ D)
                if val[1] > 6 * val[0] + 0.02:  # they lie in one plane
                    w = vec[:, 0]
                elif np.linalg.norm(D.sum(0)) > 0.45:  # they meet like the edges of a box
                    w = -D.sum(0) / np.linalg.norm(D.sum(0))
            if w is None:
                out[n] = up
            elif abs(w @ up) > 0.4:
                out[n] = w * np.sign(w @ up)
            else:
                unsure[n] = w
        for _ in range(len(unsure)):
            votes = defaultdict(float)
            for _, a, b, X in self.edges:
                for u, v, Y in ((a, b, X), (b, a, X[::-1])):
                    if u in out and v in unsure:
                        n, T = out[u], np.diff(Y, axis=0)
                        for t in T / (np.linalg.norm(T, axis=1)[:, None] + 1e-9):  # carried along the line without turning about it
                            n = n - (n @ t) * t
                            n /= np.linalg.norm(n) + 1e-9
                        votes[v] += float(n @ unsure[v])
            if not votes:
                break
            v = max(votes, key=lambda k: abs(votes[k]))
            out[v] = unsure.pop(v) * (np.sign(votes[v]) or 1.0)
        return {**ways, **{n: w for n, w in unsure.items()}, **out}

    def start(self, h):
        return self.edges[h[0]][1 if h[1] else 2]

    def points(self, h):
        X = self.edges[h[0]][3]
        return X if h[1] else X[::-1]

    def outline(self, ring):
        return np.vstack([self.points(h)[:-1] for h in ring])

    def text(self, h):
        n, a, b, _ = self.edges[h[0]]
        a, b = (a, b) if h[1] else (b, a)
        return f"{n}: {a} > {b}" if n else f"{a} > {b}"


def flat_on(X, up=None):
    """A plane to look at a ring from"""
    m = X.mean(0)
    n = np.cross(X - m, np.roll(X, -1, 0) - m).sum(0) if up is None else up
    n = n / (np.linalg.norm(n) + 1e-9)
    e = np.cross([0.0, 0, 1] if abs(n[2]) < 0.9 else [1.0, 0, 0], n)
    e /= np.linalg.norm(e)
    f = np.cross(n, e)
    return lambda P: np.stack([(P - m) @ e, (P - m) @ f, (P - m) @ n], -1)


def inside(poly, p):
    x, y = p
    a, b = poly, np.roll(poly, -1, 0)
    k = (a[:, 1] > y) != (b[:, 1] > y)
    return bool((x < a[k, 0] + (y - a[k, 1]) * (b[k, 0] - a[k, 0]) / (b[k, 1] - a[k, 1])).sum() % 2)


def all_inside(poly, P):
    """inside, for many places at once"""
    P = np.asarray(P, float).reshape(-1, 2)
    out = np.zeros(len(P), bool)
    may = np.flatnonzero(((P >= poly.min(0)) & (P <= poly.max(0))).all(1))
    if len(may):
        a, b = poly, np.roll(poly, -1, 0)
        x, y = P[may].T[:, :, None]
        k = (a[:, 1] > y) != (b[:, 1] > y)
        rise = b[:, 1] - a[:, 1]
        cut = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / np.where(rise == 0, 1, rise)
        out[may] = (k & (x < cut)).sum(1) % 2 == 1
    return out


def turns(G, ring):
    """The angle of the metal at every place of a ring: 90 at a corner of a square, 180 where a line just runs on, 270 at an inner corner"""
    X = G.outline(ring)
    m = X.mean(0)
    n = np.cross(X - m, np.roll(X, -1, 0) - m).sum(0)
    n /= np.linalg.norm(n) + 1e-9
    out = []
    for before, h in zip(ring[-1:] + ring[:-1], ring):
        A, B = G.points(before), G.points(h)
        la, lb = edit.measure(A)[-1], edit.measure(B)[-1]
        u, v = A[-1] - place(A, la - min(14.0, 0.45 * la)), place(B, min(14.0, 0.45 * lb)) - B[0]
        # the metal bends as a whole, so the ring is looked at along its own way there
        turn = np.degrees(np.arctan2(np.cross(u, v) @ n, (u - (u @ n) * n) @ (v - (v @ n) * n)))
        out.append(180.0 - turn)
    return np.array(out)


def bridged(G, ways, most=4):
    """A lamp in the middle of a bumper is an island. Edges that no photo shows lead from its corners to the lines around, so that the metal can run around it"""
    inner, outer = G.cells(ways)
    if len(outer) < 2:
        return []
    outer = sorted(outer, key=lambda r: -sum(edit.measure(G.points(h))[-1] for h in r))[1:]
    out = []
    for hole in outer:
        H = G.outline(hole)
        if len(hole) < 2 and len(H) < 6:
            continue
        best = None
        for ring in inner:
            if {G.edges[h[0]][0] for h in ring} & {G.edges[h[0]][0] for h in hole} and {h[0] for h in ring} & {h[0] for h in hole}:
                continue
            X = G.outline(ring)
            to = flat_on(X)
            x, h = to(X), to(H)
            size = np.ptp(x[:, :2], axis=0).max()
            if inside(x[:, :2], h[:, :2].mean(0)) and np.abs(h[:, 2]).max() < 0.35 * size + 60 and (best is None or size < best[0]):
                best = size, ring, x[:, :2], to
        if best is None:
            continue
        _, ring, x, to = best
        c = to(H)[:, :2].mean(0)
        bend = np.abs(turns(G, hole) - 180)
        rows = sorted(range(len(hole)), key=lambda i: -bend[i])
        picks = []
        for i in rows:
            p = to(G.at[G.start(hole[i])][None])[0, :2]
            a = np.arctan2(*(p - c)[::-1])
            if all(abs((a - b + np.pi) % (2 * np.pi) - np.pi) > 0.7 for _, _, b in picks) and len(picks) < most:
                picks.append((G.start(hole[i]), p, a))
        corner = {G.start(h): abs(t - 180) for h, t in zip(ring, turns(G, ring))}
        spots = [(k, to(G.at[k][None])[0, :2], corner[k]) for k in corner]
        fine = []
        for h in ring:
            X, _ = even(G.points(h), 6.0)
            fine += [(q, to(q[None])[0, :2]) for q in X[1:-1]]
        used, lines = set(), []
        for name, p, _ in sorted(picks, key=lambda r: r[2]):
            way = (p - c) / (np.linalg.norm(p - c) + 1e-9)
            cand = []
            for k, q, bent in spots:
                d = np.linalg.norm(q - p)
                cand.append((d * (2.2 - 1.2 * float((q - p) @ way) / (d + 1e-9)) - min(bent, 90) * 0.4, k, G.at[k], q))
            for P3, q in fine:
                d = np.linalg.norm(q - p)
                cand.append((d * (2.2 - 1.2 * float((q - p) @ way) / (d + 1e-9)) + 12, None, P3, q))
            for _, k, P3, q in sorted(cand, key=lambda r: r[0])[:60]:
                if k in used:
                    continue
                if any(_cut(p, q, a, b) for a, b in lines) or any(_cut(p, q, a, b) for a, b in zip(x, np.roll(x, -1, 0)) if min(np.linalg.norm(a - q), np.linalg.norm(b - q)) > 8):
                    continue
                y = to(H)[:, :2]
                if any(_cut(p, q, a, b) for a, b in zip(y, np.roll(y, -1, 0)) if min(np.linalg.norm(a - p), np.linalg.norm(b - p)) > 8):
                    continue
                out.append((G.at[name], P3)), lines.append((p, q))
                if k:
                    used.add(k)
                break
    return out


def necks(G, ways, new, narrow=45.0, least=195.0):
    """Where a strip a finger wide opens into a wide face, at an inner corner, a modeller puts a cut from that corner straight across. Without it the rows of the strip run on slantwise into the face, and the strip is crumpled. new: lines that were not there or not so before. A point that sticks into the face from its rim, like the end of a ledge, cuts it off from twice as far: no net goes around a point. What a plan had is left as somebody had it -> [(place, place, the ring it cuts)]"""
    out = []
    for ring in G.cells(ways)[0]:
        X = G.outline(ring)
        if len(ring) < 4 or heart(X)[1] < 12 or not {G.edges[h[0]][0] for h in ring} & new:
            continue
        ends = np.r_[0, np.cumsum([edit.measure(G.points(h))[-1] for h in ring])]
        best = None
        for i, (h, deg) in enumerate(zip(ring, turns(G, ring))):
            if not least < deg < 330:
                continue
            p = G.at[G.start(h)]
            for j, other in enumerate(ring):
                if j == i or j == (i - 1) % len(ring):
                    continue
                Y, s = even(G.points(other), 4.0)
                d = np.linalg.norm(Y - p, axis=1)
                k = int(d.argmin())
                way = abs(ends[j] + s[k] - ends[i])
                way = min(way, ends[-1] - way)
                if d[k] < narrow * (2 if deg > 270 else 1) and way > 4 * d[k] and (best is None or d[k] < best[0]):
                    corner = min((G.at[G.start(o)] for o in ring), key=lambda q: np.linalg.norm(q - Y[k]))
                    best = d[k], p, corner if np.linalg.norm(corner - Y[k]) < 0.5 * d[k] else Y[k]
        if best and best[0] > SHORT and heart(X)[1] > 0.9 * best[0]:
            out.append((*best[1:], ring))
    return out


def uncut(G, ways, more):
    """The cells before a strip was cut off them: [(sides, whether it will be cut, lines around it, outline)], places"""
    at, out = dict(G.at), []
    for ring in G.cells(ways)[0]:
        sides = sides_of(G, ring) or split_short(G, ring, at)
        out.append((sides, any({h[0] for h in ring} == {h[0] for h in x} for *_, x in more), lines_of(sides), G.outline(ring)))
    return out, at


def of_one(cells, at, C, name, from_, whole, lent, old):
    """What only such a cut parts is one piece of one material, so it keeps what the uncut cell was lent. The largest piece keeps its name too"""
    named, came = lent
    for w, (_, will, on, X) in enumerate(whole[0]):
        if not will:
            continue
        to = flat_on(X)
        ring, mine = to(X)[:, :2], []
        for i, sides in enumerate(cells):
            if lines_of(sides) - {""} <= on:
                Y = outline_of(sides, C, at)
                if inside(ring, to(heart(Y)[0][None])[0, :2]):
                    mine.append((np.linalg.norm(np.cross(Y - Y.mean(0), np.roll(Y, -1, 0) - Y.mean(0)).sum(0)), i))
        if len(mine) < 2:
            continue
        mine = [i for _, i in sorted(mine, reverse=True)]
        for i in mine:
            name.pop(i)
            if came.get(w) is None:
                from_.pop(i, None)
            else:
                from_[i] = came[w]
        k = 0
        for i in mine:
            t = named[w]
            while t in name.values() or k and t in old:
                k += 1
                t = f"{named[w]}_{k}"
            name[i] = t


def _cut(a, b, c, d):
    """Do two straight pieces cross, not counting their ends?"""
    side = lambda p, q, r: (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return side(a, b, c) * side(a, b, d) < -1e-6 and side(c, d, a) * side(c, d, b) < -1e-6


def grown(C, ends, ways, G, most=900.0, metal=None):
    """A crease that ends in the metal is led on to the next line, by a helper that shapes nothing"""
    out, P = [], {n: even(X, 5.0)[0] for n, X in C.items()}
    room = lambda end: min((np.linalg.norm(G.at[k] - G.at[end[1]]) for k in G.at if k != end[1]), default=0)
    for line, node in sorted(ends, key=room):
        if not line or line.startswith(HELP):
            continue
        X = C[line]
        e = 0 if np.linalg.norm(X[0] - G.at[node]) < np.linalg.norm(X[-1] - G.at[node]) else -1
        if np.linalg.norm(X[e] - G.at[node]) > 2 * TIE:
            continue
        Y = X if e == -1 else X[::-1]
        s = edit.measure(Y)
        way = Y[-1] - place(Y, max(0, s[-1] - 60))
        way /= np.linalg.norm(way) + 1e-9
        up = ways[node]
        best = None
        for m, Q in P.items():
            v = Q - Y[-1]
            d = np.linalg.norm(v, axis=1)
            if m == line:
                d = np.where(d < 80, np.inf, d)
            along = v @ way
            aside = np.abs(v @ np.cross(up, way))
            flat = np.where(d < 120, np.maximum(np.linalg.norm(v - np.outer(v @ up, up), axis=1), 0.45 * d), d)  # close by the metal may turn down before the next line, as a bonnet does at its lip
            k = np.flatnonzero((d < most) & (d > 6) & (along > np.where(d < 120, 0.60 * flat, 0.80 * d)) & (aside < 0.35 * d + 4))
            if len(k):
                i = k[(d[k] + 1.5 * aside[k]).argmin()]
                if metal is not None and d[i] > 90 and metal.query(Y[-1] + np.linspace(0.15, 0.85, 8)[:, None] * v[i])[0].max() > 45 + 0.12 * d[i]:
                    continue  # not across a wheel opening
                if best is None or d[i] + 1.5 * aside[i] < best[0]:
                    best = d[i] + 1.5 * aside[i], Q[i]
        if best is not None:
            free = [G.at[k] for _, k in ends if k != node and np.linalg.norm(G.at[k] - best[1]) < min(40.0, 0.5 * best[0])]
            goal = min(free, key=lambda p: np.linalg.norm(p - best[1])) if free else best[1]  # two loose ends close by look for each other
            out.append((Y[-1], goal))
            P[f"~{line}{e}"] = even(np.array([Y[-1], goal]), 5.0)[0][1:]  # two of them never cross: the later one ends on the earlier
    return out


def sides_of(G, ring):
    """Four sides for a ring. Its sharpest corners part them"""
    a = turns(G, ring)
    X = [edit.measure(G.points(h))[-1] for h in ring]
    n = len(ring)
    if n < 4:
        return None
    # the four corners that are nearest to a square one. What bends less is found by the net itself
    score = np.abs(np.clip(a, 40, 200) - 90) + np.where(a > 200, 120, 0)
    order = np.argsort(score, kind="stable")
    pick = sorted(order[:4])
    if n > 4:  # no side without length: two corners a finger apart are one
        whole = sum(X)
        for _ in range(4):
            spans = [sum(X[(i + j) % n] for j in range((k - i) % n or n)) for i, k in zip(pick, pick[1:] + pick[:1])]
            t = int(np.argmin(spans))
            if spans[t] > 0.03 * whole:
                break
            left = [i for i in order if i not in pick]
            if not left:
                break
            worse = max((pick[t], pick[(t + 1) % 4]), key=lambda i: score[i])
            pick = sorted([i for i in pick if i != worse] + [left[0]])
            score[worse] = 1e3
            order = np.argsort(score, kind="stable")
    out = []
    for i, k in zip(pick, pick[1:] + pick[:1]):
        side = [G.text(ring[(i + j) % n]) for j in range((k - i) % n or n)]
        out.append(side[0] if len(side) == 1 else side)
    return out


def joints_of(panels, nodes):
    """The edges without a line in a plan that was written by hand"""
    out = {}
    for x in (x for sides in panels.values() for s in sides for x in (s if isinstance(s, list) else [s])):
        n, _, ab = x.rpartition(":")
        stops = [k.strip() for k in ab.split(">")]
        if not n and all(k in nodes for k in stops):
            for a, b in zip(stops[:-1], stops[1:]):
                out[frozenset((a, b))] = np.asarray(nodes[a], float), np.asarray(nodes[b], float)
    return list(out.values())


def runs_through(a, b, fine, up, deep=70.0):
    """Does a line cross the way from a to b, seen square on to the metal?"""
    long = np.linalg.norm(b - a)
    e = (b - a) / (long + 1e-9)
    f = np.cross(up, e)
    f /= np.linalg.norm(f) + 1e-9
    n = np.cross(e, f)
    for X in fine.values():
        q = X - a
        near = (np.abs(q @ n) < deep) & (np.abs(q @ f) < 40) & (q @ e > -10) & (q @ e < long + 10)
        if near.sum() < 2:
            continue
        v, u = q @ f, q @ e
        for i in np.flatnonzero(near[:-1] & near[1:] & (v[:-1] * v[1:] < 0)):
            t = u[i] - v[i] * (u[i + 1] - u[i]) / (v[i + 1] - v[i])
            if min(6.0, 0.1 * long) < t < long - min(6.0, 0.1 * long):
                return True
    return False


def split_short(G, ring, nodes):
    """A cell with two or three places gets one more on its longest edges, for a panel is written with four sides"""
    ring = list(ring)
    long = [edit.measure(G.points(h))[-1] for h in ring]
    more = {}
    while len(ring) + len(more) < 4:
        k = max(range(len(ring)), key=lambda i: long[i] / (more.get(i, 0) + 1))
        more[k] = more.get(k, 0) + 1
    texts, corner = [], []
    for i, h in enumerate(ring):
        X = G.points(h)
        n, a, b, _ = G.edges[h[0]]
        a, b = (a, b) if h[1] else (b, a)
        stops = [a]
        for j in range(more.get(i, 0)):
            p = place(X, long[i] * (j + 1) / (more[i] + 1))
            name = next((k for k, q in nodes.items() if np.linalg.norm(q - p) < 1.0), None)
            if name is None:
                m = 1
                while f"m{m}" in nodes:
                    m += 1
                name = f"m{m}"
                nodes[name] = p
            stops.append(name)
        stops.append(b)
        for u, v in zip(stops[:-1], stops[1:]):
            texts.append(f"{n}: {u} > {v}" if n else f"{u} > {v}")
    return texts


def outline_of(sides, C, nodes):
    from casing import between

    out = []
    for x in (x for s in sides for x in (s if isinstance(s, list) else [s])):
        n, _, ab = x.rpartition(":")
        stops = [np.asarray(nodes[k.strip()], float) for k in ab.split(">")]
        for a, b in zip(stops[:-1], stops[1:]):
            out.append(between(C[n.strip()], a, b)[:-1] if n.strip() in C else np.linspace(a, b, max(3, int(np.linalg.norm(b - a) / 8)))[:-1])
    return np.vstack(out)


def _holds(X, p):
    to = flat_on(X)
    return inside(to(X)[:, :2], to(np.asarray(p, float)[None])[0, :2])


def lines_of(sides):
    return {x.rpartition(":")[0].strip() for s in sides for x in (s if isinstance(s, list) else [s])} - {""}


def heart(X):
    """A place well inside a ring, in its own plane and back in space"""
    import cv2

    to = flat_on(X)
    q = to(X)
    lo, hi = q[:, :2].min(0), q[:, :2].max(0)
    k = 220 / max(hi - lo)
    im = np.zeros((int((hi - lo)[1] * k) + 5, int((hi - lo)[0] * k) + 5), np.uint8)
    cv2.fillPoly(im, [np.round((q[:, :2] - lo) * k + 2).astype(np.int32)], 1)
    d = cv2.distanceTransform(np.pad(im, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(d.argmax(), d.shape)
    p = (np.array([x, y]) - 2) / k + lo
    w = 1 / (np.linalg.norm(q[:, :2] - p, axis=1) ** 2 + 1)
    return (X * w[:, None]).sum(0) / w.sum(), float(d.max() / k), to, q


def lend(cells, old, C, old_C, old_nodes, nodes):
    """Names of the old panels for the cells that lie on them. The one that covers most of a cell keeps the name, further pieces get a letter"""
    rows = []
    known, flat = {}, {}
    for p, sides in old.items():
        try:
            X = outline_of(sides, old_C, old_nodes)
        except KeyError:
            continue
        known[p] = X, flat_on(X), lines_of(sides)
        y = known[p][1](X)[:, :2]
        flat[p] = y, np.ptp(y, axis=0).max()
    for i, sides in enumerate(cells):
        X = outline_of(sides, C, nodes)
        c, deep, to, q = heart(X)
        import cv2

        grid = np.stack(np.meshgrid(*[np.linspace(a, b, 9) for a, b in zip(q[:, :2].min(0), q[:, :2].max(0))]), -1).reshape(-1, 2)
        grid = grid[all_inside(q[:, :2], grid)]
        grid = grid if len(grid) else [to(c[None])[0, :2]]
        m, n = X.mean(0), np.cross(X - X.mean(0), np.roll(X, -1, 0) - X.mean(0)).sum(0)
        n /= np.linalg.norm(n) + 1e-9
        e = np.cross([0.0, 0, 1] if abs(n[2]) < 0.9 else [1.0, 0, 0], n)
        e /= np.linalg.norm(e)
        P = m + np.outer(np.array(grid)[:, 0], e) + np.outer(np.array(grid)[:, 1], np.cross(n, e))
        for p, (Y, view, on) in known.items():
            z = view(P)
            hit = np.mean(all_inside(flat[p][0], z[:, :2]) & (np.abs(z[:, 2]) < 0.25 * flat[p][1] + 40))
            if hit > 0.3:
                area = np.linalg.norm(np.cross(Y - Y.mean(0), np.roll(Y, -1, 0) - Y.mean(0)).sum(0)) / 2
                mine = np.linalg.norm(np.cross(X - X.mean(0), np.roll(X, -1, 0) - X.mean(0)).sum(0)) / 2
                shared = len(lines_of(sides) & on) / max(1, len(lines_of(sides) | on))
                rows.append((hit + 0.5 * shared + 0.3 * min(mine, area) / max(mine, area, 1), hit, i, p))
    name, used = {}, defaultdict(int)
    from_ = {}
    for score, hit, i, p in sorted(rows, reverse=True):
        if i in name:
            continue
        used[p] += 1
        from_[i] = p
        name[i] = p if used[p] == 1 else None
    letters = defaultdict(int)
    for i in range(len(cells)):
        if name.get(i) is None:
            p = from_.get(i, "Cell")
            letters[p] += 1
            t = f"{p}_{letters[p]}"
            while t in old or t in name.values():
                letters[p] += 1
                t = f"{p}_{letters[p]}"
            name[i] = t
    return name, from_


def material(look, name):
    return next((r for r in look if fnmatchcase(name, r[0])), None)


def grazes(a, b, fine, new=(), least=14.0, out=70.0):
    """A helper that leaves its corner side by side with a drawn line makes a needle no square fits into. And where a new line made a fourth way out of a corner nobody needs a fifth"""
    way = (b - a) / (np.linalg.norm(b - a) + 1e-9)
    if np.linalg.norm(b - a) < 3.5 * out:  # a short one, as at the foot of a wheel arch, still has its squares
        return False
    arms, late = 0, False
    for n, X in fine.items():
        _, gap, at = edit.near(X, a)
        if gap > TIE:
            continue
        arms += 1 + (min(np.linalg.norm(X[e] - a) for e in (0, -1)) > 2 * TIE)
        late |= n in new
        if arms > 3 and late:
            return True
        for k in (np.arange(int(at), -1, -1), np.arange(int(at), len(X))):
            far = np.linalg.norm(X[k] - a, axis=1)
            if len(far) and far.max() > out:
                d = X[k[np.argmax(far > out)]] - a
                if way @ d / np.linalg.norm(d) > np.cos(np.radians(least)):
                    return True
    return False


def panels_of(C, nodes, old=None, old_C=None, old_nodes=None, open_=(), body=None, frames=(), keep=True):
    """-> panels, nodes, what each cell lies on, faults"""
    import fit

    C = {n: np.asarray(X, float) for n, X in C.items()}
    nodes = {k: np.asarray(p, float) for k, p in nodes.items() if not isinstance(p, str)}
    faults, helpers = [], []
    P = np.vstack([even(X, 12.0)[0] for X in C.values()] if body is None else [body])
    P = np.vstack([P, P * [1, -1, 1]])
    known, told = {}, []

    def ways(G):
        new = [k for k in G.at if k not in known or np.linalg.norm(known[k][0] - G.at[k]) > 1]
        if new:
            for k, w in zip(new, fit.skin_ways(P, np.array([G.at[k] for k in new]))):
                known[k] = G.at[k], w
        return {k: known[k][1] for k in G.at}

    if old and keep:
        fine = {n: even(X, 6.0)[0] for n, X in C.items()}
        new = set(C) - set(old_C or C)
        for a, b in joints_of(old, old_nodes):  # edges somebody has written between two places stay, as long as no line runs through them
            if min(edit.near(X, a)[1] for X in C.values()) < TIE and min(edit.near(X, b)[1] for X in C.values()) < TIE and not (abs(a[1]) < 1 and abs(b[1]) < 1):
                if not runs_through(a, b, fine, fit.skin_ways(P, ((a + b) / 2)[None])[0]) and not grazes(a, b, fine, new) and not grazes(b, a, fine, new) and not any(np.linalg.norm(a - c) + np.linalg.norm(b - d) < 4 for c, d in helpers):
                    helpers.append((a, b))
    theirs = len(helpers)
    G = Graph(C, nodes, bridges=helpers, told=told)
    for _ in range(3):  # a helper that was led on may itself be what the next one ends on
        more = grown(C, G.loose(), ways(G), G, metal=cKDTree(P) if body is not None else None)
        if not more:
            break
        helpers += more
        G = Graph(C, nodes, bridges=helpers, told=told)
    G.righted(ways(G))
    for _ in range(3):
        more = bridged(G, ways(G))
        if not more:
            break
        helpers += more
        G = Graph(C, nodes, bridges=helpers, told=told)
    whole = None
    moved = {n for n, X in C.items() if n not in (old_C or C) or max(edit.near(np.asarray(old_C[n], float), q)[1] for q in X[:: max(1, len(X) // 12)]) > 8} if old_C else set()
    for _ in range(3):
        more = necks(G, ways(G), moved)
        if not more:
            break
        if whole is None:
            whole = uncut(G, ways(G), more)
        helpers += [m[:2] for m in more]
        G = Graph(C, nodes, bridges=helpers, told=told)
    for _ in range(6):  # a cell too narrow for one square is no cell. The helper beside it was one too many
        slim = set()
        for ring in G.cells(ways(G))[0]:
            if heart(G.outline(ring))[1] < THIN:
                mine = sorted((h[0] for h in ring if G.raw[h[0]][:1] == "~"), key=lambda k: -edit.measure(G.edges[k][3])[-1])
                slim |= {int(G.raw[k][1:]) for k in mine[:1]}
        if not slim:
            break
        theirs -= sum(k < theirs for k in slim)
        helpers = [h for k, h in enumerate(helpers) if k not in slim]
        G = Graph(C, nodes, bridges=helpers, told=told)
    faults += [dict(line=n, at_mm=np.round(G.at[k]).astype(int).tolist()) for n, k in G.loose()]
    inner, _ = G.cells(ways(G))
    at = dict(G.at)
    cells = []
    for ring in inner:
        # an edge that is walked both ways hangs in the cell and is no side of it
        back = {h[0] for h in ring if (h[0], not h[1]) in ring}
        for n in sorted({G.edges[k][0] for k in back} - {""}):
            if not n.startswith(HELP):  # a line parts two cells. This one has the same on both sides
                k = max((k for k in back if G.edges[k][0] == n), key=lambda k: edit.measure(G.edges[k][3])[-1])
                X = G.edges[k][3]
                if edit.measure(X)[-1] > 3 * SHORT:
                    near = sorted((min(edit.near(Y, p)[1] for p in X[:: max(1, len(X) // 20)]), m) for m, Y in C.items() if m != n and not any(min(edit.near(Y, X[e])[1] for e in (0, -1)) < tie for tie in (2 * TIE,)))[:1]
                    faults.append(dict(line=n, at_mm=np.round(place(X, edit.measure(X)[-1] / 2)).astype(int).tolist(), parts=near[0][1] if near else None))
        ring = [h for h in ring if h[0] not in back]
        names = [G.edges[h[0]][0] for h in ring]
        if any(set(names) - {""} == f for f in frames):  # a frame of one width fills this one by itself
            continue
        if len(ring) < 2 or open_ and all(n and any(fnmatchcase(n, k) for k in open_) for n in names):
            continue
        cells.append(sides_of(G, ring) or split_short(G, ring, at))
    kept = {}
    if old:
        name, from_ = lend(cells, old, C, old_C, old_nodes, at)
        if whole:
            of_one(cells, at, C, name, from_, whole, lend([w[0] for w in whole[0]], old, C, old_C, old_nodes, whole[1]), old)
    else:
        name, from_ = {i: f"Cell_{i + 1}" for i in range(len(cells))}, {}
    for i, sides in enumerate(cells):
        kept[name[i]] = sides
    return kept, at, {name[i]: from_.get(i) for i in range(len(cells))}, faults, helpers[theirs:], G.through()


KEYED = ("proud", "seats", "guides", "anatomy", "rows")  # what a plan says per panel
LISTED = ("strips", "flush")


def renamed(plan, panels, from_):
    """What the plan says about a panel holds for every cell that lies on it"""
    out = dict(plan, panels=panels)
    look = [list(r) for r in plan.get("look") or []]
    for n in panels:
        p = from_.get(n)
        if p and p != n:
            old, new = material(look, p), material(look, n)
            if old and old[1:] != (new or [None])[1:]:
                look.insert(0, [n, *old[1:]])
            for key in KEYED:
                if isinstance(plan.get(key), dict):
                    hit = next((v for k, v in plan[key].items() if fnmatchcase(p, k)), None)
                    if hit is not None and not any(fnmatchcase(n, k) for k in out[key]):
                        out[key] = {**out[key], n: hit}
            for key in LISTED:
                if isinstance(plan.get(key), list) and any(fnmatchcase(p, k) for k in plan[key]) and not any(fnmatchcase(n, k) for k in out[key]):
                    out[key] = [*out[key], n]
    out["look"] = look
    return out


def picture(C, nodes, panels, helpers, file):
    """The cells from the side, from in front and from behind, each in a colour of its own. Red: helpers that were added"""
    import cv2

    rng, views = np.random.default_rng(3), []
    colour = {p: tuple(int(v) for v in rng.integers(140, 250, 3)) for p in panels}
    X = {p: outline_of(s, C, nodes) for p, s in panels.items()}
    ends = [min(q[:, 0].min() for q in X.values()), max(q[:, 0].max() for q in X.values())]
    third = (ends[1] - ends[0]) * 0.2
    for ax, keep, W in ((0, lambda m: abs(m[1]) > 250, 1500), (1, lambda m: m[0] < ends[0] + third, 750), (1, lambda m: m[0] > ends[1] - third, 750)):
        P = np.vstack([q for q in C.values()])[:, [ax, 2]] * [1, -1]
        lo, hi = P.min(0), P.max(0)
        k = (W - 40) / (hi[0] - lo[0])
        im = np.full((int((hi[1] - lo[1]) * k) + 40, W, 3), 255, np.uint8)
        px = lambda q: ((np.asarray(q)[:, [ax, 2]] * [1, -1] - lo) * k + 20).round().astype(int)
        for p, q in X.items():
            if keep(q.mean(0)):
                cv2.fillPoly(im, [px(q)], colour[p])
        for n, q in C.items():
            if keep(q.mean(0)):
                cv2.polylines(im, [px(q)], False, (60, 30, 0), 1 if n.startswith(HELP) else 2, cv2.LINE_AA)
        for a, b in helpers:
            if keep((a + b) / 2):
                cv2.polylines(im, [px([a, b])], False, (0, 0, 230), 2, cv2.LINE_AA)
        for p, q in X.items():
            if keep(q.mean(0)):
                u = px(heart(q)[0][None])[0]
                cv2.putText(im, p, (int(u[0]) - 4 * len(p), int(u[1]) + 4), 0, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        views.append(im)
    h = max(v.shape[0] for v in views[1:])
    row = np.hstack([np.pad(v, ((0, h - v.shape[0]), (0, 0), (0, 0)), constant_values=255) for v in views[1:]])
    cv2.imwrite(str(file), np.vstack([views[0], row]))


def filled(plan, C, nodes, old_C=None, body=None, open_=(), inside_=None, look=None, keep=True):
    """The plan with panels found anew from its lines -> plan, lines, issues, helpers"""
    issues = []
    old = {k: v for k, v in (plan.get("panels") or {}).items()}
    known = {k: p for k, p in (plan.get("nodes") or {}).items() if not isinstance(p, str)}
    let_in = {p: s for p, s in old.items() if any(fnmatchcase(p, k) for k in plan.get("inset") or {})}  # a fuel door is let into the finished side, see inset in live
    apart = {n for s in let_in.values() for n in lines_of(s)}
    panels, at, from_, faults, helpers, tidy = panels_of({n: X for n, X in C.items() if n not in apart}, nodes, {p: s for p, s in old.items() if p not in let_in}, old_C or C, {**known, **nodes}, open_, body=body, keep=keep, frames=[lines_of(f["around"]) for f in (plan.get("frames") or {}).values()])
    for f in faults:
        if "parts" in f:
            flag(issues, "LINE_PARTS_NOTHING", f["line"], f"The same cell lies on both sides of this line. A line beside it does not end where it should, or passes under it without touching{': look at ' + f['parts'] if f['parts'] else ''}. Draw the two again where they come together", "REVIEW", at_mm=f["at_mm"])
            continue
        flag(issues, "END_HANGS", f["line"], "This line ends in the metal and no other line could be found to lead it to. Let it end on one, or give it a helper", "REVIEW", at_mm=f["at_mm"])
    out = renamed(plan, panels, from_)
    if let_in:
        out["panels"] = {**panels, **let_in}
        into = {}
        for p in let_in:
            m, home = outline_of(let_in[p], C, known).mean(0), next(v for k, v in plan["inset"].items() if fnmatchcase(p, k))
            near = [n for n in panels if (from_.get(n) or n) == home] or list(panels)
            into[p] = min(near, key=lambda n: (not _holds(outline_of(panels[n], C, at), m), np.linalg.norm(outline_of(panels[n], C, at).mean(0) - m)))
        out["inset"] = into
        at = {**{k: np.asarray(v, float) for k, v in known.items()}, **at}
    text = json.dumps([out["panels"], plan.get("frames") or {}])
    C = {n: X for n, X in {**C, **tidy}.items() if n[:2] != "C_" or f'"{n}:' in text}  # middle lines of the draft that nothing uses any more
    for n, sides in panels.items():
        around = lines_of(sides)
        for k, m in (inside_ or {}).items():
            if around and all(x.startswith("C_") or any(fnmatchcase(x, one) for one in k.split()) for x in around):
                out["look"].insert(0, [n, m])
    for n, m in reversed(list((look or {}).items())):  # said by name goes before everything else
        if not any(fnmatchcase(p, n) for p in out["panels"]):
            flag(issues, "NO_SUCH_PANEL", n, "look names a panel that is not there. cells.jpg has the names. They change with the lines, so inside is safer: it goes by the lines around a cell", "REVIEW")
            continue
        out["look"] = [[n, m], *(r for r in out["look"] if r[0] != n)]
    out["nodes"] = {k: np.round(p, 3).tolist() for k, p in at.items() if any(f"{a}{k}{b}" in text for a in (" ", '"') for b in (" ", '"'))}
    return out, C, issues, helpers


def run(src, dst):
    src, dst = Path(src), Path(dst)
    spec = read(src)
    check({"plan"} <= set(spec) <= {"plan", "open", "inside", "look", "keep"}, "fill.json holds plan, and if wanted open, inside, look and keep")
    home = (src.parent / spec["plan"]).resolve(strict=True)
    plan = read(home)
    C = {n: np.array(X, float) for n, X in read(home.parent / plan["lines"]).items() if len(X) > 1}
    nodes = {k: p for k, p in plan.get("nodes", {}).items() if not isinstance(p, str)}
    out, C, issues, helpers = filled(plan, C, nodes, open_=spec.get("open", ()), inside_=spec.get("inside"), look=spec.get("look"), keep=spec.get("keep", True))
    dst.mkdir(parents=True, exist_ok=True)
    away = lambda f: os.path.relpath((home.parent / f).resolve(), dst.resolve()).replace(os.sep, "/")
    out["lines"] = "lines.json"
    write(dst / "lines.json", {n: X.round(3).tolist() for n, X in C.items()})
    for k in ("cameras", "details"):
        if isinstance(out.get(k), str):
            out[k] = away(out[k])
    for k in ("metal", "certain"):
        if isinstance((out.get("surface") or {}).get(k), str):
            out["surface"] = {**out["surface"], k: away(out["surface"][k])}
    write(dst / "live.json", out)
    picture(C, {k: np.array(p) for k, p in out["nodes"].items()}, out["panels"], helpers, dst / "cells.jpg")
    before, now = set(plan.get("panels") or {}), set(out["panels"])
    brief = dict(lines=len(C), panels=len(now), helpers=len(helpers), new=sorted(now - before), gone=sorted(before - now), look_at="cells.jpg", next="car.py live live.json body")
    rep = dict(status=result(issues), scope="Cells between the lines. Nothing was drawn or moved", brief=brief, issues=issues)
    write(dst / "report.json", rep)
    return rep
