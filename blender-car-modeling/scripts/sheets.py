"""Big sheets first, edges second, as car bodies are really surfaced.

Panels with no crease between them are one sheet, and a sheet is a stiff, simple function with few numbers, so it cannot get lumps.
Every sheet runs through the lines at its rim, neighbours meet in those lines, and where a line is a crease the edge is simply
where two calm sheets cross. All sheets and all lines are solved together in one go."""

from collections import Counter, defaultdict
from fnmatch import fnmatchcase
import numpy as np
from scipy.spatial import cKDTree
from form import Belt, Flat, Form, half_ids
from sheen import AIDS

TWIN = np.array([1, -1, 1])


def helper(n):
    return n.startswith(("F_", "C_"))


def groups(quads, owner, on, folds, P, said=None):
    """panel -> sheet. Panels grow together over helper lines and shut lines, never so that both sides of a crease end up in one sheet"""
    panels = sorted(set(owner))
    at = {n: i for i, n in enumerate(panels)}
    faces = defaultdict(list)
    for f, q in enumerate(quads.tolist()):
        for i in range(4):
            faces[tuple(sorted((q[i], q[(i + 1) % 4])))].append(f)
    line = {}
    for n, seq in on.items():
        n = n.rstrip("~")
        for a, b in zip(seq[:-1], seq[1:]):
            line.setdefault(tuple(sorted((int(a), int(b)))), set()).add(n)
    touch, crease, turn = defaultdict(float), set(), defaultdict(list)
    N = np.cross(P[quads[:, 2]] - P[quads[:, 0]], P[quads[:, 3]] - P[quads[:, 1]])
    N /= np.linalg.norm(N, axis=1)[:, None] + 1e-9
    way = {p: N[owner == p].mean(0) for p in panels}
    for e, two in faces.items():
        if len(two) != 2:
            continue
        a, b = owner[two[0]], owner[two[1]]
        if a == b:
            continue
        names = line.get(e, set())
        k = tuple(sorted((a, b)))
        if any(fnmatchcase(n, p) for n in names for p in folds):
            crease.add(k)
        else:
            touch[k] += float(np.linalg.norm(P[e[0]] - P[e[1]]))
            turn[k].append(float(N[two[0]] @ N[two[1]]))
    for k, t in turn.items():  # the metal turns away there, named as a crease or not
        if np.median(t) < np.cos(np.radians(22)):
            crease.add(k)
    root = {p: p for p in panels}
    said = said or {}
    for g, pats in said.items():
        mine = [p for p in panels if any(fnmatchcase(p, k) for k in pats)]
        for p in mine:
            root[p] = mine[0]
    fixed = {p for pats in said.values() for p in panels if any(fnmatchcase(p, k) for k in pats)}
    for (a, b), _ in sorted(touch.items(), key=lambda x: -x[1]):
        if a in fixed or b in fixed:
            continue
        ra, rb = root[a], root[b]
        if ra == rb:
            continue
        A, B = [p for p in panels if root[p] == ra], [p for p in panels if root[p] == rb]
        if any(tuple(sorted((x, y))) in crease for x in A for y in B):
            continue
        if min(float(way[x] @ way[y] / (np.linalg.norm(way[x]) * np.linalg.norm(way[y]) + 1e-9)) for x in A for y in B) < np.cos(np.radians(50)):
            continue  # nose and side are two sheets that lean on each other, not one
        for p in B:
            root[p] = ra
    return {p: root[p] for p in panels}


def aside(W, x):
    """Squared mm that a point left its place in the photos. Sliding along its own line or deeper into the picture shows in none and does not count"""
    w, U = np.linalg.eigh(W)
    U = U[:, w > 1 / 1.6**2]
    return float(np.sum((U.T @ x) ** 2))


def span_wide(f):
    return f.t[0][-1] - f.t[0][0] > 1200


class Rest:
    """What is left between a sheet and the lines around it, spread over it as calmly as possible (thin plate)"""

    def __init__(self, at, by, fade):
        from scipy.interpolate import RBFInterpolator

        self.near, self.fade = cKDTree(at), fade / 100
        self.f = RBFInterpolator(at, by, kernel="thin_plate_spline", smoothing=3.0, neighbors=None if len(at) < 500 else 120)  # softer, and the filler bends up to 30 degrees per 100 mm: ripples

    def __call__(self, uv):
        far = np.clip(self.near.query(uv)[0] / self.fade, 0, 1)
        return np.clip(self.f(uv), -16, 16) * (1 - far * far * (3 - 2 * far))


class Sheets:
    """All sheets of one part of the car"""

    def __init__(self, P, quads, owner, on, W, folds, middle, given=(), spec=None):
        self.P0, self.quads, self.on, self.W, self.middle, self.given = P, quads, on, W, middle, set(given)
        self.fixed, self.ease = set(), {}
        spec = spec or {}
        self.spec = spec
        who = np.array([str(o).split("~")[0].split(".")[0] for o in owner])
        half = np.array([P[q, 1].mean() > 0 for q in quads])
        told = {g: (v if isinstance(v, dict) else dict(panels=v)) for g, v in (spec.get("sheets") or {}).items()}
        root = self.root = groups(quads, who, on, folds, P, {g: v["panels"] for g, v in told.items()})
        own = {}
        for g, v in told.items():
            for p, r in root.items():
                if any(fnmatchcase(p, k) for k in v["panels"]):
                    own[r] = v
        self.belongs = np.array([root[w] for w in who], object)
        self.of, self.made, self.log, self.lit, self.plan, self.more = {}, {}, {}, {}, {}, {}
        self.tried, self.settled = {}, set()
        ring = Belt(P[half_ids(P)]) if np.ptp(P[:, 0]) > 2500 else None
        long_, high = spec.get("step_mm", (700.0, 350.0))
        for g in sorted(set(self.belongs)):
            face = half & (self.belongs == g)
            if not face.any():
                continue
            ids = np.unique(quads[face])
            X = P[ids]
            span = np.ptp(X, axis=0)
            N = np.cross(P[quads[face][:, 2]] - P[quads[face][:, 0]], P[quads[face][:, 3]] - P[quads[face][:, 1]])
            N /= np.linalg.norm(N, axis=1)[:, None] + 1e-9
            m = N.mean(0)
            bent = np.linalg.norm(m) < 0.86 or span[0] > 1500  # it runs around a corner of the car
            level = abs(m[2]) > 0.75
            say = own.get(g, {})
            over = say.get("over")
            size = 0.5 * np.linalg.norm(np.cross(P[quads[face][:, 2]] - P[quads[face][:, 0]], P[quads[face][:, 3]] - P[quads[face][:, 1]]), axis=1).sum() / 1e6
            self.lit[g] = float(say.get("light", np.clip(size / 0.35, 0.05, 1.0)))  # a small sheet mirrors its neighbours, a large one the sky
            chart = ring if over == "belt" and ring is not None else Flat((0, 1, 2)) if over == "top" else Flat((0, 2, 1)) if over == "side" else Flat(P=X) if over == "flat" else Flat((0, 1, 2)) if level and X[:, 1].min() < 1 else ring if bent and ring is not None and not level else Flat(P=X)
            uv, _ = chart(X)
            cen, _ = chart(P[quads[face]].mean(1))
            turning = None
            if chart is ring and ring is not None and len(cen) > 8:
                way = N * np.sign((N * (P[quads[face]].mean(1) - [P[:, 0].mean(), 0, P[:, 2].mean()])).sum())
                turning = (cen[:, 0], np.degrees(np.arctan2(way[:, 0], np.maximum(way[:, 1], 0))))
            step = tuple(say.get("step_mm", (long_, high)))
            self.plan[g] = (chart, np.vstack([uv, cen]), step, turning)
            self.made[g] = Form(chart, np.vstack([uv, cen]), [], step, turning)
            for v in ids:
                self.of.setdefault(int(v), []).append(g)
        self.real = defaultdict(set)
        for n, seq in on.items():
            if n.endswith("~"):
                continue
            for v in seq:
                self.real[int(v)].add(n)
        # In the picture a line lies where it was drawn. How deep it lies is a guess of varying worth: a line inside one sheet, or cut into it,
        # says nothing about depth that the sheet does not know better, and the border of a sheet says little
        N = np.cross(P[quads[:, 2]] - P[quads[:, 0]], P[quads[:, 3]] - P[quads[:, 1]])
        way = np.zeros_like(P)
        for i in range(4):
            np.add.at(way, quads[:, i], N)
        way /= np.linalg.norm(way, axis=1)[:, None] + 1e-9
        own_faces = defaultdict(set)
        for f, q in enumerate(quads.tolist()):
            for i in range(4):
                own_faces[tuple(sorted((q[i], q[(i + 1) % 4])))].add(f)
        self.beside = {e: sorted({self.belongs[f] for f in two if P[quads[f], 1].mean() > 0}) for e, two in own_faces.items()}
        edge_of = {v for e, two in own_faces.items() if len(two) == 1 for v in e}
        self.W = dict(W)
        for v in W:
            if v in self.given or v not in self.of:
                continue
            k = 0.3 if len(self.of[v]) == 1 and v not in edge_of else 1.0
            if k < 1:
                S = np.eye(3) + (k - 1) * np.outer(way[v], way[v])
                self.W[v] = S @ W[v] @ S
        self.crossed = defaultdict(set)  # creases that pass through a point. A shut line that crosses one has a corner there, and must be allowed it
        for n, seq in on.items():
            n = n.rstrip("~")
            if any(fnmatchcase(n, k) for k in folds):
                for v in seq:
                    self.crossed[int(v)].add(n)
        # how much of a crease each line point carries: 1 a full edge, 0 the sheets run through
        self.edge = {}
        for n, seq in on.items():
            if n.endswith("~"):
                continue
            fold = next((v for k, v in folds.items() if fnmatchcase(n, k)), None)
            seq = [int(v) for v in seq]
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[seq], axis=0), axis=1))]
            t = np.zeros(len(seq))
            if fold is not None:
                t[:] = 1
                fade = np.atleast_1d(fold.get("fade_mm", 0) if isinstance(fold, dict) else 0).astype(float)
                fade = fade if len(fade) == 2 else np.repeat(fade, 2)
                for f, d in zip(fade, (s, s[-1] - s)):
                    if f > 0:
                        k = np.clip(d / f, 0, 1)
                        t = t * k * k * (3 - 2 * k)
            for v, x in zip(seq, t):
                self.edge[v] = max(self.edge.get(v, 0.0), float(x))
        N = np.cross(P[quads[:, 2]] - P[quads[:, 0]], P[quads[:, 3]] - P[quads[:, 1]])
        N /= np.linalg.norm(N, axis=1)[:, None] + 1e-9
        at = defaultdict(dict)
        for f, q in enumerate(quads):
            for v in q:
                at[int(v)].setdefault(self.belongs[f], []).append(N[f])
        for v, gs in at.items():
            if len(gs) > 1:
                M = [np.mean(x, 0) for x in gs.values()]
                M = [x / (np.linalg.norm(x) + 1e-9) for x in M]
                worst = min(float(a @ b) for i, a in enumerate(M) for b in M[i + 1 :])
                if worst < np.cos(np.radians(30)):
                    self.edge[v] = 1.0

    def over(self, P, quads, owner, on, folds, middle, host=None, gaps=()):
        """The same sheets under another net. The sheets say how the metal lies, a net only says how it is divided"""
        new = object.__new__(Sheets)
        new.__dict__.update(P0=P, quads=quads, on=on, W={}, middle=middle, given=set(), spec=self.spec, root=self.root, made=self.made, log=self.log, lit=self.lit, plan=self.plan, more={}, d={}, blend={}, ease=self.ease, fixed=set(), tried={}, settled=set(), edge={})
        who = [str(o).split("~")[0].split(".")[0] for o in owner]
        new.belongs = np.array([self.root[(host or {}).get(w, w)] for w in who], object)
        new.of, new.real, new.crossed, two = {}, defaultdict(set), defaultdict(set), defaultdict(set)
        for f, q in enumerate(quads.tolist()):
            if P[q, 1].mean() > 0:
                for i in range(4):
                    two[tuple(sorted((q[i], q[(i + 1) % 4])))].add(new.belongs[f])
                    if new.belongs[f] not in new.of.setdefault(q[i], []):
                        new.of[q[i]].append(new.belongs[f])
        new.beside = {e: sorted(g) for e, g in two.items()}
        for n, seq in on.items():
            for v in seq:
                if not n.endswith("~"):
                    new.real[int(v)].add(n)
                if any(fnmatchcase(n.rstrip("~"), k) for k in folds):
                    new.crossed[int(v)].add(n.rstrip("~"))
        # A line inside one sheet lies on it, and so does a gap with the same sheet on both sides. At any other edge the line has the say
        rim = {v for e, k in Counter(tuple(sorted((int(q[i]), int(q[(i + 1) % 4])))) for q in quads for i in range(4)).items() if k == 1 for v in e}
        new.inside = {v for v in new.real if v not in rim}
        for n, seq in on.items():
            if not n.endswith("~") and any(fnmatchcase(n, k) for k in gaps):
                seq = [int(v) for v in seq if v in new.of]
                tree = cKDTree(P[seq]) if seq else None
                for v in seq:
                    if {g for w in tree.query_ball_point(P[v], 45.0) for g in new.of[seq[w]]} == set(new.of[v]):
                        new.inside.add(v)
        return new

    def along(self, pairs, side, C, every=28.0):
        """The sheets hold on to the whole drawn line, not only to the few net points on it. Otherwise they part from it between two points"""
        rows = defaultdict(list)
        for v, name, u in pairs:
            if side[v] > 0:
                rows[name].append((float(u), int(v)))
        out = []
        for name, r in rows.items():
            X = C[name]
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
            at = lambda u: np.stack([np.interp(u * s[-1], s, X[:, c]) for c in range(3)], -1)
            r = sorted(r)
            for (ua, a), (ub, b) in zip(r[:-1], r[1:]):
                gs = self.beside.get(tuple(sorted((a, b))))
                k = int((ub - ua) * s[-1] / every)
                if not gs or k < 1 or a not in self.of or b not in self.of:
                    continue
                ea, eb = self.P0[a] - at(ua), self.P0[b] - at(ub)
                if max(np.linalg.norm(ea), np.linalg.norm(eb)) > 5:
                    continue
                for t in (np.arange(k) + 1) / (k + 1):
                    p = at(ua + (ub - ua) * t) + (1 - t) * ea + t * eb
                    out += [(a, b, t, p, g) for g in gs]
        self.more = {g: [x[:4] for x in out if x[4] == g] for g in self.made}
        return self

    def fit(self, seen=(), X=None, face_of=None, others=None, trust=0.02, rounds=5):
        names = list(self.made)
        at, n = {}, 0
        for g in names:
            at[g] = slice(n, n + self.made[g].n0)
            n += self.made[g].n0
        lines = sorted(v for v in self.of if v in self.real)
        pos = {v: n + 3 * i for i, v in enumerate(lines)}
        size = n + 3 * len(lines)
        first = not hasattr(self, "c")
        if first:
            self.c, self.d = np.zeros(n), {v: np.zeros(3) for v in lines}
        stiff = float(self.spec.get("stiff", 0.05))
        base = np.zeros((size, size))
        for g in names:
            f = self.made[g]
            f.c = self.c[at[g]]
            K = np.zeros((f.n0, f.n0))
            a, b = len(f.t[0]) - 4, len(f.t[1]) - 4
            box = [t[-1] - t[0] for t in f.t]
            for ax, (m, other, L) in enumerate(((a, b, box[0]), (b, a, box[1]))):
                # third differences: a sheet may be round, but its roundness may not change quickly. Second differences only a little
                tight = max(1.0, (500.0 if ax == 0 else 250.0) / (L / max(m - 3, 1))) ** (float(self.spec.get("firm_when_fine", 2.0)) if span_wide(f) else float(self.spec.get("firm_small", 1.0)))  # numbers closer together must not make the sheet limper
                for k, w in ((3, 1.0 * tight), (2, 0.02)):
                    if m > k:
                        D = np.diff(np.eye(m), k, axis=0) 
                        D = np.kron(D, np.eye(other)) if ax == 0 else np.kron(np.eye(other), D)
                        K += D.T @ D * w
            if a > 2 and b > 1 and span_wide(f):  # from one end to the other the section of a body side changes steadily, it does not come and go
                D = np.kron(np.diff(np.eye(a), 2, axis=0), np.diff(np.eye(b), 1, axis=0))
                K += D.T @ D * float(self.spec.get("steady", 2.0))
            base[at[g], at[g]] += K * stiff / 2.0**2 + np.eye(f.n0) * 1e-6
        for n_, seq in self.on.items():  # what a line moves by is one calm sweep
            if n_.endswith("~"):
                continue
            seq = [int(v) for v in seq if int(v) in pos]
            for a, b in zip(seq[:-1], seq[1:]):  # it may bend where it crosses a crease, but it does not jump there
                w = 1 / (0.6 + 0.06 * np.linalg.norm(self.P0[b] - self.P0[a])) ** 2
                for x in range(3):
                    i, j = pos[a] + x, pos[b] + x
                    base[i, i] += w
                    base[j, j] += w
                    base[i, j] -= w
                    base[j, i] -= w
            for a, b, c in zip(seq[:-2], seq[1:-1], seq[2:]):
                la, lb = np.linalg.norm(self.P0[b] - self.P0[a]) + 1, np.linalg.norm(self.P0[c] - self.P0[b]) + 1
                w = np.array([2 / la / (la + lb), -2 / la / lb, 2 / lb / (la + lb)]) * 100.0**2
                if self.crossed[b] - {n_}:
                    continue
                for x in range(3):
                    i = [pos[v] + x for v in (a, b, c)]
                    base[np.ix_(i, i)] += np.outer(w, w) / (0.8**2)
        for v in lines:
            i = pos[v]
            w = np.eye(3) / (0.8 if v in self.fixed else 0.05) ** 2 if v in self.given else self.W.get(v, np.eye(3) / 40.0**2)
            base[i : i + 3, i : i + 3] += w
            if v in self.middle:
                base[i + 1, i + 1] += 1e6
        light = []
        for s in seen:
            for g in names:
                i = np.flatnonzero(self.belongs[face_of[s.at]] == g)
                if len(i) > 40:
                    p = X[s.at[i]]
                    m = np.where(p[:, 1:2] < 0, [[1, -1, 1]], [[1, 1, 1]]).astype(float)
                    light.append((s, g, i, m, self.made[g].lean(p * m)))
        for turn in range(rounds):
            A, b = base.copy(), np.zeros(size)
            now = np.array([self.P0[v] + self.d[v] for v in lines])
            by = defaultdict(list)
            for i, v in enumerate(lines):
                for g in self.of[v]:
                    by[g].append(i)
            lean = {}
            for g, ii in by.items():
                f = self.made[g]
                f.c = self.c[at[g]]
                p = now[ii]
                uv, h = f.chart(p)
                R = f.rows(uv)
                if first and turn == 0:
                    G = np.stack([(f.chart(p + e)[1] - f.chart(p - e)[1]) for e in np.eye(3) * 0.5], 1)
                else:
                    G = f.slope(p)
                # h(p0 + d) - R c = 0, straightened around where the point stands now
                for k, i in enumerate(ii):
                    v = lines[i]
                    j = pos[v]
                    r0 = h[k] - G[k] @ self.d[v]
                    w = 1 / 0.35**2
                    A[at[g], at[g]] += w * np.outer(R[k], R[k])
                    A[j : j + 3, j : j + 3] += w * np.outer(G[k], G[k])
                    x = -w * np.outer(R[k], G[k])
                    A[at[g], j : j + 3] += x
                    A[j : j + 3, at[g]] += x.T
                    b[at[g]] += w * r0 * R[k]
                    b[j : j + 3] -= w * r0 * G[k]
                lean[g] = (ii, G)
                more = self.more.get(g, ())
                if more:
                    a_, b_ = (np.array([pos.get(x[i], -1) for x in more]) for i in (0, 1))
                    ok_ = (a_ >= 0) & (b_ >= 0)
                    a_, b_, t_, X_ = a_[ok_], b_[ok_], np.array([x[2] for x in more])[ok_], np.array([x[3] for x in more])[ok_]
                    d_ = np.array([(1 - t) * self.d[x[0]] + t * self.d[x[1]] for x, t, k in zip(more, [x[2] for x in more], ok_) if k])
                    p = X_ + d_
                    uv, h = f.chart(p)
                    R = f.rows(uv)
                    G = np.stack([(f.chart(p + e)[1] - f.chart(p - e)[1]) for e in np.eye(3) * 0.5], 1) if first and turn == 0 else f.slope(p)
                    r0 = h - (G * d_).sum(1)
                    J = np.zeros((len(p), size))
                    J[:, at[g]] = -R
                    k = np.arange(len(p))
                    for x in range(3):
                        J[k, a_ + x] += (1 - t_) * G[:, x]
                        J[k, b_ + x] += t_ * G[:, x]
                    cols = np.unique(np.r_[np.arange(at[g].start, at[g].stop), (a_[:, None] + np.arange(3)).ravel(), (b_[:, None] + np.arange(3)).ravel()])
                    J = J[:, cols]
                    A[np.ix_(cols, cols)] += J.T @ J / 0.5**2
                    b[cols] -= J.T @ r0 / 0.5**2
            # where no crease lies between two sheets, the way across is the same on both sides
            for g, ii in by.items():
                p = now[ii]
                up, du, dv, Ru, Rv = self.made[g].lean(p)
                lean[g] = {i: (up[k], du[k], dv[k], Ru[k], Rv[k]) for k, i in enumerate(ii)}
            for i, v in enumerate(lines):
                two = self.of[v]
                loose = 1 - self.edge.get(v, 0.0)
                if len(two) < 2 or loose < 0.02:
                    continue
                for a_, b_ in zip(two[:-1], two[1:]):
                    full, J = [], []
                    for g in (a_, b_):
                        up, du, dv, Ru, Rv = lean[g][i]
                        c = self.c[at[g]]
                        N = up - (Ru @ c) * du - (Rv @ c) * dv
                        L = np.linalg.norm(N)
                        T = np.eye(3) - np.outer(N, N) / L**2
                        full.append(N / L)
                        J.append(-(np.outer(T @ du, Ru) + np.outer(T @ dv, Rv)) / L)
                    if full[0] @ full[1] < 0:  # two charts may count outwards the opposite way
                        full[1], J[1] = -full[1], -J[1]
                    if full[0] @ full[1] < 0.2:
                        continue
                    w = loose**2 / np.radians(0.25) ** 2 / 3
                    r = full[0] - full[1] - J[0] @ self.c[at[a_]] + J[1] @ self.c[at[b_]]
                    A[at[a_], at[a_]] += w * J[0].T @ J[0]
                    A[at[b_], at[b_]] += w * J[1].T @ J[1]
                    x = -w * J[0].T @ J[1]
                    A[at[a_], at[b_]] += x
                    A[at[b_], at[a_]] += x.T
                    b[at[a_]] -= w * J[0].T @ r
                    b[at[b_]] += w * J[1].T @ r
            if light and turn >= (1 if first else 0):
                self.shine(light, X, others, at, n, A, b, trust)
            z = np.linalg.solve(A, b)
            step = 1.0 if first and turn == 0 or not light else 0.7
            self.c = self.c + step * (z[:n] - self.c)
            for v in lines:
                self.d[v] = self.d[v] + step * (z[pos[v] : pos[v] + 3] - self.d[v])
            for g in names:
                self.made[g].c = self.c[at[g]]
        self.log = {}
        for g in names:
            v = [v for v in lines if g in self.of[v]]
            off = self.made[g].off(np.array([self.P0[k] + self.d[k] for k in v])) if v else np.zeros(1)
            self.log[g] = dict(numbers=self.made[g].n0, panels=sorted({p for p, r in self.root.items() if r == g}), points=len(v), miss_mm=round(float(np.sqrt(np.mean(off**2))), 1), lines_moved_mm=round(float(np.sqrt(np.mean([self.d[k] @ self.d[k] for k in v]))) if v else 0.0, 1))
        return self

    def shine(self, light, X, others, at, n, A, b, trust):
        """What the photos say about the slope of each sheet. As in form.Mold, with the light of each photo solved along"""
        N = {}
        for s, g, i, m, (up, du, dv, Ru, Rv) in light:
            c = self.c[at[g]]
            N.setdefault(id(s), np.full((len(s.at), 3), np.nan))[i] = (up - (Ru @ c)[:, None] * du - (Rv @ c)[:, None] * dv) * m
        rows = {}
        for s, g, i, m, (up, du, dv, Ru, Rv) in light:
            raw = N[id(s)]
            if id(s) not in rows:
                gone = np.isnan(raw[:, 0])
                raw[gone] = others[s.at[gone]]
                size = np.linalg.norm(raw, axis=1)
                full = raw / size[:, None]
                every = np.zeros_like(X)
                every[s.at] = full
                s.fit(X, every)
                rows[id(s)] = (s, [], size, full)
            _, parts, size, full = rows[id(s)]
            t = (s.G[i] - (s.G[i] * full[i]).sum(1)[:, None] * full[i]) / size[i][:, None] * m
            parts.append((g, i, -((t * du).sum(1)[:, None] * Ru + (t * dv).sum(1)[:, None] * Rv)))
        for s, parts, size, full in rows.values():  # every photo point speaks about one sheet, all of a photo share its light
            rough = max(s.s, 1.0 if getattr(s, "drawn", False) else 4.0)
            base = trust * s.k / rough**2
            C = (np.diag(AIDS) if getattr(s, "drawn", False) else np.eye(s.A.shape[1]) * 2e-3) * trust * len(s.at) / rough**2
            tail, sides = np.zeros(s.A.shape[1]), []
            for g, i, L in parts:
                w = base[i] * (1.0 if getattr(s, "drawn", False) else self.lit[g])
                r = s.r[i] + L @ self.c[at[g]]
                B = s.A[i] * w[:, None]
                A[at[g], at[g]] += L.T @ (L * w[:, None])
                b[at[g]] += L.T @ (w * r)
                C += s.A[i].T @ B
                tail += s.A[i].T @ (w * r)
                sides.append((g, L.T @ B))
            C = np.linalg.inv(C)
            for g, LB in sides:
                b[at[g]] -= LB @ (C @ tail)
                for h, LC in sides:
                    A[at[g], at[h]] -= LB @ C @ LC.T

    def meet(self, p, names, flat=None, rounds=8):
        """Straight on to one sheet, or into the edge where two of them cross. Two sheets that hardly turn cross nowhere in particular: there the line keeps its place"""
        p0, p = p, p.copy()
        forms = [self.made[g] for g in names]
        for _ in range(rounds):
            last = p
            S = [f.slope(p) for f in forms]
            r = np.stack([f.off(p) - (self.rest(g, p) * np.linalg.norm(s, axis=1) if g in self.ease else 0) for g, f, s in zip(names, forms, S)], 1)
            G = np.stack(S, 1)
            if flat is not None:
                G[flat, :, 1] = 0
            if len(forms) > 1:
                r = r - np.einsum("nki,ni->nk", G, p - p0)
                w, U = np.linalg.eigh(np.einsum("nki,nli->nkl", G, G))
                k = np.where(w > 1.0, 1 / np.maximum(w, 1e-9), w / (w * w + 0.03**2))
                p = p0 - np.einsum("nki,nk->ni", G, np.einsum("nkj,nj->nk", U, k * np.einsum("nkj,nk->nj", U, r)))
            else:
                p = p - G[:, 0] * (r[:, 0] / np.maximum((G[:, 0] ** 2).sum(1), 1e-9))[:, None]
            if len(p) and np.abs(p - last).max() < 1e-4:
                break
        return p

    def onto(self, X, parent):
        """Where fine points of the skin belong, and the way across the sheet there"""
        T, N = np.full_like(X, np.nan), np.zeros_like(X)
        for g, f in self.made.items():
            i = np.flatnonzero(self.belongs[parent] == g)
            if len(i):
                m = np.where(X[i, 1:2] < 0, [[1, -1, 1]], [[1, 1, 1]])
                p = X[i] * m
                s = f.slope(p)
                L = np.linalg.norm(s, axis=1)
                q = p - (f.off(p) / L**2)[:, None] * s
                if g in self.ease:
                    q += self.rest(g, q)[:, None] * s / L[:, None]
                if g in getattr(self, "blend", {}):
                    q += self.blend[g](q)
                N[i], T[i] = s / L[:, None] * m, q * m
        return T, N

    def beyond(self):
        """Lines whose place in space is known, from drawings of the part or from many photos: how far (mm) they stand off each sheet they border"""
        out = {}
        for g, f in self.made.items():
            v = [v for v in self.fixed if g in self.of.get(v, ())]
            p = [self.P0[v] for v in v] + [x[3] for x in self.more.get(g, ()) if x[0] in self.fixed and x[1] in self.fixed]
            if p:
                p = np.array(p)
                out[g] = p, f.off(p) / np.linalg.norm(f.slope(p), axis=1)
        return out

    def reach_lines(self, fade=320.0):
        """A calm sheet passes such a line at a millimetre or three. The slow part of that is taken over by the sheet, softly, like metal drawn over
        the edge of a tool. The quick part is where two drawings contradict each other: there the line gives way by the last millimetres, not the metal"""
        self.ease = {}
        for g, (p, r) in self.beyond().items():
            uv = self.made[g].chart(p)[0] / 100
            _, i = np.unique(np.round(uv * 100 / 14), axis=0, return_index=True)
            if len(i) < 6:
                continue
            self.ease[g] = Rest(uv[i], np.clip(r[i], -14, 14), fade)

    def rest(self, g, p):
        return self.ease[g](self.made[g].chart(p)[0] / 100) if g in self.ease else np.zeros(len(p))

    def finer(self, limit=1.0, least=130.0, gain=0.75):
        """A sheet too stiff for the lines drawn on the photos gets more numbers, the others keep the few they have. More numbers that do not help
        are taken back: then the lines contradict each other, and the sheet would only learn to wave. True while something changed"""
        bad = defaultdict(list)
        for v, x in self.d.items():
            if v in self.W and v not in self.given and self.real.get(v) and any(not n.startswith(("F_", "C_")) for n in self.real[v]):
                for g in self.of[v]:
                    bad[g].append(aside(self.W[v], x))
        for g, (p, r) in self.beyond().items():
            bad[g] += (r**2).tolist()
        now = {g: float(np.sqrt(np.mean(r))) for g, r in bad.items()}
        changed = False
        for g, off in now.items():
            chart, uv, step, turning = self.plan[g]
            if g in self.tried:
                old, before = self.tried.pop(g)
                if off > (gain if span_wide(self.made[g]) else 0.97) * before:
                    self.plan[g] = (chart, uv, old, turning)
                    self.made[g] = Form(chart, uv, [], old, turning)
                    self.settled.add(g)
                    changed = True
                    continue
            least_ = [2.2 * least, 1.4 * least] if span_wide(self.made[g]) else [least, least]  # the flank of a car is calm. What a few numbers cannot say there is dirt or a reflection
            if g not in self.settled and off > limit and any(s > l for s, l in zip(step, least_)):
                self.tried[g] = (step, off)
                step = tuple(s if s <= l else max(l, 0.62 * s) for s, l in zip(step, least_))
                self.plan[g] = (chart, uv, step, turning)
                self.made[g] = Form(chart, uv, [], step, turning)
                changed = True
        if changed:
            del self.c, self.d
        return changed

    def strain(self):
        """How far each drawn line had to leave its place in the photos for the sheets: mm across the line of sight, and how many times the
        width of its own uncertainty. A line far off either was drawn wrong or borders a sheet that holds two surfaces."""
        by = defaultdict(list)
        for v, x in self.d.items():
            W = self.W.get(v)
            if W is None or v in self.given:
                continue
            for n in self.real[v]:
                by[n].append((float(x @ W @ x), aside(W, x)))
        rows = {n: np.sqrt(np.mean(r, 0)) for n, r in by.items() if not n.startswith(("F_", "C_"))}
        return {n: dict(across_mm=round(float(a), 1), times=round(float(t), 1)) for n, (t, a) in sorted(rows.items(), key=lambda x: -x[1][1])}

    def points(self):
        """Where the line points went"""
        return {v: self.P0[v] + d for v, d in self.d.items()}
