"""Big sheets first, edges second, as car bodies are really surfaced.

Panels with no crease between them are one sheet, and a sheet is a stiff, simple function with few numbers, so it cannot get lumps.
Every sheet runs through the lines at its rim, neighbours meet in those lines, and where a line is a crease the edge is simply
where two calm sheets cross. All sheets and all lines are solved together in one go."""

from collections import Counter, defaultdict
from fnmatch import fnmatchcase
from glob import escape
import mirror
import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from form import Belt, Flat, Form, half_ids
from sheen import AIDS
import turn_profile

TWIN = np.array([1, -1, 1])


def helper(n):
    return n.startswith(("F_", "C_"))


def bending(f, stiff=0.05):
    """How much a sheet minds being bent: third differences. It may be round, but its roundness may not change quickly"""
    K = np.eye(f.n0) * 1e-6
    a, b = len(f.t[0]) - 4, len(f.t[1]) - 4
    for ax, (m, other) in enumerate(((a, b), (b, a))):
        for k, w in ((3, 1.0), (2, 0.02)):
            if m > k:
                D = np.diff(np.eye(m), k, axis=0)
                D = np.kron(D, np.eye(other)) if ax == 0 else np.kron(np.eye(other), D)
                K += D.T @ D * w * stiff / 2.0**2
    return K


PLAIN_MM = (3000.0, 2000.0, 700.0)  # radii a small face keeps to: the way it hardly bends, its twist, the way it bends
SMALL_MM = (220.0, 320.0)  # faces narrower than the first are such a face, wider than the second are not
FIRM = 10.0  # how much louder than one guess this speaks. The lines around a small face err in depth all together


def plain(f, X, area, edge, radii=PLAIN_MM, firm=FIRM):
    """What a small face between drawn edges is: a piece of sheet that bends one way only, like paper. A pillow bends both ways, and no press makes one between two edges.
    X: middles of its patches, area: their sizes, edge: points of the lines around it, which say which way it bends. -> matrix beside the energy and how much of a small face it is, or None"""
    uv, _ = f.chart(X)
    mid = uv.mean(0)
    s, t = np.linalg.svd(uv - mid, full_matrices=False)[2]
    long_, short = sorted((np.ptp((uv - mid) @ s) + 1, np.ptp((uv - mid) @ t) + 1), reverse=True)
    share = float(np.clip((SMALL_MM[1] - short) / (SMALL_MM[1] - SMALL_MM[0]), 0, 1))
    if share <= 0 or len(edge) < 8 or long_ < 30:
        return None
    p, h = f.chart(edge)
    p = (p - mid) / 100
    A = np.c_[np.ones(len(p)), p, p[:, 0] ** 2 / 2, p[:, 0] * p[:, 1], p[:, 1] ** 2 / 2]
    q = np.linalg.solve(A.T @ A + np.diag([1e-6, 1e-6, 1e-6, 1, 1, 1]) * 1e-2 * len(p), A.T @ h)
    e, V = np.linalg.eigh([[q[3], q[4]], [q[4], q[5]]])
    bends, still = V[:, np.abs(e).argmax()], V[:, np.abs(e).argmin()]
    round_ = 1e4 / max(float(np.abs(e).max()), 1e-6)  # mm, by its edges
    round_ = 0.6 * round_ if round_ < 0.8 * radii[2] else radii[2]  # around the corner of a bumper it bends as much as they do
    d = 3.0
    at = lambda *w: f.rows(uv + sum(np.asarray(x) * d for x in w))
    here = at(0 * bends)
    rows = [(at(still) + at(-still) - 2 * here, radii[0]), ((at(still, bends) - at(still, -bends) - at(bends, -still) + at(-bends, -still)) / 4 * np.sqrt(2), radii[1]), (at(bends) + at(-bends) - 2 * here, round_)]
    w = share * firm * area / max(short, 25.0) ** 2
    return sum((R * (w * (r / d**2) ** 2)[:, None]).T @ R for R, r in rows), share


CUT_MM = 15.0  # how well a mere cut knows its depth
MEET_MM = 0.3  # so far two sheets may miss each other at a line that the photos hold in its place


def cut_points(on, cuts):
    """Points on lines that only cut the finished metal, as a door gap or the rim of a grille does. No line that shapes the metal passes there"""
    mine = {n: any(fnmatchcase(n.rstrip("~"), c) for c in cuts) for n in on}
    shaping = {int(v) for n, seq in on.items() if not mine[n] and not n.endswith("~") for v in seq}
    return {int(v) for n, seq in on.items() if mine[n] for v in seq} - shaping


def metal_of(metal, panels):
    """Points of the finished sheet under these panels, see surface.metal"""
    rows = [np.asarray(X, float) for k, X in (metal or {}).items() if any(fnmatchcase(p, k) for p in panels)]
    return np.vstack(rows) if rows else np.zeros((0, 3))


class Growing:
    """Which panels are one piece of metal. Not those that merely touch: those that one calm sheet explains, lines and all"""

    def __init__(self, quads, owner, on, folds, P, W=None, step=(700.0, 350.0), tight=1.5, hinge=7.0, cut=(), metal=None):
        self.P, self.step, self.tight, self.hinge = P, step, tight, hinge
        half = P[quads, 1].mean(1) > 0
        self.panels = sorted(set(owner))
        N = np.cross(P[quads[:, 2]] - P[quads[:, 0]], P[quads[:, 3]] - P[quads[:, 1]]) / 2
        lined = {int(v) for n, seq in on.items() if not n.endswith("~") for v in seq}
        # The rim of a panel is known, its inside is only a guess of the scaffold
        rim = Counter(tuple(sorted((int(q[i]), int(q[(i + 1) % 4])))) for q in quads for i in range(4))
        rim = {v for e, k in rim.items() if k == 1 for v in e}
        self.way, self.faces, self.at = {}, {}, {}
        for p in self.panels:
            mine = quads[(owner == p) & half]
            if not len(mine):
                mine = quads[owner == p]
            n = N[(owner == p) & half] if ((owner == p) & half).any() else N[owner == p]
            self.faces[p], self.way[p] = n, n.sum(0)
            ids = np.unique(mine)
            line = [v for v in ids if int(v) in lined or int(v) in rim]
            self.at[p] = np.array(line if len(line) > 5 else ids, int)
        normal = np.zeros_like(P)
        for i in range(4):
            np.add.at(normal, quads[:, i], N)
        normal /= np.linalg.norm(normal, axis=1)[:, None] + 1e-12
        # how far a point may lie off for all we know: photos leave depth open, drawings do not
        self.sure = np.full(len(P), tight)
        for v, w in (W or {}).items():
            self.sure[v] = np.clip(1 / np.sqrt(max(normal[v] @ w @ normal[v], 1e-6)), tight, CUT_MM if v in cut else 2.5)  # what a photo cannot say is no leave to join two panels
        self.kept, self.cut = {}, set(cut)
        self.metal = {p: metal_of(metal, [p]) for p in self.panels} if metal else {}

    def sheet(self, group):
        """The calmest sheet through the lines of these panels -> sheet, misses in units of what is allowed, or None where they turn round a corner"""
        k = tuple(sorted(group))
        if k in self.kept:
            return self.kept[k]
        n = np.vstack([self.faces[p] for p in k])
        way = n.sum(0)
        way = way / (np.linalg.norm(way) + 1e-9)
        size = np.linalg.norm(n, axis=1)
        lean = (n @ way) / (size + 1e-9)
        # every panel by itself has to face that way. In a long sheet a small piece round the corner would pass unnoticed
        round_corner = any((self.way[p] @ way) / (np.linalg.norm(self.way[p]) + 1e-9) < np.cos(np.radians(38)) for p in k)
        out = None
        if round_corner:
            pass
        elif np.average(lean < np.cos(np.radians(58)), weights=size) < 0.03 and all(len(self.metal.get(p, ())) > 7 for p in k):
            # the finished metal itself tells which panels are one sheet: those that one sheet can follow all the way
            X = np.vstack([self.metal[p] for p in k])
            chart = Flat(P=X, way=way)
            uv, h = chart(X)
            f = Form(chart, uv, [], (min(self.step[0], 380.0), min(self.step[1], 260.0)))
            R = f.rows(uv)
            f.c = np.linalg.solve(R.T @ R * 4 + bending(f) * 0.02, R.T @ h * 4)
            e = np.abs(f.off(X)) / np.maximum(np.linalg.norm(f.slope(X), axis=1), 1e-9) / 2.5
            out = f, dict(enumerate(e))
        elif np.average(lean < np.cos(np.radians(58)), weights=size) < 0.03:
            ids = np.unique(np.concatenate([self.at[p] for p in k]))
            X = self.P[ids]
            chart = Flat(P=X, way=way)
            uv, h = chart(X)
            f = Form(chart, uv, [], self.step)
            R = f.rows(uv)
            w = 1 / (0.35 * self.sure[ids] / self.tight) ** 2
            f.c = np.linalg.solve(R.T @ (R * w[:, None]) + bending(f), R.T @ (w * h))
            e = np.abs(f.off(X)) / np.maximum(np.linalg.norm(f.slope(X), axis=1), 1e-9) / self.sure[ids]
            e = e * np.where([int(v) in self.cut for v in ids], 0.4, 1.0)  # a cut has no say in whether two panels are one metal
            out = f, dict(zip(ids.tolist(), e))
        self.kept[k] = out
        return out

    def fits(self, group):
        s = self.sheet(group)
        return np.inf if s is None else max(float(np.percentile(list(s[1].values()), 92)), 0.4 * max(s[1].values()))

    def agree(self, a, b):
        """Whether one sheet serves both as well as each its own. Taken together a small panel round the corner drowns in the good news of a large one"""
        s = self.sheet(set(a) | set(b))
        if s is None:
            return False
        for g in (a, b):
            alone = self.sheet(g)
            ids = {int(v) for p in g for v in self.at[p]} & set(s[1])
            if ids and not (alone is None and len(g) == 1 and self.metal):
                e = float(np.percentile([s[1][v] for v in ids], 92))
                if e > max(1.0, 0.7 + (0 if alone is None else self.fits(g) / 1.3)):
                    return False
        return True

    def turns(self, a, b, ids):
        """Degrees between two sheets at every point of the border they share"""
        s, t = self.sheet(a), self.sheet(b)
        if s is None or t is None:
            return np.zeros(len(ids))
        X = self.P[ids]
        g, h = (x[0].slope(X) for x in (s, t))
        g, h = (x / (np.linalg.norm(x, axis=1)[:, None] + 1e-9) for x in (g, h))
        g, h = g * np.sign(g @ sum(self.way[p] for p in a))[:, None], h * np.sign(h @ sum(self.way[p] for p in b))[:, None]
        return np.degrees(np.arccos(np.clip((g * h).sum(1), -1, 1)))


def groups(quads, owner, on, folds, P, said=None, W=None, say=None, step=(700.0, 350.0), cuts=(), metal=None, kinds=None):
    """panel -> sheet. Panels grow together over helper lines and shut lines where one calm sheet explains both, never across a crease"""
    panels = sorted(set(owner))
    faces = defaultdict(list)
    for f, q in enumerate(quads.tolist()):
        for i in range(4):
            faces[tuple(sorted((q[i], q[(i + 1) % 4])))].append(f)
    line = {}
    for n, seq in on.items():
        n = n.rstrip("~")
        for a, b in zip(seq[:-1], seq[1:]):
            line.setdefault(tuple(sorted((int(a), int(b)))), set()).add(n)
    touch, crease, shared, names = defaultdict(float), set(), defaultdict(set), defaultdict(Counter)
    for e, two in faces.items():
        if len(two) != 2 or P[list(e), 1].mean() < -1e-6:
            continue
        a, b = owner[two[0]], owner[two[1]]
        if a == b:
            continue
        k = tuple(sorted((a, b)))
        mine = line.get(e, set())
        if any(fnmatchcase(n, p) for n in mine for p in folds):
            crease.add(k)
        else:
            touch[k] += float(np.linalg.norm(P[e[0]] - P[e[1]]))
        shared[k] |= set(e)
        for n in mine:
            names[k][n] += 1
    grow = Growing(quads, owner, on, folds, P, W, step, cut=cut_points(on, cuts), metal=metal)
    root = {p: p for p in panels}
    for g, pats in (said or {}).items():
        mine = [p for p in panels if any(fnmatchcase(p, k) for k in pats)]
        for p in mine:
            root[p] = mine[0]
    fixed = {p for pats in (said or {}).values() for p in panels if any(fnmatchcase(p, k) for k in pats)}
    hidden = {}
    for k in touch:
        ids = np.array(sorted(shared[k]), int)
        if all(any(fnmatchcase(n, c) for c in cuts) for n in names[k]):
            hidden[k] = 0.0  # a cut does not turn the metal, and where no line is drawn at all the plan only divides one sheet in two
            continue
        hidden[k] = float(np.median(grow.turns((k[0],), (k[1],), ids)))
    parts = defaultdict(set)
    for p in panels:
        parts[root[p]].add(p)
    apart = {k for k in crease}
    if kinds:  # glass in its seal lies flush and is only cut in. Anything else of another make is another part
        apart |= {k for k in touch if kinds.get(k[0]) != kinds.get(k[1]) and not (names[k] and all(any(fnmatchcase(n, c) for c in cuts) for n in names[k]))}
    no = set()

    def one(ra, rb):
        for p in parts[rb]:
            root[p] = ra
        parts[ra] |= parts.pop(rb)

    # Where the plan divides the metal and no line is drawn there is nothing to divide it. These come together first
    for (a, b), long in sorted(touch.items(), key=lambda x: -x[1]):
        ra, rb = root[a], root[b]
        if names[a, b] or ra == rb or a in fixed or b in fixed or any(tuple(sorted((x, y))) in apart for x in parts[ra] for y in parts[rb]):
            continue
        if grow.agree(parts[ra], parts[rb]):  # but for a strip that winds around an opening, which no single sheet can follow
            one(ra, rb)
    while True:  # the pair that fits best grows together first
        best = None
        for (a, b), long in touch.items():
            ra, rb = root[a], root[b]
            if ra == rb or a in fixed or b in fixed or (ra, rb) in no or (rb, ra) in no:
                continue
            A, B = parts[ra], parts[rb]
            if any(tuple(sorted((x, y))) in apart for x in A for y in B) or hidden[a, b] > grow.hinge:
                no.add((ra, rb))
                continue
            miss = grow.fits(A | B)
            if not grow.agree(A, B) or miss > max(1.0, min(1.15 * max(grow.fits(A), grow.fits(B)), 3.5)):  # what fits no sheet by itself takes no neighbour in
                no.add((ra, rb))
                continue
            rank = miss - min(long, 800) / 800
            if best is None or rank < best[0]:
                best = rank, ra, rb
        if best is None:
            break
        _, ra, rb = best
        one(ra, rb)
        no = {x for x in no if ra not in x and rb not in x}
    if say is not None:
        # Where the metal turns although nobody named a crease, as at many shut lines, the two sheets must not be forced to run on into each other
        say["at"] = {}
        for (a, b), ids in shared.items():
            if (a, b) in touch and root[a] != root[b]:
                ids = np.array(sorted(ids), int)
                for v, d in zip(ids.tolist(), grow.turns(tuple(parts[root[a]]), tuple(parts[root[b]]), ids)):
                    say["at"][v] = max(say["at"].get(v, 0.0), float(d) - 3.0 * float(grow.sure[v] - grow.tight))  # a poorly known depth turns a sheet by a few degrees, it makes no 40 degree corner
        say["groups"] = {r: dict(panels=sorted(p), miss=round(grow.fits(p), 2)) for r, p in parts.items()}
        say["turns"] = [dict(line=names[k].most_common(1)[0][0], panels=list(k), deg=round(d, 1)) for k, d in sorted(hidden.items(), key=lambda x: -x[1]) if d > grow.hinge and names[k]]
    return {p: root[p] for p in panels}


def aside(W, x):
    """Squared mm that a point left its place in the photos. Sliding along its own line or deeper into the picture shows in none and does not count"""
    w, U = np.linalg.eigh(W)
    U = U[:, w > 1 / 1.6**2]
    return float(np.sum((U.T @ x) ** 2))


def span_wide(f):
    return f.t[0][-1] - f.t[0][0] > 1200


def evidence(R, y, s2, K, stiff=(10.0, 3.0, 1.0, 0.3, 0.1, 0.03, 0.01, 3e-3, 1e-3, 3e-4), c=3.0, alike=3.0):
    """How stiff a sheet is, told by its lines and not by taste: the stiffness under which these heights, as well as each is known, are most likely
    (restricted maximum likelihood, the way smoothing splines are set). A few points that fit no calm sheet get no say, at a price.
    alike: neighbours on one line err together -> stiffness, how likely each was"""
    s2 = s2 * alike
    lam = np.linalg.eigvalsh(K)
    rank = int((lam > lam[-1] * 1e-9).sum())
    best, says = None, []
    w = np.ones(len(y))
    for k in stiff:
        P = K * k + np.eye(len(K)) * 1e-7
        w = np.ones(len(y))
        for _ in range(12):
            A = P + R.T @ (R * (w / s2)[:, None])
            z = np.linalg.solve(A, R.T @ (w / s2 * y))
            r = (y - R @ z) ** 2 / s2
            w = 1 / (1 + r / c**2) ** 2
        L = -0.5 * float((w * r).sum() + c**2 * ((np.sqrt(w) - 1) ** 2).sum() + z @ P @ z) + 0.5 * rank * np.log(k) - 0.5 * float(np.linalg.slogdet(A)[1])
        says.append(L)
        if best is None or L > best[0]:
            best = L, k, w
    return best[1], best[2], says


DRIFT = 15.0  # grey values by which the light over a whole sheet may be wrong
TURN = 0.6  # degrees. How exactly two sheets take the turn that their line was given
READ = 4.0  # degrees. How well the light tells a turn. Between two small faces their edges know it as well
OTHER_WAY = 8.0  # degrees the metal has to turn by itself against the asked way before the sign is taken for a slip
UNLIKE = 18.0  # degrees between the asked turn and the one the lines give. So much is another shape, not another strength


def bowl(f, inside, at, out, near=45.0):
    """Rows that say how much a sheet bends the wrong way, mm over 100 mm, in four directions at every place inside it. Near its border a shorter look has to do. More than 0 is a hollow"""
    tree, rows = cKDTree(inside), []
    for way in ((1, 0), (0, 1), (0.71, 0.71), (0.71, -0.71)):
        open_ = np.ones(len(at), bool)
        for reach in (50.0, 20.0):
            e = reach * np.array(way)
            k = open_ & (tree.query(at + e)[0] < near) & (tree.query(at - e)[0] < near)
            if k.any():
                rows.append((f.rows(at[k] + e) - 2 * f.rows(at[k]) + f.rows(at[k] - e)) * (50.0 / reach) ** 2)
            open_ &= ~k
    return out * np.vstack(rows) if rows else np.zeros((0, f.n0))


def swing(n, across, deg, more=None):
    """A way out turned about the line, towards the sheet across it"""
    axis = np.cross(n, across)
    k = axis / (np.linalg.norm(axis) + 1e-9)
    K, t = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]), np.radians(deg)
    R = np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
    return R @ n if more is None else (R @ n, R @ more)


def drift(uv):
    """Light says how a sheet runs from place to place. How it leans as a whole it does not say: a lamp that is a little elsewhere, or a drawing of last year's car, and the
    sheet would tilt or bulge by centimetres. So for each sheet and picture a slow change of tone is free, and what has the whole sheet stand where it stands are its lines and outlines"""
    x = (uv - uv.mean(0)) / (np.abs(uv - uv.mean(0)).max(0) + 1e-9)
    return np.stack([np.ones(len(x)), x[:, 0], x[:, 1], x[:, 0] ** 2, x[:, 0] * x[:, 1], x[:, 1] ** 2], 1)


def fold_distances(P, seq):
    """Distance from the drawn start, even when live.strands prepends a mirror."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[seq], axis=0), axis=1))]
    if len(seq) and P[seq[0], 1] < -0.5 and P[seq[-1], 1] > 0.5:
        centre = np.argmin(np.abs(P[seq, 1]))
        if abs(P[seq[centre], 1]) < 0.5:
            s = np.abs(s - s[centre])
    return s


def fold_fade(s, fade_mm):
    """Strength at each distance along a fold. A single fade applies at both ends."""
    fade = np.atleast_1d(fade_mm).astype(float)
    weight = np.ones(len(s))
    for f, d in zip(fade if len(fade) == 2 else np.repeat(fade, 2), (s, s[-1] - s)):
        if f > 0:
            k = np.clip(d / f, 0, 1)
            weight *= k * k * (3 - 2 * k)
    return weight


class Sheets:
    """All sheets of one part of the car"""

    def __init__(self, P, quads, owner, on, W, folds, middle, given=(), spec=None):
        self.P0, self.quads, self.on, self.W, self.middle, self.given = P, quads, on, W, middle, set(given)
        self.fixed, self.weighed = set(), set()  # weighed: points whose weights say how well they are known, every way
        spec = spec or {}
        self.spec = spec
        who = np.array([str(o).split("~")[0].split(".")[0] for o in owner])
        half = np.array([P[q, 1].mean() > 0 for q in quads])
        told = {g: (v if isinstance(v, dict) else dict(panels=v)) for g, v in (spec.get("sheets") or {}).items()}
        long_, high = spec.get("step_mm", (700.0, 350.0))
        self.grown = {}
        root = self.root = groups(quads, who, on, folds, P, {g: v["panels"] for g, v in told.items()}, W, self.grown, (long_, high), tuple(spec.get("cuts", ())), spec.get("metal"), spec.get("kinds"))
        own = {}
        for g, v in told.items():
            for p, r in root.items():
                if any(fnmatchcase(p, k) for k in v["panels"]):
                    own[r] = v
        self.belongs = np.array([root[w] for w in who], object)
        self.of, self.made, self.log, self.lit, self.plan, self.more, self.give = {}, {}, {}, {}, {}, {}, {}
        self.tried, self.settled, self.soft, self.rest = {}, set(), {}, {}
        self.mirrors = mirror.places(spec.get("mirror") or (), P, quads, owner, root)
        self.rim = {}
        for r in spec.get("rim") or ():  # where a photo shows the metal against the background, see outline.py
            g = root.get(r["panel"])
            if g is not None and r["round"]:
                self.rim.setdefault(g, []).append(dict(r, at=np.asarray(r["at"], float), out=np.asarray(r["out"], float)))
        self.crown, bowls = {}, set(spec.get("crown") or ())
        self.one_way, self.small, shaped = {}, {}, [{int(v) for n, seq in on.items() if not n.startswith(("F_", "C_")) and not n.endswith("~") for v in seq}]
        calm = float(spec.get("calm", 1.0))
        ring = Belt(P[half_ids(P)]) if np.ptp(P[:, 0]) > 2500 else None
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
            told_so = over is not None or bool(say)
            if told_so:
                chart = ring if over == "belt" and ring is not None else Flat((0, 1, 2)) if over == "top" else Flat((0, 2, 1)) if over == "side" else Flat(P=X) if over == "flat" else Flat((0, 1, 2)) if level and X[:, 1].min() < 1 else ring if bent and ring is not None and not level else Flat(P=X)
            else:
                chart = Flat(P=X, way=(N * np.linalg.norm(np.cross(P[quads[face][:, 2]] - P[quads[face][:, 0]], P[quads[face][:, 3]] - P[quads[face][:, 1]]), axis=1)[:, None]).sum(0))
            uv, _ = chart(X)
            cen, _ = chart(P[quads[face]].mean(1))
            turning = None
            if chart is ring and ring is not None and len(cen) > 8:
                way = N * np.sign((N * (P[quads[face]].mean(1) - [P[:, 0].mean(), 0, P[:, 2].mean()])).sum())
                turning = (cen[:, 0], np.degrees(np.arctan2(way[:, 0], np.maximum(way[:, 1], 0))))
            # Numbers enough for any calm shape. Which of all shapes it takes is said by the energy, not by a lack of numbers
            box = np.ptp(np.vstack([uv, cen]), axis=0) + 60
            step = tuple(min(float(x), max(float(L) / 16, min(170.0, float(L) / 3))) for x, L in zip(say.get("step_mm", (long_, high)), box))
            self.plan[g] = (chart, np.vstack([uv, cen]), step, turning)
            self.made[g] = Form(chart, np.vstack([uv, cen]), [], step, turning)
            told_one_way = np.isin(who[face], list(bowls))  # a sheet may run on into panels nobody asked about, as below the ledge of a tailgate
            if isinstance(chart, Flat) and told_one_way.any():
                # Asked in nine places of every square. Asked in its middle only, a sheet may turn up again over the last hand's breadth before a ledge
                R4, nine = P[quads[face]], (1 / 6, 0.5, 5 / 6)
                dense = chart(np.concatenate([(1 - a) * (1 - b) * R4[:, 0] + a * (1 - b) * R4[:, 1] + a * b * R4[:, 2] + (1 - a) * b * R4[:, 3] for a in nine for b in nine]))[0]
                self.crown[g] = bowl(self.made[g], dense, dense[np.tile(told_one_way, 9)], 1.0 if m @ chart.R[2] > 0 else -1.0, 25.0)
            self.soft[g] = float(say.get("calm", calm))
            loud = say.get("plain", spec.get("plain", True))
            if loud:
                R4 = P[quads[face]]
                small = plain(self.made[g], R4.mean(1), 0.5 * np.linalg.norm(np.cross(R4[:, 2] - R4[:, 0], R4[:, 3] - R4[:, 1]), axis=1), P[[v for v in ids if any(int(v) in x for x in shaped)]], firm=FIRM if loud is True else float(loud))
                if small is not None:
                    self.one_way[g], self.small[g] = small
                    if "light" not in say:  # it mirrors the parts around it, and what a photo shows on it says little about its form
                        self.lit[g] *= 1.0 - small[1]
            self.rest[g] = self.at_rest(g, metal_of(spec.get("metal"), {p for p, r in root.items() if r == g}))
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
        self.edge, dies = {}, set()
        for n, seq in on.items():
            if n.endswith("~"):
                continue
            fold = turn_profile.match(folds, n)
            seq = [int(v) for v in seq]
            t = np.zeros(len(seq))
            if fold is not None:
                fade = fold.get("fade_mm", 0) if isinstance(fold, dict) else 0
                t = fold_fade(fold_distances(P, seq), fade)
            for v, x in zip(seq, t):
                self.edge[v] = max(self.edge.get(v, 0.0), float(x))
            if fold is not None:
                dies |= {v for v, x in zip(seq, t) if x < 0.02}
        for v, d in self.grown.get("at", {}).items():
            k = np.clip((d - 5) / 7, 0, 1)
            self.edge[v] = max(self.edge.get(v, 0.0), float(k * k * (3 - 2 * k)))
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
                if worst < np.cos(np.radians(30)) and not (v in dies and self.edge[v] < 0.02):  # where a crease has died out the metal beside it is one sheet, however much its drawn end leans
                    self.edge[v] = 1.0
        self.bend = self.asked(on, folds, N)

    def asked(self, on, folds, N):
        """The turn a line was given: {point: [(sheet, sheet, way across, outward on either, degrees)]}. A ridge counts up, a valley down.
        It is asked of the whole sheets, so the turn comes out of their form. Bent in afterwards, beside the line only, it leaves a dent there"""
        P, quads, out, held = self.P0, self.quads, {}, defaultdict(set)
        goals = {}
        two = defaultdict(lambda: defaultdict(list))
        for n, seq in on.items():
            if n.endswith("~") or len(seq) < 2:
                continue
            fold = turn_profile.automatic(turn_profile.match(folds, n), P, quads, zip(seq[:-1], seq[1:]))
            deg = turn_profile.degrees(fold, n)
            if deg is None:
                continue
            goals[n] = fold, deg
            for v in seq:
                held[int(v)].add(n)
        for f, q in enumerate(quads.tolist()):
            if P[q, 1].mean() > 0:
                for v in q:
                    if v in held:
                        two[v][self.belongs[f]].append((P[q].mean(0) - P[v], N[f]))
        for n in sorted({n for x in held.values() for n in x}):
            fold, deg = goals[n]
            seq = [int(v) for v in on[n]]
            s = fold_distances(P, seq)
            goal = np.interp(s / max(s[-1], 1e-9), np.linspace(0, 1, len(deg)), deg) if len(deg) > 1 else deg[0] * fold_fade(s, fold.get("fade_mm", 0))
            for i, v in enumerate(seq):
                if len(two[v]) != 2 or len(held[v]) > 1 or i in (0, len(seq) - 1):  # where three sheets meet, or two such lines, the corner follows from its lines
                    continue
                g, h = two[v]
                (dg, ng), (dh, nh) = (np.mean([[x, y] for x, y in two[v][k]], 0) for k in (g, h))
                out[v] = (g, h, dh - dg, ng, nh, float(goal[i]))
        return out

    def turns(self):
        """How far the sheets turn now where a line was given a turn: {point: degrees}, a ridge counts up, a valley down"""
        out = {}
        for v, (g, h, d, ng, nh, _deg) in self.bend.items():
            p = (self.P0[v] + self.d.get(v, 0))[None]
            a, b = (self.made[k].slope(p)[0] for k in (g, h))
            a, b = a / (np.linalg.norm(a) + 1e-9) * np.sign(a @ ng), b / (np.linalg.norm(b) + 1e-9) * np.sign(b @ nh)
            out[v] = float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))) * (np.sign(d @ (b - a)) or 1.0))
        return out

    def by_faces(self, folds, many=9):
        """Two small faces between drawn edges turn by what their edges say and the light together. What the light alone asks for would bend them to have its way afterwards, and a bent small face is a
        pillow. So where both are small the turn is measured here, and from now on folds asks for no more. -> {line: [asked, what the faces give]}"""
        now, out = self.turns(), {}
        for n in sorted({n for v in self.bend for n in self.real[v]}):
            rule = turn_profile.match(folds, n)
            seq = [int(v) for v in self.on.get(n, ())]
            if turn_profile.degrees(rule, n) is None or len(seq) < 4:
                continue
            s = fold_distances(self.P0, seq)
            r = [(s[i] / s[-1], now[v], self.bend[v][5]) for i, v in enumerate(seq) if v in now and min(self.small.get(g, 0.0) for g in self.bend[v][:2]) > 0.5]
            if len(r) < 3 or len(r) < 0.6 * sum(v in now for v in seq):
                continue
            t, has, ask = np.array(r).T
            A = np.vander(t, 3)
            has_ = np.polyval(np.linalg.lstsq(A, np.clip(has, -80, 80), rcond=None)[0], np.linspace(0, 1, many).clip(t.min(), t.max()))
            out[n] = [round(float(np.median(ask)), 1), round(float(np.median(has)), 1)]
            pattern = escape(n)
            folds.pop(pattern, None)
            folds[pattern] = {**{k: x for k, x in rule.items() if k != "turn_kind"}, "turn_deg": has_.round(1).tolist()}
        return out

    def right_way(self, folds):
        """Correct a single native sign contradicted by strong sheet evidence.
        Named directions and sign-changing profiles stay as requested. Record their conflicts separately."""
        now, out, self.unlike, self.turn_conflicts = self.turns(), {}, {}, {}
        for n in sorted({n for v in self.bend for n in self.real[v]}):
            rule = turn_profile.match(folds, n)
            profile = turn_profile.degrees(rule, n)
            if profile is None:
                continue
            r = [(self.bend[v][5], now[v]) for v in self.bend if n in self.real[v]]
            if len(r) > 2 and abs(np.median([a - b for a, b in r])) > UNLIKE:
                self.unlike[n] = [round(float(np.median(x)), 1) for x in zip(*r)]
            explicit = rule.get("turn_kind") in ("ridge", "hollow")
            r = [x for x in r if abs(x[0]) >= 1.5] if explicit else [x for x in r if abs(x[0]) > 5]
            if len(r) < 2:
                continue
            ask, has = np.array(r).T
            own = float(np.average(has, weights=np.abs(ask)))
            if own * ask.sum() < 0 and abs(own) > OTHER_WAY and np.mean(np.sign(has) != np.sign(ask)) > 0.8:
                self.unlike.pop(n, None)
                # A named direction is deliberate. A changing profile also cannot
                # be corrected by flipping the entire line from its average.
                if explicit or ((profile < 0).any() and (profile > 0).any()):
                    self.turn_conflicts[n] = [round(float(np.median(ask)), 1), round(own, 1)]
                    continue
                out[n] = round(own, 1)
                corrected = np.abs(profile) * np.sign(own)
                # A literal line name must never become a wildcard for the next line.
                pattern = escape(n)
                folds.pop(pattern, None)
                folds[pattern] = dict(rule, turn_deg=corrected.tolist() if np.ndim(rule["turn_deg"]) else float(corrected[0]))
                folds[pattern].pop("turn_kind", None)
                for v in self.bend:
                    if n in self.real[v]:
                        self.bend[v] = (*self.bend[v][:5], -self.bend[v][5])
        return out

    def over(self, P, quads, owner, on, folds, middle, host=None, gaps=()):
        """The same sheets under another net. The sheets say how the metal lies, a net only says how it is divided"""
        new = object.__new__(Sheets)
        new.__dict__.update(P0=P, quads=quads, on=on, W={}, middle=middle, given=set(), spec=self.spec, root=self.root, made=self.made, log=self.log, lit=self.lit, plan=self.plan, more={}, d={}, blend={}, soft=self.soft, give=self.give, fixed=set(), tried={}, settled=set(), edge={})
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

    def mirrored(self, at, A, b):
        """Rows of what paint mirrors, see mirror.py: the way out of each sheet at such a place sends the ray from the camera to a known height"""
        high = self.levels()
        for g, rows in self.mirrors.items():
            if g not in at:
                continue
            p, d = np.array([r["at"] for r in rows]), np.array([r["way"] for r in rows])
            up, du, dv, Ru, Rv = self.made[g].lean(p)
            c = self.c[at[g]]
            N = up - (Ru @ c)[:, None] * du - (Rv @ c)[:, None] * dv
            L = np.linalg.norm(N, axis=1)
            n = N / L[:, None]
            z, J = mirror.lifted(d, n)
            J = J - (J * n).sum(1)[:, None] * n
            R = -((J * du).sum(1)[:, None] * Ru + (J * dv).sum(1)[:, None] * Rv) / L[:, None]
            r = np.array([high.get(x["name"], x["up"]) for x in rows]) - z
            open_ = np.array([(x["side"] == "over" and y <= 0) or (x["side"] == "under" and y >= 0) for x, y in zip(rows, r)])
            w = np.where(open_, 0.0, 0.5 / np.array([x["sure"] for x in rows]) ** 2)
            A[at[g], at[g]] += R.T @ (R * w[:, None])
            b[at[g]] += R.T @ (w * (r + R @ c))

    def levels(self):
        """How high a thing stands of which only is known that it is level: as the metal says on the whole, all sheets it is seen in together. Within 20 degrees of the horizon"""
        got = defaultdict(list)
        for g, rows in self.mirrors.items():
            if g in self.made and any(r["level"] for r in rows):
                N = self.made[g].slope(np.array([r["at"] for r in rows]))
                z = mirror.lifted(np.array([r["way"] for r in rows]), N / np.linalg.norm(N, axis=1)[:, None])[0]
                for r, y in zip(rows, z):
                    if r["level"]:
                        got[r["name"]].append(float(y))
        return {n: float(np.clip(np.median(v), -0.35, 0.35)) for n, v in got.items()}

    def mirrors_say(self):
        """{name: [asked, given] degrees over the horizon}"""
        out, high = defaultdict(list), self.levels()
        for g, rows in self.mirrors.items():
            if g not in self.made:
                continue
            f = self.made[g]
            N = f.slope(np.array([r["at"] for r in rows]))
            z = mirror.lifted(np.array([r["way"] for r in rows]), N / np.linalg.norm(N, axis=1)[:, None])[0]
            for r, y in zip(rows, z):
                out[r["name"]].append((np.degrees(np.arcsin(high.get(r["name"], r["up"]))), np.degrees(np.arcsin(np.clip(y, -1, 1)))))
        return {n: [round(float(np.median([x[0] for x in v])), 1), [round(float(q), 1) for q in np.percentile([x[1] for x in v], [10, 50, 90])]] for n, v in out.items()}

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
        base, still = np.zeros((size, size)), np.zeros(size)
        for g in names:
            f = self.made[g]
            f.c = self.c[at[g]]
            if not hasattr(f, "K"):
                f.K = f.energy()
            K = self.stiff(g)
            base[at[g], at[g]] += K
            if self.rest.get(g) is not None:
                still[at[g]] = K @ self.rest[g]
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
        # Two lines close to each other err together. Let go one by one they would swallow the strip between them
        if len(lines) > 3:
            at_ = np.array([self.P0[v] for v in lines])
            next_ = {tuple(sorted((int(a), int(b)))) for seq in self.on.values() for a, b in zip(seq[:-1], seq[1:])}
            for i, j in cKDTree(at_).query_pairs(26.0):
                a, b = lines[i], lines[j]
                if tuple(sorted((a, b))) in next_:
                    continue
                w = 1 / (0.4 + 0.15 * float(np.linalg.norm(at_[i] - at_[j]))) ** 2
                p, q = pos[a] + np.arange(3), pos[b] + np.arange(3)
                base[p, p] += w
                base[q, q] += w
                base[p, q] -= w
                base[q, p] -= w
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
                    light.append((s, g, i, m, self.made[g].lean(p * m), drift(self.made[g].chart(p * m)[0])))
        for turn in range(rounds):
            A, b = base.copy(), still.copy()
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
            for g, rows in self.rim.items():
                if g not in at:
                    continue
                f = self.made[g]
                p = np.array([r["at"] + r["out"] * r["mm"] for r in rows])
                uv, h = f.chart(p)
                R = f.rows(uv)
                L = np.ones(len(p)) if first and turn == 0 else np.linalg.norm(f.slope(p), axis=1)
                sd = np.array([r["sure"] for r in rows])
                off = (h - R @ self.c[at[g]]) / L / sd
                wide = max(3.0, 12.0 - 3 * turn) if first else 3.0
                wide = np.where([bool(r.get("agreed")) for r in rows], 40.0, wide)  # several photos said the same. That it lies far from the lines is no reason to doubt it, that is what it was asked for
                w = 0.4 / (1 + (0 if first and turn == 0 else 1) * (off / wide) ** 2) ** 2 / (L * sd) ** 2
                A[at[g], at[g]] += R.T @ (R * w[:, None])
                b[at[g]] += R.T @ (w * h)
            for g, D in self.crown.items():  # a roof is pressed and a pane is bent to one bowl. Whatever the photos seem to say, it never hollows
                hollow = D[D @ self.c[at[g]] > 0]
                if g in at and len(hollow):
                    A[at[g], at[g]] += hollow.T @ hollow / 0.02**2
            # where no crease lies between two sheets, the way across is the same on both sides
            for g, ii in by.items():
                p = now[ii]
                up, du, dv, Ru, Rv = self.made[g].lean(p)
                lean[g] = {i: (up[k], du[k], dv[k], Ru[k], Rv[k]) for k, i in enumerate(ii)}
            for i, v in enumerate(lines):
                two = self.of[v]
                loose = 1 - self.edge.get(v, 0.0)
                if len(two) < 2 or loose < 0.02 and v not in self.bend:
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
                    told = self.bend.get(v)
                    if told:
                        ng, nh, d = (told[3], told[4], told[2]) if a_ == told[0] else (told[4], told[3], -told[2])
                        for x, out in enumerate((ng, nh)):
                            if full[x] @ out < 0:
                                full[x], J[x] = -full[x], -J[x]
                        full[0], J[0] = swing(full[0], d, told[5], J[0])
                    elif full[0] @ full[1] < 0:  # two charts may count outwards the opposite way
                        full[1], J[1] = -full[1], -J[1]
                    if full[0] @ full[1] < 0.2:
                        continue
                    w = 1 / np.radians(TURN * (READ / TURN) ** min(self.small.get(a_, 0.0), self.small.get(b_, 0.0))) ** 2 / 3 if told else loose**2 / np.radians(0.25) ** 2 / 3
                    r = full[0] - full[1] - J[0] @ self.c[at[a_]] + J[1] @ self.c[at[b_]]
                    A[at[a_], at[a_]] += w * J[0].T @ J[0]
                    A[at[b_], at[b_]] += w * J[1].T @ J[1]
                    x = -w * J[0].T @ J[1]
                    A[at[a_], at[b_]] += x
                    A[at[b_], at[a_]] += x.T
                    b[at[a_]] -= w * J[0].T @ r
                    b[at[b_]] += w * J[1].T @ r
            if self.mirrors and not (first and turn == 0):
                self.mirrored(at, A, b)
            if light and turn >= (1 if first else 0):
                self.shine(light, X, others, at, n, A, b, trust)
            try:
                z = splu(csc_matrix(A)).solve(b) if size > 3000 else cho_solve(cho_factor(A, check_finite=False), b, check_finite=False)  # a sheet knows only its own lines, so most of it is empty
            except (LinAlgError, RuntimeError):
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
            self.log[g] = dict(numbers=self.made[g].n0, calm=float(f"{self.soft[g]:.2g}"), gave=round(float(np.mean(self.give[g] < 0.5)), 2) if g in self.give else 0.0, panels=sorted({p for p, r in self.root.items() if r == g}), points=len(v), miss_mm=round(float(np.sqrt(np.mean(off**2))), 1), lines_moved_mm=round(float(np.sqrt(np.mean([self.d[k] @ self.d[k] for k in v]))) if v else 0.0, 1))
        return self

    def shine(self, light, X, others, at, n, A, b, trust):
        """What the photos say about the slope of each sheet. As in form.Mold, with the light of each photo solved along"""
        N = {}
        for s, g, i, m, (up, du, dv, Ru, Rv), _ in light:
            c = self.c[at[g]]
            N.setdefault(id(s), np.full((len(s.at), 3), np.nan))[i] = (up - (Ru @ c)[:, None] * du - (Rv @ c)[:, None] * dv) * m
        rows = {}
        for s, g, i, m, (up, du, dv, Ru, Rv), slow in light:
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
            parts.append((g, i, slow, -((t * du).sum(1)[:, None] * Ru + (t * dv).sum(1)[:, None] * Rv)))
        for s, parts, size, full in rows.values():  # every photo point speaks about one sheet, all of a photo share its light
            rough = max(s.s, 1.0 if getattr(s, "drawn", False) else 4.0)
            base = trust * s.k / rough**2
            k = s.A.shape[1]
            aid = np.zeros((len(s.at), k + (6 * len(parts) if DRIFT else 0)))
            aid[:, :k] = s.A
            C = np.zeros((aid.shape[1],) * 2)
            C[:k, :k] = (np.diag(AIDS) if getattr(s, "drawn", False) else np.eye(k) * 2e-3) * trust * len(s.at) / rough**2
            C[range(k, len(C)), range(k, len(C))] = 1 / max(DRIFT, 1e-9) ** 2
            if DRIFT:
                for j, (g, i, slow, L) in enumerate(parts):
                    aid[i, k + 6 * j : k + 6 * j + 6] = slow
            tail, sides = np.zeros(len(C)), []
            for g, i, slow, L in parts:
                w = base[i] * (1.0 if getattr(s, "drawn", False) else self.lit[g])
                r = s.r[i] + L @ self.c[at[g]]
                B = aid[i] * w[:, None]
                A[at[g], at[g]] += L.T @ (L * w[:, None])
                b[at[g]] += L.T @ (w * r)
                C += aid[i].T @ B
                tail += aid[i].T @ (w * r)
                sides.append((g, L.T @ B))
            C = np.linalg.inv(C)
            for g, LB in sides:
                b[at[g]] -= LB @ (C @ tail)
                for h, LC in sides:
                    A[at[g], at[h]] -= LB @ C @ LC.T

    def meet(self, p, names, flat=None, rounds=8, W=None):
        """Straight on to one sheet, or into the edge where two of them cross. Two sheets that hardly turn cross nowhere in particular: there the line keeps its place.

        W: how well the photos know each point, 3x3 per point in 1/mm². Then a point goes to the metal the way that nobody sees, along the lines of sight, and stays in its place in the pictures.
        Straight on to the metal is not that way, and where two sheets turn by ten degrees a third of a mm in one of them carries their crossing 2 mm aside: so the lines of a whole car left
        their places in the photos by a mm on average and by 7 at the worst, and every round of pulling lost again what it had won. The sheets take up the third of a mm, see iron.py"""
        p0, p = p, p.copy()
        forms = [self.made[g] for g in names]
        if W is not None:
            V = np.linalg.inv(W)
            loose = np.eye(len(forms)) * (0.05 if len(forms) == 1 else MEET_MM) ** 2
            for _ in range(rounds):
                last = p
                G = np.stack([f.slope(p) for f in forms], 1)
                if flat is not None:
                    G[flat, :, 1] = 0
                r = np.stack([f.off(p) for f in forms], 1) - np.einsum("nki,ni->nk", G, p - p0)
                H = np.einsum("nki,nij->nkj", G, V)
                p = p0 - np.einsum("nki,nk->ni", H, np.linalg.solve(np.einsum("nki,nli->nkl", H, G) + loose, r[..., None])[..., 0])
                if flat is not None:
                    p[flat, 1] = p0[flat, 1]
                if len(p) and np.abs(p - last).max() < 1e-4:
                    break
            return p
        for _ in range(rounds):
            last = p
            S = [f.slope(p) for f in forms]
            r = np.stack([f.off(p) for f in forms], 1)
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
                if g in getattr(self, "blend", {}):
                    q += self.blend[g](q)
                N[i], T[i] = s / L[:, None] * m, q * m
        return T, N

    def at_rest(self, g, X):
        """Where a sheet stands when nothing pulls: on the finished metal, bent along with the whole car. It has corners and crowns a flat rule would iron out,
        so only what leaves it costs anything"""
        f = self.made[g]
        if len(X) < 12:
            return None
        uv, h = f.chart(X)
        lo, hi = (np.array([t[3 if e == 0 else -4] for t in f.t]) for e in (0, 1))
        ok = ((uv > lo - 1) & (uv < hi + 1)).all(1)
        if ok.sum() < 12:
            return None
        R = f.rows(uv[ok])
        if not hasattr(f, "K"):
            f.K = f.energy()
        return np.linalg.solve(R.T @ R * 4 + f.K * 0.002 + np.eye(f.n0) * 1e-7, R.T @ h[ok] * 4)

    def stiff(self, g):
        f = self.made[g]
        if not hasattr(f, "K"):
            f.K = f.energy()
        K = (f.K if g not in self.give else f.uneven(self.give[g])) * self.soft[g] + np.eye(f.n0) * 1e-7
        return K if self.one_way.get(g) is None else K + self.one_way[g]

    def told(self, g):
        """What one sheet was told: rows, heights, how well each is known (mm² along the height), whose the points are, where, and which way is out"""
        f, on = self.made[g], [v for v in self.of if g in self.of[v] and v in self.real]
        far = lambda v: np.linalg.inv(self.W[v]) if v in self.W else np.eye(3) * (0.8**2 if v in self.fixed else 0.05**2 if v in self.given else 40.0**2)
        rows = [(self.P0[v], {n for n in self.real[v] if not n.startswith("F_")}, far(v)) for v in on]
        for a, b, t, X in (x[:4] for x in self.more.get(g, ())):
            rows.append((X, {n for n in self.real[a] & self.real[b] if not n.startswith("F_")}, (1 - t) * far(a) + t * far(b)))
        rows = [r for r in rows if r[1]]
        rows += [(r["at"] + r["out"] * r["mm"], {"~" + r["photo"]}, np.eye(3) * r["sure"] ** 2 * 2.5) for r in self.rim.get(g, ())]
        if len(rows) < 6:
            return None
        P, V = np.array([r[0] for r in rows]), np.array([r[2] for r in rows])
        uv, h = f.chart(P)
        R, G = f.rows(uv), f.slope(P)
        if self.rest.get(g) is not None:
            h = h - R @ self.rest[g]
        return R, h, np.einsum("ni,nij,nj->n", G, V, G) + 0.35**2, [r[1] for r in rows], P, G

    def weigh(self):
        """Sets every sheet as stiff as its lines say it is, before all are laid together"""
        for g, f in self.made.items():
            if not hasattr(f, "K"):
                f.K = f.energy()
            t = self.told(g)
            if t is not None:
                self.soft[g] = float(evidence(*t[:3], f.K)[0])
        return self

    def loosen(self, g, places, by=5.0):
        """Lets a sheet give way where it leaves its lines, and only there: around these places, [point, how badly 0..1]"""
        f = self.made[g]
        m = f.cells()
        p = np.array([x[0] for x in places])
        bad = np.array([x[1] for x in places])
        uv = f.chart(p)[0]
        wide = np.maximum(self.plan[g][2], 1.0) * 1.1 if g in self.plan else np.array([170.0, 170.0])
        d = ((m[:, None, :] - uv[None]) / wide) ** 2
        t = (np.exp(-d.sum(2) / 2) * bad).max(1)
        old = self.give.get(g, np.ones(len(m)))
        self.give[g] = old * by ** -np.clip(t * 1.15, 0, 1)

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

    def finer(self, limit=1.0, least=2e-4, gain=0.8):
        """The calmest sheet that still says what the lines say. It starts very calm. Where it leaves its lines it gets a little freer, step by step, but only
        around that place: one tight corner may not make a whole door soft. Where that does not help the lines contradict each other, and it is made calm
        again. True while something changed"""
        bad = defaultdict(list)
        for v, x in self.d.items():
            if v in self.W and v not in self.given and self.real.get(v) and any(not n.startswith(("F_", "C_")) for n in self.real[v]):
                for g in self.of[v]:
                    bad[g].append((self.P0[v], float(x @ self.W[v] @ x) / 4 if v in self.weighed else aside(self.W[v], x)))  # what is known by its own spread may lie two of them off
        for g, (p, r) in self.beyond().items():
            bad[g] += list(zip(p, ((r / 0.4) ** 2).tolist()))  # these lines are known, a sheet has to meet them
        for g, rows in self.rim.items():
            if g in self.made:
                p = np.array([r["at"] + r["out"] * r["mm"] for r in rows])
                f = self.made[g]
                r_ = f.off(p) / np.linalg.norm(f.slope(p), axis=1) / np.array([r["sure"] for r in rows])
                bad[g] += [(q, float(min(x * x / 4, 9.0))) for q, x in zip(p, r_)]
        for g, rows in self.mirrors.items():
            if g in self.made:
                N = self.made[g].slope(np.array([r["at"] for r in rows]))
                z = mirror.lifted(np.array([r["way"] for r in rows]), N / np.linalg.norm(N, axis=1)[:, None])[0]
                high = self.levels()
                off = [(high.get(r["name"], r["up"]) - y) / r["sure"] for r, y in zip(rows, z)]
                bad[g] += [(r["at"], float(min(x * x / 4, 9.0))) for r, x in zip(rows, off) if not (r["side"] == "over" and x <= 0 or r["side"] == "under" and x >= 0)]
        changed = False
        for g, rows in bad.items():
            r = np.array([x[1] for x in rows])
            off = max(float(np.sqrt(np.mean(r))), float(np.sqrt(np.percentile(r, 95))) / 2)
            if g in self.tried:
                old, before = self.tried.pop(g)
                if off > gain * before and not self.weighed:
                    self.give[g] = old
                    self.settled.add(g)
                    changed = True
                    continue
            if g in self.settled or off <= limit:
                continue
            places = [(p, float(np.clip(np.sqrt(q) / limit - 1.0, 0, 1))) for p, q in rows if q > limit**2]
            here = self.give.get(g, np.ones(1))
            if places and here.min() * self.soft[g] > least:
                self.tried[g] = (here.copy() if g in self.give else np.ones(len(self.made[g].cells())), off)
                self.loosen(g, places)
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
