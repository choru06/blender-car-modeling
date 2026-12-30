"""One continuous quad skin from a network of approved spatial curves. Host side, millimetres.

Patches share their boundary vertices, so there is never a seam to weld by eye. A single
bending solve runs across every soft boundary, which keeps neighbouring panels in one flow.
"""

from collections import defaultdict
from fnmatch import fnmatchcase
import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from quality import array, check
from together import balanced


class Path:
    """Arc-length access to one saved curve."""

    def __init__(self, name, points, closed=False):
        p = array(points, (None, 3), name)
        keep = np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-6]
        self.name, self.p, self.closed = name, p[keep], closed
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.p, axis=0), axis=1))]
        check(s[-1] > 1, name + ": collapsed curve")
        self.length, self.s = float(s[-1]), s / s[-1]

    def at(self, t):
        t = np.asarray(t, float)
        t = t % 1.0 if self.closed and np.any((t < 0) | (t > 1)) else np.clip(t, 0, 1)
        return np.stack([np.interp(t, self.s, x) for x in self.p.T], axis=-1)

    def near(self, q):
        a, d = self.p[:-1], np.diff(self.p, axis=0)
        u = np.clip(((q - a) * d).sum(1) / (d * d).sum(1), 0, 1)
        gap = np.linalg.norm(a + u[:, None] * d - q, axis=1)
        i = int(gap.argmin())
        return float(self.s[i] + u[i] * (self.s[i + 1] - self.s[i])), float(gap[i])


def station(curve, ref, curves):
    """A fraction, start, end, or @Other for the closest approach to another approved curve."""
    if isinstance(ref, (int, float)) and not isinstance(ref, bool):
        check(0 <= ref <= 1, f"{curve.name}: station outside 0..1")
        return float(ref), 0.0
    if ref in ("start", "end"):
        return float(ref == "end"), 0.0
    check(isinstance(ref, str) and ref.startswith("@"), f"{curve.name}: use 0..1, start, end or @Curve")
    name, _, end = ref[1:].partition(":")
    check(name in curves, f"{curve.name}: unknown curve {name}")
    other = curves[name]
    if end:
        check(end in ("start", "end"), f"{ref}: use :start or :end")
        return curve.near(other.at(float(end == "end")))
    d, _ = cKDTree(other.p).query(curve.p)
    q = other.at(other.near(curve.p[int(d.argmin())])[0])
    return curve.near(q)


def spots(ref, curves):
    """A node written as Curve@station, for example Sill@0.4 or Roof@end or Belt@@Pillar."""
    if not isinstance(ref, str):
        return array(ref, (3,), "bridge node")
    name, _, where = ref.partition("@")
    check(name in curves, f"Unknown node curve {name}")
    try:
        where = float(where)
    except ValueError:
        pass
    return curves[name].at(station(curves[name], where, curves)[0])


def arches(patches, curves):
    """Expand an arch into three patches whose rows follow the wheel opening.

    A plain four-sided patch would put the foot of the arch in the middle of a side and
    squash its quads. The two inner edges are free, they only set the flow.
    """
    out = []
    for p in patches:
        if "arch" not in p:
            out.append(p)
            continue
        check(
            not {"front", "rear", "top", "sill"} - set(p) and "sides" not in p,
            p["id"] + ": an arch needs arch, front, rear, top and sill curves",
        )
        arch, front, rear, top, sill = (p[k] for k in ("arch", "front", "rear", "top", "sill"))
        for n in (arch, front, rear, top, sill):
            check(n in curves, f"{p['id']}: unknown curve {n}")
        # The arch may run either way in the file. Its front foot is nearest the front column.
        near = [curves[front].near(curves[arch].at(t))[1] for t in (0.0, 1.0)]
        a, b = ("start", "end") if near[0] <= near[1] else ("end", "start")
        lo, hi = p.get("split", [0.3, 0.7])
        check(0.05 < lo < hi < 0.95, p["id"] + ": split must be two increasing arch fractions")
        ta, tb = (lo, hi) if a == "start" else (1 - lo, 1 - hi)

        def leg(col, foot, t, arch=arch, top=top, sill=sill):
            return [
                dict(curve=sill, span=[f"@{col}", f"@{arch}:{foot}"]),
                dict(curve=arch, span=[foot, t]),
                dict(bridge=[f"{arch}@{t}", f"{col}@@{top}"]),
                dict(curve=col, span=[f"@{top}", f"@{sill}"]),
            ]

        out.append(dict(id=p["id"] + ".front", sides=leg(front, a, ta)))
        out.append(dict(id=p["id"] + ".rear", sides=leg(rear, b, tb)))
        crown = [
            dict(curve=arch, span=[ta, tb]),
            dict(bridge=[f"{arch}@{tb}", f"{rear}@@{top}"]),
            dict(curve=top, span=[f"@{rear}", f"@{front}"]),
            dict(bridge=[f"{front}@@{top}", f"{arch}@{ta}"]),
        ]
        out.append(dict(id=p["id"] + ".top", sides=crown))
    return out


def resolve(patches, curves):
    """Turn every side into directed pieces with exact ends."""
    out = []
    names = set()
    for patch in patches:
        pid = patch["id"]
        check(pid not in names, "Repeated patch " + pid)
        names.add(pid)
        check(len(patch["sides"]) == 4, pid + ": a patch needs exactly four sides in order")
        sides = []
        for k, side in enumerate(patch["sides"]):
            pieces = []
            for raw in side if isinstance(side, list) else [side]:
                if "bridge" in raw:
                    a, b = (spots(r, curves) for r in raw["bridge"])
                    via = array(raw["via_mm"], (None, 3), pid + " via") if raw.get("via_mm") else np.empty((0, 3))
                    pts = np.vstack([a, via, b])
                    if len(via):
                        # A smooth curve through the declared points, sampled densely.
                        from scipy.interpolate import CubicSpline

                        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
                        pts = CubicSpline(s, pts)(np.linspace(0, s[-1], 129))
                    label = "bridge:" + pid + ":" + str(k)
                    path = Path(label, pts)
                    pieces.append(dict(path=path, a=0.0, b=1.0, bridge=True, free=not len(via)))
                    continue
                check(raw["curve"] in curves, f"{pid}: {raw['curve']} is not in the approved file")
                path = curves[raw["curve"]]
                ends = [station(path, r, curves)[0] for r in raw.get("span", ["start", "end"])]
                check(abs(ends[0] - ends[1]) * path.length > 1, f"{pid}: empty span on {path.name}")
                pieces.append(dict(path=path, a=ends[0], b=ends[1], bridge=False, free=False))
            sides.append(pieces)
        out.append(dict(id=pid, sides=sides))
    return out


def orient(patch, snap):
    """Chain the pieces head to tail. Curves may run either way in the source file."""
    flat = [(k, p) for k, side in enumerate(patch["sides"]) for p in side]
    ends = lambda p: (p["path"].at(p["a"]), p["path"].at(p["b"]))
    best = None
    for flip in (False, True):
        chain, gaps = [], []
        a, b = ends(flat[0][1])
        chain.append(flip)
        tail = a if flip else b
        for _, p in flat[1:]:
            a, b = ends(p)
            rev = np.linalg.norm(tail - b) < np.linalg.norm(tail - a)
            gaps.append(np.linalg.norm(tail - (b if rev else a)))
            chain.append(rev)
            tail = a if rev else b
        head = ends(flat[0][1])[1 if flip else 0]
        gaps.append(np.linalg.norm(tail - head))
        if best is None or max(gaps) < max(best[1]):
            best = chain, gaps
    chain, gaps = best
    worst = int(np.argmax(gaps))
    follow = flat[(worst + 1) % len(flat)][1]["path"].name
    check(
        max(gaps) <= snap,
        f"{patch['id']}: {flat[worst][1]['path'].name} and {follow} are {max(gaps):.1f} mm apart."
        " Fix the span or the curve instead of raising snap_mm.",
    )
    for (_, p), rev in zip(flat, chain):
        if rev:
            p["a"], p["b"] = p["b"], p["a"]
    return float(max(gaps))


class Nodes:
    def __init__(self, tol):
        self.tol, self.sum, self.n = tol, [], []

    def add(self, q):
        for i, (s, n) in enumerate(zip(self.sum, self.n)):
            if np.linalg.norm(s / n - q) <= self.tol:
                self.sum[i], self.n[i] = s + q, n + 1
                return i
        self.sum.append(np.array(q, float))
        self.n.append(1)
        return len(self.n) - 1

    def xyz(self):
        return np.array([s / n for s, n in zip(self.sum, self.n)])


def split(patches, tol):
    """Two patches may share only part of a curve. Cut both at every node lying on it."""
    nodes = Nodes(tol)
    pieces = [p for patch in patches for side in patch["sides"] for p in side]
    for p in pieces:
        p["ends"] = nodes.add(p["path"].at(p["a"])), nodes.add(p["path"].at(p["b"]))
    xyz = nodes.xyz()
    beside = set()  # (line, corner): two lines leave a corner of a panel close together. The next corner on the one is near the other and still not on it. Cut there, both would have the same first piece
    for patch in patches:
        flat = [p for side in patch["sides"] for p in side]
        for p, q in zip(flat, flat[1:] + flat[:1]):
            for a, b in ((p, q), (q, p)):
                if a["path"].name != b["path"].name and len(set(a["ends"]) - set(b["ends"])) == 1:
                    i = (set(a["ends"]) - set(b["ends"])).pop()
                    if 0.5 < b["path"].near(xyz[i])[1] <= tol:
                        beside.add((b["path"].name, i))
    for patch in patches:
        for k, side in enumerate(patch["sides"]):
            done = []
            for p in side:
                lo, hi = sorted((p["a"], p["b"]))
                cuts = []
                for i, q in enumerate(xyz):
                    if i in p["ends"] or (p["path"].name, i) in beside:
                        continue
                    t, gap = p["path"].near(q)
                    if gap <= tol and lo + 1e-6 < t < hi - 1e-6:
                        cuts.append((t, i))
                cuts.sort(reverse=p["a"] > p["b"])
                marks = [(p["a"], p["ends"][0]), *cuts, (p["b"], p["ends"][1])]
                for (a, i), (b, j) in zip(marks[:-1], marks[1:]):
                    if i != j:
                        done.append(dict(p, a=a, b=b, ends=(i, j)))
            check(done, f"{patch['id']}: side {k + 1} collapsed below the snap distance")
            patch["sides"][k] = done
    return xyz


def edges(patches, tol):
    """Identify pieces that are the same physical edge, including retraced duplicates."""
    table = defaultdict(list)
    rows = []
    for patch in patches:
        for side in patch["sides"]:
            for p in side:
                key = tuple(sorted(p["ends"]))
                t = np.linspace(p["a"], p["b"], 9)
                pts = p["path"].at(t if p["ends"][0] == key[0] else t[::-1])
                for i in table[key]:
                    if np.linalg.norm(rows[i]["probe"] - pts, axis=1).max() <= 3 * tol:
                        p["edge"] = i
                        rows[i]["users"].append(patch["id"])
                        rows[i]["bridge"] &= p["bridge"]
                        rows[i]["free"] &= p["free"]
                        rows[i]["names"].add(p["path"].name)
                        break
                else:
                    p["edge"] = len(rows)
                    table[key].append(len(rows))
                    span = (p["a"], p["b"]) if p["ends"][0] == key[0] else (p["b"], p["a"])
                    rows.append(
                        dict(ends=key, probe=pts, path=p["path"], span=span, bridge=p["bridge"], free=p["free"],
                             names={p["path"].name}, users=[patch["id"]],
                             length=abs(p["b"] - p["a"]) * p["path"].length)
                    )  # fmt: skip
    for r in rows:
        check(len(r["users"]) <= 2, f"{sorted(r['names'])}: more than two patches share this edge, {', '.join(map(str, r['users']))} near {np.round(r['probe'].mean(0)).astype(int).tolist()}. Two corners there have fallen together")
    return rows


STARVE = 4.0


def allocate(patches, rows, size, ideal=None, fixed=None, least=None, twins=(), agree=2.5, wanted=None, sums=()):
    """Smallest change from the ideal spacing that gives every patch equal opposite sides.

    twins: rows on both sides of a gap. They get the same count where that costs little, and their own where it would spoil the net.
    wanted: {row: count} where the other side of the gap is a part that is finished already
    sums: [(rows, count)] pieces of one line that together get this many squares"""
    twins = [*twins, *((k, -int(c)) for k, c in (wanted or {}).items())]  # a negative partner is a plain number
    n, extra = len(rows), len(twins)
    ideal = np.array([max(1.0, r["length"] / size) for r in rows]) if ideal is None else ideal
    # x = [count, deviation]. Relative deviation keeps short edges from being starved.
    A, lo, hi, level_of = [], [], [], {}
    for patch in patches:
        for i in (0, 1):
            row, level_of[len(A)] = np.zeros(2 * n + extra), str(patch["id"])
            for p in patch["sides"][i]:
                row[p["edge"]] += 1
            for p in patch["sides"][i + 2]:
                row[p["edge"]] -= 1
            A.append(row)
            lo.append(0)
            hi.append(0)
            count = (fixed or {}).get((patch["id"], i))
            if count:
                row = np.zeros(2 * n + extra)
                for p in patch["sides"][i]:
                    row[p["edge"]] += 1
                A.append(row)
                lo.append(count)
                hi.append(count)
    for ks, count in sums:
        row = np.zeros(2 * n + extra)
        row[list(ks)] = 1
        A.append(row)
        lo.append(count)
        hi.append(count)
    for k in range(n):
        for sign in (1, -1):
            row = np.zeros(2 * n + extra)
            # Too few quads leave a bulge between correct vertices. Too many only cost a little.
            row[k], row[n + k] = sign, -1 if sign > 0 else -1 / STARVE
            A.append(row)
            lo.append(-np.inf)
            hi.append(sign * ideal[k])
    for k, (a, b) in enumerate(twins):
        for sign in (1, -1):
            row = np.zeros(2 * n + extra)
            row[a], row[2 * n + k] = sign, -1 if b >= 0 or sign > 0 else -1 / 3  # a point too few cuts across a bend its neighbour follows, one too many does no harm
            if b >= 0:
                row[b] = -sign
            A.append(row)
            lo.append(-np.inf)
            hi.append(0 if b >= 0 else -sign * b)
    apart = np.array([(1 if b >= 0 else 1.6) * agree / min(ideal[a], ideal[b] if b >= 0 else max(-b, 1)) for a, b in twins])
    found = milp(
        np.r_[np.zeros(n), 1 / ideal, apart],
        constraints=LinearConstraint(sparse.csr_matrix(np.array(A)), lo, hi),
        integrality=np.r_[np.ones(n), np.zeros(n + extra)],
        bounds=Bounds(np.r_[np.ones(n) if least is None else least, np.zeros(n + extra)], np.r_[np.full(n, 400), np.full(n + extra, np.inf)]),
        options=dict(time_limit=20),
    )
    if found.x is None:  # which panels ask for what cannot be? Those that have to give way for the rest to work out
        M, level = np.array(A), [r for r in range(len(A)) if lo[r] == hi[r] == 0]
        slack = np.zeros((len(A), 2 * len(level)))
        for k, r in enumerate(level):
            slack[r, 2 * k], slack[r, 2 * k + 1] = 1, -1
        ease = milp(
            np.r_[np.zeros(M.shape[1]), np.ones(slack.shape[1])],
            constraints=LinearConstraint(sparse.csr_matrix(np.hstack([M, slack])), lo, hi),
            integrality=np.r_[np.ones(n), np.zeros(M.shape[1] - n + slack.shape[1])],
            bounds=Bounds(np.r_[np.ones(n) if least is None else least, np.zeros(n + extra + slack.shape[1])], np.r_[np.full(n, 400), np.full(n + extra + slack.shape[1], np.inf)]),
            options=dict(time_limit=20),
        )
        who = sorted({level_of[r] for k, r in enumerate(level) if r in level_of and ease.x is not None and ease.x[M.shape[1] + 2 * k : M.shape[1] + 2 * k + 2].sum() > 0.5})
        check(False, "Opposite patch sides cannot be matched" + (": " + ", ".join(who) if who else "") + ". Split a triangular patch into quads or change rows.")
    return np.rint(found.x[:n]).astype(int)


def grade(rows, counts, quads, chain, n):
    """Even out quad spacing where one edge continues into the next.

    Subdivision assumes even knots. A sudden change of quad width ripples the reflection even
    when every vertex is exactly in place.
    """
    topo = Topology(quads, n)
    step = [r["length"] / c for r, c in zip(rows, counts)]
    first = {}
    for k, ids in enumerate(chain):
        first[ids[0], ids[1]] = k
        first[ids[-1], ids[-2]] = k
    ends = [[h, h] for h in step]
    for v in {i for ids in chain for i in (ids[0], ids[-1])}:
        for a, b in topo.through(v):
            i, j = first.get((v, a)), first.get((v, b))
            if i is not None and j is not None:
                h = np.sqrt(step[i] * step[j])
                for m, x in ((i, a), (j, b)):
                    at = 0 if (chain[m][0], chain[m][1]) == (v, x) else 1
                    ends[m][at] = float(np.clip(h, step[m] * 0.55, step[m] * 1.8))
    out = []
    for c, h, (h0, h1) in zip(counts, step, ends):
        x = np.linspace(0, 1, c + 1)
        d0, d1 = h0 / h, h1 / h
        out.append(x * (1 - x) ** 2 * d0 + x * x * (3 - 2 * x) + x * x * (x - 1) * d1)
    return out


def mesh(patches, rows, counts, corners, spread=None):
    """Coons surfaces on shared vertices. Returns points, quads and what each vertex lies on."""
    pts = list(corners)
    chain = []
    for k, (r, n) in enumerate(zip(rows, counts)):
        x = np.linspace(0, 1, n + 1) if spread is None else spread[k]
        t = r["span"][0] + x * (r["span"][1] - r["span"][0])
        q = r["path"].at(t)
        # Blend the few-millimetre corner snap along the edge.
        w = np.linspace(0, 1, n + 1)[:, None]
        q = q + (1 - w) * (corners[r["ends"][0]] - q[0]) + w * (corners[r["ends"][1]] - q[-1])
        ids = [r["ends"][0], *range(len(pts), len(pts) + n - 1), r["ends"][1]]
        pts.extend(q[1:-1])
        chain.append(ids)
    quads, owner = [], []
    for patch in patches:
        ring = []
        for side in patch["sides"]:
            ids = []
            for p in side:
                c = chain[p["edge"]]
                c = c if c[0] == p["ends"][0] else c[::-1]
                ids.extend(c if not ids else c[1:])
            ring.append(ids)
        for k in range(4):
            check(ring[k][-1] == ring[(k + 1) % 4][0], patch["id"] + ": sides do not close")
        s0, s1, s2, s3 = ring[0], ring[1], ring[2][::-1], ring[3][::-1]
        m, n = len(s1), len(s0)
        P = np.array([pts[i] for i in s0]), np.array([pts[i] for i in s2])
        Q = np.array([pts[i] for i in s3]), np.array([pts[i] for i in s1])
        grid = np.empty((m, n), int)
        grid[0], grid[-1], grid[:, 0], grid[:, -1] = s0, s2, s3, s1
        # Follow the spacing of the sides, so inner rows continue the same rhythm.
        along = lambda c: np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
        fu, gu, fv, gv = (along(c) / along(c)[-1] for c in (*P, *Q))
        i, j = np.linspace(0, 1, m)[:, None], np.linspace(0, 1, n)[None]
        u, v = fu[None] * (1 - i) + gu[None] * i, fv[:, None] * (1 - j) + gv[:, None] * j
        u, v = u[..., None], v[..., None]
        X = (1 - v) * P[0][None] + v * P[1][None] + (1 - u) * Q[0][:, None] + u * Q[1][:, None]
        X = X - (
            (1 - u) * (1 - v) * P[0][0] + u * (1 - v) * P[0][-1] + (1 - u) * v * P[1][0] + u * v * P[1][-1]
        )
        for i in range(1, m - 1):
            for j in range(1, n - 1):
                grid[i, j] = len(pts)
                pts.append(X[i, j])
        for i in range(m - 1):
            for j in range(n - 1):
                quads.append((grid[i, j], grid[i, j + 1], grid[i + 1, j + 1], grid[i + 1, j]))
                owner.append(patch["id"])
    return np.array(pts), np.array(quads), chain, owner


def unify(quads, owner=None):
    """Give all faces one winding across shared edges."""
    quads = quads.copy()
    by = defaultdict(list)
    for f, q in enumerate(quads):
        for k in range(4):
            by[tuple(sorted((q[k], q[(k + 1) % 4])))].append(f)
    seen = np.zeros(len(quads), bool)

    def direction(q, e):
        k = list(q).index(e[0])
        return q[(k + 1) % 4] == e[1]

    for start in range(len(quads)):
        if seen[start]:
            continue
        seen[start] = True
        stack = [start]
        while stack:
            f = stack.pop()
            for k in range(4):
                e = tuple(sorted((quads[f][k], quads[f][(k + 1) % 4])))
                for g in by[e]:
                    same = g != f and direction(quads[f], e) == direction(quads[g], e)
                    if not seen[g]:
                        if same:
                            quads[g] = quads[g][::-1]
                        seen[g] = True
                        stack.append(g)
                    elif same and len(by[e]) == 2:
                        who = "" if owner is None else f" near {owner[f]} and {owner[g]}"
                        shut = len(set(quads[f])) < 4 or len(set(quads[g])) < 4
                        check(False, f"No room{who}: two sides of the panel come together there. Move its lines apart." if shut else f"The patches form a one-sided strip{who}. Check the side order.")
    return quads


def mirror(pts, quads, owner, tags, tol, whole=True):
    """Weld at the measured center plane. Anything close but not on it is reported, not moved."""
    count = defaultdict(int)
    for q in quads:
        for k in range(4):
            count[tuple(sorted((q[k], q[(k + 1) % 4])))] += 1
    rim = {i for e, n in count.items() if n == 1 for i in e}
    middle = np.array([i in rim and abs(p[1]) <= tol for i, p in enumerate(pts)])
    check(middle.any() or not whole, "No patch side lies on the center plane. Use a center section curve or mirror false.")
    pts = pts.copy()
    shift = float(np.abs(pts[middle, 1]).max()) if middle.any() else 0.0
    pts[middle, 1] = 0
    side = np.sign(np.median(pts[~middle, 1]))
    check(
        np.all(pts[~middle, 1] * side > -tol),
        "A half patch crosses the center plane. Use only one physical side with mirror true.",
    )
    other = np.arange(len(pts))
    free = np.flatnonzero(~middle)
    other[free] = len(pts) + np.arange(len(free))
    pts = np.vstack([pts, pts[free] * [1, -1, 1]])
    # Keep the first corner. Otherwise the two halves split their quads along different diagonals,
    # and a door that cuts cleanly on one side fails on the other.
    quads = np.vstack([quads, other[quads][:, [0, 3, 2, 1]]])
    tags = {**tags, **{int(other[i]): t for i, t in tags.items()}}
    return pts, quads, owner + [o + "~" for o in owner], tags, other, shift


class Topology:
    def __init__(self, quads, n, creases=()):
        self.n, self.quads = n, quads
        faces = defaultdict(list)
        for f, q in enumerate(quads):
            for k in range(4):
                faces[tuple(sorted((int(q[k]), int(q[(k + 1) % 4]))))].append(f)
        self.faces = faces
        self.border = {e for e, f in faces.items() if len(f) == 1}
        self.bad = [e for e, f in faces.items() if len(f) > 2]
        self.sharp = {tuple(sorted(e)) for e in creases} | self.border
        self.nbr, self.vf = defaultdict(list), defaultdict(list)
        for a, b in faces:
            self.nbr[a].append(b)
            self.nbr[b].append(a)
        for f, q in enumerate(quads):
            for v in q:
                self.vf[int(v)].append(f)
        self.strength = {}  # edges missing here are fully sharp
        self.line = defaultdict(list)
        for a, b in self.sharp:
            self.line[a].append(b)
            self.line[b].append(a)

    def through(self, v):
        """Opposite edge pairs at a regular vertex, skipping any pair that crosses a crease."""
        fs, ring = self.vf[v], self.nbr[v]
        if len(ring) == 4 and len(fs) == 4 and len(set(ring)) == 4:
            seen, pairs = set(), []
            for a in ring:
                if a in seen:
                    continue
                touch = {x for f in fs if a in self.quads[f] for x in self.quads[f]}
                b = [x for x in ring if x != a and x not in touch]
                if len(b) != 1:
                    return []
                seen |= {a, b[0]}
                pairs.append((a, b[0]))
            sharp = set(self.line[v])
            return [p for p in pairs if not sharp or set(p) <= sharp or not sharp & (set(ring) - set(p))]
        return []


def normals(pts, quads):
    a, b = pts[quads[:, 2]] - pts[quads[:, 0]], pts[quads[:, 3]] - pts[quads[:, 1]]
    f = np.stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1], a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2], a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], 1)
    at = np.asarray(quads)[:, :4].T.ravel()
    n = np.stack([np.bincount(at, np.tile(c, 4), len(pts)) for c in f.T], 1)
    return n / np.maximum(np.sqrt(np.einsum("ij,ij->i", n, n)), 1e-12)[:, None]


def triangles(quads):
    return np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])


def project(points, pts, quads, reach=24):
    """Closest point on the split quads. Returns distance, signed normal offset and weights."""
    tri = triangles(quads)
    T = pts[tri]
    tree = cKDTree(T.mean(1))
    _, near = tree.query(points, k=min(reach, len(tri)))
    near = np.atleast_2d(near)
    a, b, c = (T[near][:, :, i] for i in range(3))
    p = points[:, None]
    ab, ac = b - a, c - a
    n = np.cross(ab, ac)
    nn = np.maximum((n * n).sum(-1), 1e-12)
    v = (np.cross(p - a, ac) * n).sum(-1) / nn
    w = (np.cross(ab, p - a) * n).sum(-1) / nn
    inside = (v >= 0) & (w >= 0) & (v + w <= 1)
    best = np.full(near.shape, np.inf)
    bv, bw = v.copy(), w.copy()
    q = a + v[..., None] * ab + w[..., None] * ac
    best = np.where(inside, np.linalg.norm(p - q, axis=-1), np.inf)
    for s, e, code in ((a, b, 0), (a, c, 1), (b, c, 2)):
        d = e - s
        t = np.clip(((p - s) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-12), 0, 1)
        g = np.linalg.norm(p - s - t[..., None] * d, axis=-1)
        use = g < best
        best = np.where(use, g, best)
        bv = np.where(use, (t, 0 * t, 1 - t)[code], bv)
        bw = np.where(use, (0 * t, t, t)[code], bw)
    j = best.argmin(1)
    i = np.arange(len(points))
    f = near[i, j]
    v, w = bv[i, j], bw[i, j]
    bary = np.stack([1 - v - w, v, w], 1)
    foot = (T[f] * bary[..., None]).sum(1)
    unit = n[i, j] / np.sqrt(nn[i, j])[:, None]
    return dict(distance=best[i, j], signed=((points - foot) * unit).sum(1), ids=tri[f], bary=bary, normal=unit)


def frame(n):
    a = np.eye(3)[int(np.argmin(np.abs(n)))]
    e = np.cross(n, a)
    e /= np.linalg.norm(e)
    return np.stack([e, np.cross(n, e)])


def curvature(topo, pts, nrm, calm=600.0, plate=1.0):
    """Rows for the curvature of the skin and for its change between neighbours.

    Each vertex fits a small quadratic patch in its own tangent plane. A grid line that merely
    turns sideways, as rows do beside a wheel opening, is therefore not mistaken for a bend.
    The unknown is one step along each vertex normal.
    """
    r, c, w, rhs = [], [], [], []
    local = {}
    for v in range(topo.n):
        near = {int(x) for f in topo.vf[v] for x in topo.quads[f]}
        if topo.line[v]:
            # A fold may turn. An opening may not, its rim must stay as calm as the field, so a
            # border vertex looks two rows inward.
            if any(tuple(sorted((v, x))) not in topo.border for x in topo.line[v]):
                continue
            near |= {int(x) for u in near if not topo.line[u] for f in topo.vf[u] for x in topo.quads[f]}
        ids = sorted(near - {v})
        F = frame(nrm[v])
        d = pts[ids] - pts[v]
        x, y = d @ F[0], d @ F[1]
        size = np.sqrt(np.mean(x * x + y * y))
        a, b = x / size, y / size
        W = 1 / np.sqrt(0.15 + a * a + b * b)
        A = np.stack([a, b, a * a / 2, a * b, b * b / 2], 1) * W[:, None]
        if len(ids) < 5 or np.linalg.cond(A) > 1e4:
            continue
        G = (np.linalg.pinv(A)[2:] * W) / size**2
        gain = np.c_[G * (nrm[ids] @ nrm[v]), -G.sum(1)]
        area = sum(
            0.125 * np.linalg.norm(np.cross(pts[q[2]] - pts[q[0]], pts[q[3]] - pts[q[1]]))
            for q in topo.quads[topo.vf[v]]
        )
        local[v] = (np.r_[ids, v], gain, G @ (d @ nrm[v]), F, area)
    k = 0
    norm = np.array([1, np.sqrt(2), 1])
    for v, (ids, G, k0, F, area) in local.items():
        f = norm * np.sqrt(area) * plate * 1000
        for m in range(3):
            r.extend([k] * len(ids))
            c.extend(ids)
            w.extend(G[m] * f[m])
            rhs.append(-k0[m] * f[m])
            k += 1
    for a, b in topo.faces:
        if a not in local or b not in local:
            continue
        ia, Ga, ka, Fa, Aa = local[a]
        ib, Gb, kb, Fb, Ab = local[b]
        # Turn the neighbour's tangent frame into this one before comparing the two tensors.
        R = Fa @ Fb.T
        u, _, vt = np.linalg.svd(R)
        R = u @ vt
        T = np.array([
            [R[0, 0] ** 2, 2 * R[0, 0] * R[0, 1], R[0, 1] ** 2],
            [R[0, 0] * R[1, 0], R[0, 0] * R[1, 1] + R[0, 1] * R[1, 0], R[0, 1] * R[1, 1]],
            [R[1, 0] ** 2, 2 * R[1, 0] * R[1, 1], R[1, 1] ** 2],
        ])  # fmt: skip
        f = norm * np.sqrt((Aa + Ab) / 4) * calm / np.linalg.norm(pts[a] - pts[b]) * 1000
        for m in range(3):
            r.extend([k] * (len(ia) + len(ib)))
            c.extend(ia)
            c.extend(ib)
            w.extend(Ga[m] * f[m])
            w.extend(-(T[m] @ Gb) * f[m])
            rhs.append((T[m] @ kb - ka[m]) * f[m])
            k += 1
    return sparse.csr_matrix((w, (r, c)), shape=(k, topo.n)), np.array(rhs)


def fair(topo, pts, fixed, samples, rounds=6, loose=(), relax=0.0):
    """Calmest skin through the exact edges, near the inner guides and through the sections.

    Loose vertices lie on inner guides. Measured curves carry a few millimetres of noise, and
    a skin that repeats that noise shows it as wobbling reflections. They may leave their
    curve by at most relax, and only as far as this makes the whole surface calmer.
    """
    start, out = pts, pts.copy()
    fixed, loose = np.asarray(fixed, int), np.asarray(loose, int)
    if relax <= 0:
        fixed, loose = np.union1d(fixed, loose).astype(int), loose[:0]
    free = np.setdiff1d(np.arange(topo.n), fixed)
    if not len(free):
        return pts
    for step in range(rounds):
        nrm = normals(out, topo.quads)
        A, b = curvature(topo, out, nrm)
        E, g = (A.T @ A).tocsr(), A.T @ b
        scale = float(np.median(E.diagonal()[free]))
        E = E + sparse.identity(topo.n) * scale * 1e-7
        if len(samples):
            hit = project(samples, out, topo.quads)
            # A section beside an opening must not be dragged onto its rim.
            use = hit["distance"] < (250 if step == 0 else 120)
            n, ids, bary = hit["normal"][use], hit["ids"][use], hit["bary"][use]
            m = len(ids)
            vals = bary * np.einsum("ij,ikj->ik", n, nrm[ids])
            C = sparse.csr_matrix(
                (vals.ravel(), (np.repeat(np.arange(m), 3), ids.ravel())), shape=(m, topo.n)
            )
            gap = ((samples[use] - (out[ids] * bary[..., None]).sum(1)) * n).sum(1)
            E, g = E + C.T @ C * scale * 0.5, g + C.T @ gap * scale * 0.5
        E = E.tocsr()

        def move(hold, E=E, g=g, nrm=nrm, out=out):
            if not len(loose):
                return out + _step(E, g, free)[:, None] * nrm
            spring = np.zeros(topo.n)
            spring[loose] = scale * hold
            back = ((start - out) * nrm).sum(1)
            return out + _step(E + sparse.diags(spring), g + spring * back, free)[:, None] * nrm

        best = None
        if len(loose):
            lo, hi = -5.0, 3.0
            for _ in range(8):
                mid = (lo + hi) / 2
                trial = move(10**mid)
                off = np.abs(((trial - start)[loose] * nrm[loose]).sum(1)).max()
                if off <= relax:
                    best, hi = trial, mid
                else:
                    lo = mid
        out = best if best is not None else move(1e4)
    return out


def _step(E, g, free):
    x = np.zeros(E.shape[0])
    x[free] = balanced(E.tocsr()[free][:, free]).solve(g[free])
    return x


def _fading(topo, v):
    """Limit of one vertex when some of its edges are only partly creased.
    Each round of subdivision uses up one unit of sharpness, so the ring is followed until none is left."""
    ring, fs = topo.nbr[v], topo.vf[v]
    ids = {v: 0}
    faces = []
    for f in fs:
        q = [int(x) for x in topo.quads[f]]
        k = q.index(v)
        faces.append((q[(k + 1) % 4], q[(k + 2) % 4], q[(k + 3) % 4]))
    for x in [*ring, *(d for _, d, _ in faces)]:
        ids.setdefault(int(x), len(ids))
    unit = np.eye(len(ids))
    centre, rim, far = unit[0], {x: unit[ids[x]] for x in ring}, [unit[ids[d]] for _, d, _ in faces]
    sharp = {}
    for x in ring:
        e = tuple(sorted((v, int(x))))
        w = topo.strength.get(e, 1.0) if e in topo.sharp else 0.0
        sharp[x] = np.inf if w >= 1 or e in topo.border else 10 * w * w  # Blender's own scale
    n = len(ring)

    def rule(line, plain):
        if len(line) < 2:
            return plain
        return (6 * centre + rim[line[0]] + rim[line[1]]) / 8 if len(line) == 2 else centre

    # The end of a crease inside a panel has no closed formula either. It settles after a few rounds.
    left = 24 if sum(s > 0 for s in sharp.values()) == 1 else 0
    while left > 0 or any(0 < s < np.inf for s in sharp.values()):
        left -= 1
        mid = [(centre + rim[a] + d + rim[b]) / 4 for (a, _, b), d in zip(faces, far)]
        plain = centre
        if len(faces) == n:
            plain = ((n - 2) * centre + sum(rim.values()) / n + sum(mid) / n) / n
        after = {x: max(s - 1, 0) for x, s in sharp.items()}
        now, later = [x for x in ring if sharp[x] > 0], [x for x in ring if after[x] > 0]
        point = rule(now, plain)
        if len(now) != len(later):
            part = min(1.0, np.mean([sharp[x] for x in now if after[x] <= 0]))
            point = part * point + (1 - part) * rule(later, plain)
        edge = {}
        for x in ring:
            touch = [m for (a, _, b), m in zip(faces, mid) if x in (a, b)]
            middle = (centre + rim[x]) / 2
            smooth = (centre + rim[x] + sum(touch)) / 4 if len(touch) == 2 else middle
            part = min(1.0, sharp[x])
            edge[x] = part * middle + (1 - part) * smooth
        centre, rim, far, sharp = point, edge, mid, after
    line = [x for x in ring if sharp[x] > 0]
    if len(line) == 2:
        out = (4 * centre + rim[line[0]] + rim[line[1]]) / 6
    elif len(line) > 2:
        out = centre
    else:
        out = (n * n * centre + 4 * sum(rim.values()) + sum(far)) / (n * (n + 5))
    return {k: float(out[i]) for k, i in ids.items() if out[i]}


def limit_matrix(topo):
    """Catmull-Clark limit positions of the control vertices, with smooth creases and borders."""
    r, c, w = [], [], []
    soft = {v for e, s in topo.strength.items() if 0 < s < 1 for v in e}
    for v in range(topo.n):
        ring, fs, line = topo.nbr[v], topo.vf[v], topo.line[v]
        if (v in soft or len(line) == 1) and v not in topo.corner:
            row = _fading(topo, v)
        elif len(line) == 2 and not (v in topo.corner):
            row = {v: 4 / 6, line[0]: 1 / 6, line[1]: 1 / 6}
        elif line and len(line) != 1:
            row = {v: 1.0}
        else:
            n = len(ring)
            row = defaultdict(float)
            row[v] += n * n
            for x in ring:
                row[x] += 4
            for f in fs:
                q = list(topo.quads[f])
                row[int(q[(q.index(v) + 2) % 4])] += 1
            row = {k: x / (n * (n + 5)) for k, x in row.items()}
        for k, x in row.items():
            r.append(v)
            c.append(k)
            w.append(x)
    return sparse.csc_matrix((w, (r, c)), shape=(topo.n, topo.n))


def cage(topo, target):
    """Controls whose subdivided limit passes through the target vertices."""
    M = limit_matrix(topo)
    solved = splu(M).solve(target)
    check(np.isfinite(solved).all(), "Cannot invert the subdivision surface")
    return solved


def loops(topo):
    left = set(topo.border)
    out = []
    while left:
        a, b = left.pop()
        ring = [a, b]
        while True:
            step = next((e for e in left if ring[-1] in e), None)
            if step is None:
                break
            left.remove(step)
            ring.append(step[0] if step[1] == ring[-1] else step[1])
        out.append(ring)
    return out


def pick(names, patterns):
    return sorted(n for n in names if any(fnmatchcase(n, p) for p in patterns))


def build(spec, curves, size):
    """Everything up to the control cage. Raises ValueError with the exact curve to repair."""
    snap = float(spec.get("snap_mm", 5))
    check(0 < snap <= 25, "Use snap_mm in (0, 25]")
    patches = resolve(arches(spec["patches"], curves), curves)
    gap = max(orient(p, snap) for p in patches)
    corners = split(patches, snap)
    rows = edges(patches, snap)
    counts = allocate(patches, rows, size)
    pts, quads, chain, owner = mesh(patches, rows, counts, corners)
    if spec.get("grade", True):
        spread = grade(rows, counts, quads, chain, len(pts))
        pts, quads, chain, owner = mesh(patches, rows, counts, corners, spread)
    tags = {}
    for r, ids in zip(rows, chain):
        # A free inner bridge only sets the quad flow. The bending solve decides its shape.
        inner = len(r["users"]) == 2
        real = getattr(r["path"], "real", None)
        at = np.linspace(*r["span"], len(ids))
        for i, t in zip(ids, at):
            if inner and i not in (ids[0], ids[-1]) and (r["free"] or real and not real(t)):
                continue
            tags.setdefault(int(i), set()).update(r["names"])
    quads = unify(quads)
    # A row chains several saved curves. A fold is named by its own curve, so look inside the row.
    def named(r, ids):
        source = getattr(r["path"], "source", None)
        t = np.linspace(*r["span"], len(ids))
        return [r["names"] | ({source(x)} if source else set()) for x in (t[:-1] + t[1:]) / 2]

    labels = [named(r, ids) for r, ids in zip(rows, chain)]
    known = {n for row in labels for names in row for n in names if n}
    for want in spec.get("creases", []):
        check(pick(known, [want]), f"creases: {want} is not a line of this body. Put it in rows first.")
    crease = pick(known, spec.get("creases", []))
    sharp = [
        (a, b)
        for row, ids in zip(labels, chain)
        for names, a, b in zip(row, ids[:-1], ids[1:])
        if names & set(crease)
    ]
    corner_ids = set(range(len(corners)))
    shift, other = 0.0, None
    if spec.get("mirror", True):
        pts, quads, owner, tags, other, shift = mirror(pts, quads, owner, tags, snap)
        sharp += [(int(other[a]), int(other[b])) for a, b in sharp]
        corner_ids |= {int(other[i]) for i in corner_ids}
    topo = Topology(quads, len(pts), sharp)
    check(not topo.bad, "Three or more faces meet at an edge. A patch overlaps its neighbour.")
    # Sharp corners stay corners only where an open border or crease really turns.
    topo.corner = set()
    for v in range(topo.n):
        line = topo.line[v]
        if len(line) == 2:
            d = [pts[x] - pts[v] for x in line]
            cosine = d[0] @ d[1] / (np.linalg.norm(d[0]) * np.linalg.norm(d[1]))
            if cosine > np.cos(np.radians(180 - float(spec.get("corner_deg", 40)))) or len(topo.vf[v]) == 1:
                topo.corner.add(v)
    soft = pick(curves, spec.get("fit", []))
    samples = [curves[n].at(np.linspace(0, 1, max(9, int(curves[n].length / 25)))) for n in soft]
    samples = np.vstack(samples) if samples else np.empty((0, 3))
    if other is not None and len(samples):
        samples = np.vstack([samples, samples * [1, -1, 1]])
    fixed = np.array(sorted(tags))
    # Openings, fold lines and patch corners on a crease stay exactly on their curves.
    held = {v for e in topo.sharp for v in e}
    loose = np.array([v for v in fixed if v not in held], int)
    relax = float(spec.get("relax_mm", 2.5))
    check(0 <= relax <= 10, "Use relax_mm from 0 to 10")
    target = fair(topo, pts, np.setdiff1d(fixed, loose), samples, loose=loose, relax=relax)
    moved = float(np.linalg.norm(target[loose] - pts[loose], axis=1).max()) if len(loose) else 0.0
    if other is not None:
        n = len(other)
        half = (target[:n] + target[other] * [1, -1, 1]) / 2
        target[:n] = half
        target[other] = half * [1, -1, 1]
    # Outward is away from the vehicle axis at mid height.
    N = normals(target, quads)
    axis = np.array([target[:, 0].mean(), 0, np.median(target[:, 2]) * 0.6])
    rel = target - axis
    rel[:, 0] *= 0.35
    if (N * rel).sum() < 0:
        quads = quads[:, [0, 3, 2, 1]]
        topo = _reorient(topo, quads)
    control = cage(topo, target)
    return dict(
        target=target, control=control, quads=quads, owner=owner, topo=topo, tags=tags, crease=crease,
        sharp=sorted(topo.sharp - topo.border), corners=sorted(topo.corner), snap_mm=gap,
        center_shift_mm=shift, relax_mm=moved, bridges=sorted(
            {u for r in rows if r["bridge"] and not (r["free"] and len(r["users"]) == 2) for u in r["users"]}
        ),
        used=sorted({n for r in rows if not r["bridge"] for n in r["names"]}), fitted=soft,
        counts=[int(c) for c in counts],
    )  # fmt: skip


def _reorient(topo, quads):
    new = Topology(quads, topo.n, topo.sharp - topo.border)
    new.corner = topo.corner
    return new


def pieces(quads, n):
    a = np.concatenate([quads[:, k] for k in range(4)])
    b = np.concatenate([quads[:, (k + 1) % 4] for k in range(4)])
    return connected_components(sparse.coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)))[0]


def health(pts, quads):
    p = pts[quads]
    cr = np.stack([np.cross(p[:, (k + 1) % 4] - p[:, k], p[:, (k + 3) % 4] - p[:, k]) for k in range(4)], 1)
    length = np.linalg.norm(cr, axis=2)
    unit = cr / np.maximum(length, 1e-9)[..., None]
    mean = unit.mean(1)
    mean /= np.maximum(np.linalg.norm(mean, axis=1), 1e-9)[:, None]
    fold = (unit * mean[:, None]).sum(2).min(1)
    side = np.stack([np.linalg.norm(p[:, (k + 1) % 4] - p[:, k], axis=1) for k in range(4)], 1)
    aspect = side.max(1) / np.maximum(side.min(1), 1e-9)
    return dict(fold=fold, aspect=aspect)
