"""Lines in, body out, for an agent. Every change is a command on a line, the answer is numbers and one picture. Polygons are never touched."""

import json
import re
from collections import Counter, defaultdict
from fnmatch import fnmatchcase
from glob import escape
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
import cv2 as cv
import along
import anatomy
import bench
import cage
import casing
import dense
import direct
import edit
import fairing
import fewer
import finish
import form
import crumple
import hollow
import iron
import law
import mirror
import ridge
import rules
import sheen
import sheets
import shell_net as net
import sight
import stay
import stripes
import thrift
import turn_profile
import weave
from edit import near
from quality import check, flag, read, result, write
from together import balanced

SEAM = 2.5  # degrees that metal cut out of one sheet may seem to turn at its gap
ROLES_OF_GLASS = {"windscreen", "rear_glass", "door_glass", "fixed_glass", "roof_glass"}
SCAFFOLD_MM = 60.0  # squares of the net on which sheets are worked out. How wide the squares are that one models with is another matter, and says nothing about the metal
FIELDS = {"anew", "fewer", "light", "dense", "guides", "held", "net", "anatomy", "pockets", "rounds", "weave", "bands", "frames", "rules", "forms", "surface", "lines", "layout", "names", "drop", "nodes", "panels", "folds", "look", "rows", "sag_mm", "longest_mm", "weld_mm", "level", "object", "edits", "fades", "details", "cameras", "fair", "gaps", "even_mm", "paint", "joint_mm", "strips", "inset", "sweeps", "calm", "loose", "trust", "hold", "one_side", "flush", "finish", "finish_level", "seats", "ridges", "proud", "faces"}


FIELDS.update({"project_gaps", "design", "taut_mm"})


def close_ends(C, tol):
    """Ends that nearly meet are one point, and an end that nearly touches another line lies on it."""
    ends = [(n, e) for n in C for e in (0, -1)]
    P = np.array([C[n][e] for n, e in ends])
    group = list(range(len(ends)))
    for i in range(len(ends)):
        for j in range(i):
            if ends[i][0] != ends[j][0] and np.linalg.norm(P[i] - P[j]) <= tol:
                a, b = group[i], group[j]
                group = [b if g == a else g for g in group]
    shift, free = [], []
    for g in sorted(set(group)):
        m = [i for i, x in enumerate(group) if x == g]
        if len(m) > 1:
            shift += [(ends[i], P[m].mean(0)) for i in m]
        else:
            free += m
    for (n, e), p in shift:
        pull(C, n, e, p)
    for i in free:
        n, e = ends[i]
        hit = min(((near(X, C[n][e]), k) for k, X in C.items() if k != n), key=lambda h: h[0][1], default=None)
        if hit and hit[0][1] <= tol:
            pull(C, n, e, hit[0][0])
    return len(shift)


def pull(C, name, end, p):
    X = C[name]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
    t = s / s[-1]
    C[name] = X + ((1 - t if end == 0 else t) ** 1.5)[:, None] * (np.asarray(p, float) - X[end])


def grid(quads, n):
    """Opposite neighbours of every point: the rows a sheet of metal bends along"""
    around = defaultdict(list)
    for q in quads:
        for i in range(4):
            around[int(q[i])].append((int(q[i - 1]), int(q[(i + 1) % 4])))
    out = []
    for v, faces in around.items():
        count, beside = defaultdict(int), defaultdict(set)
        for a, b in faces:
            count[a] += 1
            count[b] += 1
            beside[a].add(b)
            beside[b].add(a)
        closed = all(c == 2 for c in count.values())
        if closed and len(faces) == 4 and len(count) == 4:
            a = next(iter(count))
            across = next(x for x in count if x != a and x not in beside[a])
            out += [(v, a, across), (v, *[x for x in count if x not in (a, across)])]
        elif closed and len(faces) > 2:
            out.append((v, *count))
        elif len(faces) == 2:
            rim = [x for x, c in count.items() if c == 1]
            if len(rim) == 2:
                out.append((v, *rim))
    return out


def calm(P, quads, fixed, folds, rounds=6, slide=0.7, keep=0.012):
    """Points between the lines settle like a bent sheet. Points on lines never move and folds work as hinges."""
    n, fold, on = len(P), {tuple(sorted(map(int, e))) for e in folds}, set()
    for e in fold:
        on.update(e)
    rows = []
    for r in grid(quads, n):
        along = len(r) == 3 and all(tuple(sorted((r[0], x))) in fold for x in r[1:])
        if r[0] not in on or along:
            rows.append(r)
    free = np.array(sorted(set(range(n)) - set(fixed)))
    if not len(free) or not rows:
        return P
    size, count = np.zeros(n), np.zeros(n)
    for q in range(4):
        a, b = quads[:, q], quads[:, (q + 1) % 4]
        e = np.linalg.norm(P[a] - P[b], axis=1)
        for x in (a, b):
            np.add.at(size, x, e)
            np.add.at(count, x, 1)
    size = slide * (size / np.maximum(count, 1))[free]
    X, N0 = P.copy(), net.normals(P, quads)[free]
    for turn in range(rounds):
        I, J, V = [], [], []
        for k, r in enumerate(rows):
            h = np.linalg.norm(X[list(r[1:])] - X[r[0]], axis=1) + 1e-6
            w = np.array([h[1], h[0]]) / h.sum() if len(h) == 2 else (1 / h) / (1 / h).sum()
            s = 20 * np.sqrt(h.mean()) / (np.sqrt(h[0] * h[1]) if len(h) == 2 else h.mean())
            I += [k] * len(r)
            J += r
            V += [s, *(-w * s)]
        A = coo_matrix((V, (I, J)), (len(rows), n)).tocsc()
        F = A[:, free]
        if turn < rounds - 1:
            K = F.T @ F
            D = keep * keep * K.diagonal().mean()
            rest = X.copy()
            rest[free] = 0
            Y = balanced(K + diags(np.full(len(free), D))).solve(-(F.T @ (A @ rest)) + D * P[free]) - P[free]
            up = (Y * N0).sum(1)[:, None] * N0
            flat = Y - up
            m = np.linalg.norm(flat, axis=1)
            X[free] = P[free] + up + flat * np.minimum(1, size / np.maximum(m, 1e-9))[:, None]
            continue
        # Last round lifts only, so the rows stay where the lines spaced them.
        N = net.normals(X, quads)[free]
        G = [F @ diags(N[:, a]) for a in range(3)]
        K = sum(g.T @ g for g in G)
        B = A @ X
        t = balanced(K + diags(np.full(len(free), keep * keep * K.diagonal().mean()))).solve(-sum(g.T @ B[:, a] for a, g in enumerate(G)))
        X[free] += t[:, None] * N
    return X


def bind(made, C):
    """Which line, and where on it, for every cage point"""
    P, names = made["points"], defaultdict(set)
    for e, found in made["on_line"].items():
        for v in e:
            names[v] |= {n for n in found if n in C}
    side, pairs = np.where(P[:, 1] >= -1e-6, 1.0, -1.0), []
    next_ = defaultdict(set)
    for (a, b), found in made["on_line"].items():
        for n in found:
            next_[a, n].add(b), next_[b, n].add(a)
    for v, found in names.items():
        q, rows = P[v] * [1, side[v], 1], []
        for n in found:
            X = C[n]
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
            _, gap, i = near(X, q)
            t = float(np.interp(i, np.arange(len(X)), s) / s[-1])
            # where a gap crosses a line two points share one place on it. Each keeps to the side its own part lies on, so the order along the line stays the order of the net
            ahead = [np.sign((P[w] * [1, side[v], 1] - q) @ (X[min(int(i) + 1, len(X) - 1)] - X[max(int(np.ceil(i)) - 1, 0)])) for w in next_[v, n]]
            rows.append((n.startswith("F_"), gap, n, t + 1e-9 * float(np.sign(sum(ahead)))))
        rows.sort()
        pairs += [(v, n, t) for k, (helper, gap, n, t) in enumerate(rows) if k < 2 or (gap < 3 and not helper)]  # every line that meets here, so none of them is left behind when the point moves
    return pairs, side


CRISP = dict(knife=1.5, crisp=4.0, firm=10.0, soft=25.0, gentle=60.0)


class _ResolvedFolds(dict):
    """Keys are literal line names, even when they contain glob characters."""

    def patterns(self):
        """Pass exact names to solvers that accept plan patterns."""
        return {escape(n): rule for n, rule in self.items()}


def folded(rows, names):
    """Every character line with its own edge: a word, a radius, or radius_mm with hold 0..1 and fade_mm"""
    out = _ResolvedFolds()
    for pattern, r in rows.items():
        r = dict(radius_mm=CRISP[r]) if isinstance(r, str) and r in CRISP else dict(radius_mm=float(r)) if isinstance(r, (int, float)) else r
        check(isinstance(r, dict) and set(r) <= {"radius_mm", "fade_mm", "hold", "step_mm", "step_side", "step_wide_mm", "turn_deg", "turn_kind"}, f"folds {pattern}: " + ", ".join(CRISP) + ", a radius in mm, or radius_mm, hold, fade_mm, step_mm with step_side, turn_deg, turn_kind")
        turn_profile.degrees(r, pattern)
        check(0.3 <= float(r.get("radius_mm", 4)) <= 400 and 0 <= float(r.get("hold", 1)) <= 1, f"folds {pattern}: radius_mm 0.3 to 400, hold 0 to 1")
        for n in names:
            if fnmatchcase(n, pattern):
                out[n] = r
    return out


def resolve_auto(m, folds):
    """Freeze each automatic direction on its first cage, before fitting or reweaving."""
    for n, rule in folds.items():
        if rule.get("turn_kind") == "auto":
            edges = [e for e, found in m["on_line"].items() if n in found]
            if edges:
                check("points" in m and "quads" in m, f"folds {n}: auto needs the cage points and quads")
                folds[n] = turn_profile.automatic(rule, m["points"], m["quads"], edges)


ROLL = 32.0  # mm. Up to this radius a character line gets a bevel of real faces


def rolled(m, level=3):
    """Width of the bevel at every edge, measured on the finished sheet: radius times tan of half the angle.
    It never eats more than its own row of the fine net. Says for each line which angle and radius it really has."""
    edges, share, r, of = m["roll"]
    if not len(edges):
        m["bevel"] = np.zeros(0)
        return []
    P, Q = m["points"], np.asarray(m["quads"])
    _, turn = fairing.sharpness(Q, P, edges, np.full(len(edges), 10.0))
    beside = defaultdict(list)
    for q in Q.tolist():
        for i in range(4):
            beside[tuple(sorted((q[i], q[(i + 1) % 4])))].append((q[i - 1], q[(i + 2) % 4], q[i], q[(i + 1) % 4]))
    room = np.array([min((np.linalg.norm((P[a] + P[b] - P[x] - P[y]) / 2) for a, b, x, y in beside[tuple(sorted(map(int, e)))]), default=0) for e in edges]) / 2**level * 0.8
    want = np.minimum(r, ROLL) * np.tan(np.radians(np.clip(turn, 0, 120)) / 2) * share
    m["bevel"] = np.where((r <= ROLL) & (share > 0.12), np.minimum(want, room), 0.0)
    # Two edges of one line with different widths meet far off, as their borders run almost parallel. So the width changes calmly along the line
    at = defaultdict(list)
    for k, e in enumerate(np.asarray(edges, int).tolist()):
        if m["bevel"][k] > 0:
            at[e[0]].append(k), at[e[1]].append(k)
    next_ = [[k for v in e for k in at[v] if k != i and len(at[v]) == 2] for i, e in enumerate(np.asarray(edges, int).tolist())]
    for _ in range(12):
        w = m["bevel"].copy()
        for i, near_ in enumerate(next_):
            if w[i] > 0 and near_:
                w[i] = 0.5 * w[i] + 0.5 * np.mean([m["bevel"][k] for k in near_])
        m["bevel"] = np.where(m["bevel"] > 0, np.minimum(w, room), 0.0)
    rows = []
    for n in sorted({n for found in of for n in found}):
        i = [k for k, found in enumerate(of) if n in found and P[edges[k]].mean(0)[1] >= -1]
        if not i:
            continue
        full = [k for k in i if share[k] > 0.6] or i
        t, b = float(np.median(turn[full])), float(np.median(m["bevel"][full]))
        rows.append(dict(line=n, turn_deg=round(t, 1), asked_radius_mm=round(float(np.median(r[full])), 1), bevel_mm=round(b, 1),
                         radius_mm=round(b / np.tan(np.radians(max(t, 1)) / 2), 1) if b > 0.05 else None, kind="bevel" if b > 0.05 else "shut line" if max(share[k] for k in i) == 0 else "soft crease" if np.median(r[full]) > ROLL else "none"))  # fmt: skip
    return rows


def press(m, folds, C=None):
    """A pressed step: along its line one side of the sheet lies some mm deeper. A wall of quads joins the two, with an edge at the top and one at the foot.
    A turn alone cannot show such a line, because the sheet runs on in the same direction."""
    want = defaultdict(list)
    for n, f in folds.items():
        if isinstance(f, dict) and f.get("step_mm"):
            check(f.get("step_side") and 0.5 <= abs(float(f["step_mm"])) <= 40, f"folds {n}: step_mm from 0.5 to 40 with step_side, the panels that lie deeper. Less than 0 stands out")
            want[str(f["step_side"])].append(n)
    for beside, names in want.items():
        P, V, Q = np.asarray(m["points"], float), np.asarray(m["control"], float), np.asarray(m["quads"]).copy()
        own = [str(o).split("~")[0].split(".")[0] for o in m["owner"]]
        mine = np.array([any(fnmatchcase(o, k) for k in beside.split()) for o in own])
        E = [e for e, found in m["on_line"].items() if found & set(names)]
        at, faces = defaultdict(set), defaultdict(list)
        for a, b in E:
            at[a].add(b), at[b].add(a)
        for i, q in enumerate(Q.tolist()):
            for k in range(4):
                faces[tuple(sorted((q[k], q[(k + 1) % 4])))].append(i)
        E = [e for e in E if len(faces[tuple(sorted(e))]) == 2 and mine[faces[tuple(sorted(e))]].sum() == 1]
        if not E:
            continue
        N = net.normals(P, Q)
        of = {v: next(n for n in names if any(n in m["on_line"][e] for e in E if v in e)) for e in E for v in e}
        deg = defaultdict(int)
        for a, b in E:
            deg[a] += 1
            deg[b] += 1
        ends = [v for v, k in deg.items() if k == 1]
        link = defaultdict(set)
        for a, b in E:
            link[a].add(b), link[b].add(a)
        runs_out, border = {}, {v for e in [*m["rim"], *m.get("shut", ())] for v in e}
        rest = {v: 1.0 for v in of}  # how much of the step is left, running out towards each end over its own length
        for end in ends:
            fade = np.atleast_1d(folds[of[end]].get("fade_mm", 0)).astype(float)
            if len(fade) == 2:
                X = C.get(of[end]) if C else None
                q = P[end] * [1, np.sign(P[end, 1]) or 1, 1]
                fade = fade[:1] if X is None and fade[0] > fade[1] else fade[1:] if X is None else fade[:1] if np.linalg.norm(X[0] - q) < np.linalg.norm(X[-1] - q) else fade[1:]
            run, far, front = max(1.0, float(fade[0])), {end: 0.0}, [end]
            runs_out[end] = run
            while front:
                v = front.pop(0)
                for w in link[v]:
                    d = far[v] + float(np.linalg.norm(P[w] - P[v]))
                    if d < far.get(w, 1e9) - 1e-6 and d < run + 400:
                        far[w] = d
                        front.append(w)
            lead = min(30.0, 0.4 * run) if run >= 5 and end in border else 0.0  # the lip of a gap runs on in one line, so the height is gone a little before it
            for v, d in far.items():
                k = float(np.clip((d - lead) / (run - lead), 0, 1))
                rest[v] = min(rest[v], k * k * (3 - 2 * k))
        rim = {v for e in m["rim"] for v in e}
        edge_ = {tuple(sorted(e)) for e in m["rim"]} | set(m.get("shut", ())) - {tuple(sorted(e)) for e in E}
        twin, more, moreV, most = {}, [], [], {}
        around = np.array([e for e, found in m["on_line"].items() if not found & set(names) and any(not n.startswith("F_") for n in found) and any(mine[i] for i in faces[tuple(sorted(e))])], int).reshape(-1, 2)
        for v in of:
            f = folds[of[v]]
            t = rest[v]
            wide_ = float(f.get("step_wide_mm", abs(float(f["step_mm"])) * 0.9))
            inner = [q for q in range(len(Q)) if mine[q] and v in Q[q]]
            to = P[Q[inner]].mean((0, 1)) - P[v]
            if v in ends:
                # A step ends at a border or a shut line: its two edges run on to there as a pair, and only the height runs out. Anywhere else it closes to a point
                way = [x for q in Q[inner].tolist() for x in q if x != v and tuple(sorted((x, v))) in edge_ and x not in of]
                if not way:
                    continue
                if v in rim and runs_out.get(v, 1.0) < 5:
                    t = 1.0  # it does not fade towards a border, so it is cut off there
                to = P[way[0]] - P[v]
                wide_ = min(wide_, 0.8 * float(np.linalg.norm(to)))
            to -= (to @ N[v]) * N[v]
            to /= np.linalg.norm(to) + 1e-9
            if len(around) and v not in ends:  # in a corner that closes to a point the ramp gets narrower with the panel and keeps its slope. Wider than the panel it would fold over the edge
                along = np.cross(N[v], to)
                x, y = ((P[around] - P[v]) @ to), ((P[around] - P[v]) @ along)
                hit = y[:, 0] * y[:, 1] <= 0
                k = np.where(hit, y[:, 0] / np.where(np.abs(y[:, 0] - y[:, 1]) < 1e-9, 1e-9, y[:, 0] - y[:, 1]), 0)
                far_ = np.where(hit, x[:, 0] + k * (x[:, 1] - x[:, 0]), 1e9)
                has = 0.5 * float(far_[far_ > 0.1].min(initial=1e9))
                if has < wide_:
                    t, wide_ = t * has / wide_, max(has, 1.0) / max(t * has / wide_, 0.6)
                most[v] = to, max(has, 1.0)
            by = -N[v] * float(f["step_mm"]) * t + to * wide_ * max(t, 0.6)
            twin[v] = by
        for _ in range(3):  # one calm step, whatever the squares beside it do
            twin = {v: (2 * d + sum(twin[w] for w in link[v] if w in twin)) / (2 + sum(w in twin for w in link[v])) if v not in ends else d for v, d in twin.items()}
        for v, (to, has) in most.items():
            twin[v] = twin[v] - max(0.0, float(twin[v] @ to) - has) * to
        for v, by in list(twin.items()):
            if abs(P[v, 1]) < 0.5:
                by = by * [1, 0, 1]
            twin[v] = len(P) + len(more)
            more.append(P[v] + by), moreV.append(V[v] + by)
        if not twin:
            continue
        # The deeper side lies deeper as a whole and comes back calmly. Pressed down at its rim alone, it would show a ripple for every square along the line
        rim_at, sunk = P[list(twin)], np.array([(np.array(more[twin[v] - len(P)]) - P[v]) @ N[v] for v in twin])
        near_ = cKDTree(rim_at)
        fixed = np.array(sorted({v for e, found in m["on_line"].items() for v in e if any(not n.startswith("F_") for n in found)} | rim), int)
        inside = np.setdiff1d(np.unique(Q[mine]), np.r_[fixed, list(twin)])
        if len(inside):
            d, i = near_.query(P[inside], k=min(4, len(rim_at)))
            d, i = d.reshape(len(inside), -1), i.reshape(len(inside), -1)
            w = 1 / (d + 8.0) ** 2
            deep_ = (sunk[i] * w).sum(1) / w.sum(1)
            to_line = np.array([min((float(np.linalg.norm(p - (P[a] + np.clip((p - P[a]) @ (P[b] - P[a]) / max((P[b] - P[a]) @ (P[b] - P[a]), 1e-9), 0, 1) * (P[b] - P[a])))) for a, b in E), default=1e9) for p in P[inside]])
            others = np.setdiff1d(fixed, list(of))
            room = cKDTree(P[others]).query(P[inside])[0] if len(others) else np.full(len(inside), 1e9)
            x = np.clip(to_line / 170.0, 0, 1)
            by = (deep_ * (1 - x) ** 2 * (1 + 2 * x) * np.clip(room / 60.0, 0, 1))[:, None] * N[inside]
            by[np.abs(P[inside, 1]) < 0.5, 1] = 0
            P[inside] += by
            V[inside] += by
        walls, edges, wide = [], [], []
        for a, b in E:
            i = next(i for i in faces[tuple(sorted((a, b)))] if not mine[i])
            q = Q[i].tolist()
            k = q.index(a)
            if q[(k + 1) % 4] != b:
                a, b = b, a  # now the outer square runs from a to b, so the wall runs back
            walls.append([b, a, twin.get(a, a), twin.get(b, b)])
            edges.append((twin.get(a, a), twin.get(b, b)))
            wide.append(float(folds[of[a]].get("radius_mm", 2.0)))
        Q[mine] = np.vectorize(lambda v: twin.get(v, v))(Q[mine])
        flat = [w for w in walls if len(set(w)) == 4]
        tips = [w for w in walls if len(set(w)) == 3]
        n0 = len(P) + len(more)
        for w in tips:  # a triangle at the tip becomes a square with a point halfway, so the net stays all quads
            u = list(dict.fromkeys(w))
            flat.append([u[0], u[1], u[2], n0])
            pair = (u[2], u[0])
            more.append((np.vstack([P, more])[pair[0]] + np.vstack([P, more])[pair[1]]) / 2), moreV.append((np.vstack([V, moreV])[pair[0]] + np.vstack([V, moreV])[pair[1]]) / 2)
            n0 += 1
        m["points"], m["target"], m["control"] = np.vstack([P, more]), np.vstack([P, more]), np.vstack([V, moreV])
        m["quads"] = np.vstack([Q, flat])
        # an edge that meets the step and lies on its deeper side now ends in the deeper point
        real = {tuple(sorted((int(q[k]), int(q[(k + 1) % 4])))) for q in m["quads"] for k in range(4)}

        def moved(e):
            a, b = (int(x) for x in e)
            if tuple(sorted((a, b))) in real:
                return (a, b)
            return next((w for w in ((twin.get(a, a), b), (a, twin.get(b, b)), (twin.get(a, a), twin.get(b, b))) if tuple(sorted(w)) in real), (a, b))

        m["sharp"] = np.array([moved(e) for e in np.asarray(m["sharp"], int).reshape(-1, 2)], int).reshape(-1, 2)
        m["roll"] = (np.array([moved(e) for e in np.asarray(m["roll"][0], int).reshape(-1, 2)], int).reshape(-1, 2), *m["roll"][1:])
        m["cut"] = {tuple(sorted(moved(e))) for e in m["cut"]}
        was = {tuple(sorted(e)): found for e, found in m["on_line"].items()}
        m["rim"] = [moved(e) for e in m["rim"]] + [(v, twin[v]) for v in ends if v in rim and v in twin]
        m["shut"] = {tuple(sorted(moved(e))) for e in m.get("shut", ())}
        m["on_line"] = {tuple(sorted(moved(e))): found for e, found in m["on_line"].items()}
        for v in (v for v in ends if v in twin and v not in rim):  # across a shut line the neighbour has no such point: both lips are borders of their own from here
            for e, found in was.items():
                x = e[0] if e[1] == v else e[1] if e[0] == v else None
                new = tuple(sorted((twin[v], x))) if x is not None else None
                if new in real and e in real and e in m["shut"]:
                    for k in (new, tuple(sorted((v, twin[v])))):
                        m["on_line"][k] = set(found)
                        m["shut"].add(k)
                        m["rim"].append(k)
                    m["rim"].append(e)
        name = np.asarray(m["owner"], dtype=object)
        m["owner"] = np.array([*name, *[name[next(i for i in faces[tuple(sorted((w[0], w[1])))] if not mine[i])] if tuple(sorted((w[0], w[1]))) in faces else name[0] for w in flat]], dtype=object)
        ed, w, rr, on = m["roll"]
        top = np.array([tuple(sorted(map(int, e))) in {tuple(sorted(x)) for x in E} for e in ed], bool)
        # both edges of the step are as sharp as there is step left. Where it has run out they are gone, or two edges without a step lie in a heap at the border
        still = {v: 1.0 if runs_out.get(v, 9e9) < 5 else t for v, t in rest.items()}
        left = lambda e: float(np.sqrt(max((still.get(int(e[0]), 1.0) + still.get(int(e[1]), 1.0)) / 2, 0.0)))
        below = {i: v for v, i in twin.items()}
        w, rr = np.where(top, [left(e) for e in ed], w), np.where(top, [float(folds[next(iter(set(o) & set(names)), names[0])].get("radius_mm", 2.0)) for o in on], rr)
        have = {tuple(sorted(map(int, e))) for e in ed}
        lone = [tuple(sorted(e)) for e in E if tuple(sorted(e)) not in have]
        foot = np.array([left([below.get(v, v) for v in e]) for e in edges] + [left(e) for e in lone])
        m["roll"] = (np.vstack([np.asarray(ed).reshape(-1, 2), np.array(edges + lone, int).reshape(-1, 2)]), np.r_[w, foot], np.r_[rr, wide, [2.0] * len(lone)], [*on, *[set() for _ in edges], *[set() for _ in lone]])
        sharp = np.asarray(m["sharp"], int).reshape(-1, 2)
        keep = np.array([tuple(sorted(map(int, e))) in {tuple(sorted(x)) for x in E} for e in sharp], bool)
        tops = np.array([left(e) for e in sharp])
        m["strength"] = np.r_[np.where(keep, tops, m["strength"]), foot]
        m["steps"] = np.r_[np.where(keep, 6.0 * tops, m["steps"]), 6.0 * foot]
        m["sharp"] = np.vstack([sharp, np.array(edges + lone, int).reshape(-1, 2)])
        m["cut"] |= {tuple(sorted(e)) for e, a in zip([*edges, *lone], foot) if a > 0.12} | {tuple(sorted(e)) for e in E if left(e) > 0.12}
        m["cut"] -= {tuple(sorted(e)) for e in E if left(e) <= 0.12}


def fasten(m, gaps):
    """A shut line follows its own curve and nothing else. Without this the spacing of the quads beside it pulls it to and fro, and the gap worms.
    The sheet stays one across it: it counts as an edge for the shape of the line, not for the bend of the metal."""
    have = {tuple(sorted(map(int, e))) for e in np.asarray(m["sharp"], int).reshape(-1, 2)}
    rim = set(m.get("rim", ()))
    m["shut"] = {e for e, found in m["on_line"].items() if any(fnmatchcase(n, k) for n in found for k in gaps)}
    more = [e for e in m["on_line"] if e in m["shut"] and e not in have and e not in rim]
    m["sharp"] = np.array([*have_order(m["sharp"]), *more], int).reshape(-1, 2)
    m["strength"] = np.r_[np.asarray(m["strength"], float).reshape(-1), np.ones(len(more))]
    m["radius"] = np.r_[np.asarray(m["radius"], float).reshape(-1), np.full(len(more), np.nan)]


def have_order(sharp):
    return [tuple(map(int, e)) for e in np.asarray(sharp, int).reshape(-1, 2)]


def crisp(m, folds, round_=()):
    """Turn radius, hold and fade of each line into how sharp its edges are, and report what came out"""
    edges, w, r = np.asarray(m["sharp"], int).reshape(-1, 2), np.array(m["strength"], float), np.array(m["radius"], float)
    shut = np.isnan(r)
    r = np.where(shut, 1.0, r)
    hold = np.ones(len(edges))
    of = [m["on_line"].get(tuple(sorted(map(int, e))), set()) for e in edges]
    for i, found in enumerate(of):
        named = [folds[n] for n in found if n in folds]
        if named:
            hold[i] = max(float(f.get("hold", 1)) for f in named)
    steps, turn = fairing.sharpness(m["quads"], m["points"], edges, np.maximum(r, 0.3))
    # A crease only makes the corner. The rolled edge itself is cut into the mesh afterwards, see rolled().
    # Wide, gentle turns stay a crease that opens up by itself.
    steps = np.where(r <= ROLL, 6.0, steps) * w * hold
    opened = np.array([tuple(sorted(map(int, e))) in m.get("shut", ()) for e in edges], bool)
    m["roll"] = (edges, w * hold * ~opened, r, of)  # the lips of a shut line roll in by themselves
    m["steps"], m["strength"] = steps, np.sqrt(steps / 10)  # Blender stores a crease as the root of its sharpness
    m["cut"] = {tuple(sorted(map(int, e))) for e, a in zip(edges, w * hold * ~shut) if a > 0.12}
    # Where a fold turns like an L its two sides are two lines. Drawn as one sweep, the edge swings out around the corner.
    at = defaultdict(list)
    for e, a in zip(edges, steps):
        if a > 0.7:
            at[int(e[0])].append((int(e[1]), a)), at[int(e[1])].append((int(e[0]), a))
    for a, b in m.get("rim", ()):
        at[int(a)].append((int(b), 4.0)), at[int(b)].append((int(a), 4.0))
    names = defaultdict(set)
    for e, found in zip(edges, of):
        names[int(e[0])] |= found
        names[int(e[1])] |= found
    m["pins"] = {}
    for v, two in at.items():
        if len(two) == 2 and not any(n.startswith(k + "_") for n in names[v] for k in round_):
            a, b = (m["points"][x] - m["points"][v] for x, _ in two)
            if a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9) > -np.cos(np.radians(28)):
                m["pins"][v] = float(min(two[0][1], two[1][1], 4.0))
    rows = []
    for n in sorted(folds):
        i = [k for k, found in enumerate(of) if n in found and m["points"][edges[k]].mean(0)[1] >= -1]
        if i:
            rows.append(dict(line=n, radius_mm=round(float(np.median(r[i])), 1), turn_deg=round(float(np.median(turn[i])), 1), sharp_steps=round(float(np.median(steps[i])), 1)))
    return rows


def material(owner, look):
    o = str(owner).split("~")[0].split(".")[0]
    return next((c for p, c in look if fnmatchcase(o, p)), "paint")


def parts_of(plan, lines, look, lids=None):
    """Panels of one material that touch are one part. Glass, plastic and paint are bolted together on a real car, not grown together,
    so each part gets a mesh of its own. They share the drawn line between them, never the rhythm of their polygons."""
    lids = lids or {}  # a reflector set into black plastic is laid together with it. It gets its own mesh where the gap parts them
    of = lambda k: material(lids.get(k, k), look)
    raw = cage.net.resolve(cage.layout(plan, lines)[0], lines.curves)
    edge = {p["id"]: np.vstack([q["path"].at(np.linspace(q["a"], q["b"], max(3, int(abs(q["b"] - q["a"]) * q["path"].length / 8)))) for s in p["sides"] for q in s]) for p in raw}
    ids = list(edge)
    group = {k: k for k in ids}
    for a, k in enumerate(ids):
        tree = cKDTree(edge[k])
        for n in ids[:a]:
            if of(k) == of(n) and (tree.query(edge[n])[0] < 6).sum() >= 4:  # an edge, not only a corner
                old, new = group[n], group[k]
                group = {x: new if g == old else g for x, g in group.items()}
    out = defaultdict(list)
    for k in ids:
        out[group[k]].append(k)
    size = {g: sum(np.prod(np.sort(np.ptp(edge[k], axis=0))[1:]) for k in v) for g, v in out.items()}
    return [(of(g), out[g], size[g]) for g in sorted(out, key=lambda g: (of(g) != "paint", -size[g]))]


def at_corners(X, at, least=35.0, reach=0.22):
    """A closed outline that has corners is split at its corners, not somewhere beside them: a line that runs round a corner and stops just behind it ends in a hook"""
    n, long = len(X), np.linalg.norm(np.roll(X, -1, 0) - X, axis=1)
    s = np.r_[0, np.cumsum(long)]
    spot = lambda x: np.array([np.interp(x % s[-1], s, np.r_[X[:, k], X[0, k]]) for k in range(3)])
    a = min(6.0, s[-1] / 40)
    bend = np.zeros(n)
    for i in range(n):
        u, v = X[i] - spot(s[i] - a), spot(s[i] + a) - X[i]
        bend[i] = np.degrees(np.arccos(np.clip(u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-9), -1, 1)))
    peak = [i for i in range(n) if bend[i] >= least and bend[i] >= max(bend[i - 1], bend[(i + 1) % n]) - 1e-9]
    if not peak:
        return list(at)
    away = np.array([[min(abs(s[i] - s[k]), s[-1] - abs(s[i] - s[k])) for i in peak] for k in at])
    out, (rows, cols) = list(at), linear_sum_assignment(np.minimum(away, 10 * s[-1] * (away > reach * s[-1]) + away))
    for r, c in zip(rows, cols):
        if away[r, c] <= reach * s[-1]:
            out[r] = peak[c]
    round_ = lambda k: sum(k[i] > k[(i + 1) % len(k)] for i in range(len(k)))  # corners in the order they had
    return out if len(set(out)) == len(out) and round_(out) == round_(at) else list(at)


def inset(spec, C, name, panel):
    """A closed line inside one panel becomes a panel of its own, set into the grid of that panel: fuel door, tow cover, sensor plate. See weave.py"""
    sides = spec["panels"][panel]
    first = [str(x[0] if isinstance(x, list) else x).rpartition(":")[2].split(">")[0].strip() for x in sides]
    where = lambda k: cage.locate(spec["nodes"][k], cage.Lines({n: dict(points_mm=X.tolist(), cyclic=False) for n, X in C.items()}, {}), {}) if isinstance(spec["nodes"][k], str) else np.asarray(spec["nodes"][k], float)
    corner = np.array([where(k) for k in first])
    X = C.pop(name)
    X = X[:-1] if np.linalg.norm(X[0] - X[-1]) < 2 else X
    middle = X.mean(0)
    _, _, V = np.linalg.svd(X - middle)
    flat = lambda Y: ((Y - middle) @ V[:2].T) / (np.linalg.norm((Y - middle) @ V[:2].T, axis=-1, keepdims=True) + 1e-9)
    at = [int(np.argmax(flat(X) @ flat(c))) for c in corner]
    turn = np.sign(np.cross(np.r_[flat(corner[0]), 0], np.r_[flat(corner[1]), 0])[2]) * np.sign(np.cross(np.r_[flat(X[0]), 0], np.r_[flat(X[len(X) // 8]), 0])[2])
    if turn < 0:
        X, at = X[::-1], [len(X) - 1 - i for i in at]
    at = at_corners(X, at)
    check(len(set(at)) == 4, f"{name} does not lie inside {panel}")
    for i in range(4):
        j = (i + 1) % 4
        n = (at[j] - at[i]) % len(X)
        C[f"{name}_{i}"] = np.array([X[(at[i] + k) % len(X)] for k in range(n + 1)])
        spec["nodes"][f"{name}.{i}"] = X[at[i]].tolist()
    spec.setdefault("carve", {})[name] = panel


def rims(quads):
    n = defaultdict(int)
    for q in np.asarray(quads).tolist():
        for i in range(4):
            n[tuple(sorted((q[i - 1], q[i])))] += 1
    return [e for e, k in n.items() if k == 1]


def turned(table, name, usual=1.0):
    """The factor an agent gave this panel or line. The last pattern that fits counts"""
    name = str(name).split("~")[0].split(".")[0]
    return next((float(v) for k, v in reversed(list((table or {}).items())) if fnmatchcase(name, k)), usual)


def as_strokes(pairs, side, P, X, C, done, middle, most=3):
    """Where the sheet wants its lines, answered by whole lines: each moves by one calm sweep, and lines that cross still cross.

    Rewrites C. Returns the place of every net point that lies on a line, and how far each line went"""
    from numpy.polynomial import legendre

    names = sorted({n for _, n, _ in pairs})
    rows, at = defaultdict(list), defaultdict(list)
    for v, n, u in pairs:
        if side[v] > 0:
            free = 1e-3 < u < 1 - 1e-3
            if free:
                q, _, i = near(C[n], X[v])
                u, d = float(edit.share(C[n], i)), X[v] - q
            else:
                d = X[v] - P[v]
            rows[n].append((u, d))
            at[v].append((n, u))
    loose = [n for n in names if n not in done and rows[n]]
    level = {n: int(np.clip(len({round(u, 3) for u, _ in rows[n]}) - 1, 0, most)) for n in loose}
    first, size = {}, 0
    for n in loose:
        first[n] = size
        size += level[n] + 1
    A, b = np.eye(size) * 1e-4, np.zeros((size, 3))
    row = lambda n, u: (first[n], legendre.legvander(np.array([2 * u - 1]), level[n])[0])
    for n in loose:
        for d in range(level[n] + 1):
            A[first[n] + d, first[n] + d] += 0.02 * d**4
        w = 4.0 / max(len(rows[n]), 4)
        for u, d in rows[n]:
            i, g = row(n, u)
            A[i : i + len(g), i : i + len(g)] += w * np.outer(g, g)
            b[i : i + len(g)] += w * np.outer(g, d)
    place = lambda n, u: edit.at(C[n], u)
    for v, two in at.items():
        if len(two) == 2:
            (a, ua), (c, uc) = two
            g, gap = np.zeros(size), place(c, uc) - place(a, ua)
            for n, u, k in ((a, ua, 1.0), (c, uc, -1.0)):
                if n in first:
                    i, h = row(n, u)
                    g[i : i + len(h)] += k * h
            if g.any():
                A += 30.0 * np.outer(g, g)
                b += 30.0 * np.outer(g, gap)
    z = np.linalg.solve(A, b) if size else b
    went = {}
    for n in loose:
        t = edit.measure(C[n])
        shift = legendre.legvander(2 * t / t[-1] - 1, level[n]) @ z[first[n] : first[n] + level[n] + 1]
        for e in (0, -1):
            if abs(C[n][e, 1]) < 1e-6:
                shift[e, 1] = 0
        C[n] = C[n] + shift
        went[n] = float(np.linalg.norm(shift, axis=1).max())
    spots = {}
    for v, n, _ in pairs:
        if side[v] > 0 and v not in spots:
            two = [k for k, _ in at[v] if not k.startswith("F_")] or [k for k, _ in at[v]]
            if all(k.startswith("F_") for k in two):
                continue
            goal = X[v] + 0.0
            fixed = [k for k in two if k in done]
            for _ in range(8):
                goal = np.mean([near(C[k], goal)[0] for k in (fixed or two)], 0)
            if v in middle:
                goal[1] = 0
            spots[v] = goal
    far, twin = cKDTree(P).query(P * [1, -1, 1])
    for v in [v for v, _, _ in pairs if side[v] < 0]:
        t = int(twin[v])
        if far[v] < 0.5 and t in spots:
            spots[v] = spots[t] * [1, -1, 1]
    return spots, went


def stand(m, C, on, by, pairs, side, W, forms, fold_spec, middle, given, done, paint, look, knobs, along):
    """The short way: big sheets from the lines (and from the light, if photos of the paint are given), then everything set down on them"""
    P, quads = m["points"], m["quads"]
    folds = {tuple(sorted(map(int, e))): float(w) for e, w in zip(m["sharp"], m["steps"])} | {(v,): a for v, a in m["pins"].items()}, m["cut"]
    # the lines were made to agree with each other before, so the sheet may lean on their depth and not only on their place in the picture
    surface = (knobs or {}).get("surface")
    if surface is not None:
        return on_sheets(m, C, on, pairs, side, W, fold_spec, middle, given, done, paint, look, along, folds, surface, tuple((knobs or {}).get("gaps", ())))
    firm = float((knobs or {}).get("trust", {}).get("depth_mm", 3.0))
    W = {v: w + np.eye(3) / firm**2 for v, w in W.items()}
    made = form.Mold(P, quads, m["owner"], on, W, forms, fold_spec.patterns(), middle, given).fit() if forms else None
    Q, went = direct.place(P, quads, made, pairs, side, C, done, middle)
    held = {v for v, _, _ in pairs}
    on_form = {int(v) for v in made.of} if made else set()
    if made:  # both halves
        far, twin = cKDTree(P).query(P * [1, -1, 1])
        on_form |= {v for v in range(len(P)) if far[v] < 0.5 and int(twin[v]) in on_form}
    real = {v for v, n, _ in pairs if not n.startswith(("F_", "C_"))}
    free = set(range(len(P))) - on_form

    soft = {v: (np.eye(3) - np.outer(N_, N_)) / 1.0**2 + np.outer(N_, N_) / (6.0 if v not in given else 0.05) ** 2 for v, N_ in zip(range(len(P)), net.normals(P, quads)) if v in real and v not in on_form}
    form_lines = {n for n, seq in on.items() if seq and np.mean([v in on_form for v in seq]) > 0.5}

    def finish(Q, made):
        V = direct.control(Q, quads, folds)
        if free - real:
            # Small sheets hang between their lines. First they say how deep the lines want to lie, the lines answer as whole strokes, then the lines stand.
            _, X, _i = fairing.solve(Q, V, quads, folds, on, middle, soft, 6.0, along=along, knobs=dict(still=on_form))
            spots, _w = as_strokes(pairs, side, Q, X, C, set(done) | form_lines, middle)
            Q = Q.copy()
            for v, p in spots.items():
                if v not in on_form:
                    Q[v] = p
            for v in free - set(spots):
                Q[v] = X[v]
            hard = {v: np.eye(3) / 0.05**2 for v in real if v not in on_form}
            V = fairing.solve(Q, V, quads, folds, on, middle, hard, 6.0, along=along, knobs=dict(still=on_form))[0]
        if made:
            V = fairing.lay(Q, V, quads, folds, on_form, made.onto, held)
        return V

    V = finish(Q, made)
    if made and paint:
        sheet = sheen.Sheet(Q, V, quads, folds, on, middle, W, along, m["owner"], look, paint["skip"], paint["hide"], knobs={})
        before = sheet.score(V, paint["held"]) if paint["held"] else {}
        C0 = {n: X.copy() for n, X in C.items()}
        for turn_ in range(3):
            X0, seen = sheet.look_at(V, paint["views"])
            made.fit(seen, X0, sheet.face_of(), net.normals(X0, sheet.q), trust=float((knobs or {}).get("trust", {}).get("forms", 0.05)))
            for n in C0:
                C[n] = C0[n].copy()
            Q, went = direct.place(P, quads, made, pairs, side, C, done, middle)
            V = finish(Q, made) if turn_ == 2 else fairing.lay(Q, direct.control(Q, quads, folds), quads, folds, on_form, made.onto, held)
        after = sheet.score(V, paint["held"]) if paint["held"] else {}
        m["lamps"] = {k: [round(float(np.degrees(np.arctan(x))), 1) for x in v[:2]] for k, v in sheen.LAMPS.items()}
        m["paint"] = dict(used=True, known=True, lamps=m["lamps"], photos=[v[0] for v in paint["views"]], held_out=[h[0] for h in paint["held"]], proof={k: dict(before=before[k], after=after[k]) for k in before if k in after}, unsure=[], moved_lines_mm={}, fit_error=mean_of(after))
    if made:
        m["forms"] = made.log
    X = fairing.skin(V, quads, folds)
    return V, X, dict(lines_mm=went)


def as_known(on, P, C, certain, given):
    """Weights of line points where the fit of the whole car has said how well it knows them, every way on its own. certain: {line: [[share of its length, xx, yy, zz, xy, xz, yz in mm²], ..]}"""
    best = {}
    for n, seq in on.items():
        rows, name = certain.get(n.rstrip("~")), n.rstrip("~")
        if rows is None or name not in C:
            continue
        rows, s = np.array(rows, float), edit.measure(C[name])
        for v in seq:
            flip = -1.0 if P[v, 1] < 0 else 1.0
            _, _, at = near(C[name], P[v] * [1, flip, 1])
            xx, yy, zz, xy, xz, yz = (np.interp(np.interp(at, np.arange(len(s)), s) / s[-1], rows[:, 0], rows[:, i]) for i in range(1, 7))
            V = np.array([[xx, flip * xy, xz], [flip * xy, yy, flip * yz], [xz, flip * yz, zz]])
            if int(v) not in given:  # two lines that meet hold their corner each its own way
                best[int(v)] = best.get(int(v), 0) + np.linalg.inv(V + np.eye(3) * 1.2**2)
    return best


def one_metal(quads, owner, on, look):
    """The lines that have the same material on both sides for most of their way: a gap between two doors, not a pane in its frame"""
    beside = defaultdict(list)
    for q, o in zip(np.asarray(quads).tolist(), owner):
        for i in range(4):
            beside[tuple(sorted((q[i], q[(i + 1) % 4])))].append(finish.stuff(str(o), look))
    out = set()
    for n, seq in on.items():
        two = [beside.get(tuple(sorted((int(a), int(b)))), ()) for a, b in zip(seq[:-1], seq[1:])]
        two = [x for x in two if len(x) == 2]
        if two and np.mean([a == b for a, b in two]) > 0.6:
            out.add(n.rstrip("~"))
    return out


def on_sheets(m, C, on, pairs, side, W, fold_spec, middle, given, done, paint, look, along, folds, surface, gaps=()):
    """Primary sheets that cross in the drawn edges. See sheets.py"""
    P, quads = m["points"], m["quads"]
    ok = {"stiff", "steady", "step_mm", "sheets", "light", "depth_mm", "laid", "photo_mm", "finer", "firm_when_fine", "firm_small", "camera_mm", "sure", "fixed", "fixed_mm", "calm", "cuts", "certain", "metal", "evidence", "whole", "ask", "sketch", "read_deg", "take_turns", "kinds", "outline", "rim", "crown", "bowls", "plain", "mirror", "joints", "asked_deg"}
    check(set(surface) <= ok, "surface holds " + ", ".join(sorted(ok)))
    W0, given0 = W, set(given)
    firm = float(surface.get("depth_mm", 7.0))
    shut = {int(v) for n, seq in on.items() if any(fnmatchcase(n.rstrip("~"), k) for k in gaps) for v in seq} - {int(v) for n, seq in on.items() if n.rstrip("~") in fold_spec for v in seq}
    loose = float(surface.get("camera_mm", 1.5))  # found cameras are a pixel or two off each other, and all of that lands in the depth
    held = {n for n in C if not n.startswith(("F_", "C_")) and any(fnmatchcase(n, k) for k in surface.get("fixed", ()))} - set(done)  # their place in space is known, so every sheet has to come to them
    held -= {n for n in one_metal(quads, m["owner"], on, look) if any(fnmatchcase(n, k) for k in surface.get("cuts", ()))}  # but a gap is cut into metal that is finished. Its depth, where photos know it, tells the sheet where to run, see sure. It never pulls the finished sheet to itself: both doors would dip into their gap by 2 mm, and every reflection break there
    known = {int(v) for n, seq in on.items() if n.rstrip("~") in held for v in seq}
    given = set(given) | known
    slack = dict.fromkeys(held, float(surface.get("fixed_mm", 2.5)))
    N = net.normals(P, quads)
    free = lambda v, w: np.linalg.inv(np.linalg.inv(w) + loose**2 * np.outer(N[v], N[v]))
    W = {v: free(v, w) if v not in given else w for v, w in W.items()}
    sure = {}  # lines solved from three or more photos know their depth, door gaps best of all. There the sheets come to the line
    for n, seq in on.items():
        for v in seq:
            mm = turned(surface.get("sure"), n.rstrip("~"), 0.0)
            if mm:
                sure[int(v)] = min(mm, sure.get(int(v), 99.0))
    exact = as_known(on, P, C, surface.get("certain") or {}, given)
    W = {v: exact[v] if v in exact else w + np.eye(3) / sure.get(v, 5 * firm if v in shut else firm) ** 2 for v, w in W.items()}  # how deep any other shut line lies is said by the sheets it is cut into
    for v in sheets.cut_points(on, surface.get("cuts", ())) - given:  # the metal is made first and cut afterwards: a cut lies on it wherever it is
        if v in W:
            if v in exact:  # its own spread already says what is open. It may lie a little below the metal, as glass in its seal does
                W[v] = np.linalg.inv(np.linalg.inv(W[v]) + np.outer(N[v], N[v]) * 5.0**2)
                continue
            S = np.eye(3) - np.outer(N[v], N[v])
            W[v] = S @ W[v] @ S + np.outer(N[v], N[v]) / sure.get(v, sheets.CUT_MM) ** 2
    patterns = fold_spec.patterns()
    made = sheets.Sheets(P, quads, m["owner"], on, W, patterns, middle, given, surface)
    beside = {n: [made.of[int(v)] for v in on.get(n, ()) if int(v) in made.of] for n in held}
    near_small = {n for n, two in beside.items() if two and np.mean([len(gs) > 1 and max(made.small.get(g, 0.0) for g in gs) > 0.5 for gs in two]) > 0.5}
    if near_small:  # the edge of a small face is where two faces cross. Nailed down beside that place it dents both of them, so there it keeps to the photos but gives way in depth
        return on_sheets(m, C, on, pairs, side, W0, fold_spec, middle, given0, done, paint, look, along, folds, {**surface, "fixed": sorted(held - near_small)}, gaps)
    made.fixed, made.weighed = known, set(exact)
    made.along(pairs, side, C)
    if surface.get("ask"):  # only what the sheets are told, before any of them gives way
        m["forms"], m["sheets_made"], m["strain"] = {}, made, {}
        return P, P, dict(lines_mm={})
    wants, made.bend = made.bend, {}
    made.fit(done=3.0, enough=0.02)
    if wants:
        made.bend = wants
        # The diagnostic uses actual names. The solver dictionary uses escaped patterns.
        m["other_way"] = made.right_way(patterns)
        for n in m["other_way"]:
            fold_spec[n] = patterns[escape(n)]
        m["turn_conflicts"] = made.turn_conflicts
        m["unlike"] = made.unlike
        made.fit(done=2.0, enough=0.02)
    if exact and surface.get("evidence", True):
        made.weigh()
        made.fit(done=2.0, enough=0.02)
    for _ in range(int(surface.get("finer", 3 if exact else 7))):
        if not made.finer():
            break
        made.fit(done=2.0, enough=0.02)
    made.fit()
    if surface.get("sketch"):  # the sheets as they are, before any net is laid on them. See sketch.py
        m["forms"], m["sheets_made"], m["strain"] = made.log, made, {}
        return P, P, dict(lines_mm={})
    m["by_faces"] = made.by_faces(patterns)
    for n in m["by_faces"]:
        fold_spec[n] = patterns[escape(n)]
    C0 = {n: X.copy() for n, X in C.items()}
    real = {v for v, _, _ in pairs}
    everyone = set(range(len(P)))

    def finish():
        for n in C0:
            C[n] = C0[n].copy()
        Q, went = direct.set_on_sheets(P, quads, made, pairs, side, C, done, middle, slack)
        turned = direct.Turned(Q, quads, pairs, side, patterns, made, middle, own=m["owner"])
        Q = turned.corners(Q)
        V = direct.control(Q, quads, folds)
        if surface.get("laid", True):
            V = fairing.lay(Q, V, quads, folds, everyone, turned.onto(made.onto, Q), real)
        m["turned"] = turned.report
        return V, went

    V, went = finish()
    if paint and surface.get("light", 0.5):
        sheet = sheen.Sheet(P, V, quads, folds, on, middle, W, along, m["owner"], look, paint["skip"], paint["hide"], knobs={})
        before = sheet.score(V, paint["held"]) if paint["held"] else {}
        for _ in range(2):
            X0, seen = sheet.look_at(V, paint["views"])
            made.fit(seen, X0, sheet.face_of(), net.normals(X0, sheet.q), trust=float(surface.get("light", 0.5)))
            V, went = finish()
        after = sheet.score(V, paint["held"]) if paint["held"] else {}
        m["lamps"] = {k: [round(float(np.degrees(np.arctan(x))), 1) for x in v[:2]] for k, v in sheen.LAMPS.items()}
        m["paint"] = dict(used=True, known=True, lamps=m["lamps"], photos=[v[0] for v in paint["views"]], held_out=[h[0] for h in paint["held"]], proof={k: dict(before=before[k], after=after[k]) for k in before if k in after}, unsure=[], moved_lines_mm={}, fit_error=mean_of(after))
    m["forms"], m["sheets_made"] = made.log, made
    m["strain"] = made.strain()
    if made.mirrors:
        m["mirrors"] = made.mirrors_say()
    return V, fairing.skin(V, quads, folds), dict(lines_mm=went)


def faces_say(drawn, C, m, names, least=2.0):
    """Which lines the metal could not take as they were drawn: how far they had to give way, whether out of the car or into it, and where most.
    A photo hardly shows depth. The metal does: where a line has the wrong depth it dents, and the calm sheet says where the line should have been"""
    tree, N = cKDTree(m["target"]), net.normals(m["target"], m["quads"])
    out = []
    for n in names:
        if n not in drawn or n not in C or len(C[n]) < 4:
            continue
        X, Y = drawn[n], C[n]
        s = edit.measure(X)
        P = np.stack([np.interp(np.linspace(0, s[-1], 40), s, c) for c in X.T], 1)
        d = np.array([near(Y, p)[0] for p in P]) - P
        d[[0, -1]] = 0  # ends may be longer or shorter
        way = N[tree.query(P)[1]]
        deep = (d * way).sum(1)
        i = int(np.abs(deep).argmax())
        if abs(deep[i]) > least:
            out.append(dict(line=n, mm=round(float(deep[i]), 1), way="out" if deep[i] > 0 else "in", usual_mm=round(float(np.median(deep)), 1), across_mm=round(float(np.percentile(np.linalg.norm(d - deep[:, None] * way, axis=1), 90)), 1), at_mm=P[i].round().astype(int).tolist()))
    return sorted(out, key=lambda r: -abs(r["mm"]))


def mean_of(rows):
    return round(float(np.mean([r["error"] for r in rows.values()])), 3) if rows else None


def strands(P, by, side, middle):
    """The points of the net along every line, on both halves"""
    on = {}
    for n, seq in by.items():
        right, left = ([v for v in seq if side[v] == s or abs(P[v, 1]) < 0.5] for s in (1, -1))
        if right and right[0] in middle and len(left) > 1:
            on[n] = left[::-1] + right[1:]
        else:
            on[n], on[n + "~"] = right, left
    return on


def lids_down(made, P, owner, quads, C, carve):
    """A lid is cut out of the skin and never shapes it. However deep it was drawn, it goes straight on to the sheet around it"""
    P = np.array(P, float)
    for lid, host in carve.items():
        g = made.root.get(host)
        if g is None:
            continue
        for k in C:
            if k.rsplit("_", 1)[0] == lid:
                C[k] = made.meet(C[k], [g])
        for s in (1, -1):
            v = np.unique([q for q, o in zip(quads, owner) if str(o).split("~")[0].split(".")[0] == lid and P[q, 1].mean() * s > 0])
            if len(v):
                P[v] = made.meet(P[v] * [1, s, 1], [g]) * [1, s, 1]
    return P


def renet(m, n, C, fold_spec, gaps, carve):
    """The sheets are done. Now the net that stays is laid over them: every part its own, its points on the finished lines and sheets"""
    P, quads, made = n["points"], n["quads"], m["sheets_made"]
    middle = {i for i, p in enumerate(P) if abs(p[1]) < 0.5}
    C.update({k: np.asarray(X, float) for k, X in n["woven"]["lids"].items()})
    P = lids_down(made, P, n["owner"], quads, C, carve)
    pairs, side = bind(n, C)
    on = strands(P, fairing.line_chains(pairs, C), side, middle)
    fold_spec = fold_spec.patterns()
    over = made.over(P, quads, n["owner"], on, fold_spec, middle, carve, gaps)
    folds = {tuple(sorted(map(int, e))): float(w) for e, w in zip(n["sharp"], n["steps"])} | {(v,): a for v, a in n["pins"].items()}, n["cut"]
    free = {f"{k}_{i}" for k in carve for i in range(4)}
    Q, went = direct.set_on_sheets(P, quads, over, pairs, side, C, set(C) - free, middle)
    turned = direct.Turned(Q, quads, pairs, side, fold_spec, over, middle, own=n["owner"])
    Q = turned.corners(Q)
    V = fairing.lay_even(Q, quads, folds, turned.onto(over.onto, Q), n["on_line"], C, middle)
    X = fairing.skin(V, quads, folds)
    for k in ("depth_open", "forms", "strain", "other_way", "turn_conflicts", "unlike", "by_faces", "mirrors", "paint", "fair"):
        if k in m:
            n[k] = m[k]
    n["turned"], n["control"], n["target"], n["points"], n["names"] = turned.report, V, X, X, n["names"] | m["names"]
    n["fair"] = dict(m.get("fair") or {}, lines_mm={**(m.get("fair") or {}).get("lines_mm", {}), **went})
    return n


def leans(n, size):
    """How badly the rows of a net cross its own edges: the share of its area where they do, and by how much the worst tenth of it is askew, 60 degrees being 1. size: mm a square should have, or a field of them"""
    r = along.report(n["points"], n["quads"], n["owner"], [e for e, found in n["on_line"].items() if any(not i.startswith(("F_", "C_")) for i in found)], dense.at(size, n["points"][n["quads"]].mean(1)))
    return float(r["against_share"]), float(r["off_deg"][1]) / 60


def laid_on(name, host, m, plan, C, lines, sag, folds, kind, proud=1.2):
    """A small part that lies on its panel instead of being set into it: a net of its own on the same metal, a little proud"""
    sides = [f"{name}_{i}: {name}.{i} > {name}.{(i + 1) % 4}" for i in range(4)]
    long_ = min(np.linalg.norm(np.diff(np.asarray(C[f"{name}_{i}"]), axis=0), axis=1).sum() for i in range(4))
    n = cage.build(dict(plan, panels={name: sides}, even_mm=float(np.clip(long_ / 2, 14, 60)), snap_mm=3, weave=True, detach=[], carve={}), lines, sag)
    n["rim"] = rims(n["quads"])
    fasten(n, {})
    n["edges_made"] = crisp(n, folds, ())
    n = renet({"sheets_made": m["sheets_made"], "names": set()}, n, C, folds, (), {name: host})
    N = net.normals(n["points"], n["quads"])
    N *= np.sign((N * (n["points"] - [np.clip(n["points"][:, 0].mean(), -900, 900), 0, 700])).sum())
    for k in ("points", "target", "control"):
        n[k] = n[k] + proud * N
    return dict(n, kind=kind)


def even_out(m, C, strength, middle, cams, paint=None, look=(), done=(), knobs=None, forms=None, fold_spec=None, lawless=False):
    """Lines and sheet share the correction. Lines are rewritten, so the drawing and the body stay one."""

    P, quads = m["points"], m["quads"]
    pairs, side = bind(m, C)
    by = fairing.line_chains(pairs, C)
    on = strands(P, by, side, middle)
    photo = {v for n, seq in by.items() if not n.startswith("F_") for v in seq}
    N = net.normals(P, quads)
    guess = {v for n, seq in by.items() if n.startswith("C_") for v in seq} - {v for n, seq in by.items() if not n.startswith(("C_", "F_")) for v in seq}
    along, ways = {}, defaultdict(list)
    for seq in on.values():
        for a, v, b in zip([seq[0], *seq[:-1]], seq, [*seq[1:], seq[-1]]):
            d = P[b] - P[a]
            along[v] = d / (np.linalg.norm(d) + 1e-9)
            if v in photo - guess:
                ways[v].append(along[v])
    m["depth_open"] = {}
    if cams:
        firm = float(knobs["surface"].get("photo_mm", 0.4)) if (knobs or {}).get("surface") is not None else 1.0  # what was drawn on a photo stays there. Only how deep it lies is open
        W = fairing.certainty(P, N, photo - guess, cams, px=0.6 * firm, floor=firm, vague=10.0 if paint else 20.0, ways=ways)
        for n, seq in by.items():
            open_ = [float(np.sqrt(N[v] @ np.linalg.solve(W[v], N[v]))) for v in seq if v in W]
            if open_:
                m["depth_open"][n] = round(float(np.median(open_)), 1)
    else:
        W = {v: (np.eye(3) - np.outer(N[v], N[v])) / 1.5**2 + np.outer(N[v], N[v]) / 5.0**2 for v in photo - guess}
    W.update({v: np.eye(3) / 5.0**2 for v in guess})
    given = {v for n, seq in by.items() if n in done for v in seq}
    W.update({v: np.eye(3) / 0.2**2 for v in given})  # the part next to it has settled this line
    knobs = knobs or {}
    for n, seq in by.items():  # how far a line may leave its place in depth. In the picture it stays where it is seen
        f = turned(knobs.get("loose"), n)
        if f != 1 and n not in done:
            for v in seq:
                if v in W and v not in given:
                    S = np.eye(3) + (1 / f - 1) * np.outer(N[v], N[v])
                    W[v] = S @ W[v] @ S
    share = np.zeros((len(P), 4))
    for q, o in zip(quads, m["owner"]):
        share[q] += [np.log(turned(knobs.get("calm"), o)), np.log(turned(knobs.get("trust"), o)), np.log(turned(knobs.get("hold"), o)), 1]
    share[:, :3] /= np.maximum(share[:, 3:], 1)
    turn = dict(calm=np.exp(share[:, 0]) if knobs.get("calm") else None, trust=np.exp(share[:, 1]) if knobs.get("trust") else None, hold=np.exp(share[:, 2]) if knobs.get("hold") else None, lines={n: turned(knobs.get("calm"), n) for n in by})
    shift_ = 0.0
    if not lawless:
        return stand(m, C, on, by, pairs, side, W, forms, fold_spec, middle, given, done, paint, look, knobs, along)
    if isinstance(fold_spec, _ResolvedFolds):
        fold_spec = fold_spec.patterns()
    folds = {tuple(sorted(map(int, e))): float(w) for e, w in zip(m["sharp"], m["steps"])} | {(v,): a for v, a in m["pins"].items()}, m["cut"]
    start = cage.push(m["topo"], P, 25, photo)[0]
    if paint:
        sheet = sheen.Sheet(P, start, quads, folds, on, middle, W, along, m["owner"], look, paint["skip"], paint["hide"], knobs=turn)
        painted = {int(v) for f, k in zip(quads, sheet.kind) if k for v in f}
        soft = fairing.certainty(P, N, ((photo - guess) & painted) - given, cams, px=1.5, floor=2.5, vague=10.0, ways=ways)
        for n, seq in by.items():
            f = turned(knobs.get("loose"), n)
            for v in seq:
                if f != 1 and v in soft:
                    S = np.eye(3) + (1 / f - 1) * np.outer(N[v], N[v])
                    soft[v] = S @ soft[v] @ S
        W.update(soft)  # where paint also speaks, a line may give way by a pixel or so
        if forms:
            def mold(Q, W):
                made = form.Mold(Q, quads, m["owner"], on, W, forms, fold_spec, middle)
                m["forms"] = made.log
                return made

            sheet.form_trust = float((knobs.get("trust") or {}).get("forms", 0.05))
            sheet.mold = mold
        V, X, m["paint"] = sheen.refine(sheet, paint["views"], paint["held"], strength, seconds=paint["seconds"], hints=paint["hints"], known=paint.get("known"), prove=paint.get("prove", False))
    elif forms:
        made = form.Mold(P, quads, m["owner"], on, W, forms, fold_spec, middle, given)
        Q, turn["still"] = made.fit().place()
        m["forms"] = made.log
        start = fairing.lay(Q, start, quads, folds, turn["still"], made.onto, given)
        V, X, info = fairing.solve(Q, start, quads, folds, on, middle, W, 2.0 * strength, along=along, knobs=turn)
        V = fairing.lay(Q, V, quads, folds, turn["still"], made.onto, given)
        X = fairing.skin(V, quads, folds)
        shift_ = Q - P
    else:
        V, X, info = fairing.solve(P, start, quads, folds, on, middle, W, 2.0 * strength, along=along, knobs=turn)
    by_ = getattr(sheet, "by", 0.0) if paint else shift_
    V, X, _ = fairing.settle(P + by_, V, quads, folds, [seq for n, seq in on.items() if not n.startswith(("F_", "C_"))], middle)
    if not lawless:
        # First the sheet says where the lines want to go. Then every line goes there as one stroke, and the sheet is made again between lines that stand.
        spots, moved = as_strokes(pairs, side, P, X, C, done, middle)
        P2 = X.copy()
        for v, p in spots.items():
            P2[v] = p
        N2 = net.normals(P2, quads)
        W2 = dict(W)
        for v in spots:
            W2[v] = (np.eye(3) - np.outer(N2[v], N2[v])) / 0.15**2 + np.outer(N2[v], N2[v]) / (0.15 if v in given else 1.2) ** 2
        turn.pop("still", None)
        start = V + 0.0
        if forms:
            made = form.Mold(P2, quads, m["owner"], on, W2, forms, fold_spec, middle, given)
            Q, turn["still"] = made.fit().place()
            m["forms"] = made.log
            for v in turn["still"]:
                W2.pop(v, None)
            start = fairing.lay(Q, start, quads, folds, turn["still"], made.onto, given)
        else:
            Q = P2
        for v in W2:
            W2[v] = np.eye(3) / 0.15**2 if v in spots else W2[v]
        V, X, info = fairing.solve(Q, start, quads, folds, on, middle, W2, 2.0 * strength, along=along, knobs=turn)
        if forms:
            V = fairing.lay(Q, V, quads, folds, turn["still"], made.onto, given)
        V, X, _ = fairing.settle(Q, V, quads, folds, [seq for n, seq in on.items() if not n.startswith(("F_", "C_"))], middle)
        _, last = as_strokes(pairs, side, P2, X, C, done, middle)
        moved = {n: moved.get(n, 0.0) + d for n, d in last.items()}
    else:
        moved = {}
    # Pieces of a line that shape nothing go along with their neighbours.
    for n in sorted(set(C) - set(moved) - set(done)):
        for e in (0, -1):
            hit = min(((float(np.linalg.norm(P[v] - C[n][e])), v) for v in photo if side[v] > 0), default=(1e9, 0))
            if hit[0] < 3:
                C[n] = edit.pull(C[n], e, C[n][e] + X[hit[1]] - P[hit[1]])
    return V, X, dict(lines_mm=moved)


def follow(nodes, old, C, done):
    """A finished part has moved its lines. Named points on them come along, and so does every other line that passes there.

    What counts is where a line lies now, not where its hundredth point went: a line that was only divided anew has not moved."""

    box = {n: (X.min(0) - 5, X.max(0) + 5) for n, X in old.items()}
    close = lambda n, p: (p >= box[n][0]).all() and (p <= box[n][1]).all()
    settled = sorted((n for n in old if n in done and n in C), key=lambda n: n.startswith("F_"))  # drawn lines first. A helper line may slide and pulls nothing along

    def shift_at(p):
        names = [n for n in settled if close(n, p) and near(old[n], p)[1] < 2.0]
        names = [n for n in names if not n.startswith("F_")] or names[:1]
        q = p
        for _ in range(40 if len(names) > 1 else 1):  # where all of them pass now
            last, q = q, np.mean([near(C[n], q)[0] for n in names], 0) if names else q
            if np.linalg.norm(q - last) < 1e-3:
                break
        return q - p  # however far. A corner left behind while its lines moved on tears a hole into the metal

    moved = {k: shift_at(np.asarray(p, float)) for k, p in nodes.items() if not isinstance(p, str)}
    spots = [(np.asarray(nodes[k], float), d) for k, d in moved.items()]
    for n in old:
        X = old[n]
        if n in done and n in C:  # it stands. Only what is left between it and the points on it is spread over it
            base = C[n]
            rows = []
            for p, d in spots:
                if close(n, p) and near(X, p)[1] < 2.0:
                    q, _, at = near(base, p + d)
                    rows.append((float(np.interp(at, np.arange(len(base)), edit.measure(base))), p + d - q))
        else:
            base = X
            count, s = np.arange(len(X)), edit.measure(X)
            rows = [(s[e], shift_at(X[e])) for e in (0, -1)]
            T = np.gradient(X, axis=0)
            T /= np.linalg.norm(T, axis=1)[:, None] + 1e-9
            for p, d in spots:
                if close(n, p):
                    _, gap, at = near(X, p)
                    if gap < 2.0 and 0.5 < at < len(X) - 1.5:
                        t = T[int(round(at))]
                        rows.append((float(np.interp(at, count, s)), d - (d @ t) * t))  # along itself a line need not move
        if not rows or max(np.abs(r[1]).max() for r in rows) < 1e-6:
            C[n] = base.copy()
            continue
        s = edit.measure(base)
        t, d = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
        far = np.concatenate([t - 160, t + 160])  # the correction fades out along the line
        far = far[[np.abs(f - t).min() > 100 for f in far]]
        t, d = np.r_[t, far], np.vstack([d, np.zeros((len(far), 3))])
        k = np.argsort(t)
        t, first = np.unique(np.round(t[k], 1), return_index=True)
        d = d[k][first]
        C[n] = base + (PchipInterpolator(t, d, extrapolate=False)(np.clip(s, t[0], t[-1])) if len(t) > 1 else d[:1])
    return {k: p if isinstance(p, str) else (np.asarray(p, float) + moved[k]).tolist() for k, p in nodes.items()}


def on_their_lines(nodes, panels, C):
    """A corner lies on every line that is named to it. The lines have moved, each a little in its own way, so each corner is looked for again where its lines meet"""
    used = defaultdict(set)
    for side in (x for sides in panels.values() for side in sides for x in cage.strings(side)):
        curve, _, path = side.rpartition(":")
        for k in path.split(">"):
            if curve.strip() in C:
                used[k.strip()].add(curve.strip())
    out = dict(nodes)
    for k, names in used.items():
        if k not in nodes or isinstance(nodes[k], str):
            continue
        p = start = np.asarray(nodes[k], float)
        meet = direct.meeting(C, sorted(names), p) if len(names) > 1 else None
        for _ in range(60 if meet is None else 0):
            q = np.mean([near(C[n], p)[0] for n in names], 0)
            if np.linalg.norm(q - p) < 1e-3:
                break
            p = q
        p = p if meet is None else meet
        if np.linalg.norm(p - start) < 40:
            out[k] = p.tolist()
    return out


def told_by_number(nodes, C):
    """The corners that stand at a number, like Belt@x=-300: they do not come along with a line, so the lines that end there have to stay"""
    by = {k for k, v in nodes.items() if isinstance(v, str) and "=" in v}
    return [p for k, p in cage.places(nodes, C).items() if k in by] if by else []


def build(spec, C, sag, cams=None, paint=None, parts=None, ties=(), quick=False):
    look = spec.get("look", [])
    as_drawn = {n: np.array(X, float) for n, X in C.items()}

    def drawing():
        lines = cage.Lines({n: dict(points_mm=X.tolist(), cyclic=False) for n, X in C.items()}, {})
        lines.rename(spec.get("names", {}))
        return lines

    lines = drawing()
    folds = folded(spec.get("folds", {}), lines.curves)
    plan = dict(nodes=spec.get("nodes", {}), panels=spec["panels"], stage="surface", creases={n: cage.from_the_front({k: v for k, v in r.items() if k in ("radius_mm", "fade_mm")}, C.get(n)) for n, r in folds.items()}, rows=spec.get("rows", {}),
                snap_mm=5, push_mm=25, longest_mm=spec.get("longest_mm", 300), **({"even_mm": spec["even_mm"]} if spec.get("even_mm") else {}))  # fmt: skip
    if spec.get("strips"):
        plan["strips"] = spec["strips"]
    if "anew" in spec:
        check(bool(spec.get("net")), "anew: say with net which body the other parts keep their squares from")
        check(spec["anew"] == "hurt" or isinstance(spec["anew"], list) and all(p == "hurt" or any(fnmatchcase(i, p) for i in spec["panels"]) for p in spec["anew"]), "anew: a list of panels of this plan, or hurt for every part that has not come out well yet")
    if "guides" in spec:
        check(spec["guides"] is False or isinstance(spec["guides"], dict) and set(spec["guides"]) <= set(spec["panels"]), "guides: false, or {panel: [[from, to]]} with panels of this plan")
        plan["guides"] = spec["guides"]
    if spec.get("layout"):
        cage.complete(plan, lines)
    strength = float(spec.get("fair", 1.0))
    check(0 <= strength <= 100, "Use fair from 0 (lines rigid) to 100")
    groups = parts_of(plan, lines, look, spec.get("carve"))
    first = list(dict.fromkeys(g[0] for g in groups))[:parts]
    groups = [g for g in groups if g[0] in first]
    knobs = {k: spec.get(k) or {} for k in ("calm", "loose", "trust", "hold")}
    surface = spec.get("surface", None if spec.get("forms") else {})  # sheets are the usual way. forms and "surface": false keep the older ones
    surface = None if surface is False else surface
    if surface is not None:  # a roof and every pane are one bowl each. bowls: more panels that photos show to bend one way, see hollow.py
        crown = surface["crown"] if "crown" in surface else [p for p, r in anatomy.roles_of(spec["panels"], spec.get("anatomy"))[0].items() if r == "roof" or r in ROLES_OF_GLASS]
        surface = dict(surface, crown=sorted({*crown, *(p for p in spec["panels"] if any(fnmatchcase(p, k) for k in surface.get("bowls", ())))}))
    check(all(isinstance(v, (int, float)) and 0.02 <= v <= 100 for t in knobs.values() for v in t.values()), "calm, loose, trust and hold take panel or line patterns with a factor from 0.02 to 100")
    ends = np.vstack([X for X in C.values()])
    about = [float(ends[:, 0].mean()), float(np.median(ends[:, 2]))]
    made, done, used, beside, later = [], set(), set(), defaultdict(list), []
    # The metal of the whole car at once, whatever it is made of. One part after the other means that glass has to live with a border the paint has already settled
    whole = surface is not None and surface.get("whole", bool(surface.get("certain"))) and len(groups) > 1 and strength and spec.get("weave", True) and plan.get("even_mm")
    real_groups = groups
    if whole:
        surface = {**surface, "kinds": {i: g[0] for g in groups for i in g[1]}}
        groups = [("whole", [i for g in groups for i in g[1]], max(g[2] for g in groups))]
    for k, (kind, ids, size) in enumerate(groups):
        part = dict(plan, panels={i: plan["panels"][i] for i in ids}, rows={i: r for i, r in plan["rows"].items() if i in ids}, part_of_car=about)
        if "even_mm" in part:  # a small part needs smaller squares to keep its corners
            part["even_mm"] = float(np.clip(np.sqrt(size) / 4, min(40.0, part["even_mm"]), part["even_mm"]))
        m = cage.build(dict(part, rows={}, even_mm=min(part["even_mm"], SCAFFOLD_MM)) if surface is not None and part.get("even_mm") else part, lines, sag)  # counts set by hand are for the net that stays
        used |= m["names"]
        real = {v for e, found in m["on_line"].items() for v in e if any(not n.startswith("F_") for n in found)}
        middle = {i for i, p in enumerate(m["points"]) if abs(p[1]) < 0.5}
        m["points"] = calm(m["points"], m["quads"], real | middle, [e for e, w in zip(m["sharp"], m["strength"]) if w > 0.3])
        resolve_auto(m, folds)
        if surface is not None:
            knobs["surface"], knobs["gaps"] = surface, spec.get("gaps", {})
        m["rim"] = rims(m["quads"])
        fasten(m, spec.get("gaps", {}))
        m["edges_made"] = crisp(m, folds, tuple(spec.get("inset") or ()))
        if strength:
            for n, L in lines.curves.items():
                C.setdefault(n, L.p)
            before = {n: X.copy() for n, X in C.items()}
            m["control"], m["target"], m["fair"] = even_out(m, C, strength, middle, cams, paint if k == 0 and kind in ("paint", "whole") else None, look, done, knobs, {n: f for n, f in (spec.get("forms") or {}).items() if any(fnmatchcase(str(o).split("~")[0].split(".")[0], k) for o in set(m["owner"]) for k in f.get("panels", ()))}, folds)
            m["points"] = m["target"]
            done |= m["names"]
            carve = {n: p for n, p in (spec.get("carve") or {}).items() if p in ids}
            even = part.get("even_mm") or (100.0 if carve else None)  # a lid is set into a grid, so there it takes one
            tidy = surface is not None and even and spec.get("weave", True) and "sheets_made" in m
            check(tidy or not carve, "inset needs sheets (surface not false, no forms) and weave")
            if tidy:
                tie(C, [x for x in ties if x[0] in m["names"] and x[2] in done])
            if quick:  # only the metal between the lines, which is all that is needed to judge the lines
                car = m
                made.append(dict(m, kind=kind))
                if k + 1 < len(groups):
                    tie(C, [x for x in ties if x[0] not in done and x[2] in done])
                    plan["nodes"] = follow(plan["nodes"], before, C, done)
                    lines = drawing()
                continue
            if tidy or k + 1 < len(groups):
                tie(C, [x for x in ties if x[0] not in done and x[2] in done])  # a line of a part still to come goes along with the one it ends on
                plan["nodes"] = follow(plan["nodes"], before, C, done)
                lines = drawing()
            if whole:
                car = m
                break
            if tidy:
                later.append((k, part, even, carve))
        else:
            m["control"], m["target"] = cage.push(m["topo"], m["points"], 25, {v for e in m["on_line"] for v in e})
        m["kind"] = kind
        made.append(m)
    if quick and not whole:
        return made, lines
    if quick and (surface.get("ask") or surface.get("sketch")):
        return [dict(car, kind="whole")] if whole else made, lines
    if whole:  # one metal, but every material is a mesh of its own
        groups = real_groups
        for k, (kind, ids, size) in enumerate(groups):
            part = dict(plan, panels={i: plan["panels"][i] for i in ids}, rows={i: r for i, r in plan["rows"].items() if i in ids}, part_of_car=about)
            part["even_mm"] = float(np.clip(np.sqrt(size) / 4, min(40.0, part["even_mm"]), part["even_mm"]))
            n = cage.build(dict(part, rows={}, even_mm=min(part["even_mm"], SCAFFOLD_MM)), lines, sag)
            n["rim"] = rims(n["quads"])
            made.append(dict({x: car[x] for x in ("sheets_made", "depth_open", "forms", "strain", "other_way", "turn_conflicts", "unlike", "by_faces", "mirrors", "paint", "fair") if x in car and (k == 0 or x != "strain")}, **{x: n[x] for x in ("points", "quads", "on_line", "rim", "names")}, kind=kind))
            later.append((k, part, part["even_mm"], {n: p for n, p in (spec.get("carve") or {}).items() if p in ids}))
    if quick:  # the nets were only a trial: does everything still have its place now that the metal has moved the lines?
        return [dict(car, kind="whole")], lines
    # Now that all sheets and lines stand the final nets are laid. Paint sets the steps, narrow strips take them on both sides,
    # and what is one plain panel, like glass, comes last, because it can take any
    if later:  # solving sheets and lines together leaves small waves in the lines. Light breaks on them, so they go before anything is built on them
        before = {n: X.copy() for n, X in C.items()}
        faired = {n for n in C if not n.startswith(("F_", "C_"))}
        law.run_on(C, sorted(faired), drawn=as_drawn)  # and where two lines go on into each other both swerve to the point they share
        carry(C, before, {n for n in faired if len(C[n]) != len(before[n]) or np.abs(C[n] - before[n]).max() > 0.01})
        most = float(spec.get("taut_mm", 1.0)) if spec.get("rules", True) else 0.0
        if most:
            law.strung(C, sorted(faired), most, pins=told_by_number(plan["nodes"], C), drawn=as_drawn)
        for n in faired if not most else ():
            C[n] = law.fair(C[n])
        tie(C, ties)
        plan["nodes"] = follow(plan["nodes"], before, C, faired)
    if later and spec.get("bands"):  # the sheets have moved each line a little in its own way. A moulding gets its one width back
        before = {n: X.copy() for n, X in C.items()}
        banded(C, as_wide(C, spec["bands"]))
        carry(C, before, set(spec["bands"]))
        tie(C, ties)
        plan["nodes"] = follow(plan["nodes"], before, C, set(spec["bands"]))
    over_there = [p for k, _part, even, _carve in later for p in banks(made[k], even, C)]
    map_ = None  # wide squares only where nothing would be lost
    if later and spec.get("even_mm") and float(spec["even_mm"]) > SCAFFOLD_MM and spec.get("dense", True):
        map_ = dense.field([(m["points"], m["quads"], m["owner"]) for m in ([car] if whole else [made[k] for k, *_ in later])], float(spec["even_mm"]), lids=[np.vstack([C[f"{c}_{i}"] for i in range(4)]) for *_, inset in later for c in inset if f"{c}_3" in C])
    loose_lids, nets, nets_told, laid = [], [], [], []

    def dressed(k, n, carve):
        """The net of one material on its finished sheets"""
        n["rim"] = rims(n["quads"])
        fasten(n, spec.get("gaps", {}))
        n["edges_made"] = crisp(n, folds, tuple(spec.get("inset") or ()))
        return dict(renet(bare[k], n, C, folds, tuple(spec.get("gaps") or ()), carve), kind=bare[k]["kind"])

    bare = {k: made[k] for k, *_ in later}
    for k, part, even, carve in sorted(later, key=lambda x: (x[0] > 0, len(x[1]["panels"]) == 1 and not slim(made[x[0]], x[2]), -groups[x[0]][2])):
        m = made[k]
        plan["nodes"] = on_their_lines(plan["nodes"], part["panels"], C)
        lines = drawing()
        apart, divided = {}, [g for g in spec.get("gaps") or {} if not any(fnmatchcase(f"{c}_0", g) for c in carve)]
        wide = map_ and map_.upto(even)
        what = stay.key(dict(part, even_mm=even, wide=wide), carve, divided)
        kept, anew, why = stay.follow(spec["net"], what, lines, folds, cage.FOLD_MM, spec.get("anew")) if spec.get("net") else (None, set(part["panels"]), None)
        if kept:
            apart = {c: carve[c] for c in kept["apart"]}
            carve = {c: p for c, p in carve.items() if c not in apart}
        stretch_ = stay.STRETCH[stay.tried(spec["net"], what, anew) % len(stay.STRETCH)] if spec.get("net") and anew else 1.0  # laid in the same way it would only come out the same
        by_name = {name: c.p for name, c in lines.curves.items()}
        shape_ = lambda net_: dict(net_, points=stay.unpinched(dict(net_, points=stay.uncrushed(net_, by_name)[0]), by_name)[0])
        n = None if anew else shape_(kept)
        while n is None:
            here = {name: [*beside.get(name, ()), *X] for name, X in stay.edges_beside(kept).items()} if kept else {}
            some = dict(part, panels={i: s for i, s in part["panels"].items() if i in anew}, rows={i: x for i, x in part["rows"].items() if i in anew})
            try:
                n = cage.build(dict(some, beside={**beside, **here}, banks=over_there, even_mm=even * stretch_, wide=wide and wide.upto(even, stretch_), nodes=plan["nodes"], snap_mm=3, weave=True, carve={c: p for c, p in carve.items() if p in anew}, detach=divided), lines, sag)
                grown = kept and stay.slit(kept, n, divided)
                if grown:  # the new part and one that stayed are one sheet along this line
                    kept, anew, why, n = None, set(part["panels"]), f"it is one net along {grown} now", None
                    apart, carve = {}, {**carve, **apart}
                    continue
                n = shape_(stay.together([kept, n]) if kept else n)
            except ValueError as error:
                crowded = [c for c in carve if "No calm block" in str(error) and re.search(rf"\b{re.escape(c)}\b", str(error))]
                if not crowded:
                    raise
                apart |= {c: carve[c] for c in crowded}  # too close to an edge to be set in. Bending the squares of the panel around it would spoil both
                carve = {c: p for c, p in carve.items() if c not in apart}

        def lay_again(names, rest, free, stretch, part=part, even=even, carve=carve, divided=divided, wide=wide):
            here = {name: [*(() if free else beside.get(name, ())), *X] for name, X in stay.edges_beside(rest).items()} if rest else {}
            some = dict(part, panels={i: s for i, s in part["panels"].items() if i in names}, rows={i: x for i, x in part["rows"].items() if i in names})
            return shape_(cage.build(dict(some, beside={**({} if free else beside), **here}, banks=over_there, even_mm=even * stretch, wide=wide and wide.upto(even, stretch), nodes=plan["nodes"], snap_mm=3, weave=True, carve={c: p for c, p in carve.items() if p in names}, detach=divided), lines, sag))

        if beside and not kept:  # a lamp or a pane between finished parts takes its steps from them. Where that turns its rows across its own edges it is better off with steps of its own
            was, had = leans(n, wide or float(even)), n
            for stretch in (1.0, 0.8, 0.7) if was[0] > 0.15 or was[1] > 0.4 else ():
                try:
                    own_steps = lay_again(set(part["panels"]), None, True, stretch)
                except ValueError:
                    continue
                if sum(leans(own_steps, wide or float(even))) < 0.85 * sum(leans(n, wide or float(even))) and stay.crushed(own_steps["points"], own_steps["quads"]) <= stay.crushed(had["points"], had["quads"]) + 0.05:
                    n = own_steps
            if n is not had:
                nets_told.append(dict(material=m["kind"] if "kind" in m else groups[k][0], own_steps=True, across_share=[round(x[0], 3) for x in (was, leans(n, wide or float(even)))], askew_deg=[round(60 * x[1], 1) for x in (was, leans(n, wide or float(even)))]))
        n, again = stay.untangle(n, lines, what, folds, cage.FOLD_MM, lay_again, apart, divided, ease=shape_, former=spec["net"] if spec.get("net") else (), proven=(kept or {}).get("proven", ()), flow=lambda x: sum(leans(x, wide or float(even))))
        anew = set(anew) | {i for a in again for i in a["panels"]}
        nets_told.append(dict(material=m["kind"] if "kind" in m else groups[k][0], stayed=not anew, **({"untangled": again} if again else {}), **({"laid_anew": sorted(anew)} if anew and kept else {}), **({"why": why} if why else {}), **({"passed_over": p} if (p := {t: x for t, x in ((kept or {}).get("passed") or {}).items() if x}) else {})))
        nets.append(stay.pack(n, lines, what, apart))
        laid.append((k, what, carve, wide or float(even)))
        used |= n["names"]
        made[k] = dressed(k, n, carve)
        for name, X in sides_of(made[k]).items():  # the next part takes its steps from this one, so the squares meet across the gap
            beside[name] += X
        loose_lids += [(c, m) for c in apart]
    if map_ and spec.get("fewer", True):  # each part has let go of the rows that nobody needed there. Those that only pass through go now, over all gaps at once
        lines = drawing()
        fewer_, _gone = fewer.run(nets, [size for *_, size in laid], folds, plan["creases"])
        for i, (k, what, carve, _size) in enumerate(laid):
            if fewer_[i]["points"] is nets[i]["points"]:
                nets[i] = fewer_[i]
                continue
            n, lost, why = stay.follow([fewer_[i]], what, lines, folds, cage.FOLD_MM)
            if n is None or lost:
                nets_told.append(dict(material=bare[k]["kind"], rows_stay=why))
                continue
            by_name = {name: c.p for name, c in lines.curves.items()}
            n = dict(n, points=stay.unpinched(dict(n, points=stay.uncrushed(n, by_name)[0]), by_name)[0])
            nets_told.append(dict(material=bare[k]["kind"], squares_before=len(nets[i]["quads"]), squares=len(fewer_[i]["quads"])))
            nets[i], made[k] = stay.pack(n, lines, what, json.loads(str(fewer_[i]["said"]))["apart"]), dressed(k, n, carve)
    for c, host in loose_lids:
        plan["nodes"] = {**plan["nodes"], **{f"{c}.{i}": np.asarray(C[f"{c}_{i}"][0]).tolist() for i in range(4)}}
        made.append(laid_on(c, spec["carve"][c], host, dict(plan, rows={}, part_of_car=about), C, drawing(), sag, folds, material(c, spec.get("look") or [])))
        used |= {f"{c}_{i}" for i in range(4)}
    for m in made:
        press(m, folds, C)
        m["edges_made"] = [x for x in rolled(m, int(spec.get("level", 3))) if x["line"] in folds]
    lost = sorted(set(folds) - used - {n for n, c in lines.curves.items() if n not in used})
    check(parts or not lost, "folds: these lines are not edges of the cage: " + ", ".join(lost))
    out = join(made)
    if spec.get("even_mm"):  # mm that a square should have, place by place
        out["want"] = dense.at(map_ if later and map_ is not None else float(spec["even_mm"]), out["points"][out["quads"]].mean(1))
    out["resolved_folds"] = folds
    out["kept_nets"], out["nets_told"] = nets, nets_told
    told = {r["line"] for r in out["edges_made"]}
    out["edges_made"] += [dict(line=n, between_materials=True) for n in sorted(set(folds) & used - told)]  # its edge is the joint, not a fold
    return out, lines


def join(made):
    """All parts side by side in one table. No point is shared between two of them."""
    out = dict(sharp=[], pins={}, rim=[], cut=set(), shut=set(), rows={}, on_line=defaultdict(set), owner=[], faults=[], edges_made=[], depth_open={}, paint=None, parts=[], net=[])
    n, rolls = 0, []
    for m in made:
        add = lambda e: tuple(int(x) + n for x in e)
        out["sharp"] += [add(e) for e in np.asarray(m["sharp"], int).reshape(-1, 2)]
        rolls.append(np.asarray(m["roll"][0], int).reshape(-1, 2) + n)
        out["rim"] += [add(e) for e in m["rim"]]
        out["cut"] |= {add(e) for e in m["cut"]}
        out["rows"] |= stay.rows(m)
        out["shut"] |= {add(e) for e in m.get("shut", ())}
        out["pins"] |= {int(v) + n: a for v, a in m["pins"].items()}
        for e, found in m["on_line"].items():
            out["on_line"][add(e)] |= found
        out["owner"] += list(m["owner"])
        out["faults"] += list(m["faults"])
        out["edges_made"] += m["edges_made"]
        out["depth_open"] |= {k: v for k, v in m.get("depth_open", {}).items() if k not in out["depth_open"]}
        out["paint"] = out["paint"] or m.get("paint")
        if m.get("woven"):
            w = m["woven"]
            out["net"].append(dict(material=m["kind"], divided=w.get("divided"), guides=w.get("guides"), square_corners=w.get("square_corners"), **{k: v for k, v in w["after"].items() if k != "worst"}, matched=w["matched"], parts=[dict(panels=p["part"], quads=p["after"]["quads"], square_mean=p["after"]["square_mean"], changes=[dict(kind=d["kind"], at_mm=d.get("at_mm"), line=d.get("line")) for d in p["done"]]) for p in w["parts"]], worst=w["after"]["worst"][:5]))
        out["forms"] = (out.get("forms") or {}) | (m.get("forms") or {})
        out["strain"] = (m.get("strain") or {}) | (out.get("strain") or {})
        out["other_way"] = (out.get("other_way") or {}) | (m.get("other_way") or {})
        out["turn_conflicts"] = (out.get("turn_conflicts") or {}) | (m.get("turn_conflicts") or {})
        out["unlike"] = (out.get("unlike") or {}) | (m.get("unlike") or {})
        out["by_faces"] = (out.get("by_faces") or {}) | (m.get("by_faces") or {})
        out["mirrors"] = (out.get("mirrors") or {}) | (m.get("mirrors") or {})
        out["parts"].append(dict(material=m["kind"], panels=sorted({str(o).split("~")[0].split(".")[0] for o in m["owner"]}), quads_per_half=len(m["quads"]) // 2))
        m["shifted"] = np.asarray(m["quads"]) + n
        n += len(m["points"])
    for k in ("points", "control", "target"):
        out[k] = np.vstack([m[k] for m in made])
    out["quads"] = np.vstack([m["shifted"] for m in made])
    out["bevel"] = np.concatenate([m["bevel"] for m in made])
    out["roll"] = (np.vstack(rolls), *(np.concatenate([np.asarray(m["roll"][i], float).reshape(-1) for m in made]) for i in (1, 2)), [x for m in made for x in m["roll"][3]])
    out["strength"] = np.concatenate([np.asarray(m["strength"], float).reshape(-1) for m in made])
    return out


def rows_told(m, issues):
    """The house rules for squares, checked: how large they are part by part, whether the rows run along the edges, and what the first row beside an edge or a crease looks like"""
    if m.get("want") is None:
        return None
    P, Q, owner = np.asarray(m["points"], float), np.asarray(m["quads"], int), m["owner"]
    lines = [e for e, found in m["on_line"].items() if any(not n.startswith(("F_", "C_")) for n in found)]
    told = along.report(P, Q, owner, lines, m["want"])
    area = np.linalg.norm(np.cross(P[Q[:, 2]] - P[Q[:, 0]], P[Q[:, 3]] - P[Q[:, 1]]), axis=1) / 2
    parts = []
    for names, fs in stay.pieces(Q, owner):
        most = max(names, key=lambda n: sum(area[f] for f in fs if anatomy.base(owner[f]) == n))
        parts.append((float(area[fs].sum()), most, round(float(np.sqrt(area[fs].mean())))))
    told["sizes_mm"] = {n: s for a, n, s in sorted(parts, reverse=True) if a > 5e4}
    for r in told["against"]:
        if r["share"] > 0.25 and r["cm2"] > 60:
            flag(issues, "FLOW_ACROSS", r["panel"], f"The rows run across the edges of this panel, {r['degrees']} degrees askew on {r['cm2']} cm2. Give it a guide line from one edge straight over to the other, or divide the panel along the way the metal runs.", cm2=r["cm2"], degrees=r["degrees"], xyz_mm=r["at_mm"])
    for r in told["crowds"][:6]:
        if r["squares"] > 5:
            flag(issues, "ROWS_CROWD", r["panel"], "Rows a neighbour needs run on through this panel, three where one would do. A guide line or an inner corner in the plan ends them.", "REVIEW", squares=r["squares"], xyz_mm=r["at_mm"])
    if told["like_triangles_at_edges"] > 0.02 * len(Q) / 2:
        flag(issues, "TRIANGLE_AT_EDGE", told["corners"][0]["panel"], f"{told['like_triangles_at_edges']} squares beside an edge or a crease are triangles to the eye.", "REVIEW", places=told["corners"][:8])
    if told["front_row_uneven"] > 0.3:
        flag(issues, "FRONT_ROW_UNEVEN", "cage", "The first row beside the edges changes its width along the way, and the edge puckers under subdivision.", "REVIEW", share=told["front_row_uneven"])
    return told


def needles(plan, lines, least=17.0):
    """Corners of the panel plan so pointed that no net of squares can fill them, and edges without a line that all but lie on one.
    The metal folds over itself there, however well the lines are drawn. -> panel, place, the two edges, degrees"""
    rows = []
    for p in cage.net.resolve(cage.layout(plan, lines)[0], lines.curves):
        ring = [q for side in p["sides"] for q in side]
        X = [q["path"].at(np.linspace(q["a"], q["b"], max(9, int(abs(q["b"] - q["a"]) * q["path"].length / 3) + 1))) for q in ring]
        size = sum(abs(q["b"] - q["a"]) * q["path"].length for q in ring)
        for i in range(len(X)):
            one, two = X[i - 1][::-1], X[i]
            reach = min(30.0, 0.12 * size)
            u, v = (Y[np.argmin(np.abs(np.linalg.norm(Y - Y[0], axis=1) - reach))] - Y[0] for Y in (one, two))
            deg = float(np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9), -1, 1))))
            if deg < least:
                rows.append(dict(panel=str(p["id"]), at_mm=two[0].round().astype(int).tolist(), deg=round(deg)))
    return rows


def slivers(plan, lines, folds, want):
    """Strips between two character lines that end in a needle although both lines have faded there. Nobody sees where faded lines run, but the squares beside them have to follow: a row 10 mm wide next to rows of 80.
    -> panel, place, how wide it is, the edit that opens it. want: mm that a square should have"""
    rows = []
    for p in cage.net.resolve(cage.layout(plan, lines)[0], lines.curves):
        if len(p["sides"]) != 4:
            continue
        long = lambda side: sum(abs(q["b"] - q["a"]) * q["path"].length for q in side)
        for i in range(4):
            one, end, two = p["sides"][i - 1], p["sides"][i], p["sides"][(i + 1) % 4]
            a, b = one[-1]["path"].name, two[0]["path"].name
            wide = long(end)
            if a not in folds or b not in folds or a == b or wide > 0.4 * want or min(long(one), long(two)) < 3 * want:
                continue
            where = [end[0]["path"].at(end[0]["a"]), end[-1]["path"].at(end[-1]["b"])]
            at, faded = [], []
            for n, x in zip((a, b), where):
                X = np.asarray(lines.curves[n].p, float)
                e = 0 if np.linalg.norm(X[0] - x) < np.linalg.norm(X[-1] - x) else -1
                f = folds[n] if isinstance(folds[n], dict) else {}
                fade = f.get("fade_mm") or [0, 0]
                fade = fade if isinstance(fade, (list, tuple)) else [fade, fade]
                faded.append(np.linalg.norm(X[e] - x) < 6 and float(fade[e]) > want)
                at.append("start" if e == 0 else "end")
            if all(faded):
                to = int(5 * round(0.09 * want))
                rows.append(dict(panel=str(p["id"]), at_mm=np.mean(where, 0).round().astype(int).tolist(), wide_mm=round(wide, 1), edit=dict(op="open", line=f"{a}@{at[0]}", **{"from": b}, to_mm=to)))
    return rows


def hooks(X, N, share=0.18, least=250.0, limit=6.0):
    """Ends of a line that leave the way the line was going, in depth. There few photos agree, and the sheet gets a pit or a horn.

    X: points, N: which way depth is at each point. Returns (end 0 or -1, mm it stands out)"""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
    if s[-1] < least or len(X) < 8:
        return []
    # a line that one calm rule describes from end to end has no hook, however much it curves round a corner of the car
    B = law.bezier(s / s[-1], 5)
    calm = np.linalg.norm(X - B @ np.linalg.lstsq(B, X, rcond=None)[0], axis=1)
    out = []
    for e, S in ((0, s), (-1, s[-1] - s)):
        if calm[S <= min(share * s[-1], 160.0)].max() < 0.25 * limit:
            continue
        reach = min(share * s[-1], 160.0)
        near_, far = S <= reach, (S > reach) & (S <= 4 * reach)
        if far.sum() < 4:
            continue
        n = N[near_].mean(0)
        n /= np.linalg.norm(n) + 1e-12
        # what the line does further in, carried on to its end; the side view of the line must be calm, or it is a real corner
        d, t = X @ n, S / reach
        k = np.polyfit(t[far], d[far], 2)
        side = X - d[:, None] * n
        miss = np.linalg.norm(side[e] - np.array([np.polyval(np.polyfit(t[far], side[far, i], 2), 0) for i in range(3)]))
        off = float(d[e] - np.polyval(k, 0))
        rest = np.abs(d[far] - np.polyval(k, t[far])).max()
        if off > max(limit, 4 * rest) and miss < 2 * off:  # sheet metal bows out in the middle, so an end that dips in is normal
            out.append((e, off))
    return out


def sways(C, folds, most=1):
    """Drawn lines that change the side they bend to more than once in one view. Car lines are straight or calm bows, now and then an S.

    A door gap may break where it crosses a character line, because there it shows the section of the body."""
    crease = [X for n, X in C.items() if any(fnmatchcase(n, k) for k in folds)]
    out = {}
    for n, X in C.items():
        if n.startswith(("F_", "C_")) or len(X) < 5:
            continue
        by = defaultdict(list)
        for r in law.swings(X):
            p = np.asarray(r["at"], float)
            if not any(Y is not X and near(Y, p)[1] < 45 for Y in crease):
                by[r["view"]].append(r)
        worst = max(by.values(), key=lambda r: (len(r), max(x["mm"] for x in r)), default=[])
        if len(worst) > most:
            out[n] = worst
    return out


def paint_views(spec, folder, cams, details):
    """The photos whose paint bends the sheet, and those kept back to prove it"""
    raw = spec["paint"]
    ok = {"images", "drawings", "hold_out", "cameras", "skip", "hide", "hints", "seconds", "known", "prove"}
    check(isinstance(raw, dict) and not set(raw) - ok, "paint holds images, drawings, hold_out, cameras, skip, hide, hints, seconds")
    check(cams is not None, "paint needs cameras")
    cams = {**cams, **(read((folder / raw["cameras"]).resolve(strict=True))["cameras"] if raw.get("cameras") else {})}
    images = raw.get("images", {} if raw.get("drawings") else None)
    base = folder
    if isinstance(images, str):
        base = (folder / images).resolve(strict=True).parent
        images = read((folder / raw["images"]).resolve(strict=True))
        images = images.get("images", images)
    check(isinstance(images, dict) and (len(images) >= 3 or raw.get("drawings")), "paint.images holds view: photo, or the trace request. Give three or more")
    images = {v: base / f for v, f in images.items()}
    images.update({v: folder / f for v, f in raw.get("hold_out", {}).items()} if isinstance(raw.get("hold_out"), dict) else {})
    held = list(raw.get("hold_out", []))
    check(held or not images, "Name one or two photos in paint.hold_out. They take no part and show whether the new shape is true")
    lost = sorted(v for v in images if v not in cams) + sorted(v for v in held if v not in images)
    check(not lost, "No camera or photo for " + ", ".join(lost))
    from tracer import pack

    views = []
    for v, f in images.items():
        im = cv.imread(str(f.resolve(strict=True)))
        check(im is not None and im.shape[:2] == (cams[v]["height"], cams[v]["width"]), f"{v}: photo and camera have different sizes")
        views.append((v, im, pack(cams[v]), (cams[v]["width"], cams[v]["height"])))
    for v, r in (raw.get("drawings") or {}).items():  # a drawing without perspective shows how each place faces, with no reflections in between
        check(v in cams and isinstance(r, dict) and r.get("only"), f"paint.drawings: {v} needs a camera, an image and only: the panels it shows as they are")
        im = cv.imread(str((folder / r["image"]).resolve(strict=True)))
        check(im is not None and im.shape[:2] == (cams[v]["height"], cams[v]["width"]), f"{v}: drawing and camera have different sizes")
        views.append((v, im, pack(cams[v]), (cams[v]["width"], cams[v]["height"]), list(r["only"])))
        if r.get("lamp"):  # degrees to the right and up, and how sharp its gloss is. All drawings of one set have the same
            sheen.LAMPS[v] = np.r_[np.tan(np.radians(np.asarray(r["lamp"], float)[:2])), np.log(r["lamp"][2] if len(r["lamp"]) > 2 else 100.0)]
    seconds = float(raw.get("seconds", 90))
    check(10 <= seconds <= 900, "Use paint.seconds from 10 to 900")
    hide = [X for n, X in details.items() if any(fnmatchcase(n, p) for p in raw.get("hide", []))]
    return dict(views=[x for x in views if x[0] not in held], held=[x for x in views if x[0] in held], skip=raw.get("skip", []), hints=raw.get("hints", {}), known=raw.get("known"), prove=bool(raw.get("prove")), seconds=seconds, hide=np.vstack(hide) if hide else None)


def missing_work(spec, m, lines_now, gaps, part, deep, open_ends, issues):
    """What was agreed for every car and is not there yet, in plain words. references/agreed.md says why each point is asked for."""
    out = []
    if not lines_now:
        out.append("character lines have no strength or bevel (folds)")
    bare = [r["line"] for r in lines_now if r["kind"] == "none" or r["turn_deg"] < 4]
    if bare:
        out.append("character lines without a visible edge: " + ", ".join(bare[:12]))
    if not deep:
        out.append("no shut line is cut (gaps)")
    if any(i["code"] == "GAP_NOT_CUT" for i in issues):
        out.append("some shut lines are named but not cut")
    if open_ends:
        out.append(f"{len(open_ends)} line ends touch nothing")
    sway = [i["where"] for i in issues if i["code"] == "LINE_SWAYS"]
    if sway:
        out.append("lines that sway: " + ", ".join(sway[:12]))
    if not spec.get("look"):
        out.append("no materials given, so nothing is separated by material (look)")
    if not spec.get("even_mm"):
        out.append("the net is not even (even_mm)")
    if not (m.get("paint") or {}).get("used"):
        out.append("the sheet was not compared with the light in photos (paint)")
    off = [i["where"] for i in issues if i["code"] in ("SKIN_OFF_LINE", "PANEL_CORNER", "END_STANDS_OUT")]
    if off:
        out.append("places to repair: " + ", ".join(sorted(set(off))[:12]))
    return out


def shifts(changes, before, C, cams):
    """What an edit means in the photos: how far the line now lies from where it was traced"""
    from tracer import pack, shoot

    for row in changes:
        n = row["line"].partition("@")[0]
        if n not in before or n not in C:
            continue
        old = before[n]
        d = np.array([near(C[n], p)[0] for p in old])
        px = {}
        for v, c in cams.items():
            size = (c["width"], c["height"])
            a, b = (shoot(pack(c), size, q) for q in (old, d))
            px[v] = float(np.linalg.norm(a - b, axis=1).max() * 1000 / max(size))
        v = max(px, key=px.get)
        row["photo_shift_px_per_1000"] = dict(photo=v, px=round(px[v], 1))


def prepare(spec, base):
    """Everything before the first polygon: lines read, edited, tied. base: the folder the names in spec start from"""
    check(not set(spec) - FIELDS, "Unexpected field: " + ", ".join(sorted(set(spec) - FIELDS)))
    check(spec.get("lines") and (spec.get("panels") or spec.get("layout")), "Supply lines and panels, or a layout")
    spec = cage.merge(dict(spec), base)  # generated panels and loaded nets belong to this build
    raw = read((base / spec["lines"]).resolve(strict=True))
    C = {p["id"]: p["marks_mm"] for p in raw["paths"]} if "paths" in raw else raw
    C = {n: np.asarray(X, float) for n, X in C.items()}
    check(all(X.ndim == 2 and X.shape[1] == 3 and len(X) >= 2 for X in C.values()), "lines holds name: [[x, y, z], ...] in mm")
    projection = None
    if spec.get("project_gaps"):
        import infer
        projection = infer.project_gaps(spec["project_gaps"], base, C, spec)
    tol = float(spec.get("weld_mm", 8))
    check(0 <= tol <= 15, "Use weld_mm from 0 to 15")
    for X in C.values():
        X[np.abs(X[:, 1]) < 1, 1] = 0
    details, sides, free = {}, {}, set()
    for f in [spec["details"]] if isinstance(spec.get("details"), str) else spec.get("details", []):
        f = (base / f).resolve(strict=True)
        details.update({n: np.asarray(X, float) for n, X in read(f).items()})
        if (f.parent / "report.json").is_file():
            found = read(f.parent / "report.json").get("wires", [])
            sides.update({r["line"]: r["side"] for r in found})
            free |= {r["line"] for r in found if r.get("free")}
    double = sorted(set(details) & set(C))
    check(not double, "A detail has the name of a line: " + ", ".join(double))
    welded = close_ends(C, tol) if tol else 0  # ends that belong together are together before anything moves
    before = {n: X.copy() for n, X in {**C, **details}.items()}
    spec["nodes"] = dict(spec.get("nodes", {}))
    both, small = {**C, **details}, set(details)
    ops = spec.get("edits", [])
    small |= {o["name"] for o in ops if o.get("op") == "offset" and o.get("line") in small and o.get("name")}
    changes = edit.apply(both, ops, spec["nodes"])
    C, details = ({n: X for n, X in both.items() if (n in small) == k} for k in (False, True))
    told = dict(widths=[], run_on=[])
    if spec.get("rules", True):  # what is nearly equal is made equal, see rules.py
        told["run_on"] = rules.run_on(C)
        most = float(spec.get("taut_mm", 1.0))
        check(0 <= most <= 4, "taut_mm: how far a line may leave its reading to run straight or in one bow, from 0 to 4 mm")
        old = {n: X.copy() for n, X in C.items()}
        told["taut"] = law.strung(C, [n for n in sorted(C) if not n.startswith(("F_", "C_"))], most, pins=told_by_number(spec["nodes"], C)) if most else {}
        if most:
            spec["nodes"] = follow(spec["nodes"], old, C, set(told["taut"]))
        own = spec["rules"] if isinstance(spec.get("rules"), dict) else {}
        check(not set(own) - {"leave"}, 'rules: false, or {"leave": [lines whose width is meant to change]}')
        sheet = spec.get("surface") if isinstance(spec.get("surface"), dict) else {}
        more, told["widths"] = rules.widths(C, spec["panels"], spec.get("look") or [], set(spec.get("bands") or ()), sheet.get("fixed", ()), [*own.get("leave", ()), *(n for o in ops if o.get("op") == "form" for n in o["lines"])])  # what was laid on one form is not moved off it for the sake of a width
        spec["bands"] = {**more, **(spec.get("bands") or {})}
        told["waists"] = rules.waists(C, spec["panels"], spec.get("look") or [], [*own.get("leave", ()), *spec["bands"]])
    if spec.get("bands"):
        old = {n: X.copy() for n, X in C.items()}
        banded(C, spec["bands"])
        carry(C, old, set(spec["bands"]))
        spec["nodes"] = on_their_lines(spec["nodes"], spec["panels"], C)
    for name, f in (spec.get("faces") or {}).items():  # one pressed face: its lines lie on one form, in every body made of this plan. A pull moves them in depth again and again where no photo knows it
        check(isinstance(f, dict) and set(f) <= edit.OPS["form"], f"faces.{name}: " + ", ".join(sorted(edit.OPS["form"])))
        told.setdefault("faces", {})[name] = edit.one_form(C, f, spec["nodes"])
    if spec.get("faces"):  # a corner in the middle of a line that was drawn along by its end goes with it
        spec["nodes"] = on_their_lines(spec["nodes"], spec["panels"], C)
    if spec.get("ridges"):
        def corner_(k, spec, C):
            v = spec["nodes"].get(k, k)
            return cage.locate(v, cage.Lines({n: dict(points_mm=np.asarray(X).tolist(), cyclic=False) for n, X in C.items()}, {}), {}) if isinstance(v, str) else np.asarray(v, float)

        authored = spec.get("folds") or {}
        told["ridges"] = ridge.laid(spec, C, corner_, lambda s: anatomy.roles_of(s["panels"], s["anatomy"])[0] if "anatomy" in s else {})
        generated = {r["line"]: spec["folds"][r["line"]] for r in told["ridges"]}
        requested = folded(authored, generated)
        # Layout writes literal names into the plan. Restore any same-spelled
        # authored pattern before putting the generated rule under an escaped key.
        for name in generated:
            if name != escape(name):
                if name in authored:
                    spec["folds"][name] = authored[name]
                else:
                    del spec["folds"][name]
        for row in told["ridges"]:
            name = row["line"]
            # Layout supplies a round edge by default. Keep a turn measured on that
            # line, including its named direction, when the panel is split again.
            rule = generated[name]
            if turn_profile.degrees(requested.get(name), name) is not None:
                rule = {**rule, **requested[name]}
            spec["folds"][escape(name)] = rule
            parent, child = row["panels"]
            surface = spec.get("surface") or {}
            for key in ("crown", "bowls"):
                panels = surface.get(key) or ()
                if any(fnmatchcase(parent, k) for k in panels) and not any(fnmatchcase(child, k) for k in panels):
                    surface[key] = [*panels, child]
    if spec.get("frames"):
        spec["panels"] = dict(spec["panels"])
        table = cage.Lines({n: dict(points_mm=X.tolist(), cyclic=False) for n, X in C.items()}, {})
        casing.framed(spec, C, lambda k: cage.locate(spec["nodes"][k], table, {}) if isinstance(spec["nodes"].get(k), str) else np.asarray(spec["nodes"][k], float))
    if "anatomy" in spec and spec.get("panels"):  # where two parts meet a line is drawn, always
        table = cage.Lines({n: dict(points_mm=X.tolist(), cyclic=False) for n, X in C.items()}, {})
        places = {k: cage.locate(v, table, {}) if isinstance(v, str) else np.asarray(v, float) for k, v in spec["nodes"].items()}
        spec["panels"], more = anatomy.borders(spec["panels"], anatomy.roles_of(spec["panels"], spec["anatomy"])[0], places, C)
        C.update(more)
        told["borders"] = {n: round(float(np.linalg.norm(np.diff(X, axis=0), axis=1).sum()), 1) for n, X in more.items()}
        if more and isinstance(spec.get("gaps"), (dict, list)):
            spec["gaps"] = {**(spec["gaps"] if isinstance(spec["gaps"], dict) else dict.fromkeys(spec["gaps"])), **dict.fromkeys(more)}
    cams = read((base / spec["cameras"]).resolve(strict=True))["cameras"] if spec.get("cameras") else None
    if spec.get("net") and isinstance(spec["net"], (str, list)) and all(isinstance(x, str) for x in np.atleast_1d(spec["net"])):  # the polygons of earlier bodies go along with the lines
        nets = []
        for f in ((base / x).resolve(strict=True) for x in np.atleast_1d(spec["net"]).tolist()):
            said = read(f / "report.json").get("issues", []) if f.is_dir() and (f / "report.json").is_file() else []
            damaged = sorted({anatomy.base(i["where"]) for i in said if i["code"] == "SHEET_NICKED" and i["severity"] == "FAIL"})  # squares that folded are no squares to keep
            hurt = Counter()
            for i in said:
                if i["severity"] == "FAIL" and i["code"] in stay.HURTS:
                    hurt[anatomy.base(i["where"])] += stay.HURTS[i["code"]] or min(float(i.get("deg") or 0), 40.0)
            nets += [dict(n, folded=damaged, hurt=dict(hurt)) for n in stay.load(f / "net.npz" if f.is_dir() else f)]
        spec["net"] = nets
    for k in ("certain", "metal", "rim"):
        if isinstance(spec.get("surface"), dict) and isinstance(spec["surface"].get(k), str):
            spec["surface"] = dict(spec["surface"], **{k: read((base / spec["surface"][k]).resolve(strict=True))})
    if isinstance(spec.get("surface"), dict) and isinstance(spec["surface"].get("mirror"), dict):
        spec["surface"] = dict(spec["surface"], mirror=mirror.asked(spec["surface"]["mirror"], cams))
    if cams:
        shifts(changes, before, both, cams)
    welded += close_ends(C, tol) if tol and spec.get("edits") else 0
    for n, panel in (spec.get("inset") or {}).items():
        check(n in details and panel in spec["panels"], f"inset {n}: give a closed detail line and the panel it lies in")
        C[n] = details.pop(n)
        inset(spec, C, n, panel)
    sweeps = {}
    for n, r in (spec.get("sweeps") or {}).items():
        check(isinstance(r, dict) and {"top", "base", "width_mm"} <= set(r) and set(r) <= {"top", "base", "width_mm", "material", "bar_mm", "foot_mm", "web"}, f"sweeps {n}: give top, base, width_mm and material, for a raised rail bar_mm, foot_mm and web")
        both = {**C, **details}
        check(r["top"] in both and r["base"] in both, f"sweeps {n}: unknown line")
        sweeps[n] = dict(top=np.round(both[r["top"]], 3).tolist(), base=np.round(both[r["base"]], 3).tolist(), width_mm=float(r["width_mm"]), material=r.get("material", "plastic"), **{k: r[k] for k in ("bar_mm", "foot_mm", "web") if k in r})
    if spec.get("rules", True) and spec.get("gaps"):
        told["joined"] = edit.joined(C, [n for n in C if not n.startswith(("F_", "C_")) and any(fnmatchcase(n, g) for g in spec["gaps"])])
    ties = []
    for n, X in C.items():
        for e in (0, -1):
            hit = min(((near(Y, X[e]), k) for k, Y in C.items() if k != n), key=lambda h: (h[0][1] > 1.0, h[1].startswith(("F_", "C_")), h[0][1]), default=((None, 9, 0), ""))  # a drawn line never follows a helper line if another drawn one meets it there
            if hit[0][1] < 1.0:
                ties.append((n, e, hit[1], edit.share(C[hit[1]], hit[0][2])))
    return dict(spec=spec, C=C, details=details, sides=sides, free=free, before=before, changes=changes, cams=cams, sweeps=sweeps, ties=ties, welded=welded, tol=tol, told=told, projection=projection,
                paint=paint_views(spec, base, cams, details) if spec.get("paint") else None)  # fmt: skip


def shape(state, parts=None):
    """Lines in, sheet out. parts=1 makes only the first material, the paint with all its pieces, which is what a trial needs"""
    spec, C, ties = state["spec"], state["C"], state["ties"]
    m, lines = build(spec, C, float(spec.get("sag_mm", 2)), state["cams"], state["paint"], parts, ties)
    for n, X in lines.curves.items():
        C.setdefault(n, X.p)
    tie(C, ties)
    return m, lines


def banks(m, even, C):
    """The two long lines of a slim part. What lies above it and what lies below it should have the same steps, because the part itself has only one row"""
    if not slim(m, even):
        return []
    on = defaultdict(set)
    for e, found in m["on_line"].items():
        for n in found:
            if not n.startswith(("F_", "C_")) and n in C:
                on[n] |= set(e)
    P, long = np.asarray(m["points"], float), {}
    for n, ids in on.items():
        X = np.asarray(C[n], float)
        long[n] = float(np.linalg.norm(np.diff(X, axis=0), axis=1).sum()) if len(ids) > 2 else 0
    out = []
    for a in sorted(long):
        for b in sorted(long):
            if a < b and min(long[a], long[b]) > 4 * even and min(long[a], long[b]) > 0.6 * max(long[a], long[b]):
                d = cKDTree(np.asarray(C[a], float)).query(P[sorted(on[b])])[0]
                if np.median(d) < 1.2 * even:
                    out.append((a, b))
    return out


def slim(m, even):
    """A part no wider than about one square, like the bright strip below the windows"""
    P, Q = np.asarray(m["points"], float), np.asarray(m["quads"], int)
    area = np.linalg.norm(np.cross(P[Q[:, 2]] - P[Q[:, 0]], P[Q[:, 3]] - P[Q[:, 1]]), axis=1).sum() / 2
    around = sum(np.linalg.norm(P[a] - P[b]) for a, b in m["rim"])
    return 2 * area / max(around, 1e-9) < 0.9 * even


def sides_of(m):
    """The edges of the finished net along each line of its rim, on one half of the car: two points each, and whether another line meets there"""
    P, rim, out, names = np.asarray(m["points"], float), {tuple(sorted(map(int, e))) for e in m["rim"]}, defaultdict(list), defaultdict(set)
    for e, found in m["on_line"].items():
        for v in e:
            names[v] |= found
    for e, found in m["on_line"].items():
        if tuple(sorted(map(int, e))) in rim and P[list(e), 1].mean() > -0.5:
            for n in found:
                out[n].append([[*P[v], len(names[v]) > 1] for v in e])
    return out


def as_wide(C, bands):
    """Bands once the sheets stand. A width that was only found, not asked for, was measured on lines whose depth nobody knew yet. Now it is known, and with it the strip is that much wider or narrower
    all along. Its lines keep that: pushed back to the old width one of them left its place in the photos by 4 mm"""
    out = {}
    for b, r in bands.items():
        if r.get("found"):
            near = rules.beside(np.asarray(C[r["beside"]], float), np.asarray(C[b], float), far=140.0)
            if near is not None:
                mm = np.atleast_1d(np.asarray(r["mm"], float))
                was = np.interp(near[0] / edit.measure(np.asarray(C[r["beside"]], float))[-1], np.linspace(0, 1, len(mm)), mm) if len(mm) > 1 else np.full(len(near[0]), mm[0])
                more = float(np.clip(np.median(near[1] - was), -0.25 * mm.min(), 0.25 * mm.max()))
                r = dict(r, mm=(mm + more).tolist() if len(mm) > 1 else float(mm[0] + more))
        out[b] = r
    return out


def banded(C, bands):
    """A moulding has one width. Its second line is not fitted on its own, it runs beside the first one at the width that was asked for.

    bands: {line: {"beside": other line, "mm": 15 or [widths from the start of the other line to its end], "fade_mm": 0}}. found: a width that rules.widths came upon by itself"""
    from scipy.ndimage import gaussian_filter1d

    for b, r in (bands or {}).items():
        check(isinstance(r, dict) and r.get("beside") in C and b in C and r.get("mm") is not None and not set(r) - {"beside", "mm", "fade_mm", "found"}, f"bands {b}: beside another line, mm one width or a few along it, fade_mm")
        A = np.asarray(C[r["beside"]], float)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))]
        B = np.asarray(C[b], float)
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(B, axis=0), axis=1))]
        fine = np.linspace(0, t[-1], max(40, int(t[-1] / 5)))
        B = np.stack([np.interp(fine, t, c) for c in B.T], 1)
        u = weave.stands(A, B)[0]
        on = [abs(A[e, 1]) < 1 for e in (0, -1)]  # a line that ends on the middle of the car goes on there
        free = ((u > 0.5) | on[0]) & ((u < s[-1] - 0.5) | on[1])  # past the end of the other line nothing is said
        if free.sum() < 8:
            continue
        step = fine[1]
        i = np.flatnonzero(free)
        foot, more = np.maximum.accumulate(u[i]) if u[i][-1] > u[i][0] else np.minimum.accumulate(u[i]), min(len(i) - 1, int(80 / step))
        foot = gaussian_filter1d(np.pad(foot, more, mode="reflect", reflect_type="odd"), 20 / step)[more:-more] if more > 0 else foot  # carried on past its ends, or both ends creep inwards
        P = np.stack([np.interp(foot, s, c) for c in A.T], 1)
        way = B[i] - np.stack([np.interp(u[i], s, c) for c in A.T], 1)
        way = gaussian_filter1d(way / (np.linalg.norm(way, axis=1)[:, None] + 1e-9), 45 / step, axis=0, mode="nearest")
        way /= np.linalg.norm(way, axis=1)[:, None] + 1e-9
        mm = np.atleast_1d(np.asarray(r["mm"], float))
        wide = np.interp(foot / s[-1], np.linspace(0, 1, len(mm)), mm) if len(mm) > 1 else np.full(len(i), mm[0])
        if len(mm) > 2:
            wide = gaussian_filter1d(wide, 60 / step, mode="nearest")
        fade = float(r.get("fade_mm", 0))
        ends = [fine[i] - fine[i[0]] if abs(B[0, 1]) > 1 else 1e9, fine[i[-1]] - fine[i] if abs(B[-1, 1]) > 1 else 1e9]  # on the middle of the car a strip does not end
        far = np.minimum(*ends)
        k = np.clip(far / fade, 0, 1)[:, None] if fade else 1.0
        new = B.copy()
        new[i] = B[i] + k * (P + wide[:, None] * way - B[i])
        for end, first in ((i[0], 0), (i[-1], len(B) - 1)):  # what runs on past the other line follows the step, and loses it again
            if end != first and not fade:
                rest = np.arange(first, end) if first == 0 else np.arange(end + 1, first + 1)
                d = np.abs(fine[rest] - fine[end])
                new[rest] = B[rest] + (new[end] - B[end]) * np.exp(-((d / 40) ** 2))[:, None]
        new = np.stack([np.interp(t, fine, c) for c in new.T], 1)  # as many points as before
        if r.get("found"):  # nobody asked for this width, it was only found that the strip has nearly one. It is a wish: the line goes along as one calm move or not at all, it does not take on every little turn of the other
            new = law.carried(C[b], new)
            if new is None or np.linalg.norm(new - C[b], axis=1).max() > 8:
                continue
        C[b] = new


def land(X, end, Y, reach=90.0):
    """The end of a line comes to rest on another one in its own direction: cut short where it ran past, carried on where it stops before.
    Moving the end sideways instead would leave a hook. The little that is left is spread over the whole line"""
    X = np.asarray(X, float) if end else np.asarray(X, float)[::-1]
    n = len(X)
    s = edit.measure(X)
    fine = np.linspace(0, s[-1], max(80, int(s[-1] / 2)))
    A = np.stack([np.interp(fine, s, c) for c in X.T], 1)
    k = max(2, int(12 / fine[1]))
    way = A[-1] - A[-1 - k]
    A = np.vstack([A, A[-1] + way / np.linalg.norm(way) * np.arange(2, reach, 2)[:, None]])
    t = edit.measure(Y)
    u = np.linspace(0, t[-1], max(80, int(t[-1])))
    B = np.stack([np.interp(u, t, c) for c in np.asarray(Y, float).T], 1)
    first = np.searchsorted(edit.measure(A), max(s[-1] - min(reach, s[-1] / 2), 0))
    d = np.linalg.norm(A[first:, None] - B[None], axis=2)
    i, j = np.unravel_index(d.argmin(), d.shape)
    A = edit.pull(A[: first + i + 1], -1, B[j])
    s = edit.measure(A)
    A = np.stack([np.interp(np.linspace(0, s[-1], n), s, c) for c in A.T], 1)
    return A if end else A[::-1]


def carry(C, old, moved):
    """Lines that ended on a line that has moved end on it again"""
    for n in list(C):
        for e in (0, -1):  # a line that was moved itself may have lost its own end, too
            host = next((k for k in moved if k != n and near(old[k], old[n][e])[1] < (1.0 if n in moved else 4.0)), None)
            if host and near(C[host], C[n][e])[1] > 0.05:
                C[n] = land(C[n], e, C[host])


def tie(C, ties):
    """What met before the correction meets after it, at the place nearest to where it is now. What meets already stays: the net stands on it.
    Ends that share a corner go to it together, halfway for all. One after the other they would chase each other around it"""
    root = {}

    def top(x):
        while root.setdefault(x, x) != x:
            x = root[x]
        return x

    on, close = defaultdict(set), 6.0  # corner -> the lines that run on through it. So close to its end a line does not run on through a corner, it ends there
    ties = [(n, 0 if e == 0 else -1, k, t) for n, e, k, t in ties if n in C and k in C]
    last = lambda k, t: 0 if t * edit.measure(C[k])[-1] < close else -1 if (1 - t) * edit.measure(C[k])[-1] < close else None
    for n, e, k, t in ties:
        if last(k, t) is not None:
            root[top((n, e))] = top((k, last(k, t)))
    corners = defaultdict(set)
    for n, e, k, t in ties:
        corners[top((n, e))].add((n, e))
        if last(k, t) is None:
            on[top((n, e))].add(k)
        else:
            corners[top((n, e))].add((k, last(k, t)))
    for _ in range(12):
        still = True
        for c, ends in corners.items():
            through = sorted(k for k in on[c] if not any(k == n for n, _ in ends))
            p = np.mean([C[n][e] for n, e in sorted(ends)], 0)
            for _ in range(8 if len(through) > 1 else 1):
                p = np.mean([near(C[k], p)[0] for k in through], 0) if through else p
            for n, e in sorted(ends):
                if np.linalg.norm(C[n][e] - p) > (0.7 if through else 0.35):
                    C[n], still = edit.pull(C[n], e, p, 120), False
        if still:
            break


def shared_rims(m, reach=12.0):
    """The edges of the rim that have another part right beside them"""
    rim = [tuple(sorted(map(int, e))) for e in m["rim"]]
    if not rim:
        return set()
    P, q = np.asarray(m["points"], float), np.asarray(m["quads"], int)
    n = len(P)
    link = coo_matrix((np.ones(3 * len(q)), (np.repeat(q[:, 0], 3), q[:, 1:].ravel())), (n, n))
    of = connected_components(link, False)[1]
    a, b = P[[e[0] for e in rim]], P[[e[1] for e in rim]]
    k = max(2, int(np.ceil(np.linalg.norm(a - b, axis=1).max() / 4)))
    u = np.linspace(0, 1, k + 1)[None, :, None]
    dense, who = (a[:, None] * (1 - u) + b[:, None] * u).reshape(-1, 3), np.repeat(of[[e[0] for e in rim]], k + 1)
    middle, mine = (a + b) / 2, of[[e[0] for e in rim]]
    out = set()
    for c in sorted(set(mine)):
        i = np.flatnonzero(mine == c)
        other = dense[who != c]
        if len(other):
            out |= {rim[j] for j, d in zip(i, cKDTree(other).query(middle[i])[0]) if d < reach}
    return out


def common_way(m, edges, reach=8.0):
    """Two parts that meet at an angle share one way down into their joint, half of each. Otherwise the walls of the gap would lean apart or cross"""
    P, Q = np.asarray(m["points"], float), np.asarray(m["quads"], int)
    N, own = net.normals(P, Q), np.zeros((len(P), 3))
    if not edges:
        return own
    link = coo_matrix((np.ones(3 * len(Q)), (np.repeat(Q[:, 0], 3), Q[:, 1:].ravel())), (len(P), len(P)))
    of = connected_components(link, False)[1]
    a, b = np.array([e[0] for e in edges]), np.array([e[1] for e in edges])
    u = np.linspace(0, 1, 9)[None, :, None]
    dense = (P[a][:, None] * (1 - u) + P[b][:, None] * u).reshape(-1, 3)
    way = (N[a][:, None] * (1 - u) + N[b][:, None] * u).reshape(-1, 3)
    who = np.repeat(of[a], 9)
    for v in sorted(set(a.tolist()) | set(b.tolist())):
        d = np.linalg.norm(dense - P[v], axis=1)
        near_ = (d < reach) & (who != of[v])
        n = N[v].copy()
        for c in sorted(set(who[near_])):
            i = np.flatnonzero(near_ & (who == c))
            n = n + way[i[np.argmin(d[i])]]
        size = np.linalg.norm(n)
        own[v] = n / size if size > 0.3 else N[v]
    return own


def behind(m, edges, way, deep, reach=45.0):
    """A flange ends well before the next skin behind it. Where a panel is a narrow lip its flange would come out on the other side"""
    P, Q = np.asarray(m["points"], float), np.asarray(m["quads"], int)
    T = np.vstack([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
    A = P[T]
    size = float(np.linalg.norm(A - A.mean(1, keepdims=True), axis=2).max())
    tree, out = cKDTree(A.mean(1)), dict(deep)
    for e in edges:
        d = -(way[e[0]] + way[e[1]])
        d /= np.linalg.norm(d) + 1e-9
        first = reach
        for u in (0.15, 0.5, 0.85):
            o = P[e[0]] * (1 - u) + P[e[1]] * u
            near_ = np.array([k for k in tree.query_ball_point(o + d * reach / 2, reach / 2 + size) if not {e[0], e[1]} & set(T[k].tolist())], int)
            if not len(near_):
                continue
            a, u1, u2 = A[near_, 0], A[near_, 1] - A[near_, 0], A[near_, 2] - A[near_, 0]
            h = np.cross(d, u2)
            det = (u1 * h).sum(1)
            det = np.where(np.abs(det) < 1e-9, 1e-9, det)
            s = o - a
            x = (s * h).sum(1) / det
            q = np.cross(s, u1)
            y = (q @ d) / det
            t = (u2 * q).sum(1) / det
            hit = t[(x >= 0) & (y >= 0) & (x + y <= 1) & (t > 1.5)]
            first = min(first, float(hit.min())) if len(hit) else first
        if first < reach:
            out[e] = min(out.get(e, 99.0), max(2.0, 0.45 * first)) if 0.45 * first < min(out.get(e, 99.0), 28.0) else out.get(e, 99.0)
    return out


WAVY = finish.WAVY
BLOTCH = finish.BLOTCH
NICK = finish.NICK
HOLLOW = 2.0  # mm. Less is within what a pressing springs back


def finish_folds(rules, C):
    """Use the same taper for the finished edges, joint checks and section audit.
    An authored profile already describes both ends. Preserve its signs verbatim."""
    out = _ResolvedFolds(rules)
    for n, rule in rules.items():
        if n not in C or rule.get("fade_mm") is None or rule.get("turn_deg") is None or rule.get("step_mm"):
            continue
        value = np.atleast_1d(rule["turn_deg"]).astype(float)
        if len(value) == 1 and np.any(np.asarray(rule["fade_mm"], float) > 0):
            s = np.linspace(0, edit.measure(C[n])[-1], 401)
            out[n] = dict(rule, turn_deg=(value[0] * sheets.fold_fade(s, rule["fade_mm"])).tolist())
    return out


def turn_breaks(lines, rules):
    """Compare the signed angles used for finishing across each panel joint."""
    signed = {escape(n): dict(turn_deg=deg) for n, rule in rules.items() if (deg := turn_profile.degrees(rule, n)) is not None}
    return law.turn_breaks(lines, signed)


def edge_book(m, carve=(), pairs=(), folds=None):
    """What finish.py has to know of every marked edge: which drawn lines run there, and the radius a character line rolls with"""
    names = sorted({n for found in m["on_line"].values() for n in found})
    index = {n: i for i, n in enumerate(names)}
    rows = [(int(e[0]), int(e[1]), index[n]) for e, found in m["on_line"].items() for n in sorted(found)]
    edges, share, r, _ = m["roll"]
    at, turn, sense = {(v, n): t for v, n, t in pairs}, [], []
    # Direct callers may still supply raw plan globs. A built model has already
    # expanded those patterns and may have corrected an individual line's sign.
    rules = dict(folds) if isinstance(folds, _ResolvedFolds) else folded(folds or {}, names)
    resolve_auto(m, rules)
    profiles = {n: turn_profile.degrees(rule, n) for n, rule in rules.items()}
    for e, found in m["on_line"].items():  # how hard the line shall break the light at both ends of each edge, where folds says so
        previous = []
        for n in sorted(found):
            rule = rules.get(n, {})
            ask = profiles.get(n)
            if ask is not None and all((v, n) in at for v in e):
                goal = np.interp([at[v, n] for v in e], np.linspace(0, 1, len(ask)), ask)
                for other, prior in previous:
                    check(not turn_profile.oppose(prior, goal), f"Opposite signed creases {other} and {n} share edge {e}. Split the line.")
                previous.append((n, goal))
                turn.append((int(e[0]), int(e[1]), *goal))
                sense.append({"ridge": 1, "hollow": -1}.get(rule.get("turn_kind"), 0))
    turn = np.array(turn, float).reshape(-1, 4)
    return dict(turn_edge=turn[:, :2].astype(int), turn_deg=turn[:, 2:], turn_sign=np.asarray(sense, np.int8), on_edge=np.array(rows, int).reshape(-1, 3), on_name=np.array(names or [""]), roll_edge=np.asarray(edges, int).reshape(-1, 2), roll_mm=np.where(np.asarray(share) > 0.12, r, 0.0).astype(float), roll_share=np.asarray(share, float), carve=np.array(sorted(carve) or [""]))


def open_shuts(P, quads, part, on_line):
    """Places where a gap ends without another gap or the edge of a material to run into. -> [{line, xyz_mm}]"""
    count, at = Counter(), Counter()
    for q in np.asarray(quads).tolist():
        for k in range(4):
            count[tuple(sorted((q[k], q[(k + 1) % 4])))] += 1
    gaps = {tuple(sorted(map(int, e))) for e in part}
    for e in gaps | {e for e, n in count.items() if n == 1}:
        at.update(e)
    out = []
    for e in sorted(gaps):
        for v in e:
            if at[v] == 1 and P[v][1] > -1e-6:
                names = on_line.get(e) or on_line.get(e[::-1]) or {"?"}
                out.append(dict(line=sorted(names)[0], xyz_mm=np.round(P[v], 1).tolist()))
    return out


def probes(m, part, lips):
    """How far below the whole skin the walls of each gap can be measured: under the rolls of both edges and before a hem ends. -> (line, mm) pairs as text, nan where nothing stands beside a gap"""
    low, flat = {}, set()
    for e, _, r, up, kind in lips:
        d = r - np.nan_to_num(up)
        low[e] = max(low.get(e, 0.0), d)
        if kind in ("under", "over"):
            flat.add(e)
    by = defaultdict(list)
    for e, found in m["on_line"].items():
        e = tuple(sorted(map(int, e)))
        if e in part:
            for n in found:
                by[n].append((np.nan if e in flat else low.get(e, 4.7), float(np.linalg.norm(m["points"][e[0]] - m["points"][e[1]]))))
    out = {n: np.array(x) for n, x in by.items()}
    return np.array([f"{n}|{np.nan if x[np.isnan(x[:, 0]), 1].sum() > 0.2 * x[:, 1].sum() else np.nanmedian(x[:, 0]):.2f}" for n, x in out.items()] or [""]), low


SEAT = 20.0  # mm. Glass 4 to 5 mm thick, a bead of glue below it and a moulding on top of it
GLASS_ROUND = 12.0  # mm, the least radius of a corner of glass. Ground edges are never sharper, side windows have 12 to 25, rear windows up to 60


def round_corners(spec, C, roles):
    """Corners rounder than those of a pressed panel: (place, radius). Every pane has round corners by itself, "rounds" says how round where the photo shows it"""
    from pull import corners

    own = spec.get("rounds", {})
    lines = {n: np.asarray(X, float) for n, X in C.items()}
    places = {k: X for k, (X, _) in corners(lines, cage.places(spec["nodes"], lines), spec["panels"]).items()}
    check(isinstance(own, dict) and all(isinstance(r, (int, float)) and 0 <= r <= 120 for r in own.values()), 'rounds holds corner: radius in mm, 0 to 120')
    check(all(k in places for k in own), "rounds: no such corner: " + ", ".join(k for k in own if k not in places))
    out = {}
    for p, sides in spec["panels"].items():
        if ROLES_OF_GLASS & {roles.get(p)}:
            for side in sides:  # where one side of the panel hands over to the next
                last = side[-1] if isinstance(side, list) else side
                out[last.split(">")[-1].strip()] = GLASS_ROUND
    return [(places[k], float(r)) for k, r in {**out, **own}.items() if k in places and r > 0]


def seats(spec, roles):
    """How far a pane may lie behind the mouldings that hold it, mm. A windscreen and a rear window are one bowl each, glued in from outside, and their mouldings lie on them"""
    own = spec.get("seats", {})
    check(isinstance(own, dict) and all(isinstance(x, (int, float)) and 0 <= x <= 40 for x in own.values()), "seats holds pane: how far behind its mouldings it may lie, 0 to 40 mm")
    check(all(p in spec["panels"] for p in own), "seats: no such panel: " + ", ".join(p for p in own if p not in spec["panels"]))
    flush = [p for p in spec["panels"] if any(fnmatchcase(p, k) for k in spec.get("flush", []))]
    out = {p: SEAT for p in spec["panels"] if roles.get(p) in ("windscreen", "rear_glass") and p not in flush}
    return {p: x for p, x in {**out, **own}.items() if x > 0}


def proud(spec, m, lips):
    """A lens or a cap that stands out of the body like a lid, with its joint drawn where it meets the metal. The whole part goes out, by the mm given at each of its edges and calmly in between"""
    own = spec.get("proud", {})
    check(isinstance(own, dict), 'proud holds panel: mm, or {line pattern: mm}')
    names, out = {anatomy.base(o) for o in m["owner"]}, []
    lies_on = {tuple(sorted(map(int, e))): found for e, found in m["on_line"].items()}
    for p, how in own.items():
        check(p in names, f"proud: no panel {p}")
        rows = how if isinstance(how, dict) else {"*": how}
        check(all(isinstance(x, (int, float)) and -15 <= x <= 20 for x in rows.values()), f"proud.{p}: from -15 to 20 mm")
        for k in rows:
            check(any(fnmatchcase(n, k) for e, q, *_ in lips if q == p for n in lies_on.get(tuple(sorted(e)), ())), f"proud.{p}: no opening of this panel runs along {k}")
    for e, p, r, up, kind in lips:
        rows = own.get(p, {})
        rows = rows if isinstance(rows, dict) else {"*": rows}
        more = next((x for k, x in rows.items() for n in lies_on.get(tuple(sorted(e)), ()) if fnmatchcase(n, k)), 0.0)
        out.append((e, p, r, np.nan_to_num(up) + more if more else up, kind))
    return out


def openings(spec, m):
    """Which edges open, how wide and how deep"""
    gaps = spec.get("gaps", {})
    gaps = {k: None for k in gaps} if isinstance(gaps, list) else gaps
    edge = {k: g["edge"] for k, g in gaps.items() if isinstance(g, dict) and "edge" in g}
    for k, g in gaps.items():
        check(not isinstance(g, dict) or set(g) <= {"mm", "deep_mm", "edge"} and isinstance(g.get("edge", ""), str), f'gaps.{k}: {{"mm": width, "deep_mm": depth, "edge": the panel whose edge lies on the drawn line, all of the gap is on the other side}}')
    gaps = {k: (g["mm"], g.get("deep_mm", 99.0)) if isinstance(g, dict) and g.get("mm") else None if isinstance(g, dict) else g for k, g in gaps.items()}
    gaps = {k: 3.5 if g is None else g for k, g in gaps.items()}
    gaps = {k: (g, 99.0) if isinstance(g, (int, float)) else tuple(g) for k, g in gaps.items()}
    check(all(len(g) == 2 and 1 <= g[0] <= 12 and 2 <= g[1] <= 99 for g in gaps.values()), "gaps holds line patterns with 1 to 12 mm, or [mm, depth_mm] where little room lies behind")
    only = spec.get("one_side", {})
    check(all(v in ("left", "right") for v in only.values()), 'one_side holds line patterns with "left" or "right", as seen by the driver')
    part, deep = {}, {}
    for e, found in m["on_line"].items():
        y = m["points"][list(e), 1].mean()  # the nose points to -x, so the left side is -y
        found = [n for n in found if not any(fnmatchcase(n, k) and (y > 0) == (v == "left") for k, v in only.items())]
        w = [g for n in found for k, g in gaps.items() if fnmatchcase(n, k)]
        if w:
            e = tuple(sorted(map(int, e)))
            part[e], deep[e] = float(max(g[0] for g in w)), float(min(g[1] for g in w))
    joint = float(spec.get("joint_mm", 3.0))
    check(0 <= joint <= 6, "Use joint_mm from 0 to 6")
    if joint:  # where another material begins another part begins: a shut line of its own, with rolled lips, a flange and a dark bottom
        faces_ = shared_rims(m)
        for e in (tuple(sorted(map(int, e))) for e in m["rim"]):
            if e not in part:
                part[e], deep[e] = (joint, 9.0) if e in faces_ else (min(joint, 1.0), 12.0)  # a rim with nothing beside it, like a wheel arch, rolls in, goes 12 mm deep and is folded back
        # A parting line does not stop half way. Where most of a line is one, the rest is too, also between two panels of the same colour
        along = defaultdict(list)
        for e, found in m["on_line"].items():
            for n in found:
                if not n.startswith(("F_", "C_")) and not any(fnmatchcase(n, k) for k in [*(spec.get("folds") or {}), *only]):
                    along[n].append(tuple(sorted(map(int, e))))
        for n, E in along.items():
            size = {e: float(np.linalg.norm(m["points"][e[0]] - m["points"][e[1]])) for e in E}
            shut = sum(x for e, x in size.items() if e in part)
            if 0.5 * sum(size.values()) < shut < sum(size.values()):
                like = [e for e in E if e in part]
                for e in E:
                    if e not in part:
                        part[e], deep[e] = float(np.median([part[x] for x in like])), 9.0
    own = defaultdict(set)
    for q, o in zip(m["quads"].tolist() if edge else (), m["owner"]):
        for i in range(4):
            own[tuple(sorted((q[i], q[(i + 1) % 4])))].add(anatomy.base(o))
    # Two parts have a net each, so the edge that stays and the edge that gives way are told apart by their panel, not by who they share it with
    keep = [(e, p, any(fnmatchcase(p, w) for w in to)) for e, found in m["on_line"].items() for e in [tuple(sorted(map(int, e)))] if e in part for to in [[w for k, w in edge.items() if any(fnmatchcase(n, k) for n in found)]] if to for p in sorted(own[e])]
    for k in edge:
        check(any(on_ and fnmatchcase(p, edge[k]) for _, p, on_ in keep), f"gaps.{k}: no panel {edge[k]} has an edge on this line")
    return gaps, part, deep, keep


def turn_issues(m, issues):
    """Report conflicts even for a cage-only run, before any finished-section audit."""
    for n, (asked, own) in sorted((m.get("turn_conflicts") or {}).items()):
        flag(issues, "TURN_DIRECTION_CONFLICT", n,
             "Kept the requested turn. The surrounding sheets bend the opposite way. Check the section and line placement.",
             "REVIEW", asked_deg=asked, metal_deg=own)
    for n, own in sorted((m.get("other_way") or {}).items()):
        flag(issues, "TURN_WRITTEN_WRONG_WAY", n,
             "The surrounding sheets strongly oppose the requested sign. The solve used their direction. Check the line and its signed angle.",
             "REVIEW", metal_deg=own)


def run(src, dst, background, spec=None, *, cage_only=False):
    state = prepare(spec if spec is not None else read(src), src.parent)
    spec, C, details, sides, free, before, changes, sweeps, welded, tol = (state[k] for k in ("spec", "C", "details", "sides", "free", "before", "changes", "sweeps", "welded", "tol"))
    pointed = [] if spec.get("layout") else needles(dict(nodes=spec.get("nodes", {}), panels=spec["panels"], stage="surface", snap_mm=5), cage.Lines({n: dict(points_mm=X.tolist(), cyclic=False) for n, X in C.items()}, {}))
    thin = [] if spec.get("layout") or not spec.get("even_mm") else slivers(dict(nodes=spec.get("nodes", {}), panels=spec["panels"], stage="surface", snap_mm=5), cage.Lines({n: dict(points_mm=X.tolist(), cyclic=False) for n, X in C.items()}, {}), spec.get("folds", {}), float(spec["even_mm"]))
    m, lines = shape(state)
    if (spec.get("project_gaps") or {}).get("retain") is not None:
        from master_fit import retain
        state["projection"]["retention"] = retain(spec["project_gaps"], src.parent, m, state["projection"], C, state["ties"])
    pairs, side = bind(m, C)
    gaps, part, deep, keep = openings(spec, m)
    lips, joints, mute, roles, touch = [], {}, [], {}, []
    if "anatomy" in spec:  # every joint as it is on a real car, unless the plan says how wide
        roles, mute = anatomy.roles_of(m["owner"], spec["anatomy"])
        lies_on = {tuple(sorted(map(int, e))): found for e, found in m["on_line"].items()}
        wide = spec.get("gaps", {})
        fixed_wide = [k for k, g in wide.items() if g is not None and (not isinstance(g, dict) or g.get("mm"))] if isinstance(wide, dict) else []
        given = {e for e in part if any(fnmatchcase(n, k) for n in lies_on.get(e, ()) for k in fixed_wide)}
        part, deep, lips, joints, touch = anatomy.shape(m, part, deep, roles, given)
        lips = proud(spec, m, lips)
    lost = [k for k in gaps if not any(fnmatchcase(n, k) for found in m["on_line"].values() for n in found)]
    used = sorted({n for _, n, _ in pairs})
    issues = []
    turn_issues(m, issues)
    rules = finish_folds(m["resolved_folds"] if "resolved_folds" in m else folded(spec.get("folds") or {}, C), C)
    for n, rail in ((state["projection"] or {}).get("retention") or {}).get("final_rails", {}).items():
        if rail["eligible"] and not rail["applied"]:
            flag(issues, "GAP_PROJECTION_HELD", n, "The final guide is outside the master or movement cap. Check the measured surface with delta.", "REVIEW", **rail)
    intention = None
    if spec.get("design"):
        from design import compare_live
        intention = compare_live(src.parent / spec["design"], spec, C, used, issues)
    for n in sorted(set(C) - set(used)):
        if not any(n in parts for parts in lines.parts.values()):
            flag(issues, "LINE_NOT_USED", n, "This line shapes nothing yet. Give it a panel edge.", "REVIEW")
    for r in state["told"]["widths"]:
        if r["kind"] != "free" and not r["kept"] and r["material"] != "paint":
            flag(issues, "WIDTH_VARIES", r["line"], f"This trim beside {r['beside']} was drawn {r['moves_mm']} mm off one even width. Trim has one width on nearly every car. Look at both lines in a photo, or name it in rules.leave with what the photo shows.", "REVIEW", mm=r["mm"], moves_mm=r["moves_mm"])
    for r in state["told"].get("waists", ()):
        flag(issues, "STRIP_PINCHED", r["line"], f"The strip beside {r['beside']} was drawn {r['narrow_mm']} mm wide here and {r['shoulder_mm']} mm next to it. No strip on a car is pinched, so it was made {r['shoulder_mm']} mm. Look at both lines in a photo.", "REVIEW", **{k: r[k] for k in ("narrow_mm", "shoulder_mm", "moves_mm", "xyz_mm")})
    for f in m["faults"]:
        flag(issues, "PANEL_CORNER", f[0], f[3], "REVIEW", xyz_mm=np.round(f[1], 1).tolist(), angle_deg=round(float(f[2])))
    for floor, how in (spec.get("pockets") or {}).items():
        names = {anatomy.base(o) for o in m["owner"]}
        check(isinstance(how, dict) and set(how) == {"deep_mm", "walls"} and 0 < how["deep_mm"] <= 60 and isinstance(how["walls"], list), 'pockets holds floor panel: {"deep_mm": 1 to 60, "walls": [panels between the floor and its surroundings]}')
        check(floor in names and all(any(fnmatchcase(n, w) for n in names) for w in how["walls"]), f"pockets.{floor}: no such floor or wall panel")
    fades = spec.get("fades", {})
    check(isinstance(fades, dict) and all(isinstance(v, str) and len(v) > 8 for v in fades.values()), 'fades holds "Line@end": "what the photo shows there"')
    shown = {n: X for n, X in C.items() if n in used or not n.startswith(("F_", "C_"))}
    open_ends = edit.loose(shown, fades)
    for r in open_ends:
        flag(issues, "LOOSE_END", r["end"], f"This end touches nothing. {r['nearest']} is {r['gap_mm']} mm away. Connect it, or name it in fades with what the photo shows.", "REVIEW", **{k: r[k] for k in ("nearest", "gap_mm", "xyz_mm")})
    snapped = 0
    for n in details:  # a detail that stops just before a line is meant to reach it
        X = details[n]
        if np.linalg.norm(X[0] - X[-1]) < 1:
            continue
        for e in (0, -1):
            around = ((m, Y * k) for m, Y in {**shown, **details}.items() if m != n and not m.startswith(("F_", "C_")) for k in (1, edit.MIRROR))
            hit = min(((near(Y, X[e]), m) for m, Y in around), key=lambda h: h[0][1], default=((None, 1e9), ""))[0]
            if 0.05 < hit[1] <= 12:
                X = edit.pull(X, e, hit[0], 80)
                snapped += 1
        details[n] = X
    for r in edit.loose(shown, fades, extra=details):
        flag(issues, "LOOSE_DETAIL", r["end"], f"Ends freely, {r['nearest']} is {r['gap_mm']} mm away.", "REVIEW", **{k: r[k] for k in ("nearest", "gap_mm", "xyz_mm")})
        open_ends.append(r)
    write(dst / "details.json", {n: dict(points_mm=np.round(X, 3).tolist(), side=sides.get(n, "paired"), free=n in free) for n, X in details.items()})
    for r in open_shuts(m["points"], m["quads"], part, m["on_line"]):
        flag(issues, "SHUT_LINE_OPEN", r["line"], "This parting line stops amid the metal. On a car every one runs into the next one, into a glass, a lamp or a wheel arch, or the panel could not come off. Draw it on to its neighbour.", xyz_mm=r["xyz_mm"])
    for k in lost:
        flag(issues, "GAP_NOT_CUT", k, "No panel edge runs along this line, so there is nothing to open.", "REVIEW")
    where_open = {tuple(sorted(map(int, e))): found for e, found in m["on_line"].items()}
    way = common_way(m, [tuple(e) for e in part])
    deep = behind(m, list(part), way, deep)
    probe, low = probes(m, part, lips)
    deep = {e: max(d, low.get(e, 0.0) + 0.6) for e, d in deep.items()}  # the wall of a gap reaches below whatever lies lowest beside it
    pressed = sorted(n for n in used if any(fnmatchcase(n, k) for k in (spec["surface"].get("cuts", ()) if isinstance(spec.get("surface"), dict) else ())))  # lines that are cut into one finished sheet, see finish.shut
    np.savez(dst / "plan.npz", lip_edge=np.array([r[0] for r in lips], int).reshape(-1, 2), lip_panel=np.array([r[1] for r in lips] or [""]), lip_mm=np.array([r[2] for r in lips], float), lip_up=np.array([r[3] for r in lips], float), lip_kind=np.array([r[4] for r in lips] or [""]), keep_edge=np.array([r[0] for r in keep], int).reshape(-1, 2), keep_panel=np.array([r[1] for r in keep] or [""]), keep_stays=np.array([r[2] for r in keep], bool),
             pressed=np.array(pressed or [""]), bowls=np.array(sorted(spec["surface"].get("bowls") or ()) if isinstance(spec.get("surface"), dict) else [], str), part_probe=probe, part_lines=np.array(sorted({n for e in part for n in where_open.get(e, ()) if n in C}) or [""]), part=np.array(list(part), int).reshape(-1, 2), joint_way=way, part_mm=np.array(list(part.values()), float), part_deep=np.array([deep.get(e, 99.0) for e in part], float), points=m["points"], control=m["control"], quads=m["quads"], owner=m["owner"], sharp=np.array(m["sharp"]).reshape(-1, 2),
             strength=m["strength"], bevel=m["bevel"], **edge_book(m, spec.get("carve", ()), pairs, rules), side=side, pin=np.array(list(m["pins"]), int), pin_steps=np.array(list(m["pins"].values()), float), pair_v=[p[0] for p in pairs], pair_line=[p[1] for p in pairs], pair_t=[p[2] for p in pairs])  # fmt: skip
    if m.get("kept_nets"):
        stay.save(dst / "net.npz", m["kept_nets"])
    write(dst / "used.json", {n: np.round(C[n], 3).tolist() for n in used})
    write(dst / "look.json", spec.get("look", []))
    write(dst / "sweeps.json", sweeps)
    level = int(spec.get("level", 3))
    check(1 <= level <= 4, "Use level 1..4")
    import mesh_quality
    with np.load(dst / "plan.npz") as plan:
        topology = mesh_quality.from_plan(plan)
    if cage_only:
        issues.extend(topology["issues"])
        summary = mesh_quality.compact(topology)
        brief = dict(cage_only=True, finished=False, reused=False, topology=summary,
                     first=[f"{i['where']}: {i['action']}" for i in issues[:3]],
                     next="Inspect flow, then run live without --cage-only for Blender checks.")
        report = dict(status="FAIL" if result(issues) == "FAIL" else "REVIEW", scope="Control cage only", design=intention, projection=state["projection"],
                      topology=topology, issues=issues, brief=brief, parts=m["parts"], ready_for_panel_trial=False,
                      ridges=state["told"].get("ridges"), net=m.get("net"), nets=m.get("nets_told"))
        write(dst / "report.json", report)
        return report
    issues.extend(r for r in topology["issues"] if r["severity"] == "FAIL")
    rows_ = rows_told(m, issues)
    final, polygons = None, None
    if spec.get("finish", True):
        with np.load(dst / "plan.npz", allow_pickle=False) as z:
            final = finish.skin({k: z[k] for k in z.files}, {n: C[n] for n in used}, spec.get("look", []), int(spec.get("finish_level", 3)), flush=spec.get("flush", []), pockets=spec.get("pockets"), rounds=round_corners(spec, C, roles), seats=seats(spec, roles))
        finish.save(dst / "finished.npz", final, spec.get("look", []), dst / "skin.npz", dst / "plain.npz")
        C.update(final["told"]["lines"])
        write(dst / "laid.json", {n: np.round(C[n], 3).tolist() for n in used})
        polygons = thrift.write(dst, *([[tuple(x) for x in spec["light"]]] if isinstance(spec.get("light"), list) else [])) if spec.get("light", True) else None
    background("live_build.py", [dst / "plan.npz", dst / "used.json", dst / "Live.blend", "--look", dst / "look.json", "--level", level, "--details", dst / "details.json", "--sweeps", dst / "sweeps.json", "--report", dst / "skin.json", "--skin", dst / "skin.npz", *(["--finished", dst / "finished.npz", "--laid", dst / "laid.json"] if final else []), *(["--light", dst / "light.npz"] if polygons else [])], None)
    skin = read(dst / "skin.json")
    contacts = skin.get("crossings")
    if contacts and contacts["pairs"]:
        first = contacts["locations"][0]
        flag(issues, "SHEET_CROSS", " / ".join(first["panels"]),
             "Painted body faces intersect. Inspect the indicated faces in Body and rebuild the source panel or boundary.",
             pairs=contacts["pairs"], faces=first["faces"], at_mm=first["at_mm"])
    sections = []
    if final and any(v.get("turn_deg") is not None for v in rules.values()):
        from turn_check import inspect

        sections = inspect(final, C, rules, issues)
    for row in skin["off_line"]:
        flag(issues, "SKIN_OFF_LINE", row["line"], "The rounded skin misses this line. Give its panel more rows or check the corner there.", "REVIEW", mm=row["mm"])
    widths = read(dst / "gaps.json") if (dst / "gaps.json").exists() else []
    sided = {k: g for k, g in (spec.get("gaps") or {}).items() if isinstance(g, dict) and g.get("mm") and "edge" in g} if isinstance(spec.get("gaps"), dict) else {}
    for r in widths:  # whoever compares this body with photos has to know that the dark of such a joint lies beside its line
        r.update(next(({"edge": g["edge"], "asked_mm": g["mm"]} for k, g in sided.items() if fnmatchcase(r["line"], k)), {}))
    if sided and widths:
        (dst / "gaps.json").unlink()
        write(dst / "gaps.json", widths)
    for r in widths:  # one shut line, one width
        if r["even_percent"] < 90:
            flag(issues, "GAP_UNEVEN", r["line"], f"The gap runs from {r['least_mm']} to {r['most_mm']} mm. One shut line has one width: look at the place, mostly another line crowds it or its corner is too tight for the squares there.", "REVIEW", **{k: r[k] for k in ("mm", "even_percent", "at_mm")})
        if r.get("teeth", 0) > 1:
            flag(issues, "LIP_NIBBLED", r["line"], f"A lip of this gap runs in teeth of {r['rough_mm']} mm. No panel edge on a car does. Look at the net beside it there: a square too narrow for the lip, or points that do not lie on the line.", "REVIEW", at_mm=r["teeth_at_mm"])
    for r in m.get("net", ()):
        for w in r["worst"]:
            if w["square"] < 0.02:
                flag(issues, "NET_FOLDED", w["panel"], "A square lies over itself or is flat like a needle. The panel plan is wrong there: see references/topology.md for panels a net can live with.", "REVIEW", at_mm=w["at_mm"], material=r["material"])
    if final:
        told = final["told"]
        final = dict(final.get("plain") or final, told=told)  # what is handed over has plain edges, and rolls that the modifiers make of them
        for w in told["wavy"][:12]:
            if w["points"] > 6 and w["deg"] > WAVY:
                flag(issues, "SHEET_WAVY", w["panel"], f"The light leaves its steady bend by {w['deg']} degrees within 30 mm here. That is a wobbly face, and no wobbly face goes out. The lines around it do not agree in depth, or a panel of the plan is too pointed: see needles and faces_say.", at_mm=w["at_mm"], deg=w["deg"])
        for w in told.get("nicked", ())[:12]:
            flag(issues, "SHEET_NICKED", w["panel"], f"The net folds or turns by {w['deg']} degrees at one spot of {w['mm']} mm and stands out by {w['out_mm']} mm beside a crease or in a corner, and light catches on it like on a nibbled edge. The tool laid the place anew and could not cure it: the panel is too narrow there, or two lines come closer together than the metal between them can follow. Move one of them, end one earlier, or cut the corner square across.", "FAIL" if w["mm"] > NICK and w["out_mm"] > 1 and w["deg"] > 35 else "REVIEW", at_mm=w["at_mm"], deg=w["deg"], mm=w["mm"], out_mm=w["out_mm"])
        for w in told.get("ringed", ())[:12]:
            if w["points"] > 6:
                flag(issues, "SHEET_BLOTCHED", w["panel"], f"The face turns to and back by {w['deg']} degrees here amid the sheet, so every light closes to a ring on it: a blotch, a dent or a lump. A real shape of that kind has a line of its own or shows in a photo. The lines around it stand too deep or too high, or one is too strong for the sheet beside it: see strength and lines_against_sheets.", "FAIL" if w["deg"] > BLOTCH else "REVIEW", at_mm=w["at_mm"], deg=w["deg"])
        metal, whole_ = np.asarray(final["kind"]) == 0, told["whole"]["points"]
        creased = [(whole_[R["line"]], R["d"]) for R in told["runs"]]
        given = (dst / "handed.npz").exists()  # the body as it lies in Live.blend, rolls and all
        spots = crumple.faces(final["points"], np.asarray(final["quads"], int)[metal], np.asarray(final["panel"])[metal], creased, only_lanes=given)
        if given:
            if polygons:
                with np.load(dst / "light.npz", allow_pickle=False) as z:
                    creased = creased + crumple.rolls_of(z)
            with np.load(dst / "handed.npz", allow_pickle=False) as z:
                face = z["kind"] == 0
                spots += crumple.faces(z["points"], z["quads"][face], z["panel"][face], creased, looks=z["way"][face], lanes=False)
        spots.sort(key=lambda w: (not crumple.fails(w), -w["deg"]))
        for w in spots[: max(24, sum(map(crumple.fails, spots)))]:  # whatever fails is said, however much it is
            much = "Beside its crease the light on this face" if w.get("beside") else "The light on this face"
            flag(issues, "SHEET_CRUMPLED", w["panel"], f"{much} {'goes up, down and up again' if w['kind'] == 'wave' else 'goes up and down again'} by {w['deg']} degrees within a hand's breadth. That is {'a wave or a crumple' if w['kind'] == 'wave' else 'a dent or a lump'}, and no car has one. Look at the place, then at its lines: one that wriggles, two that do not agree in depth, or a corner without its line.", "FAIL" if crumple.fails(w) else "REVIEW", at_mm=w["at_mm"], deg=w["deg"], cm2=w["cm2"])
        for n in sorted(used):
            sway = law.sways(C[n]) if n in C and not n.startswith(("F_", "C_")) else (0.0, 0.0, None)
            if sway[0] > 1.5 and law.sways(law.taut(C[n], 1.0))[0] < 0.5 * sway[0]:  # an S that is higher than a mm is drawn, and what goes away within one is a shaky hand
                flag(issues, "LINE_WOBBLES", n, f"On the finished metal this line turns to, back and to again by {sway[0]:.1f} degrees within {sway[1]:.0f} mm, and a straight or evenly bowed one lies less than a mm beside it. A car line is a straight one with a little bow in it. Run pull with straighten, or draw it with fewer points.", "FAIL" if sway[0] > 3 else "REVIEW", at_mm=np.round(sway[2]).astype(int).tolist(), deg=round(sway[0], 1))
        metal = np.asarray(final["kind"]) == 0
        for r in hollow.seams(final["points"], np.asarray(final["quads"], int)[metal], np.asarray(final["panel"])[metal], C, [n for n in pressed if n in C]):
            if abs(r["deg"]) > SEAM and r["wide_mm"] >= 80:
                flag(issues, "GAP_FOLDS", r["line"], f"The metal turns by {abs(r['deg'])} degrees at this gap, {'a valley' if r['deg'] < 0 else 'a ridge'} over {r['wide_mm']} mm. Both parts were cut out of one pressed side, so light has to run over the gap as if it were not there. The gap lies too {'deep' if r['deg'] < 0 else 'far out'} for the sheet beside it: let pull read it in more photos. If the metal really turns there, it is no mere cut: take the line out of surface.cuts and give it a fold.", "REVIEW", at_mm=r["at_mm"], deg=r["deg"], mm=r["wide_mm"])
        bowls = sorted(p for p, r in anatomy.roles_of(m["owner"], spec.get("anatomy"))[0].items() if r == "roof" or r in ROLES_OF_GLASS)
        for w in iron.hollows(np.asarray(final["points"], float), np.asarray(final["quads"], int)[np.asarray(final["kind"]) == 0], np.asarray(final["panel"])[np.asarray(final["kind"]) == 0], bowls):
            if w["mm"] > 1.0:
                flag(issues, "SHEET_HOLLOW", w["panel"], f"Below a straight edge of {w['over_mm']} mm laid on it this sheet sinks by {w['mm']} mm. A roof is pressed and a pane is bent to one bowl, light runs over it without turning back. A line at its rim lies too low or too high there, the middle line above all, or an outline was read from something that stands in front of it.", "FAIL" if w["mm"] > HOLLOW else "REVIEW", at_mm=w["at_mm"], mm=w["mm"], over_mm=w["over_mm"])
    for r in pointed:
        flag(issues, "NEEDLE_CORNER", r["panel"], f"Two edges of this panel meet at {r['deg']} degrees. No net fills that corner. Let the line run into the corner of its neighbour, or cut the panel square across.", "REVIEW", at_mm=r["at_mm"], deg=r["deg"])
    for r in thin:
        flag(issues, "STRIP_ENDS_IN_NEEDLE", r["panel"], f"This strip between two character lines is only {r['wide_mm']} mm wide where both have faded out. The squares beside it have to follow into that point and crumple. Nobody sees a line that has faded, so let the two end one row apart: put the edit named here into edits.", "REVIEW", at_mm=r["at_mm"], edit=r["edit"])
    for code, where, words, severity, more in anatomy.audit(m, roles, mute, part, joints) if roles else ():
        flag(issues, code, where, words, severity, **more)
    bare = defaultdict(list)
    named = {tuple(sorted(map(int, e))) for e in m["on_line"]}
    who = {}
    for q, o in zip(m["quads"].tolist(), m["owner"]):
        for i in range(4):
            who[tuple(sorted((q[i], q[(i + 1) % 4])))] = str(o).split("~")[0].split(".")[0]
    for e in shared_rims(m):
        if e not in named and m["points"][list(e), 1].mean() > 1:
            bare[who.get(e)].append(e)
    for panel, E in bare.items():
        spots = sorted({v for e in E for v in e})
        of = connected_components(coo_matrix((np.ones(len(E)), ([spots.index(e[0]) for e in E], [spots.index(e[1]) for e in E])), (len(spots),) * 2), False)[1]
        runs = [[e for e in E if of[spots.index(e[0])] == k] for k in range(of.max() + 1)]
        most = max(runs, key=lambda r: sum(np.linalg.norm(m["points"][e[0]] - m["points"][e[1]]) for e in r))
        at = [m["points"][list(e)].mean(0) for e in most]
        if len(most) > 1 or len(m["owner"]) < 200:  # one short edge is the end of a step in a character line
            at = [min(at, key=lambda p: np.linalg.norm(p - np.mean(at, 0)))]
            flag(issues, "BORDER_WITHOUT_LINE", panel, "Another part begins here, but no line is drawn between the two. Without it both edges run on their own and leave a hole at the ends. Draw the line and name it in both panels.", "REVIEW", at_mm=np.round(np.mean(at, 0)).astype(int).tolist())
    T, N = cKDTree(m["target"]), net.normals(m["target"], m["quads"])
    for n in used:
        if n.startswith(("F_", "C_")):
            continue
        for e, mm in hooks(before[n] if n in before else C[n], N[T.query(before[n] if n in before else C[n])[1]]):
            flag(issues, "END_STANDS_OUT", f"{n}@{'start' if e == 0 else 'end'}", "The last stretch leaves the way the line was going and comes out of the sheet. That makes a pit beside it. Compare with a photo from the side, then move or shorten the end.", "REVIEW", mm=round(mm, 1), depth_open_mm=m.get("depth_open", {}).get(n))
    for n in sorted(used):
        for r in law.turns_back(before.get(n, C[n])) if n in C and not n.startswith(("F_", "C_")) else ():
            flag(issues, "LINE_TURNS_BACK", n, "This line runs back the way it came. Two traces were put together in the wrong order, or an end was pulled past its corner. The sheet beside it folds there. Draw the line in one go.", at_mm=r["at"], turn_deg=r["deg"])
    laid_on = {n: np.asarray(X, float) for n, X in read(dst / "used.json").items() if not n.startswith(("F_", "C_"))}
    for n, X in laid_on.items():
        deg, at = law.kink(X)
        if 4 < deg < 25:  # more is a corner
            flag(issues, "LINE_KINKED", n, f"The way of this line breaks by {deg:.0f} degrees at one place, and more than 0.8 mm would have to move to calm it. No panel edge has a nick like that. Look at the place in two photos: a piece of another line was put in there, or the corner needs its radius.", "REVIEW", at_mm=np.round(at).astype(int).tolist(), deg=round(deg, 1))
    for r in law.run_on(dict(laid_on), sorted(laid_on)):  # the joints of the finished lines, as they came out
        if r["swerve"] > 8 and r["at_mm"][1] > -1:
            flag(issues, "JOINT_SWERVES", " and ".join(r["lines"]), f"These two lines go on into each other, but near the point they share they turn to and fro by {r['swerve']:.0f} degrees. The point itself lies wrong, or one line was read past its end. Look at the place in two photos, then move the point or draw both in one go.", "REVIEW", at_mm=r["at_mm"], deg=r["swerve"])
    for r in turn_breaks(laid_on, rules):
        flag(issues, "TURN_BREAKS", " and ".join(r["lines"]), f"These two lines are one crease, but at the point they share one is asked to turn {r['deg'][0]:.0f} degrees and the other {r['deg'][1]:.0f}. The light jumps there. One of the two was measured beside its crease: see where it really runs in two photos, then give both ends one angle.", "REVIEW", at_mm=r["at_mm"], deg=r["deg"])
    for n, r in sways({n: before.get(n, C[n]) for n in used if n in C}, spec.get("folds") or {}).items():
        flag(issues, "LINE_SWAYS", n, f"Seen from the {r[0]['view']} this line changes the side it bends to {len(r)} times. A car line is straight, a calm bow or one S. Click it again in three photos with stroke, bends 0 or 1, and let few numbers draw it.", "REVIEW", at_mm=[x["at"] for x in r[:4]], bow_mm=max(x["mm"] for x in r))
    for n, (asked, own) in sorted((m.get("unlike") or {}).items()):
        flag(issues, "TURN_NOT_LIKE_LINES", n, f"Asked to turn {asked:.0f} degrees, but the lines on both sides make the metal turn {own:.0f}. turn_deg is the whole turn, not what is added. Take it out, or, if the photo shows it, draw the band beside the line as a panel of its own. Forced, the sheet dents.", "REVIEW", asked_deg=asked, lines_deg=own)
    if m.get("paint"):
        if not m["paint"]["used"]:
            flag(issues, "PAINT_NOT_USED", "paint", m["paint"]["why"], "REVIEW")
        for r in m["paint"].get("unsure", []):
            flag(issues, "IN_OR_OUT", " and ".join(r["lines"]), "Photos explain this shape both ways round. Look at the photo: is the area between the lines sunk or raised? Then give the depth in paint.hints.", "REVIEW", **{k: r[k] for k in ("this_mm", "other_mm")})
    lines_now = [r for r in m["edges_made"] if "kind" in r and r["kind"] != "shut line"]
    for r in lines_now:
        if r["turn_deg"] < 4:
            asked = rules.get(r["line"], {}).get("turn_deg")
            if asked is not None and np.abs(asked).max() < 7:  # so little was wished for
                continue
            flag(issues, "LINE_IS_FLAT", r["line"], "The sheet does not turn here, so no bevel can show an edge. Give the line its true depth, let paint find it, or take it out of folds.", "REVIEW", turn_deg=r["turn_deg"])
        elif r["kind"] == "none":
            flag(issues, "LINE_WITHOUT_EDGE", r["line"], "This line has no bevel of its own.", "REVIEW")
    closed = sorted(n for n, X in details.items() if np.linalg.norm(X[0] - X[-1]) < 2)
    missing = missing_work(spec, m, lines_now, gaps, part, deep, open_ends, issues)
    pending = sorted({r["code"] for r in [*issues, *topology["issues"]]})
    if pending:
        missing.append("Unresolved checks: " + ", ".join(pending))
    half = len(m["quads"]) // 2
    write(dst / "panels.json", [str(o) for o in m["owner"]])
    write(dst / "lines.json", {n: C[n].round(3).tolist() for n in C})  # as they lie on the finished metal. Feed them to adjust and the photos have their say again
    told_by_faces = faces_say(before, C, m, {n for n in shown if not n.startswith(("F_", "C_"))})
    sheet_ = spec["surface"] if isinstance(spec.get("surface"), dict) else {}
    for r in told_by_faces:
        if abs(r["usual_mm"]) > 10 and not any(fnmatchcase(r["line"], k) for k in [*(sheet_.get("sure") or {}), *(sheet_.get("fixed") or ())]):
            flag(issues, "LINE_PUSHED", r["line"], f"The sheets have pushed this line {abs(r['usual_mm'])} mm {'out of' if r['way'] == 'out' else 'into'} the car over most of its length. One of the two is wrong. If three photos or their outlines say where it lies, write it into surface.sure with 2 mm, and the sheets come to the line. If only one photo shows it, its depth was a guess and the sheets are right.", "REVIEW", mm=r["usual_mm"], at_mm=r["at_mm"])
    write(dst / "nodes.json", spec["nodes"])
    with np.load(dst / "skin.npz") as z:
        on = {n: np.asarray(r["points_mm"], float) for n, r in read(dst / "details.json").items()}
        sight.sheet({k: z[k] for k in z.files}, {n: C[n] for n in shown}, on, dst / "views.jpg", sides, open_ends, free)
    rolled = skin.get("fillets")
    if rolled:
        for w in rolled["torn"]:
            flag(issues, "FILLET_TORN", "Fillets", f"The roll of a character line lies over itself here on {w['mm2']} mm2. Its radius is wider than the metal beside it: a smaller radius_mm for that line, or let it fade before the corner.", "REVIEW" if w["mm2"] < 20 else "FAIL", at_mm=w["at_mm"])
        if polygons:
            polygons["with_fillets"] = rolled["squares"]
    if polygons:
        with np.load(dst / "light.npz", allow_pickle=False) as z:
            sight.net({k: z[k] for k in ("points", "tri", "main", "names", "mat")}, dst / "net.jpg")
    metal = stripes.look(m, lambda p: next((x for k, x in spec.get("look") or [] if fnmatchcase(p, k)), "paint"), dst / "stripes.jpg") if len(m["quads"]) > 200 else None
    data = dict(status=result(issues), scope="Body bound to its lines. Change it with edits and run again, never by moving polygons.", issues=issues, edits=changes, sheets=m.get("forms"), turns_by_faces=m.get("by_faces") or {}, mirrors=m.get("mirrors") or {}, lines_against_sheets=dict(sorted((m.get("strain") or {}).items(), key=lambda x: -x[1]["across_mm"])), ready_for_panel_trial=False,
                how_made=dict(laid_out="panel plan and folds", computed="points on lines, rows between them, calm sheet between the lines, subdivision", hand_moved_polygons=0), rules=state["told"], character_lines=m["edges_made"], paint=m.get("paint"), parts=m["parts"],
                line_depth_mm=dict(sorted(m.get("depth_open", {}).items(), key=lambda x: -x[1])),
                structure=dict(roles=roles, joints={f"{a} | {b}": j for (a, b), j in joints.items()}, touch=touch) if roles else None, gap_widths=widths, polygons=polygons and dict(polygons, flow=rows_), net=m.get("net"), nets=m.get("nets_told"), finish=final and {k: v for k, v in final["told"].items() if k in ("trimmed_mm", "waves_deg", "calmed", "rings", "wavy", "ringed", "nicked", "nicks_healed", "ironed_mm", "folds", "knots", "knots_open", "seats")}, ridges=state["told"].get("ridges"), metal=metal, faces_say=told_by_faces, still_only_drawn=sorted(details), closed_details=closed, missing=missing,
                brief=dict(finished=not missing, missing=missing, polygons=polygons and dict({k: polygons[k] for k in ("cage", "light", "finished")}, **({"sizes_mm": rows_["sizes_mm"], "across_share": rows_["against_share"]} if rows_ else {})), lines=sum(not n.startswith(("F_", "C_")) for n in shown), details=len(details), loose_ends=len(open_ends), snapped_details=snapped, quads_per_half=half, parts=len(m["parts"]), welded_ends=welded, skin_to_line_mm=skin["median_mm"], worst_line_mm=skin["max_mm"], waves_deg=metal and metal["waves_deg"], waves_most=[f"{r['panel']} {r['hot_deg']} deg" for r in metal["worst"][:4]] if metal else [], look_at="views.jpg", metal="stripes.jpg", body="Live.blend",
                           bench=(places := bench.where_next(issues, spec["panels"])), next=f"Mend {', '.join(places[0]['only'])} first, on the bench" if places else "Write edits for what is wrong and run live again"))  # fmt: skip
    data.update(topology=topology, design=intention, projection=state["projection"])
    if contacts is not None:
        data["crossings"] = contacts
        data["brief"]["paint_crossings"] = contacts["pairs"] if contacts["paint_triangles"] else None
    if sections:
        data["signed_sections"] = sections
    data["brief"]["topology"] = mesh_quality.compact(topology)
    write(dst / "report.json", data)
    return data
