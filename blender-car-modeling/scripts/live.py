"""Lines in, body out, for an agent. Every change is a command on a line, the answer is numbers and one picture. Polygons are never touched."""

from collections import defaultdict
from fnmatch import fnmatchcase
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
import cv2 as cv
import cage
import edit
import fairing
import sheen
import shell_net as net
import sight
from edit import near
from quality import check, flag, read, result, write

FIELDS = {"lines", "layout", "names", "drop", "nodes", "panels", "folds", "look", "rows", "sag_mm", "longest_mm", "weld_mm", "level", "object", "edits", "fades", "details", "cameras", "fair", "gaps", "even_mm", "paint", "joint_mm", "strips", "inset", "sweeps", "calm", "loose", "trust", "hold"}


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
            Y = splu((K + diags(np.full(len(free), D))).tocsc()).solve(-(F.T @ (A @ rest)) + D * P[free]) - P[free]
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
        t = splu((K + diags(np.full(len(free), keep * keep * K.diagonal().mean()))).tocsc()).solve(-sum(g.T @ B[:, a] for a, g in enumerate(G)))
        X[free] += t[:, None] * N
    return X


def bind(made, C):
    """Which line, and where on it, for every cage point"""
    P, names = made["points"], defaultdict(set)
    for e, found in made["on_line"].items():
        for v in e:
            names[v] |= {n for n in found if n in C}
    side, pairs = np.where(P[:, 1] >= -1e-6, 1.0, -1.0), []
    for v, found in names.items():
        q, rows = P[v] * [1, side[v], 1], []
        for n in found:
            X = C[n]
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
            _, gap, i = near(X, q)
            rows.append((n.startswith("F_"), gap, n, float(np.interp(i, np.arange(len(X)), s) / s[-1])))
        pairs += [(v, n, t) for _, _, n, t in sorted(rows)[:2]]
    return pairs, side


CRISP = dict(knife=1.5, crisp=4.0, firm=10.0, soft=25.0, gentle=60.0)


def folded(rows, names):
    """Every character line with its own edge: a word, a radius, or radius_mm with hold 0..1 and fade_mm"""
    out = {}
    for pattern, r in rows.items():
        r = dict(radius_mm=CRISP[r]) if isinstance(r, str) and r in CRISP else dict(radius_mm=float(r)) if isinstance(r, (int, float)) else r
        check(isinstance(r, dict) and set(r) <= {"radius_mm", "fade_mm", "hold"}, f"folds {pattern}: " + ", ".join(CRISP) + ", a radius in mm, or radius_mm, hold and fade_mm")
        check(0.3 <= float(r.get("radius_mm", 4)) <= 400 and 0 <= float(r.get("hold", 1)) <= 1, f"folds {pattern}: radius_mm 0.3 to 400, hold 0 to 1")
        for n in names:
            if fnmatchcase(n, pattern):
                out[n] = r
    return out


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


def parts_of(plan, lines, look):
    """Panels of one material that touch are one part. Glass, plastic and paint are bolted together on a real car, not grown together,
    so each part gets a mesh of its own. They share the drawn line between them, never the rhythm of their polygons."""
    raw = cage.net.resolve(cage.layout(plan, lines)[0], lines.curves)
    edge = {p["id"]: np.vstack([q["path"].at(np.linspace(q["a"], q["b"], max(3, int(abs(q["b"] - q["a"]) * q["path"].length / 8)))) for s in p["sides"] for q in s]) for p in raw}
    ids = list(edge)
    group = {k: k for k in ids}
    for a, k in enumerate(ids):
        tree = cKDTree(edge[k])
        for n in ids[:a]:
            if material(k, look) == material(n, look) and (tree.query(edge[n])[0] < 6).sum() >= 4:  # an edge, not only a corner
                old, new = group[n], group[k]
                group = {x: new if g == old else g for x, g in group.items()}
    out = defaultdict(list)
    for k in ids:
        out[group[k]].append(k)
    size = {g: sum(np.prod(np.sort(np.ptp(edge[k], axis=0))[1:]) for k in v) for g, v in out.items()}
    return [(material(g, look), out[g], size[g]) for g in sorted(out, key=lambda g: (material(g, look) != "paint", -size[g]))]


def inset(spec, C, name, panel):
    """A closed line inside one panel becomes a panel of its own with a ring of four around it: fuel door, tow cover, sensor plate."""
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
    check(len(set(at)) == 4, f"{name} does not lie inside {panel}")
    del spec["panels"][panel]
    for i in range(4):
        j = (i + 1) % 4
        n = (at[j] - at[i]) % len(X)
        C[f"{name}_{i}"] = np.array([X[(at[i] + k) % len(X)] for k in range(n + 1)])
        spec["nodes"][f"{name}.{i}"] = X[at[i]].tolist()
    for i in range(4):
        j = (i + 1) % 4
        spec["panels"][f"{panel}Ring{i}"] = [sides[i], f"{first[j]} > {name}.{j}", f"{name}_{i}: {name}.{j} > {name}.{i}", f"{name}.{i} > {first[i]}"]
    spec["panels"][name] = [f"{name}_{i}: {name}.{i} > {name}.{(i + 1) % 4}" for i in range(4)]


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


def even_out(m, C, strength, middle, cams, paint=None, look=(), done=(), knobs=None):
    """Lines and sheet share the correction. Lines are rewritten, so the drawing and the body stay one."""
    from scipy.interpolate import PchipInterpolator

    P, quads = m["points"], m["quads"]
    pairs, side = bind(m, C)
    by = fairing.line_chains(pairs, C)
    on, photo = {}, set()
    for n, seq in by.items():
        right, left = ([v for v in seq if side[v] == s or abs(P[v, 1]) < 0.5] for s in (1, -1))
        if right and right[0] in middle and len(left) > 1:
            on[n] = left[::-1] + right[1:]
        else:
            on[n], on[n + "~"] = right, left
        if not n.startswith("F_"):
            photo |= set(seq)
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
        W = fairing.certainty(P, N, photo - guess, cams, vague=10.0 if paint else 20.0, ways=ways)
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
        V, X, m["paint"] = sheen.refine(sheet, paint["views"], paint["held"], strength, seconds=paint["seconds"], hints=paint["hints"], known=paint.get("known"), prove=paint.get("prove", False))
    else:
        V, X, info = fairing.solve(P, start, quads, folds, on, middle, W, 2.0 * strength, along=along, knobs=turn)
    by_ = getattr(sheet, "by", 0.0) if paint else 0.0
    V, X, _ = fairing.settle(P + by_, V, quads, folds, [seq for n, seq in on.items() if not n.startswith(("F_", "C_"))], middle)
    moved = {}
    for n, seq in by.items():
        if n in done:
            continue
        rows = sorted({(round(t, 5), v) for v, k, t in pairs if k == n and side[v] > 0})
        t, at = [], []
        for u, v in rows:
            if not t or u > t[-1] + 1e-4:
                t.append(u)
                at.append(X[v] - P[v])
        if len(t) < 2:
            continue
        s = edit.measure(C[n])
        shift = PchipInterpolator(t, np.array(at), extrapolate=False)(np.clip(s / s[-1], t[0], t[-1]))
        C[n] = C[n] + shift
        moved[n] = float(np.linalg.norm(shift, axis=1).max())
    # Pieces of a line that shape nothing go along with their neighbours.
    for n in set(C) - set(moved) - set(done):
        for e in (0, -1):
            hit = min(((float(np.linalg.norm(P[v] - C[n][e])), v) for v in photo if side[v] > 0), default=(1e9, 0))
            if hit[0] < 3:
                C[n] = edit.pull(C[n], e, C[n][e] + X[hit[1]] - P[hit[1]])
    return V, X, dict(lines_mm=moved)


def follow(nodes, old, C, done):
    """A finished part has moved its lines. Named points on them come along, and so does every other line that passes there."""

    box = {n: (X.min(0) - 5, X.max(0) + 5) for n, X in old.items()}
    close = lambda n, p: (p >= box[n][0]).all() and (p <= box[n][1]).all()
    settled = [n for n in old if n in done]

    def shift_at(p):
        best = np.zeros(3)
        for n in settled:
            if close(n, p) and len(old[n]) == len(C[n]):
                _, gap, at = near(old[n], p)
                if gap < 2.0:
                    d = np.array([np.interp(at, np.arange(len(old[n])), (C[n] - old[n])[:, c]) for c in range(3)])
                    best = max(best, d, key=np.linalg.norm)
        return best

    moved = {k: shift_at(np.asarray(p, float)) for k, p in nodes.items() if not isinstance(p, str)}
    spots = [(np.asarray(nodes[k], float), d) for k, d in moved.items()]
    for n in old:
        X, base = old[n], C[n] if n in done and len(C[n]) == len(old[n]) else old[n]
        s, count = edit.measure(X), np.arange(len(X))
        here = lambda at: np.array([np.interp(at, count, (base - X)[:, c]) for c in range(3)])
        rows = [] if n in done else [(s[e], shift_at(X[e])) for e in (0, -1)]
        for p, d in spots:
            if not close(n, p):
                continue
            _, gap, at = near(X, p)
            if gap < 2.0:
                rows.append((float(np.interp(at, count, s)), d - here(at)))
        if not rows or max(np.abs(r[1]).max() for r in rows) < 1e-6:
            C[n] = base.copy()
            continue
        t, d = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
        far = np.concatenate([t - 160, t + 160])  # the correction fades out along the line
        far = far[[np.abs(f - t).min() > 100 for f in far]]
        t, d = np.r_[t, far], np.vstack([d, np.zeros((len(far), 3))])
        k = np.argsort(t)
        t, first = np.unique(np.round(t[k], 1), return_index=True)
        C[n] = base + np.stack([np.interp(s, t, d[k][first][:, c]) for c in range(3)], 1)
    return {k: p if isinstance(p, str) else (np.asarray(p, float) + moved[k]).tolist() for k, p in nodes.items()}


def build(spec, C, sag, cams=None, paint=None, parts=None):
    look = spec.get("look", [])

    def drawing():
        lines = cage.Lines({n: dict(points_mm=X.tolist(), cyclic=False) for n, X in C.items()}, {})
        lines.rename(spec.get("names", {}))
        return lines

    lines = drawing()
    folds = folded(spec.get("folds", {}), lines.curves)
    plan = dict(nodes=spec.get("nodes", {}), panels=spec["panels"], stage="surface", creases={n: {k: v for k, v in r.items() if k != "hold"} for n, r in folds.items()}, rows=spec.get("rows", {}),
                snap_mm=5, push_mm=25, longest_mm=spec.get("longest_mm", 300), **({"even_mm": spec["even_mm"]} if spec.get("even_mm") else {}))  # fmt: skip
    if spec.get("strips"):
        plan["strips"] = spec["strips"]
    if spec.get("layout"):
        cage.complete(plan, lines)
    strength = float(spec.get("fair", 1.0))
    check(0 <= strength <= 100, "Use fair from 0 (lines rigid) to 100")
    groups = parts_of(plan, lines, look)
    first = list(dict.fromkeys(g[0] for g in groups))[:parts]
    groups = [g for g in groups if g[0] in first]
    knobs = {k: spec.get(k) or {} for k in ("calm", "loose", "trust", "hold")}
    check(all(isinstance(v, (int, float)) and 0.02 <= v <= 100 for t in knobs.values() for v in t.values()), "calm, loose, trust and hold take panel or line patterns with a factor from 0.02 to 100")
    ends = np.vstack([X for X in C.values()])
    about = [float(ends[:, 0].mean()), float(np.median(ends[:, 2]))]
    made, done, used = [], set(), set()
    for k, (kind, ids, size) in enumerate(groups):
        part = dict(plan, panels={i: plan["panels"][i] for i in ids}, rows={i: r for i, r in plan["rows"].items() if i in ids}, part_of_car=about)
        if "even_mm" in part:  # a small part needs smaller squares to keep its corners
            part["even_mm"] = float(np.clip(np.sqrt(size) / 4, min(40.0, part["even_mm"]), part["even_mm"]))
        m = cage.build(part, lines, sag)
        used |= m["names"]
        real = {v for e, found in m["on_line"].items() for v in e if any(not n.startswith("F_") for n in found)}
        middle = {i for i, p in enumerate(m["points"]) if abs(p[1]) < 0.5}
        m["points"] = calm(m["points"], m["quads"], real | middle, [e for e, w in zip(m["sharp"], m["strength"]) if w > 0.3])
        m["rim"] = rims(m["quads"])
        fasten(m, spec.get("gaps", {}))
        m["edges_made"] = crisp(m, folds, tuple(spec.get("inset") or ()))
        if strength:
            for n, L in lines.curves.items():
                C.setdefault(n, L.p)
            before = {n: X.copy() for n, X in C.items()}
            m["control"], m["target"], m["fair"] = even_out(m, C, strength, middle, cams, paint if k == 0 and kind == "paint" else None, look, done, knobs)
            m["points"] = m["target"]
            done |= m["names"]
            if k + 1 < len(groups):
                plan["nodes"] = follow(plan["nodes"], before, C, done)
                lines = drawing()
        else:
            m["control"], m["target"] = cage.push(m["topo"], m["points"], 25, {v for e in m["on_line"] for v in e})
        m["edges_made"] = [x for x in rolled(m, int(spec.get("level", 3))) if x["line"] in folds]
        m["kind"] = kind
        made.append(m)
    lost = sorted(set(folds) - used - {n for n, c in lines.curves.items() if n not in used})
    check(parts or not lost, "folds: these lines are not edges of the cage: " + ", ".join(lost))
    out = join(made)
    told = {r["line"] for r in out["edges_made"]}
    out["edges_made"] += [dict(line=n, between_materials=True) for n in sorted(set(folds) & used - told)]  # its edge is the joint, not a fold
    return out, lines


def join(made):
    """All parts side by side in one table. No point is shared between two of them."""
    out = dict(sharp=[], pins={}, rim=[], cut=set(), shut=set(), rows={}, on_line=defaultdict(set), owner=[], faults=[], edges_made=[], depth_open={}, paint=None, parts=[])
    n = 0
    for m in made:
        add = lambda e: tuple(int(x) + n for x in e)
        out["sharp"] += [add(e) for e in np.asarray(m["sharp"], int).reshape(-1, 2)]
        out["rim"] += [add(e) for e in m["rim"]]
        out["cut"] |= {add(e) for e in m["cut"]}
        out["rows"] |= {str(p["id"]): [sum(int(m["counts"][q["edge"]]) for q in p["sides"][i]) for i in (0, 1)] for p in m["patches"]}
        out["shut"] |= {add(e) for e in m.get("shut", ())}
        out["pins"] |= {int(v) + n: a for v, a in m["pins"].items()}
        for e, found in m["on_line"].items():
            out["on_line"][add(e)] |= found
        out["owner"] += list(m["owner"])
        out["faults"] += list(m["faults"])
        out["edges_made"] += m["edges_made"]
        out["depth_open"] |= {k: v for k, v in m.get("depth_open", {}).items() if k not in out["depth_open"]}
        out["paint"] = out["paint"] or m.get("paint")
        out["parts"].append(dict(material=m["kind"], panels=sorted({str(o).split("~")[0].split(".")[0] for o in m["owner"]}), quads_per_half=len(m["quads"]) // 2))
        m["shifted"] = np.asarray(m["quads"]) + n
        n += len(m["points"])
    for k in ("points", "control", "target"):
        out[k] = np.vstack([m[k] for m in made])
    out["quads"] = np.vstack([m["shifted"] for m in made])
    out["bevel"] = np.concatenate([m["bevel"] for m in made])
    out["strength"] = np.concatenate([np.asarray(m["strength"], float).reshape(-1) for m in made])
    return out


def hooks(X, N, share=0.18, least=250.0, limit=6.0):
    """Ends of a line that leave the way the line was going, in depth. There few photos agree, and the sheet gets a pit or a horn.

    X: points, N: which way depth is at each point. Returns (end 0 or -1, mm it stands out)"""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
    if s[-1] < least or len(X) < 8:
        return []
    out = []
    for e, S in ((0, s), (-1, s[-1] - s)):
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


def paint_views(spec, folder, cams, details):
    """The photos whose paint bends the sheet, and those kept back to prove it"""
    raw = spec["paint"]
    ok = {"images", "hold_out", "cameras", "skip", "hide", "hints", "seconds", "known", "prove"}
    check(isinstance(raw, dict) and not set(raw) - ok, "paint holds images, hold_out, cameras, skip, hide, hints, seconds")
    check(cams is not None, "paint needs cameras")
    cams = {**cams, **(read((folder / raw["cameras"]).resolve(strict=True))["cameras"] if raw.get("cameras") else {})}
    images = raw.get("images")
    base = folder
    if isinstance(images, str):
        base = (folder / images).resolve(strict=True).parent
        images = read((folder / raw["images"]).resolve(strict=True))
        images = images.get("images", images)
    check(isinstance(images, dict) and len(images) >= 3, "paint.images holds view: photo, or the trace request. Give three or more")
    images = {v: base / f for v, f in images.items()}
    images.update({v: folder / f for v, f in raw.get("hold_out", {}).items()} if isinstance(raw.get("hold_out"), dict) else {})
    held = list(raw.get("hold_out", []))
    check(held, "Name one or two photos in paint.hold_out. They take no part and show whether the new shape is true")
    lost = sorted(v for v in images if v not in cams) + sorted(v for v in held if v not in images)
    check(not lost, "No camera or photo for " + ", ".join(lost))
    from tracer import pack

    views = []
    for v, f in images.items():
        im = cv.imread(str(f.resolve(strict=True)))
        check(im is not None and im.shape[:2] == (cams[v]["height"], cams[v]["width"]), f"{v}: photo and camera have different sizes")
        views.append((v, im, pack(cams[v]), (cams[v]["width"], cams[v]["height"])))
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
    spec = cage.merge(spec, base)
    raw = read((base / spec["lines"]).resolve(strict=True))
    C = {p["id"]: p["marks_mm"] for p in raw["paths"]} if "paths" in raw else raw
    C = {n: np.asarray(X, float) for n, X in C.items()}
    check(all(X.ndim == 2 and X.shape[1] == 3 and len(X) >= 2 for X in C.values()), "lines holds name: [[x, y, z], ...] in mm")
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
    cams = read((base / spec["cameras"]).resolve(strict=True))["cameras"] if spec.get("cameras") else None
    if cams:
        shifts(changes, before, both, cams)
    welded += close_ends(C, tol) if tol and spec.get("edits") else 0
    for n, panel in (spec.get("inset") or {}).items():
        check(n in details and panel in spec["panels"], f"inset {n}: give a closed detail line and the panel it lies in")
        C[n] = details.pop(n)
        inset(spec, C, n, panel)
    sweeps = {}
    for n, r in (spec.get("sweeps") or {}).items():
        check(isinstance(r, dict) and {"top", "base", "width_mm"} <= set(r) and set(r) <= {"top", "base", "width_mm", "material"}, f"sweeps {n}: give top, base, width_mm and material")
        both = {**C, **details}
        check(r["top"] in both and r["base"] in both, f"sweeps {n}: unknown line")
        sweeps[n] = dict(top=np.round(both[r["top"]], 3).tolist(), base=np.round(both[r["base"]], 3).tolist(), width_mm=float(r["width_mm"]), material=r.get("material", "plastic"))
    ties = []
    for n, X in C.items():
        for e in (0, -1):
            hit = min(((near(Y, X[e]), k) for k, Y in C.items() if k != n), key=lambda h: h[0][1], default=((None, 9, 0), ""))
            if hit[0][1] < 1.0:
                ties.append((n, e, hit[1], edit.share(C[hit[1]], hit[0][2])))
    return dict(spec=spec, C=C, details=details, sides=sides, free=free, before=before, changes=changes, cams=cams, sweeps=sweeps, ties=ties, welded=welded, tol=tol,
                paint=paint_views(spec, base, cams, details) if spec.get("paint") else None)  # fmt: skip


def shape(state, parts=None):
    """Lines in, sheet out. parts=1 makes only the first material, the paint with all its pieces, which is what a trial needs"""
    spec, C, ties = state["spec"], state["C"], state["ties"]
    m, lines = build(spec, C, float(spec.get("sag_mm", 2)), state["cams"], state["paint"], parts)
    for n, X in lines.curves.items():
        C.setdefault(n, X.p)
    for _ in range(2):  # what met before the correction meets after it
        for n, e, k, t in ties:
            C[n] = edit.pull(C[n], e, edit.at(C[k], t), 120)
    return m, lines


def openings(spec, m):
    """Which edges open, how wide and how deep"""
    gaps = spec.get("gaps", {})
    gaps = {k: 3.5 for k in gaps} if isinstance(gaps, list) else gaps
    gaps = {k: (g, 99.0) if isinstance(g, (int, float)) else tuple(g) for k, g in gaps.items()}
    check(all(len(g) == 2 and 1 <= g[0] <= 12 and 2 <= g[1] <= 99 for g in gaps.values()), "gaps holds line patterns with 1 to 12 mm, or [mm, depth_mm] where little room lies behind")
    part, deep = {}, {}
    for e, found in m["on_line"].items():
        w = [g for n in found for k, g in gaps.items() if fnmatchcase(n, k)]
        if w:
            e = tuple(sorted(map(int, e)))
            part[e], deep[e] = float(max(g[0] for g in w)), float(min(g[1] for g in w))
    joint = float(spec.get("joint_mm", 1.0))
    check(0 <= joint <= 6, "Use joint_mm from 0 to 6")
    if joint:  # the rim of every part rolls in, so two materials meet in a joint and not in a painted line
        for e in m["rim"]:
            part.setdefault(tuple(sorted(e)), joint)
    return gaps, part, deep


def run(src, dst, background, spec=None):
    state = prepare(spec if spec is not None else read(src), src.parent)
    spec, C, details, sides, free, before, changes, sweeps, welded, tol = (state[k] for k in ("spec", "C", "details", "sides", "free", "before", "changes", "sweeps", "welded", "tol"))
    m, lines = shape(state)
    pairs, side = bind(m, C)
    gaps, part, deep = openings(spec, m)
    lost = [k for k in gaps if not any(fnmatchcase(n, k) for found in m["on_line"].values() for n in found)]
    used = sorted({n for _, n, _ in pairs})
    issues = []
    for n in sorted(set(C) - set(used)):
        if not any(n in parts for parts in lines.parts.values()):
            flag(issues, "LINE_NOT_USED", n, "This line shapes nothing yet. Give it a panel edge.", "REVIEW")
    for f in m["faults"]:
        flag(issues, "PANEL_CORNER", f[0], f[3], "REVIEW", xyz_mm=np.round(f[1], 1).tolist(), angle_deg=round(float(f[2])))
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
    for k in lost:
        flag(issues, "GAP_NOT_CUT", k, "No panel edge runs along this line, so there is nothing to open.", "REVIEW")
    np.savez(dst / "plan.npz", part=np.array(list(part), int).reshape(-1, 2), part_mm=np.array(list(part.values()), float), part_deep=np.array([deep.get(e, 99.0) for e in part], float), points=m["points"], control=m["control"], quads=m["quads"], owner=m["owner"], sharp=np.array(m["sharp"]).reshape(-1, 2),
             strength=m["strength"], bevel=m["bevel"], side=side, pin=np.array(list(m["pins"]), int), pin_steps=np.array(list(m["pins"].values()), float), pair_v=[p[0] for p in pairs], pair_line=[p[1] for p in pairs], pair_t=[p[2] for p in pairs])  # fmt: skip
    write(dst / "used.json", {n: np.round(C[n], 3).tolist() for n in used})
    write(dst / "look.json", spec.get("look", []))
    write(dst / "sweeps.json", sweeps)
    level = int(spec.get("level", 3))
    check(1 <= level <= 4, "Use level 1..4")
    background("live_build.py", [dst / "plan.npz", dst / "used.json", dst / "Live.blend", "--look", dst / "look.json", "--level", level, "--details", dst / "details.json", "--sweeps", dst / "sweeps.json", "--report", dst / "skin.json", "--skin", dst / "skin.npz"], None)
    skin = read(dst / "skin.json")
    for row in skin["off_line"]:
        flag(issues, "SKIN_OFF_LINE", row["line"], "The rounded skin misses this line. Give its panel more rows or check the corner there.", "REVIEW", mm=row["mm"])
    T, N = cKDTree(m["target"]), net.normals(m["target"], m["quads"])
    for n in used:
        if n.startswith(("F_", "C_")):
            continue
        for e, mm in hooks(before[n] if n in before else C[n], N[T.query(before[n] if n in before else C[n])[1]]):
            flag(issues, "END_STANDS_OUT", f"{n}@{'start' if e == 0 else 'end'}", "The last stretch leaves the way the line was going and comes out of the sheet. That makes a pit beside it. Compare with a photo from the side, then move or shorten the end.", "REVIEW", mm=round(mm, 1), depth_open_mm=m.get("depth_open", {}).get(n))
    if m.get("paint"):
        if not m["paint"]["used"]:
            flag(issues, "PAINT_NOT_USED", "paint", m["paint"]["why"], "REVIEW")
        for r in m["paint"].get("unsure", []):
            flag(issues, "IN_OR_OUT", " and ".join(r["lines"]), "Photos explain this shape both ways round. Look at the photo: is the area between the lines sunk or raised? Then give the depth in paint.hints.", "REVIEW", **{k: r[k] for k in ("this_mm", "other_mm")})
    lines_now = [r for r in m["edges_made"] if "kind" in r and r["kind"] != "shut line"]
    for r in lines_now:
        if r["turn_deg"] < 4:
            flag(issues, "LINE_IS_FLAT", r["line"], "The sheet does not turn here, so no bevel can show an edge. Give the line its true depth, let paint find it, or take it out of folds.", "REVIEW", turn_deg=r["turn_deg"])
        elif r["kind"] == "none":
            flag(issues, "LINE_WITHOUT_EDGE", r["line"], "This line has no bevel of its own.", "REVIEW")
    closed = sorted(n for n, X in details.items() if np.linalg.norm(X[0] - X[-1]) < 2)
    missing = missing_work(spec, m, lines_now, gaps, part, deep, open_ends, issues)
    half = len(m["quads"]) // 2
    write(dst / "panels.json", [str(o) for o in m["owner"]])
    write(dst / "nodes.json", spec["nodes"])
    with np.load(dst / "skin.npz") as z:
        on = {n: np.asarray(r["points_mm"], float) for n, r in read(dst / "details.json").items()}
        sight.sheet({k: z[k] for k in z.files}, {n: C[n] for n in shown}, on, dst / "views.jpg", sides, open_ends, free)
    data = dict(status=result(issues), scope="Body bound to its lines. Change it with edits and run again, never by moving polygons.", issues=issues, edits=changes, ready_for_panel_trial=False,
                how_made=dict(laid_out="panel plan and folds", computed="points on lines, rows between them, calm sheet between the lines, subdivision", hand_moved_polygons=0), character_lines=m["edges_made"], paint=m.get("paint"), parts=m["parts"],
                line_depth_mm=dict(sorted(m.get("depth_open", {}).items(), key=lambda x: -x[1])),
                still_only_drawn=sorted(details), closed_details=closed, missing=missing,
                brief=dict(finished=not missing, missing=missing, lines=sum(not n.startswith(("F_", "C_")) for n in shown), details=len(details), loose_ends=len(open_ends), snapped_details=snapped, quads_per_half=half, parts=len(m["parts"]), welded_ends=welded, skin_to_line_mm=skin["median_mm"], worst_line_mm=skin["max_mm"], look_at="views.jpg", body="Live.blend",
                           next="Write edits for what is wrong and run live again"))  # fmt: skip
    write(dst / "report.json", data)
    return data
