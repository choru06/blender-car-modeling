"""Lines in, body out. The body stays bound to its lines, so later changes are made on curves and never on polygons."""

from collections import defaultdict
from fnmatch import fnmatchcase
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
import cage
import shell_net as net
from quality import check, flag, read, result, write

FIELDS = {"lines", "layout", "names", "drop", "nodes", "panels", "folds", "look", "rows", "sag_mm", "longest_mm", "weld_mm", "level", "object"}


def near(X, p):
    a, d = X[:-1], np.diff(X, axis=0)
    u = np.clip(((p - a) * d).sum(1) / ((d * d).sum(1) + 1e-9), 0, 1)
    q = a + u[:, None] * d
    g = np.linalg.norm(q - p, axis=1)
    i = int(g.argmin())
    return q[i], float(g[i]), i + u[i]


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


def build(spec, C, sag):
    lines = cage.Lines({n: dict(points_mm=X.tolist(), cyclic=False) for n, X in C.items()}, {})
    lines.rename(spec.get("names", {}))
    folds = {k: v for k, v in spec.get("folds", {}).items()}
    # A pattern names many lines at once: "Fog_*": {"radius_mm": 5}
    folds = {n: v for k, v in folds.items() for n in lines.curves if fnmatchcase(n, k)}
    plan = dict(nodes=spec.get("nodes", {}), panels=spec["panels"], stage="surface", creases=folds, rows=spec.get("rows", {}),
                snap_mm=5, push_mm=25, longest_mm=spec.get("longest_mm", 300))  # fmt: skip
    if spec.get("layout"):
        cage.complete(plan, lines)
    m = cage.build(plan, lines, sag)
    real = {v for e, found in m["on_line"].items() for v in e if any(not n.startswith("F_") for n in found)}
    middle = {i for i, p in enumerate(m["points"]) if abs(p[1]) < 0.5}
    X = calm(m["points"], m["quads"], real | middle, [e for e, w in zip(m["sharp"], m["strength"]) if w > 0.3])
    m["points"] = X
    m["control"], m["target"] = cage.push(m["topo"], X, 25, {v for e in m["on_line"] for v in e})
    return m, lines


def run(src, dst, background):
    spec = read(src)
    check(not set(spec) - FIELDS, "Unexpected field: " + ", ".join(sorted(set(spec) - FIELDS)))
    check(spec.get("lines") and (spec.get("panels") or spec.get("layout")), "Supply lines and panels, or a layout")
    spec = cage.merge(spec, src.parent)
    raw = read((src.parent / spec["lines"]).resolve(strict=True))
    C = {p["id"]: p["marks_mm"] for p in raw["paths"]} if "paths" in raw else raw
    C = {n: np.asarray(X, float) for n, X in C.items()}
    check(all(X.ndim == 2 and X.shape[1] == 3 and len(X) >= 2 for X in C.values()), "lines holds name: [[x, y, z], ...] in mm")
    tol = float(spec.get("weld_mm", 8))
    check(0 <= tol <= 15, "Use weld_mm from 0 to 15")
    for X in C.values():
        X[np.abs(X[:, 1]) < 1, 1] = 0
    welded = close_ends(C, tol) if tol else 0
    m, lines = build(spec, C, float(spec.get("sag_mm", 2)))
    for n, X in lines.curves.items():
        C.setdefault(n, X.p)
    pairs, side = bind(m, C)
    used = sorted({n for _, n, _ in pairs})
    issues = []
    for n in sorted(set(C) - set(used)):
        if not any(n in parts for parts in lines.parts.values()):
            flag(issues, "LINE_NOT_USED", n, "This line shapes nothing yet. Give it a panel edge.", "REVIEW")
    for f in m["faults"]:
        flag(issues, "PANEL_CORNER", f[0], f[3], "REVIEW", xyz_mm=np.round(f[1], 1).tolist(), angle_deg=round(float(f[2])))
    np.savez(dst / "plan.npz", points=m["points"], control=m["control"], quads=m["quads"], owner=m["owner"], sharp=np.array(m["sharp"]).reshape(-1, 2),
             strength=m["strength"], side=side, pair_v=[p[0] for p in pairs], pair_line=[p[1] for p in pairs], pair_t=[p[2] for p in pairs])  # fmt: skip
    write(dst / "used.json", {n: np.round(C[n], 3).tolist() for n in used})
    write(dst / "look.json", spec.get("look", []))
    level = int(spec.get("level", 3))
    check(1 <= level <= 4, "Use level 1..4")
    background("live_build.py", [dst / "plan.npz", dst / "used.json", dst / "Live.blend", "--look", dst / "look.json", "--level", level, "--report", dst / "skin.json"], None)
    skin = read(dst / "skin.json")
    for row in skin["off_line"]:
        flag(issues, "SKIN_OFF_LINE", row["line"], "The rounded skin misses this line. Give its panel more rows or check the corner there.", "REVIEW", mm=row["mm"])
    half = len(m["quads"]) // 2
    data = dict(status=result(issues), scope="Body bound to its lines. Edit the curves in the collection Lines, never the mesh.", issues=issues, ready_for_panel_trial=False,
                how_made=dict(laid_out="panel plan and folds", computed="points on lines, rows between them, calm sheet between the lines, subdivision", hand_moved_polygons=0),
                brief=dict(lines=len(used), quads_per_half=half, welded_ends=welded, skin_to_line_mm=skin["median_mm"], worst_line_mm=skin["max_mm"], open="Live.blend",
                           next="Move curve handles. Run live again only when a line or a panel is added."))  # fmt: skip
    write(dst / "report.json", data)
    return data
