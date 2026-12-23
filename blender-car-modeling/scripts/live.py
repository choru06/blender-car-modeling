"""Lines in, body out, for an agent. Every change is a command on a line, the answer is numbers and one picture. Polygons are never touched."""

from collections import defaultdict
from fnmatch import fnmatchcase
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
import cage
import edit
import fairing
import shell_net as net
import sight
from edit import near
from quality import check, flag, read, result, write

FIELDS = {"lines", "layout", "names", "drop", "nodes", "panels", "folds", "look", "rows", "sag_mm", "longest_mm", "weld_mm", "level", "object", "edits", "fades", "details", "cameras", "fair", "gaps"}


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


def crisp(m, folds):
    """Turn radius, hold and fade of each line into how sharp its edges are, and report what came out"""
    edges, w, r = np.asarray(m["sharp"], int).reshape(-1, 2), np.array(m["strength"], float), np.array(m["radius"], float)
    hold = np.ones(len(edges))
    of = [m["on_line"].get(tuple(sorted(map(int, e))), set()) for e in edges]
    for i, found in enumerate(of):
        named = [folds[n] for n in found if n in folds]
        if named:
            hold[i] = max(float(f.get("hold", 1)) for f in named)
    steps, turn = fairing.sharpness(m["quads"], m["points"], edges, np.maximum(r, 0.3))
    steps = steps * w * hold
    m["steps"], m["strength"] = steps, np.sqrt(steps / 10)  # Blender stores a crease as the root of its sharpness
    m["cut"] = {tuple(sorted(map(int, e))) for e, a in zip(edges, w * hold) if a > 0.12}
    rows = []
    for n in sorted(folds):
        i = [k for k, found in enumerate(of) if n in found and m["points"][edges[k]].mean(0)[1] >= -1]
        if i:
            rows.append(dict(line=n, radius_mm=round(float(np.median(r[i])), 1), turn_deg=round(float(np.median(turn[i])), 1), sharp_steps=round(float(np.median(steps[i])), 1)))
    return rows


def border(m, look):
    """Glass, plastic and paint are separate parts. Where they meet the sheet may turn, so each keeps its own calm shape."""
    kind = [next((c for p, c in look if fnmatchcase(str(o).split("~")[0].split(".")[0], p)), "paint") for o in m["owner"]]
    beside = defaultdict(set)
    for f, q in enumerate(m["quads"]):
        for i in range(4):
            beside[tuple(sorted((int(q[i - 1]), int(q[i]))))].add(kind[f])
    have = {tuple(sorted(map(int, e))): k for k, e in enumerate(m["sharp"])}
    more = [e for e, k in beside.items() if len(k) > 1 and e not in have]
    strength = np.array(m["strength"], float) if len(m["sharp"]) else np.zeros(0)
    for e, k in beside.items():
        if len(k) > 1 and e in have:
            strength[have[e]] = 1.0
    m["sharp"] = np.array([*map(tuple, m["sharp"]), *more], int).reshape(-1, 2)
    m["strength"] = np.r_[strength, np.ones(len(more))]
    m["radius"] = np.r_[np.asarray(m["radius"], float) if len(strength) else np.zeros(0), np.full(len(more), 2.0)]


def even_out(m, C, strength, middle, cams):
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
    W = fairing.certainty(P, N, photo - guess, cams or {}) if cams else {v: (np.eye(3) - np.outer(N[v], N[v])) / 1.5**2 + np.outer(N[v], N[v]) / 5.0**2 for v in photo - guess}
    W.update({v: np.eye(3) / 5.0**2 for v in guess})
    along = {}
    for seq in on.values():
        for a, v, b in zip([seq[0], *seq[:-1]], seq, [*seq[1:], seq[-1]]):
            d = P[b] - P[a]
            along[v] = d / (np.linalg.norm(d) + 1e-9)
    folds = {tuple(sorted(map(int, e))): float(w) for e, w in zip(m["sharp"], m["steps"])}, m["cut"]
    V, X, info = fairing.solve(P, cage.push(m["topo"], P, 25, photo)[0], quads, folds, on, middle, W, 0.002 * strength, along=along)
    moved = {}
    for n, seq in by.items():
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
    for n in set(C) - set(moved):
        for e in (0, -1):
            hit = min(((float(np.linalg.norm(P[v] - C[n][e])), v) for v in photo if side[v] > 0), default=(1e9, 0))
            if hit[0] < 3:
                C[n] = edit.pull(C[n], e, C[n][e] + X[hit[1]] - P[hit[1]])
    return V, X, dict(lines_mm=moved)


def build(spec, C, sag, cams=None):
    lines = cage.Lines({n: dict(points_mm=X.tolist(), cyclic=False) for n, X in C.items()}, {})
    lines.rename(spec.get("names", {}))
    folds = folded(spec.get("folds", {}), lines.curves)
    plan = dict(nodes=spec.get("nodes", {}), panels=spec["panels"], stage="surface", creases={n: {k: v for k, v in r.items() if k != "hold"} for n, r in folds.items()}, rows=spec.get("rows", {}),
                snap_mm=5, push_mm=25, longest_mm=spec.get("longest_mm", 300))  # fmt: skip
    if spec.get("layout"):
        cage.complete(plan, lines)
    m = cage.build(plan, lines, sag)
    real = {v for e, found in m["on_line"].items() for v in e if any(not n.startswith("F_") for n in found)}
    border(m, spec.get("look", []))
    middle = {i for i, p in enumerate(m["points"]) if abs(p[1]) < 0.5}
    X = calm(m["points"], m["quads"], real | middle, [e for e, w in zip(m["sharp"], m["strength"]) if w > 0.3])
    m["points"] = X
    m["edges_made"] = crisp(m, folds)
    strength = float(spec.get("fair", 1.0))
    check(0 <= strength <= 100, "Use fair from 0 (lines rigid) to 100")
    if strength:
        for n, L in lines.curves.items():
            C.setdefault(n, L.p)
        m["points"] = X
        m["control"], m["target"], m["fair"] = even_out(m, C, strength, middle, cams)
        m["points"] = m["target"]
        return m, lines
    m["points"] = X
    m["control"], m["target"] = cage.push(m["topo"], X, 25, {v for e in m["on_line"] for v in e})
    return m, lines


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
    details, sides, free = {}, {}, set()
    for f in [spec["details"]] if isinstance(spec.get("details"), str) else spec.get("details", []):
        f = (src.parent / f).resolve(strict=True)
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
    cams = read((src.parent / spec["cameras"]).resolve(strict=True))["cameras"] if spec.get("cameras") else None
    if cams:
        shifts(changes, before, both, cams)
    welded += close_ends(C, tol) if tol and spec.get("edits") else 0
    ties = []
    for n, X in C.items():
        for e in (0, -1):
            hit = min(((near(Y, X[e]), k) for k, Y in C.items() if k != n), key=lambda h: h[0][1], default=((None, 9, 0), ""))
            if hit[0][1] < 1.0:
                ties.append((n, e, hit[1], edit.share(C[hit[1]], hit[0][2])))
    m, lines = build(spec, C, float(spec.get("sag_mm", 2)), cams)
    for n, X in lines.curves.items():
        C.setdefault(n, X.p)
    for _ in range(2):  # what met before the correction meets after it
        for n, e, k, t in ties:
            C[n] = edit.pull(C[n], e, edit.at(C[k], t), 120)
    pairs, side = bind(m, C)
    gaps = spec.get("gaps", {})
    gaps = {k: 3.5 for k in gaps} if isinstance(gaps, list) else gaps
    check(all(isinstance(g, (int, float)) and 1 <= g <= 12 for g in gaps.values()), "gaps holds line patterns with 1 to 12 mm")
    part = {}
    for e, found in m["on_line"].items():
        w = [g for n in found for k, g in gaps.items() if fnmatchcase(n, k)]
        if w:
            part[tuple(sorted(map(int, e)))] = float(max(w))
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
    np.savez(dst / "plan.npz", part=np.array(list(part), int).reshape(-1, 2), part_mm=np.array(list(part.values()), float), points=m["points"], control=m["control"], quads=m["quads"], owner=m["owner"], sharp=np.array(m["sharp"]).reshape(-1, 2),
             strength=m["strength"], side=side, pair_v=[p[0] for p in pairs], pair_line=[p[1] for p in pairs], pair_t=[p[2] for p in pairs])  # fmt: skip
    write(dst / "used.json", {n: np.round(C[n], 3).tolist() for n in used})
    write(dst / "look.json", spec.get("look", []))
    level = int(spec.get("level", 3))
    check(1 <= level <= 4, "Use level 1..4")
    background("live_build.py", [dst / "plan.npz", dst / "used.json", dst / "Live.blend", "--look", dst / "look.json", "--level", level, "--details", dst / "details.json", "--report", dst / "skin.json", "--skin", dst / "skin.npz"], None)
    skin = read(dst / "skin.json")
    for row in skin["off_line"]:
        flag(issues, "SKIN_OFF_LINE", row["line"], "The rounded skin misses this line. Give its panel more rows or check the corner there.", "REVIEW", mm=row["mm"])
    half = len(m["quads"]) // 2
    write(dst / "panels.json", [str(o) for o in m["owner"]])
    write(dst / "nodes.json", spec["nodes"])
    with np.load(dst / "skin.npz") as z:
        on = {n: np.asarray(r["points_mm"], float) for n, r in read(dst / "details.json").items()}
        sight.sheet({k: z[k] for k in z.files}, {n: C[n] for n in shown}, on, dst / "views.jpg", sides, open_ends, free)
    data = dict(status=result(issues), scope="Body bound to its lines. Change it with edits and run again, never by moving polygons.", issues=issues, edits=changes, ready_for_panel_trial=False,
                how_made=dict(laid_out="panel plan and folds", computed="points on lines, rows between them, calm sheet between the lines, subdivision", hand_moved_polygons=0), character_lines=m["edges_made"],
                brief=dict(lines=sum(not n.startswith(("F_", "C_")) for n in shown), details=len(details), loose_ends=len(open_ends), snapped_details=snapped, quads_per_half=half, welded_ends=welded, skin_to_line_mm=skin["median_mm"], worst_line_mm=skin["max_mm"], look_at="views.jpg", body="Live.blend",
                           next="Write edits for what is wrong and run live again"))  # fmt: skip
    write(dst / "report.json", data)
    return data
