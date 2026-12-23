"""How far a body is from finished, in numbers that point at places.

Between two folds a car section bends once: more, then less. Every second hump is a wave that light shows at once.
Lines run as they were drawn, folds really turn, and paint shines as in the photos. Each of these gets a value, a target and the spots where it is worst."""

from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
import fairing
from fairing import one_bend, rows_of, windows
import shell_net as net
from edit import measure, near

# A dent of 2 mm in a hand's breadth of a door reads about 0.5 as a hot spot.
TARGET = dict(waves=0.12, hot=0.35, wobble=0.15, crooked=0.60, off_px=2.0, light=16.0)  # degrees, degrees, degrees, degrees, thousandths of a picture, grey levels
WEIGHT = dict(waves=2.0, hot=1.6, wobble=1.0, crooked=0.8, off_px=1.5, light=3.0, flat=0.6, broken=0.5, loose=0.3)
SHOWN = ("paint", "glass", "lamp")


def fine(m, levels=2):
    """The finished skin after a few subdivisions, with everything the cage knows carried along"""
    q, n = np.asarray(m["quads"]), len(m["control"])
    at = {tuple(sorted(map(int, e))): float(w) ** 2 * 10 for e, w in zip(m["sharp"], m["strength"])} | {(v,): a for v, a in m["pins"].items()}
    X, fold, face = np.asarray(m["control"], float), set(m["cut"]), np.arange(len(q))
    tags = defaultdict(set)
    for e, names in m["on_line"].items():
        for k in names:
            tags[tuple(sorted(map(int, e)))].add(k)
    for _ in range(levels):
        M, q2, at, edges, _o = fairing.subdivide(q, n, at)
        index = {tuple(e): i for i, e in enumerate(edges.tolist())}
        half = lambda e: [tuple(sorted((v, n + index[e]))) for v in e]
        fold = {h for e in fold if e in index for h in half(e)}
        tags = defaultdict(set, {h: k for e, k in tags.items() if e in index for h in half(e)})
        X = M @ X
        q, n, face = q2, M.shape[0], np.repeat(face, 4)
    return X, q, face, fold, tags


def waves(X, q, fold):
    """Wave at every point of the skin: how many degrees the sheet leans off its calm run. Light shows a few tenths."""
    Q, owner, edge = fairing.cut_open(q, len(X), fold)
    Y = X[owner]
    N = net.normals(Y, Q)
    total, count = np.zeros(len(Y)), np.zeros(len(Y))
    drop = fairing.RINGS
    for row in rows_of(Q, edge):
        r = np.array(row)
        a = drop if edge[r[0]] else 1
        b = len(r) - (drop if edge[r[-1]] else 1)
        if b - a < 7:
            continue
        P = Y[r]
        d = np.diff(P, axis=0)
        L = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
        u = d / L[:, None]
        turn = -((u[1:] - u[:-1]) * N[r[1:-1]]).sum(1)
        h = (L[1:] + L[:-1]) / 2
        k = turn / np.maximum(h, 1.0)
        k = np.convolve(np.pad(k, 1, "edge"), [0.25, 0.5, 0.25], "valid")
        k, h, at = k[a - 1 : b - 1], h[a - 1 : b - 1], r[a:b]
        s = np.cumsum(h)
        if s[-1] - s[0] < 120:
            continue
        for i, j in windows(len(k), s):
            w = one_bend(k[i:j], h[i:j])
            np.maximum.at(total, at[i:j], w)  # the worse of the two ways across a point, as light runs over both
            count[at[i:j]] += 1
    w = np.degrees(total)
    out, c = np.zeros(len(X)), np.zeros(len(X))
    np.add.at(out, owner, w * (count > 0)), np.add.at(c, owner, count > 0)
    return out / np.maximum(c, 1), c > 0


def areas(X, q):
    a = np.zeros(len(X))
    d1, d2 = X[q[:, 2]] - X[q[:, 0]], X[q[:, 3]] - X[q[:, 1]]
    f = np.linalg.norm(np.cross(d1, d2), axis=1) / 2
    for i in range(4):
        np.add.at(a, q[:, i], f / 4)
    return a, f


def line_points(tags, X, C):
    """Every drawn line as it runs on the skin, on the working half, walked from edge to edge"""
    found = defaultdict(lambda: defaultdict(set))
    for (a, b), names in tags.items():
        if min(X[a, 1], X[b, 1]) >= -1e-6:
            for n in names:
                found[n][a].add(b)
                found[n][b].add(a)
    out = {}
    for n, go in found.items():
        if n not in C or n.startswith(("F_", "C_")) or len(go) < 6:
            continue
        left, best = set(go), []
        while left:  # the longest run, should a line come in pieces
            ends = [v for v in left if len(go[v] & left) == 1] or list(left)
            run = [min(ends, key=lambda v: np.linalg.norm(X[v] - C[n][0]))]
            left.discard(run[0])
            while True:
                on = [v for v in go[run[-1]] if v in left]
                if not on:
                    break
                if len(run) > 1:  # at a fork go straight on
                    d = X[run[-1]] - X[run[-2]]
                    on.sort(key=lambda v: -((X[v] - X[run[-1]]) @ d) / (np.linalg.norm(X[v] - X[run[-1]]) + 1e-9))
                run.append(on[0])
                left.discard(on[0])
            best = max(best, run, key=len)
        if len(best) >= 6:
            out[n] = np.array(best)
    return out


def bends(P, N):
    """How many degrees a line leans off its calm run within the sheet, and where most"""
    d = np.diff(P, axis=0)
    L = np.linalg.norm(d, axis=1)
    keep = np.r_[True, L > 2.0]
    P, N = P[keep], N[keep]
    if len(P) < 9:
        return 0.0, None
    d = np.diff(P, axis=0)
    L = np.linalg.norm(d, axis=1)
    u = d / L[:, None]
    side = np.cross(N[1:-1], (u[1:] + u[:-1]) / 2)
    side /= np.linalg.norm(side, axis=1)[:, None] + 1e-9
    h = (L[1:] + L[:-1]) / 2
    k = ((u[1:] - u[:-1]) * side).sum(1) / h
    k = np.convolve(np.pad(k, 1, "edge"), [0.25, 0.5, 0.25], "valid")
    s, r = np.cumsum(h), np.zeros(len(k))
    for a, b in windows(len(k), s):
        r[a:b] = np.maximum(r[a:b], one_bend(k[a:b], h[a:b]))
    return float(np.degrees((r * h).sum() / h.sum())), P[1 + int(np.argmax(r))]


def crooked_line(P, N, D, normal_at, corner):
    """Lean of a line on the skin beyond what was drawn. Real corners part it, so they do not count as wobble"""
    cut = [0, *[i for i in range(4, len(P) - 4) if corner[i]], len(P) - 1]
    sum_, long, worst, place = 0.0, 0.0, -1.0, P[0]
    sd = measure(D)
    for a, b in zip(cut[:-1], cut[1:]):
        if b - a < 8:
            continue
        w, p = bends(P[a : b + 1], N[a : b + 1])
        t = sorted(float(np.interp(near(D, P[i])[2], np.arange(len(D)), sd)) for i in (a, b))
        if t[1] - t[0] < 40:
            continue
        E = np.stack([np.interp(np.linspace(*t, max(9, int((t[1] - t[0]) / 22))), sd, c) for c in D.T], 1)
        w = max(0.0, w - bends(E, normal_at(E))[0])
        L = t[1] - t[0]
        sum_, long = sum_ + w * L, long + L
        if w > worst and p is not None:
            worst, place = w, p
    return (sum_ / long if long else 0.0), place


def even(P, step=22.0):
    s = measure(P)
    return np.stack([np.interp(np.linspace(0, s[-1], max(9, int(s[-1] / step))), s, c) for c in P.T], 1)


def off_photos(lines, X, N, drawn, cams):
    """How far each line has left its place in the photos: thousandths of the picture, square to the line"""
    from tracer import pack, shoot

    out = defaultdict(list)
    for c in cams.values():
        k, size = pack(c), (c["width"], c["height"])
        R = net_rotation(k)
        eye = -R.T @ k[3:6] * 1000
        for n, v in lines.items():
            for m in (np.array([1, 1, 1]), np.array([1, -1, 1])):
                P, Q = X[v] * m, drawn[n] * m
                d = P - eye
                if np.median((d * (N[v] * m)).sum(1) / np.linalg.norm(d, axis=1)) > -0.15:
                    continue
                a, b = shoot(k, size, P), shoot(k, size, even(Q, 10.0))
                if (a < 0).any() or (a > np.array(size)).any():
                    continue
                t = np.gradient(b, axis=0)
                t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9
                i = cKDTree(b).query(a)[1]
                g = np.abs((a - b[i]) @ np.array([[0, 1], [-1, 0]]) * t[i]).sum(1) if False else np.abs((a - b[i])[:, 0] * -t[i][:, 1] + (a - b[i])[:, 1] * t[i][:, 0])
                out[n].append(float(np.sqrt((g**2).mean())) * 1000 / max(size))
    return {n: float(np.median(r)) for n, r in out.items()}


def net_rotation(k):
    import cv2 as cv

    return np.array(cv.Rodrigues(np.asarray(k[:3], float))[0])


def spots(X, w, area, ok, panel, count=8, reach=110.0, apart=260.0):
    """The worst places, one per neighbourhood, on the working half"""
    i = np.flatnonzero(ok & (X[:, 1] >= -1e-6))
    if not len(i):
        return []
    tree = cKDTree(X[i])
    near_ = tree.query_ball_point(X[i], reach)
    v = np.array([(w[i[k]] * area[i[k]]).sum() / max(area[i[k]].sum(), 1e-9) for k in near_])
    out, free = [], np.ones(len(i), bool)
    while free.any() and len(out) < count:
        k = int(np.argmax(np.where(free, v, -1)))
        out.append(dict(at_mm=np.round(X[i[k]], 0).tolist(), panel=str(panel[i[k]]), value=round(float(v[k]), 2)))
        free &= np.linalg.norm(X[i] - X[i[k]], axis=1) > apart
    return out


def judge(state, m, material):
    """state: what live prepared, m: the body it shaped, material: owner -> name. Lower is better, 1.0 per term means on target"""
    C, drawn, spec = state["C"], state["before"], state["spec"]
    X, q, face, fold, tags = fine(m)
    own = [str(o).split("~")[0].split(".")[0] for o in m["owner"]]
    kind = {o: material(o) for o in set(own)}
    N = net.normals(X, q)
    area, _ = areas(X, q)
    w, ok = waves(X, q, fold)
    of = np.zeros(len(X), int)
    for i in range(4):
        of[q[:, i]] = face
    panel = np.array(own)[of]
    seen = ok & np.array([kind[p] in SHOWN for p in panel])
    mean = lambda k: float((w[k] * area[k]).sum() / max(area[k].sum(), 1e-9))
    panels = {str(p): round(mean(seen & (panel == p)), 2) for p in sorted(set(panel[seen]))}
    hot = spots(X, w, area, seen, panel)
    lines = line_points(tags, X, C)
    lines = {n: v for n, v in lines.items() if n in drawn}
    wobble, where = {}, {}
    tree = cKDTree(X)
    pinned = np.zeros(len(X), bool)
    pinned[[v for v in m["pins"]]] = True
    for n, v in lines.items():
        w_, where[n] = crooked_line(X[v], N[v], drawn[n], lambda E: N[tree.query(E)[1]], pinned[v])
        wobble[n] = round(min(w_, 8.0), 2)  # a single hook must not drown the rest
    size = {n: measure(X[v])[-1] for n, v in lines.items()}
    off = off_photos(lines, X, N, drawn, state["cams"]) if state["cams"] else {}
    c = np.cross(X[q] - X[np.roll(q, 1, 1)], X[np.roll(q, -1, 1)] - X[q])
    middle = c.sum(1)
    long = np.linalg.norm(c, axis=2) * np.linalg.norm(middle, axis=1)[:, None] + 1e-9
    broken = np.unique(face[(((c * middle[:, None]).sum(2) / long < -0.3) & (np.linalg.norm(c, axis=2) > 2.0)).any(1)])
    broken = sorted({own[f] for f in broken})
    flat = sorted(r["line"] for r in m["edges_made"] if r.get("kind") not in (None, "shut line") and (r["turn_deg"] < 4 or r["kind"] == "none"))
    crooked = sorted(((v, n) for n, v in wobble.items()), reverse=True)
    paint = m.get("paint") or {}
    value = dict(waves=mean(seen), hot=float(np.mean([s["value"] for s in hot[:6]])) if hot else 0.0,
                 wobble=float(sum(wobble[n] * size[n] for n in wobble) / max(sum(size.values()), 1e-9)), crooked=float(np.mean([v for v, _ in crooked[:4]])) if crooked else 0.0,
                 off_px=float(np.percentile(list(off.values()), 90)) if off else None, light=paint.get("fit_error"))  # fmt: skip
    terms = {k: WEIGHT[k] * v / TARGET[k] for k, v in value.items() if v is not None}
    terms |= dict(flat=WEIGHT["flat"] * len(flat), broken=WEIGHT["broken"] * len(broken))
    base = sum(WEIGHT[k] for k, v in value.items() if v is not None)
    turns = {r["line"]: r["turn_deg"] for r in m["edges_made"] if "turn_deg" in r and r.get("kind") != "shut line"}
    heart = {str(p): np.round(X[(panel == p) & (X[:, 1] >= -1e-6)].mean(0), 0).tolist() for p in set(panel) if ((panel == p) & (X[:, 1] >= -1e-6)).any()}
    return dict(turns=turns, middle=heart, rows=m.get("rows", {}), score=round(100 * sum(terms.values()) / base, 2), value={k: None if v is None else round(v, 3) for k, v in value.items()}, target=TARGET, terms={k: round(v, 2) for k, v in terms.items()},
                spots=hot, panels=dict(sorted(panels.items(), key=lambda x: -x[1])), crooked=[dict(line=n, value=v, at_mm=np.round(where[n], 0).tolist(), out=np.round(N[tree.query(where[n])[1]], 2).tolist()) for v, n in crooked[:10] if v > 0],
                off_photo=dict(sorted(((n, round(v, 2)) for n, v in off.items()), key=lambda x: -x[1])[:12]), flat=flat, broken=broken,
                reached=bool(all(v is None or v <= TARGET[k] for k, v in value.items()) and not flat and not broken))  # fmt: skip
