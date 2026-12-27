"""The net as it is modelled, before any subdivision, with every gap open and every part apart.

flow.json: {"body": "body7"}, or with views of your own:
{"body": "body7", "views": [{"name": "tail lamp", "from": [40, 10], "at": [1900, 700, 800], "half_mm": 350}]}

The pictures show the cage itself: gaps at their real width, holding loops, flanges, poles, squares that lean, and points at a gap that have none across from them."""

from collections import defaultdict
from fnmatch import fnmatchcase

import cv2 as cv
import numpy as np
import shell_net as net
import weave
from quality import check, flag, read, result, write
import mesh_quality

TINT = {"paint": (226, 214, 200), "glass": (214, 190, 150), "privacy": (190, 160, 125), "gloss black": (120, 116, 112), "plastic": (150, 146, 142), "silver": (205, 208, 210), "satin": (175, 178, 182), "chrome": (235, 235, 235), "mesh": (135, 130, 126), "lamp": (190, 225, 235), "red": (120, 120, 225), "reflector": (120, 130, 220)}  # fmt: skip


def base(o):
    return str(o).split("~")[0].split(".")[0]


def split(P, Q, part):
    """Every part gets its own points along an open edge. Returns points, quads and which old point each came from"""
    root = np.arange(4 * len(Q))

    def top(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    seen = defaultdict(list)
    for f, q in enumerate(Q):
        for k in range(4):
            seen[tuple(sorted((int(q[k]), int(q[(k + 1) % 4]))))].append((f, k))
    for e, two in seen.items():
        if len(two) == 2 and e not in part:
            (f, i), (g, j) = two
            a, b = 4 * f + i, 4 * f + (i + 1) % 4
            c, d = 4 * g + j, 4 * g + (j + 1) % 4
            if Q[f][i] != Q[g][j]:
                c, d = d, c
            root[top(a)], root[top(b)] = top(c), top(d)
    tops = np.array([top(i) for i in range(4 * len(Q))])
    ids, new = np.unique(tops, return_inverse=True)
    old = np.asarray(Q).ravel()[ids]
    return P[old], new.reshape(-1, 4), old


def opened(P, Q, owner, part, wide, deep, way=None, hold=2.4, floor=True):
    """The cage with its gaps in it: lip on the edge of the gap, a holding loop on the skin, one on the wall, the flange, and the dark bottom.

    part: open edges as pairs of points, wide and deep in mm. Everything is built from squares, so it can be subdivided as it is"""
    wide_of = {tuple(sorted(map(int, e))): (float(w), float(d)) for e, w, d in zip(part, wide, deep)}
    N0 = net.normals(P, Q)
    if way is not None and len(way):
        long = np.linalg.norm(way, axis=1)
        N0 = np.where(long[:, None] > 0.4, way / (long[:, None] + 1e-9), N0)
    X, q, old = split(P, Q, wide_of)
    rim = {}
    count = defaultdict(int)
    for f in q:
        for k in range(4):
            count[tuple(sorted((int(f[k]), int(f[(k + 1) % 4]))))] += 1
    for f in q:
        for k in range(4):
            a, b = int(f[k]), int(f[(k + 1) % 4])
            e = tuple(sorted((int(old[a]), int(old[b]))))
            if count[tuple(sorted((a, b)))] == 1 and e in wide_of:
                rim[a, b] = wide_of[e]  # the part lies to the left, seen from outside
    face_n = net.normals(X, q)
    M, r, size, ends = defaultdict(lambda: np.zeros((3, 3))), defaultdict(lambda: np.zeros(3)), {}, defaultdict(int)
    into, most = defaultdict(lambda: np.zeros(3)), defaultdict(float)
    for (a, b), (w, d) in rim.items():
        t = X[b] - X[a]
        t /= np.linalg.norm(t) + 1e-9
        for v in (a, b):
            n = np.cross(face_n[v], t)
            n /= np.linalg.norm(n) + 1e-9
            M[v] += np.outer(n, n)
            r[v] += n * w / 2
            into[v] += n
            most[v] = max(most[v], w / 2)
            size[v] = min(size.get(v, (99, 99))[0], d), w
            ends[v] += 1
    lip, inner = X.copy(), {}
    for v in M:
        A = M[v] + 0.06 * np.eye(3)
        go = np.linalg.solve(A, r[v] + 0.06 * into[v] / (np.linalg.norm(into[v]) + 1e-9) * most[v])
        far = np.linalg.solve(A, into[v] * hold + 0.06 * into[v] / (np.linalg.norm(into[v]) + 1e-9) * hold)
        go *= min(1, 2.2 * most[v] / (np.linalg.norm(go) + 1e-9))
        far *= min(1, 2.2 * hold / (np.linalg.norm(far) + 1e-9))
        lip[v] = X[v] + go
        inner[v] = lip[v] + far
    pts, quads, kind, own = [*lip], [], [], []

    def at(p):
        pts.append(p)
        return len(pts) - 1

    loop = {v: at(inner[v]) for v in inner}
    for f, o in zip(q, owner):
        quads.append([loop.get(int(v), int(v)) for v in f]), kind.append(0), own.append(o)
    face_of = {(int(f[k]), int(f[(k + 1) % 4])): i for i, f in enumerate(q) for k in range(4)}
    down = {v: -N0[old[v]] for v in M}
    wall, foot, shut = {}, {}, {}
    for v in M:
        d = size[v][0]
        d = d if d < 98 else max(9 * size[v][1] / 2, 23 * size[v][1] / 2 - 14)
        n = into[v] / (np.linalg.norm(into[v]) + 1e-9)
        wall[v] = at(lip[v] + down[v] * min(hold, 0.4 * d))
        foot[v] = at(lip[v] + down[v] * d)
        shut[v] = at(lip[v] + down[v] * d + (-n * (size[v][1] / 2 + 0.5) if size[v][1] > 1.5 else n * 6.0))
    for a, b in rim:
        o = owner[face_of[a, b]]
        for x, y, k in (((a, b), (loop[a], loop[b]), 1), ((wall[a], wall[b]), (a, b), 2), ((foot[a], foot[b]), (wall[a], wall[b]), 2), ((shut[a], shut[b]), (foot[a], foot[b]), 3 if rim[a, b][0] > 1.5 else 2)):
            if k == 3 and not floor:
                continue
            quads.append([x[0], x[1], y[1], y[0]]), kind.append(k), own.append(o)
    return dict(points=np.array(pts), quads=np.array(quads), kind=np.array(kind), owner=np.array(own, object), rim=rim, old=old, skin=X, net=q, into={v: into[v] / (np.linalg.norm(into[v]) + 1e-9) for v in into})


def across(cage, reach=14.0, near=0.14, *, counts=None):
    """Which points on the edge of a gap have one across from them. Returns those that have none, and the share that has"""
    X, rim = cage["skin"], cage["rim"]
    nxt = {a: b for a, b in rim}
    ids = np.array(sorted({v for e in rim for v in e}))
    if counts is not None:
        counts.update(rim_vertices=len(ids), compared=0, unmatched=0)
    if not len(ids):
        return np.zeros((0, 3)), 1.0, ids
    A, B = np.array([X[a] for a, _ in rim]), np.array([X[b] for _, b in rim])
    ia, ib = np.array([a for a, _ in rim]), np.array([b for _, b in rim])
    long = np.linalg.norm(B - A, axis=1)
    link = np.arange(len(X))

    def top(i):
        while link[i] != i:
            link[i] = link[link[i]]
            i = link[i]
        return i

    for f in cage["net"]:
        for v in f[1:]:
            link[top(int(v))] = top(int(f[0]))
    of = np.array([top(i) for i in range(len(X))])
    lonely, seen = [], 0
    for v in ids:
        d = B - A
        t = np.clip(((X[v] - A) * d).sum(1) / (long**2 + 1e-9), 0, 1)
        g = np.linalg.norm(A + t[:, None] * d - X[v], axis=1)
        way = X[nxt[v]] - X[v] if v in nxt else np.zeros(3)
        opposite = (g < reach) & (ia != v) & (ib != v) & ((d @ way < 0) if way.any() else of[ia] != of[v])  # the other side of a gap runs the other way
        k = np.flatnonzero(opposite)
        if not len(k):
            continue
        seen += 1
        j = k[g[k].argmin()]
        step = max(2.0, near * long[j])
        if min(np.linalg.norm(X[ia[k]] - X[v], axis=1).min(), np.linalg.norm(X[ib[k]] - X[v], axis=1).min()) > step + 1:
            lonely.append(v)
    if counts is not None:
        counts.update(compared=seen, unmatched=len(lonely))
    return X[lonely].reshape(-1, 3), 1 - len(lonely) / max(seen, 1), np.array(lonely, int)


def parts_in(q, n):
    root = np.arange(n)

    def top(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for f in q:
        for v in f[1:]:
            root[top(int(v))] = top(int(f[0]))
    return np.array([top(int(f[0])) for f in q])


def camera(view, shape):
    az, el = np.radians(view["from"])
    back = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    right = np.cross([0, 0, 1.0], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    H, W = shape
    k = H / 2 / view["half_mm"]
    o = np.asarray(view["at"], float)
    return lambda X: np.stack([W / 2 + (X - o) @ right * k, H / 2 - (X - o) @ up * k, (X - o) @ back], -1), back


def draw(cage, look, view, shape=(1100, 1600), sharp=(), marks=True):
    X, Q, kind = cage["points"], cage["quads"], cage["kind"]
    to, back = camera(view, shape)
    x = to(X)
    H, W = shape
    depth, im = np.full(shape, -1e9), np.full((*shape, 3), 255, np.uint8)
    q = X[Q]
    N = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
    N /= np.linalg.norm(N, axis=1)[:, None] + 1e-9
    who = cage["part_of"]
    shade = {c: 0.93 + 0.07 * ((i * 5) % 3) for i, c in enumerate(np.unique(who))}
    sun = np.array([-0.25, 0.45, 0.85])
    ok = (x[Q][:, :, 0].max(1) > 0) & (x[Q][:, :, 0].min(1) < W) & (x[Q][:, :, 1].max(1) > 0) & (x[Q][:, :, 1].min(1) < H)
    bad = weave.squareness(X, Q) < 0.3
    for i in np.flatnonzero(ok):
        front = N[i] @ back > 0
        tone = next((TINT.get(m, (200, 200, 200)) for p, m in look if fnmatchcase(base(cage["owner"][i]), p)), TINT["paint"])
        c = np.array((25, 22, 20) if kind[i] == 3 else tone, float) * shade[who[i]] * (0.62 + 0.38 * abs(N[i] @ sun)) * (1 if front or kind[i] else 0.45)
        if kind[i] == 2:
            c = c * 0.45
        if marks and bad[i] and kind[i] == 0 and front:
            c = np.array((110, 110, 245.0))
        for t in ((0, 1, 2), (0, 2, 3)):
            a, b, d = x[Q[i][list(t)]]
            x0, x1 = max(int(np.floor(min(a[0], b[0], d[0]))), 0), min(int(np.ceil(max(a[0], b[0], d[0]))) + 1, W)
            y0, y1 = max(int(np.floor(min(a[1], b[1], d[1]))), 0), min(int(np.ceil(max(a[1], b[1], d[1]))) + 1, H)
            area = (b[0] - a[0]) * (d[1] - a[1]) - (b[1] - a[1]) * (d[0] - a[0])
            if x0 >= x1 or y0 >= y1 or abs(area) < 1e-9:
                continue
            gx, gy = np.arange(x0, x1) + 0.5, (np.arange(y0, y1) + 0.5)[:, None]
            u = ((gx - a[0]) * (d[1] - a[1]) - (gy - a[1]) * (d[0] - a[0])) / area
            v = ((b[0] - a[0]) * (gy - a[1]) - (b[1] - a[1]) * (gx - a[0])) / area
            z = a[2] + u * (b[2] - a[2]) + v * (d[2] - a[2])
            hit = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (z > depth[y0:y1, x0:x1])
            depth[y0:y1, x0:x1][hit] = z[hit]
            im[y0:y1, x0:x1][hit] = np.clip(c, 0, 255)
    k = H / 2 / view["half_mm"]
    slack = 2.5 + 2.5 / k

    def stroke(a, b, colour, thick):
        n = max(2, int(np.linalg.norm(b[:2] - a[:2]) / 3) + 1)
        t = np.linspace(0, 1, n)[:, None]
        p = a * (1 - t) + b * t
        i = np.clip(p[:, :2].astype(int), 0, [W - 1, H - 1])
        see = (p[:, 2] + slack > depth[i[:, 1], i[:, 0]]) & (p[:, 0] >= 0) & (p[:, 0] < W) & (p[:, 1] >= 0) & (p[:, 1] < H)
        # Draw each visible run once. Preserve breaks at occlusions.
        for start, end in np.flatnonzero(np.diff(np.r_[False, see, False])).reshape(-1, 2):
            if end - start > 1:
                a, b = np.rint(p[[start, end - 1], :2] * 16).astype(np.int32)
                cv.line(im, tuple(a), tuple(b), colour, thick, cv.LINE_AA, 4)

    seen = {}
    for i in np.flatnonzero(ok):
        for j in range(4):
            e = tuple(sorted((int(Q[i][j]), int(Q[i][(j + 1) % 4]))))
            seen[e] = min(seen.get(e, 9), kind[i])
    rim = {tuple(sorted(e)) for e in cage["rim"]}
    fold = {tuple(sorted(map(int, e))) for e in sharp}
    for e, low in seen.items():
        if e in rim:
            continue
        both = [cage["back"].get(v) for v in e]
        if None not in both and tuple(sorted(both)) in fold:
            stroke(x[e[0]], x[e[1]], (200, 90, 0), 2)
        elif low == 0 or (low == 1 and k > 1.2):
            stroke(x[e[0]], x[e[1]], (70, 64, 60), 1)
    for a, b in cage["rim"]:
        stroke(x[a], x[b], (10, 10, 10), 2)
    if marks:
        for P, colour, big in ((cage["poles"], (0, 150, 0), 4), (cage["lonely"], (0, 0, 235), 4)):
            for p in to(np.asarray(P).reshape(-1, 3)):
                i = p[:2].astype(int)
                if 0 <= i[0] < W and 0 <= i[1] < H and p[2] + slack > depth[i[1], i[0]]:
                    cv.circle(im, tuple(int(v) for v in np.round(p[:2] * 16)), big * 16, colour, -1, cv.LINE_AA, 4)
    return im


def ready(plan, hold=2.4):
    """From a finished live body: the open cage of both halves with what there is to see in it"""
    P, Q = np.asarray(plan["control"], float), np.asarray(plan["quads"], int)
    cage = opened(P, Q, plan["owner"], plan["part"], plan["part_mm"], plan["part_deep"], plan["joint_way"] if "joint_way" in plan else None, hold)
    who = parts_in(cage["net"], len(cage["skin"]))
    face = {(int(f[k]), int(f[(k + 1) % 4])): i for i, f in enumerate(cage["net"]) for k in range(4)}
    extra = [who[face[e]] for e in cage["rim"] for _ in range(4)][: len(cage["quads"]) - len(who)]
    cage["part_of"] = np.r_[who, extra].astype(int)
    n = len(cage["skin"])
    cage["back"] = {i: int(cage["old"][i]) for i in range(n)}  # the holding loop stands for the point it was made from
    first = {}
    for f, g in zip(cage["net"], cage["quads"]):
        for v, w in zip(f, g):
            first[int(w)] = int(cage["old"][v])
    cage["back"] |= first
    touch, edge = defaultdict(int), {v for e in cage["rim"] for v in e}
    count = defaultdict(int)
    for f in cage["net"]:
        for k in range(4):
            touch[int(f[k])] += 1
            count[tuple(sorted((int(f[k]), int(f[(k + 1) % 4]))))] += 1
    border = {v for e, c in count.items() if c == 1 for v in e}
    cage["poles"] = np.array([cage["points"][v] for v, c in touch.items() if v not in border and c != 4]).reshape(-1, 3)
    cage["pair_counts"] = {}
    cage["lonely"], cage["facing"], _ = across(cage, counts=cage["pair_counts"])
    cage["edge"] = edge
    return cage


def usual(P):
    lo, hi = P.min(0), P.max(0)
    mid, h = (lo + hi) / 2, (hi - lo) / 2
    return [dict(name="side", **{"from": [90, 4]}, at=[mid[0], hi[1], mid[2]], half_mm=h[0] / 1.42), dict(name="front corner", **{"from": [148, 16]}, at=[lo[0] + 700, hi[1] * 0.35, mid[2] - 60], half_mm=h[2] * 1.3), dict(name="rear corner", **{"from": [32, 16]}, at=[hi[0] - 700, hi[1] * 0.35, mid[2] - 40], half_mm=h[2] * 1.3), dict(name="front", **{"from": [180, 5]}, at=[lo[0], 0, mid[2]], half_mm=h[2] * 1.1), dict(name="rear", **{"from": [0, 5]}, at=[hi[0], 0, mid[2]], half_mm=h[2] * 1.1), dict(name="top", **{"from": [90, 88]}, at=[mid[0], 0, hi[2]], half_mm=h[0] / 1.42)]  # fmt: skip


def run(src, dst):
    spec = read(src)
    check(not set(spec) - {"body", "views", "hold_mm", "marks", "metrics_only"} and spec.get("body"), "flow.json holds body, and optionally views, hold_mm, metrics_only and marks")
    body = (src.parent / spec["body"]).resolve(strict=True)
    with np.load(body / "plan.npz") as z:
        plan = {k: z[k] for k in z.files}
    look = read(body / "look.json") if (body / "look.json").exists() else []
    cage = ready(plan, float(spec.get("hold_mm", 2.4)))
    views, files = ([] if spec.get("metrics_only") else spec.get("views") or usual(cage["points"])), []
    for i, v in enumerate(views):
        check(len(v.get("from", ())) == 2 and len(v.get("at", ())) == 3 and v.get("half_mm", 0) > 10, "a view holds from [turn, height] in degrees, at [x, y, z] and half_mm")
        files.append(f"flow-{i + 1}.png")
        cv.imwrite(str(dst / files[-1]), draw(cage, look, v, sharp=plan["sharp"], marks=spec.get("marks", True)))
    s = weave.squareness(cage["skin"], cage["net"])
    half = cage["skin"][cage["net"]].mean(1)[:, 1] > 0
    topology = mesh_quality.from_plan(plan)
    issues = list(topology["issues"])
    if cage["facing"] < 0.75:
        flag(issues, "GAP_POINTS_APART", "net", f"Only {cage['facing']:.0%} of the points along the gaps have one across from them. Give both panels the same rows there where it costs their own net nothing.", "REVIEW")
    np.savez(dst / "cage.npz", **{k: np.asarray(cage[k]) for k in ("points", "quads", "kind", "part_of")}, owner=np.array([str(o) for o in cage["owner"]]))
    report = dict(status="REVIEW" if issues else "PASS", scope="The cage before subdivision, with its gaps open", parts=int(len(np.unique(cage["part_of"]))), squares_per_half=int(half.sum()), squareness=dict(mean=round(float(s.mean()), 3), low5=round(float(np.percentile(s, 5)), 3)), poles_per_half=int((cage["poles"][:, 1] > 0).sum()), facing=round(cage["facing"], 3), pictures=[dict(file=f, view=v.get("name")) for f, v in zip(files, views)], issues=issues, brief=dict(look_at=files))
    report.update(topology=topology, status=result(issues), pair_counts=cage["pair_counts"])
    if not cage["pair_counts"]["compared"]:
        report["facing"] = None
    report["brief"].update(topology=mesh_quality.compact(topology),
                           first=[f"{r['where']}: {r['action']}" for r in issues[:3]])
    write(dst / "report.json", report)
    return report
