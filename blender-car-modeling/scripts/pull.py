"""Lines go where the photos saw them. Every joint is followed in every photo as a dark thread, and all photos together say how far the drawn line has to move:
across on the metal, and in depth where they look from different sides. The cameras may give way a little too. Corners go with the lines that meet there, so
nothing tears. A thread that only one photo believes in loses its voice."""

from fnmatch import fnmatchcase
from pathlib import Path

import brink
import cage
import cv2 as cv
import numpy as np
import witness
from quality import check, flag, read, result, write
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter
from scipy.sparse import coo_matrix, vstack
from scipy.sparse.linalg import lsqr
from scipy.spatial import cKDTree
from tracer import shoot, unpack

KNOT = 45.0  # mm between the places where a line may bend while it moves
SURE = dict(line=1.6, pixel=0.7)  # mm of doubt in every reading, and photo pixels


def threads(eye, P, sides, reach, kind="dark"):
    """Where the photo sees the line, for every place of the drawn one: mm across, and how much it is a line. dark: a joint. step: two tones that meet"""
    u = np.arange(-reach - 18, reach + 18 + witness.STEP / 2, witness.STEP)
    I, mm, ok = witness.strip(eye, P, sides, u)
    n = len(P)
    at, much = np.full(n, np.nan), np.zeros(n)
    runs = np.flatnonzero(np.diff(np.r_[False, ok, False].astype(int)))
    for a, b in zip(runs[::2], runs[1::2]):
        if b - a < 40 / witness.ALONG:
            continue
        m = float(np.median(mm[a:b]))
        J = cv.GaussianBlur(I[a:b], (0, 0), sigmaX=1e-3 + 0.35 * m / witness.STEP, sigmaY=10 / witness.ALONG)
        inside = np.abs(u) <= reach
        k = np.arange(b - a)
        best = None
        for sign in (1,) if kind == "dark" else (1, -1):
            R = witness.ridge(J, u, max(5.0, 2.1 * m)) if kind == "dark" else sign * step(J, max(4.0, 1.6 * m))
            way = witness.track(R[:, inside], u[inside], reach)
            i = np.flatnonzero(inside)[way]
            if best is None or np.median(R[k, i]) > np.median(best[0][k, best[1]]):
                best = R, i
        R, i = best
        lo, mid, hi = R[k, np.maximum(i - 1, 0)], R[k, i], R[k, np.minimum(i + 1, len(u) - 1)]  # between the steps: the top of a parabola
        d = np.clip((lo - hi) / (2 * (lo - 2 * mid + hi) - 1e-9), -0.5, 0.5)
        at[a:b], much[a:b] = u[i] + d * witness.STEP, mid
        edge = (np.abs(u[i]) > reach - 1) | (I[a:b].max(1) < 0.012)  # at the end of the search, or in the dark
        much[a:b][edge] = 0
    return at, much


def step(J, a):
    """How far the light jumps across, as a part of itself"""
    j = max(1, int(round(a / 2 / witness.STEP)))
    L, R = np.roll(J, j, 1), np.roll(J, -j, 1)
    r = (R - L) / (R + L + 0.04)
    r[:, : j + 1] = r[:, -j - 1 :] = 0
    return r


def gather(eyes, lines, kinds, C, N, reach, frames=None):
    """All readings: line, place, photo, and what one mm across or in depth does in that photo, in pixels square to the line"""
    tree = cKDTree(C)
    out = []
    for name, P in lines.items():
        kind = kinds.get(name)
        if not kind:
            continue
        _, S = witness.frame(P, C, N, tree)  # always the right half, so both halves speak of the same line
        across, deep = axes(S)
        for side in (1, -1):
            if side < 0 and np.abs(P[:, 1]).max() < 1:
                continue
            turn = np.array([1, side, 1])
            Q = P * turn
            S2 = [(n * turn, b * turn, f) for n, b, f in S]
            for v, e in enumerate(eyes):
                at, much = threads(e, Q, S2, reach, kind)
                k = np.flatnonzero((much > (0.10 if kind == "dark" else 0.05)) & np.isfinite(at))
                if len(k) < 10:
                    continue
                p = shoot(e.e.c, e.e.size, Q)
                t = np.gradient(p, axis=0)
                m = np.stack([-t[:, 1], t[:, 0]], 1) / (np.linalg.norm(t, axis=1)[:, None] + 1e-9)
                h = 2.0
                Jb, Jn = (np.einsum("ij,ij->i", (shoot(e.e.c, e.e.size, Q + h * w * turn) - shoot(e.e.c, e.e.size, Q - h * w * turn)) / (2 * h), m) for w in (across, deep))
                cam = []
                for j in range(7):
                    d = 1e-4 if j < 3 else 1e-3
                    c = np.array(e.e.c, float)
                    c[j] += d
                    cam.append(np.einsum("ij,ij->i", (shoot(c, e.e.size, Q) - p) / d, m))
                sigma = np.hypot(SURE["pixel"], SURE["line"] * np.abs(Jb)) * (1 if kind == "dark" else 1.8)
                trust = np.clip((much - (0.08 if kind == "dark" else 0.04)) / 0.25, 0, 1)
                out.append(dict(line=name, photo=v, side=side, k=k, px=(at * Jb)[k], Jb=Jb[k], Jn=Jn[k], cam=np.stack(cam, 1)[k], w=(trust / sigma)[k], much=much[k], at=at[k]))
    return out


def axes(S):
    across, deep = S[1][1] - S[0][1], S[0][0] + S[1][0]
    return (a / (np.linalg.norm(a, axis=1)[:, None] + 1e-12) for a in (across, deep))


def knots(P, knot=KNOT):
    k = max(2, int(np.ceil(witness.ALONG * (len(P) - 1) / knot)) + 1)
    return np.linspace(0, len(P) - 1, k)


def ends(name, i, lines):
    return i < 2.5 or i > len(lines[name]) - 3.5


def tied(places, lines, base):
    """What holds together in a corner. Lines that end there share one point. A line that runs on past it is only touched: the joint that ends on it may slide along it. Two that cross share the height. -> [(place, place, directions)]"""
    if len(places) < 2:
        return []
    last = [p for p in places if ends(*p, lines)]
    on = [p for p in places if p not in last]
    turn = lambda p: base[p[0]][int(round(p[1]))]
    out = [(last[0], p, np.eye(3)) for p in last[1:]]
    if last:
        return out + [(last[0], p, turn(p)[:2]) for p in on]
    for p in on[1:]:
        up = np.cross(turn(on[0])[2], turn(p)[2])
        size = np.linalg.norm(up)
        out.append((on[0], p, up[None] / size if size > 0.3 else np.eye(3)))
    return out


def carried(X, panel, lines, panels, most=4):
    """Which lines hold the sheet at a place, and how much: [(line, index, share)] for each"""
    out = []
    for x, p in zip(X, panel):
        side = 1 if x[1] >= 0 else -1
        near = []
        for n in panels.get(str(p), ()):
            Q = lines[n]
            d = np.linalg.norm(Q - x * [1, side, 1], axis=1)
            i = int(d.argmin())
            near.append((float(d[i]), n, i))
        near = sorted(near)[:most]
        w = np.array([1 / (d + 8) ** 2 for d, _, _ in near])
        out.append([(n, i, float(a), side) for (_, n, i), a in zip(near, w / w.sum())] if near else [])
    return out


def solve(obs, lines, corners, C, N, photos, cameras=True, across=12.0, deep=10.0, stiff=(4.0, 8.0), rounds=10, hold=(), fixed=(), knot=KNOT, rims=()):
    """One system for the whole drawing and all cameras. Lines are elastic, they hang together at their corners, readings that do not agree with the rest lose their voice"""
    tree = cKDTree(C)
    names = list(lines)
    at, n, base = {}, 0, {}
    for name in names:
        x = knots(lines[name], knot)
        P = lines[name]
        _, S = witness.frame(P, C, N, tree)
        b, d = axes(S)
        t = np.gradient(P, axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None] + 1e-12
        at[name] = (n, len(x), x)
        base[name] = np.stack([b, d, t], 1)  # place, axis, xyz
        n += 3 * len(x)
    cam0 = n
    n += 7 * photos if cameras else 0

    def spread(name, i):
        s, k, x = at[name]
        i = np.asarray(i, float)
        f = np.clip(np.searchsorted(x, i, "right") - 1, 0, k - 2)
        w = (i - x[f]) / (x[f + 1] - x[f])
        return s, k, f, w

    R, K, V, rhs, who, r0 = [], [], [], [], [], 0
    for o_i, o in enumerate(obs):
        if o["photo"] in hold:
            continue
        s, k, f, w = spread(o["line"], o["k"])
        r = r0 + np.arange(len(f))
        for part, J in ((0, o["Jb"]), (k, o["Jn"])):
            for g, z in ((f, 1 - w), (f + 1, w)):
                R.append(r), K.append(s + part + g), V.append(z * J * o["w"])
        if cameras:
            for j in range(7):
                R.append(r), K.append(np.full(len(r), cam0 + 7 * o["photo"] + j)), V.append(o["cam"][:, j] * o["w"])
        rhs.append(o["px"] * o["w"])
        who.append(np.full(len(r), o_i))
        r0 += len(f)
    for j, o in enumerate(rims):  # where the car ends in a photo: the sheet there goes with the lines that hold it
        if o["photo"] in hold:
            continue
        r = r0 + np.arange(len(o["off"]))
        for q, (way, carry, much) in enumerate(zip(o["way"], o["carry"], o["w"])):
            for name, i, share_, side in carry:
                s, k, f, w = spread(name, i)
                c = base[name][i] @ (way * [1, side, 1]) * share_ * much
                R.append(np.full(6, r[q])), K.append(np.array([s + a * k + g for a in range(3) for g in (f, f + 1)])), V.append(np.array([c[a] * z for a in range(3) for z in (1 - w, w)]))
        if cameras:
            for a in range(7):
                R.append(r), K.append(np.full(len(r), cam0 + 7 * o["photo"] + a)), V.append(o["cam"][:, a] * o["w"])
        rhs.append(o["off"] * o["w"])
        who.append(np.full(len(r), len(obs) + j))
        r0 += len(r)
    A = coo_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(K))), shape=(r0, n)).tocsr()
    y, who = np.concatenate(rhs), np.concatenate(who)
    pr, pc, pv, m = [], [], [], 0
    share = np.sqrt(knot / witness.ALONG)

    def put(c, v):
        nonlocal m
        pr.extend([m] * len(c)), pc.extend(c), pv.extend(v)
        m += 1

    for name in names:  # what a line wants by itself: to stay, and to move without waves
        s, k, x = at[name]
        for part, size in ((0, across), (k, deep), (2 * k, 15.0)):  # no photo can tell a line that slid along itself, but the corners on it do
            for i in range(k):
                put([s + part + i], [share / (0.05 if name in fixed else size)])
            for i in range(1, k - 1):
                put([s + part + i + d for d in (-1, 0, 1)], [w * share * stiff[part > 0] / 2.0 for w in (1.0, -2.0, 1.0)])
        mid = np.flatnonzero(np.abs(lines[name][:, 1]) < 0.5)  # the middle of the car stays in the middle
        for i in mid if len(mid) < 4 else x:
            _, _, f, w = spread(name, i)
            B = base[name][int(round(i))]
            put([s + a * k + g for a in range(3) for g in (f, f + 1)], [B[a, 1] * z * 20 for a in range(3) for z in (1 - w, w)])
    for _, places in corners.values():
        for (a, i), (b, j), ways in tied(places, lines, base):
            for way in ways:
                c, v = [], []
                for name, i_, sign in ((a, i, 1), (b, j, -1)):
                    s, k, f, w = spread(name, i_)
                    B = base[name][int(round(i_))]
                    c += [s + q * k + g for q in range(3) for g in (f, f + 1)]
                    v += [sign * 8 * (B[q] @ way) * z for q in range(3) for z in (1 - w, w)]
                put(c, v)
    if cameras:
        for v in range(photos):
            for j, s in enumerate([0.004] * 3 + [0.02, 0.02, 0.05] + [0.01]):
                put([cam0 + 7 * v + j], [4.0 / s])
    B = coo_matrix((pv, (pr, pc)), shape=(m, n)).tocsr()
    x, g = np.zeros(n), np.ones(len(y))
    for i in range(rounds):
        W = np.sqrt(g)
        x = lsqr(vstack([A.multiply(W[:, None]).tocsr(), B]).tocsr(), np.r_[y * W, np.zeros(m)], x0=x, iter_lim=2500, atol=1e-8, btol=1e-8)[0]
        e = A @ x - y
        c = max(4.0 * 0.6**i, 1.3)
        g = 1 / (1 + (e / c) ** 2)
        for j in np.unique(who):  # a whole thread that lies beside all the others is another edge, not a bad pixel
            q = who == j
            g[q] *= 1 / (1 + (np.median(np.abs(e[q])) / (2 * c)) ** 2)
    move, held, r = {}, {}, 0
    for name in names:
        s, k, xk = at[name]
        i = np.arange(len(lines[name]))
        d = x[s : s + 3 * k].reshape(3, k).T
        q = CubicSpline(xk, d, bc_type="natural")(i) if k > 3 else np.stack([np.interp(i, xk, c) for c in d.T], 1)  # no kink where two stretches meet
        way = np.einsum("ij,ijk->ik", q, base[name])
        near = min(13, len(way) - (len(way) + 1) % 2)  # the sheet shivers, and its directions with it. The way a line goes must not
        move[name] = dict(own=q, xyz=savgol_filter(way, near, 2, axis=0) if near >= 5 else way)
        held[name] = np.zeros(len(i))
    for o in obs:
        if o["photo"] not in hold:
            held[o["line"]][o["k"]] += g[r : r + len(o["k"])] * np.minimum(o["w"], 1)
            r += len(o["k"])
    return move, (x[cam0:].reshape(-1, 7) if cameras else np.zeros((photos, 7))), held


def settle(obs, lines, corners, C, N, photos, kinds, **how):
    """First the great move with stiff lines and cameras that give way, then what the joints still ask for with twice as many places to bend. A short joint or the round of a lamp needs that"""
    move, cam, held = solve(obs, lines, corners, C, N, photos, **how)
    rest = [{**o, "px": e * np.where(np.abs(o["Jb"]) > 1e-3, o["Jb"], 1e-3)} for o, e in zip(obs, left(obs, move, cam)) if kinds[o["line"]] == "dark"]
    more, _, _ = solve(rest, lines, corners, C, N, photos, **{**how, "cameras": False, "rims": ()}, across=4.0, deep=4.0, stiff=(12.0, 24.0), knot=KNOT / 2)
    return {n: dict(own=m["own"] + more[n]["own"], xyz=m["xyz"] + more[n]["xyz"]) for n, m in move.items()}, cam, held


def outside(rims, move, cam, photo=None):
    """How far the car still ends beside the model, mm"""
    out = []
    for o in rims:
        if photo in (None, o["photo"]):
            go = [sum(share * (move[n]["xyz"][i] @ (way * [1, side, 1])) for n, i, share, side in carry) if move else 0.0 for way, carry in zip(o["way"], o["carry"])]
            out.append(np.abs(o["off"] - go - o["cam"] @ cam[o["photo"]]))
    if not out:
        return None
    a = np.concatenate(out)
    return dict(mm=round(float(np.median(a)), 2), most_mm=round(float(np.percentile(a, 80)), 2), over_5mm=round(float((a > 5).mean()), 2))


def left(obs, move, cam):
    """What is still off in every reading, in mm across"""
    out = []
    for o in obs:
        d = move[o["line"]]["own"][o["k"]] if move else np.zeros((len(o["k"]), 3))
        out.append((o["px"] - o["Jb"] * d[:, 0] - o["Jn"] * d[:, 1] - o["cam"] @ cam[o["photo"]]) / np.where(np.abs(o["Jb"]) > 1e-3, o["Jb"], 1e-3))
    return out


def corners(lines, nodes, panels, reach=25.0):
    """The panels say which lines meet in which corner. On the finished metal the corner lies where these lines really come together. -> {corner: (place, [(line, index)])}"""
    with_ = {}

    def walk(x):
        if isinstance(x, str):
            if ":" in x and ">" in x:
                name, way = x.split(":", 1)
                for k in way.split(">"):
                    if name.strip() in lines:
                        with_.setdefault(k.strip(), []).append(name.strip())
        else:
            for y in x:
                walk(y)

    for sides in panels.values():
        walk(sides)
    out = {}
    for k, X in nodes.items():
        X = np.asarray(X, float)
        meet = [n for n in dict.fromkeys(with_.get(k, ())) if np.linalg.norm(lines[n] - X, axis=1).min() < reach]
        end = [min(np.linalg.norm(lines[n][0] - X), np.linalg.norm(lines[n][-1] - X)) < 20 for n in meet]
        w = np.array([0.0 if e and not all(end) else 1.0 for e in end])  # a line that runs through says where the corner is, one that ends there comes to it
        for _ in range(12 if meet else 0):
            X = np.average([lines[n][np.linalg.norm(lines[n] - X, axis=1).argmin()] for n in meet], 0, w)
        out[k] = X, [(n, float(np.linalg.norm(lines[n] - X, axis=1).argmin())) for n in meet]
    return out


def spaced(meet, lines, planned, near=40.0):
    """Finishing rounds corners and lets two that lie close together creep closer still. Run after run a short edge would vanish. They get the room of the plan back"""
    along = {}
    for k, (X, places) in meet.items():
        for n, i in places:
            along.setdefault(n, []).append((i, k))
    for n, row in along.items():
        P, row = lines[n], sorted((i, k) for i, k in row if not isinstance(planned.get(k), str))
        at = np.array([i for i, _ in row]) * witness.ALONG
        end = witness.ALONG * (len(P) - 1)
        want = np.array([np.linalg.norm(np.asarray(planned[a], float) - np.asarray(planned[b], float)) for (_, a), (_, b) in zip(row[:-1], row[1:])])
        tight = (want > 3) & (want < near) & (np.diff(at) < 0.8 * want)
        if not tight.any():
            continue
        new, loose = at.copy(), (at > 8) & (at < end - 8)
        for _ in range(200):
            for i in np.flatnonzero((want > 3) & (want < near)):
                lack = 0.95 * want[i] - (new[i + 1] - new[i])
                if lack > 0:
                    a, b = loose[i], loose[i + 1]
                    new[i] -= lack * a / max(1, a + b)
                    new[i + 1] += lack * b / max(1, a + b)
        new = np.clip(new, 0, end) / witness.ALONG
        for (i, k), j in zip(row, new):
            if abs(i - j) * witness.ALONG > 0.5:
                X = P[int(j)] + (P[min(int(j) + 1, len(P) - 1)] - P[int(j)]) * (j % 1)
                meet[k] = X, [(m, float(j) if m == n else i_) for m, i_ in meet[k][1]]
    return meet


def resect(obs, move, photo, rounds=8):
    """The best a camera can do with the lines as they are now. What is left is the fault of the lines"""
    o_ = [o for o in obs if o["photo"] == photo]
    A = np.concatenate([o["cam"] * o["w"][:, None] for o in o_])
    y = np.concatenate([(o["px"] - (o["Jb"] * move[o["line"]]["own"][o["k"], 0] + o["Jn"] * move[o["line"]]["own"][o["k"], 1] if move else 0)) * o["w"] for o in o_])
    P = np.diag(1.0 / np.array([0.004] * 3 + [0.02, 0.02, 0.05] + [0.01]))
    g, c = np.ones(len(y)), np.zeros(7)
    for i in range(rounds):
        W = np.sqrt(g)[:, None]
        c = np.linalg.lstsq(np.vstack([A * W, P]), np.r_[y * W[:, 0], np.zeros(7)], rcond=None)[0]
        g = 1 / (1 + ((A @ c - y) / max(4 * 0.6**i, 1.3)) ** 2)
    return c


SAME = {"gloss black": "black", "plastic": "black", "mesh": "black", "privacy": "glass", "satin": "black"}


def kinds_of(plan, seen):
    """dark: the photos show a joint there. step: two materials meet. Everything else goes with its neighbours, above all creases: light alone does not say where they are"""
    of = {}

    def walk(x, m):
        if isinstance(x, str):
            if ":" in x:
                of.setdefault(x.split(":")[0].strip(), set()).add(m)
        else:
            for y in x:
                walk(y, m)

    for p, sides in plan["panels"].items():
        m = next((m for k, m in plan.get("look", []) if fnmatchcase(p, k)), "paint")
        walk(sides, SAME.get(m, m))
    out = {}
    wide = plan.get("gaps") if isinstance(plan.get("gaps"), dict) else {}
    for r in seen:
        n = r["line"]
        if any(isinstance(g, dict) and "edge" in g and fnmatchcase(n, k) for k, g in wide.items()):
            continue  # this line is one edge of its joint, the dark thread runs beside it by design
        # a line drawn askew leaves half of its joint, and a wide one looks unclear. Every photo that shows it says so all the same
        if r["planned_mm"] and (r["says"] == "joint" and (r["gap_mm"] or 0) < 12 or r["says"] == "unclear" and (r["share"] or 0) > 0.5 and (r["photos"] or 0) >= 3 and (r["seen_mm"] or 99) < 12):
            out[n] = "dark"
        elif len(of.get(n, ())) > 1:
            out[n] = "step"
    return out


def sunk(plan):
    """Lines round the floor of a pocket, that no panel outside the pocket shares"""
    pockets = plan.get("pockets") or {}
    inside = {p for k, r in pockets.items() for p in plan["panels"] if any(fnmatchcase(p, w) for w in [k, *(r.get("walls", []) if isinstance(r, dict) else [])])}
    of = {}
    for p, sides in plan["panels"].items():
        for text in (t for side in sides for t in cage.strings(side)):
            if ":" in text:
                of.setdefault(text.split(":")[0].strip(), set()).add(p)
    floors = {p for k in pockets for p in plan["panels"] if fnmatchcase(p, k)}
    return {n for n, ps in of.items() if ps <= inside and ps & floors}


def agree(obs, move, cam, name):
    """What the photos still say against each other about one line, in mm"""
    e = [(np.abs(x), o["w"]) for x, o in zip(left(obs, move, cam), obs) if o["line"] == name]
    return round(witness.middle(np.concatenate([a for a, _ in e]), np.concatenate([w for _, w in e]) + 1e-9), 1) if e else None


def crowded(before, after, spots, near=16.0, least=0.66, shared=None):
    """Pairs of lines that ran beside each other and now come together: both fell for the same edge. -> [(line, other line)]"""
    names = list(before)
    keep = {n: cKDTree(spots).query(before[n])[0] > 2 for n in names}
    A, B = ({n: P[n][keep[n]] for n in names} for P in (before, after))
    out = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if len(A[a]) and len(A[b]) and (A[a].min(0) - near < A[b].max(0)).all() and (A[b].min(0) - near < A[a].max(0)).all():
                was, now = cKDTree(A[b]).query(A[a])[0], cKDTree(B[b]).query(B[a])[0]
                k = (was > 3) & (was < near)
                for X in (shared or {}).get(frozenset((a, b)), ()):  # beside the corner they share they run apart from each other anyway, and a corner may slide
                    k &= np.linalg.norm(A[a] - X, axis=1) > 2.5 * near
                if ((now[k] < least * was[k]) | ((now[k] < 6) & (now[k] < was[k] - 0.8))).sum() > 1:
                    out.append((a, b))
    return out


def room(plan, drawn, near=15.0):
    """Corners the plan sets close beside a line they do not lie on, the end of a step for example: (corner, line, mm). Finishing rounds such a place, and run after run the panel between them would close"""
    of = {}
    for sides in plan["panels"].values():
        text = [t for side in sides for t in cage.strings(side)]
        names = {t.split(":")[0].strip() for t in text if ":" in t} & set(drawn)
        for k in {k.strip() for t in text for k in t.split(":")[-1].split(">")}:
            of.setdefault(k, set()).update(names)
    out = []
    for k, names in of.items():
        X = plan["nodes"].get(k)
        if X is None or isinstance(X, str):
            continue
        for n in names:
            d = float(np.linalg.norm(np.asarray(drawn[n], float) - np.asarray(X, float), axis=1).min())
            if 3 < d < near:
                out.append((k, n, d))
    return out


def placed(body, lines, move, meet, apart=()):
    """Every line and every corner at its new place. A line that ends in a corner ends exactly there"""
    body = {n: shift(P, lines, move, n) for n, P in body.items()}
    there = {}
    for k, (X, places) in meet.items():
        last, on = ([p for p in places if ends(*p, lines) == e] for e in (True, False))
        there[k] = Y = shift(X, lines, move, (last or on or [(None,)])[0][0])[0]
        for n, i in on if last else []:  # it lies on the line that runs on
            P = lines[n] + move[n]["xyz"]
            Q = P[max(int(i) - 12, 0) : int(i) + 13]
            a, b = Q[:-1], np.diff(Q, axis=0)
            t = np.clip(np.einsum("ij,ij->i", Y - a, b) / (np.einsum("ij,ij->i", b, b) + 1e-12), 0, 1)
            foot = a + t[:, None] * b
            there[k] = Y = foot[np.linalg.norm(foot - Y, axis=1).argmin()]
    for k, (X, _) in meet.items():
        if abs(X[1]) < 2:  # the middle of the car
            there[k][1] = 0.0
    for k, n, want in apart:
        if k in there and n in body and n not in {m for m, _ in meet[k][1]}:
            Q = body[n]
            way = there[k] - Q[np.linalg.norm(Q - there[k], axis=1).argmin()]
            have = float(np.linalg.norm(way))
            if 0.5 < have < 0.8 * want:
                there[k] = there[k] + way / have * (0.95 * want - have)
    for n, P in body.items():
        near = [(k, X) for k, (X, places) in meet.items() if any(m == n for m, _ in places)]
        old = lines[n][[0, -1]]
        for end, was in ((0, old[0]), (-1, old[1])):
            k, X = min(near, key=lambda c: np.linalg.norm(c[1] - was), default=(None, None))
            if k is None or np.linalg.norm(X - was) > 25:
                continue
            Q = P if end == 0 else P[::-1]
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
            w = np.clip(1 - s / min(80.0, 0.5 * s[-1]), 0, 1)[:, None]
            Q = Q + (there[k] - Q[0]) * (w * w * (3 - 2 * w))
            body[n] = P = Q if end == 0 else Q[::-1]
    return body, there


def off(obs, move, cam, kinds, kind="dark", photo=None):
    e = left(obs, move, cam)
    a = [np.abs(x) for x, o in zip(e, obs) if kinds[o["line"]] == kind and np.mean(o["much"]) > (0.25 if kind == "dark" else 0.12) and photo in (None, o["photo"])]
    if not a:
        return None
    a = np.concatenate(a)
    return dict(mm=round(float(np.median(a)), 2), most_mm=round(float(np.percentile(a, 80)), 2), over_5mm=round(float((a > 5).mean()), 2))


def shift(P, lines, move, name=None, fade=60.0):
    """What happens to any point: it goes with its own line, or fades out with the nearest one"""
    P = np.atleast_2d(np.asarray(P, float))
    if name in lines:  # between two places of the line, not at the nearest one: a line must not get steps from its own ruler
        Q, D = lines[name], move[name]["xyz"]
        i = cKDTree(Q).query(P)[1]
        a, b = np.maximum(i - 1, 0), np.minimum(i + 1, len(Q) - 1)
        way = Q[b] - Q[a]
        i = np.clip(i + (b - a) * np.einsum("ij,ij->i", P - Q[i], way) / (np.einsum("ij,ij->i", way, way) + 1e-12), 0, len(Q) - 1)
        out = np.stack([np.interp(i, np.arange(len(Q)), c) for c in D.T], 1)
        out[np.abs(P[:, 1]) < 0.5, 1] = 0
        return P + out
    names = list(lines)
    Q, D = np.concatenate([lines[n] for n in names]), np.concatenate([move[n]["xyz"] for n in names])
    d, i = cKDTree(Q).query(P)
    out = D[i] * np.exp(-((np.maximum(d - 3, 0) / fade) ** 2))[:, None]
    out[np.abs(P[:, 1]) < 0.5, 1] = 0
    return P + out


def ends_of(eyes, said, lines, plan, X):
    """What the outlines in the photos say about the sheet between the lines"""
    twins = {}
    for e in eyes:
        f = said["asked"].get("model", {}).get(e.name)
        if f and Path(f).exists():
            twins[e.name] = witness.light(cv.imread(f))
    holds = {p: sorted({t.split(":")[0].strip() for side in sides for t in cage.strings(side) if ":" in t} & set(lines)) for p, sides in plan["panels"].items()}
    return brink.readings(eyes, twins, X[:, 2].min() + witness.LOW * np.ptp(X[:, 2]), lines, holds)


def run(src, dst):
    from adjust import rebased

    spec = read(src)
    check({"plan", "witness"} <= set(spec) <= {"plan", "witness", "stay", "kinds", "cameras_stay", "reach_mm", "unseen", "outline"}, "pull.json holds plan and witness, and if needed stay, kinds, cameras_stay, reach_mm, unseen, outline")
    base = src.parent
    said = read((base / spec["witness"]).resolve(strict=True) / "report.json")
    where = (base / spec["plan"]).resolve(strict=True)
    plan = read(where)
    folder = Path(said["asked"]["body"])
    whole = read(Path(said["asked"]["cameras"]))
    cams = whole.get("cameras", whole)
    X, q, owner, C, N = witness.metal(folder)
    names = list(said["asked"]["images"])
    eyes = [witness.Look(v, cams[v], cv.imread(said["asked"]["images"][v]), X, q, owner) for v in names]
    lines = witness.lines_of(folder)
    deep = sunk(plan) & set(lines)  # the floor of a pocket is drawn at the brim and laid deep afterwards. Taken from the body it would sink once more
    if deep:
        lines.update({n: np.asarray(P, float) for n, P in read(folder / "used.json").items() if n in deep})
    kinds = {**kinds_of(plan, said["lines"]), **spec.get("kinds", {})}
    kinds = {n: k for n, k in kinds.items() if k in ("dark", "step") and n in lines and n not in deep}
    check(any(k == "dark" for k in kinds.values()), "pull: the witness saw no joint at all, so nothing says where the lines belong")
    fixed = [n for n in lines if any(fnmatchcase(n, k) for k in spec.get("stay", []))]
    nodes = {k: v for k, v in read(folder / "nodes.json").items() if k in plan["nodes"]}
    meet = spaced(corners(lines, cage.places(nodes, lines), plan["panels"]), lines, plan["nodes"])
    none = np.zeros((len(eyes), 7))
    obs = gather(eyes, lines, kinds, C, N, float(spec.get("reach_mm", 16)))
    free = not spec.get("cameras_stay")
    rims = ends_of(eyes, said, lines, plan, X) if spec.get("outline", True) else []
    move, cam, held = settle(obs, lines, meet, C, N, len(eyes), kinds, cameras=free, fixed=fixed, rims=rims)
    doubt = {n: agree(obs, move, cam, n) for n in kinds}
    lost = [n for n, x in doubt.items() if x is None or x > (4.0 if kinds[n] == "dark" else 2.5)]  # the photos speak of different edges there
    if lost:
        kinds = {n: k for n, k in kinds.items() if n not in lost}
        obs = [o for o in obs if o["line"] in kinds]
        move, cam, held = settle(obs, lines, meet, C, N, len(eyes), kinds, cameras=free, fixed=fixed, rims=rims)
    # The readings are told from the lines as they lie on the finished body, so these are what moves. Edits are done with, they are in there already
    file = (where.parent / plan["lines"]).resolve(strict=True) if isinstance(plan["lines"], str) else None
    drawn = read(file) if file else plan["lines"]
    own = set(drawn["lines"] if isinstance(drawn.get("lines"), dict) else drawn) | {e.get("line") or e.get("name") for e in plan.get("edits", [])}
    body = {n: np.asarray(P, float) for n, P in read(folder / "lines.json").items() if n in own}
    body.update({n: lines[n] for n in deep & set(body)})
    if (folder / "used.json").exists():  # what no photo reads goes on from the drawing. Finishing rounds two lines that lie close together towards each other, and from body to body they would grow into one
        body.update({n: np.asarray(P, float) for n, P in read(folder / "used.json").items() if n in body and n not in kinds and n not in deep})
    source = drawn["lines"] if isinstance(drawn.get("lines"), dict) else drawn
    apart = room(plan, {n: np.asarray(P["points"] if isinstance(P, dict) else P, float) for n, P in source.items()})
    new, there = placed(body, lines, move, meet, apart)
    squeezed, spots = [], np.array([X for X, places in meet.values() if len(places) > 1] or [[1e9] * 3])
    shared = {}
    for X, places in meet.values():
        for i, (a, _) in enumerate(places):
            for b, _ in places[i + 1 :]:
                shared.setdefault(frozenset((a, b)), []).append(X)
    for _ in range(4):
        pairs = [(a, b) for a, b in crowded(body, new, spots, shared=shared) if a in kinds or b in kinds]
        if not pairs:
            break
        voice = lambda n: (kinds.get(n) == "dark", float(np.sum(held[n]))) if n in kinds else (True, 1e9)
        drop = {min(p, key=voice) for p in pairs}
        squeezed += sorted(drop)
        kinds = {n: k for n, k in kinds.items() if n not in drop}
        obs = [o for o in obs if o["line"] in kinds]
        move, cam, held = settle(obs, lines, meet, C, N, len(eyes), kinds, cameras=free, fixed=fixed, rims=rims)
        new, there = placed(body, lines, move, meet, apart)
    # the honest test: a photo that had no say. Its camera may find its best place both times
    count = [sum(np.sum(o["w"]) for o in obs if o["photo"] == j and kinds[o["line"]] == "dark") for j in range(len(eyes))]
    unseen = []
    for j in np.argsort(count)[::-1][: int(spec.get("unseen", 3))] if len(eyes) > 3 else []:
        alone, _, _ = settle(obs, lines, meet, C, N, len(eyes), kinds, cameras=free, hold=[j], fixed=fixed, rims=rims)
        a, b = none.copy(), none.copy()
        a[j], b[j] = resect(obs, None, j), resect(obs, alone, j)
        unseen.append(dict(photo=names[j], before=off(obs, None, a, kinds, photo=j), after=off(obs, alone, b, kinds, photo=j), outline=[outside(rims, None, a, j), outside(rims, alone, b, j)]))
    issues = []
    good = [u for u in unseen if u["before"] and u["after"]]
    if good and np.median([u["after"]["mm"] for u in good]) > 0.95 * np.median([u["before"]["mm"] for u in good]):
        flag(issues, "NOT_BETTER_UNSEEN", "all lines", "Photos that had no say do not fit better than before. The cameras or the depth of the metal are wrong, not the lines. Do not build this plan.", "FAIL")
    write(dst / "lines.json", {n: P.round(3).tolist() for n, P in new.items()})
    plan = rebased(plan, where.parent, dst)
    plan["lines"], plan["edits"] = "lines.json", []
    plan["nodes"] = {k: v if isinstance(v, str) else there[k].round(3).tolist() for k, v in nodes.items()}
    eyes_ = {**cams, **{v: unpack(np.asarray(e.e.c, float) + np.r_[cam[j], 0, 0], e.e.size) for j, (v, e) in enumerate(zip(names, eyes))}}
    whole = rebased(whole, Path(said["asked"]["cameras"]).parent, dst)
    write(dst / "cameras.json", {**whole, "cameras": eyes_} if "cameras" in whole else eyes_)
    if isinstance(plan.get("cameras"), str):
        plan["cameras"] = "cameras.json"
    reach = None
    if rims:
        found, reach = brink.agreed(rims, cam, names)
        write(dst / "rim.json", found)
        if isinstance(plan.get("surface"), dict):
            plan["surface"]["rim"] = "rim.json"
    write(dst / "live.json", plan)
    far = sorted(((float(np.linalg.norm(m["xyz"], axis=1).max()), n) for n, m in move.items()), reverse=True)
    before, after = off(obs, None, none, kinds), off(obs, move, cam, kinds)
    report = dict(status=result(issues), issues=issues, brief=dict(threads=len(obs), joints_before=before, joints_after=after, borders_before=off(obs, None, none, kinds, "step"), borders_after=off(obs, move, cam, kinds, "step"), outline_before=outside(rims, None, none), outline_after=outside(rims, move, cam), outline_agreed=reach, unseen=unseen, not_used={n: doubt[n] for n in lost}, fell_for_a_neighbour=squeezed, moved_most=[dict(line=n, mm=round(d, 1)) for d, n in far[:15]], next="live live.json, then witness again with cameras.json"),
                  lines={n: dict(kind=kinds.get(n), photos_disagree_mm=doubt.get(n), most_mm=round(float(np.linalg.norm(m["xyz"], axis=1).max()), 1), across_mm=m["own"][np.linspace(0, len(m["own"]) - 1, 6).astype(int), 0].round(1).tolist(), deep_mm=m["own"][np.linspace(0, len(m["own"]) - 1, 6).astype(int), 1].round(1).tolist()) for n, m in move.items()})  # fmt: skip
    write(dst / "report.json", report)
    return report
