"""Lines go where the photos saw them. Every joint is followed in every photo as a dark thread, and all photos together say how far the drawn line has to move:
across on the metal, and in depth where they look from different sides. The cameras may give way a little too. Corners go with the lines that meet there, so
nothing tears. A thread that only one photo believes in loses its voice."""

from fnmatch import fnmatchcase
from pathlib import Path

import brink
import cage
import cv2 as cv
import edit
import law
import numpy as np
import ridge
import witness
from quality import check, flag, read, result, write
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter
from scipy.sparse import coo_matrix, identity, vstack
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from tracer import shoot, unpack
from together import balanced

KNOT = 45.0  # mm between the places where a line may bend while it moves
STIFF = (0.5, 1.0)  # how much a line minds bending while it moves, across and in depth. Measured on photos that had no say: eight times as stiff a drawing let a border 7 mm off come 1 mm nearer
QUIET = 12.0  # so many times stiffer is a line that no photo reads
READ = 3  # photos that have to show a joint before nothing else may say where it lies
SURE = dict(line=1.6, pixel=0.7)  # mm of doubt in every reading, and photo pixels


def threads(eye, P, sides, reach, kind="dark", side=None, said=None, beside=0.0, wide=15.0):
    """Where the photo sees the line, for every place of the drawn one: mm across, and how much it is a line. dark: a joint. step: two tones that meet. side, said: see witness.opens, beside, wide: see witness.ask"""
    u = np.arange(-reach - 18, reach + 18 + witness.STEP / 2, witness.STEP)
    I, mm, ok = witness.strip(eye, P, sides, u + beside)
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
            R = witness.ridge(J, u, max(5.0, 2.1 * m)) if kind == "dark" else sign * witness.step(J, max(4.0, 1.6 * m))
            way = witness.track(R[:, inside], u[inside], reach)
            i = np.flatnonzero(inside)[way]
            if best is None or np.median(R[k, i]) > np.median(best[0][k, best[1]]):
                best = R, i
        R, i = best
        lo, mid, hi = R[k, np.maximum(i - 1, 0)], R[k, i], R[k, np.minimum(i + 1, len(u) - 1)]  # between the steps: the top of a parabola
        d = np.clip((lo - hi) / (2 * (lo - 2 * mid + hi) - 1e-9), -0.5, 0.5)
        at[a:b], much[a:b] = u[i] + d * witness.STEP, mid
        if kind == "dark":
            more, hollow = slot(I[a:b], at[a:b], u, m, side, said, wide)
            at[a:b] += more
            if hollow.any():  # no dark line there, but the edge of a sheet: how clear it is says the jump of the light beside the place
                T = np.abs(witness.step(J, max(4.0, 1.6 * m)))
                much[a:b][hollow] = np.where(np.abs(u - at[a:b, None]) <= 7, T, 0).max(1)[hollow]
        edge = (np.abs(at[a:b] if kind == "dark" else u[i]) > reach - 1) | (I[a:b].max(1) < 0.012)  # at the end of the search, or in the dark
        much[a:b][edge] = 0
    return at, much


def slot(I, at, u, mm, side=None, said=None, wide=15.0):
    """Where the darkest line is not the middle of the joint. Beside black glass the gap has only one bright side, and the dark leans over to the other. A slot between two sheets,
    each with its own tone, is fitted to every 60 mm. -> mm to add, and where the joint opens into a hollow"""
    n, v = max(4, int(witness.EVEN / witness.ALONG)), np.arange(1 - wide - 2 * mm, wide - 1 + 2 * mm + witness.STEP / 2, witness.STEP)
    v = v[(v + at.min() >= u[0]) & (v + at.max() <= u[-1])]
    F, where, mid = [], [], []
    for s in range(0, len(at) - n // 2, n):
        k = np.arange(s, min(s + n, len(at)))
        F.append(np.median([np.interp(at[j] + v, u, I[j]) for j in k], 0)), where.append(k.mean()), mid.append(float(np.median(at[k])))
    if not F or np.ptp(v) < 16:
        return np.zeros(len(at)), np.zeros(len(at), bool)
    more = [p["at"] if p["mm"] > 0.4 else 0.0 for p in witness.weigh(v, np.array(F), mm, width=np.arange(0, wide + 0.01, 0.5), place=np.arange(-4, 4.01, 0.5))]
    more = np.median([np.r_[more[:1], more[:-1]], more, np.r_[more[1:], more[-1:]]], 0)  # one leaf or one drop does not bend a line
    hollow = witness.opens(v, np.array(F), mid, side, said)
    more = np.where(hollow != 0, hollow, more)
    row = np.arange(len(at))
    return np.interp(row, where, more), np.interp(row, where, (hollow != 0) * 1.0) > 0.5


def told(e, v, name, side, Q, k, at, much, across, deep, trust, sure=1.0):
    """One reading: line, place, photo, and what one mm across or in depth does in that photo, in pixels square to the line"""
    turn = np.array([1, side, 1])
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
    sigma = np.hypot(SURE["pixel"], SURE["line"] * np.abs(Jb)) * sure
    return dict(line=name, photo=v, side=side, k=k, px=(at * Jb)[k], Jb=Jb[k], Jn=Jn[k], cam=np.stack(cam, 1)[k], w=(trust / sigma)[k], much=much[k], at=at[k], across=across[k], deep=deep[k])


def soft(eyes, names, lines, seen, C, N):
    """What the witness read about round creases, see witness.strayed: a shoulder, a haunch. Only the stretches on which three photos and more name the same place, and each of them with a low voice, for on a round edge the light wanders by some mm.
    Nothing else ever corrected such a line. The shoulder of a car lay 6 mm too low and the crease under its rear window 20 mm, and both stayed there in every round"""
    out, tree = [], cKDTree(C)
    for r in seen:
        P = lines.get(r["line"])
        if P is None or not any(x is not None for x in r.get("crease_mm") or []):
            continue
        across, deep = axes(witness.frame(P, C, N, tree)[1])
        n, per = len(P), witness.EVEN / witness.ALONG
        for q in r["rows"]:
            if not witness.heard(q) or q["photo"] not in names:
                continue
            side, at, much = 1 if q["side"] == "right" else -1, np.zeros(n), np.zeros(n)
            for i, x in q["jump_along"]:
                j = min(len(r["crease_mm"]) - 1, int(i / per))
                m = r["crease_mm"][j]
                if m is not None and abs(x * side - m) < max(3.0, 0.4 * abs(m)):
                    a = slice(i, min(n, i + int(per)))
                    at[a], much[a] = x * side, q["jump"]
            k = np.flatnonzero(much > 0)
            if len(k) >= 10:
                v = names.index(q["photo"])
                out.append(told(eyes[v], v, r["line"], side, P * [1, side, 1], k, at, much, across, deep, np.full(n, 0.5), 2.0))
    return out


def gather(eyes, lines, kinds, C, N, reach, frames=None, gaps=(), own=None, twins=None):
    """All readings of joints and hard edges, see told. gaps: rows of gaps.json, own: the panel of each face of C, for joints that lie beside their line,
    twins: photo -> the light in the picture of the model. What the same eye sees there is taken off, see witness.bias"""
    how = {r["line"]: r for r in gaps}
    tree = cKDTree(C)
    out = []
    for name, P in lines.items():
        kind = kinds.get(name)
        if kind not in ("dark", "step"):
            continue
        _, S = witness.frame(P, C, N, tree)  # always the right half, so both halves speak of the same line
        across, deep = axes(S)
        halves = [side for side in (1, -1) if side > 0 or np.abs(P[:, 1]).max() >= 1]
        seen, votes, g = {}, [], how.get(name, {})
        far = witness.aside(P, S, C, tree, own, g["edge"], float(g["asked_mm"])) if g.get("edge") and own is not None and kind == "dark" else 0.0
        reads = dict(beside=far, wide=witness.widest(g.get("asked_mm", g.get("mm"))))
        for side in halves:
            turn = np.array([1, side, 1])
            for v, e in enumerate(eyes):
                said = []
                seen[side, v] = threads(e, P * turn, [(n * turn, b * turn, f) for n, b, f in S], reach, kind, said=said, **reads), bool(said)
                votes += said
        votes = np.sum(votes or [[0, 0]], 0)
        lead = int(np.argmax(votes)) if votes.max() > 1.3 * votes.min() else None  # where a joint opens into a hollow the line is the same edge in every photo
        for side in halves:
            turn = np.array([1, side, 1])
            Q = P * turn
            S2 = [(n * turn, b * turn, f) for n, b, f in S]
            for v, e in enumerate(eyes):
                (at, much), hollow = seen[side, v]
                if hollow and lead is not None:
                    at, much = threads(e, Q, S2, reach, kind, lead, **reads)
                k = np.flatnonzero((much > (0.10 if kind == "dark" else 0.05)) & np.isfinite(at))
                if len(k) < 10:
                    continue
                if kind == "dark" and twins and e.name in twins:
                    keep, e.lin = e.lin, twins[e.name]
                    own_at, own_much = threads(e, Q, S2, reach, kind, lead if hollow else None, **reads)
                    e.lin = keep
                    j = k[(own_much[k] > 0.10) & np.isfinite(own_at[k])]
                    calm = lambda i: float(np.median(own_at[j[np.abs(j - i) <= 7]]))
                    at = at - witness.bias([(i, calm(i), 1.0) for i in j] + [(0, 99.0, 0.0)] * (len(k) - len(j)), np.arange(len(at)))
                trust = np.clip((much - (0.08 if kind == "dark" else 0.04)) / 0.25, 0, 1)
                out.append(told(e, v, name, side, Q, k, at, much, across, deep, trust, 1 if kind == "dark" else 1.8))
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


def neighbours(lines, base, every=5, near=40.0):
    """Places of two lines that lie close beside each other: [(line, index, other line, index, mm)]. The lip of a spoiler, a step in a bumper, the frame of a lamp are one small thing,
    and one small thing moves as a whole. Each line going where its own readings are would fold it"""
    names = [n for n in lines if n in base and len(lines[n]) > 1]
    at = {n: np.unique(np.r_[np.arange(0, len(lines[n]), every), len(lines[n]) - 1]) for n in names}
    P = np.concatenate([lines[n][at[n]] for n in names])
    who, i = np.concatenate([np.full(len(at[n]), k) for k, n in enumerate(names)]), np.concatenate([at[n] for n in names])
    out = []
    for a, n in enumerate(names):
        k = np.flatnonzero(who > a)
        if len(k):
            d, j = cKDTree(lines[n]).query(P[k], distance_upper_bound=near)
            out += [(names[who[m]], int(i[m]), n, int(y), float(x)) for m, x, y in zip(k, d, j) if np.isfinite(x)]
    return out


def carried(X, panel, lines, panels, most=4, read=()):
    """Which lines hold the sheet at a place, and how much: [(line, index, share)] for each, and how much of the sheet there hangs on lines that may still move.
    read: joints that enough photos show by themselves. Where they lie is known. An outline close to them speaks of the crown of the sheet, not of a line and not of the camera"""
    out, open_ = [], []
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
        free = np.array([n not in read for _, n, _ in near], bool)
        part = float(w[free].sum() / w.sum()) if near else 0.0
        open_.append(part)
        out.append([(n, i, float(a / w[free].sum()), side) for (_, n, i), a, f in zip(near, w, free) if f] if part > 0 else [])
    return out, np.array(open_)


def leverage(obs, name):
    """How differently the photos see one mm of depth, in mm across the line: 1 where they stand 45 degrees apart round the line, 0.1 for a level edge that all of them see from eye height"""
    rows = [(np.clip(o["Jn"] / np.where(np.abs(o["Jb"]) > 1e-3, o["Jb"], 1e-3), -3, 3), o["w"] * np.abs(o["Jb"])) for o in obs if o["line"] == name]
    if not rows:
        return 1.0
    r, w = (np.concatenate(x) for x in zip(*rows))
    w = w + 1e-12
    return float(np.sqrt((w * (r - (w * r).sum() / w.sum()) ** 2).sum() / w.sum()))


def bordered(M, b, n):
    """M x = b, where the first n unknowns hang together only with their neighbours and the rest, the cameras, with everything. Taken apart it is ten times as fast"""
    L = splu(M[:n, :n].tocsc(), permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True))
    if n == M.shape[0]:
        return L.solve(b)
    E = M[:n, n:].toarray()
    Z, y = L.solve(E), L.solve(b[:n])
    c = np.linalg.solve(M[n:, n:].toarray() - E.T @ Z, b[n:] - E.T @ y)
    return np.r_[y - Z @ c, c]


def solve(obs, lines, corners, C, N, photos, cameras=True, across=12.0, deep=10.0, stiff=STIFF, rounds=10, hold=(), fixed=(), knot=KNOT, rims=(), calm=None):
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
        r, weigh = r0 + np.arange(len(o["off"])), o["w"] * o.get("part", 1.0)
        for q, (way, carry, much) in enumerate(zip(o["way"], o["carry"], weigh)):
            for name, i, share_, side in carry:
                s, k, f, w = spread(name, i)
                c = base[name][i] @ (way * [1, side, 1]) * share_ * much
                R.append(np.full(6, r[q])), K.append(np.array([s + a * k + g for a in range(3) for g in (f, f + 1)])), V.append(np.array([c[a] * z for a in range(3) for z in (1 - w, w)]))
        if cameras:
            for a in range(7):
                R.append(r), K.append(np.full(len(r), cam0 + 7 * o["photo"] + a)), V.append(o["cam"][:, a] * weigh)
        rhs.append(o["off"] * weigh)
        who.append(np.full(len(r), len(obs) + j))
        r0 += len(r)
    if not rhs:  # No readings remain, e.g. the only joint was held out of the fine pass.
        still = {n: dict(own=np.zeros_like(P), xyz=np.zeros_like(P)) for n, P in lines.items()}
        return still, np.zeros((photos, 7)), {n: np.zeros(len(P)) for n, P in lines.items()}
    close = neighbours(lines, base)
    A = coo_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(K))), shape=(r0, n)).tocsr()
    y, who = np.concatenate(rhs), np.concatenate(who)
    pr, pc, pv, m = [], [], [], 0
    share = np.sqrt(knot / witness.ALONG)

    def put(c, v):
        nonlocal m
        pr.extend([m] * len(c)), pc.extend(c), pv.extend(v)
        m += 1

    told_ = {o["line"] for o in obs if o["photo"] not in hold}
    for name in names:  # what a line wants by itself: to stay, and to move without waves. A line no photo reads follows where it crosses one that is read, in a long calm move: a dent of a hand's breadth is no answer to a gap that lies too deep
        slow = (calm or {}).get(name, 1.0) if name in told_ else QUIET
        s, k, x = at[name]
        sure = deep * float(np.clip(leverage([o for o in obs if o["photo"] not in hold], name) / 0.5, 0.1, 1))  # where no photo can tell depth it stays as it was. Else 1 mm misread moves the upper edge of a tailgate 17 mm out, and nobody sees it from behind
        for part, size in ((0, across), (k, sure), (2 * k, 15.0)):  # no photo can tell a line that slid along itself, but the corners on it do
            for i in range(k):
                put([s + part + i], [share / (0.05 if name in fixed else size)])
            for i in range(1, k - 1):
                put([s + part + i + d for d in (-1, 0, 1)], [w * share * (slow if part < 2 * k else 1.0) * stiff[part > 0] / 2.0 for w in (1.0, -2.0, 1.0)])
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
    for a, i, b, j, d in close:
        for way in np.eye(3) / (0.3 + 0.05 * d):
            c, v = [], []
            for name, i_, sign in ((a, i, 1), (b, j, -1)):
                s, k, f, w = spread(name, i_)
                B = base[name][int(round(i_))]
                c += [s + q * k + g for q in range(3) for g in (f, f + 1)]
                v += [sign * 2.2 * (B[q] @ way) * z for q in range(3) for z in (1 - w, w)]
            put(c, v)
    if cameras:
        for v in range(photos):
            for j, s in enumerate([0.004] * 3 + [0.02, 0.02, 0.05] + [0.01]):
                put([cam0 + 7 * v + j], [4.0 / s])
    B = coo_matrix((pv, (pr, pc)), shape=(m, n)).tocsc()
    H = B.T @ B + 1e-9 * identity(n)
    x, g = np.zeros(n), np.ones(len(y))
    for i in range(rounds):
        W = np.sqrt(g)
        G = A.multiply(W[:, None]).tocsc()
        x = bordered((G.T @ G + H).tocsc(), G.T @ (y * W), cam0)  # solved outright. An iterative solver used up its rounds here and left lines 4 mm short of the answer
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
    more, _, _ = solve(rest, lines, corners, C, N, photos, **{**how, "cameras": False, "rims": ()}, across=4.0, deep=4.0, stiff=tuple(3 * k for k in STIFF), knot=KNOT / 2)
    return {n: dict(own=m["own"] + more[n]["own"], xyz=m["xyz"] + more[n]["xyz"]) for n, m in move.items()}, cam, held


def temper(obs, lines, corners, C, N, photos, kinds, move, cam, slack=0.25, hand=75.0, **how):
    """How stiff each line may go: as stiff as the photos let it. All lines as soft as the softest of them has to be, and every one follows what its readings are off by along the way, a mm or two up and down
    within a hand's breadth, because one photo is off by the same amount over 100 mm and more. The sheets take that up as waves. All as stiff as most of them could be, and a border 7 mm off comes 1 mm nearer.
    So each line gets the calmest move that lies as near to its readings as the soft one, within `slack` mm on the whole and twice that in every hand's breadth. -> line: how many times stiffer than STIFF"""
    rows = {}
    for i, o in enumerate(obs):
        rows.setdefault(o["line"], []).append(i)
    off = lambda rest, n: np.minimum(np.abs(np.concatenate([rest[i] for i in rows[n]])), 6.0)
    soft_, open_, out = left(obs, move, cam), set(rows), dict.fromkeys(rows, 1.0)
    for f in (8.0, 4.0, 2.0):
        if not open_:
            break
        m, c, _ = settle(obs, lines, corners, C, N, photos, kinds, **how, calm=dict.fromkeys(rows, f))
        rest = left(obs, m, c)
        for n in sorted(open_):
            w, k = (np.concatenate([obs[i][x] for i in rows[n]]) for x in ("w", "k"))
            at = (k * witness.ALONG // hand).astype(int)
            all_, more = np.bincount(at, w), off(rest, n) - off(soft_, n)
            worse = np.bincount(at, w * more) / np.maximum(all_, 1e-9)
            if w @ more <= slack * w.sum() and not (worse[all_ > 0.2 * all_.max()] > 2 * slack).any():
                out[n] = f
                open_.discard(n)
    return out


def outside(rims, move, cam, photo=None):
    """How far the car still ends beside the model, mm"""
    out = []
    for o in rims:
        if photo in (None, o["photo"]):
            go = [sum(share * (move[n]["xyz"][i] @ (way * [1, side, 1])) for n, i, share, side in carry) if move else 0.0 for way, carry in zip(o["way"], o["carry"])]
            on = np.broadcast_to(np.asarray(o.get("w", 1.0), float), len(o["off"])) > 0
            out.append(np.abs(o["off"] - np.multiply(go, o.get("part", 1.0)) - o["cam"] @ cam[o["photo"]])[on])
    if not out or not len(np.concatenate(out)):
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
    """dark: the photos show a joint there. step: two materials meet, or the metal turns on a tight radius, so the light jumps at the edge itself, whatever it mirrors.
    crease: a round one, a shoulder or a haunch, but only where three photos name the same place, see soft. Everything else goes with its neighbours"""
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
        far = max([witness.widest(g["mm"]) - 3 for k, g in wide.items() if isinstance(g, dict) and "edge" in g and g.get("mm") and fnmatchcase(n, k)] or [12.0])
        # a line drawn askew leaves half of its joint, and a wide one looks unclear. Every photo that shows it says so all the same
        if witness.trace(r):
            continue
        if r["planned_mm"] and (r["says"] == "joint" and (r["gap_mm"] or 0) < far or r["says"] == "unclear" and (r["share"] or 0) > 0.5 and (r["photos"] or 0) >= 3 and (r["seen_mm"] or 99) < far):
            out[n] = "dark"
        elif len(of.get(n, ())) > 1 or tight(plan, n) and (r.get("photos") or 0) >= READ:
            out[n] = "step"
        elif any(x is not None for x in r.get("crease_mm") or []):
            out[n] = "crease"
    return out


def tight(plan, name):
    """An edge pressed sharp: a ledge, a bevel, the frame of an opening. A step in the sheet has two edges and no single place"""
    f = next((f for k, f in reversed(list((plan.get("folds") or {}).items())) if fnmatchcase(name, k)), None)
    if not isinstance(f, dict) or f.get("step_mm") or not 0 < float(f.get("radius_mm") or 0) <= witness.TIGHT:
        return False
    turn = np.atleast_1d(f["turn_deg"] if f.get("turn_deg") is not None else 90.0).astype(float)
    return bool(np.abs(turn).max() >= 8)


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


def placed(body, lines, move, meet, apart=(), planned=None, most=8.0):
    """Every line and every corner at its new place. A line that ends in a corner ends exactly there. planned: the corners of the drawing. The metal rounds a corner, and where two gaps meet at the
    tip of a lamp the finished one lies 7 mm inside of the drawn one. Drawn there the next time it would creep in by as much again in every round. So a corner is owed what the metal took, like a line, see owed"""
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
    for k, (X, _) in meet.items():
        if not isinstance((planned or {}).get(k, ""), str):
            due = np.asarray(planned[k], float) - X
            there[k] = there[k] + due * min(1.0, most / max(float(np.linalg.norm(due)), 1e-9))
            there[k][1] = 0.0 if abs(X[1]) < 2 else there[k][1]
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


def field(P, U, X, near, reach):
    """How things move at places X when they move by U at P, and how much that says there: 1 at P, 0 from reach on"""
    d, i = cKDTree(P).query(X, k=min(16, len(P)), distance_upper_bound=reach)
    d, i = d.reshape(len(X), -1), i.reshape(len(X), -1)
    ok = np.isfinite(d)
    w = np.where(ok, np.exp(-((np.where(ok, d, 0) / near) ** 2)), 0)
    t = np.clip(1 - np.where(ok, d, reach).min(1) / reach, 0, 1)
    return (w[..., None] * np.vstack([U, np.zeros((1, 3))])[np.where(ok, i, len(U))]).sum(1) / (w.sum(1)[:, None] + 1e-12), np.sqrt(t * t * (3 - 2 * t))[:, None]


def together(new, drawn, read_, nodes=None, planned=None, still=()):
    """A line that no photo reads goes the whole way its neighbours go, from the drawing to where they are now, and so do the corners. The finished body may have laid a small part
    some mm beside its drawing: the read lines start from there and the unread ones from the drawing, and without this they would part by just that much. -> lines, corners"""
    nodes, planned = dict(nodes or {}), planned or {}
    long = {n: np.asarray(X, float) for n, X in drawn.items() if n in new and len(new[n]) > 1 and len(X) > 1}
    even = lambda X, s: np.stack([np.interp(s * edit.measure(X)[-1], edit.measure(X), c) for c in np.asarray(X, float).T], 1)
    dense = {n: np.linspace(0, 1, max(2, int(edit.measure(X)[-1] / 5))) for n, X in long.items()}
    P = {n: even(X, dense[n]) for n, X in long.items()}
    U = {n: even(new[n], dense[n]) - P[n] for n in long}
    say = [n for n in read_ if n in long]
    if not say:
        return new, nodes
    quiet = [n for n in long if n not in say and n not in still]

    def calm(n, u):
        s = dense[n] * edit.measure(long[n])[-1]
        k = np.exp(-(((s[:, None] - s[None]) / 15.0) ** 2))
        u = k @ u / k.sum(1, keepdims=True)
        u[np.abs(P[n][:, 1]) < 0.5, 1] = 0
        return u

    heard, moved = np.concatenate([P[n] for n in say]), np.concatenate([U[n] for n in say])
    for n in quiet:
        way, t = field(heard, moved, P[n], 25.0, 70.0)
        U[n] = calm(n, t * way + (1 - t) * U[n])
    for _ in range(4):  # what is unread moves with the unread beside it, too: both edges of a lip, both lines of a blade
        last = dict(U)
        for n in quiet:
            rest = [m for m in quiet if m != n and not m.startswith(("F_", "C_"))]
            if not rest:
                break
            way, t = field(np.concatenate([P[m] for m in rest]), np.concatenate([last[m] for m in rest]), P[n], 12.0, 35.0)
            U[n] = calm(n, last[n] + 0.5 * t * (way - last[n]))
    out = dict(new)
    for n in quiet:
        s = edit.measure(long[n])
        out[n] = long[n] + np.stack([np.interp(s / s[-1], dense[n], c) for c in U[n].T], 1)
    lead = [n for n in long if not n.startswith(("F_", "C_"))]
    where, go = np.concatenate([P[n] for n in lead]), np.concatenate([U[n] for n in lead])
    for k, X in nodes.items():
        if isinstance(X, str) or isinstance(planned.get(k, ""), str):
            continue
        X0 = np.asarray(planned[k], float)
        way, t = field(where, go, X0[None], 5.0, 40.0)
        nodes[k] = X0 + t[0] * way[0] + (1 - t[0]) * (np.asarray(X, float) - X0)
        if abs(X0[1]) < 0.5:
            nodes[k][1] = 0.0
    return out, nodes


def owed(drawn, laid, most=8.0):
    """How far the metal carried a line away from its drawing, mm at each point of the finished line, across it. It does so in every build by the same way: a gap gets its width, a sheet pulls
    a line to itself. Whoever draws the next line where the photo saw it will find it beside that place again, by just as much, and round after round nothing comes nearer.
    So the next drawing is the last drawing plus what the photos ask for, not the finished line plus that. No more than `most`: a line that is held for good must not be driven off without end"""
    drawn, laid = np.asarray(drawn, float), np.asarray(laid, float)
    s, t = edit.measure(laid), edit.measure(drawn)
    if len(laid) < 3 or s[-1] < 1 or t[-1] < 1:
        return np.zeros_like(laid)
    D = np.stack([np.interp(s / s[-1], t / t[-1], c) for c in drawn.T], 1) - laid
    along = np.gradient(laid, axis=0)
    along /= np.linalg.norm(along, axis=1)[:, None] + 1e-12
    D -= (D * along).sum(1)[:, None] * along
    k = np.exp(-(((s[:, None] - s[None]) / 40.0) ** 2))
    D = k @ D / k.sum(1, keepdims=True)
    far = np.linalg.norm(D, axis=1, keepdims=True)
    D *= np.minimum(1.0, most / np.maximum(far, 1e-9))
    D[np.abs(laid[:, 1]) < 0.5, 1] = 0
    return D


def sprung(truth, drawn, laid, share=0.8, most=6.0, out=None, known=1.0):
    """A press tool is made wrong on purpose, by as much as the sheet springs back. truth: where a line lies on the car, drawn: how it went into the last body, laid: where the metal then had it.
    -> the next drawing. It never lies more than `most` beside the truth, or a line the sheet cannot reach would be driven off round after round. Its ends stay, they belong to other lines, too.
    out: the way out of the metal at each point of laid, known: how well photos know the depth of this line, 0 to 1, see leverage. Where they do not, nobody knows the truth, and the metal that laid the line 5 mm farther out
    is as good a witness as the drawing. Pressed in against it the ledge of a tailgate tore the sheets on both sides"""
    truth, drawn, laid = (np.asarray(x, float) for x in (truth, drawn, laid))
    s = edit.measure(drawn)
    if len(laid) < 3 or s[-1] < 100:
        return drawn
    if np.linalg.norm(laid[0] - drawn[0]) + np.linalg.norm(laid[-1] - drawn[-1]) > np.linalg.norm(laid[0] - drawn[-1]) + np.linalg.norm(laid[-1] - drawn[0]):
        laid, out = laid[::-1], None if out is None else out[::-1]
    if np.linalg.norm(truth[0] - drawn[0]) + np.linalg.norm(truth[-1] - drawn[-1]) > np.linalg.norm(truth[0] - drawn[-1]) + np.linalg.norm(truth[-1] - drawn[0]):
        truth = truth[::-1]
    at = lambda X, V: np.stack([np.interp(s / s[-1], (t := edit.measure(X)) / t[-1], c) for c in V.T], 1)
    due = owed(truth, laid, most)
    if out is not None:
        due = due - (1 - known) * (due * out).sum(1)[:, None] * out
    far = at(laid, due)
    k = np.exp(-(((s[:, None] - s[None]) / 120.0) ** 2))  # it comes back as a whole. What wriggles is the last body, not the press
    far = k @ far / k.sum(1, keepdims=True)
    ends = np.array([0.0 if abs(drawn[e, 1]) > 0.5 else 1e3 for e in (0, -1)])  # over the middle of the car it goes on
    far *= np.clip(np.minimum(s + ends[0], s[-1] - s + ends[1]) / 40.0, 0, 1)[:, None]
    best = at(truth, truth)
    out = drawn + share * far - best
    out *= np.minimum(1.0, most / np.maximum(np.linalg.norm(out, axis=1), 1e-9))[:, None]
    out = best + out
    out[np.abs(drawn[:, 1]) < 0.5, 1] = 0
    out[[0, -1]] = np.where(np.abs(drawn[[0, -1], 1:2]) > 0.5, drawn[[0, -1]], out[[0, -1]])
    return out


def ruled(plan_path):
    """The lines as the rules of the plan lay them out, before any metal: a band gets one width, the lines of a tailgate go on one form. What a rule moved the metal did not take, and drawn against it line and rule push each other
    to and fro: the ledge of a tailgate went 4 mm into the car, and the sheets beside it tore"""
    import live

    try:
        return {n: np.asarray(X, float) for n, X in live.prepare(read(plan_path), Path(plan_path).parent)["C"].items()}
    except (ValueError, KeyError, FileNotFoundError):  # a study of a few lines, no body
        return {}


def unruled(metal, drawn, ruled_):
    """Where the metal has a line, less what the rules of the plan had moved it before any metal was there"""
    back, s, t = owed(drawn, ruled_), edit.measure(metal), edit.measure(ruled_)
    return metal + np.stack([np.interp(s / s[-1], t / t[-1], c) for c in back.T], 1)


def bends(P, U, reach=30.0):
    """How many degrees a line turns within 2 x reach mm, everywhere along it, before and after it moved by U. The ends have no say"""
    s = edit.measure(P)
    w = max(1, int(round(reach / max(s[-1] / max(1, len(P) - 1), 1e-9))))
    if len(P) < 2 * w + 1:
        return np.zeros(1), np.zeros(1)

    def turn(X):
        a, b = X[w:-w] - X[: -2 * w], X[2 * w :] - X[w:-w]
        return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(1)))

    return turn(P), turn(P + U)


def steady(new, source, nodes, planned, panels, sure=(), step=8.0, give=1.0, sway=1.0, doubt=0.8):
    """A line stays as calm as it was drawn. The finished metal bends every line a little where nets meet, and readings differ by a mm or two from place to place. Taken as they are, both
    would be drawn into the line, round after round, until it wriggles. So all lines move once more together, by the calmest movement that still says what was read:
    `sway` degrees per 30 mm are free, more only where the line itself turns, `give` mm is the doubt. What is asked for by less than about `doubt` mm is left alone. Along itself a line may slide, and lines that meet move their corner as one.
    -> lines, corners, what was calmed"""
    use = law.users(panels)
    P, U, T = {}, {}, {}
    for n, X in source.items():
        X, Y = np.asarray(X, float), np.asarray(new.get(n, ()), float)
        if len(X) < 2 or len(Y) < 2 or edit.measure(X)[-1] < 2 * step:
            continue
        m = max(5, int(round(edit.measure(X)[-1] / step)) + 1)
        P[n], Y = (np.stack([np.interp(np.linspace(0, edit.measure(Z)[-1], m), edit.measure(Z), c) for c in Z.T], 1) for Z in (X, Y))
        U[n] = Y - P[n]
        T[n] = np.gradient(P[n], axis=0)
        T[n] /= np.linalg.norm(T[n], axis=1)[:, None] + 1e-12
        if n not in sure:  # readings are good to a mm or so, in depth hardly that. What asks for less is noise, and a line that lay right would go for a walk with it
            across = U[n] - (U[n] * T[n]).sum(1)[:, None] * T[n]
            s = edit.measure(P[n])
            k = np.exp(-(((s[:, None] - s[None]) / 60.0) ** 2))
            far = np.sqrt(k @ (across**2).sum(1) / k.sum(1))[:, None]
            U[n] = U[n] - across / (1 + (far / doubt) ** 2)
    old = {k: np.asarray(X, float) for k, X in planned.items() if k in nodes and not isinstance(X, str) and not isinstance(nodes[k], str)}
    first, at = {}, 0
    for n in P:
        first[n], at = at, at + len(P[n])
    corner = {k: at + i for i, k in enumerate(sorted(old))}
    rows, cols, vals, y = [], [], [], []

    def ask(terms, want):
        """terms: (point, a weight for x, y, z) that together should be `want`"""
        for p, w in terms:
            for c in np.flatnonzero(w):
                rows.append(len(y)), cols.append(3 * p + c), vals.append(w[c])
        y.append(want)

    axes_ = np.eye(3)
    for n, X in P.items():
        s, i0, m = edit.measure(X), first[n], len(X)
        h = s[-1] / (m - 1)
        heard = np.sqrt(h / 45.0) / (0.25 if n in sure else give)
        k = np.linalg.norm(np.gradient(T[n], axis=0), axis=1) / h  # how much the line turns itself, rad per mm
        k = np.convolve(np.pad(k, 3, mode="edge"), np.ones(7) / 7, "valid")
        free = np.radians(sway) / 30.0 + 0.25 * k
        for i in range(m):
            for e in axes_:  # what was read across the line counts, what it seems to have slid along itself hardly
                w = heard * (e - 0.9 * (e @ T[n][i]) * T[n][i])
                ask([(i0 + i, w)], float(w @ U[n][i]))
            if 0 < i < m - 1:
                w = np.sqrt(h / 30.0) / (free[i] * h * h)
                for e in axes_:
                    ask([(i0 + i - 1, w * e), (i0 + i, -2 * w * e), (i0 + i + 1, w * e)], 0.0)
            if abs(X[i, 1]) < 0.5:
                ask([(i0 + i, 1e3 * axes_[1])], 0.0)
        for i, j in ((0, 1), (m - 1, m - 2)):  # over the middle of the car a line runs on into its own mirror image
            if abs(X[i, 1]) < 0.5 and abs(T[n][i][1]) > 0.95:
                for e in axes_[[0, 2]]:
                    ask([(i0 + j, e / (np.radians(0.3) * h)), (i0 + i, -e / (np.radians(0.3) * h))], 0.0)
    for k, i in corner.items():
        for e in axes_:
            ask([(i, e / 3.0)], float(e @ (np.asarray(nodes[k], float) - old[k])) / 3.0)
        if abs(old[k][1]) < 0.5:
            ask([(i, 1e3 * axes_[1])], 0.0)
        for n in use.get(k, ()):
            if n not in P:
                continue
            _, d, j = edit.near(P[n], old[k])
            if d > 15:
                continue
            a = int(min(j, len(P[n]) - 2))
            f, t = j - a, T[n][int(round(j))]
            ending = min(j, len(P[n]) - 1 - j) * step < 12
            for e in axes_:
                w = 20.0 * (e if ending else e - (e @ t) * t)
                ask([(first[n] + a, (1 - f) * w), (first[n] + a + 1, f * w), (i, -w)], 0.0)
    if not P:
        return new, nodes, []
    A = coo_matrix((vals, (rows, cols)), shape=(len(y), 3 * (at + len(corner)))).tocsc()
    N = (A.T @ A + 1e-9 * identity(A.shape[1])).tocsc()
    x = balanced(N).solve(A.T @ np.array(y)).reshape(-1, 3)
    out, calmed = dict(new), []
    for n, X in P.items():
        V, Z = x[first[n] : first[n] + len(X)], np.asarray(source[n], float)
        was, rough = bends(X, U[n])
        _, now = bends(X, V)
        s = edit.measure(Z)
        out[n] = Z + np.stack([np.interp(s, edit.measure(X), c) for c in V.T], 1)
        i = int(np.argmax(rough - was))
        if rough[i] - was[i] > 1.5:
            calmed.append(dict(line=n, drawn_deg=round(float(was[i]), 1), read_deg=round(float(rough[i]), 1), now_deg=round(float(now[i]), 1), gave_mm=round(float(np.linalg.norm(V - U[n] - ((V - U[n]) * T[n]).sum(1)[:, None] * T[n], axis=1).max()), 1)))
    return out, {k: old[k] + x[corner[k]] if k in corner else X for k, X in nodes.items()}, sorted(calmed, key=lambda c: c["drawn_deg"] - c["read_deg"])


def blind(seen, near, D, s, slack):
    """Would no photo notice if this line lay elsewhere? seen: its readings with what is still off in mm, near: which point of the line each reading belongs to, D: how far each point goes, s: the way along the line.
    It has to lie as near to the readings as before, as a whole and nowhere along its way worse, a hand's breadth at a time: a bump is short, and the whole line hardly feels it"""
    w = np.concatenate([o["w"] for o, _ in seen])
    was = np.concatenate([np.abs(e) for _, e in seen])
    now = np.concatenate([np.abs(e - across(o, D[near[o["k"]]])) for o, e in seen])
    order = lambda a, share: float(np.interp(share, np.cumsum(w[i := np.argsort(a)]) / max(w.sum(), 1e-9), a[i]))
    hand = (s[near[np.concatenate([o["k"] for o, _ in seen])]] // 75).astype(int)
    total = np.bincount(hand, w)
    worse = np.bincount(hand, w * (now - was)) / np.maximum(total, 1e-9)
    return order(now, 0.5) <= order(was, 0.5) + slack and not (worse[total > 0.2 * total.max()] > 2 * slack).any()


def nearer(seen, near, D, share=0.9):
    """Do the photos see the line come nearer when it moves by D?"""
    was, now = (sum(float(o["w"] @ np.minimum(np.abs(e - k * across(o, D[near[o["k"]]])), 6)) for o, e in seen) for k in (0, 1))
    return now < share * was


def across(o, G):
    """What a photo sees of moves in space, in mm across the line"""
    return ((G * o["across"]).sum(-1) * o["Jb"] + (G * o["deep"]).sum(-1) * o["Jn"]) / np.where(np.abs(o["Jb"]) > 1e-3, o["Jb"], 1e-3)


def wanders(X, end, least=0.8, tip=60.0):
    """Does the depth of a line over the middle of the car go up and down? Then it leaves the calm line through itself. Its last stretch belongs to the corner"""
    turn = np.array([1, -1, 1])
    half = X[::-1] if end == 0 else X  # from the middle outwards
    whole = np.vstack([half[1:][::-1] * turn, half])
    off = np.abs(law.calm(whole, 420.0)[0] - whole)[len(half) - 1 :, 0]
    s = edit.measure(half)
    inner = s < s[-1] - tip
    return bool(inner.any()) and float(off[inner].max()) > least


def plain(new, there, obs, move, cam, lines, skip=(), slack=0.35, most=25.0, corner=5.0):
    """A line that runs over the middle of the car is its own mirror image, and it is drawn with one sweep: how far it stands out and how high it lies are even curves of few numbers.
    A photo tells well how high such a line lies and badly how far out, so its depth goes up and down by a centimetre or two without any photo saying so, and the sheet beside it goes with it.
    The simplest such curve that the photos cannot tell from the line takes its place, and the corner at its end goes along. In the middle of the car it crosses the profile, which photos from the side have shown:
    there its depth is known, and it may not leave it. -> lines, corners, what was made plain"""
    readings, out, there, told = {}, dict(new), dict(there), []
    for o, e in zip(obs, left(obs, move, cam)):
        readings.setdefault(o["line"], []).append((o, e))
    for n, X in new.items():
        X, seen = np.asarray(X, float), readings.get(n, [])
        if n in skip or n.startswith(("F_", "C_")) or len(X) < 8 or len({o["photo"] for o, _ in seen}) < 2 or not (abs(X[0, 1]) < 0.5) ^ (abs(X[-1, 1]) < 0.5):
            continue
        s, end = edit.measure(X), -1 if abs(X[0, 1]) < 0.5 else 0
        mid = -1 - end
        restless = wanders(X, end)
        profile = [(c, e) for c, P in out.items() if c.startswith("C_") for e in (0, -1) if np.linalg.norm(np.asarray(P, float)[e] - X[mid]) < 1.0]
        step = np.diff(X, axis=0)
        wide = X[end, 1]
        if abs(wide) < 200 or (step[:, 1] * np.sign(step[:, 1].sum()) < 0.35 * np.linalg.norm(step, axis=1)).any():  # it turns away from its course, that is no one sweep
            continue
        near = cKDTree(X).query(lines[n] + move[n]["xyz"] if move else lines[n])[1]
        u = X[:, 1] / wide
        for powers in ((0, 2, 4), (0, 2, 4, 8)):
            B, k = np.stack([u**p for p in powers], 1), len(powers)
            A, b = [], []
            for o, e in seen:
                i, root = near[o["k"]], np.sqrt(o["w"])[:, None]
                ax, az = (across(o, np.tile(g, (len(i), 1)))[:, None] * root for g in ([1.0, 0, 0], [0, 0, 1.0]))
                A.append(np.hstack([ax * B[i], az * B[i]]))
                b.append(root[:, 0] * e + ax[:, 0] * X[i, 0] + az[:, 0] * X[i, 2])
            tie = 0.06 * np.sqrt(sum(o["w"].sum() for o, _ in seen) / len(X))  # what the photos leave open stays as near as it can. All readings are off by half a mm or more together, and seen from eye height that is 5 mm of depth
            rows, want = np.vstack([*A, tie * np.hstack([B, 0 * B]), tie * np.hstack([0 * B, B])]), np.concatenate([*b, tie * X[:, 0], tie * X[:, 2]])
            for pinned in (False, True):  # its corner belongs to other lines, too: it goes along a little, or not at all
                pin = np.kron(np.eye(2), B[end][None]) if pinned else np.zeros((0, 2 * k))
                at = X[end][[0, 2]] if pinned else np.zeros(0)
                if profile:
                    pin, at = np.vstack([pin, np.r_[B[mid], np.zeros(k)]]), np.r_[at, X[mid, 0]]
                hard = 1e3 * np.abs(want).max()
                R, w = np.vstack([rows, hard * pin]), np.concatenate([want, hard * at])
                say = np.ones(len(w))
                for _ in range(6):  # a reading that fell for another edge has little to say
                    c = np.linalg.lstsq(R * say[:, None], w * say, rcond=None)[0]
                    say = np.r_[1 / np.sqrt(np.sqrt(1 + ((rows @ c - want) / 1.0) ** 2)), np.ones(len(pin))]
                Y = np.c_[B @ c[:k], X[:, 1], B @ c[k:]]
                D = Y - X
                if np.linalg.norm(D[end]) <= corner:
                    break
            far = float(np.linalg.norm(D, axis=1).max())
            if far < 0.5:
                break
            if not restless and not nearer(seen, near, D):  # it is one calm sweep as it is. Another one, 5 mm off, is no better for that no photo minds
                continue
            if far > most or abs(np.median(D[:, 0])) > 5.0 or np.abs(D[:, 2]).max() > 0.4 * most or np.linalg.norm(D[end]) > corner or not blind(seen, near, D, s, slack):
                continue
            for name, P in there.items():
                for e in (end, mid):
                    if not isinstance(P, str) and np.linalg.norm(np.asarray(P, float) - X[e]) < 1.0:
                        there[name] = np.asarray(P, float) + D[e]
                        break
            for c, e in profile:
                out[c] = edit.pull(np.asarray(out[c], float), e, Y[mid])
            out[n] = Y
            told.append(dict(line=n, mm=round(far, 1), photos=len({o["photo"] for o, _ in seen}), numbers=2 * k))
            break
    return out, there, sorted(told, key=lambda t: -t["mm"])


def halted(move):
    """The same moves, all of them nought"""
    return {n: {k: np.zeros_like(v) if isinstance(v, np.ndarray) else v for k, v in m.items()} for n, m in move.items()}


def eased(new, obs, move, cam, lines, skip=(), slack=0.35, most=4.0):
    """The calmest line that the photos cannot tell from this one. A line keeps the bumps it was once drawn with, because no reading is clear enough to ask for so little, and every one of them
    breaks the light on the finished car. So each line is laid once more without bumps, the long ones first, and looked at in every photo that shows it. If it lies as near to the readings as
    before, within `slack` mm, it takes the place of the other. Corners stay, see law.calm. What no photo reads is calmed only by what a press cannot make, 1.5 mm. -> lines, what was calmed"""
    readings, out, told = {}, dict(new), []
    for o, e in zip(obs, left(obs, move, cam)):
        readings.setdefault(o["line"], []).append((o, e))
    for n, X in new.items():
        X = np.asarray(X, float)
        if n in skip or n.startswith(("F_", "C_")) or len(X) < 8 or edit.measure(X)[-1] < 150:
            continue
        s, seen = edit.measure(X), readings.get(n, [])
        front = [int(np.searchsorted(s if e == 0 else s[-1] - s[::-1], 150.0)) if abs(X[e, 1]) < 0.5 and np.ptp(X[:, 1]) > 50 else 0 for e in (0, -1)]  # over the middle of the car a line goes on as its own mirror image
        turn = np.array([1, -1, 1])
        long = np.vstack([X[1 : front[0] + 1][::-1] * turn, X, X[len(X) - 1 - front[1] : -1][::-1] * turn])
        if seen:
            P = lines[n] + move[n]["xyz"] if move else lines[n]
            near = cKDTree(X).query(P)[1]
            k, d = np.concatenate([near[o["k"]] for o, _ in seen]), np.concatenate([np.broadcast_to(o["deep"], (len(o["k"]), 3)) for o, _ in seen])
            deep = d[cKDTree(X[k]).query(X)[1]]
            deep = deep / np.maximum(np.linalg.norm(deep, axis=1), 1e-9)[:, None]
            unsure_ = 1 - min(leverage([o for o, _ in seen], n) / 0.5, 1.0)
        for cut in (6.0, 4.0, 2.5, 1.5, 280.0, 180.0, 120.0):  # first as a string in a tube of so many mm: straight runs and even bows, as every car line is. Else without the bumps that are shorter than so many mm
            Y = law.taut(X, cut) if cut < 100 else law.calm(long, cut)[0][front[0] : front[0] + len(X)]
            for e in (0, -1):
                if abs(X[e, 1]) < 0.5:
                    Y[e, 1] = 0.0
                else:  # its corners belong to other lines, too
                    Y += np.outer(np.clip(1 - (s if e == 0 else s[-1] - s) / 120.0, 0, 1), X[e] - Y[e])
            D = Y - X
            if seen and unsure_ > 0:  # what no photo knows gives way by 1.5 mm at most, and that holds for the depth of a line that is well seen across, too. The sheet beside it knows better
                out_ = (D * deep).sum(1)
                D = D - (out_ * unsure_ * (1 - min(1.0, 1.5 / max(np.abs(out_).max(), 1e-9))))[:, None] * deep
                Y = X + D
            far = float(np.linalg.norm(D, axis=1).max())
            if far < 0.3:
                break
            if far > (cut + 1 if cut < 100 else most) or (not seen and far > 1.6):
                continue
            if seen and not blind(seen, near, D, s, slack):
                continue
            out[n] = Y
            told.append(dict(line=n, mm=round(far, 1), photos=len({o["photo"] for o, _ in seen}), **({"tube_mm": cut} if cut < 100 else {"cut_mm": round(cut)})))
            break
    return out, sorted(told, key=lambda t: -t["mm"])


def snug(lines, nodes, panels, most=14.0):
    """The drawing as the next build needs it: a corner on the one line that runs through it, and every line that ends in a corner ends exactly there.
    Moving lines, corners and cameras each on their own leaves some of them a few mm apart, and then no net closes. Returns what had to come together"""
    use, out = law.users(panels), []
    fixed = {k: np.asarray(X, float) for k, X in nodes.items() if not isinstance(X, str)}
    end = lambda n, X: min((float(np.linalg.norm(lines[n][e] - X)), e) for e in (0, -1))
    another = lambda n, d, e: any(np.linalg.norm(lines[n][e] - fixed[j]) < d - 0.05 for j in use if n in use[j] and j in fixed)  # its end is that of a corner nearby, here it passes
    for k, names in use.items():
        names = sorted(n for n in names if n in lines and len(lines[n]) > 1)
        if k not in fixed or not names:
            continue
        X = fixed[k]
        through = [n for n in names if end(n, X)[0] > (80 if n.startswith(("F_", "C_")) else 15) or another(n, *end(n, X))]
        if len(through) == 1:
            foot, d, _ = edit.near(lines[through[0]], X)
            if 0.3 < d < most:
                out.append(dict(corner=k, onto=through[0], mm=round(d, 1)))
                fixed[k] = X = foot
        elif len(through) == 2:  # two lines that cross there have come apart. Each gives way by half, softly to both sides
            feet = [edit.near(lines[n], X)[0] for n in through]
            gap = float(np.linalg.norm(feet[0] - feet[1]))
            if 0.3 < gap < most:
                X = fixed[k] = 0.5 * (feet[0] + feet[1])
                for n, foot in zip(through, feet):
                    P = np.asarray(lines[n], float)
                    s = edit.measure(P)
                    at = s[int(np.linalg.norm(P - foot, axis=1).argmin())]
                    far = np.minimum(np.maximum(np.abs(s - at), 1e-9) / np.where(s < at, min(120.0, max(at, 1.0)), min(120.0, max(s[-1] - at, 1.0))), 1.0)
                    lines[n] = P + ((1 + np.cos(np.pi * far)) / 2)[:, None] * (X - foot)
                    if abs(P[0, 1]) < 0.5 or abs(P[-1, 1]) < 0.5:
                        lines[n][np.abs(P[:, 1]) < 0.5, 1] = 0
                out.append(dict(corner=k, crossing=through, mm=round(gap, 1)))
        for n in names:
            d, e = end(n, X)
            if n in through or not 0.05 < d < (80 if n.startswith(("F_", "C_")) else most + 1) or another(n, d, e):  # a helper line has no place of its own
                continue
            s = edit.measure(lines[n])[-1]
            lines[n] = edit.pull(lines[n], e, X, min(max(120.0, 30.0 * d), (0.6 if d < 4 else 0.9) * s))  # the further it has to go, the longer the way. A short one is a hook
            if d > 0.3:
                out.append(dict(corner=k, end_of=n, mm=round(d, 1)))
    return {k: X if isinstance(X, str) else fixed[k] for k, X in nodes.items()}, out


def readable(o, kind):
    """Use the same confidence cutoff for held votes and reported distances."""
    return np.mean(o["much"]) > (0.25 if kind == "dark" else 0.12)


def off(obs, move, cam, kinds, kind="dark", photo=None):
    e = left(obs, move, cam)
    a = [np.abs(x) for x, o in zip(e, obs) if kinds[o["line"]] == kind and photo in (None, o["photo"]) and readable(o, kind)]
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


def unsure(plan, dents, obs, lines, least=0.15):
    """The lines round a dented panel that were said to be known in space, though the photos stand too close together to tell their depth. The sheet cannot bend one way and also meet a ledge
    that was put 3 mm too far out, so it has to say how deep they lie. In the photos they stay where they are"""
    round_ = held_by(plan, lines)
    return sorted({n for p in dents for n in round_.get(p, ()) if n in ((plan.get("surface") or {}).get("fixed") or ()) and any(o["line"] == n for o in obs) and leverage(obs, n) < least})


def heard_from(seen, most=8.0):
    """What one photo that had no say says about a line before and after: mm on average. A reading that fell for something else counts for `most` and no more"""
    return tuple(float(np.mean(np.minimum(np.concatenate(x), most))) for x in seen)


def went_astray(voices):
    """Did a line get worse in photos that had no say? voices: (before, after) from each of them, see heard_from. Asked of six photos in turn, what one or two of them say about a line is chance: lines that
    two photos called half a mm worse had come nearer in the others. A door gap stood still for ten rounds for that. Three and more that speak of a mm are worth hearing, fewer only if it is far off"""
    if not voices:
        return False
    return float(np.median([b - a for a, b in voices])) > (1.0 if len(voices) > 2 else 1.5)


def came_near(voices):
    """Did photos that had no say see a line come nearer, most of them and by half a mm on average? Then the readings speak of it, even if some of them disagree"""
    gain = [a - b for a, b in voices]
    return len(gain) > 1 and float(np.mean(gain)) > 0.5 and np.mean(np.array(gain) > 0) > 0.5


def held_by(plan, lines):
    """The lines around every panel"""
    return {p: sorted({t.split(":")[0].strip() for side in sides for t in cage.strings(side) if ":" in t} & set(lines)) for p, sides in plan["panels"].items()}


def unread(plan, seen, kinds, lost, squeezed, astray, fixed, lines, least=150.0):
    """Joints, borders of two materials and creases that no photo has corrected, and why. Such a line stays wherever it was drawn, through every round, and nobody hears of it:
    the rear edge of a hood lay 8 mm too low and 40 mm too far forward for thirty rounds, because its joint was wider than any that was looked for"""
    out, rows = [], {r["line"]: r for r in seen}
    for n, P in lines.items():
        r = rows.get(n)
        long = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
        stray = max([abs(x) for x in r.get("crease_mm") or [] if x is not None], default=0) if r else 0
        if n in kinds or r is None or long < least or n.startswith(("F_", "C_")) or not (r.get("planned_mm") or stray > 7):
            continue
        if stray > 7 and not r.get("planned_mm"):  # a short crease between two corners that hold it
            out.append(dict(line=n, length_mm=round(long), photos=r.get("photos") or 0, off_mm=round(stray, 1), why="it was told to stay" if n in fixed else "the crease the photos show lies too far off for its corners to let it go there"))
            continue
        why = ("it was told to stay" if n in fixed else f"the photos disagree by {lost[n]:.0f} mm" if lost.get(n) else "nothing clear in any photo" if n in lost else "it fell for the joint beside it" if n in squeezed
               else "it went astray in photos that had no say" if n in astray else "the photos show only a trace beside it" if witness.trace(r) else f"the dark there belongs to {r['belongs_to']}" if r.get("belongs_to") else f"the photos say {r['says']}" + (f", {r['seen_mm']} mm wide" if r.get("seen_mm") else ""))  # fmt: skip
        out.append(dict(line=n, length_mm=round(long), photos=r.get("photos") or 0, off_mm=r.get("off_mm"), why=why))
    return sorted(out, key=lambda x: -x["length_mm"])


def ends_of(eyes, said, lines, plan, X, q, owner, read=()):
    """What the outlines in the photos say about the sheet between the lines"""
    twins = {}
    for e in eyes:
        f = said["asked"].get("model", {}).get(e.name)
        if f and Path(f).exists():
            twins[e.name] = witness.twin(f)[1]
    holds = held_by(plan, lines)
    glass = {p for p in holds if next((m for k, m in plan.get("look", []) if fnmatchcase(p, k)), "paint") in ("glass", "privacy")}
    panes = {p: {o for o in holds if o not in glass and set(holds[o]) & set(holds[p])} for p in glass}
    f = np.cross(X[q[:, 2]] - X[q[:, 0]], X[q[:, 3]] - X[q[:, 1]])
    return brink.readings(eyes, twins, X[:, 2].min() + witness.LOW * np.ptp(X[:, 2]), lines, holds, panes, (X[q].mean(1), f / (np.linalg.norm(f, axis=1)[:, None] + 1e-12), owner), read)


def preflight(plan_path, issues):
    """Reuse the live drawing pass without generating its cage, skin or Blender file."""
    import live

    try:
        drawing = read(plan_path)
        panels = drawing.get("panels", {})
        if panels and not drawing.get("layout") and not drawing.get("frames") and all(len(sides) == 1 for sides in panels.values()):
            # A seam-only study can be judged without a complete panel layout.
            return None
        state = live.prepare(drawing, plan_path.parent)
        plan = state["spec"]
        table = cage.Lines({n: dict(points_mm=X.tolist(), cyclic=False) for n, X in state["C"].items()}, {})
        table.rename(plan.get("names", {}))
        layout = dict(nodes=plan.get("nodes", {}), panels=plan["panels"], snap_mm=5)
        if plan.get("layout"):
            cage.complete(layout, table)
        cage.layout(layout, table)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        flag(issues, "PULL_LAYOUT", "live.json", "Repair the drawing before running live. " + str(exc)[:300])
        return False
    return True


def run(src, dst):
    from adjust import rebased

    spec = read(src)
    check({"plan", "witness"} <= set(spec) <= {"plan", "witness", "stay", "kinds", "cameras_stay", "reach_mm", "unseen", "outline", "share", "straighten"}, "pull.json holds plan and witness, and if needed straighten, share, stay, kinds, cameras_stay, reach_mm, unseen, outline")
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
    rows = read(folder / "gaps.json") if (folder / "gaps.json").exists() else []
    lost_side = {r["line"] for r in rows if not r.get("edge")} & {n for n in kinds if any(isinstance(g, dict) and "edge" in g and fnmatchcase(n, k) for k, g in (plan["gaps"].items() if isinstance(plan.get("gaps"), dict) else ()))}
    kinds = {n: k for n, k in kinds.items() if k in ("dark", "step", "crease") and n in lines and n not in deep | lost_side}  # a body of an older tool does not say on which side of its line such a gap lies
    check(any(k == "dark" for k in kinds.values()), "pull: the witness saw no joint at all, so nothing says where the lines belong")
    fixed = [n for n in lines if any(fnmatchcase(n, k) for k in spec.get("stay", []))]
    nodes = {k: v for k, v in read(folder / "nodes.json").items() if k in plan["nodes"]}
    meet = spaced(corners(lines, cage.places(nodes, lines), plan["panels"]), lines, plan["nodes"])
    none = np.zeros((len(eyes), 7))
    obs = gather(eyes, lines, kinds, C, N, float(spec.get("reach_mm", 16)), gaps=rows, own=witness.skin_of(folder), twins={v: witness.light(witness.twin(f)[0]) for v, f in (said["asked"].get("model") or {}).items() if v in names and Path(f).exists()})
    obs += soft(eyes, names, {n: P for n, P in lines.items() if kinds.get(n) == "crease"}, said["lines"], C, N)
    free = not spec.get("cameras_stay")
    shown = {r["line"] for r in said["lines"] if kinds.get(r["line"]) == "dark" and r["photos"] >= READ and r["says"] == "joint" or kinds.get(r["line"]) == "step" and r.get("edge_mm") is not None or kinds.get(r["line"]) == "crease"}
    rims = ends_of(eyes, said, lines, plan, X, q, owner, shown) if spec.get("outline", True) else []
    calm = {}
    move, cam, held = settle(obs, lines, meet, C, N, len(eyes), kinds, cameras=free, fixed=fixed, rims=rims, calm=calm)
    foreign = 0
    for o, k in zip(rims, brink.one_sheet(rims, cam)):
        o["w"], foreign = np.where(k, o["w"], 0.0), foreign + int((~k).sum())
    if foreign:  # a rail in front of the roof is not the roof
        move, cam, held = settle(obs, lines, meet, C, N, len(eyes), kinds, cameras=free, fixed=fixed, rims=rims, calm=calm)
    doubt = {n: agree(obs, move, cam, n) for n in kinds}
    limit = {"dark": 4.0, "step": 2.5, "crease": 5.0}
    lost = [n for n, x in doubt.items() if x is None or x > 2 * limit[kinds[n]]]  # the photos speak of different edges there
    trial = [n for n, x in doubt.items() if n not in lost and x > limit[kinds[n]]]  # they disagree, yet such a line may lie 9 mm off and all of them say on which side. Photos that had no say decide
    if lost:
        kinds = {n: k for n, k in kinds.items() if n not in lost}
        obs, holds = [o for o in obs if o["line"] in kinds], held_by(plan, lines)
        for o in rims:  # what no photo reads after all goes with the outline again
            o["carry"], o["part"] = carried(o["at"], o["panel"], lines, holds, read=shown - set(lost))
        move, cam, held = settle(obs, lines, meet, C, N, len(eyes), kinds, cameras=free, fixed=fixed, rims=rims, calm=calm)
    calm = temper(obs, lines, meet, C, N, len(eyes), kinds, move, cam, cameras=free, fixed=fixed, rims=rims)
    move, cam, held = settle(obs, lines, meet, C, N, len(eyes), kinds, cameras=free, fixed=fixed, rims=rims, calm=calm)
    if spec.get("straighten"):  # nothing goes anywhere. The lines lie as well as these photos can tell, and only what they wriggle by without a photo that shows it is taken out, see eased
        move, cam = halted(move), none.copy()
    # The readings are told from the lines as they lie on the finished body, so these are what moves. Edits are done with, they are in there already
    file = (where.parent / plan["lines"]).resolve(strict=True) if isinstance(plan["lines"], str) else None
    drawn = read(file) if file else plan["lines"]
    own = set(drawn["lines"] if isinstance(drawn.get("lines"), dict) else drawn) | {e.get("line") or e.get("name") for e in plan.get("edits", [])}
    body = {n: np.asarray(P, float) for n, P in read(folder / "lines.json").items() if n in own}
    body.update({n: lines[n] for n in deep & set(body)})
    source = drawn["lines"] if isinstance(drawn.get("lines"), dict) else drawn
    source = {n: np.asarray(P["points"] if isinstance(P, dict) else P, float) for n, P in source.items()}
    if not plan.get("edits"):  # what no photo reads goes on from the drawing. The metal gives such a line a calm place of its own every time, and from body to body two that lie close together would grow into one
        body.update({n: P for n, P in source.items() if n in body and n not in kinds and n not in deep})
        body.update({n: P + owed(source[n], P) for n, P in body.items() if n in kinds and n in source and n not in deep})
        body.update({n: source[n] for n in fixed if n in body and n in source and n not in deep})  # what was told to stay stays as it was drawn, not as the metal laid it
    apart = room(plan, source)
    new, there = placed(body, lines, move, meet, apart, None if plan.get("edits") else plan["nodes"])
    calmed, smoothed, swept = [], [], []
    squeezed, spots = [], np.array([X for X, places in meet.values() if len(places) > 1] or [[1e9] * 3])
    shared = {}
    for X, places in meet.values():
        for i, (a, _) in enumerate(places):
            for b, _ in places[i + 1 :]:
                shared.setdefault(frozenset((a, b)), []).append(X)
    for _ in range(0 if spec.get("straighten") else 4):
        pairs = [(a, b) for a, b in crowded(body, new, spots, shared=shared) if a in kinds or b in kinds]
        if not pairs:
            break
        voice = lambda n: (kinds.get(n) == "dark", float(np.sum(held[n]))) if n in kinds else (True, 1e9)
        drop = {min(p, key=voice) for p in pairs}
        squeezed += sorted(drop)
        kinds = {n: k for n, k in kinds.items() if n not in drop}
        obs = [o for o in obs if o["line"] in kinds]
        move, cam, held = settle(obs, lines, meet, C, N, len(eyes), kinds, cameras=free, fixed=fixed, rims=rims, calm=calm)
        new, there = placed(body, lines, move, meet, apart, None if plan.get("edits") else plan["nodes"])
    # the honest test: a photo that had no say. Its camera may find its best place both times
    requested = 0 if spec.get("straighten") else int(spec.get("unseen", 5))
    count = {}
    for o in obs:
        # Prefer the best joint views, then edges. A photo without lines cannot be resected.
        weights = count.setdefault(o["photo"], [0.0, 0.0])
        kind = kinds[o["line"]]
        if readable(o, kind):
            weights[0 if kind == "dark" else 1] += np.sum(o["w"])
    candidates = sorted(count, key=count.get, reverse=True) if len(eyes) > 3 and len(count) > 1 else []
    unseen, votes = [], {}
    for j in candidates[:max(0, requested)]:
        alone, _, _ = settle(obs, lines, meet, C, N, len(eyes), kinds, cameras=free, hold=[j], fixed=fixed, rims=rims, calm=calm)
        a, b = none.copy(), none.copy()
        a[j], b[j] = resect(obs, None, j), resect(obs, alone, j)
        for o, x, y in zip(obs, left(obs, None, a), left(obs, alone, b)):
            if o["photo"] == j and readable(o, kinds[o["line"]]):
                seen = votes.setdefault(o["line"], {}).setdefault(j, ([], []))
                seen[0].append(np.abs(x)), seen[1].append(np.abs(y))
        unseen.append(dict(photo=names[j], before=off(obs, None, a, kinds, photo=j), after=off(obs, alone, b, kinds, photo=j), edges=[off(obs, None, a, kinds, "step", j), off(obs, alone, b, kinds, "step", j)], outline=[outside(rims, None, a, j), outside(rims, alone, b, j)]))
    # each line is asked for itself: where it came nearer in photos that had no say it goes, where it went astray it stays with its neighbours. Lines that lie as well as the photos can tell do not hold up a ledge that is far off
    voices = {n: [heard_from(x) for x in v.values()] for n, v in votes.items()}
    middle = {n: tuple(float(np.mean([x[i] for x in v])) for i in (0, 1)) for n, v in voices.items()}
    astray = sorted(n for n, v in voices.items() if went_astray(v))
    denied = [n for n in trial if n in kinds and not came_near(voices.get(n, []))]
    lost += denied
    if len(astray) >= len(middle):  # nothing would be left to lay the drawing on
        astray = []
    if astray or denied:
        kinds = {n: k for n, k in kinds.items() if n not in astray and n not in denied}
        obs, holds = [o for o in obs if o["line"] in kinds], held_by(plan, lines)
        for o in rims:
            o["carry"], o["part"] = carried(o["at"], o["panel"], lines, holds, read=shown - set(lost) - set(astray))
        move, cam, held = settle(obs, lines, meet, C, N, len(eyes), kinds, cameras=free, fixed=fixed, rims=rims, calm=calm)
        if spec.get("straighten"):
            move, cam = halted(move), none.copy()
        body.update({n: source[n] for n in [*astray, *denied] if n in body and n in source and n not in deep and not plan.get("edits")})
        new, there = placed(body, lines, move, meet, apart, None if plan.get("edits") else plan["nodes"])
    share = float(spec.get("share", 1.0))
    check(0 < share <= 1, "pull: share is the part of the way to go, from 0 to 1")
    if share < 1:  # a plan that would not build is tried again nearer to the one that did
        new = {n: body[n] + share * (P - body[n]) for n, P in new.items()}
        there = {k: meet[k][0] + share * (X - meet[k][0]) for k, X in there.items()}
    if not plan.get("edits"):
        new, there = together(new, source, [n for n in kinds if n not in deep], there, plan["nodes"], fixed)
        new, there, calmed = steady(new, source, {**nodes, **there}, plan["nodes"], plan["panels"], fixed)
        if not spec.get("straighten"):
            new, there, swept = plain(new, there, obs, move, cam, lines, fixed)
        new, smoothed = eased(new, obs, move, cam, lines, fixed)
    held_ = read((where.parent / plan["held"]).resolve(strict=True)) if plan.get("held") else {}
    held_ = {n: np.asarray(held_.get(n, source[n]), float) for n in fixed if n in new and n in source and n not in deep}
    if not plan.get("edits"):  # what stays is known. What the metal took from it is given on top the next time
        metal_, laid_out, tree = read(folder / "lines.json"), ruled(where), cKDTree(C)
        for n, P in held_.items():
            if n in metal_:
                M = np.asarray(metal_[n], float)
                known = min(leverage(obs, n) / 0.5, 1.0) if any(o["line"] == n for o in obs) else 0.0
                new[n] = sprung(P, source[n], unruled(M, source[n], laid_out[n]) if n in laid_out else M, out=N[tree.query(M)[1]], known=known)
    there, joined = snug(new, {k: v if isinstance(v, str) else there[k] for k, v in nodes.items()}, plan["panels"])
    issues = []
    # Joints may be as good as they get while edges, which came later, still have some way to go. One of the two has to come nearer
    good = [u for u in unseen if (u["before"] and u["after"]) or all(u["edges"])]
    sure = {k: [middle[n] for n in middle if n in kinds and kinds[n] == k] for k in ("dark", "step")}
    gain = [np.mean(np.minimum([y for _, y in v], 12)) / max(np.mean(np.minimum([x for x, _ in v], 12)), 1e-6) for v in sure.values() if v]  # one door gap that was 6 mm off counts, however many lines lay right
    if requested > 0 and (not good or not gain):
        flag(issues, "NO_HELD_VIEW", "all lines", "The requested held-view check had no comparable measurements. Check a separate angle.", "REVIEW")
    elif gain and min(gain) > 0.95:
        flag(issues, "NOT_BETTER_UNSEEN", "all lines", "Photos that had no say do not fit better than before. The lines are as good as these photos can make them, or the cameras or the depth of the metal are wrong. Do not build this plan. With stay [\"*\"] and cameras_stay the outlines alone still go on to the sheets.", "FAIL")
    write(dst / "lines.json", {n: P.round(3).tolist() for n, P in new.items()})
    plan = rebased(plan, where.parent, dst)
    plan["lines"], plan["edits"] = "lines.json", []
    if held_:
        write(dst / "held.json", {n: P.round(3).tolist() for n, P in held_.items()})
        plan["held"] = "held.json"
    plan["nodes"] = {k: v if isinstance(v, str) else np.asarray(v).round(3).tolist() for k, v in there.items()}
    eyes_ = {**cams, **{v: unpack(np.asarray(e.e.c, float) + np.r_[cam[j], 0, 0], e.e.size) for j, (v, e) in enumerate(zip(names, eyes))}}
    whole = rebased(whole, Path(said["asked"]["cameras"]).parent, dst)
    write(dst / "cameras.json", {**whole, "cameras": eyes_} if "cameras" in whole else eyes_)
    if isinstance(plan.get("cameras"), str):
        plan["cameras"] = "cameras.json"
    reach = None
    if rims:
        found, reach = brink.agreed(rims, cam, names)
        found = brink.ending(brink.one_voice(brink.given(found, said.get("stands") or [])))
        write(dst / "rim.json", found)
        if plan.get("ridges"):  # they are laid into the panels when the body is built. What the outlines say about them goes into the plan itself
            plan["ridges"] = ridge.nearer(plan["ridges"], found, read(folder / "lines.json"))
        if isinstance(plan.get("surface"), dict):
            plan["surface"]["rim"] = "rim.json"
    let_go = []
    dents = sorted({h["panel"] for h in said.get("dents") or [] if h["panel"] in plan["panels"] and h["wide_mm"] >= 120})  # a hollow no wider than a hand comes from a line beside it, and a sheet that may not follow that line breaks at it
    if dents and isinstance(plan.get("surface"), dict):  # the photos say these bend one way. The lines hardly move for that, the sheet is told
        plan["surface"]["bowls"] = sorted({*plan["surface"].get("bowls", []), *dents})
        let_go = unsure(plan, dents, obs, lines)
        plan["surface"]["fixed"] = [n for n in plan["surface"].get("fixed", []) if n not in let_go]
    write(dst / "live.json", plan)
    ready = preflight(dst / "live.json", issues)
    far = sorted(((float(np.linalg.norm(m["xyz"], axis=1).max()), n) for n, m in move.items()), reverse=True)
    never = unread(plan, said["lines"], kinds, {n: doubt[n] for n in lost}, squeezed, astray, fixed, lines)
    for x in never:
        if x["why"] != "it was told to stay" and (x["off_mm"] is None or x["off_mm"] > 2.5):  # what lies right needs nobody
            flag(issues, "LINE_NEVER_READ", x["line"], f"No photo has corrected this line: {x['why']}. It stays where it was drawn, in this round and in the next. Cut it large out of the four best photos with zoom, click it, solve it with stroke. Is it a joint wider than drawn, or one edge of a wide dark slot? Then say so in gaps.", "REVIEW", mm=x["off_mm"])
    before, after = off(obs, None, none, kinds), off(obs, move, cam, kinds)
    report = dict(status=result(issues), issues=issues, brief=dict(threads=len(obs), joints_before=before, joints_after=after, borders_before=off(obs, None, none, kinds, "step"), borders_after=off(obs, move, cam, kinds, "step"), outline_before=outside(rims, None, none), outline_after=outside(rims, move, cam), outline_agreed=reach, outline_not_this_sheet=foreign, unseen=unseen, never_read=never, not_used={n: doubt[n] for n in lost}, fell_for_a_neighbour=squeezed, astray=[dict(line=n, before_mm=round(middle[n][0], 1), after_mm=round(middle[n][1], 1), photos=len(voices[n])) for n in astray], trusted_after_trial=[n for n in trial if n not in denied and n in kinds], bowls=dents, let_go=let_go, moved_softly=sorted(n for n, f in calm.items() if f < 2), moved_most=[dict(line=n, mm=round(d, 1)) for d, n in far[:15]], came_together=sorted(joined, key=lambda r: -r["mm"])[:12], calmed=calmed[:12], without_bumps=smoothed[:24], in_one_sweep=swept[:24], next="live live.json, then witness again with cameras.json"),
                  lines={n: dict(kind=kinds.get(n), photos_disagree_mm=doubt.get(n), most_mm=round(float(np.linalg.norm(m["xyz"], axis=1).max()), 1), across_mm=m["own"][np.linspace(0, len(m["own"]) - 1, 6).astype(int), 0].round(1).tolist(), deep_mm=m["own"][np.linspace(0, len(m["own"]) - 1, 6).astype(int), 1].round(1).tolist()) for n, m in move.items()})  # fmt: skip
    report["brief"]["layout_checked"] = ready
    report["brief"]["held_views"] = len(good)
    if ready is None:
        report["brief"]["next"] = "Line study only. Complete the panel boundaries before building a body."
    elif not ready:
        report["brief"]["next"] = "Resolve PULL_LAYOUT before building live.json. Preserve the original drawing."
    write(dst / "report.json", report)
    return report
