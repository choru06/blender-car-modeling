"""How hard each character line breaks the light, in the photos and on the model.

A line can lie on its edge to the millimetre and the car still looks soft, because the sheet turns too little there or over too wide a strip.
Across every line the brightness is read in the photo and predicted for the model under the light of that same photo. The jump at the line,
freed from the slow change beside it, is compared. What the model lacks is given in degrees, with the width of the turn, piece by piece."""

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree
import edit
from tracer import shoot

REACH = 46.0  # mm to each side
WIDTHS = (2.0, 4.0, 7.0, 11.0, 16.0)  # mm, half the strip in which the light changes
VIEW_COS = np.cos(np.radians(8.0))  # same separation as the reflection check


def stations(X, step=14.0):
    """Positions and tangents at the same arc distances for clearance and light measurements."""
    s = edit.measure(X)
    n = max(4, int(s[-1] / step))
    at = (np.arange(n) + 0.5) / n * s[-1]
    get = lambda u: np.stack([np.interp(u, s, c) for c in X.T], 1)
    p, t = get(at), get(np.minimum(at + 6, s[-1])) - get(np.maximum(at - 6, 0))
    t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9
    return p, t, at, s[-1]


def across(X, tree, P, N, own, step=14.0, reach=REACH):
    """Points and normals of the finished skin on cuts across a line. Returns points (k, m, 3), normals, offsets, tangents"""
    p, t, at, long = stations(X, step)
    d, i = tree.query(p, k=12)
    m = N[i].mean(1)
    m -= (m * t).sum(1)[:, None] * t
    m /= np.linalg.norm(m, axis=1)[:, None] + 1e-9
    b = np.cross(m, t)
    off = np.linspace(-reach, reach, 2 * max(int(round(reach / 3)), 7) + 1)
    Q = p[:, None] + b[:, None] * off[None, :, None]
    sign = np.sign(off)
    out, nor = np.zeros_like(Q), np.zeros_like(Q)
    for k in range(len(off)):
        d, i = tree.query(Q[:, k], k=24)
        side = ((P[i] - p[:, None]) * b[:, None]).sum(-1) * (sign[k] or 1)
        good = side > (1.0 if sign[k] else -6.0)
        w = np.where(good, 1 / (d + 3.0) ** 2, 1e-9)
        w /= w.sum(1, keepdims=True)
        v = (N[i] * w[..., None]).sum(1)
        v /= np.linalg.norm(v, axis=1)[:, None] + 1e-9
        c = (P[i] * w[..., None]).sum(1)
        h = ((c - Q[:, k]) * v).sum(1) / np.maximum((m * v).sum(1), 0.3)
        out[:, k], nor[:, k] = Q[:, k] + m * np.clip(h, -40, 40)[:, None], v
    return out, nor, off, t, m, at, long


def tip(n, t, deg):
    """The normals n turned about the line"""
    a = np.radians(deg)[..., None] if np.ndim(deg) else np.radians(deg)
    r = n * np.cos(a) + np.cross(t, n) * np.sin(a)
    return r / np.linalg.norm(r, axis=-1, keepdims=True)


def jump(G, off, w, reach=REACH):
    """Height of the step at the line in each row of G, besides a calm curve. Returns heights, what is left over"""
    u = off / reach
    A = np.stack([np.ones_like(u), u, u * u, np.tanh(off / w) / 2], 1)
    C = np.linalg.lstsq(A, G.T, rcond=None)[0]
    return C[3], np.sqrt(((G.T - A @ C) ** 2).mean(0))


def visible(e, Q):
    p = shoot(e.c, e.size, Q.reshape(-1, 3)).reshape(*Q.shape[:-1], 2)
    i = (p * e.k).round().astype(int)
    ok = (i >= 1).all(-1) & (i[..., 0] < e.ids.shape[1] - 1) & (i[..., 1] < e.ids.shape[0] - 1)
    f = e.ids[np.clip(i[..., 1], 0, e.ids.shape[0] - 1), np.clip(i[..., 0], 0, e.ids.shape[1] - 1)]
    z = np.where(f >= 0, np.linalg.norm(e.mid[np.maximum(f, 0)] - e.eye, axis=-1), 1e9)
    return p, ok & (f >= 0) & (np.linalg.norm(Q - e.eye, axis=-1) < z + 45), f


def view_support(names, stations, rays, K, D, Z, turn):
    """Read each photo on the stations it sees, then pair independent looks at the same metal."""
    views, seen, common = {}, {}, {}
    for name in np.unique(names):
        pick = (names == name) & (np.abs(K) >= .01)
        ids = np.unique(stations[pick])
        if len(ids) < 4:
            continue
        shift, noise = settle(K[pick], D[pick], Z[pick])
        view = str(name)
        views[view] = dict(model_deg=round(float(np.median(turn[ids])), 1),
                           lacks_deg=round(shift, 1), unsure_deg=round(noise, 1))
        for i, ray in zip(stations[pick], rays[pick]):
            # The two sides of one photo cannot supply a pair or duplicate a station.
            for other, direction in seen.setdefault(i, []):
                if other != view and direction @ ray <= VIEW_COS:
                    common.setdefault((other, view), set()).add(i)
            seen[i].append((view, ray))
    return views, [list(pair) for pair, ids in common.items() if len(ids) >= 4]


def measure(eyes, runs, X, N, owner_at, paint, names, piece=110.0, reaches=None, *, by_view=False):
    """eyes need .lit, the light found for the paint of that photo. names are the lines to judge.
    reaches: line -> how far to each side one may look, mm, where another line runs beside it.
    by_view keeps the supporting measurements for each photo on each piece."""
    from sheen import light, mirrored

    tree, rows = cKDTree(X), []
    look = {e.name: cv.cvtColor(e.photo, cv.COLOR_BGR2GRAY).astype(np.float32) for e in eyes if e.lit is not None}
    for n in names:
        for L in runs.get(n, []):
            if edit.measure(L)[-1] < 90:
                continue
            reach = float((reaches or {}).get(n, REACH))
            Q, M, off, t, up, at, long = across(L, tree, X, N, owner_at, reach=reach)
            out_ = len(off) // 2 - int(np.argmin(np.abs(off + min(9.0, 0.6 * reach))))
            turn = -np.degrees(np.arcsin(np.clip((np.cross(M[:, len(off) // 2 - out_], M[:, len(off) // 2 + out_]) * t).sum(1), -1, 1)))  # + is a ridge
            _, i = tree.query(Q.reshape(-1, 3))
            coat = np.isin(owner_at[i], list(paint)).reshape(Q.shape[:2])
            got, rays = [], []
            for e in eyes:
                if e.lit is None:
                    continue
                for s in (1, -1):
                    f = np.array([1, s, 1.0])
                    P, V = Q * f, M * f
                    d = P - e.eye
                    d /= np.linalg.norm(d, axis=-1)[..., None]
                    p, ok, _ = visible(e, P)
                    ok &= ((d * V).sum(-1) < -0.2) & coat
                    good = ok.mean(1) > 0.94
                    if good.sum() < 4:
                        continue
                    px = np.linalg.norm(np.diff(p, axis=1), axis=-1).mean(1) / (off[1] - off[0])  # photo pixels per mm across the line
                    good &= px * 2 * reach > 9
                    if good.sum() < 4:
                        continue
                    G = cv.remap(look[e.name], p[good, :, 0].astype(np.float32), p[good, :, 1].astype(np.float32), cv.INTER_LINEAR).astype(float)
                    v, dd, tt = V[good], d[good], t[good] * f * s  # a mirrored cut runs round the other way
                    lit = lambda m_: np.clip(light(mirrored(dd, m_), m_) @ e.lit.co, 0, 255)
                    S = lit(v)
                    half = np.where(off < 0, -0.5, 0.5)[None, :]
                    more = lit(tip(v, tt[:, None], half * 4.0)) - lit(tip(v, tt[:, None], half * -4.0))
                    got.append((e.name, s, np.flatnonzero(good), G, S, more / -8.0, 1 / px[good]))
                    if by_view:
                        rays.append(dd[:, len(off) // 2] * f)  # compare both sides in the line's frame
            if not got:
                rows.append(dict(line=n, photos=0, mm=round(long)))
                continue
            # one width for the whole line: the one that leaves least
            left = []
            widths = [w for w in WIDTHS if w <= max(0.35 * reach, WIDTHS[0])]
            for w in widths:
                left.append(np.mean([np.minimum(jump(g[3], off, max(w, 0.8 * np.median(g[6])), reach)[1], 12).mean() for g in got]))
            w = widths[int(np.argmin(left))]
            K, D, I, Z, V_ = [], [], [], [], []
            for name, s, i, G, S, more, mm in got:
                a, r = jump(G, off, w, reach)
                b, _ = jump(S, off, 4.0, reach)
                k, _ = jump(more, off, 4.0, reach)
                K.append(k), D.append(a - b), I.append(i), Z.append(np.maximum(r, 1.5)), V_.append([name] * len(i))
            K, D, I, Z, V_ = map(np.concatenate, (K, D, I, Z, V_))
            if by_view:
                rays = np.concatenate(rays)
            sampled = at[I]
            pieces = []
            for lo in np.arange(0, long, piece):
                j = (sampled >= lo - 0.25 * piece) & (sampled < lo + 1.25 * piece)
                hi = min(lo + piece, long)
                here = (sampled >= lo) & (sampled < hi)
                if j.sum() < 4 or not here.any():
                    continue
                extra, u = settle(K[j], D[j], Z[j])
                model = np.median(turn[np.unique(I[here])])
                pieces.append(dict(at_mm=round(float((lo + hi) / 2)), model_deg=round(float(model), 1),
                                   lacks_deg=round(extra, 1), unsure_deg=round(u, 1), photos=len(set(V_[here]))))
                if by_view:
                    # Padding steadies the fit but cannot lend a neighbouring piece its votes.
                    views, pairs = view_support(V_[here], I[here], rays[here], K[here], D[here], Z[here], turn)
                    pieces[-1].update(views=views, view_pairs=pairs)
            extra, u = settle(K, D, Z)
            rows.append(dict(line=n, mm=round(long), photos=len({g[0] for g in got}), model_deg=round(float(np.median(turn)), 1), lacks_deg=round(extra, 1), unsure_deg=round(u, 1), half_width_mm=w, pieces=pieces, starts=np.round(L[0]).astype(int).tolist(), ends=np.round(L[-1]).astype(int).tolist()))
    return rows


def settle(K, D, Z):
    """Degrees that explain the missing jumps best. Photos where a turn there does not change the light say nothing"""
    a, k = 0.0, np.ones(len(K))
    q = 1 / Z**2
    for _ in range(12):
        a = float((k * q * K * D).sum() / ((k * q * K * K).sum() + 1e-9 + 0.004 * len(K) * 0.05))
        r = (D - a * K) / Z
        k = 1 / (1 + (r / 2.0) ** 2)
    n = max(1.0, len(K) / 4)
    s = np.sqrt((k * (D - a * K) ** 2).sum() / (k.sum() + 1e-9))
    return a, float(s / np.sqrt(((k * K * K).sum() / len(K)) * n + 1e-6))
