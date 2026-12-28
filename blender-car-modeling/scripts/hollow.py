"""Sheets that bend back where the real ones do not.

Between two creases a pressed sheet bends one way: going down it looks ever less to the sky. If it bends back it has a hollow, a few tenths of a mm deep and invisible in a side view,
but as a dark smudge with a light rim it is in every picture. Lines say nothing about it, for all of them may lie where they belong to a mm or two. The light says it: where the sheet
of the model turns up again, the light on the real car has to rise as well. If it goes on falling in photos taken in different places, the hollow is ours."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from quality import flag
from tracer import shoot
import cv2 as cv

EVERY, STEP, HAND, LEAST = 40.0, 8.0, 22.0, 2.5  # mm between sections, mm along a section, mm of light taken together, degrees that count


def sections(C, N, own, panel):
    """Cuts from top to bottom through one upright panel: places, how far each looks up (degrees), and how far out it lies"""
    f = (own == panel) & (C[:, 1] > -1) & (np.abs(N[:, 2]) < 0.75)
    if f.sum() < 60:
        return
    X, n = C[f], N[f]
    m = n.mean(0)
    m[2] = 0
    m /= np.linalg.norm(m) + 1e-12
    side = np.array([-m[1], m[0], 0.0])
    s = X @ side
    tree = cKDTree(np.c_[s, X[:, 2]])
    for at in np.arange(s.min() + 15, s.max() - 14, EVERY):
        z = np.arange(X[:, 2].max(), X[:, 2].min(), -STEP)
        d, i = tree.query(np.c_[np.full(len(z), at), z], k=9)
        ok = d[:, 0] < 9
        if ok.sum() * STEP < 120:
            continue
        a, b = np.flatnonzero(ok)[[0, -1]]
        if not ok[a:b].all():  # a fuel door, a lamp: two sheets
            runs = np.split(np.flatnonzero(ok), np.flatnonzero(np.diff(np.flatnonzero(ok)) > 1) + 1)
            r = max(runs, key=len)
            a, b = r[0], r[-1]
            if (b - a) * STEP < 120:
                continue
        w = 1 / (d[a : b + 1] + 3)
        P, q = ((V[i[a : b + 1]] * w[..., None]).sum(1) / w.sum(1)[:, None] for V in (X, n))
        up = np.degrees(np.arctan2(q[:, 2], q @ m))
        yield at, P, gaussian_filter1d(up, 12 / STEP, mode="nearest"), side


def back(up):
    """The places between which a section turns up again though it had been turning down: where it begins, where it ends, and by how many degrees"""
    low, best = 0, None
    for i in range(len(up)):
        if up[i] < up[low]:
            low = i
        elif best is None or up[i] - up[low] > best[2]:
            best = low, i, float(up[i] - up[low])
    return best if best and best[2] >= LEAST and best[0] * STEP >= 40 and up[0] - up[best[0]] >= 1.5 else None


def says(eye, P, up, side, a, b, turn):
    """Does this photo know of the turn from a to b? Above it, where the sheet turns down, the photo shows what a degree does to its light.
    -> the rise of the light as a part of what it would have to be, or None if this photo cannot tell"""
    if eye.sees(P).mean() < 0.95:
        return None
    L = []
    for off in (-14, -7, 0, 7, 14):
        p = shoot(eye.e.c, eye.e.size, P + off * side * turn).astype(np.float32)
        L.append(cv.remap(eye.lin, p[None, :, 0], p[None, :, 1], cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)[0])
    L = np.log(np.maximum(np.median(L, 0), 1e-3))
    L = gaussian_filter1d(L, HAND / 2 / STEP, mode="nearest")
    A = np.c_[up[: a + 1], np.ones(a + 1)]
    k, _ = np.linalg.lstsq(A, L[: a + 1], rcond=None)[0]
    if np.ptp(up[: a + 1]) < 1.5 or k < 0.008 or np.corrcoef(up[: a + 1], L[: a + 1])[0, 1] < 0.8:
        return None  # no light from above, or something else is mirrored there
    return float((L[b] - L[a]) / (k * (up[b] - up[a])))


def find(eyes, metal, own, panels, least=3):
    """All hollows no photo shows: panel, the worst place, degrees, how many mm its lower end stands too far out, and how the photos voted"""
    _, _, _, C, N = metal
    out = []
    for panel in panels:
        run, runs = [], []
        for at, P, up, side in sections(C, N, own, panel) or ():
            hit = back(up)
            if hit:
                a, b, deg = hit
                votes = {}
                for e in eyes:
                    for half in (1, -1):
                        turn = np.array([1, half, 1])
                        r = says(e, P * turn, up, side, a, b, turn)
                        if r is not None:
                            votes[e.name] = min(votes.get(e.name, r), r)
                no, yes = [v for v, r in votes.items() if r < 0.25], [v for v, r in votes.items() if r > 0.5]
                if len(no) >= least and len(no) >= 3 * len(yes):
                    drop = np.tan(np.radians(max(up[a], 0) / 2)) * (P[a, 2] - P[b, 2])  # had it gone on turning down as calmly
                    out_ = float(np.linalg.norm((P[b] - P[a])[:2]) - drop)
                    run.append(dict(at=at, xyz=P[(a + b) // 2], low=P[b], deg=deg, out=out_, no=no, yes=yes))
                    continue
            if run:
                runs.append(run)
                run = []
        if run:
            runs.append(run)
        for r in runs:
            if len(r) * EVERY >= 80:
                w = max(r, key=lambda x: x["deg"])
                out.append(dict(panel=str(panel), at_mm=w["xyz"].round().astype(int).tolist(), lower_end_mm=w["low"].round().astype(int).tolist(), deg=round(w["deg"], 1), wide_mm=int(len(r) * EVERY), out_mm=round(max(x["out"] for x in r), 1), photos=sorted({v for x in r for v in x["no"]}), against=sorted({v for x in r for v in x["yes"]})))
    return sorted(out, key=lambda r: -r["deg"] * r["wide_mm"])


def told(dents, issues):
    for d in dents:
        flag(issues, "SHEET_BENDS_BACK", d["panel"], f"Over {d['wide_mm']} mm this sheet turns up again by {d['deg']} degrees, a hollow. In {len(d['photos'])} photos the light goes on falling there, so the real one bends one way only. pull writes the panel into surface.bowls. If it comes back, its lower end stands about {d['out_mm']} mm too far out: photos from behind do not see that, put the lines around it on one form with faces, one_way true.", "REVIEW", at_mm=d["at_mm"], deg=d["deg"], out_mm=d["out_mm"])


def seams(points, quads, own, lines, names, near=12.0, wide=60.0, step=20.0):
    """Where the metal folds at a gap. Doors are cut out of a side that was pressed as one surface: the gap opens it and turns nothing. So the way the sheet looks, carried on to the gap from both doors,
    is the same there. If it is not, both doors dip into their gap or stand up at it. In a side view that is nothing, but every reflection that runs over the doors breaks at the gap.
    -> line, degrees (less than 0: a valley), over how many mm, the worst place"""
    P, Q = np.asarray(points, float), np.asarray(quads, int)
    C = P[Q].mean(1)
    N = np.cross(P[Q[:, 2]] - P[Q[:, 0]], P[Q[:, 3]] - P[Q[:, 1]])
    N /= np.linalg.norm(N, axis=1)[:, None] + 1e-12
    own = np.asarray(own).astype(str)
    out = []
    for n in names:
        X = np.asarray(lines[n], float)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
        if s[-1] < 5 * step:
            continue
        at = np.arange(step, s[-1] - step / 2, step)
        Y = np.stack([np.interp(at, s, c) for c in X.T], 1)
        T = np.gradient(Y, axis=0)
        T /= np.linalg.norm(T, axis=1)[:, None] + 1e-12
        k = np.flatnonzero((C >= Y.min(0) - wide).all(1) & (C <= Y.max(0) + wide).all(1))
        turn = np.full(len(Y), np.nan)
        for i, (p, t) in enumerate(zip(Y, T)):
            D = C[k] - p
            f = k[(np.abs(D @ t) < 0.75 * step) & (np.linalg.norm(D, axis=1) < 1.2 * wide)]
            if len(f) < 12:
                continue
            up = np.median(N[f], 0)
            up -= (up @ t) * t
            up /= np.linalg.norm(up) + 1e-12
            across = np.cross(up, t)
            f = f[(N[f] @ up > 0.8) & (np.abs((C[f] - p) @ up) < 0.35 * wide)]
            off, look = (C[f] - p) @ across, np.degrees(np.arctan2(N[f] @ across, N[f] @ up))
            ends = []
            for way in (-1, 1):
                m = (way * off > near) & (way * off < wide)
                if m.sum() < 5 or np.ptp(off[m]) < 20 or len({*own[f[m]]}) != 1:  # a second panel begins there, or a crease runs beside the gap
                    break
                ends.append(np.polyfit(off[m], look[m], 1)[1])
            if len(ends) == 2:
                turn[i] = ends[1] - ends[0]
        hand = np.array([np.nanmedian(turn[max(i - 2, 0) : i + 3]) if np.isfinite(turn[max(i - 2, 0) : i + 3]).sum() > 2 else np.nan for i in range(len(turn))])
        if np.isfinite(hand).any():
            i = int(np.nanargmax(np.abs(hand)))
            over = np.isfinite(hand) & (hand * np.sign(hand[i]) > 0.5 * abs(hand[i]))
            out.append(dict(line=n, deg=round(float(hand[i]), 1), wide_mm=int(over.sum() * step), at_mm=Y[i].round().astype(int).tolist(), usual_deg=round(float(np.nanmedian(hand)), 1)))
    return sorted(out, key=lambda r: -abs(r["deg"]))
