"""A drawn line is a rule, not a row of points: a straight run, one calm bow, or two of them with one rounded corner in between.

Whatever comes in (clicks, traced edges, points moved by another tool) goes out as the simplest such rule that stays within the tolerance."""

from fnmatch import fnmatchcase
from math import comb
import numpy as np
from scipy.linalg import solveh_banded
import edit
from kept import kept


def even(X, n):
    X = np.asarray(X, float)
    s = edit.measure(X)
    u = np.linspace(0, s[-1], n)
    return np.stack([np.interp(u, s, c) for c in X.T], 1)


def foot(X, Z):
    """Distance of every point of X to the path Z, and how far along it that is (in steps of Z).

    Measured to the pieces between the points of Z. Measured to the points alone, a perfect line of 1.8 m seems to be off by a millimetre"""
    X, Z = np.asarray(X, float), np.asarray(Z, float)
    A, D = Z[:-1], np.diff(Z, axis=0)
    u = np.clip(((X[:, None] - A) * D).sum(2) / np.maximum((D**2).sum(1), 1e-12), 0, 1)
    d = np.linalg.norm(X[:, None] - (A + u[..., None] * D), axis=2)
    i = d.argmin(1)
    k = np.arange(len(X))
    return d[k, i], i + u[k, i]


def bezier(t, d):
    return np.stack([comb(d, k) * t**k * (1 - t) ** (d - k) for k in range(d + 1)], 1)


def turns(X, tiny=0.15):
    """How often a run changes the side it bends to. Bends too small to see do not count"""
    X = even(X, 60)
    chord = X[-1] - X[0]
    L = np.linalg.norm(chord)
    if L < 1e-6:
        return 0
    D = X[2:] - 2 * X[1:-1] + X[:-2]
    a = np.linalg.svd(D, full_matrices=False)[2][0]
    k = D @ a
    big = np.abs(k) > max(tiny * 8 / 60**2, 0.12 * np.abs(k).max())  # less than tiny mm of bow over the run
    s = np.sign(k[big])
    return int((s[1:] != s[:-1]).sum())


def turns_back(X, step=5.0, deg=100.0):
    """Places where a line runs back the way it came: two traces stacked in the wrong order, or an end pulled past its point. No line of a car does, and every sheet beside it would fold
    -> [{at (place), share (0..1 of the length), deg}]"""
    X = np.asarray(X, float)
    total = edit.measure(X)[-1]
    if total < 4 * step:
        return []
    Y = even(X, max(8, int(total / step)))
    T = np.diff(Y, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None] + 1e-9
    w = min(3, len(T) - 1)
    a = np.degrees(np.arccos(np.clip((T[w:] * T[:-w]).sum(1), -1, 1)))
    if np.linalg.norm(X[0] - X[-1]) < 1:  # a closed line is allowed its corners
        a = np.where(a > 150, a, 0)
    out = []
    while a.max() > deg:
        k = int(a.argmax())
        out.append(dict(at=Y[k + w - 1].round(1).tolist(), share=round((k + w / 2) / len(T), 3), deg=round(float(a[k]))))
        a[max(0, k - 6) : k + 7] = 0
    return out


def swings(X, least_deg=2.5, least_mm=0.6, soft=6.0):
    """Places where a line changes the side it bends to, seen from the side, from above and from the front. The mark of a shaky line: a car line has none, a drawn S has one.

    The direction of a calm line runs one way, up or down. Each time it turns round, by more than least_deg and with a bow of more than least_mm, counts.
    -> [{view, at (place), share (0..1 of the length), deg (how far it swings back), mm (bow of that piece), long (its length)}]"""
    X = np.asarray(X, float)
    total = edit.measure(X)[-1]
    if total < 25 or len(X) < 5:
        return []
    from scipy.ndimage import gaussian_filter1d

    n = int(np.clip(total / 1.5, 60, 1500))
    Y = even(X, n)
    h = total / (n - 1)
    pad = int(4 * soft / h) + 2  # continued straight past its ends, so that the filter invents no bend there
    out = np.arange(1, pad + 1)[:, None]
    m = max(2, int(soft / h))
    Z = np.vstack([Y[0] - (Y[m] - Y[0]) / m * out[::-1], Y, Y[-1] + (Y[-1] - Y[-1 - m]) / m * out])
    Z = gaussian_filter1d(Z, soft / h, axis=0, mode="nearest")[pad:-pad]
    found = []
    for view, (a, b) in dict(side=(0, 2), top=(0, 1), front=(1, 2)).items():
        T = np.gradient(Z[:, [a, b]], h, axis=0)
        size = np.linalg.norm(T, axis=1)
        flat = size > 0.45  # nothing can be said where the line is seen end on
        if flat.sum() < 20:
            continue
        cuts = np.flatnonzero(np.diff(np.r_[False, flat, False].astype(int)))
        for lo, hi in zip(cuts[::2], cuts[1::2]):
            if (hi - lo) * h < 25:
                continue
            way = np.degrees(np.unwrap(np.arctan2(T[lo:hi, 1], T[lo:hi, 0])))
            keep, sign, i0 = [], 0, 0  # extremes that stand out by least_deg
            top = low = 0
            for i in range(1, len(way)):
                top = i if way[i] > way[top] else top
                low = i if way[i] < way[low] else low
                if sign >= 0 and way[top] - way[i] > least_deg:
                    if sign > 0 or way[top] - way[0] > least_deg:
                        keep.append(top)
                    sign, low = -1, i
                elif sign <= 0 and way[i] - way[low] > least_deg:
                    if sign < 0 or way[0] - way[low] > least_deg:
                        keep.append(low)
                    sign, top = 1, i
            marks = [0, *keep, len(way) - 1]
            P = Z[lo:hi][:, [a, b]]
            for k in range(1, len(marks) - 1):
                sides = []
                for i, j in ((marks[k - 1], marks[k]), (marks[k], marks[k + 1])):
                    e = P[j] - P[i]
                    L = np.linalg.norm(e) + 1e-9
                    bow = np.abs((P[i : j + 1, 0] - P[i, 0]) * e[1] - (P[i : j + 1, 1] - P[i, 1]) * e[0]).max() / L
                    sides.append((float(bow), abs(float(way[j] - way[i])), (j - i) * h))
                bow, deg, long_ = min(sides)
                if bow > least_mm:
                    found.append(dict(view=view, at=np.round(Z[lo + marks[k]], 0).tolist(), share=round((lo + marks[k]) / (n - 1), 3), deg=round(deg, 1), mm=round(bow, 1), long=round(long_)))
    return found


def run_fit(X, tol, most=5, bends=1):
    """The simplest bow through a run with both ends kept -> points, degree, largest distance"""
    s = edit.measure(X)
    t = s / s[-1]
    best = None
    for d in range(1, most + 1):
        u = t.copy()
        for _ in range(1 if d == 1 else 4):
            B = bezier(u, d)
            C = np.zeros((d + 1, 3))
            C[0], C[-1] = X[0], X[-1]
            if d > 1:
                rest = X - B[:, :1] * C[0] - B[:, -1:] * C[-1]
                lean = 0.02 * len(X) / 100  # control points in even steps unless the line says otherwise
                even_ = np.linspace(0, 1, d + 1)[1:-1, None] * (X[-1] - X[0]) + X[0]
                A = B[:, 1:-1]
                C[1:-1] = np.linalg.solve(A.T @ A + lean * np.eye(d - 1), A.T @ rest + lean * even_)
            fine = bezier(np.linspace(0, 1, 401), d) @ C
            off, i = foot(X, fine)
            u = np.maximum.accumulate(i / 400)
            u[0], u[-1] = 0, 1
        got = (fine, d, float(off.max()), turns(fine))
        if got[3] > bends and best is not None:
            continue
        if best is None or got[2] < best[2] * 0.75:
            best = got
        if best[2] <= tol:
            break
    return best


def chordturn(X):
    """Degrees a run turns from one end to the other, summed along the way on a coarse copy"""
    D = np.diff(even(X, 13), axis=0)
    D /= np.linalg.norm(D, axis=1)[:, None] + 1e-12
    return float(np.degrees(np.arccos(np.clip((D[1:] * D[:-1]).sum(1), -1, 1))).sum())


def corners(X, radius=70.0, least=14.0):
    """Places where a line turns tighter than radius: index ranges on the evenly laid points"""
    n = len(X)
    h = np.linalg.norm(X[1] - X[0])
    w = max(2, int(round(9.0 / max(h, 1e-6))))
    T = np.gradient(X, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None] + 1e-12
    a, b = T[np.maximum(np.arange(n) - w, 0)], T[np.minimum(np.arange(n) + w, n - 1)]
    span = (np.minimum(np.arange(n) + w, n - 1) - np.maximum(np.arange(n) - w, 0)) * h
    ang = np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1)))
    hot = ang / np.maximum(span, 1e-6) > np.degrees(1 / radius)
    out, i = [], 0
    while i < n:
        if hot[i]:
            j = i
            while j + 1 < n and hot[min(n - 1, j + 1 + 0)] or (j + w < n and hot[j : j + w].any() and j + 1 < n):
                j += 1
            lo, hi = max(0, i - 1), min(n - 1, j)
            total = np.degrees(np.arccos(np.clip(T[lo] @ T[hi], -1, 1)))
            if total > least:
                out.append((lo, hi))
            i = j + 1
        else:
            i += 1
    return out


def blend(P, a, Q, b, seen):
    """One rounded corner from P (direction a) to Q (direction b)"""
    L = np.linalg.norm(Q - P)
    t = np.linspace(0, 1, 25)
    B = bezier(t, 3)
    best = None
    for f in (0.30, 0.38, 0.46, 0.55, 0.64):
        for g in (0.30, 0.38, 0.46, 0.55, 0.64):
            c = B @ np.array([P, P + a * L * f, Q - b * L * g, Q])
            e = np.linalg.norm(seen[:, None] - c[None], axis=2).min(1).mean() if len(seen) else abs(f - 0.46) + abs(g - 0.46)
            if best is None or e < best[0]:
                best = (e, c)
    return best[1]


def law(X, tol=1.2, step=6.0, most=5, bends=1, radius=70.0, closed=False):
    """-> clean points, report. Ends stay where they are"""
    X = np.asarray(X, float)
    total = edit.measure(X)[-1]
    if total < 8 or len(X) < 3:
        return X, dict(runs=[1], corners=0, moved_mm=0.0)
    n = int(np.clip(total / 3.0, 40, 700))
    Y = even(X, n)
    S = Y.copy()
    for _ in range(3):
        S[1:-1] = (S[:-2] + 2 * S[1:-1] + S[2:]) / 4
    tight = corners(S, radius)
    for t in list(tight) if len(tight) < 40 else []:  # a corner that a calm run explains as well was only a shaky hand
        k = tight.index(t)
        i, j = tight[k - 1][1] if k else 0, tight[k + 1][0] if k + 1 < len(tight) else n - 1
        if j - i > 6 and chordturn(S[i : j + 1]) < 40 and run_fit(Y[i : j + 1], tol, 3, bends)[2] <= tol:
            tight.remove(t)
    cuts, at = [], 0
    for lo, hi in tight:
        if lo - at >= 3:
            cuts.append(("run", at, lo))
        elif lo > at:
            lo = at
        cuts.append(("turn", lo, hi))
        at = hi
    if n - 1 - at >= 1:
        cuts.append(("run", at, n - 1))
    fits, degrees, worst = {}, [], 0.0
    for k, (what, i, j) in enumerate(cuts):
        if what == "run":
            pts, d, off, b = run_fit(Y[i : j + 1], tol, most + int(chordturn(S[i : j + 1]) // 50), bends)
            fits[k] = pts
            degrees.append(d)
            worst = max(worst, off)
    out = []
    for k, (what, i, j) in enumerate(cuts):
        if what == "run":
            out.append(fits[k])
        else:
            P = fits[k - 1][-1] if k - 1 in fits else Y[i]
            Q = fits[k + 1][0] if k + 1 in fits else Y[j]
            a = fits[k - 1][-1] - fits[k - 1][-4] if k - 1 in fits else S[min(i + 2, j)] - S[i]
            b = fits[k + 1][3] - fits[k + 1][0] if k + 1 in fits else S[j] - S[max(j - 2, i)]
            out.append(blend(P, a / (np.linalg.norm(a) + 1e-12), Q, b / (np.linalg.norm(b) + 1e-12), Y[i : j + 1]))
    Z = np.vstack([o if i == 0 else o[1:] for i, o in enumerate(out)])
    Z = even(Z, int(np.clip(total / step, 12, 240)) if not tight else int(np.clip(total / min(step, 3.0), 24, 400)))
    Z[0], Z[-1] = X[0], X[-1]
    d, _ = foot(Y, Z)
    return Z, dict(runs=degrees, corners=len(tight), moved_mm=round(float(d.max()), 2))


def wobble(X, tol=0.35, **k):
    """How far a finished line strays from its own best rule, in mm, and how often it changes its bend without need"""
    X = np.asarray(X, float)
    if edit.measure(X)[-1] < 30:
        return 0.0, 0
    Z, r = law(X, tol, **k)
    d, _ = foot(even(X, 200), Z)
    return float(np.percentile(d, 97)), r["corners"]


def users(panels):
    """Which lines each named point lies on, read from the panels"""
    use = {}
    for sides in panels.values():
        for x in sides:
            for y in x if isinstance(x, list) else [x]:
                n, _, ab = str(y).rpartition(":")
                for q in ab.split(">"):
                    if n.strip():
                        use.setdefault(q.strip(), set()).add(n.strip())
    return use


def network(L, nodes, use, rounds=6, tie=12.0):
    """Lines that cross meet, and none of them gets a dent for it: each line moves as a whole, by one calm sweep over its length.

    L: name -> clean points, nodes: name -> place, use: name -> lines through it. Returns lines, nodes, gaps left in mm"""
    guess = lambda n: n.startswith(("F_", "C_"))
    L = {n: np.asarray(X, float).copy() for n, X in L.items()}
    N = {q: np.asarray(p, float).copy() for q, p in nodes.items() if not isinstance(p, str)}
    names = sorted({n for q in N for n in use.get(q, ()) if n in L and not guess(n)})
    base = {n: L[n].copy() for n in names}
    level = {}
    for n in names:
        k = sum(n in use.get(q, ()) for q in N)
        level[n] = int(np.clip(k - 1, 0, 4))
    first = dict(zip(names, np.cumsum([0] + [level[n] + 1 for n in names])[:-1]))
    size = sum(level[n] + 1 for n in names)
    spots = [q for q in N if any(n in base for n in use.get(q, ()))]
    where = {q: size + i for i, q in enumerate(spots)}
    from numpy.polynomial import legendre

    for _ in range(rounds):
        A, b = np.zeros((size + len(spots),) * 2), np.zeros((size + len(spots), 3))
        for n in names:
            for d in range(level[n] + 1):
                A[first[n] + d, first[n] + d] += 1.0 + 6.0 * d * d
        for q in spots:
            for n in use[q]:
                if n not in base:
                    continue
                i = int(np.linalg.norm(L[n] - N[q], axis=1).argmin())
                t = np.linspace(-1, 1, len(L[n]))
                a, c = max(i - 1, 0), min(i + 1, len(t) - 1)
                e = L[n][c] - L[n][a]  # the nearest place on the line, between its points too
                u = float(np.clip((N[q] - L[n][a]) @ e / (e @ e + 1e-12), 0, 1))
                tt = t[a] + u * (t[c] - t[a])
                x0 = base[n][a] + u * (base[n][c] - base[n][a])
                g = np.zeros(size + len(spots))
                g[first[n] : first[n] + level[n] + 1] = legendre.legvander(np.array([tt]), level[n])[0]
                g[where[q]] = -1
                A += tie * np.outer(g, g)
                b -= tie * np.outer(g, x0 * 1.0)
            A[where[q], where[q]] += 1e-3
            b[where[q]] += 1e-3 * N[q]
        z = np.linalg.solve(A, b)
        for n in names:
            t = np.linspace(-1, 1, len(base[n]))
            L[n] = base[n] + legendre.legvander(t, level[n]) @ z[first[n] : first[n] + level[n] + 1]
            if abs(base[n][0, 1]) < 1e-6:
                L[n][0, 1] = 0
            if abs(base[n][-1, 1]) < 1e-6:
                L[n][-1, 1] = 0
        for q in spots:
            mid = abs(N[q][1]) < 1e-6
            N[q] = z[where[q]].copy()
            if mid:
                N[q][1] = 0
    gaps = {}
    for q in spots:
        for n in use[q]:
            if n in base:
                d = float(np.linalg.norm(even(L[n], 1200) - N[q], axis=1).min())
                if d > 0.8:
                    gaps[f"{n} at {q}"] = round(d, 1)
    for n in [n for n in L if guess(n)]:  # helper lines go along with their ends
        X, ends = L[n], []
        for i in (0, -1):
            hit = min(((np.linalg.norm(np.asarray(nodes[q], float) - X[i]), q) for q in N if n in use.get(q, ())), default=(1e9, None))
            ends.append(N[hit[1]] - X[i] if hit[0] < 45 else np.zeros(3))
        t = np.linspace(0, 1, len(X))[:, None]
        L[n] = X + ends[0] * (1 - t) + ends[1] * t
    return L, {**nodes, **{q: p.tolist() for q, p in N.items()}}, gaps


def _sweep(P, h, free, ends=None, pin=1e4, keep=0.0):
    """The points where free is set are drawn anew as one calm sweep through the rest: least change of bend. ends: {index: place} are held"""
    n = len(P)
    D = np.diff(np.eye(n), 3, axis=0) / h**3
    w = np.where(free, keep, pin)
    Q = P.copy()
    for i, p in (ends or {}).items():
        w[i], Q[i] = pin * 100, p
    K = D.T @ D * 100.0**6 + np.eye(n) * 1e-7  # lengths in 100 mm
    A = K + np.diag(w)
    Y = np.linalg.solve(A, w[:, None] * Q + 1e-7 * Q)
    return Y, float(sum(((D @ Y) ** 2).sum(1)) * 100.0**6)


def anew(X, a, b, step=8.0, cut=500.0):
    """The stretch from a to b mm of a line without its small shape: hooks and waves shorter than cut mm go, the great sweep stays. Clicks give it its place afterwards"""
    X = np.asarray(X, float)
    s = edit.measure(X)
    n = int(np.clip(s[-1] / step, 24, 500))
    u = np.linspace(0, s[-1], n)
    P = np.stack([np.interp(u, s, c) for c in X.T], 1)
    free = (u > a) & (u < b)
    Y = _sweep(P, u[1], free, keep=(2 * np.pi * 100.0 / cut) ** 6)[0]
    for e, way in ((0, 1 - u / u[-1]), (-1, u / u[-1])):  # what ends on the middle of the car goes on doing so
        if abs(X[e, 1]) < 1e-6:
            Y[:, 1] -= Y[e, 1] * way**2
    return Y


def run_on(X, end, Y, tail, reach=320.0, step=10.0):
    """A line that fades out goes on the way it was going. It does not turn off to meet the next line at some corner.
    The last tail mm are drawn anew, and the end slides along Y to where the whole is calmest -> points, how far the end went (mm)"""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    X = X[::-1] if end == 0 else X
    s = edit.measure(X)
    n = int(np.clip(s[-1] / step, 24, 400))
    u = np.linspace(0, s[-1], n)
    P = np.stack([np.interp(u, s, c) for c in X.T], 1)
    free = u > max(s[-1] - tail, 0.25 * s[-1])
    t = edit.measure(Y)
    at0 = np.interp(edit.near(Y, X[-1])[2], np.arange(len(t)), t)
    best = None
    for off in np.arange(-reach, reach + 1, 10.0):
        at = at0 + off
        if at < 20 or at > t[-1] - 20:
            continue
        p = np.array([np.interp(at, t, c) for c in Y.T])
        Z, cost = _sweep(P, u[1], free, {n - 1: p})
        L = edit.measure(Z)
        cost += 0.02 * ((L[-1] - s[-1]) / 100) ** 2
        if best is None or cost < best[0]:
            best = cost, Z, off
    if best is None:
        return (X[::-1] if end == 0 else X), 0.0
    Z = even(best[1], len(X))
    return (Z[::-1] if end == 0 else Z), float(best[2])


def calm(X, cut=280.0, step=6.0, turn=13.0, span=90.0, rounds=14):
    """A line without bumps -> points, and where a bump was: [(mm along the line, mm high)].

    A bump leaves the line and comes back: the line runs on behind it as it ran before. A corner does not: behind it the line runs another way. So corners stay,
    with their own rounding, and everything between them is one calm sweep that lets a bump have no say. The ends stay where they are"""
    X = np.asarray(X, float)
    s = edit.measure(X)
    if len(X) < 8 or s[-1] < 3 * span / 2:
        return X.copy(), []
    n = int(np.clip(s[-1] / step, 24, 600))
    u = np.linspace(0, s[-1], n)
    P = np.stack([np.interp(u, s, c) for c in X.T], 1)
    h = u[1]
    # how much the way changes for good within a hand's breadth
    k = max(2, int(span / 2 / h))
    soft = P.copy()
    for _ in range(4):
        soft[1:-1] = (soft[:-2] + 2 * soft[1:-1] + soft[2:]) / 4
    way = np.gradient(soft, axis=0)
    way /= np.linalg.norm(way, axis=1)[:, None] + 1e-9
    lo, hi = np.clip(np.arange(n) - k, 0, n - 1), np.clip(np.arange(n) + k, 0, n - 1)
    bend = lambda a, b: np.degrees(np.arccos(np.clip((way[a] * way[b]).sum(1), -1, 1)))
    small = np.r_[0, np.cumsum(np.degrees(np.arccos(np.clip((way[1:] * way[:-1]).sum(1), -1, 1))))]
    far_lo, far_hi = np.clip(np.arange(n) - 2 * k, 0, n - 1), np.clip(np.arange(n) + 2 * k, 0, n - 1)
    net, full, wide = bend(lo, hi), small[hi] - small[lo] + 1e-9, bend(far_lo, far_hi)
    corner = (net > turn) & (net > 0.7 * full) & (wide > 0.75 * net)
    c = np.flatnonzero(corner)
    if len(c):
        around = np.zeros(n, bool)
        for i in c:
            around[max(0, i - k) : i + k + 1] = True
        corner = around
    D = np.diff(np.eye(n), 3, axis=0) / h**3
    free = np.array([corner[i : i + 4].any() for i in range(n - 3)])
    lam = np.where(free, 0.0, (cut / (2 * np.pi)) ** 6) + 1e3
    K = D.T @ (D * lam[:, None])
    w = np.ones(n)
    pin = np.zeros(n)
    pin[[0, -1]] = 200.0
    for _ in range(rounds):
        W = np.where(corner, 1.0, w)
        Y = np.linalg.solve(np.diag(W + pin) + K, (W + pin)[:, None] * P)
        r = np.linalg.norm(P - Y, axis=1)
        m = max(1.4826 * float(np.median(r[~corner])) if (~corner).any() else 0.0, 0.12)
        w = 1 / (1 + (r / (2.5 * m)) ** 2) ** 2
    Y += np.outer(1 - u / u[-1], P[0] - Y[0]) + np.outer(u / u[-1], P[-1] - Y[-1])
    r = np.where(corner, 0, np.linalg.norm(P - Y, axis=1))
    bumps, i = [], 0
    while i < n:
        if r[i] > 0.8:
            j = i
            while j < n and r[j] > 0.4:
                j += 1
            top = i + int(r[i:j].argmax())
            bumps.append((round(float(u[top])), round(float(r[top]), 1)))
            i = j
        i += 1
    return np.stack([np.interp(s, u, c) for c in Y.T], 1), bumps


def _in_steps(X, step=4.0):
    X = np.asarray(X, float)
    s = edit.measure(X)
    n = max(8, int(round(s[-1] / step)))
    u = np.linspace(0, s[-1], n + 1)
    return np.stack([np.interp(u, s, c) for c in X.T], 1), s, u


def fair(X, reach=90.0, most=0.8):
    """The same line without the small kinks no press ever made: waves shorter than about reach go, and no point moves by more than most mm, which no photo can see.

    Solving sheets and lines together leaves such kinks, each under a millimetre high, and yet light breaks on them by 5 or 10 degrees. Real corners are higher than most and stay"""
    X = np.asarray(X, float)
    if len(X) < 5 or edit.measure(X)[-1] < 30:
        return X.copy()
    P, s, u = _in_steps(X)
    front = [min(24, len(P) - 1) if abs(P[e, 1]) < 1e-6 and abs(P[0, 1] - P[-1, 1]) > 1 else 0 for e in (0, -1)]  # across the middle a line runs on as its own mirror image
    m = np.array([1, -1, 1])
    Q = np.vstack([P[1 : front[0] + 1][::-1] * m, P, P[-front[1] - 1 : -1][::-1] * m if front[1] else P[:0]])
    n, h = len(Q), u[1]
    lam = (reach / (2 * np.pi * h)) ** 6
    band = np.zeros((4, n))  # third differences squared, upper form
    c = np.array([-1.0, 3, -3, 1])
    for a in range(4):
        for b in range(a, 4):
            band[3 - (b - a), b : n - 3 + b] += lam * c[a] * c[b]
    pin = np.zeros(n)
    pin[[front[0], front[0] + len(P) - 1]] = 1e6
    w = np.ones(n)
    for _ in range(14):
        A = band.copy()
        A[3] += w + pin
        Y = solveh_banded(A, (w + pin)[:, None] * Q)
        off = np.linalg.norm(Y - Q, axis=1)
        if off.max() < 1.05 * most:
            break
        w *= np.maximum(1, off / most) ** 2
    go = (Y - Q)[front[0] : front[0] + len(P)]
    go[[0, -1]] = 0
    return X + np.stack([np.interp(s, u, c) for c in go.T], 1)


def sways(X, least=0.4, soft=8.0, step=5.0):
    """How far the way of a line turns to, back and to again: the smallest of three turns that follow each other, in degrees, and over how many mm. A straight line, a bow, an S and a round corner have none"""
    X = np.asarray(X, float)
    if len(X) < 5 or edit.measure(X)[-1] < 8 * step:
        return 0.0, 0.0, None
    from scipy.ndimage import gaussian_filter1d

    P, _, u = _in_steps(X, step)
    P = gaussian_filter1d(P, soft / u[1], axis=0, mode="nearest")
    T = np.diff(P, axis=0)[2:-2]
    if len(T) < 5:
        return 0.0, 0.0, None
    T /= np.linalg.norm(T, axis=1)[:, None] + 1e-12
    worst = (0.0, 0.0, None)
    for way in np.linalg.svd(T - T.mean(0))[2][:2]:  # the two directions it turns to most
        x = np.degrees(np.arcsin(np.clip(T @ way, -1, 1)))
        k = extremes(x, least)
        turn = np.abs(np.diff(x[k]))
        for j in range(len(turn) - 2):
            if turn[j : j + 3].min() > worst[0]:
                worst = float(turn[j : j + 3].min()), float((k[j + 3] - k[j]) * u[1]), P[k[j + 1] + 2]
    return worst


def extremes(x, least):
    """Places where a row of numbers turns round by more than least, its first and last included"""
    k, d, top, low = [0], 0, 0, 0
    for j in range(1, len(x)):
        top, low = j if x[j] > x[top] else top, j if x[j] < x[low] else low
        if d >= 0 and x[top] - x[j] > least:
            if d == 0:
                k = [low] if low < top and x[top] - x[low] > least else [0]
            if k[-1] != top:
                k.append(top)
            d, low = -1, j
        elif d <= 0 and x[j] - x[low] > least:
            if d == 0:
                k = [top] if top < low and x[top] - x[low] > least else [0]
            if k[-1] != low:
                k.append(low)
            d, top = 1, j
    if d:
        k.append(top if d > 0 else low)
    return np.array(k)


CALM = 0.5  # degrees a line sways by that has nothing to be pulled out of it


@kept
def taut(X, most=1.0, ends=None, step=5.0, rounds=900):
    """The same line with as few changes of its bend as will do: straight runs and even bows, like a string that is pulled taut in a tube of `most` mm round what was read.

    A photo tells a line to a mm or two, and what a line wriggles by inside of that nobody has seen. Every car line is a straight one with a little bow in it. So of all lines within the tube the one is
    taken whose bend changes at the fewest places (l1 trend filter of Kim, Koh, Boyd and Gorinevsky, third differences, solved by ADMM). A real corner or a real S is higher than the tube and stays.
    ends: two points the line goes to instead of its own, or None for one that stays"""
    X = np.asarray(X, float)
    if len(X) < 5 or edit.measure(X)[-1] < 6 * step or most <= 0:
        go = np.zeros((2, 3)) if ends is None else np.array([0 * X[0] if p is None else np.asarray(p, float) - X[e] for e, p in zip((0, -1), ends)])
        t = (edit.measure(X) / max(edit.measure(X)[-1], 1e-9))[:, None]
        return X + (1 - t) * go[0] + t * go[1]
    P, s, u = _in_steps(X, max(step, edit.measure(X)[-1] / 320))
    n, h = len(P), u[1]
    tube = np.full(n, float(most))
    front = [min(60, n - 1) if abs(P[e, 1]) < 1e-6 and abs(P[0, 1] - P[-1, 1]) > 1 else 0 for e in (0, -1)]  # across the middle a line runs on as its own mirror image
    if ends is not None:
        for e, p in zip((0, -1), ends):
            if p is not None:
                go = np.asarray(p, float) - P[e]
                near = np.abs(u - u[e])
                P = P + np.clip(1 - near / 90.0, 0, 1)[:, None] ** 2 * go
    for e, over, p in zip((0, -1), front, (None, None) if ends is None else ends):
        if not over or p is not None:  # on the middle of the car a line does not end
            tube[e] = 1e-3
    m = np.array([1, -1, 1])
    Q = np.vstack([P[1 : front[0] + 1][::-1] * m, P, P[-front[1] - 1 : -1][::-1] * m if front[1] else P[:0]])
    tube = np.r_[tube[1 : front[0] + 1][::-1], tube, tube[-front[1] - 1 : -1][::-1] if front[1] else tube[:0]][:, None]
    n = len(Q)
    middle, size = Q.mean(0), float(most)
    Q, tube, rho = (Q - middle) / size, tube / size, 50.0
    c = np.array([-1.0, 3, -3, 1])
    D = lambda Y: Y[3:] - Y[:-3] + 3 * (Y[1:-2] - Y[2:-1])

    def back(z):
        out = np.zeros((n, z.shape[1]))
        out[:-3] -= z
        out[1:-2] += 3 * z
        out[2:-1] -= 3 * z
        out[3:] += z
        return out

    band = np.zeros((4, n))  # 1 + rho D'D, upper form
    for a in range(4):
        for b in range(a, 4):
            band[3 - (b - a), b : n - 3 + b] += rho * c[a] * c[b]
    band[3] += 1.0
    from scipy.linalg import cholesky_banded, get_lapack_funcs

    F = np.asfortranarray(cholesky_banded(band))
    (through,) = get_lapack_funcs(("pbtrs",), (F,))
    z = D(Q)
    y, w, v = np.zeros_like(z), np.zeros_like(Q), Q.copy()
    for turn in range(rounds):
        Y = through(F, np.asfortranarray(v - w + rho * back(z - y)), overwrite_b=True)[0]
        d = D(Y)
        q = d + y
        r = np.sqrt(np.einsum("ij,ij->i", q, q))[:, None]
        z = q * np.maximum(1 - 1 / (rho * np.maximum(r, 1e-12)), 0)
        y = q - z
        q = Y + w - Q
        r = np.sqrt(np.einsum("ij,ij->i", q, q))[:, None]
        v = Q + q * np.minimum(1, tube / np.maximum(r, 1e-12))
        w = Y + w - v
        if turn % 50 == 49 and np.abs(Y - v).max() < 0.01 and np.abs(d - z).max() < 1e-4:
            break
    Y = (Y * size + middle)[front[0] : front[0] + len(P)]
    for e, over, p in zip((0, -1), front, (None, None) if ends is None else ends):
        if not over or p is not None:
            Y[e] = P[e]
        else:
            Y[e, 1] = 0.0
    go = Y - _in_steps(X, max(step, edit.measure(X)[-1] / 320))[0]
    return X + np.stack([np.interp(s, u, c_) for c_ in go.T], 1)


def carried(X0, X, most=1.0, ends=None, wave=160.0):
    """The drawn line, moved as calmly as will do. What a line is moved by on its way into the metal is known at the points of the net, and each of those is off by half a mm in its own way. Taken point by
    point the best drawing comes back as a worm. So the drawing keeps its form and only the move is fitted: a shift, a lean, a bow and so on, until all of it lies within `most` mm, but no wave shorter
    than twice `wave`. ends: see taut. X0 and X hold the same points. None if no calm move comes near"""
    X0, X = np.asarray(X0, float), np.asarray(X, float)
    s = edit.measure(X0)
    t, D = s / max(s[-1], 1e-9), X - X0
    for e, p in zip((0, -1), (None, None) if ends is None else ends):
        if p is not None:
            D[e] = np.asarray(p, float) - X0[e]
    level = [abs(X0[e, 1]) < 1e-6 and abs(X0[0, 1] - X0[-1, 1]) > 1 for e in (0, -1)]  # over the middle of the car it goes on as its own mirror image
    u = t if level[0] else 1 - t if level[1] else 2 * t - 1
    w = np.sqrt(np.gradient(s)) + 1e-9
    w = w / w.max()
    w[[0, -1]] = 300.0
    top = max(2, int(s[-1] / wave))
    out = D
    for k in range(1, top + 1):
        go = np.zeros_like(D)
        for c in range(3):
            if any(level):
                A = np.stack([u ** (2 * i + (1 if c == 1 else 0)) for i in range(k + 1)], 1)
            else:
                A = np.polynomial.chebyshev.chebvander(u, k)
            go[:, c] = A @ np.linalg.lstsq(A * w[:, None], D[:, c] * w, rcond=None)[0]
        out = go
        if np.linalg.norm(D - go, axis=1).max() <= most:
            break
    if np.linalg.norm(D - out, axis=1).max() > 3 * most:  # not one calm move: something along it was laid anew, and it has to stay there
        return None
    go = D[[0, -1]] - out[[0, -1]]
    return X0 + out + (1 - t)[:, None] * go[0] + t[:, None] * go[1]


def strung(C, names, most=1.0, corner=25.0, near=1.5, pins=(), drawn=None):
    """Every line of a drawing taut, see taut. Lines that go on into each other are one string, so there is no corner at a door gap where the car has none. What ends on another line goes along with it.
    pins: places that are told by a number, like Belt@x=-300. What ends within 4 mm of one goes there, or it would slip away from it a little in every round.
    drawn: {line: points} as they were before the metal moved them. A line that still has the same points keeps that form and is only carried along, see carried.
    C is changed in place -> what each line swayed by before and after, degrees"""
    pin = lambda p: next((np.asarray(q, float) for q in pins if np.linalg.norm(np.asarray(q, float) - p) < 4.0), None)
    names = [n for n in names if n in C and len(C[n]) > 1]
    was = {n: np.asarray(C[n], float).copy() for n in names}
    ends = [(n, e) for n in names for e in (0, -1)]
    at = np.array([was[n][e] for n, e in ends]) if ends else np.zeros((0, 3))
    long_ = {n: edit.measure(was[n])[-1] for n in names}

    def way(n, e):
        X = was[n] if e == 0 else was[n][::-1]
        d = X[min(int(np.searchsorted(edit.measure(X), min(40.0, 0.5 * long_[n]))), len(X) - 1)] - X[0]
        return d / (np.linalg.norm(d) + 1e-9)

    meet = []
    for i, (n, e) in enumerate(ends):
        if long_[n] < 24 or abs(at[i, 1]) < 0.05 or pin(at[i]) is not None:
            continue
        for j in range(i + 1, len(ends)):
            o, f = ends[j]
            if o != n and long_[o] >= 24 and np.linalg.norm(at[i] - at[j]) < near:
                a = float(np.degrees(np.arccos(np.clip(-way(n, e) @ way(o, f), -1, 1))))
                if a < corner:
                    meet.append((a, (n, e), (o, f)))
    goes = {}
    for _, a, b in sorted(meet):
        if a not in goes and b not in goes:
            goes[a], goes[b] = b, a
    strings, seen = [], set()
    for n in sorted(names, key=lambda k: ((k, 0) in goes and (k, -1) in goes, -long_[k])):
        if n in seen:
            continue
        chain, here = [], (n, 0 if (n, 0) not in goes else -1)
        while here and here[0] not in seen:
            seen.add(here[0])
            chain.append(here)
            here = goes.get((here[0], -1 if here[1] == 0 else 0))
        strings.append(chain)
    owner = {n: i for i, chain in enumerate(strings) for n, _ in chain}

    def rests(p, mine):
        """The line in whose middle a point lies -> its name and where"""
        best = None
        for n in names:
            if n in mine or long_[n] < 24:
                continue
            i = int(np.linalg.norm(was[n] - p, axis=1).argmin())
            a, b = was[n][max(i - 1, 0) : i + 1], was[n][i : i + 2]
            d = min((edit.near(x, p)[1] for x in (a, b) if len(x) > 1), default=9e9)
            s = edit.measure(was[n])
            if d < near and near < s[i] < s[-1] - near and (best is None or d < best[0]):
                best = d, n, s[i] / s[-1]
        return best and best[1:]

    tips = [((c[0][0], c[0][1]), (c[-1][0], -1 if c[-1][1] == 0 else 0)) for c in strings]
    on = [[rests(was[n][e], {k for k, _ in strings[i]}) for n, e in two] for i, two in enumerate(tips)]
    left, done, moved = sorted(range(len(strings)), key=lambda i: -sum(long_[n] for n, _ in strings[i])), set(), {}
    while left:
        i = next((i for i in left if all(r is None or owner[r[0]] in done for r in on[i])), left[0])
        left.remove(i)
        goal = []
        for (n, e), r in zip(tips[i], on[i]):
            p, known = was[n][e], next((q for o, q in moved.values() if np.linalg.norm(o - was[n][e]) < near), None)
            if (held := pin(p)) is not None:
                goal.append(held)
                continue
            goal.append(edit.at(C[r[0]], r[1]) + (p - edit.at(was[r[0]], r[1])) if r and owner[r[0]] in done else known)
        whole, cut = [], [0]
        for n, e in strings[i]:
            X = was[n] if e == 0 else was[n][::-1]
            whole.append(X if not whole else X[1:])
            cut.append(cut[-1] + len(X) - (1 if len(whole) > 1 else 0))
        cut = [0] + [c - 1 for c in cut[1:]]
        X = np.vstack(whole)
        like = [drawn.get(n) if drawn else None for n, _ in strings[i]]
        if all(L is not None and len(L) == len(was[n]) for L, (n, _) in zip(like, strings[i])):
            like = [np.asarray(L, float)[:: 1 if e == 0 else -1] for L, (_, e) in zip(like, strings[i])]
            Y = carried(np.vstack([L if not k else L[1:] for k, L in enumerate(like)]), X, most, goal)
        else:
            Y = carried(X, X, most, goal) if len(X) > 4 and sways(X)[0] < CALM else None  # it is as simple as it can be. Made of runs and bows it would only get corners
        Y = taut(X, most, goal) if Y is None else Y
        for (n, e), a, b in zip(strings[i], cut[:-1], cut[1:]):
            C[n] = Y[a : b + 1] if e == 0 else Y[a : b + 1][::-1]
            for f in (0, -1):
                moved.setdefault((n, f), (was[n][f], C[n][f]))
        done.add(i)
    return {n: (round(sways(was[n])[0], 1), round(sways(C[n])[0], 1)) for n in names}


def _wriggle(P, u=None):
    """Degrees a way turns to and fro on top of what it turns in all. 0 for a straight stretch, a bow or a round corner"""
    P = np.vstack([P[:1], (P[:-2] + 2 * P[1:-1] + P[2:]) / 4, P[-1:]])
    way = np.diff(P, axis=0)
    way /= np.linalg.norm(way, axis=1)[:, None] + 1e-9
    k = min(3, len(way) // 3)
    a, b = way[:k].mean(0), way[-k:].mean(0)
    turn = np.degrees(2 * np.arcsin(np.clip(np.linalg.norm(np.diff(way, axis=0), axis=1) / 2, 0, 1))).sum()
    return turn - np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9), -1, 1)))


def turn_breaks(C, folds, corner=25.0, most=10.0):
    """A crease does not stop at a door gap: the panel behind it was pressed to carry it on, so both ends turn alike there. -> pairs of lines that go on into each other and are asked to turn by unlike angles"""
    ends = []
    for n, X in sorted(C.items()):
        f = next((f for k, f in reversed(list(folds.items())) if isinstance(f, dict) and f.get("turn_deg") is not None and fnmatchcase(n, k)), None)
        X, deg = np.asarray(X, float), np.atleast_1d(np.asarray(f["turn_deg"] if f else [], float))
        if len(X) > 2 and len(deg) and edit.measure(X)[-1] > 24:
            for e, Y in ((0, X), (-1, X[::-1])):
                way = Y[int(np.searchsorted(edit.measure(Y), 24))] - Y[0]
                ends.append((n, Y[0], way / np.linalg.norm(way), float(deg[e])))
    out = []
    for i, (n, p, a, t) in enumerate(ends):
        for m, q, b, w in ends[i + 1 :]:
            if m != n and np.linalg.norm(p - q) < 8 and -a @ b > np.cos(np.radians(corner)) and abs(t - w) > most:
                out.append(dict(lines=[n, m], deg=[round(t, 1), round(w, 1)], at_mm=np.round(p).astype(int).tolist()))
    return out


def run_on(C, names, corner=40.0, calm=4.0, most=(4.0, 9.0), drawn=None):
    """Lines that go on into each other go on as one. -> what was found at each joint, the lines themselves are changed in place

    Each line was read and solved for itself and then pulled to the common point, so near it both swerve: the light and the gap make a little hook there, which is what looks nibbled.
    The way each line takes a bit farther off is well known from its whole length. The stretch around the joint is laid anew between these two ways, as short as will do,
    and no point leaves its place by more than most mm: the second number holds where the two swerve by more than 25 degrees, because there the common point itself is wrong.
    Two lines that meet at more than corner degrees make a corner and stay as they are. drawn: {line: points} as they were drawn. What turned there as much in the drawing is a corner that was meant"""
    ends = [(n, e) for n in names if n in C and len(C[n]) > 2 and edit.measure(np.asarray(C[n], float))[-1] > 24 for e in (0, -1)]
    if len(ends) < 2:
        return []
    at = np.array([C[n][e] for n, e in ends], float)
    steps = {}
    for n, e in ends:
        X = np.asarray(C[n], float)
        steps[n, e] = _in_steps(X[::-1] if e == 0 else X, 3.0)[0][::-1]  # from the joint into the line
    far = lambda Y: Y[min(len(Y) - 1, 18)] - Y[min(len(Y) // 3, 7)]  # its way from 20 to 55 mm off, beyond the swerve
    meet = []
    for i, (n, e) in enumerate(ends):
        if abs(at[i, 1]) < 0.05:  # on the middle of the car the other side is its own mirror image
            continue
        for j in np.flatnonzero(np.linalg.norm(at[i + 1 :] - at[i], axis=1) < 1.5) + i + 1:
            m, f = ends[j]
            if m != n:
                a, b = far(steps[n, e]), far(steps[m, f])
                meet.append((float(np.degrees(np.arccos(np.clip(-a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1)))), (n, e), (m, f)))
    told, taken = [], set()
    for angle, one, two in sorted(meet):
        if angle > corner or one in taken or two in taken:
            continue
        taken |= {one, two}
        A, B = steps[one][::-1], steps[two]
        P = np.vstack([A, B[1:]])
        o, best = len(A) - 1, None
        around = lambda Q, r: _wriggle(Q[max(0, o - r - 8) : o + r + 9])
        first = around(P, 12)
        if drawn and all(n in drawn and len(drawn[n]) > 2 for n, _ in (one, two)):
            way = [_in_steps((lambda X, e: X[::-1] if e == 0 else X)(np.asarray(drawn[n], float), e), 3.0)[0] for n, e in (one, two)]
            if np.linalg.norm(way[0][-1] - way[1][-1]) < 1.5 and first < _wriggle(np.vstack([way[0][-21:], way[1][::-1][1:21]])) + calm:
                continue
        if first > calm:
            for r in (4, 6, 9, 13, 18, 25, 32):  # steps of 3 mm on either side
                i, j = o - r, o + r
                if i < 3 or j > len(P) - 4:
                    break
                a, b = P[i] - P[i - 3], P[j + 3] - P[j]
                size = np.linalg.norm(P[j] - P[i])
                a, b = a / np.linalg.norm(a) * size, b / np.linalg.norm(b) * size
                t = np.linspace(0, 1, 2 * r + 1)[:, None]
                Q = P.copy()
                Q[i : j + 1] = (2 * t**3 - 3 * t**2 + 1) * P[i] + (t**3 - 2 * t**2 + t) * a + (3 * t**2 - 2 * t**3) * P[j] + (t**3 - t**2) * b
                went = max(edit.near(P[max(0, i - 3) : j + 4], p)[1] for p in Q[i : j + 1])
                left = around(Q, max(r, 12))
                if went < most[int(first > 25)] and (best is None or left < 0.7 * best[0]):
                    best = left, r, Q, went
                if best and best[0] < calm:
                    break
        told.append(dict(lines=[f"{n}@{'start' if e == 0 else 'end'}" for n, e in (one, two)], at_mm=P[o].round().astype(int).tolist(), angle=round(angle, 1), swerve=round(first, 1), left=round(best[0] if best else first, 1), moved_mm=round(best[3], 1) if best else 0.0))
        if best is None or best[0] > 0.8 * first:
            told[-1].update(left=told[-1]["swerve"], moved_mm=0.0)
            continue
        r, Q = best[1], best[2]
        k = o - r + int(np.linalg.norm(Q[o - r : o + r + 1] - P[o], axis=1).argmin())  # the joint is where the new way passes the old one
        for (n, e), piece in ((one, Q[: k + 1]), (two, Q[k:][::-1])):
            X = np.asarray(C[n], float)
            X = X[::-1] if e == 0 else X  # the joint is at its end now
            s = edit.measure(X)
            keep = X[s < s[-1] - 3 * r - 1.5]
            new = piece[-(r + (k - o if (n, e) == one else o - k)) - 1 :]
            X = np.vstack([keep, new])
            C[n] = X[::-1] if e == 0 else X
        for n, e in ends:  # whatever else ends here comes along
            if (n, e) not in (one, two) and np.linalg.norm(C[n][e] - P[o]) < 1.5:
                C[n] = edit.pull(np.asarray(C[n], float), e, Q[k], 60)
        for n, e in (one, two):
            X = np.asarray(C[n], float)
            for f in (0, -1):
                steps[n, f] = _in_steps(X[::-1] if f == 0 else X, 3.0)[0][::-1]
    return sorted(told, key=lambda r: -r["swerve"])


def kink(X, span=20.0):
    """-> degrees by which the way breaks at one place compared to how it bends around there, and that place. A calm line and a round corner have next to none"""
    P, _, u = _in_steps(X)
    way = np.diff(P, axis=0)
    turn = np.diff(way / (np.linalg.norm(way, axis=1)[:, None] + 1e-9), axis=0)
    k = max(2, int(round(span / u[1])))
    if len(turn) < 2 * k + 1:
        return 0.0, P[0]
    mean = np.stack([np.convolve(c, np.ones(2 * k + 1) / (2 * k + 1), "same") for c in turn.T], 1)
    off = np.degrees(np.linalg.norm(turn - mean, axis=1))
    off[:k] = off[-k:] = 0
    i = int(off.argmax())
    return float(off[i]), P[i + 1]
