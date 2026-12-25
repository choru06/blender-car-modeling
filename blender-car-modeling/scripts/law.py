"""A drawn line is a rule, not a row of points: a straight run, one calm bow, or two of them with one rounded corner in between.

Whatever comes in (clicks, traced edges, points moved by another tool) goes out as the simplest such rule that stays within the tolerance."""

from math import comb
import numpy as np
import edit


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
