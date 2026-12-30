"""Line editing by command, for an agent: say what a line has to do, get numbers back. No handles, no polygons."""

from fnmatch import fnmatchcase
import numpy as np
from scipy.spatial import cKDTree

from quality import check

OPS = {
    "connect": {"line", "to", "how", "up_to_mm"}, "move": {"line", "by_mm", "at", "reach_mm"}, "through": {"line", "point_mm", "reach_mm"}, "trim": {"line", "to"},
    "smooth": {"line", "points"}, "offset": {"line", "name", "by_mm"}, "set": {"line", "points_mm"}, "remove": {"line"}, "form": {"lines", "trust", "most_mm", "seen_along", "points_mm", "bends", "one_way"}, "open": {"line", "from", "to_mm"},
}  # fmt: skip


MIRROR = np.array([1.0, -1.0, 1.0])


def measure(X):
    X = np.asarray(X, float)
    d = X[1:] - X[:-1]
    out = np.zeros(len(X))
    np.cumsum(np.sqrt(np.einsum("ij,ij->i", d, d)), out=out[1:])
    return out


def near(X, p):
    X = np.asarray(X, float)
    a = X[:-1]
    d = X[1:] - a
    u = np.einsum("ij,ij->i", p - a, d) / (np.einsum("ij,ij->i", d, d) + 1e-9)
    u = np.minimum(np.maximum(u, 0.0), 1.0)
    q = a + u[:, None] * d
    g = q - p
    g = np.einsum("ij,ij->i", g, g)
    i = int(g.argmin())
    return q[i], float(np.sqrt(g[i])), i + u[i]


def nears(X, P):
    """near, for many places at once"""
    X, P = np.asarray(X, float), np.asarray(P, float)
    a, d = X[:-1], X[1:] - X[:-1]
    v = P[:, None] - a
    u = np.clip(np.einsum("pij,ij->pi", v, d) / (np.einsum("ij,ij->i", d, d) + 1e-9), 0, 1)
    v -= u[..., None] * d
    g = np.einsum("pij,pij->pi", v, v)
    i = g.argmin(1)
    k = np.arange(len(P))
    return P - v[k, i], np.sqrt(g[k, i]), i + u[k, i]


def share(X, i):
    s = measure(X)
    return float(np.interp(i, np.arange(len(X)), s) / max(s[-1], 1e-9))


def at(X, t):
    s = measure(X)
    return np.array([np.interp(t * s[-1], s, c) for c in X.T])


def end_of(text, C):
    name, _, side = str(text).partition("@")
    check(name in C, f"No line named {name}")
    check(side in ("start", "end"), f"{text}: write {name}@start or {name}@end")
    return name, 0 if side == "start" else -1


def pull(X, end, p, reach=None):
    s = measure(X)
    d = s if end == 0 else s[-1] - s
    w = np.clip(1 - d / (reach or s[-1]), 0, 1)
    return X + (w * w * (3 - 2 * w))[:, None] * (np.asarray(p, float) - X[end])


def extend(X, end, p, into=None):
    """Go on in the direction the line has, and land on the point without a kink"""
    Y = X if end == -1 else X[::-1]
    s = measure(Y)
    back = np.array([np.interp(max(0, s[-1] - max(12.0, 0.06 * s[-1])), s, c) for c in Y.T])
    a, L = Y[-1], np.linalg.norm(p - Y[-1])
    u = (a - back) / (np.linalg.norm(a - back) + 1e-9)
    v = (p - a) / (L + 1e-9)
    if into is not None:  # meets the other line's end along that line
        v = into
    if u @ (p - a) < 0.2 * L:  # the point lies beside or behind: turning would make a hook
        u = (p - a) / (L + 1e-9)
    t = np.linspace(0, 1, max(6, int(L / 5)))[1:, None]
    H = (2 * t**3 - 3 * t**2 + 1) * a + (t**3 - 2 * t**2 + t) * u * L + (3 * t**2 - 2 * t**3) * p + (t**3 - t**2) * v * L
    Y = np.vstack([Y, H])
    return Y if end == -1 else Y[::-1]


def opened(A, B, end, to):
    """Two lines that run into a needle, held at least so far apart at that end: each gives way by half, and further along, where they are that wide apart by themselves, nothing moves"""

    def way(X, Y):
        foot = np.array([near(Y, p)[0] for p in X])
        gap = X - foot
        w = np.linalg.norm(gap, axis=1)
        s = measure(X)
        s = s if np.linalg.norm(X[0] - A[end]) < np.linalg.norm(X[-1] - A[end]) else s[-1] - s
        order = np.argsort(s)
        wide = np.flatnonzero(w[order] > 2.2 * to)
        reach = s[order][wide[0]] if len(wide) else s.max()
        lack, ease = to - w, np.clip((reach - s) / (0.6 * reach + 1e-9), 0, 1)
        give = 0.5 * (lack + np.sqrt(lack**2 + (0.4 * to) ** 2)) * ease**2 * (3 - 2 * ease)
        k = max(3, len(X) // 20)  # one calm way out, not one for every point
        soft = np.stack([np.convolve(np.pad(c, k, "edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid") for c in (gap / np.maximum(w, 1e-6)[:, None]).T], 1)
        return X + (give / 2 / np.maximum(np.linalg.norm(soft, axis=1), 1e-6))[:, None] * soft

    return way(A, B), way(B, A)


def resample(X):
    s = measure(X)
    return np.stack([np.interp(np.linspace(0, s[-1], max(len(X), 24)), s, c) for c in X.T], 1)


def one_form(C, o, nodes):
    """Side windows, their frames and the edge of the roof lie in one calm form, and photos from the side cannot see it when one of the lines lies some cm too deep.
    A gentle form is laid through all of them together and each line goes on to it, straight in or out, as it was seen.
    trust: lines the form follows most and that stay. A line that runs on beyond the others keeps the way it was drawn there.
    seen_along: the way the photo looks that shows these lines best, in the drawn half. Points move along it, so they stay where that photo has them. Without it straight in or out.
    points_mm: places the form is known to pass, read off another photo, as the outline of a tailgate in a photo from the side. bends: 4 for a face that turns away faster towards its ends, like a tailgate or a bumper,
    one_way: true for a sheet that bulges everywhere and never bends back, which is what a pressed sheet between two creases does"""
    stay = [n for n in C if any(fnmatchcase(n, p) for p in o.get("trust", ()))]
    names = [*[n for n in C if n not in stay and any(fnmatchcase(n, p) for p in o["lines"])], *stay]
    check(len(names) >= 3, "form needs three or more lines")
    X = {n: resample(C[n]) for n in names}
    pick = {n: P[np.linspace(0, len(P) - 1, 40).astype(int)] for n, P in X.items()}
    P = np.concatenate([pick[n] for n in names])
    w = np.concatenate([np.full(40, 4.0 if n in stay else 1.0) for n in names])
    known, bends = np.asarray(o.get("points_mm") or np.zeros((0, 3)), float).reshape(-1, 3), int(o.get("bends", 3))
    check(bends in (3, 4), "form: bends is 3 or 4")
    if len(known):
        P, w = np.vstack([P, known]), np.r_[w, np.full(len(known), max(4.0, 80 / len(known)))]
    _, _, V = np.linalg.svd(P - P.mean(0), full_matrices=False)
    axis = int(np.argmax(np.abs(V[2] if o.get("seen_along") is None else o["seen_along"])))
    if axis != 1 and np.abs(P[:, 1]).min() < 2:  # a rear window or a windscreen goes on across the middle
        P, w = np.vstack([P, P * MIRROR]), np.r_[w, w]
    ray = np.eye(3)[axis] if o.get("seen_along") is None else np.asarray(o["seen_along"], float)
    check(ray.shape == (3,) and abs(ray @ V[2]) > 0.4 * np.linalg.norm(ray), "form: seen_along is a way [x, y, z] that looks on to the form, not along it")
    ray = ray / ray[axis]
    a, b = (i for i in range(3) if i != axis)
    mid, size = P.mean(0), np.maximum(np.ptp(P, axis=0) / 2, 1.0)

    def terms(Q):
        x, y = (Q[:, a] - mid[a]) / size[a], (Q[:, b] - mid[b]) / size[b]
        return np.stack([1 + 0 * x, x, y, x * x, x * y, y * y, x * x * y, x**3, *((x**4, y**3, x * x * y * y) if bends == 4 else ())], 1)

    out, stiff = 1.0 if axis == 2 else np.sign(mid[axis]) or 1.0, np.zeros((0, terms(P[:1]).shape[1]))
    if o.get("one_way"):  # how much the form bends at places all over it, in four directions, in mm over half of its size
        G = np.array([[p, q] for p in np.linspace(-1, 1, 9) for q in np.linspace(-1, 1, 9)])
        G = G[cKDTree((P[:, [a, b]] - mid[[a, b]]) / size[[a, b]]).query(G)[0] < 0.45]
        flat = np.zeros((len(G), 3))
        rows = []
        for way in np.array([[1, 0], [0, 1], [0.7, 0.7], [0.7, -0.7]]):
            T = [np.zeros_like(flat) for _ in range(3)]
            for t, s in zip(T, (-0.1, 0, 0.1)):
                t[:, [a, b]] = mid[[a, b]] + (G + s * way) * size[[a, b]]
            rows.append((terms(T[0]) - 2 * terms(T[1]) + terms(T[2])) / 0.01)
        stiff = np.concatenate(rows)

    k, bad = w.copy(), np.zeros(len(stiff), bool)
    for _ in range(25 if not len(stiff) else 60):
        A = np.vstack([terms(P) * k[:, None], stiff[bad] * 3.0])
        c = np.linalg.lstsq(A, np.r_[P[:, axis] * k, np.zeros(bad.sum())], rcond=None)[0]
        bad |= out * (stiff @ c) > 0.05  # there it would bend back. It may be flat instead
        left = P[:, axis] - terms(P) @ c
        k = w / np.sqrt(np.maximum(np.abs(left), 1.5))
    most, went = float(o.get("most_mm", 40)), {}
    before = {n: Q.copy() for n, Q in X.items()}
    names = [n for n in names if n not in stay]
    for n in names:
        d = np.zeros(len(X[n]))
        for _ in range(12):
            Q = X[n] + d[:, None] * ray
            d += terms(Q) @ c - Q[:, axis]
        far = cKDTree(np.concatenate([Q for m, Q in before.items() if m != n])).query(before[n])[0]
        s = measure(before[n])
        held = far < max(60.0, 1.5 * float(np.median(far)))  # a form knows nothing where none of its lines run. There a line keeps the way it was drawn, moved as far as at the last place that is known
        if held.any() and not held.all():
            d = np.where(held, d, np.interp(s, s[held], d[held]))
        t = np.clip((300 - far) / 180, 0, 1)
        d = most * np.tanh(d / most) * t * t * (3 - 2 * t)
        for e, run in ((0, s), (-1, s[-1] - s)):  # an end on a line that stays, stays
            if any(near(C[m], before[n][e])[1] < 6 for m in stay):
                t = np.clip(run / 90, 0, 1)
                d = d * t * t * (3 - 2 * t)
        middle = np.abs(before[n][:, 1]) < 1
        X[n] += d[:, None] * ray
        X[n][middle, 1] = before[n][middle, 1]
        went[n] = round(float(np.abs(d).max()), 1)
    for m, Q in C.items():  # what ended on one of them still does
        for e in (0, -1):
            if m in names:
                continue
            for n in names:
                _, g, i = near(before[n], Q[e])
                if g < 1.0:
                    C[m] = pull(C[m], e, at(X[n], share(before[n], i)))
                    break
    for m, p in (nodes or {}).items():
        if isinstance(p, (str, dict)):
            continue
        for n in names:
            _, g, i = near(before[n], np.asarray(p, float))
            if g < 1.0:
                nodes[m] = at(X[n], share(before[n], i)).tolist()
                break
    ends = [(n, e, before[n][e]) for n in names for e in (0, -1)]
    for i, (n, e, p) in enumerate(ends):  # ends that met still meet
        for m, f, q in ends[:i]:
            if np.linalg.norm(p - q) < 1.0:
                both = (X[n][e] + X[m][f]) / 2  # each comes half of the way and brings its neighbours along, or a nick is left at the end
                X[n], X[m] = pull(X[n], e, both, 160), pull(X[m], f, both, 160)
    C.update(X)
    return went


def apply(C, ops, nodes=None):
    """Changes C in place. Ends and nodes that sat on a changed line stay on it."""
    rows, nodes = [], nodes if nodes is not None else {}
    for k, o in enumerate(ops):
        op = o.get("op")
        check(op in OPS, f"edit {k + 1}: op is one of " + ", ".join(sorted(OPS)))
        extra = set(o) - OPS[op] - {"op", "why"}
        check(not extra, f"edit {k + 1}: {op} does not know " + ", ".join(sorted(extra)))
        if op == "open":
            a, e = end_of(o["line"], C)
            b, to = str(o["from"]), float(o["to_mm"])
            check(b in C and b != a, f"edit {k + 1}: open needs the other line of the strip in from")
            check(3 <= to <= 90, f"edit {k + 1}: to_mm from 3 to 90. More than one row of squares is another strip")
            new = opened(C[a], C[b], e, to)
            for n, X in zip((a, b), new):
                rows += [dict(r, edit=k + 1, op=op) for r in apply(C, [dict(op="set", line=n, points_mm=X.tolist())], nodes)]
            continue
        if op == "form":
            rows += [dict(edit=k + 1, op=op, line=n, moved_mm=mm) for n, mm in one_form(C, o, nodes).items()]
            continue
        name = str(o["line"]).partition("@")[0]
        check(name in C or op == "set", f"edit {k + 1}: no line named {name}")
        old = C.get(name)
        ties = []
        if old is not None and op in ("move", "through", "smooth", "set"):
            for n, X in C.items():
                for e in (0, -1):
                    q, g, i = near(old, X[e])
                    if n != name and g < 1.0:
                        ties.append(("end", n, e, share(old, i)))
            for n, p in nodes.items():
                if isinstance(p, (str, dict)):  # named by its line, so it moves by itself
                    continue
                q, g, i = near(old, np.asarray(p, float))
                if g < 1.0:
                    ties.append(("node", n, None, share(old, i)))
        how = op
        if op == "connect":
            _, e = end_of(o["line"], C)
            X, into = C[name], None
            if isinstance(o["to"], str) and "@" in o["to"]:
                m, f = end_of(o["to"], C)
                Y = C[m] if f == 0 else C[m][::-1]
                Y = min((Y, Y * MIRROR), key=lambda Z: np.linalg.norm(Z[0] - X[e]))  # a one-sided line may sit on the other half
                p = Y[0]
                into = Y[min(3, len(Y) - 1)] - Y[0]
                into = into / (np.linalg.norm(into) + 1e-9)
                if into @ (p - X[e]) < 0.5 * np.linalg.norm(p - X[e]):
                    into = None
            elif isinstance(o["to"], str):
                check(o["to"] in C, f"edit {k + 1}: no line named {o['to']}")
                Y = min((C[o["to"]], C[o["to"]] * MIRROR), key=lambda Z: near(Z, X[e])[1])
                p = near(Y, X[e])[0]
                if o.get("how", "auto") != "pull":  # where the line would arrive by itself
                    s = measure(X)
                    b = X[np.searchsorted(s, min(s[-1], max(12, 0.06 * s[-1])))] if e == 0 else X[np.searchsorted(s, max(0, s[-1] - max(12, 0.06 * s[-1])))]
                    u = (X[e] - b) / (np.linalg.norm(X[e] - b) + 1e-9)
                    r = Y - X[e]
                    L = r @ u
                    miss = np.linalg.norm(r - L[:, None] * u, axis=1)
                    g = np.linalg.norm(p - X[e])
                    good = (L > 0) & (L < 2.2 * g + 5) & (miss < 0.6 * L + 2)
                    if good.any():
                        i = int(np.argmin(np.where(good, miss, 1e9)))
                        p = Y[i]
            else:
                p = np.asarray(o["to"], float)
            gap = float(np.linalg.norm(p - X[e]))
            most = float(o.get("up_to_mm", 160))
            check(gap <= most, f"edit {k + 1}: {o['line']} is {gap:.0f} mm from {o['to']}. A gap that wide is a missing piece: trace it with wire, or raise up_to_mm if a photo shows it")
            how = o.get("how", "auto")
            check(how in ("auto", "pull", "extend"), f"edit {k + 1}: how is auto, pull or extend")
            if how == "auto":
                how = "pull" if gap < max(6.0, 0.02 * measure(X)[-1]) else "extend"
            C[name] = resample(pull(X, e, p) if how == "pull" else extend(X, e, p, into))
            rows.append(dict(edit=k + 1, op=op, line=o["line"], to=o["to"], how=how, closed_gap_mm=round(gap, 1)))
        elif op == "trim":
            _, e = end_of(o["line"], C)
            X = C[name]
            check(o["to"] in C, f"edit {k + 1}: no line named {o['to']}")
            Y = C[o["to"]]
            d = [near(Y, p)[1] for p in X]
            i = int(np.argmin(d))
            check(d[i] < 15, f"edit {k + 1}: {name} does not cross {o['to']}, nearest {d[i]:.0f} mm")
            cut = X[: i + 1] if e == -1 else X[i:]
            check(len(cut) > 3, f"edit {k + 1}: nothing of {name} would be left")
            C[name] = resample(pull(cut, e, near(Y, cut[e])[0], 60))
            rows.append(dict(edit=k + 1, op=op, line=o["line"], to=o["to"], removed_mm=round(float(measure(X)[-1] - measure(cut)[-1]), 1)))
        elif op in ("move", "through"):
            X, s = C[name], measure(C[name])
            if op == "through":
                p = np.asarray(o["point_mm"], float)
                q, _, i = near(X, p)
                t, by = share(X, i), p - q
            else:
                by, t = np.asarray(o["by_mm"], float), o.get("at")
            if t is None:
                w = np.ones(len(X))
            else:
                w = np.clip(1 - np.abs(s - float(t) * s[-1]) / float(o.get("reach_mm", 0.35 * s[-1])), 0, 1)
                w = w * w * (3 - 2 * w)
            C[name] = X + w[:, None] * by
        elif op == "smooth":
            from snap import basis

            X, s = C[name], measure(C[name])
            B = basis(max(1, int(o.get("points", 4)) - 1), s / s[-1])
            w = np.ones(len(X))
            w[[0, -1]] = 1e3
            C[name] = B @ np.linalg.lstsq(B * w[:, None], X * w[:, None], rcond=None)[0]
        elif op == "offset":
            check(o.get("name") and o["name"] not in C, f"edit {k + 1}: offset needs a new name")
            C[o["name"]] = C[name] + np.asarray(o["by_mm"], float)
            rows.append(dict(edit=k + 1, op=op, line=o["name"]))
        elif op == "set":
            C[name] = np.asarray(o["points_mm"], float)
        elif op == "remove":
            del C[name]
            rows.append(dict(edit=k + 1, op=op, line=name))
        if name in C:
            C[name][np.abs(C[name][:, 1]) < 1, 1] = 0
        if op in ("move", "through", "smooth", "set"):
            new, taken = C[name], []
            for kind, n, e, t in ties:
                p = at(new, t)
                if kind == "end":
                    if np.linalg.norm(C[n][e] - p) > 0.05:
                        C[n] = pull(C[n], e, p)
                        taken.append(n)
                else:
                    nodes[n] = p.tolist()
            far = float(np.linalg.norm(new - old, axis=1).max()) if old is not None and len(old) == len(new) else None
            rows.append(dict(edit=k + 1, op=op, line=name, moved_mm=None if far is None else round(far, 1), took_along=taken))
    return rows


def joined(C, names, touch=0.5, reach=12.0):
    """Shut lines go on into each other: a panel that comes off is cut out all the way round. One that stops just short of the next line is drawn on to it. Changes C, returns what was done"""
    told = []
    for n in names:
        X = np.asarray(C[n], float)
        if np.linalg.norm(X[0] - X[-1]) < 1:
            continue
        for e, side in ((0, "start"), (-1, "end")):
            p = X[e]
            if abs(p[1]) < 2:
                continue
            q, gap, m = min(((*near(Y, p)[:2], k) for k, Y in C.items() if k != n and not k.startswith(("F_", "C_"))), key=lambda h: h[1], default=(None, 1e9, ""))
            if touch < gap <= reach:
                X = pull(X, e, q, max(80.0, 8 * gap))
                told.append(dict(end=f"{n}@{side}", to=m, gap_mm=round(gap, 1)))
        C[n] = X
    return told


def loose(C, fades, tol=3.0, skip=("F_", "C_"), extra=None):
    """Ends that touch nothing. A real line ends on another line, on the middle of the car, or fades out where a photo shows it."""
    every, out = {**C, **(extra or {})}, []
    for n, X in (extra if extra is not None else C).items():
        if n.startswith(skip) or np.linalg.norm(X[0] - X[-1]) < 1:
            continue
        for e, side in ((0, "start"), (-1, "end")):
            p = X[e]
            tag = f"{n}@{side}"
            if abs(p[1]) < 2 or any(fnmatchcase(tag, f) for f in fades):
                continue
            g, m = min(((near(Y, q)[1], k) for q in (p, p * [1, -1, 1]) for k, Y in every.items() if k != n and not k.startswith(skip)), default=(1e9, ""))
            if g > tol:
                out.append(dict(end=tag, nearest=m, gap_mm=round(g, 1), xyz_mm=np.round(p, 1).tolist()))
    return sorted(out, key=lambda r: r["gap_mm"])
