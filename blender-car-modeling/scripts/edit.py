"""Line editing by command, for an agent: say what a line has to do, get numbers back. No handles, no polygons."""

from fnmatch import fnmatchcase
import numpy as np
from quality import check

OPS = {
    "connect": {"line", "to", "how", "up_to_mm"}, "move": {"line", "by_mm", "at", "reach_mm"}, "through": {"line", "point_mm", "reach_mm"}, "trim": {"line", "to"},
    "smooth": {"line", "points"}, "offset": {"line", "name", "by_mm"}, "set": {"line", "points_mm"}, "remove": {"line"},
}  # fmt: skip


MIRROR = np.array([1.0, -1.0, 1.0])


def measure(X):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]


def near(X, p):
    a, d = X[:-1], np.diff(X, axis=0)
    u = np.clip(((p - a) * d).sum(1) / ((d * d).sum(1) + 1e-9), 0, 1)
    q = a + u[:, None] * d
    g = np.linalg.norm(q - p, axis=1)
    i = int(g.argmin())
    return q[i], float(g[i]), i + u[i]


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


def resample(X):
    s = measure(X)
    return np.stack([np.interp(np.linspace(0, s[-1], max(len(X), 24)), s, c) for c in X.T], 1)


def apply(C, ops, nodes=None):
    """Changes C in place. Ends and nodes that sat on a changed line stay on it."""
    rows, nodes = [], nodes if nodes is not None else {}
    for k, o in enumerate(ops):
        op = o.get("op")
        check(op in OPS, f"edit {k + 1}: op is one of " + ", ".join(sorted(OPS)))
        extra = set(o) - OPS[op] - {"op", "why"}
        check(not extra, f"edit {k + 1}: {op} does not know " + ", ".join(sorted(extra)))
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
