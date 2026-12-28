"""What holds on nearly every car, found and kept without being asked.

A window frame, a wheel arch trim, a belt moulding has one width from end to end, or grows evenly. The same kind of frame has the same width front and rear.
A character line runs over a shut line without a bend. People draw all this almost right; almost right looks wrong. So what is nearly equal is made equal,
and what is plainly meant to differ is left alone and named."""

from fnmatch import fnmatchcase

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

import edit
import law

HELP = ("F_", "C_")


def beside(A, B, near=6.0, far=95.0, step=8.0, turn=14.0):
    """Where line B runs along line A -> (place along A mm, width mm, place along B mm), or None. Only a stretch that is long for one of the two counts"""
    sa, sb = edit.measure(A)[-1], edit.measure(B)[-1]
    if min(sa, sb) < 120:
        return None
    P, Q = law.even(A, max(16, int(sa / step))), law.even(B, max(16, int(sb / step)))
    d, i = cKDTree(P).query(Q)
    if ((d > near) & (d < far)).mean() * sb < 110:
        return None
    ta, tb = (np.gradient(X, axis=0) for X in (P, Q))
    ta, tb = (t / (np.linalg.norm(t, axis=1)[:, None] + 1e-9) for t in (ta, tb))
    way = (Q - P[i]) - ((Q - P[i]) * ta[i]).sum(1)[:, None] * ta[i]
    wide = np.linalg.norm(way, axis=1)
    ok = (wide > near) & (wide < far) & (np.abs((ta[i] * tb).sum(1)) > np.cos(np.radians(turn))) & (i > 0) & (i < len(P) - 1)
    # the longest stretch without a break
    edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    runs = [(b - a, a, b) for a, b in zip(edges[::2], edges[1::2])]
    if not runs:
        return None
    n, a, b = max(runs)
    long = n * sb / len(Q)
    if long < 110 or long < 0.45 * min(sa, sb):
        return None
    k = np.arange(a, b)
    return i[k] * sa / (len(P) - 1), wide[k], k * sb / (len(Q) - 1)


def law_of(u, w):
    """one: the same all along. even: grows steadily. free: neither"""
    mid = float(np.median(w))
    core = slice(max(1, len(w) // 12), -max(1, len(w) // 12))  # the ends may curl into a corner
    x, y = (u - u.mean()) / (np.ptp(u) + 1e-9), w
    spread = float(np.percentile(y[core], 95) - np.percentile(y[core], 5)) / mid
    k = np.polyfit(x[core], y[core], 1)
    left = float(np.percentile(np.abs(y[core] - np.polyval(k, x[core])), 95)) / mid
    ends = np.polyval(k, [x[0], x[-1]])
    if spread < 0.22:
        return "one", [mid], spread
    if left < 0.09 and min(ends) > 0:
        return "even", [float(e) for e in ends], spread
    return "free", [mid], spread


def strips(panels, look):
    """The two long lines of every panel that is a strip: (line, line) -> material"""
    out = {}
    for name, sides in panels.items():
        stuff = next((m for k, m in look if fnmatchcase(name, k)), "paint")
        lines = [{x.partition(":")[0].strip() for x in (s if isinstance(s, list) else [s]) if ":" in x} for s in sides]
        if len(lines) == 4:
            for i in (0, 1):
                for a in lines[i]:
                    for b in lines[i + 2]:
                        if a != b:
                            out.setdefault(tuple(sorted((a, b))), stuff)
    return out


def widths(C, panels, look=(), given=(), sure=(), leave=(), most=(4.0, 12.0)):
    """The strips of the car and the width they were meant to have. Only two lines with one panel between them are a pair, what lies apart by chance is none.
    Returns bands that keep each at its width, and the table of what was found

    given: lines whose width is said already. sure: lines read from drawings or many photos. leave: lines that are meant to differ.
    most: mm a sure line and any other one may be moved for a rule. What needs more is left and named"""
    found = []
    for (a, b), stuff in strips(panels, look).items():
        if any(n.startswith(HELP) or n not in C or n in given or len(C[n]) < 4 or any(fnmatchcase(n, k) for k in leave) for n in (a, b)):
            continue
        long = {n: edit.measure(C[n])[-1] for n in (a, b)}
        lead, tail = (a, b) if long[a] >= long[b] else (b, a)
        r = beside(C[lead], C[tail])
        if r is None:
            continue
        kind, mm, spread = law_of(r[0], r[1])
        if stuff == "paint" and kind == "one" and spread > 0.08:  # between two openings in the bumper the metal may taper as it likes, trim does not
            kind = "free"
        if stuff == "paint" and kind == "even":
            kind = "free"
        found.append(dict(line=tail, beside=lead, material=stuff, kind=kind, mm=mm, spread=spread, at=r[0], wide=r[1], of=long[lead]))
    # the same kind of trim has one width, front and rear
    for stuff in {f["material"] for f in found} - {"paint"}:
        ones = sorted((f for f in found if f["kind"] == "one" and f["material"] == stuff), key=lambda f: f["mm"][0])
        while ones:
            near = [f for f in ones if f["mm"][0] <= 1.12 * ones[0]["mm"][0]]
            m = float(np.median([f["mm"][0] for f in near]))
            for f in near:
                f["mm"], f["family"] = [m], len(near)
            ones = ones[len(near) :]
    bands = {}
    for f in sorted(found, key=lambda f: f["spread"]):
        u, w, mm = f.pop("at"), f.pop("wide"), f["mm"]
        if len(mm) == 2:  # bands count along the whole leading line
            k = (mm[1] - mm[0]) / ((u[-1] - u[0]) or 1e-9)
            mm = [mm[0] - k * u[0], mm[0] + k * (f["of"] - u[0])]
        goal = np.interp(u, np.linspace(0, f["of"], len(mm)), mm) if len(mm) > 1 else np.full(len(u), mm[0])
        core = slice(max(1, len(w) // 12), -max(1, len(w) // 12))
        f["moves_mm"] = round(float(np.percentile(np.abs(w - goal)[core], 95)), 1)
        f.update(mm=[round(float(x), 1) for x in mm], spread=round(f["spread"], 3))
        f.pop("of")
        limit = most[0] if f["material"] == "paint" or any(fnmatchcase(f["line"], k) for k in sure) else most[1]
        f["kept"] = f["kind"] != "free" and f["moves_mm"] <= limit and min(mm) > 0 and f["line"] not in bands and not any(b["beside"] == f["line"] for b in bands.values())
        if f["kept"]:
            bands[f["line"]] = {"beside": f["beside"], "mm": f["mm"][0] if len(mm) == 1 else f["mm"], "fade_mm": 60, "found": True}
    return bands, found


def waists(C, panels, look=(), leave=(), least=3.0, share=0.35, most=14.0, thin=10.0):
    """A strip may grow or taper, but none on a car is pinched in its middle and grows wide again: there one of its two lines was drawn into the other. The pinched stretch
    gets the width of the narrower of its two shoulders. And none whose ends lie apart is thinner than thin mm: no press can form it and no net can hold it.
    Moves the shorter line. Returns what was mended"""
    out = []
    for a, b in strips(panels, look):
        if any(n.startswith(HELP) or n not in C or len(C[n]) < 4 or any(fnmatchcase(n, k) for k in leave) for n in (a, b)):
            continue
        lead, tail = (a, b) if edit.measure(C[a])[-1] >= edit.measure(C[b])[-1] else (b, a)
        r = beside(C[lead], C[tail], near=1.0, turn=45.0)
        if r is None:
            continue
        _u, w, v = r
        shoulder = np.minimum(np.maximum.accumulate(w), np.maximum.accumulate(w[::-1])[::-1])
        k = int((shoulder - w).argmax())
        level = shoulder if max(least, share * shoulder[k]) <= shoulder[k] - w[k] <= most else w
        if min(np.linalg.norm(C[lead][e] - C[tail][f]) for e in (0, -1) for f in (0, -1)) > thin:  # two lines that meet in a tip come as close as they like
            level = np.maximum(level, thin)
        lack = level - w
        k = int(lack.argmax())
        if lack[k] < least:
            continue
        lack = gaussian_filter1d(np.where(lack > 0.2, lack, 0.0), 3.0, mode="nearest")
        X = np.asarray(C[tail], float)
        s = edit.measure(X)
        L = law.even(C[lead], max(40, int(edit.measure(C[lead])[-1] / 2)))
        t = np.gradient(L, axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9
        i = cKDTree(L).query(X)[1]
        way = X - L[i]
        way -= (way * t[i]).sum(1)[:, None] * t[i]
        way /= np.linalg.norm(way, axis=1)[:, None] + 1e-9
        by = np.interp(s, v if v[-1] > v[0] else v[::-1], lack if v[-1] > v[0] else lack[::-1])
        for e, far in ((0, s), (-1, s[-1] - s)):  # where a line ends others meet it, and that corner stays
            by = by * np.clip(far / 40.0, 0, 1) if abs(X[e, 1]) > 1 else by
        C[tail] = X + way * by[:, None]
        out.append(dict(line=tail, beside=lead, kind="waist", narrow_mm=round(float(w[k]), 1), shoulder_mm=round(float(level[k]), 1), moves_mm=round(float(by.max()), 1), xyz_mm=X[int(np.argmax(by))].round().astype(int).tolist()))
    return out


def run_on(C, least=0.6, most=7.0, reach=160.0):
    """Two lines that meet end to end and nearly go on into each other are one line cut by a gap: the little bend is taken out, half on each side"""
    ends = [(n, e) for n in C if not n.startswith(HELP) and len(C[n]) > 5 and edit.measure(C[n])[-1] > 120 for e in (0, -1)]
    P = np.array([C[n][e] for n, e in ends])
    if len(P) < 2:
        return []
    out, done = [], set()

    def way(n, e):
        X = C[n] if e == 0 else C[n][::-1]
        s = edit.measure(X)
        q = np.array([np.interp(18.0, s, c) for c in X.T]) - X[0]
        return q / (np.linalg.norm(q) + 1e-9)

    near = cKDTree(P).query_ball_point(P, 1.5)
    for i, js in enumerate(near):
        js = [j for j in js if ends[j][0] != ends[i][0]]
        best = min(((float(np.degrees(np.arccos(np.clip(-way(*ends[i]) @ way(*ends[j]), -1, 1)))), j) for j in js), default=None)
        if best is None or best[0] > most or best[0] < least or i in done or best[1] in done:
            continue
        deg, j = best
        a, b = way(*ends[i]), way(*ends[j])
        t = (a - b) / np.linalg.norm(a - b)
        for (n, e), w, goal in ((ends[i], a, t), (ends[j], b, -t)):
            X = C[n] if e == 0 else C[n][::-1]
            s = edit.measure(X)
            L = min(reach, 0.45 * s[-1])
            k = np.clip(s / L, 0, 1)
            Y = X + (s * (1 - k) ** 2)[:, None] * (goal - w)  # starts in the new direction and is on the old line again after a hand's breadth
            C[n] = Y if e == 0 else Y[::-1]
        done |= {i, j}
        out.append(dict(lines=[ends[i][0], ends[j][0]], deg=round(deg, 1), at_mm=P[i].round(0).astype(int).tolist()))
    return out
