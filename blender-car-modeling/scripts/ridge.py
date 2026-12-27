"""ridges: a middle line for a panel that lies flat between its two edges where the car has a crown, like a windscreen pillar or the pod of a lamp.

Outlines that cross beside the model (stands in the report of witness) say where the metal is. A strip with one row of squares cannot go there, however loudly the photos ask.
With a line along its middle it can: the panel becomes two, and every neighbour learns of the new corners."""

from collections import defaultdict
from fnmatch import fnmatchcase

import numpy as np
from quality import check
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

AIR = 0.45  # of what stands out as the crossing of sights is air before a round crown
SHARE = 15.0  # mm. A new corner this close to an old one would only make a needle


def _pieces(side):
    """A side of a panel as single steps from corner to corner: (line or None, a, b)"""
    if isinstance(side, dict):
        return [(side, *(k.strip() for k in side["free"].split(">")))]
    if isinstance(side, str):
        name, _, way = side.rpartition(":")
        stops = [k.strip() for k in way.split(">")]
        return [(name.strip() or None, a, b) for a, b in zip(stops[:-1], stops[1:])]
    return [x for s in side for x in _pieces(s)]


def _text(piece):
    name, a, b = piece
    return f"{name}: {a} > {b}" if name else f"{a} > {b}"


def _side(pieces):
    out = [p[0] if isinstance(p[0], dict) else _text(p) for p in pieces]
    return out[0] if len(out) == 1 else out


def _along(X, a, b):
    """The part of a line between two of its places"""
    i, j = (int(np.linalg.norm(X - p, axis=1).argmin()) for p in (a, b))
    return np.vstack([a, X[min(i, j) + 1 : max(i, j)][:: 1 if i <= j else -1], b])


def _nearest(X, p, way=False):
    a, b = X[:-1], X[1:]
    t = np.clip(((p - a) * (b - a)).sum(1) / np.maximum(((b - a) ** 2).sum(1), 1e-12), 0, 1)
    q = a + t[:, None] * (b - a)
    d = np.linalg.norm(q - p, axis=1)
    i = int(d.argmin())
    return (q[i], float(d[i]), (b - a)[i] / max(np.linalg.norm((b - a)[i]), 1e-9)) if way else (q[i], float(d[i]))


def _inherit(spec, old, new, roles):
    """The new half is the same part as the old one in everything the plan says about panels"""
    look = [list(r) for r in spec.get("look") or []]
    of = lambda n: next((c for p, c in look if fnmatchcase(n, p)), "paint")
    if of(old) != of(new):
        spec["look"] = [[new, of(old)], *look]
    if "anatomy" in spec and old in roles:
        spec["anatomy"] = {new: roles[old], **spec["anatomy"]}
    if any(fnmatchcase(old, k) for k in spec.get("flush", ())) and not any(fnmatchcase(new, k) for k in spec["flush"]):
        spec["flush"] = [*spec["flush"], new]
    for field in ("calm", "loose", "trust", "hold"):
        rows = spec.get(field) or {}
        said = [v for k, v in rows.items() if fnmatchcase(old, k)]
        if said and not any(fnmatchcase(new, k) for k in rows):
            spec[field] = {**rows, new: said[-1]}
    for n, f in (spec.get("folds") or {}).items():
        if isinstance(f, dict) and f.get("step_side") and any(fnmatchcase(old, k) for k in str(f["step_side"]).split()) and not any(fnmatchcase(new, k) for k in str(f["step_side"]).split()):
            spec["folds"][n] = {**f, "step_side": f"{f['step_side']} {new}"}


    lines = {p: {x[0] for x in _pieces(list(spec["panels"][p])) if isinstance(x[0], str)} for p in (old, new)}
    for k, g in (spec.get("gaps") if isinstance(spec.get("gaps"), dict) else {}).items():  # whose edge lies on the drawn line: it may be the other half now
        if isinstance(g, dict) and "edge" in g and fnmatchcase(old, g["edge"]) and not fnmatchcase(new, g["edge"]):
            of_old, of_new = (any(fnmatchcase(n, k) for n in lines[p]) for p in (old, new))
            if of_new:
                spec["gaps"] = {**spec["gaps"], k: {**g, "edge": f"{old}*" if of_old else new}}


def split(spec, C, place, roles, name, how):
    """One ridge. place: corner -> mm. C gets the line, spec its corners, its two panels and what goes with them"""
    check(isinstance(how, dict) and {"panel", "points_mm"} <= set(how) <= {"panel", "points_mm", "radius_mm", "sure_mm", "turn_deg"}, f"ridges.{name}: give panel and points_mm, and if needed radius_mm, sure_mm, turn_deg")
    old = how["panel"]
    check(old in spec["panels"], f"ridges.{name}: no panel {old}")
    check(name not in C, f"ridges.{name}: there is a line of this name")
    X = np.asarray(how["points_mm"], float)
    check(X.ndim == 2 and X.shape[1] == 3 and len(X) >= 3, f"ridges.{name}: points_mm holds at least three places")
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
    loop, corner = [], []  # every step round the panel, and whether a side of the panel ends behind it
    for side in spec["panels"][old]:
        p = _pieces(side)
        loop += p
        corner += [False] * (len(p) - 1) + [True]
    check(not any(isinstance(p[0], dict) for p in loop), f"ridges.{name}: {old} has a free edge. Draw it first")
    line = [_along(np.asarray(C[p[0]], float), place(p[1]), place(p[2])) if p[0] else np.array([place(p[1]), place(p[2])], float) for p in loop]
    ends = []
    for e, inner in ((0, min(len(X) - 1, max(1, int(np.searchsorted(s, 0.12 * s[-1]))))), (-1, max(0, min(len(X) - 2, int(np.searchsorted(s, 0.88 * s[-1])))))):
        t = X[e] - X[inner]
        t /= np.linalg.norm(t) + 1e-9
        best = None
        for i, Y in enumerate(line):
            if any(i == x[0] or {*loop[i][1:]} == {*loop[x[0]][1:]} for x in ends):
                continue
            for go in np.arange(-0.35 * s[-1], 0.6 * s[-1] + 60, 4.0):  # on along its own way, or back if it was drawn too far
                p = X[e] + go * t if go > 0 else np.array([np.interp(-go if e == 0 else s[-1] + go, s, c) for c in X.T])
                q, d, w = _nearest(Y, p, True)
                cost = d + 0.12 * abs(go) + 60 * (1 - np.linalg.norm(np.cross(w, t)))  # it ends on the edge that lies across its way, not on the one it runs along
                if best is None or cost < best[0]:
                    best = (cost, i, q, p, d)
        check(best and best[4] < 60, f"ridges.{name}: this end does not come near an edge of {old}")
        ends.append(best[1:4])
    # The panel is cut from one of its edges to another. A corner that is there already is taken where the ridge all but ends in it
    cut, moved = [], {}
    for k, (i, q, p) in enumerate(ends):
        _, a, b = loop[i]
        near = min((a, b), key=lambda c: np.linalg.norm(np.asarray(place(c)) - q))
        if np.linalg.norm(np.asarray(place(near)) - q) < SHARE:
            cut.append((near, i if near == b else i - 1))
            continue
        n = f"{name}_{k}"
        if loop[i][0] is None:  # nobody drew this edge, so it rises with the crown
            q = p
        spec["nodes"][n] = np.round(q, 3).tolist()
        moved[n] = (loop[i], q)
        cut.append((n, i))
    check(cut[0][0] != cut[1][0], f"ridges.{name}: both ends run into the corner {cut[0][0]}")
    for n, ((of, a, b), q) in moved.items():
        kind = of
        if of is None:
            kind = f"Border_{'_'.join(sorted((a, b)))}"
            A, B = (np.asarray(place(k), float) for k in sorted((a, b)))
            u = np.linalg.norm(q - A) / (np.linalg.norm(q - A) + np.linalg.norm(q - B))
            w = np.linspace(0, 1, 41)[:, None]
            C[kind] = A * (1 - w) + B * w + (q - A * (1 - u) - B * u) * w * (1 - w) / (u * (1 - u))
            who = {roles.get(p) for p, sides in spec["panels"].items() for x in _pieces(list(sides)) if x[0] is None and {x[1], x[2]} == {a, b}}
            if len(who) > 1 and isinstance(spec.get("gaps"), (dict, list)):
                spec["gaps"] = {**(spec["gaps"] if isinstance(spec["gaps"], dict) else dict.fromkeys(spec["gaps"])), kind: None}

        def through(side):
            out = []
            for x in _pieces(side):
                out += [(kind, x[1], n), (kind, n, x[2])] if x[0] == of and {x[1], x[2]} == {a, b} else [x]
            return _side(out)

        at = next(i for i, x in enumerate(loop) if x == (of, a, b))
        loop[at : at + 1], corner[at : at + 1] = [(kind, a, n), (kind, n, b)], [False, corner[at]]
        spec["panels"] = {p: [through(s_) for s_ in sides] for p, sides in spec["panels"].items()}
    # What the photos gave, ending in its two corners. It goes over into them within a third of its length
    P = [np.asarray(spec["nodes"][n], float) if n in moved else np.asarray(place(n), float) for n, _ in cut]
    d = [np.linalg.norm(X - p, axis=1).argmin() for p in P]
    X = X[d[0] + (np.linalg.norm(X[d[0]] - P[0]) < 25) : max(d[1] + (np.linalg.norm(X[d[1]] - P[1]) >= 25), d[0] + 2)]
    X = np.vstack([P[0], X, P[1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
    few = np.linspace(0, s[-1], max(4, min(8, int(s[-1] // 70) + 2)))
    w = np.full(len(X), 1.0)
    w[[0, -1]] = 1e3
    basis = np.stack([CubicSpline(few, row)(s) for row in np.eye(len(few))], 1)
    knots = np.linalg.lstsq(np.vstack([basis * w[:, None], 0.5 * np.diff(np.eye(len(few)), 3, axis=0)]), np.vstack([X * w[:, None], np.zeros((len(few) - 3, 3))]), rcond=None)[0]
    C[name] = CubicSpline(few, knots)(np.linspace(0, s[-1], max(20, int(s[-1] // 6))))
    C[name][[0, -1]] = P
    # Two loops out of one
    start = [next(i for i, x in enumerate(loop) if x[1] == n) for n, _ in cut]
    turn = lambda i, j: [k % len(loop) for k in range(i, i + (j - i) % len(loop))]
    halves = []
    for (i, j), (a, b) in (((start[0], start[1]), (cut[1][0], cut[0][0])), ((start[1], start[0]), (cut[0][0], cut[1][0]))):
        sides, now = [], []
        for k in turn(i, j):
            now.append(loop[k])
            if corner[k]:
                sides.append(_side(now))
                now = []
        if now:
            sides.append(_side(now))
        halves.append([*sides, f"{name}: {a} > {b}"])
    count = [len(h) for h in halves]
    check(count == [4, 4], f"ridges.{name}: it would cut a corner off {old} and leave panels with {count[0]} and {count[1]} sides. A ridge runs from one edge to the edge across from it")
    new = f"{old}_{name}"
    check(new not in spec["panels"], f"ridges.{name}: there is a panel {new}")
    spec["panels"] = {**{p: halves[0] if p == old else sides for p, sides in spec["panels"].items()}, new: halves[1]}
    spec["folds"] = {**(spec.get("folds") or {}), name: {"radius_mm": float(how.get("radius_mm", 40.0)), **({"turn_deg": how["turn_deg"]} if "turn_deg" in how else {})}}
    _inherit(spec, old, new, roles)
    if isinstance(spec.get("surface"), dict) or "surface" not in spec:  # it was solved from photos, so the sheet comes to it and not it to the sheet
        surface = spec.get("surface") or {}
        spec["surface"] = {**surface, "sure": {**(surface.get("sure") or {}), name: float(how.get("sure_mm", 2.0))}}
    return dict(line=name, panels=[old, new], corners=[n for n, _ in cut], length_mm=round(float(s[-1])))


def laid(spec, C, place, roles):
    """All ridges of the plan, one after the other"""
    rows = spec.get("ridges") or {}
    check(isinstance(rows, dict), 'ridges holds name: {"panel": "PillarA", "points_mm": [[x, y, z], ...]}')
    spec["panels"], spec["folds"] = dict(spec["panels"]), dict(spec.get("folds") or {})
    told = []
    for name, how in rows.items():
        told.append(split(spec, C, lambda k: place(k, spec, C), roles(spec), name, how))
    return told


def proposed(stands, panels, lines, least=6.0, slim=95.0, long=140.0):
    """Which curves of witness run along a narrow panel. A wide sheet takes such a crown by itself, one with a single row of squares needs its middle line. -> {name: ridge}"""
    out, count = {}, defaultdict(int)
    for x in stands:
        P, own = np.asarray(x["points_mm"], float), np.array([str(o) for o in x["owner"]])
        main = max(set(own.tolist()), key=lambda o: (own == o).sum())
        k = own == main
        if x["mm"] < least or len(x["photos"]) < 3 or main not in panels or k.mean() < 0.6 or np.linalg.norm(P[k][-1] - P[k][0]) < long:
            continue
        beside = [np.median([_nearest(np.asarray(lines[n], float), p)[1] for p in P[k][::3]]) for n in dict.fromkeys(s[0] for s in _pieces(list(panels[main])) if isinstance(s[0], str)) if n in lines]
        if len(beside) < 2 or sorted(beside)[1] > slim:
            continue
        count[main] += 1
        up = np.asarray(x["out"], float)
        way = (up * ((P - np.asarray(x["on_mm"], float)) * up).sum(1)[:, None])[k]
        # sights that touch a round crown each at another place cross outside of it
        out[f"Crown{main}" + (str(count[main]) if count[main] > 1 else "")] = dict(panel=main, points_mm=(P[k] - AIR * way).round(1).tolist())
    return out


def fitting(plan, folder, more):
    """Those of the new ridges that can be laid into this plan"""
    import live

    good, why = {}, {}
    for n, how in more.items():
        try:
            live.prepare({**plan, "ridges": {**(plan.get("ridges") or {}), **good, n: how}}, folder)
            good[n] = how
        except ValueError as error:
            why[n] = str(error)
    return good, why


def swell(s, t, y, w, bend=200.0, fade=400.0, step=25.0):
    """What a crown gives way by, y mm at the places t with the weights w -> mm at every s. One calm swell: it follows what was read over 200 mm and more, runs straight on between two stretches that were read,
    and beyond the last reading it dies out over some 400 mm. A move that ends within a hand's breadth is a hump in the roof, and a crown lifted at both ends but not between them is hollow"""
    n = max(4, int(np.ceil((s[-1] - s[0]) / step)) + 1)
    g = np.linspace(s[0], s[-1], n)
    h = g[1] - g[0]
    read_ = max(1, int((np.abs(g[:, None] - t[None]).min(1) < 2 * step).sum())) * h  # as if every read mm had one voice
    A = np.stack([np.interp(t, g, row) for row in np.eye(n)], 1) * np.sqrt(w / w.sum() * read_)[:, None]
    calm = np.diff(np.eye(n), 2, axis=0) / h**2 * np.sqrt(h) * bend**2
    stay = np.diag(np.where((g > t.min()) & (g < t.max()), 0.1, 1.0)) * np.sqrt(h) * (bend / fade) ** 2
    m = np.linalg.lstsq(np.vstack([A, calm, stay]), np.r_[y * np.sqrt(w / w.sum() * read_), np.zeros(2 * n - 2)], rcond=None)[0]
    return CubicSpline(g, m)(s)


def nearer(ridges, found, lines, near=55.0, most=12.0):
    """The ridges of a plan where the outlines of the next look want them. found: what brink.agreed says, one row per place with the way out and the mm, lines: as they lie on the body that was looked at"""
    out = {}
    for name, how in ridges.items():
        X = np.asarray(lines.get(name, []), float)
        rows = [f for f in found if str(f["panel"]) in (how["panel"], f"{how['panel']}_{name}")]
        if len(X) < 4 or len(rows) < 3:
            out[name] = how
            continue
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
        at = np.array([f["at"] for f in rows], float)
        at[:, 1] = np.abs(at[:, 1])
        d = np.linalg.norm(at[:, None] - X[None], axis=2)
        i, k = d.argmin(1), d.min(1) < near
        if k.sum() < 3:
            out[name] = how
            continue
        t, way = s[i[k]], np.array([f["out"] for f in rows], float)[k] * np.array([[1, np.sign(f["at"][1]) if f["at"][1] else 1, 1] for f in rows])[k]
        mm, w = np.clip([f["mm"] for f in rows], -most, most)[k], 1 / np.array([max(float(f["sure"]), 0.25) for f in rows])[k]
        move = np.stack([swell(s, t, way[:, j] * mm, w) for j in range(3)], 1)
        D = np.asarray(how["points_mm"], float)  # the drawing moves, not the line on the metal: a crown is rounded, so its line lies 5 or 10 mm inside of what was drawn, and would sink by that much every round
        near_ = cKDTree(X).query(D)[1]
        out[name] = dict(how, points_mm=(D + move[near_]).round(1).tolist())
    return out
