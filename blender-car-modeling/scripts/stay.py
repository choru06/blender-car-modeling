"""The net that worked stays. Where a line moves by some mm its squares go along, each point at its own place on its line, and the squares between follow calmly.
Dividing the panels anew for every small move is what a modeller never does: another count here, a cut corner there, and a place that was clean folds. It is also most of the work.
A part of the car with a panel whose sides are named otherwise, or whose squares would not bear the move, is laid anew. The parts around it stay, and it takes their steps."""

import json
from collections import defaultdict
from fnmatch import fnmatchcase

import cage
import direct
import edit
import numpy as np
import weave
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

helper = lambda n: n.startswith(("F_", "C_"))
LEAN = 0.12  # a square may lose so much of its shape before the net is laid anew


def key(part, carve, detach, ids=None):
    """What a net was laid for. The same words again, and it can stay"""
    return json.dumps(dict(panels=part["panels"], strips=part.get("strips"), even=round(float(part.get("even_mm") or 0)), carve=carve, detach=sorted(detach)), sort_keys=True)


def pack(n, lines, what, apart=()):
    """All that is needed of a finished net to lay it on moved lines"""
    names = sorted({x for found in n["on_line"].values() for x in found})
    E = [tuple(map(int, e)) for e in n["on_line"]]
    C = {k: np.asarray(n["woven"]["lids"].get(k, lines.curves[k].p), float) for k in names}
    plain = lambda x: x.item() if isinstance(x, np.generic) else x.tolist() if isinstance(x, np.ndarray) else sorted(x) if isinstance(x, (set, frozenset)) else str(x)
    said = dict(key=what, names=names, on=[sorted(n["on_line"][e]) for e in n["on_line"]], owner=[str(o) for o in n["owner"]], apart=list(apart), counts=rows(n), faults=n["faults"], made=sorted(n["names"]),
                woven={k: v for k, v in n["woven"].items() if k != "lids"}, lids=sorted(n["woven"]["lids"]))  # fmt: skip
    return dict(said=np.array(json.dumps(said, default=plain)), points=np.asarray(n["points"], float), quads=np.asarray(n["quads"], int), edges=np.array(E, int).reshape(-1, 2), sharp=np.asarray(n["sharp"], int).reshape(-1, 2),
                line=np.vstack([C[k] for k in names]) if names else np.zeros((0, 3)), of=np.concatenate([np.full(len(C[k]), i) for i, k in enumerate(names)]) if names else np.zeros(0, int))  # fmt: skip


def rows(m):
    """How many steps each panel takes along its first and second side"""
    return m["counted"] if "counted" in m else {str(p["id"]): [sum(int(m["counts"][q["edge"]]) for q in p["sides"][i]) for i in (0, 1)] for p in m["patches"]}


def save(file, nets):
    np.savez_compressed(file, parts=len(nets), **{f"{i}_{k}": v for i, n in enumerate(nets) for k, v in n.items()})


def load(file):
    with np.load(file, allow_pickle=False) as z:
        return [{k.split("_", 1)[1]: z[k] for k in z.files if k.startswith(f"{i}_")} for i in range(int(z["parts"]))]


def _spot(X, p):
    _, gap, i = edit.near(X, p)
    s = edit.measure(X)
    return float(np.interp(i, np.arange(len(X)), s) / s[-1]), gap


def _at(X, t):
    s = edit.measure(X)
    return np.array([np.interp(t * s[-1], s, c) for c in X.T])


def moved(P, quads, on, old, new):
    """on: {edge: names}. -> the points on the moved lines, or why not"""
    lies = defaultdict(set)
    for e, found in on.items():
        for v in e:
            lies[v] |= found
    side = np.where(P[:, 1] >= -1e-6, 1.0, -1.0)
    right = P * np.c_[np.ones(len(P)), side, np.ones(len(P))]
    place, put = {}, {}
    for v, found in lies.items():
        for n in found:
            place[v, n] = _spot(old[n], right[v])[0]
    real = {v: sorted(n for n in found if not helper(n)) for v, found in lies.items()}
    for v, names in real.items():  # corners first: where the moved lines meet
        ends = [n for n in names if min(place[v, n], 1 - place[v, n]) * edit.measure(old[n])[-1] < 1.0]
        if len(names) < 2 and not ends:
            continue
        p = right[v] + np.mean([_at(new[n], place[v, n]) - _at(old[n], place[v, n]) for n in names], 0)
        if len(names) == 1:
            put[v] = new[names[0]][0 if place[v, names[0]] < 0.5 else -1].copy()
            continue
        q = direct.meeting(new, names, p)
        for _ in range(80 if q is None else 0):
            r = np.mean([edit.near(new[n], p)[0] for n in names], 0)
            if np.linalg.norm(r - p) < 1e-3:
                break
            p = r
        put[v] = p if q is None else q
    for early in (True, False):  # then the lines, then the helper lines that end on them
        for n in sorted({n for found in lies.values() for n in found if helper(n) != early}):
            for s in (1.0, -1.0):
                mine = sorted(((place[v, n], v) for v in lies if n in lies[v] and (side[v] == s or abs(P[v, 1]) < 0.5)), key=lambda x: x[0])
                known = [(t, _spot(new[n], put[v])[0]) for t, v in mine if v in put]
                known = ([] if known and known[0][0] < 1e-3 else [(0.0, 0.0)]) + known + ([] if known and known[-1][0] > 1 - 1e-3 else [(1.0, 1.0)])
                a, b = np.array(known).T
                if (np.diff(b)[np.diff(a) > 1e-6] < -1e-6).any():
                    return None, f"corners change places on {n}"
                for t, v in mine:
                    if v not in put:
                        put[v] = _at(new[n], float(np.interp(t, a, b)))
    if not put:
        return P.copy(), None
    held = np.array(sorted(put), int)
    U = np.zeros_like(P)
    U[held] = (np.array([put[v] for v in held]) - right[held]) * np.c_[np.ones(len(held)), side[held], np.ones(len(held))]
    U[np.abs(P[:, 1]) < 0.5, 1] = 0
    loose = np.setdiff1d(np.unique(quads), held)
    if len(loose):  # between the lines the squares go along, all neighbours alike
        E = np.unique(np.sort(np.vstack([quads[:, [i, (i + 1) % 4]] for i in range(4)]), axis=1), axis=0)
        A = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (len(P),) * 2).tocsr()
        L = (diags(np.asarray(A.sum(1)).ravel()) - A).tocsr()
        U[loose] = splu((L[loose][:, loose] + 1e-9 * diags(np.ones(len(loose)))).tocsc()).solve(-(L[loose][:, held] @ U[held]))
        U[np.abs(P[:, 1]) < 0.5, 1] = 0
    Q = P + U
    was, now = weave.squareness(P, quads), weave.squareness(Q, quads)
    worse = was - now
    i = int(np.argmax(np.where((now < 0.2) & (P[quads].mean(1)[:, 1] >= -1e-6), worse, -1)))
    if now[i] < 0.2 and worse[i] > LEAN:
        return None, f"a square near {np.round(Q[quads[i]].mean(0)).astype(int).tolist()} would lean too far"
    return Q, None


def _base(o):
    return str(o).split("~")[0].split(".")[0]


def _touches(sides):
    """The lines a panel lies on. A side drawn free between two corners counts by its corners"""
    out = set()
    for side in sides:
        for text in [side] if isinstance(side, str) else side:
            line, _, ends = str(text).rpartition(":")
            out.add(line.strip() or frozenset(x.strip() for x in ends.split(">")))
    return out


def pieces(quads, owner):
    """The parts of the car in one net: what no shut line divides. -> [(names of its panels, its squares)]"""
    root = {}

    def top(i):
        while root.setdefault(i, i) != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for q, o in zip(np.asarray(quads).tolist(), owner):
        for v in q:
            root[top(v)] = top(_base(o))
    groups = defaultdict(list)
    for f, o in enumerate(owner):
        groups[top(_base(o))].append(f)
    return [({_base(owner[f]) for f in fs}, np.array(fs)) for fs in groups.values()]


def untouched(names, was, now):
    """May this part keep its squares, by the words of the plan alone?"""
    named = lambda spec, i: any(fnmatchcase(i, p) for p in spec.get("strips") or ())
    set_in = lambda spec, i: sorted(c for c, p in spec["carve"].items() if p == i)
    same = lambda i: i in was["panels"] and i in now["panels"] and was["panels"][i] == now["panels"][i] and named(was, i) == named(now, i) and set_in(was, i) == set_in(now, i)
    mine = [i for i in names if i in was["panels"]]
    if was["even"] != now["even"] or was["detach"] != now["detach"] or not mine or not all(same(i) for i in mine):
        return False
    lies = lambda spec, some: {x for i in some for x in _touches(spec["panels"][i])}
    own = {x for x in lies(was, mine) if not (isinstance(x, str) and any(fnmatchcase(x, g) for g in now["detach"]))} - lies(was, set(was["panels"]) - set(mine))
    return not own & lies(now, [i for i in now["panels"] if not same(i)])  # a new panel grows on to it: then it is one net with it


def follow(kept, what, lines, folds, usual):
    """The kept nets for the same panels, on the lines as they are now. Every part of the car for itself: the doors keep theirs where only the wing is planned otherwise,
    and where the squares of one body had folded those of the next one are asked.
    -> what cage.build would have returned as far as the sheets need it (None if nothing can stay), the panels that have to be laid anew, and why"""
    now, out, why, lost = json.loads(what), [], {}, None
    lost = set(now["panels"])
    for z in kept:
        said = json.loads(str(z["said"]))
        was = json.loads(said["key"])
        if not set(was["panels"]) & lost:
            continue
        P, quads, owner, edges = z["points"], z["quads"], np.array(said["owner"], object), [tuple(map(int, e)) for e in z["edges"]]
        for names, fs in pieces(quads, owner):
            if not names & lost:
                continue
            tell = lambda text, names=names: why.update({i: text for i in names if i not in why})
            if names & set(z.get("folded", ())):
                tell("its squares had folded")
                continue
            if said["key"] != what and not untouched(names, was, now):
                tell("its panels are new")
                continue
            ids = np.unique(quads[fs])
            to = np.full(len(P), -1)
            to[ids] = np.arange(len(ids))
            on = defaultdict(set, {(int(to[a]), int(to[b])): set(x) for (a, b), x in zip(edges, said["on"]) if to[a] >= 0 and to[b] >= 0})
            used = sorted({n for x in on.values() for n in x})
            gone = [n for n in used if n not in lines.curves]
            if gone:
                tell("no line " + ", ".join(gone[:3]))
                continue
            old = {n: z["line"][z["of"] == said["names"].index(n)] for n in used}
            new = {n: np.asarray(lines.curves[n].p, float) for n in used}
            for n in old:  # a line may be drawn the other way round now
                if np.linalg.norm(old[n][0] - new[n][-1]) + np.linalg.norm(old[n][-1] - new[n][0]) < np.linalg.norm(old[n][0] - new[n][0]) + np.linalg.norm(old[n][-1] - new[n][-1]):
                    old[n] = old[n][::-1]
            X, no = moved(P[ids], to[quads[fs]], on, old, new)
            if X is None:
                tell(no)
                continue
            sharp = [(int(to[a]), int(to[b])) for a, b in z["sharp"].tolist() if to[a] >= 0 and to[b] >= 0]
            made = {n for n in said["made"] if n in used}
            strength, radius = cage.temper(sharp, on, {k: {x: y for x, y in r.items() if x in ("radius_mm", "fade_mm")} for k, r in folds.items() if k in made}, lines, X, usual)
            w = said["woven"]
            out.append(dict(points=X, quads=to[quads[fs]], owner=owner[fs], on_line=on, sharp=sharp, strength=strength, radius=radius, names=made, faults=[tuple(f) for f in said["faults"] if _base(f[0]) in names],
                            counted={i: c for i, c in said["counts"].items() if _base(i) in names}, woven=dict(w, parts=[t for t in w["parts"] if set(t["part"]) & names], lids={n: new[n] for n in said["lids"] if n in new}, stayed=True), apart=[c for c in said["apart"] if was["carve"].get(c) in names]))  # fmt: skip
            lost -= names
    return (together(out) if out else None), lost, next((why[i] for i in sorted(lost) if i in why), "no net was kept" if lost else None)


def edges_beside(n):
    """The rim of a finished net along each of its lines, on one half of the car: two points each, and whether another line meets there"""
    P, names, out = np.asarray(n["points"], float), defaultdict(set), defaultdict(list)
    count = defaultdict(int)
    for q in np.asarray(n["quads"]).tolist():
        for i in range(4):
            count[tuple(sorted((q[i], q[(i + 1) % 4])))] += 1
    for e, found in n["on_line"].items():
        for v in e:
            names[v] |= found
    for e, found in n["on_line"].items():
        if count.get(tuple(sorted(map(int, e)))) == 1 and P[list(e), 1].mean() > -0.5:
            for x in found:
                out[x].append([[*P[v], len(names[v]) > 1] for v in e])
    return out


def slit(a, b, gaps, near=1.0):
    """Do two nets lie side by side along a line that parts nothing? They would have to be one. -> the line or None"""
    A, B = edges_beside(a), edges_beside(b)
    for n in sorted(set(A) & set(B)):
        if any(fnmatchcase(n, g) for g in gaps):
            continue
        X, Y = (np.array([[p[:3] for p in e] for e in E[n]], float) for E in (A, B))
        mid = X.mean(1)
        d, u = Y[:, 1] - Y[:, 0], mid[:, None] - Y[None, :, 0]
        t = np.clip((u * d[None]).sum(2) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
        if (np.linalg.norm(u - t[..., None] * d[None], axis=2).min(1) < near).any():
            return n
    return None


def together(nets):
    """Several finished nets of one material in one table"""
    n, out = 0, dict(points=[], quads=[], owner=[], on_line=defaultdict(set), sharp=[], strength=[], radius=[], names=set(), faults=[], counted={}, apart=[])
    woven = dict(lids={}, parts=[], left_out=[], divided={}, matched=dict(points=0, face_to_face=0, not_matched=[]))
    stayed = []
    for m in nets:
        out["points"].append(np.asarray(m["points"], float)), out["quads"].append(np.asarray(m["quads"], int) + n)
        out["owner"] += list(m["owner"])
        for (a, b), x in m["on_line"].items():
            out["on_line"][int(a) + n, int(b) + n] |= x
        out["sharp"] += [(int(a) + n, int(b) + n) for a, b in np.asarray(m["sharp"], int).reshape(-1, 2)]
        for k in ("strength", "radius"):
            out[k].append(np.asarray(m[k], float).reshape(-1))
        out["names"] |= set(m["names"])
        out["faults"] += [f for f in m["faults"] if f not in out["faults"]]
        out["counted"] |= rows(m)
        out["apart"] += list(m.get("apart") or ())
        w = m["woven"]
        woven["lids"] |= w["lids"]
        woven["parts"] += [t for t in w["parts"] if t not in woven["parts"]]
        woven["left_out"] += w.get("left_out") or []
        woven["divided"] |= w.get("divided") or {}
        if w.get("matched") and not any(w["matched"] is x for x in stayed):
            stayed.append(w["matched"])
            for k in ("points", "face_to_face", "not_matched"):
                woven["matched"][k] += w["matched"][k]
        n += len(m["points"])
    P, Q = np.vstack(out["points"]), np.vstack(out["quads"])
    half = P[Q].mean(1)[:, 1] >= -1e-6
    woven["after"] = weave.score(P, Q[half], out["on_line"], owner=[o for o, h in zip(out["owner"], half) if h])
    return dict(out, points=P, quads=Q, owner=np.array(out["owner"], object), strength=np.concatenate(out["strength"]), radius=np.concatenate(out["radius"]), woven=dict(woven, stayed=all(m["woven"].get("stayed") for m in nets)))
