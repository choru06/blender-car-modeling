"""The net that worked stays. Where a line moves by some mm its squares go along, each point at its own place on its line, and the squares between follow calmly.
Dividing the panels anew for every small move is what a modeller never does: another count here, a cut corner there, and a place that was clean folds. It is also most of the work.
A part of the car with a panel whose sides are named otherwise, or whose squares would not bear the move, is laid anew. The parts around it stay, and it takes their steps."""

import json
import time
from collections import defaultdict
from fnmatch import fnmatchcase

import cage
import direct
import edit
import numpy as np
import weave
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

helper = lambda n: n.startswith(("F_", "C_"))
LEAN = 0.12  # a square may lose so much of its shape before the net is laid anew
STANDS, FEW = 0.05, 0.004  # unless it is one of a few and still far from lying down


HURTS = {"SHEET_NICKED": 50.0, "SHEET_CRUMPLED": None, "SHEET_WAVY": None, "SHEET_BLOTCHED": None, "FLOW_ACROSS": 5.0, "SHEET_CROSS": 10.0}  # what a face may have got from its net. None: as many as it turns by, in degrees


STRETCH = (1.0, 0.86, 1.14, 0.74, 1.3)  # how much larger or smaller its squares are each time a part is laid again


def tried(kept, what, names):
    """On how many earlier bodies these panels were laid by the same words of the plan already"""
    count = 0
    for z in kept:
        said = json.loads(str(z["said"]))
        count += said["key"] == what and bool({_base(o) for o in said["owner"]} & set(names))
    return count


CALM = 25.0  # so much hurt on a whole part of the car, see HURTS, and its net is good enough to stay as it is


def key(part, carve, detach, ids=None):
    """What a net was laid for. The same words again, and it can stay"""
    return json.dumps(dict(panels=part["panels"], strips=part.get("strips"), even=(lambda e: f"{e} dense" if part.get("wide") else e)(round(float(part.get("even_mm") or 0))), carve=carve, detach=sorted(detach), **({"guides": part["guides"]} if part.get("guides") or part.get("guides") is False else {})), sort_keys=True)


def pack(n, lines, what, apart=()):
    """All that is needed of a finished net to lay it on moved lines"""
    names = sorted({x for found in n["on_line"].values() for x in found})
    E = [tuple(map(int, e)) for e in n["on_line"]]
    C = {k: np.asarray(n["woven"]["lids"].get(k, lines.curves[k].p), float) for k in names}
    plain = lambda x: x.item() if isinstance(x, np.generic) else x.tolist() if isinstance(x, np.ndarray) else sorted(x) if isinstance(x, (set, frozenset)) else str(x)
    said = dict(key=what, names=names, on=[sorted(n["on_line"][e]) for e in n["on_line"]], owner=[str(o) for o in n["owner"]], apart=list(apart), counts=rows(n), faults=n["faults"], made=sorted(n["names"]),
                woven={k: v for k, v in n["woven"].items() if k != "lids"}, lids=sorted(n["woven"]["lids"]), slim=sorted(n.get("slim", ())))  # fmt: skip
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
    bad = (now < 0.2) & (worse > LEAN) & (P[quads].mean(1)[:, 1] >= -1e-6)
    if bad.any():
        i = int(np.argmax(np.where(bad, worse, -1)))
        if now[bad].min() < STANDS or bad.sum() > FEW * len(quads) / 2:  # one square of a thousand that leans, but stands, is ironed out later. Laid anew for it, a clean roof got a net that folded in two other places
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


def follow(kept, what, lines, folds, usual, anew=None):
    """The kept nets for the same panels, on the lines as they are now. Every part of the car for itself: the doors keep theirs where only the wing is planned otherwise,
    and where the squares of one body had folded those of the next one are asked.
    anew: names of panels. The parts they belong to, up to the shut lines around them, are laid again. All others stay as they are, whatever else the plan says about squares.
    "hurt" among them or instead of them: every part whose metal has not come out well enough on any of the bodies, see CALM
    -> what cage.build would have returned as far as the sheets need it (None if nothing can stay), the panels that have to be laid anew, and why"""
    now, out, why, lost = json.loads(what), [], {}, None
    asked = [anew] if isinstance(anew, str) else list(anew or ())
    sore, asked = "hurt" in asked, [p for p in asked if p != "hurt"]
    lost, broken = set(now["panels"]), defaultdict(int)
    same = lambda quads, fs, names: (frozenset(names), len(fs), tuple(np.bincount(np.unique(quads[fs], return_counts=True)[1])))
    for z in kept:
        for names, fs in pieces(z["quads"], np.array(json.loads(str(z["said"]))["owner"], object)) if len(z.get("folded", ())) else ():
            broken[same(z["quads"], fs, names)] += bool(names & set(z["folded"]))
    offers, proven = [], set()
    for turn, z in enumerate(kept):
        said = json.loads(str(z["said"]))
        was = json.loads(said["key"])
        table = z["points"], z["quads"], np.array(said["owner"], object), [tuple(map(int, e)) for e in z["edges"]]
        offers += [(sum(z.get("hurt", {}).get(i, 0) for i in names), turn, len(offers) + k, z, said, was, table, names, fs) for k, (names, fs) in enumerate(pieces(table[1], table[2]))]
    for *_order, z, said, was, (P, quads, owner, edges), names, fs in sorted(offers, key=lambda x: x[:3]):  # of several bodies every part takes the net on which its metal came out calmest
        if not names & lost:
            continue
        tell = lambda text, names=names: why.update({i: text for i in names if i not in why})
        if sore and _order[0] >= CALM:
            tell(f"its best net so far left {_order[0]:.0f} degrees of folds and waves")
            continue
        if any(fnmatchcase(i, p) for i in names for p in asked):
            tell("it was asked for")
            continue
        if names & set(z.get("folded", ())):
            tell("its squares had folded")
            continue
        if broken[same(quads, fs, names)] > 1:  # an older body holds the very same squares. They have had their second chance
            continue
        if said["key"] != what and not (names <= set(now["panels"]) if asked else untouched(names, was, now)):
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
        strength, radius = cage.temper(sharp, on, {k: cage.from_the_front({x: y for x, y in r.items() if x in ("radius_mm", "fade_mm")}, lines.curves[k].p) for k, r in folds.items() if k in made}, lines, X, usual)
        w = said["woven"]
        out.append(dict(points=X, quads=to[quads[fs]], owner=owner[fs], on_line=on, sharp=sharp, strength=strength, radius=radius, names=made, faults=[tuple(f) for f in said["faults"] if _base(f[0]) in names],
                        counted={i: c for i, c in said["counts"].items() if _base(i) in names}, woven=dict(w, parts=[t for t in w["parts"] if set(t["part"]) & names], lids={n: new[n] for n in said["lids"] if n in new}, stayed=True), apart=[c for c in said["apart"] if was["carve"].get(c) in names], slim=set(said.get("slim", ())) & names))  # fmt: skip
        if "hurt" in z and sum(z["hurt"].get(i, 0) for i in names) < CALM:
            proven |= names
        lost -= names
    if out:
        out = together(out)
        out["proven"] = proven
        out["passed"] = {t: sorted(i for i in why if why[i] == t and i not in lost) for t in sorted(set(why.values()))}  # a net that came out calmer was there, and why it was not taken
    return out or None, lost, next((why[i] for i in sorted(lost) if i in why), "no net was kept" if lost else None)


def crushed(P, quads, least=0.12):
    """How far the squares of a net are from being squares at all: 0 as long as none leans over by more than a sharp corner asks for. Counted on one half of the car"""
    q = np.asarray(quads, int)
    q = q[np.asarray(P, float)[q].mean(1)[:, 1] >= -1e-6]
    if not len(q):
        return 0.0
    alone = (np.bincount(q.ravel())[q] == 1).any(1)  # two of its sides lie on the rim. Where that bends inwards it cannot be a square
    s = weave.squareness(P, q)
    return float(np.clip(least - np.where(alone, np.maximum(s, 0.0), s), 0, None).sum())


WAYS = [dict(free=f, stretch=x) for f, x in ((False, 0.9), (False, 1.12), (True, 1.0), (True, 0.9), (True, 1.12), (False, 0.8), (True, 0.8), (True, 1.25), (True, 0.72))]


def unpinched(n, curves, least=0.25, share=0.4):
    """A row that starts a few mm beside a corner or beside the next row and is as wide as all others one square further in: a wedge, and at its thin end the metal folds. Its point on the edge slides along the line
    until the row begins about as wide as it goes on. Corners stay, the other half of the car does the same. -> the points, how many slid"""
    P, Q = np.asarray(n["points"], float).copy(), np.asarray(n["quads"], int)
    names, faces, corner = defaultdict(set), defaultdict(int), defaultdict(int)
    for e, found in n["on_line"].items():
        for v in e:
            names[int(v)] |= {x for x in found if x in curves}
    for q in Q.tolist():
        for k in range(4):
            faces[tuple(sorted((q[k], q[(k + 1) % 4])))] += 1
            corner[q[k]] += 1
    rim = defaultdict(list)
    for (a, b), c in faces.items():
        if c == 1:
            rim[a].append(b), rim[b].append(a)
    twin, count = {}, 0
    if (P[:, 1] < -1).any():
        d, i = cKDTree(P * [1, -1, 1]).query(P)
        twin = {v: int(i[v]) for v in np.flatnonzero((d < 0.05) & (np.abs(P[:, 1]) > 0.5))}
    for q in Q.tolist():
        for k in range(4):
            a, b, c, d = (q[(k + i) % 4] for i in range(4))
            short, across = np.linalg.norm(P[a] - P[b]), np.linalg.norm(P[c] - P[d])
            if faces[tuple(sorted((a, b)))] != 1 or P[[a, b], 1].mean() < 0.5 or short > least * across:
                continue
            for v, w in ((a, b), (b, a)):
                if len(names[v]) != 1 or len(rim[v]) != 2 or corner[v] < 2 or abs(P[v, 1]) < 0.5:
                    continue
                on, name = rim[v][0] if rim[v][1] == w else rim[v][1], next(iter(names[v]))
                far = np.linalg.norm(P[on] - P[v])
                if name not in names[w] or name not in names[on] or far < 1.5 * short:
                    continue
                X = np.asarray(curves[name], float)
                tw, tv, to = (_spot(X, P[x])[0] for x in (w, v, on))
                if not (tw < tv < to or tw > tv > to):
                    continue
                p = _at(X, tw + min(share, share * across / (short + far)) * (to - tw))
                if np.linalg.norm(p - P[w]) > short:
                    P[v], count = p, count + 1
                    if v in twin:
                        P[twin[v]] = p * [1, -1, 1]
                    break
    return P, count


def uncrushed(n, curves, bad=0.04, well=0.45):
    """A few squares of a net that is good otherwise lie over themselves, mostly in a corner where two lines meet at a slant. Their points look for better places, first the ones amid the sheet,
    then, if that is not enough, the ones on a line along that line. Corners stay, and the other half of the car does the same. -> the points, how many squares were freed"""
    P, Q = np.asarray(n["points"], float).copy(), np.asarray(n["quads"], int)
    right = P[Q].mean(1)[:, 1] >= -1e-6
    first = right & (weave.squareness(P, Q) < bad)
    if not first.any() or first.sum() > 0.1 * right.sum():
        return P, 0
    names, of, beside = defaultdict(set), defaultdict(list), defaultdict(set)
    for e, found in n["on_line"].items():
        for v in e:
            names[int(v)] |= {x for x in found if x in curves}
    for f, q in enumerate(Q.tolist()):
        for k in range(4):
            of[q[k]].append(f), beside[q[k]].update((q[k - 1], q[(k + 1) % 4]))
    rim = {v for v, w in beside.items() if len(w) != len(of[v])}
    round_ = np.array([any(len(of[v]) == 1 for v in q) for q in Q.tolist()])  # two of its sides lie on the rim: where that bends inwards no place makes a square of it
    still = set(Q[round_].ravel().tolist())
    twin = {}
    if (P[:, 1] < -1).any():
        d, i = cKDTree(P * [1, -1, 1]).query(P)
        twin = {v: int(i[v]) for v in np.flatnonzero((d < 0.05) & (np.abs(P[:, 1]) > 0.5))}
    size = float(np.median(np.linalg.norm(P[Q] - P[np.roll(Q, -1, 1)], axis=2)))
    faces = lambda fs: np.cross(P[Q[fs, 2]] - P[Q[fs, 0]], P[Q[fs, 3]] - P[Q[fs, 1]])
    good = np.flatnonzero(weave.squareness(P, Q) > 0.4)
    near = cKDTree(P[Q[good]].mean(1)).query(P[Q].mean(1), k=min(7, len(good)))[1].reshape(len(Q), -1)
    out = faces(good)[near].sum(1)  # which way the sheet faces there. A square that lies upside down is square to itself

    def square(fs):
        s = weave.squareness(P, Q[fs])
        return np.where((faces(fs) * out[fs]).sum(1) > 0, s, -np.abs(s) - 0.2)

    every = np.arange(len(Q))

    def cost(fs):
        q = P[Q[fs]]
        short = np.linalg.norm(q - np.roll(q, -1, 1), axis=2).min(1) / size
        return float((np.clip(well - square(fs), 0, None) ** 2).sum() + 4 * (np.clip(0.2 - short, 0, None) ** 2).sum())

    for along_too in (False, True):
        now = right & ~round_ & (square(every) < bad)
        if not now.any():
            break
        who = {int(v) for v in Q[now].ravel()}
        who |= {w for v in who for w in beside[v]}
        free = [v for v in sorted(who - still) if P[v, 1] > 0.5 and ((v not in rim and not names[v]) or (along_too and len(names[v]) == 1))]
        step = 0.3 * size
        while step > 0.02 * size:
            moved_ = False
            for v in free:
                fs, old = of[v], P[v].copy()
                best, place = cost(fs) - 1e-5, None
                if names[v]:
                    X = np.asarray(curves[next(iter(names[v]))], float)
                    t, long = _spot(X, old)[0], max(edit.measure(X)[-1], 1e-6)
                    tries = [_at(X, float(np.clip(t + k * step / long, 0.01, 0.99))) for k in (-1, 1)]
                else:
                    q = P[Q[fs]]
                    N = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
                    N = N / (np.linalg.norm(N, axis=1)[:, None] + 1e-9)
                    N = N[np.argmax((N @ N.T).sum(1))]  # one folded square does not turn the sheet
                    a = np.cross(N, [0, 0, 1.0] if abs(N[2]) < 0.8 else [1.0, 0, 0])
                    a /= np.linalg.norm(a)
                    b = np.cross(N, a)
                    tries = [old + step * (np.cos(w) * a + np.sin(w) * b) for w in np.arange(8) * np.pi / 4]
                for p in tries:
                    P[v] = p
                    c = cost(fs)
                    if c < best:
                        best, place = c, p
                P[v] = old if place is None else place
                moved_ |= place is not None
                if v in twin:
                    P[twin[v]] = P[v] * [1, -1, 1]
            if not moved_:
                step *= 0.5
    after, X = square(every), P
    P = np.asarray(n["points"], float).copy()
    before = square(every)
    lack = lambda q: float(np.clip(bad - q[right], 0, None).sum())
    if lack(after) > 0.7 * lack(before):  # a sharp corner that asks for it stays as it was
        return P, 0
    return X, int((right & (before < bad)).sum() - (right & (after < bad)).sum())


def poles(quads):
    """Points amid a net where other than four edges meet. Each one is a place where the light turns a little"""
    E = np.unique(np.sort(np.vstack([np.asarray(quads, int)[:, [i, (i + 1) % 4]] for i in range(4)]), axis=1), axis=0, return_counts=True)
    ways, rim = np.bincount(E[0].ravel()), np.unique(E[0][E[1] == 1])
    ways[rim] = 4
    return int(((ways != 4) & (ways > 0)).sum())


def untangle(n, lines, what, folds, usual, lay, apart=(), divided=(), seconds=90.0, enough=0.1, former=(), ease=lambda n: n, proven=(), flow=None):
    """A part of the car with a square that has folded over itself is laid again, in other counts and, if that does not help, without taking its steps from the parts across the gaps.
    Squares that meet over a gap are a fine thing, a clean net of its own comes first. The net with the least crushed squares and the fewest poles stays. lay(names, rest, free, stretch)
    lays these panels beside the rest, ease frees what it can, see uncrushed. former: the nets of earlier bodies. One that made a nick there once is still better than a new one that is worse
    flow: says how badly the rows of a net cross its edges. No net with fewer poles is taken for one whose rows run better
    -> the net, and what was laid again"""
    told, t0 = [], time.time()

    def runs(m, f):
        """The same of one part of a net"""
        q = np.asarray(m["quads"])[f]
        mine = {tuple(sorted((int(a[k - 1]), int(a[k])))) for a in q for k in range(4)}
        return flow(dict(points=np.asarray(m["points"], float), quads=q, owner=np.asarray(m["owner"], object)[f], on_line={e: x for e, x in m["on_line"].items() if tuple(sorted(map(int, e))) in mine})) if flow else 0.0

    dear = lambda P, q: crushed(P, q) / enough + poles(q) / 12.0
    for names in [p for p, _ in pieces(n["quads"], n["owner"])]:
        if names <= set(proven):  # the metal came out calm on it, whatever a corner of the net looks like
            continue
        at = next(f for p, f in pieces(n["quads"], n["owner"]) if p == names)
        own = np.asarray(n["quads"])[at]  # the table changes with every part that is laid again
        was = crushed(n["points"], own)
        best, how = (dear(n["points"], own), None, was), None
        nicked, found, most = defaultdict(int), [], runs(n, at) + 0.05 if was < enough else np.inf
        for z in former:
            m, _, _ = follow([dict(z, folded=[])], what, lines, folds, usual)
            m = m and ease(m)
            for part, f in pieces(m["quads"], m["owner"]) if m else ():
                if part == names:
                    q = np.asarray(m["quads"])[f]
                    kind = len(f), poles(q)
                    nicked[kind] += bool(names & set(z.get("folded", ())))
                    if runs(m, f) > most:
                        continue
                    found.append((dear(m["points"], q), kind, crushed(m["points"], q), z, sorted({i for p, _ in pieces(m["quads"], m["owner"]) if p != part for i in p})))
        for cost, kind, lack, z, others in found:
            if nicked[kind] < 2 and cost < 0.7 * best[0]:  # what made a nick twice will make it again
                best, how = (cost, ease(follow([dict(z, folded=others)], what, lines, folds, usual)[0]), lack), dict(former=True)
        rest, lost, _ = follow([dict(pack(n, lines, what, apart), folded=sorted(names))], what, lines, folds, usual) if was >= enough or best[1] is not None else (None, None, None)
        if lost != names:
            continue
        for way in WAYS if best[2] >= enough else ():
            if time.time() - t0 > seconds:
                break
            try:
                m = lay(names, rest, **way)
            except ValueError:
                continue
            cost = dear(m["points"], m["quads"])
            if cost < 0.7 * best[0] and not (rest and slit(rest, m, divided)):
                best, how = (cost, m, crushed(m["points"], m["quads"])), way
        if best[1] is not None:
            n = together([rest, best[1]]) if rest else best[1]
            told.append(dict(panels=sorted(names), crushed=round(was, 2), now=round(best[2], 2), **how))
    return n, told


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
    n, out = 0, dict(slim=set(), points=[], quads=[], owner=[], on_line=defaultdict(set), sharp=[], strength=[], radius=[], names=set(), faults=[], counted={}, apart=[])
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
        out["slim"] |= set(m.get("slim", ()))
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
