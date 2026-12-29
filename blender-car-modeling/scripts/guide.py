"""Guide lines: helpers for the flow of the squares, and nothing else.

A drawn line is on the car: it shapes the metal, it may be a crease or a gap, and a photo can prove it wrong. A guide is not on the car. It only cuts a panel in two for the net,
so that the rows can follow the edges on both sides of it. Take it away and the metal is the same to the last tenth of a millimetre.

The net finds its own guides. A panel whose rows would run askew to its edges is tried with one cut after the other, on the shape alone first, and the best few are laid and relaxed for real.
A modeller, or an agent, may add some where that is not enough: "guides": {"Fender": [["node or [x, y, z]", "node or [x, y, z]"]]}. An empty list keeps a panel as it is."""

from collections import defaultdict
from fnmatch import fnmatchcase

import along
import numpy as np
import shell_net as net
from quality import check, squareness

ASKEW = 0.30  # a panel that costs less than this is left alone. 0 is a net of rectangles along the edges
BETTER = 0.75  # what a guide has to bring the cost down to, or it is not worth its pole
MOST = 2  # cuts for one panel
TRIED = 5  # cuts that are laid for real


def ring(p):
    """The outline as pieces in order: [(piece, is its start a corner)]"""
    return [(q, k == 0) for side in p["sides"] for k, q in enumerate(side)]


def place(q, t):
    return q["path"].at(q["a"] + t * (q["b"] - q["a"]))


def long(q):
    return abs(q["b"] - q["a"]) * q["path"].length


def cut(p, one, other, label):
    """Two panels out of one. one, other: (piece of the outline, share of the way along it)"""
    import cage

    marks, at = ring(p), []
    for i, t in sorted((one, other), reverse=True):
        q, named = marks[i]
        if t * long(q) < 4:
            at = [a + 0 for a in at]
            at.append(i)
        elif (1 - t) * long(q) < 4:
            at.append((i + 1) % len(marks))
        else:
            m = q["a"] + t * (q["b"] - q["a"])
            marks[i : i + 1] = [(dict(q, b=m), named), (dict(q, a=m), True)]
            at = [a + 1 if a > i else a for a in at]
            at.append(i + 1)
    i, j = sorted(at)
    if j - i in (0, len(marks)):
        return None
    here = lambda k: place(marks[k][0], 0.0)
    line = cage.spoke(here(i), here(j), np.zeros(3), f"{p['id']}:{label}")
    out = []
    for a, b, seam in ((i, j, dict(line, a=1.0, b=0.0)), (j, i, line)):
        run, k = [], a
        while k != b:
            run.append(marks[k])
            k = (k + 1) % len(marks)
        ring_ = [(q, named or n == 0) for n, (q, named) in enumerate(run)] + [(seam, True)]
        out.append(dict(p, id=f"{p['id']}.g{len(out) + 1}", sides=cage.grouped([(q,) for q, _ in ring_], [named for _, named in ring_])))
    return out


def lay(parts, size, given, rounds=0):
    """The squares these panels would get by themselves: points, squares, the edges that lie on lines. None where they do not close"""
    import cage
    import weave

    try:
        patches, _ = cage.corners_of([dict(p, sides=[[dict(q) for q in side] for side in p["sides"]]) for p in parts], (), 1)
        corners = net.split(patches, 3.0)
        rows = net.edges(patches, 3.0)
        counts = cage.allocate(patches, rows, None, size, {})
        own = cage.spacing(rows, counts, None, size)
        P, Q, chain, _owner = net.mesh(patches, rows, counts, corners, cage.settle(rows, cage.flow(patches, rows, counts, own), own, 0.8))
        Q, lines = net.unify(Q), defaultdict(set)
    except ValueError:
        return None
    for r, ids in zip(rows, chain):
        if not r["bridge"]:
            for a, b in zip(ids[:-1], ids[1:]):
                lines[tuple(sorted((int(a), int(b))))] |= r["names"]
    if rounds:
        P = weave.relax(P, Q, lines, given, set(), rounds, size=size)
    return P, Q, lines


def cost(got):
    """How far these squares are from rectangles that run along the edges, per area. Long ones and single poles count a little"""
    if got is None:
        return 9.0
    P, Q, lines = got
    C = P[Q]
    area = np.linalg.norm(np.cross(C[:, 2] - C[:, 0], C[:, 3] - C[:, 1]), axis=1) + 1e-9
    turn = along.off(P, Q, along.field(P, Q, lines)[0])
    l = np.linalg.norm(np.roll(C, -1, 1) - C, axis=2) + 1e-9
    a, b = l[:, 0] + l[:, 2], l[:, 1] + l[:, 3]
    each = 6 * np.clip(1 - squareness(P, Q), 0, 1.5) ** 2 + 1.5 * (turn / 45) ** 2 + 0.15 * np.clip(np.log2(np.maximum(a, b) / np.minimum(a, b)) - 1, 0, 4) ** 2
    return float((each * area).sum() / area.sum())


def cuts(p):
    """Every way across the panel that meets the outline on both sides at an angle a square could stand in, best looking first"""
    import cage

    marks, n = ring(p), cage.net_normal(cage.angles(p))
    size = sum(long(q) for q, _ in marks)
    spots = []
    for i, (q, _named) in enumerate(marks):
        k = max(1, int(round(long(q) / (size / 24))))
        for j in range(k):
            t = j / k
            d = [place(q, min(1, t + 0.02)) - place(q, t)]
            if j == 0:
                r = marks[i - 1][0]
                d = [*d, place(r, 0.98) - place(r, 1.0)]
            else:
                d = [*d, place(q, max(0, t - 0.02)) - place(q, t)]
            spots.append((i, t, place(q, t), [x / (np.linalg.norm(x) + 1e-9) for x in d], j == 0))
    X = np.array([s[2] for s in spots])
    out = []
    for a in range(len(spots)):
        for b in range(a + 1, len(spots)):
            way = X[b] - X[a]
            far = float(np.linalg.norm(way))
            if spots[a][0] == spots[b][0] or far < 0.04 * size or far > 0.42 * size:
                continue
            way /= far
            # the four corners the cut makes, in degrees. Less than 40 is a needle
            turn = [np.degrees(np.arccos(np.clip(x @ w, -1, 1))) for s, w in ((spots[a], way), (spots[b], -way)) for x in s[3]]
            if min(turn) < 40:
                continue
            others = [k for k in range(len(X)) if k not in (a, b, (a + 1) % len(X), a - 1, (b + 1) % len(X), (b - 1) % len(X))]
            rel = X[others] - X[a]
            side = np.cross(way, rel) @ n
            t = rel @ way
            if ((np.abs(side) < 0.02 * size) & (t > 0) & (t < far)).any():  # it runs along an edge or across one
                continue
            out.append((spots[a][:2], spots[b][:2], max(abs(x - 90) for x in turn)))
    return [x[:2] for x in sorted(out, key=lambda x: x[2])]


def find(p, size, given, strips=(), depth=0):
    """The cuts this panel needs, and what they save: [(one, other)], told. Mostly none"""
    if any(fnmatchcase(p["id"], k) for k in strips):
        return [p], None
    before = cost(lay([p], size, given, 14))
    if before < ASKEW:
        return [p], None
    rough = []
    for one, other in cuts(p)[:140]:
        parts = cut(p, one, other, f"guide{depth}")
        if parts is None:
            continue
        got = lay(parts, size, given)
        if got is not None:
            rough.append((cost(got), one, other, parts))
    best = None
    for _, one, other, parts in sorted(rough, key=lambda x: x[0])[:TRIED]:
        now = cost(lay(parts, size, given, 14))
        if best is None or now < best[0]:
            best = now, one, other, parts
    if best is None or best[0] > BETTER * before:
        return [p], dict(panel=p["id"], cost=round(before, 2), guides=0)
    out, told = best[3], dict(panel=p["id"], cost=round(before, 2), after=round(best[0], 2), guides=1)
    return out, told


def drawn(p, asked, nodes, near=15.0):
    """The panel cut where somebody asked for it: [[from, to]], each a node or a point on its outline"""
    parts = [p]
    for n, (a, b) in enumerate(asked):
        ends = [np.asarray(nodes[x] if isinstance(x, str) else x, float) for x in (a, b)]
        done = None
        for i, part in enumerate(parts):
            marks = ring(part)
            spot = []
            for e in ends:
                t = np.linspace(0, 1, 201)
                d = np.array([np.linalg.norm(place(q, t) - e, axis=1) for q, _ in marks])
                k = np.unravel_index(int(d.argmin()), d.shape)
                spot.append((float(d[k]), (int(k[0]), float(t[k[1]]))))
            if max(s[0] for s in spot) <= near:
                done = i, cut(part, spot[0][1], spot[1][1], f"drawn{n}")
                break
        check(done is not None and done[1] is not None, f"guides: {p['id']} has no two places on its outline for {a} > {b}")
        parts[done[0] : done[0] + 1] = done[1]
    return parts


# Corners that stay square. Subdivision rounds whatever it is given, so the net has to say which corners are to hold and which may go round.
SQUARE = (58.0, 125.0)  # degrees between the two outer edges
SOFT = 0.6  # of the width of the strips: a corner rounder than this is meant to be round, and rows go round it


def _way(q, at_start, far):
    """Which way a piece leaves its end, seen over so many mm"""
    n = max(long(q), 1e-6)
    a, b = (place(q, 0.0), place(q, min(1.0, far / n))) if at_start else (place(q, 1.0), place(q, max(0.0, 1 - far / n)))
    return (b - a) / (np.linalg.norm(b - a) + 1e-9)


def squared(patches):
    """Where a pillar meets a rail the two frames were cut on the slant, like the corners of a picture frame, and the squares of both leaned towards that cut. On a car the rail runs through and the pillar
    stands below it, all rows square to each other. So the slanted cut is laid straight wherever two slim strips meet about square, and not where the corner is a round one: there the rows go round it.
    Changes patches, returns what was done"""
    told = []
    for A in patches:
        for B in patches:
            if A is B or any(t["panels"] == sorted((A["id"], B["id"])) for t in told):
                continue
            hit = None
            for i, s in enumerate(A["sides"]):
                for j, r in enumerate(B["sides"]):
                    if len(s) == len(r) == 1 and s[0]["bridge"] and r[0]["bridge"] and s[0].get("free") and max(np.linalg.norm(place(s[0], 0) - place(r[0], 1)), np.linalg.norm(place(s[0], 1) - place(r[0], 0))) < 3:
                        hit = i, j
            if hit is None:
                continue
            i, j = hit
            cut_, n = A["sides"][i][0], 4
            wide = float(np.linalg.norm(place(cut_, 1) - place(cut_, 0)))
            before, after = A["sides"][i - 1][-1], A["sides"][(i + 1) % n][0]  # in A the side before ends where the cut starts, the side after starts where it ends
            b_after, b_before = B["sides"][(j + 1) % n][0], B["sides"][j - 1][-1]  # and in B the other way round
            ends = [(0, before, False, b_after, True), (1, after, True, b_before, False)]
            corner = None
            for end, qa, sa, qb, sb in ends:
                turn = [np.degrees(np.arccos(np.clip(_way(qa, sa, d) @ _way(qb, sb, d), -1, 1))) for d in (0.3 * wide, 1.5 * wide)]
                o, g = place(cut_, end), place(cut_, 1 - end)
                inward = (g - o) / max(wide, 1e-9)
                if _way(qa, sa, wide) @ inward > 0.2 and _way(qb, sb, wide) @ inward > 0.2:  # the cut lies between the two: this is the outer corner
                    corner = end, qa, sa, qb, sb, turn
            if corner is None:
                continue
            end, qa, sa, qb, sb, turn = corner
            slim = lambda p, k: wide < 0.8 * max(sum(map(long, p["sides"][k - 1])), 1e-6) and wide < 0.8 * sum(map(long, p["sides"][(k + 1) % n]))
            if not (SQUARE[0] < turn[1] < SQUARE[1]) or not slim(A, i) or not slim(B, j) or turn[0] > turn[1] + 90 * SOFT * 0.5:
                continue
            passes = lambda q, s: min(q["a"], q["b"]) > 0.02 or max(q["a"], q["b"]) < 0.98 if s is None else 0.02 < (q["a"] if s else q["b"]) < 0.98  # its line goes on beyond this corner
            if not passes(qa, sa) and (passes(qb, sb) or long(qa) < long(qb)):
                continue  # B is the one that runs through, and its turn comes
            g = place(cut_, 1 - end)
            t = np.linspace(0, 1, 201)
            foot = float(t[int(np.linalg.norm(place(qb, t) - g, axis=1).argmin())])
            away = foot if sb else 1 - foot
            if not 0.02 < away < 0.6 or away * long(qb) < 6:
                continue
            m = qb["a"] + foot * (qb["b"] - qb["a"])
            import cage

            M = place(qb, foot)
            across = cage.spoke(M, g, np.zeros(3), f"{A['id']}:square{len(told)}") | {"free": True}
            back = dict(across, a=1.0, b=0.0)
            tip = dict(qb, b=m) if sb else dict(qb, a=m)  # from the corner to the foot, as B goes along it
            flip = lambda q: dict(q, a=q["b"], b=q["a"])
            if end == 0:  # A: ... > o | o > g | g > ...   becomes   ... > o | o > m | m > g > ...
                A["sides"][i], A["sides"][(i + 1) % n] = [tip], [across, *A["sides"][(i + 1) % n]]
                B["sides"][j], B["sides"][(j + 1) % n][0] = [back], dict(qb, a=m)
            else:  # A: ... > g | g > o | o > ...   becomes   ... > g > m | m > o | o > ...
                A["sides"][i - 1], A["sides"][i] = [*A["sides"][i - 1], back], [tip]
                B["sides"][j], B["sides"][j - 1][-1] = [across], dict(qb, b=m)
            told.append(dict(panels=sorted((A["id"], B["id"])), through=A["id"], degrees=round(float(turn[1])), at_mm=np.round(place(cut_, end)).astype(int).tolist()))
    return told
