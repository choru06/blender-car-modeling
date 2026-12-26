"""What the parts of a car are, how each is made, and how two of them meet.

Every panel of the plan gets a role. Two roles that meet have one kind of joint: how wide it is, who stands proud, how round each edge is and what lies in it. So a
bumper sits tight on its fender while a door keeps its gap, side glass lies below its frame, and cladding lies on the metal instead of beside it.
The same table says what cannot be: a shut line through one pressing, two parts grown together, a car without a tail lamp. Sources: references/structure.md"""

from collections import defaultdict
from fnmatch import fnmatchcase

import numpy as np
from quality import check
from scipy.spatial import cKDTree

# role: (how it is made, who gives way: the lower number stays where it is drawn)
ROLES = {
    "side": ("press", 0),  # body side outer: pillars, roof rail, quarter panel, sill. One pressing, welded
    "roof": ("press", 0),
    "fender": ("press", 0),  # bolted on
    "hood": ("hem", 2),
    "front_door": ("hem", 2),
    "rear_door": ("hem", 3),
    "gate": ("hem", 2),  # tailgate or boot lid
    "fuel_door": ("hem", 4),
    "front_bumper": ("mould", 1),
    "rear_bumper": ("mould", 1),
    "cladding": ("mould", 5),  # arches, sill, door guards: laid on to the panel
    "skid": ("mould", 4),  # guards and blades set into a bumper
    "grille": ("mould", 4),
    "mesh": ("mould", 6),
    "frame": ("mould", 4),  # black frame around the side windows, on the door
    "trim": ("trim", 6),  # bright strips, belt moulding
    "cowl": ("mould", 5),
    "spoiler": ("mould", 3),
    "headlamp": ("lens", 3),
    "tail_lamp": ("lens", 3),
    "fog_lamp": ("lens", 5),
    "reflector": ("lens", 6),
    "windscreen": ("glass", 5),
    "rear_glass": ("glass", 5),
    "door_glass": ("glass", 7),
    "fixed_glass": ("glass", 6),
    "roof_glass": ("glass", 5),
    "plate": ("mould", 6),
}
EDGE = {"hem": 1.1, "press": 1.8, "mould": 1.2, "lens": 1.5, "glass": 1.5, "trim": 0.8}  # mm, radius the outer edge rolls in with
ROUNDER = {"cladding": 3.0}  # arch and sill mouldings are thick plastic with a rounded shoulder, in every photo a light band runs along it
DOORS = ("front_door", "rear_door")
BUMPERS = ("front_bumper", "rear_bumper")
MOVING = {"hood": "rear", "front_door": "front", "rear_door": "front", "gate": "top"}
STEEL = {r for r, (make, _) in ROLES.items() if make in ("hem", "press")}
NEEDED = ("hood", "fender", "front_door", "side", "roof", "gate", "front_bumper", "rear_bumper", "headlamp", "tail_lamp", "windscreen", "rear_glass", "door_glass")

# (A, B): gap and its usual range, how far A stands above B, how deep the joint is, and its kind
#   open: something moves here   fit: two fixed parts side by side   laid: A lies on B, no gap at all   seal: glass in rubber
_J = [
    ("hood", "fender", 3.5, (2.0, 5.0), -1.0, 28, "open"),
    ("hood", "headlamp", 5.0, (3.0, 10.0), 0.0, 24, "open"),
    ("hood", "front_bumper", 5.5, (3.0, 10.0), 0.0, 24, "open"),
    ("hood", "grille", 5.5, (3.0, 10.0), 0.0, 24, "open"),
    ("hood", "cowl", 6.0, (4.0, 14.0), 6.0, 24, "open"),
    ("hood", "windscreen", 8.0, (5.0, 25.0), 6.0, 28, "open"),
    ("hood", "trim", 5.0, (3.0, 8.0), 0.0, 20, "open"),
    ("hood", "side", 4.0, (3.0, 6.0), -0.5, 24, "open"),
    ("fender", "front_door", 4.0, (3.0, 5.0), 0.5, 28, "open"),
    ("front_door", "rear_door", 4.5, (3.0, 5.5), 0.5, 28, "open"),
    ("rear_door", "side", 4.0, (3.0, 5.0), 0.5, 28, "open"),
    ("front_door", "side", 4.0, (3.0, 6.0), 0.0, 28, "open"),
    ("frame", "roof", 5.0, (3.0, 10.0), 0.0, 20, "open"),
    ("frame", "side", 4.0, (3.0, 6.0), 0.0, 20, "open"),
    ("frame", "frame", 4.5, (3.0, 5.5), 0.0, 20, "open"),
    ("door", "cladding", 5.0, (3.0, 9.0), 0.0, 20, "open"),
    ("gate", "side", 3.5, (2.0, 5.0), -0.4, 28, "open"),
    ("gate", "roof", 6.0, (4.0, 9.0), 0.0, 28, "open"),
    ("gate", "tail_lamp", 3.5, (2.0, 5.0), 0.0, 20, "open"),
    ("gate", "rear_bumper", 6.0, (4.0, 10.0), 0.0, 24, "open"),
    ("spoiler", "roof", 5.0, (3.0, 9.0), 0.0, 24, "open"),
    ("spoiler", "side", 4.0, (3.0, 7.0), 0.0, 24, "open"),
    ("fuel_door", "side", 3.0, (2.0, 4.0), -0.3, 20, "open"),
    ("fuel_door", "fender", 3.0, (2.0, 4.0), -0.3, 20, "open"),
    ("front_bumper", "fender", 1.0, (0.5, 3.0), 0.0, 9, "fit"),
    ("rear_bumper", "side", 1.0, (0.5, 3.0), 0.0, 9, "fit"),
    ("headlamp", "fender", 2.0, (1.0, 3.0), 0.0, 12, "fit"),
    ("headlamp", "front_bumper", 2.0, (1.0, 3.5), 0.0, 12, "fit"),
    ("headlamp", "grille", 2.0, (1.0, 3.5), 0.0, 12, "fit"),
    ("tail_lamp", "side", 2.0, (1.0, 3.0), 0.0, 12, "fit"),
    ("tail_lamp", "rear_bumper", 2.0, (1.0, 3.5), 0.0, 12, "fit"),
    ("roof", "side", 1.0, (0.5, 20.0), 0.0, 9, "fit"),
    ("spoiler", "gate", 1.5, (0.8, 3.0), 0.0, 9, "fit"),
    ("spoiler", "rear_glass", 2.0, (1.0, 6.0), 2.0, 9, "fit"),
    ("fog_lamp", "front_bumper", 1.5, (0.8, 3.0), -1.5, 9, "fit"),
    ("grille", "front_bumper", 1.0, (0.5, 3.0), 0.0, 9, "fit"),
    ("mesh", "any", 1.0, (0.5, 3.0), -3.0, 9, "fit"),
    ("skid", "any", 1.0, (0.5, 3.0), 0.0, 9, "fit"),
    ("reflector", "any", 0.8, (0.5, 2.0), -0.4, 6, "fit"),
    ("plate", "any", 1.0, (0.5, 3.0), 0.0, 9, "fit"),
    ("cladding", "cladding", 1.0, (0.5, 3.0), 0.0, 9, "fit"),
    ("cladding", "front_bumper", 1.0, (0.5, 3.0), 0.0, 9, "fit"),
    ("cladding", "rear_bumper", 1.0, (0.5, 3.0), 0.0, 9, "fit"),
    ("cladding", "fender", 0.6, (0.4, 1.5), 3.2, 6, "laid"),
    ("cladding", "side", 0.6, (0.4, 1.5), 3.2, 6, "laid"),
    ("frame", "door", 1.0, (0.5, 2.0), 0.0, 6, "fit"),
    ("trim", "door", 3.5, (0.5, 6.0), 1.0, 7, "fit"),  # the rubber lip below a belt moulding, seen as a dark line
    ("trim", "any", 0.6, (0.4, 2.0), 1.5, 6, "laid"),
    ("trim", "trim", 1.5, (0.6, 5.0), 0.0, 9, "fit"),
    ("trim", "frame", 1.0, (0.5, 2.0), 1.0, 6, "fit"),
    ("trim", "door_glass", 2.0, (1.0, 4.0), 5.0, 8, "seal"),
    ("trim", "windscreen", 2.0, (1.0, 5.0), 1.5, 6, "seal"),
    ("cowl", "windscreen", 1.5, (0.8, 4.0), 1.0, 8, "seal"),
    ("cowl", "any", 2.0, (1.0, 5.0), 0.0, 9, "fit"),
    ("frame", "door_glass", 2.5, (1.5, 4.0), 4.0, 7, "seal"),
    ("frame", "fixed_glass", 2.0, (1.0, 4.0), 1.0, 5, "seal"),
    ("side", "windscreen", 4.0, (2.0, 7.0), 1.5, 7, "seal"),
    ("roof", "windscreen", 4.0, (2.0, 7.0), 1.0, 7, "seal"),
    ("side", "rear_glass", 4.0, (2.0, 7.0), 1.0, 7, "seal"),
    ("gate", "rear_glass", 4.0, (2.0, 7.0), 1.0, 7, "seal"),
    ("side", "door_glass", 4.0, (2.0, 6.0), 1.0, 12, "open"),  # a door without a frame
    ("roof", "door_glass", 4.0, (2.0, 6.0), 1.0, 12, "open"),
    ("side", "fixed_glass", 3.0, (1.5, 6.0), 1.0, 6, "seal"),
    ("roof", "roof_glass", 6.0, (3.0, 9.0), 0.0, 9, "seal"),
    ("door", "door_glass", 3.0, (1.5, 5.0), 5.0, 8, "seal"),
]
KIN = {"front_door": ("door",), "rear_door": ("door",)}

# words found in the names of panels, the first that fits
_WORDS = [
    ("fuel_door", "fuel*"), ("reflector", "reflect*"), ("reflector", "refl*"), ("windscreen", "screen*"), ("windscreen", "windsc*"), ("windscreen", "windsh*"), ("rear_glass", "rearglass*"), ("rear_glass", "backlight*"), ("roof_glass", "sunroof*"), ("roof_glass", "roofglass*"),
    ("fixed_glass", "glassq*"), ("fixed_glass", "quarterglass*"), ("door_glass", "glass*"), ("frame", "win*"), ("frame", "frame[a-z]*"), ("tail_lamp", "tail*lamp*"), ("tail_lamp", "taillight*"), ("tail_lamp", "lampr*"), ("fog_lamp", "fog*"), ("headlamp", "head*"), ("headlamp", "lamp*"),
    ("cladding", "clad*"), ("cladding", "rocker*"), ("cladding", "sill*"), ("cladding", "arch*"), ("cowl", "cowl*"), ("trim", "strip*"), ("trim", "belt*"), ("trim", "mould*"), ("spoiler", "spoil*"), ("mesh", "mesh*"), ("grille", "grill*"), ("skid", "guard*"), ("skid", "skid*"),
    ("rear_bumper", "bumperr*"), ("rear_bumper", "rearbumper*"), ("front_bumper", "bumper*"), ("front_bumper", "nose*"), ("plate", "plate*"), ("hood", "hood*"), ("hood", "bonnet*"), ("fender", "fender*"), ("fender", "wing*"), ("front_door", "doorf*"), ("rear_door", "doorr*"), ("front_door", "door*"),
    ("gate", "gate*"), ("gate", "tailgate*"), ("gate", "boot*"), ("gate", "trunk*"), ("roof", "roof*"), ("side", "quarter*"), ("side", "pillar*"), ("side", "side*"),
]  # fmt: skip


def edge(role):
    """Radius of the outer edge, mm"""
    return ROUNDER.get(role, EDGE[ROLES[role][0]])


def base(name):
    return str(name).split("~")[0].split(".")[0]


def roles_of(panels, said=None):
    """panel -> role. What the plan says counts first, then the name of the panel. -> roles, names that say nothing"""
    said = said or {}
    check(isinstance(said, dict), 'anatomy holds panel patterns with their role, like {"Hood*": "hood"}')
    for k, r in said.items():
        check(r in ROLES or r == "none", f"anatomy.{k}: {r} is no role. Take one of " + ", ".join(ROLES) + ", or none")
    out, mute = {}, []
    for p in sorted({base(p) for p in panels}):
        r = next((r for k, r in said.items() if fnmatchcase(p, k)), None) or next((r for r, w in _WORDS if fnmatchcase(p.lower(), w)), None)
        if r is None:
            mute.append(p)
        elif r != "none":
            out[p] = r
    return out, mute


def _way(X, p, reach=12.0):
    """The way a line runs where it passes p, or None if it does not"""
    d = np.linalg.norm(X - p, axis=1)
    a, b = X[:-1], X[1:]
    t = np.clip(((p - a) * (b - a)).sum(1) / np.maximum(((b - a) ** 2).sum(1), 1e-12), 0, 1)
    if np.linalg.norm(a + t[:, None] * (b - a) - p, axis=1).min() > 1.5:
        return None
    near = np.flatnonzero(d <= max(reach, np.sort(d)[min(2, len(d) - 1)] + 1e-6))
    w = X[near[-1]] - X[near[0]]
    return w / np.linalg.norm(w) if np.linalg.norm(w) > 1e-6 else None


def borders(panels, roles, places, C, longest=400.0):
    """Two parts that meet along a side of the plan which has no line: the border is there on the car, so it gets its line, lying on the sheet that the other lines span at its two ends.
    -> panels with the new names in them, {name: points}. places: corner -> point"""
    met = defaultdict(set)
    for p, sides in panels.items():
        for s in (x for side in sides for x in ([side] if isinstance(side, str) else side)):
            ends = [k.strip() for k in s.split(">")]
            if ":" not in s and len(ends) == 2 and p in roles:
                met[frozenset(ends)].add(roles[p])
    new, names = {}, {}
    for ends, who in met.items():
        if len(who) < 2 or len(ends) < 2 or not all(k in places for k in ends):
            continue
        a, b = sorted(ends)
        A, B = (np.asarray(places[k], float) for k in (a, b))
        chord, long = B - A, np.linalg.norm(B - A)
        if not 3 < long <= longest:
            continue
        ways = []
        for p in (A, B):
            T = np.array([w for w in (_way(np.asarray(X, float), p) for X in C.values()) if w is not None]).reshape(-1, 3)
            t = chord.copy()
            if len(T) > 1:
                _, size, V = np.linalg.svd(T)
                if size[1] > 0.25 * size[0]:  # lines that cross here span the sheet
                    t = chord - (chord @ V[2]) * V[2]
            ways.append((chord + t * long / max(np.linalg.norm(t), 1e-9)) / 2 if np.linalg.norm(t) > 0.5 * long else chord)
        t = np.linspace(0, 1, max(5, int(long // 5) + 1))[:, None]
        names[ends] = f"Border_{a}_{b}"
        new[names[ends]] = (2 * t**3 - 3 * t**2 + 1) * A + (t**3 - 2 * t**2 + t) * ways[0] + (3 * t**2 - 2 * t**3) * B + (t**3 - t**2) * ways[1]

    def named(s):
        if not isinstance(s, str):
            return [named(x) for x in s]
        ends = [k.strip() for k in s.split(">")]
        n = names.get(frozenset(ends)) if ":" not in s and len(ends) == 2 else None
        return f"{n}: {s}" if n else s

    return {p: [named(s) for s in sides] for p, sides in panels.items()} if new else panels, new


def joint(a, b):
    """How two roles meet -> gap_mm, usual, up_mm (a above b), deep_mm, kind, lips (a, b), known. The table is read both ways round"""
    for r in _J:
        for x, y, turn in ((a, b, 1), (b, a, -1)):
            if (r[0] == x or r[0] in KIN.get(x, ())) and (r[1] == y or r[1] in KIN.get(y, ())):
                return _told(r, a, b, turn, True)
    for r in _J:
        for x, turn in ((a, 1), (b, -1)):
            if r[0] == x and r[1] == "any":
                return _told(r, a, b, turn, True)
    moves = (a in MOVING) != (b in MOVING)
    return _told((a, b, 4.0 if moves else 1.5, (1.0, 7.0), 0.0, 20 if moves else 9, "open" if moves else "fit"), a, b, 1, False)


def _told(r, a, b, turn, known):
    laid = r[6] == "laid"
    lips = [edge(x) for x in (a, b)]
    if laid:
        lips[1 if turn > 0 else 0] = 0.0  # the panel below runs on under the part that lies on it
    return dict(gap_mm=r[2], usual=r[3], up_mm=r[4] * turn, deep_mm=float(r[5]), kind=r[6], lips=tuple(lips), over=(a if turn > 0 else b) if laid else None, known=known)


def beside(m, edges, reach=14.0):
    """For every edge of an opening the panels on its two sides, (own, other), and how far the metal turns there in degrees. Where the net ends the other one is whatever part has its rim there"""
    P, Q, own = np.asarray(m["points"], float), np.asarray(m["quads"], int), [base(o) for o in m["owner"]]
    faces = defaultdict(list)
    for f, q in enumerate(Q.tolist()):
        for i in range(4):
            faces[tuple(sorted((q[i], q[(i + 1) % 4])))].append(f)
    rim = [e for e, f in faces.items() if len(f) == 1]
    u = np.linspace(0, 1, 9)[None, :, None]
    if rim:
        a, b = P[[e[0] for e in rim]], P[[e[1] for e in rim]]
        dense, who = (a[:, None] * (1 - u) + b[:, None] * u).reshape(-1, 3), np.repeat(np.arange(len(rim)), 9)
        tree = cKDTree(dense)
    out, n = {}, np.cross(P[Q[:, 2]] - P[Q[:, 0]], P[Q[:, 3]] - P[Q[:, 1]])
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-9
    turn = lambda a, b: float(np.degrees(np.arccos(np.clip(n[a] @ n[b], -1, 1))))
    for e in edges:
        f = faces.get(e, [])
        if len(f) == 2:
            out[e] = [(own[f[0]], own[f[1]]), (own[f[1]], own[f[0]])], turn(*f)
        elif len(f) == 1:
            votes, bent = defaultdict(float), {}
            for x in (0.2, 0.5, 0.8):
                p = P[e[0]] * (1 - x) + P[e[1]] * x
                d, k = tree.query(p, k=min(60, len(dense)))
                for d_, k_ in zip(np.atleast_1d(d), np.atleast_1d(k)):
                    r = rim[who[k_]]
                    if d_ < reach and r != e and not {*r} & {*e} and faces[r][0] != f[0] and own[faces[r][0]] != own[f[0]]:
                        votes[own[faces[r][0]]] += 1 / (1 + d_)
                        bent.setdefault(own[faces[r][0]], turn(f[0], faces[r][0]))
                        break
            best = max(votes, key=votes.get) if votes else None
            out[e] = [(own[f[0]], best)], bent.get(best, 0.0)
    return out


def shape(m, part, deep, roles, asked):
    """Width, depth and the look of both lips for every edge that opens. asked: edges whose width the plan gives itself.
    -> part, deep, rows (edge, panel, lip_mm, up_mm, kind), joints as they were found, and which panel touches which, how and over how many mm.

    One line is one joint. A belt moulding meets glass, a black frame and a pillar on its way, but its gap does not change there: what needs room to move decides,
    then the longest of them"""
    sides, P = beside(m, list(part)), np.asarray(m["points"], float)
    size = {e: float(np.linalg.norm(P[e[0]] - P[e[1]])) for e in part}
    lines = defaultdict(list)
    for e, names in m["on_line"].items():
        e = tuple(sorted(map(int, e)))
        for n in names:
            if e in part and not n.startswith(("F_", "C_")):
                lines[n].append(e)
    bent, meet = defaultdict(list), {}
    for e, (two, turns) in sides.items():
        bent[frozenset(two[0])].append(turns)
    for e, (two, _) in sides.items():
        a, b = two[0]
        if b is not None and roles.get(a) and roles.get(b):
            j = joint(roles[a], roles[b])
            if j["kind"] == "laid" and np.median(bent[frozenset(two[0])]) > 16:  # around a corner nothing lies on anything: there the two stand side by side
                j = dict(j, kind="fit", gap_mm=max(j["gap_mm"], 0.8), over=None)
            meet[e] = j
    for n, E in lines.items():
        by = defaultdict(float)
        for e in E:
            if e in meet and e not in asked:
                j = meet[e]
                by[j["gap_mm"], j["kind"], j["over"], j["deep_mm"], j["usual"]] += size[e]
        if len(by) < 2:
            continue
        gap, kind, over, deep_, usual = max(by, key=lambda k: (k[1] == "open", by[k]))
        for e in E:
            if e in meet and e not in asked:
                j = meet[e]
                if kind == "laid" and over not in [roles[p] for p in sides[e][0][0]]:
                    j = dict(j, gap_mm=gap, kind="fit" if j["kind"] == "laid" else j["kind"], over=None)
                else:
                    j = dict(j, gap_mm=gap, kind=kind if kind == "laid" else "fit" if j["kind"] == "laid" else j["kind"], over=over if kind == "laid" else None, deep_mm=deep_ if kind == "open" else min(j["deep_mm"], deep_))
                meet[e] = j
    owner, grown = [base(o) for o in m["owner"]], defaultdict(set)
    for f, q in enumerate(np.asarray(m["quads"], int).tolist()):
        for i in range(4):
            grown[tuple(sorted((q[i], q[(i + 1) % 4])))].add(owner[f])
    part, deep, rows, found, touch = dict(part), dict(deep), [], defaultdict(lambda: [0.0, None, [], []]), defaultdict(float)
    for e, two in grown.items():
        if len(two) == 2 and e not in part:
            touch[(*sorted(two), "one")] += float(np.linalg.norm(P[e[0]] - P[e[1]]))
    for e, (two, _) in sides.items():
        (a, b), r = two[0], roles.get(two[0][0])
        if e not in meet:
            if b is None and r:  # nothing beside it: a wheel arch, the lower edge of a bumper
                rows.append((e, a, max(1.2, edge(r)), np.nan, "free"))
            continue
        j, ra, rb = meet[e], r, roles[b]
        if e not in asked:
            part[e], deep[e] = j["gap_mm"], j["deep_mm"]
        k = tuple(sorted((ra, rb)))
        found[k][0] += size[e]
        touch[(*sorted((a, b)), j["kind"])] += size[e]
        found[k][1] = joint(*k)
        found[k][2].append(part[e])
        found[k][3] += [part[e]] if e in asked else []
        for x, (p, _) in enumerate(two):
            mine, other, up = (ra, rb, j["up_mm"]) if x == 0 else (rb, ra, -j["up_mm"])
            gives = ROLES[mine][1] > ROLES[other][1] or (ROLES[mine][1] == ROLES[other][1] and mine < other)
            kind = ROLES[mine][0] if j["kind"] != "laid" else "over" if mine == j["over"] else "under"
            rows.append((e, p, 0.0 if kind == "under" else edge(mine), up if gives else 0.0, kind))
    return part, deep, rows, {k: dict(length_mm=round(v[0]), width_mm=round(float(np.median(v[2])), 2), given_mm=round(float(np.median(v[3])), 2) if v[3] else None, **{x: v[1][x] for x in ("gap_mm", "usual", "up_mm", "kind", "known")}) for k, v in found.items()}, [[*k, round(v)] for k, v in sorted(touch.items())]


def audit(m, roles, mute, part, joints, style=NEEDED):
    """What cannot be on a real car -> rows of (code, where, message, severity, extra)"""
    out = []
    for p in mute:
        out.append(("ROLE_UNKNOWN", p, "The name of this panel does not say what part of the car it is. Name its role in anatomy, so that its joints and edges come out right.", "REVIEW", {}))
    have = set(roles.values())
    for r in style:
        if r not in have:
            out.append(("PART_MISSING", r, f"No panel of this car is a {r.replace('_', ' ')}. Either it has not been drawn yet or its role is wrong.", "REVIEW", {}))
    P, Q, own = np.asarray(m["points"], float), np.asarray(m["quads"], int), [base(o) for o in m["owner"]]
    edge = defaultdict(list)
    for f, q in enumerate(Q.tolist()):
        for i in range(4):
            edge[tuple(sorted((q[i], q[(i + 1) % 4])))].append(own[f])
    grown, split = defaultdict(list), defaultdict(list)
    for e, two in edge.items():
        if len(two) != 2 or two[0] == two[1] or P[list(e), 1].mean() < -1:
            continue
        ra, rb = roles.get(two[0]), roles.get(two[1])
        if not ra or not rb:
            continue
        if ra != rb and e not in part:
            grown[tuple(sorted((ra, rb)))].append(e)
        if ra == rb and e in part and ra in STEEL:
            split[ra].append((e, tuple(sorted(two))))
    long = lambda E: sum(float(np.linalg.norm(P[a] - P[b])) for a, b in E)
    lids = {r for e, two in edge.items() if e in part for r in (roles.get(p) for p in two) if r == "fuel_door"}
    for (a, b), E in grown.items():
        if long(E) > 25 and not {a, b} & lids:  # a fuel door is on one side only
            j = joint(a, b)
            out.append(("PARTS_GROWN_TOGETHER", f"{a} and {b}", f"These are two parts on a real car, but over {long(E):.0f} mm no gap lies between them. Name the line there in gaps. Usual width {j['gap_mm']} mm.", "REVIEW", dict(at_mm=np.round(P[list(E[len(E) // 2])].mean(0)).astype(int).tolist())))
    for r, rows in split.items():
        E = [e for e, _ in rows]
        if long(E) > 25:
            names = sorted({n for _, two in rows for n in two})
            out.append(("SPLIT_IN_ONE_PRESSING", r, f"A shut line of {long(E):.0f} mm runs through the {r.replace('_', ' ')} ({', '.join(names[:4])}), but that is one pressing. A character line, a change of paint or a wrong role.", "REVIEW", dict(at_mm=np.round(P[list(E[len(E) // 2])].mean(0)).astype(int).tolist())))
    for (a, b), j in joints.items():
        lo, hi = j["usual"]
        if j["given_mm"] is not None and not lo - 0.01 <= j["given_mm"] <= hi + 0.01:
            out.append(("GAP_UNUSUAL", f"{a} and {b}", f"The plan asks for {j['given_mm']} mm. Between these two it is {lo} to {hi} mm on nearly every car. Measure it in a close view, or leave it out of gaps and the table takes {j['gap_mm']} mm.", "REVIEW", dict(mm=j["given_mm"])))
    return out
