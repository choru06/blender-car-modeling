"""Polygon cage from approved lines. Every panel edge is a named line, and the plan is fixed before any face exists.

No solver decides the shape here. Lines become edge chains, facing chains get the same number of
points, panels are filled between them, and subdivision only rounds the result.
"""

from collections import Counter, defaultdict
from copy import deepcopy
from fnmatch import fnmatchcase
from pathlib import Path
import dense
import guide
import re
import numpy as np
from quality import check, flag, read, write
import shell_net as net
import weave
from shell_plan import _half
from sheet import FOLD_MM

FIELDS = {
    "line_approval", "object", "root", "nodes", "panels", "stage", "creases", "rows", "even_mm", "sag_mm", "longest_mm",
    "snap_mm", "push_mm", "leave_out", "level", "guide_mm", "base_p95_mm", "check_mm", "check", "max_aspect",
    "fold_radius_mm", "quad_budget", "design", "section_mm", "layout", "names", "drop", "exceptions",
}  # fmt: skip
EDGE_ROLES = ("shut", "opening", "assembly", "glass", "hard_edge", "soft_roll", "trim")


class Lines:
    """Approved curves of one half, reachable with or without the .direct suffix."""

    def __init__(self, saved, bindings):
        one = [n for n in saved if n.endswith(".direct")]
        y = np.concatenate([np.asarray(saved[n]["points_mm"])[:, 1] for n in one]) if one else np.ones(1)
        self.side = float(np.sign(np.median(y))) or 1.0
        self.curves, self.short, self.roles, self.parts = {}, {}, {}, {}
        for n, c in saved.items():
            if n.endswith(".opposite"):
                continue
            p = net.Path(n, c["points_mm"], c["cyclic"])
            if not c["cyclic"]:
                p = net.Path(n, _half(p, self.side))
            self.curves[n] = p
            self.short[n.removesuffix(".direct")] = n
            self.roles[n] = bindings.get(n, {}).get("role")

    def rename(self, names):
        """A layout speaks of HoodSide. This car may draw it as three curves, so they are joined here."""
        for alias, parts in names.items():
            parts = [self.name(k) for k in (parts if isinstance(parts, list) else [parts])]
            if len(parts) == 1:
                self.short[alias] = parts[0]
                continue
            left = [self.curves[k].p for k in parts]
            check(not any(self.curves[k].closed for k in parts), f"{alias}: join open curves only")
            run = left.pop(0)
            while left:
                gaps = [(np.linalg.norm(e[0] - e[1]), i, a, b) for i, q in enumerate(left)
                        for a, b, e in ((0, 0, (run[0], q[0])), (0, 1, (run[0], q[-1])), (1, 0, (run[-1], q[0])), (1, 1, (run[-1], q[-1])))]
                gap, i, a, b = min(gaps, key=lambda g: g[0])
                check(gap < 25, f"{alias}: {gap:.0f} mm between its parts")
                q = left.pop(i)
                q = q if b == 0 else q[::-1]
                run = np.vstack([run, q[1:]]) if a else np.vstack([q[::-1], run[1:]])
            self.curves[alias] = net.Path(alias, run)
            self.short[alias] = alias
            self.roles[alias] = self.roles[parts[0]]
            self.parts[alias] = parts

    def name(self, text):
        text = text.strip()
        found = text if text in self.curves else self.short.get(text)
        check(found, f"No approved curve named {text}")
        return found

    def __getitem__(self, text):
        return self.curves[self.name(text)]


def locate(text, lines, nodes):
    """Read one point. Curve@start, @end, @center, @0.4, @x=-985, Curve*Other for a crossing, or a node name."""
    if not isinstance(text, str):
        q = np.asarray(text, float)
        check(q.shape == (3,), "A point needs x, y, z in mm")
        return q
    text = text.strip()
    if text in nodes:
        return nodes[text]
    if "*" in text:
        a, b = (lines[k] for k in text.split("*"))
        t = np.linspace(0, 1, 1201)
        gap = np.array([b.near(q)[1] for q in a.at(t)])
        i = int(gap.argmin())
        check(gap[i] < 60, f"{text}: these curves stay {gap[i]:.0f} mm apart")
        return a.at(t[i])
    check("@" in text, f"Unknown point {text}. Name it in nodes or write Curve@start")
    name, where = text.split("@", 1)
    c = lines[name]
    if where in ("start", "end"):
        return c.at(float(where == "end"))
    m = re.fullmatch(r"(front|rear|upper|lower|outer|inner)(?:\+(0?\.\d+))?", where)
    if m:
        # Names an end by where it lies on the car, so a layout does not depend on the drawing direction.
        a, b = c.at(0.0), c.at(1.0)
        axis, sign = dict(front=(0, -1), rear=(0, 1), upper=(2, 1), lower=(2, -1), outer=(1, 1), inner=(1, -1))[m[1]]
        va, vb = (abs(q[1]) if axis == 1 else q[axis] for q in (a, b))
        first = sign * va >= sign * vb
        t = float(m[2] or 0)
        return c.at(t if first else 1 - t)
    if where == "top":
        p = c.at(np.linspace(0, 1, 4001))
        return p[int(p[:, 2].argmax())]
    if where == "center":
        i = int(np.abs(c.p[:, 1]).argmin())
        return c.p[i] * [1, 0, 1] if abs(c.p[i, 1]) < 5 else c.p[i]
    m = re.fullmatch(r"([xyz])=(-?[\d.]+)", where)
    if m:
        axis, value = "xyz".index(m[1]), float(m[2])
        p = c.at(np.linspace(0, 1, 4001))
        near = np.abs(p[:, axis] - value)
        check(near.min() < 40, f"{text}: the curve does not reach this position")
        return p[int(near.argmin())]
    if where in nodes or where in lines.short or where in lines.curves:
        q = nodes[where] if where in nodes else None
        return c.at(c.near(q)[0]) if q is not None else locate(f"{name}*{where}", lines, nodes)
    try:
        return c.at(float(where))
    except ValueError:
        raise ValueError(f"{text}: use start, end, front, rear, upper, lower, outer, inner, top, center, 0..1, x=, y=, z= or a node name") from None


class Plain(dict):
    """Open lines by their names, for locate"""

    def __init__(self, lines):
        super().__init__({n: net.Path(n, np.asarray(X, float), False) for n, X in lines.items()})
        self.curves, self.short = self, {}


def places(nodes, lines):
    """Every corner in mm, also those named by a line: Shoulder@start. One that speaks of a line that is not there is left out"""
    lines, at = Plain(lines), {}
    for k, v in nodes.items():
        if not isinstance(v, str) or v in at or all(n.strip() in lines for n in ([v.split("@")[0]] if "@" in v else v.split("*"))):
            at[k] = np.asarray(locate(v, lines, at), float)
    return at


def copy_bend(like, a, b, lines, nodes, snap, where):
    """A free edge that bends like a neighbouring line. Where nobody drew a line, the panel still has the crown of the car."""
    run = []
    for item in like:
        for q in piece(item, lines, nodes, snap, where):
            check("curve" in q, f"{where}: like follows drawn lines")
            run.append(lines.curves[q["curve"]].at(np.linspace(*q["span"], 200)))
    run = np.vstack(run)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(run, axis=0), axis=1))]
    u = np.array([0.15, 0.3, 0.45, 0.6, 0.75, 0.88])
    q = np.stack([np.interp(u, s / s[-1], c) for c in run.T], 1)
    chord = run[0] + (run[-1] - run[0]) * u[:, None]
    scale = np.linalg.norm(b - a) / max(np.linalg.norm(run[-1] - run[0]), 1e-6)
    return (a + (b - a) * u[:, None] + (q - chord) * min(scale, 1.0)).tolist()


def piece(text, lines, nodes, snap, where):
    """Curve: a > b follows a line. a > b alone is a free edge where no line exists."""
    if isinstance(text, dict):
        check(set(text) in ({"free", "via_mm"}, {"free", "like"}), f"{where}: a curved free edge needs free and via_mm or like")
        a, b = (locate(k, lines, nodes) for k in text["free"].split(">"))
        if "like" in text:
            return [dict(bridge=[a.tolist(), b.tolist()], via_mm=copy_bend(text["like"], a, b, lines, nodes, snap, where))]
        return [dict(bridge=[a.tolist(), b.tolist()], via_mm=text["via_mm"])]
    curve, _, path = text.rpartition(":")
    stops = [locate(k, lines, nodes) for k in path.split(">")]
    check(len(stops) >= 2, f"{where}: write a > b")
    if not curve:
        return [dict(bridge=[a.tolist(), b.tolist()]) for a, b in zip(stops[:-1], stops[1:])]
    c = lines[curve]
    out = []
    for a, b in zip(stops[:-1], stops[1:]):
        (ta, ga), (tb, gb) = c.near(a), c.near(b)
        check(max(ga, gb) <= snap, f"{where}: {curve} passes {max(ga, gb):.0f} mm from its end point")
        out.append(dict(curve=c.name, span=[ta, tb]))
    return out


def strings(side):
    if isinstance(side, str):
        yield side
    elif isinstance(side, dict):
        yield side["free"]
        yield from (side.get("like") or [])
    else:
        for k in side:
            yield from strings(k)


def merge(spec, folder):
    """A ready layout for a common body, with this car's own changes on top."""
    if not spec.get("layout"):
        check(not spec.get("drop"), "drop belongs to a layout")
        return spec
    path = (folder / spec["layout"]).resolve()
    if not path.is_file():
        path = Path(__file__).resolve().parents[1] / "references" / "layouts" / (spec["layout"].removesuffix(".json") + ".json")
    check(path.is_file(), "layout is a file beside this one or a name from references/layouts")
    base = read(path)
    check(set(base) <= {"about", "nodes", "panels"}, "A layout file holds about, nodes and panels")
    out = dict(spec)
    for want in spec.get("drop", []):
        check(any(fnmatchcase(k, want) for k in base["panels"]), f"drop {want} matches no panel of the layout")
    kept = {k: v for k, v in base["panels"].items() if not any(fnmatchcase(k, w) for w in spec.get("drop", []))}
    out["nodes"] = {**base["nodes"], **spec.get("nodes", {})}
    out["panels"] = {**kept, **spec.get("panels", {})}
    # Points nobody uses any more may speak of lines this car does not have.
    text = " ".join(t for p in out["panels"].values() for s in p for t in strings(s))
    seen, grow = set(), set(re.findall(r"[^\s:>*@]+", text))
    while grow - seen:
        seen |= grow
        grow = {w for k in seen & set(out["nodes"]) if isinstance(out["nodes"][k], str)
                for w in re.findall(r"[^\s:>*@]+", out["nodes"][k])}  # fmt: skip
    out["nodes"] = {k: v for k, v in out["nodes"].items() if k in seen}
    return out


def complete(spec, lines):
    """Say everything that is missing at once, with the panels that need it."""
    need = defaultdict(set)
    node = {k: set(re.findall(r"([^\s@*]+)(?=[@*])|(?<=\*)([^\s@*]+)", v)) for k, v in spec["nodes"].items() if isinstance(v, str)}
    node = {k: {x for pair in v for x in pair if x} for k, v in node.items()}
    for pid, sides in spec["panels"].items():
        for t in (t for s in sides for t in strings(s)):
            curve, _, path = t.rpartition(":")
            for n in ({curve.strip()} if curve else set()) | {x for k in path.split(">") for x in node.get(k.strip(), ())}:
                if n not in lines.curves and n not in lines.short:
                    need[n].add(pid)
    check(not need, "The layout needs lines this car does not have under that name. Map them in names, or drop the panels: "
          + "; ".join(f"{n} ({', '.join(sorted(p)[:4])})" for n, p in sorted(need.items())))  # fmt: skip


def layout(spec, lines):
    snap = float(spec.get("snap_mm", 7))
    check(0 < snap <= 15, "Use snap_mm in (0, 15]")
    nodes = {}
    for name, text in spec.get("nodes", {}).items():
        nodes[name] = locate(text, lines, nodes)
    patches = []
    for pid, sides in spec["panels"].items():
        check(len(sides) == 4, f"{pid}: a panel needs exactly four sides in order")
        made = []
        for side in sides:
            items = side if isinstance(side, list) else [side]
            made.append([p for item in items for p in piece(item, lines, nodes, snap, pid)])
        patches.append(dict(id=pid, sides=made))
    return patches, nodes, snap


def angles(p):
    """Pieces of the outline in order, each with the panel angle where it starts and whether that is a named corner."""
    flat = [(q, k == 0) for side in p["sides"] for k, q in enumerate(side)]
    ring = [q["path"].at(np.linspace(q["a"], q["b"], 9)) for q, _ in flat]
    loop = np.vstack([r[:-1] for r in ring])
    c = loop.mean(0)
    n = np.cross(loop - c, np.roll(loop, -1, 0) - c).sum(0)
    n /= max(np.linalg.norm(n), 1e-9)
    out = []
    for k, r in enumerate(ring):
        before = ring[k - 1]
        u, v = before[-1] - before[-3], r[2] - r[0]
        u, v = u - n * (u @ n), v - n * (v @ n)
        turn = np.degrees(np.arctan2(np.cross(u, v) @ n, u @ v)) if min(np.linalg.norm(u), np.linalg.norm(v)) > 1 else 0.0
        out.append((flat[k][0], float(180 - turn), flat[k][1]))
    return out


def net_normal(ring):
    loop = np.vstack([q["path"].at(np.linspace(q["a"], q["b"], 9))[:-1] for q, _, _ in ring])
    c = loop.mean(0)
    n = np.cross(loop - c, np.roll(loop, -1, 0) - c).sum(0)
    return n / max(np.linalg.norm(n), 1e-9)


def kinks(path, a, b, least=32.0, reach=22.0):
    """Places where one drawn line turns a corner. A lamp outline is often drawn in a single stroke."""
    size = abs(b - a) * path.length
    if size < 6 * reach:
        return []
    t = np.linspace(a, b, int(size / 4) + 1)
    p = path.at(t)
    k = max(1, int(round(reach / (size / (len(t) - 1)))))
    u, v = p[k:-k] - p[: -2 * k], p[2 * k :] - p[k:-k]
    cos = (u * v).sum(1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-9)
    turn = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    out = []
    for i in np.argsort(-turn):
        if turn[i] < least:
            break
        if min(i, len(turn) - 1 - i) >= k and all(abs(i - j) > 3 * k for j in out):
            out.append(int(i))
    return [float(t[i + k]) for i in sorted(out)]


def pin(patches):
    """Put a cage point on every such corner, so the rhythm of the quads cannot step over it. Where another panel has a corner just there, it is that one"""
    found, known = {}, defaultdict(set)
    for q in (q for p in patches for side in p["sides"] for q in side if not q["bridge"]):
        known[q["path"].name] |= {q["a"], q["b"]}
    for p in patches:
        for n, side in enumerate(p["sides"]):
            made = []
            for q in side:
                lo, hi = sorted((q["a"], q["b"]))
                inner = [] if q["bridge"] else kinks(q["path"], q["a"], q["b"])
                by = np.array(sorted(known[q["path"].name])) if inner else None
                inner = [float(by[np.abs(by - m).argmin()]) if np.abs(by - m).min() * q["path"].length < 22 else m for m in inner]
                inner = sorted({m for m in inner if lo < m < hi}, reverse=q["a"] > q["b"])
                marks = [q["a"], *inner, q["b"]]
                for m in marks[1:-1]:
                    found.setdefault(q["path"].name, set()).add(round(m, 2))
                made += [dict(q, a=a, b=b) for a, b in zip(marks[:-1], marks[1:])]
            p["sides"][n] = made
    return {k: len(v) for k, v in found.items()}


def halve(side, share=0.5):
    """Cut one side in two, in the middle or where its share ends. An existing point nearby is used before a new one is made."""
    size = np.array([abs(q["b"] - q["a"]) * q["path"].length for q in side])
    at = np.r_[0, np.cumsum(size)] / size.sum()
    k = int(np.abs(at - share).argmin())
    if 0 < k < len(side) and (abs(at[k] - share) < 0.2 * min(1, 2 * share, 2 - 2 * share) or size.sum() < 45):
        return side[:k], side[k:]
    k = int(np.searchsorted(at, share) - 1)
    q = side[k]
    m = q["a"] + (q["b"] - q["a"]) * (share - at[k]) / (at[k + 1] - at[k])
    return [*side[:k], dict(q, b=m)], [dict(q, a=m), *side[k + 1 :]]


def shares(size):
    """Where the pole of a three or five cornered panel belongs. With e = s(before) + s(after) for every side, each row meets a row of its own length
    (Tarini, closed-form quadrangulation of n-sided patches). Cut in the middle instead, a long side fans out over a short one."""
    e, n = np.asarray(size, float), len(size)
    g = lambda i: e[i % n]
    s = np.array([(g(i - 1) - g(i) + g(i + 1)) / 2 if n == 3 else (g(i - 1) + g(i) + g(i + 1) - g(i - 2) - g(i + 2)) / 2 for i in range(n)])
    s = np.maximum(s, 0.12 * e.mean())
    return s, np.array([s[i - 1] / (s[i - 1] + s[(i + 1) % n]) for i in range(n)])


def tips(p, below=42.0):
    """Two lines that leave a corner side by side, 25 degrees apart, are not two sides of a square but the two edges of one strip.
    One small square makes the point, and the strip begins behind it"""
    ring, more = angles(p), []
    out = []
    for k, (q, a, named) in enumerate(ring):
        before = ring[k - 1][0]
        long = lambda r: abs(r["b"] - r["a"]) * r["path"].length
        if not named or not 5 < a < below or len(ring) < 3:
            out.append([(q, a, named)])
            continue
        # a slanted end is no point: its short side runs from this sharp corner to a blunt one, and the strip goes on past both
        far = ring[(k + 1) % len(ring)] if long(q) < long(before) else ring[k - 1]
        if min(long(q), long(before)) < 0.35 * max(long(q), long(before)) and far[2] and 115 < far[1] < 175:
            out.append([(q, a, named)])
            continue
        d = min(8.0 / np.sin(np.radians(a) / 2), 0.45 * min(long(q), long(before)))
        if 2 * d * np.sin(np.radians(a) / 2) < 9:
            out.append([(q, a, named)])
            continue
        m, w = q["a"] + (q["b"] - q["a"]) * d / long(q), before["b"] - (before["b"] - before["a"]) * d / long(before)
        t, x, y = q["path"].at(q["a"]), q["path"].at(m), before["path"].at(w)
        inner = t + 1.3 * ((x + y) / 2 - t)
        flat = np.zeros(3)
        to, back = spoke(x, inner, flat, f"{p['id']}:tip{k}a"), spoke(inner, y, flat, f"{p['id']}:tip{k}b")
        more.append(dict(id=f"{p['id']}.tip{len(more) + 1}", sides=[[dict(q, b=m)], [to], [back], [dict(before, a=w)]]))
        out.append([(dict(back, a=1.0, b=0.0), 90.0, True), (dict(to, a=1.0, b=0.0), 180.0, False), (dict(q, a=m), 90.0, True)])
        ring[k - 1] = (dict(before, b=w), *ring[k - 1][1:])
        if k:
            out[k - 1][-1] = (dict(out[k - 1][-1][0], b=w), *out[k - 1][-1][1:])
        else:
            last_cut = w
    if more and len(out[0]) == 3:
        out[-1][-1] = (dict(out[-1][-1][0], b=last_cut), *out[-1][-1][1:])
    return [x for part in out for x in part], more


def spoke(a, b, lift, label):
    u = np.linspace(0, 1, 33)[:, None]
    path = net.Path("bridge:" + label, a + (b - a) * u + lift * (u - u * u))
    return dict(path=path, a=0.0, b=1.0, bridge=True, free=False)


def true_corners(patches, strips=(), tidy=False, plain=(), ways=None, cuts=None):
    """Each panel in the best way that leaves no side too short to hold a square. ways: {panel: 2, 1 or 0} where another way than the first was found better.
    cuts: {panel: the parts a guide line makes of it}, taken in the first way"""
    if not tidy:
        made, notes = corners_of([p for p in patches if base_name(p["id"]) not in plain], strips)
        return made + [dict(p) for p in patches if base_name(p["id"]) in plain], notes
    out, notes = [], []
    size = lambda side: sum(abs(q["b"] - q["a"]) * q["path"].length for q in side)
    for p in patches:
        if base_name(p["id"]) in plain and len(p["sides"]) == 4:
            out.append(dict(p))
            continue
        for way in range((ways or {}).get(base_name(p["id"]), 2), -1, -1):
            try:
                made, told = corners_of([dict(x, sides=[[dict(q) for q in side] for side in x["sides"]]) for x in ((cuts or {}).get(p["id"], [p]) if way == 2 else [p])], strips, way)
            except ValueError:
                if way == 0:
                    raise
                continue
            if way == 0 or min(size(side) for m in made for side in m["sides"]) > 5:
                break
        out += made
        notes += told
    return out, notes


TURNS = 8  # nets that are laid to turn over single panels, see choose
NICK = 13.0  # mm. A side of a panel shorter than this is no side


def corners_of(patches, strips=(), tidy=0):
    """Count the corners the outline really has. Most lamp, fender and bumper panels have five.
    Pretending they have four is what folds the quads, so three and five corners get one pole in the calm middle
    and six become two panels."""
    out, notes = [], []
    for p in (x for q in patches for x in ([q] if tidy < 2 or any(fnmatchcase(q["id"], k) for k in strips) else convex(q))):
        if any(fnmatchcase(p["id"], k) for k in strips):  # a rolled lip bends along the way and is still one strip
            ring, more = tips(p) if tidy else ([], [])
            if more:
                mark = [named for _, _, named in ring]
                flat = sorted((k for k, (_, a, named) in enumerate(ring) if named), key=lambda k: abs(ring[k][1] - 180))
                while sum(mark) > 4:
                    mark[flat.pop(0)] = False
                out += [*more, dict(p, sides=grouped(ring, mark))]
                notes.append(dict(panel=p["id"], tips=len(more)))
            else:
                out.append(p)
            continue
        ring, more = tips(p) if tidy else (angles(p), [])
        out += more
        if more:
            notes.append(dict(panel=p["id"], tips=len(more)))
        mark = [named for _, _, named in ring]
        extra = [k for k, (_, a, named) in enumerate(ring) if not named and 12 < a < 122]
        soft = [k for k, (_, a, named) in enumerate(ring) if named and 158 < a < 202]
        # A triangle written with a fourth corner on a straight side leaves one flat, pinched quad there.
        three = not extra and len(soft) == 1 and all(a < 125 for _, a, named in ring if named and not 158 < a < 202)
        if not extra and not three and sum(mark) == 4:
            out.append(dict(p, sides=grouped(ring, mark)))
            continue
        if three:
            mark[soft[0]] = False
        for k in extra:
            mark[k] = True
        flat = sorted((k for k, (_, a, named) in enumerate(ring) if named and 145 < a < 215), key=lambda k: abs(ring[k][1] - 180))
        while sum(mark) > 4 and flat:
            mark[flat.pop(0)] = False
        while sum(mark) > 4:  # a corner cut off by less than two snaps is one corner. Halved, such a side would fall into its own ends and no net closes there
            at_ = [k for k in range(len(ring)) if mark[k]]
            span = [sum(abs(q["b"] - q["a"]) * q["path"].length for q, _, _ in (ring[i % len(ring)] for i in range(k, j + len(ring) * (j <= k)))) for k, j in zip(at_, at_[1:] + at_[:1])]
            k = int(np.argmin(span))
            if span[k] >= NICK:
                break
            mark[max(at_[k], at_[(k + 1) % len(at_)], key=lambda i: ring[i][1])] = False
        n = sum(mark)
        if n > 6 or n < 3:
            check(not more and len(p["sides"]) == 4, f"{p['id']}: {n} corners. Split this panel")
            out.append(p)
            continue
        sides = grouped(ring, mark)
        notes.append(dict(panel=p["id"], corners=n))
        if n == 4:
            out.append(dict(p, sides=sides))
            continue
        at = lambda q, end: q["path"].at(q[end])
        corner = np.array([at(side[0], "a") for side in sides])
        length = [sum(abs(q["b"] - q["a"]) * q["path"].length for q in side) for side in sides]
        reach, share = shares(length) if tidy and n in (3, 5) else (np.ones(n), np.full(n, 0.5))
        cut = [halve(side, np.clip(f, min(0.5, 16 / size), 1 - min(0.5, 16 / size))) for side, f, size in zip(sides, share, length)]
        mid = np.array([at(b[0], "a") for _, b in cut])
        n_ = net_normal(ring)
        lift = 2 * n_ * ((mid.mean(0) - corner.mean(0)) @ n_)  # crown of the panel, without sliding sideways
        if n == 6:
            i = int(np.argmin([np.linalg.norm(corner[k] - corner[k + 3]) for k in range(3)]))
            line = spoke(corner[i], corner[i + 3], lift, p["id"])
            back = dict(line, a=1.0, b=0.0)
            out.append(dict(p, id=p["id"] + ".1", sides=[*sides[i : i + 3], [back]]))
            out.append(dict(p, id=p["id"] + ".2", sides=[*[sides[(i + k) % 6] for k in (3, 4, 5)], [line]]))
            continue
        near = 1 / reach
        middle = (mid * near[:, None]).sum(0) / near.sum() + lift / 2
        if tidy and sum(named for _, _, named in angles(p)) == 4 and crowded(ring, [*mid, middle]):  # a sliver has no room for a pole
            out[:] = [x for x in out if not str(x["id"]).startswith(p["id"] + ".tip")]
            out.append(p)
            notes[-1] = dict(panel=p["id"], corners=4, note="too narrow for a pole")
            continue
        rays = [spoke(m, middle, lift, f"{p['id']}:{k}") for k, m in enumerate(mid)]
        for k in range(n):
            j = (k - 1) % n
            made = [cut[j][1], cut[k][0], [rays[k]], [dict(rays[j], a=1.0, b=0.0)]]
            out.append(dict(p, id=f"{p['id']}.{k + 1}", sides=[[dict(q) for q in side] for side in made]))
    return out, notes


def convex(p, depth=0):
    """An outline with an inner corner, like an L, is two panels. The cut runs on from that corner in the direction one of its edges has"""
    ring = angles(p)
    inner = [k for k, (_, a, _) in enumerate(ring) if 222 < a < 335]
    if not inner or depth > 4 or len(ring) < 4:
        return [p]
    k = max(inner, key=lambda i: min(ring[i][1], 270))
    n = net_normal(ring)
    lines = [q["path"].at(np.linspace(q["a"], q["b"], max(9, int(abs(q["b"] - q["a"]) * q["path"].length / 6)))) for q, _, _ in ring]
    o, before, after = lines[k][0], lines[k - 1], lines[k]
    e1 = before[-1] - before[-1 - min(3, len(before) - 1)]
    e1 -= n * (e1 @ n)
    e1 /= np.linalg.norm(e1) + 1e-9
    e2 = np.cross(n, e1)
    flat = lambda x: np.stack([(x - o) @ e1, (x - o) @ e2], -1)
    v = flat(after[min(3, len(after) - 1)])
    best = None
    for way in (np.array([1.0, 0.0]), -v / (np.linalg.norm(v) + 1e-9)):
        side = np.array([-way[1], way[0]])
        for j, L in enumerate(lines):
            if j in (k, (k - 1) % len(ring)):
                continue
            q = flat(L)
            h, g = q @ side, q @ way
            for i in np.flatnonzero(h[:-1] * h[1:] <= 0):
                t = h[i] / (h[i] - h[i + 1] + 1e-12)
                far = g[i] + t * (g[i + 1] - g[i])
                if far > 4 and (best is None or far < best[0]):
                    best = (far, j, (i + t) / (len(q) - 1))
    if best is None:
        return [p]
    _, j, t = best
    q = ring[j][0]
    size = abs(q["b"] - q["a"]) * q["path"].length
    marks = [(piece_, named) for piece_, _, named in ring]
    near = 22.0
    if t * size < near:
        at = j
    elif (1 - t) * size < near:
        at = (j + 1) % len(ring)
    else:
        m = q["a"] + t * (q["b"] - q["a"])
        marks[j : j + 1] = [(dict(q, b=m), ring[j][2]), (dict(q, a=m), True)]
        at = j + 1
        if j < k:
            k += 1
    if at == k or (at - k) % len(marks) in (1, len(marks) - 1):
        return [p]
    here = lambda i: marks[i][0]["path"].at(marks[i][0]["a"])
    line = spoke(here(k), here(at), np.zeros(3), f"{p['id']}:inner{depth}")
    out = []
    for i, j, seam in ((k, at, dict(line, a=1.0, b=0.0)), (at, k, line)):
        run = []
        while i != j:
            run.append(i)
            i = (i + 1) % len(marks)
        ring_ = [(marks[x][0], marks[x][1] or y == 0) for y, x in enumerate(run)] + [(seam, True)]
        out.append(dict(p, id=f"{p['id']}.{'ab'[len(out)]}", sides=grouped([(x,) for x, _ in ring_], [m for _, m in ring_])))
    if any(sum(a < 140 for _, a, _ in angles(part)) < 3 for part in out):  # a sliver would be left
        return [p]
    return [x for part in out for x in convex(part, depth + 1)]


def crowded(ring, points, room=9.0):
    """New points that would come to lie on another edge of the same panel"""
    lines = [q["path"].at(np.linspace(q["a"], q["b"], max(3, int(abs(q["b"] - q["a"]) * q["path"].length / 3)))) for q, _, _ in ring]
    for x in points:
        d = sorted(float(np.linalg.norm(L - x, axis=1).min()) for L in lines)
        ends = min(float(np.linalg.norm(L[k] - x)) for L in lines for k in (0, -1))
        if d[0] < 3 and ends > 3 and d[1] < room or d[0] >= 3 and d[0] < room:
            return True
    return False


def grouped(ring, mark):
    """The outline as sides, a new one at every marked corner"""
    first, sides = mark.index(True), []
    for k in [*range(first, len(ring)), *range(first)]:
        if mark[k]:
            sides.append([])
        sides[-1].append(ring[k][0])
    return sides


def corner_faults(patches):
    """A panel that turns back on itself in the middle of a side always folds its quads there."""
    out = []
    for p in patches:
        for q, inside, named in angles(p):
            if named and not 12 < inside < 200:
                out.append((p["id"], q["path"].at(q["a"]), inside, "This panel corner is folded over. Move it or split the panel."))
            if not named and not 110 < inside < 235:
                out.append((p["id"], q["path"].at(q["a"]), inside, "The outline turns sharply inside one side. Make this point a panel corner."))
    return out


def rhythm(path, a, b, sag, longest):
    """Points sit closer where the line bends. A flat line needs almost none."""
    t = np.linspace(a, b, max(33, int(abs(b - a) * path.length / 8)))
    p = path.at(t)
    step = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.r_[0, np.cumsum(step)]
    even = np.linspace(0, s[-1], len(t))
    q = np.stack([np.interp(even, s, x) for x in p.T], 1)
    h = even[1]
    d = np.gradient(q, h, axis=0)
    k = np.linalg.norm(np.gradient(d, h, axis=0), axis=1)
    wide = max(3, int(110 / max(h, 1e-6)) | 1)  # shorter bends are drawing noise or a radius, not a reason for more rows
    k = np.convolve(np.pad(k, wide // 2, "edge"), np.ones(wide) / wide, "valid")[: len(q)]
    # Even density: one size everywhere, and never more than about 30 degrees of a real bend on one edge.
    need = np.maximum(1 / longest, k / 0.55) if sag is None else np.maximum(1 / longest, np.sqrt(k / (8 * sag)))
    total = np.r_[0, np.cumsum((need[1:] + need[:-1]) / 2 * h)]
    return float(total[-1]), even / s[-1], total / total[-1]


def flow(patches, rows, counts, x, rounds=8, share=0.6):
    """Let opposite sides agree on their rhythm. Without this a long plain edge ignores the corners it faces
    and the quads between them lean over."""
    x = [v.copy() for v in x]
    size = [r["path"].length * abs(r["span"][1] - r["span"][0]) for r in rows]
    for _ in range(rounds):
        want = [[] for _ in rows]
        for p in patches:
            place = []
            for side in p["sides"]:
                at, made = 0.0, []
                for q in side:
                    k = q["edge"]
                    same = rows[k]["ends"][0] == q["ends"][0]
                    t = x[k] if same else 1 - x[k][::-1]
                    made.append((k, same, at + t * size[k]))
                    at += size[k]
                place.append([(k, same, t / at) for k, same, t in made])
            for i in range(4):
                other = np.concatenate([t if j == 0 else t[1:] for j, (_, _, t) in enumerate(place[(i + 2) % 4])])
                other, at = 1 - other[::-1], 0
                for k, same, t in place[i]:
                    part = other[at : at + len(t)]
                    at += len(t) - 1
                    if len(part) == len(t) and part[-1] - part[0] > 1e-6:
                        g = (part - part[0]) / (part[-1] - part[0])
                        want[k].append(g if same else 1 - g[::-1])
        x = [(1 - share) * v + share * np.mean(w, 0) if w else v for v, w in zip(x, want)]
    return x


def cuts_across(row, x):
    """Largest distance between a drawn line and the straight edges that stand for it."""
    a, b = row["span"]
    p = row["path"].at(a + (b - a) * np.linspace(0, 1, 241))
    q = row["path"].at(a + (b - a) * x)
    u, w = q[:-1], np.diff(q, axis=0)
    t = np.clip(((p[:, None] - u) * w).sum(2) / np.maximum((w * w).sum(1), 1e-9), 0, 1)
    return float(np.linalg.norm(u + t[..., None] * w - p[:, None], axis=2).min(1).max())


def settle(rows, smooth, own, sag):
    """Even flow is worth having until it steps over a bend. Then the line keeps its own rhythm."""
    out = []
    for r, a, b in zip(rows, smooth, own):
        if r["bridge"] or len(a) < 3 or cuts_across(r, a) <= 1.5 * sag:
            out.append(a)
            continue
        tries = [a, (a + b) / 2, b]
        size = [cuts_across(r, x) for x in tries]
        # Slide single points toward the bend when neither rhythm reaches it.
        best = tries[int(np.argmin(size))].copy()
        now = min(size)
        for step in (0.08, 0.04, 0.02):
            for _ in range(6):
                before = now
                for k in range(1, len(best) - 1):
                    for d in (-step, step):
                        x = best.copy()
                        x[k] = np.clip(x[k] + d, x[k - 1] + 0.03, max(x[k - 1] + 0.03, x[k + 1] - 0.03))
                        got = cuts_across(r, x)
                        if got < now - 1e-6:
                            best, now = x, got
                if now > before - 0.05:
                    break
        out.append(best)
    return out


def tight(path, a, b, longest, least=11.0):
    """Squares that shrink towards a small corner and grow again calmly. A rounded corner of 20 mm drawn with two squares comes out as a chopped one.
    Returns how many are wanted, places and the running count, like rhythm"""
    n = max(24, int(abs(b - a) * path.length / 4))
    at = np.linspace(0, 1, n + 1)
    P = path.at(a + at * (b - a))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if s[-1] < 1e-6:
        return 1.0, at, at
    # how far the direction turns within 24 mm around each place, looked up on the whole line so that a corner at the end counts too
    full = path.at(np.linspace(0, 1, max(24, int(path.length / 4)) + 1))
    f = np.r_[0, np.cumsum(np.linalg.norm(np.diff(full, axis=0), axis=1))]
    get = lambda u: np.stack([np.interp(np.clip(u, 0, f[-1]), f, c) for c in full.T], 1)
    here = (a + at * (b - a)) * f[-1]
    w = min(12.0, f[-1] / 4)
    d0, d1 = get(here) - get(here - w), get(here + w) - get(here)
    d0, d1 = d0 / (np.linalg.norm(d0, axis=1)[:, None] + 1e-9), d1 / (np.linalg.norm(d1, axis=1)[:, None] + 1e-9)
    turn = np.arccos(np.clip((d0 * d1).sum(1), -1, 1))
    inside = (here > 0.7 * w) & (here < f[-1] - 0.7 * w)
    turn = np.where(inside, turn, 0)
    h = np.minimum(np.maximum(0.75 * w / np.maximum(turn, 1e-3), least), dense.at(longest, P))
    for order in (range(1, n + 1), range(n - 1, -1, -1)):  # neighbours differ by no more than about half
        for k in order:
            j = k - 1 if order.step > 0 else k + 1
            h[k] = min(h[k], h[j] + 0.42 * abs(s[k] - s[j]))
    load = np.r_[0, np.cumsum(np.diff(s) * 0.5 * (1 / h[1:] + 1 / h[:-1]))]
    return float(load[-1]), at, load / load[-1]


def spacing(rows, counts, sag, longest):
    out = []
    for r, n in zip(rows, counts):
        x = np.linspace(0, 1, n + 1)
        if not r["bridge"]:
            if sag is None:
                _, at, load = tight(r["path"], *r["span"], longest)
                out.append(np.interp(x, load, at))
                continue
            _, at, load = rhythm(r["path"], *r["span"], sag, longest)
            # Half even, half by bend. A pure bend rhythm would stretch the quads beside a tight corner.
            share = 0.5 if sag is not None else 0.2
            x = (1 - share) * x + share * np.interp(x, load, at)
        out.append(x)
    return out


def allocate(patches, rows, sag, longest, asked, twins=(), wanted=None):
    ideal = []
    size_of = lambda r: float(dense.at(longest, r["path"].at(np.linspace(*r["span"], 9))).mean()) if isinstance(longest, dense.Wide) else longest
    for r in rows:
        if r["bridge"]:
            ideal.append(max(1.0, r["length"] / size_of(r)))
        else:
            ideal.append(max(1.0, rhythm(r["path"], *r["span"], sag, longest)[0] if sag is not None else tight(r["path"], *r["span"], longest)[0]))
    fixed, sums = {}, []
    ids = {p["id"]: p for p in patches}
    for pid, pair in asked.items():
        if isinstance(pair, dict):  # by the name of the line, whatever became of the outline
            for line, count in pair.items():
                on = sorted({q["edge"] for p in patches if p["id"].split(".")[0].rstrip("~") == pid for side in p["sides"] for q in side if rows[q["edge"]]["path"].name == line})
                check(on, f"rows: {pid} has no side on {line}")
                sums.append((f"{pid} on {line}", on, int(count)))
            continue
        check(pid in ids and len(pair) == 2, f"rows: {pid} needs [along the first side, along the second side]")
        for k in (0, 1):
            if pair[k]:
                fixed[pid, k] = int(pair[k])
    # A panel may give a line fewer points than it wants, never so few that the edge cuts across its bend.
    ideal = np.array(ideal)
    bent = np.array([not r["bridge"] and i > 1.35 * r["length"] / size_of(r) for r, i in zip(rows, ideal)])  # a small corner needs nearly all of its points
    least = np.where([r["bridge"] for r in rows], 1, np.maximum(1, np.ceil(ideal * np.where(bent, 0.7, 0.5) - 0.05)))
    for (pid, k), n in fixed.items():  # a count set by hand may be lower than the rule allows. All other rows keep theirs
        for i in (k, k + 2):
            for p in ids[pid]["sides"][i]:
                least[p["edge"]] = min(least[p["edge"]], n)
    for _, on, count in sums:
        for k in on:
            least[k] = min(least[k], max(1, count // len(on)))
    lay = lambda least, sums: net.allocate(patches, rows, 1.0, ideal, fixed, least, twins, wanted=wanted, sums=[(on, count) for _, on, count in sums])
    for low in (least, None):
        try:
            return lay(low, sums)
        except ValueError:
            if not fixed and not sums:
                raise
    for i, (name, _, count) in enumerate(sums):  # say which wish is the one too many
        try:
            lay(None, sums[:i] + sums[i + 1 :])
        except ValueError:
            continue
        raise ValueError(f"rows: {name} cannot be {count}. The side opposite is made of more pieces, or a neighbour needs more")
    return lay(None, sums)


def facing(rows, beside):
    """Rows that lie along a part which is finished already: how many steps that part takes there. beside: {line: edges of that part as pairs of points}"""
    out = {}
    for k, r in enumerate(rows):
        for n in sorted(r["names"]) if not r["bridge"] else ():
            a, b = r["span"]
            if n not in beside:
                continue
            t = np.sort((np.array([[r["path"].near(np.asarray(x[:3]))[0] for x in e] for e in beside[n]]) - a) / (b - a), axis=1)
            t = t[(t[:, 1] > 0) & (t[:, 0] < 1)]
            edge = min(0.2, 6.0 / r["length"])
            if not len(t) or np.diff(np.clip(t, 0, 1), axis=1).sum() < 0.85:
                continue
            u = weave.apart(t.ravel(), 4.0 / r["length"])
            out[k] = max(out.get(k, 0), int(((u > edge) & (u < 1 - edge)).sum()) + 1)
    return out


def detach(patches, rows, gaps):
    """Door, wing and bonnet are parts of their own. Where a shut line divides them each side gets its own edge, so no row has to run on into the neighbour.
    Returns the part every patch belongs to and the edges that lie opposite each other"""
    ids = [p["id"] for p in patches]
    root = {i: i for i in ids}

    def top(i):
        while root[i] != i:
            i = root[i]
        return i

    open_ = lambda r: any(fnmatchcase(n, k) for n in r["names"] for k in gaps)
    for r in rows:
        if not open_(r):
            for u in r["users"][1:]:
                root[top(u)] = top(r["users"][0])
    twins = []
    for k in range(len(rows)):
        r = rows[k]
        if not open_(r) or len(r["users"]) != 2 or top(r["users"][0]) == top(r["users"][1]):
            continue
        a, b = r["users"]
        rows.append(dict(r, users=[b], names=set(r["names"])))
        r["users"] = [a]
        twins.append((k, len(rows) - 1))
        for p in patches:
            if p["id"] == b:
                for side in p["sides"]:
                    for q in side:
                        if q["edge"] == k:
                            q["edge"] = len(rows) - 1
    return {i: top(i) for i in ids}, twins


def weave_parts(pts, quads, owner, chain, rows, part, curves, longest, carve, gaps, snap, beside, about, banks=(), seen=None, creases=None):
    """Every detached part gets a net of its own. Where both sides of a gap came out with the same count their points stand face to face"""
    face = np.array([part[o] for o in owner], object)
    names = list(dict.fromkeys(face))
    P_, Q_, O_, L_, told, n = [], [], [], defaultdict(set), [], 0
    nets = []
    for c in names:
        mine = np.flatnonzero(face == c)
        q = net.unify(np.asarray(quads)[mine], [owner[i] for i in mine])
        lines = defaultdict(set)
        for r, ids in zip(rows, chain):
            if not r["bridge"] and part[r["users"][0]] == c:
                for a, b in zip(ids[:-1], ids[1:]):
                    lines[tuple(sorted((int(a), int(b))))] |= r["names"]
        used = np.unique(q)
        to = np.full(len(pts), -1)
        to[used] = np.arange(len(used))
        P, q = np.asarray(pts, float)[used], to[q]
        N, rel = net.normals(P, q), P - [about[0], 0, about[1] * 0.6]
        rel[:, 0] *= 0.35
        if (N * rel).sum() < 0:
            q = q[:, ::-1]
        lines = {(int(to[a]), int(to[b])): x for (a, b), x in lines.items()}
        panels = {base_name(owner[i]) for i in mine}
        here, seen = (weave.EFFORT, P.tobytes(), q.tobytes(), tuple(owner[i] for i in mine), tuple(sorted((e, tuple(sorted(x))) for e, x in lines.items()))), {} if seen is None else seen
        if here not in seen:  # the same part again, while another one is tried another way
            before = {k: X for k, X in curves.items()}
            got = weave.weave(P, q, [owner[i] for i in mine], lines, curves, longest, [j for j in carve if j[1] in panels], snap, gaps=(*gaps, *beside), creases=creases)
            seen[here] = deepcopy(got), {k: X for k, X in curves.items() if before.get(k) is not X}
        got, lids_ = deepcopy(seen[here])
        curves.update(lids_)
        nets.append(got)
        told.append(dict(part=sorted(panels), **got[4]))
    nets = weave.balance(nets, curves, gaps, longest, snap, beside, banks, creases=creases)
    for t, (X, q, own, lines, more) in zip(told, nets):
        t["done"], t["after"] = [*t["done"], *more], weave.score(X, q, lines, owner=own)
    nets, matched = weave.match(nets, curves, gaps, snap, beside, banks, longest, creases)
    lids = {f"{j[0]}_{i}": curves[f"{j[0]}_{i}"] for j in carve for i in range(4)}
    for P, q, own, lines, _ in nets:
        P_.append(P), Q_.append(q + n)
        O_ += own
        for (a, b), x in lines.items():
            L_[a + n, b + n] |= x
        n += len(P)
    Q = np.vstack(Q_)
    P = np.vstack(P_)
    return P, Q, O_, L_, dict(lids=lids, parts=told, matched=matched, left_out=[x for t in told for x in t["left_out"]], after=weave.score(P, Q, L_, owner=O_))


def overlap(pts, quads, owner):
    """No edge has metal on three sides. Where a finer division of a narrow panel makes one, the panels are named and get their plain sides back"""
    Q = np.asarray(quads)
    E = np.sort(np.stack([Q, np.roll(Q, -1, 1)], 2).reshape(-1, 2), 1)
    E, of = E[E[:, 0] != E[:, 1]], np.repeat(np.arange(len(Q)), 4)[E[:, 0] != E[:, 1]]
    kinds, at, many = np.unique(E, axis=0, return_inverse=True, return_counts=True)
    k = np.flatnonzero(many > 2)
    if len(k):
        who = sorted({str(owner[f]) for f in of[np.isin(at.ravel(), k)]})
        check(False, f"Three or more faces meet at an edge. Two panels overlap: {', '.join(who)}, near {np.asarray(pts)[kinds[k[0]]].mean(0).round().astype(int).tolist()}")


def base_name(o):
    return str(o).split("~")[0].split(".")[0]


def push(topo, target, limit, on_line):
    """Lift the points a little so the rounded skin meets the lines. Capped, so the bare cage stays true."""
    M = net.limit_matrix(topo).tocsr()
    nb = topo.nbr
    v = target.copy()
    share = np.array([0.0 if i in on_line else 0.4 for i in range(topo.n)])[:, None]
    for _ in range(12):
        move = v - target + 0.7 * (target - M @ v)
        # Between the lines a lone correction would itself become a wave, so neighbours share it.
        calm = np.array([move[nb[i]].mean(0) for i in range(topo.n)])
        move = (1 - share) * move + share * calm
        size = np.linalg.norm(move, axis=1)
        v = target + move * np.minimum(1, limit / np.maximum(size, 1e-9))[:, None]
    return v, M @ v


def spare(owner, pts, quads, counts_of):
    """Panels that would keep their shape with half the rows."""
    out = []
    for pid, (m, n, grid) in counts_of.items():
        for axis, size in ((0, m), (1, n)):
            if size < 4:
                continue
            g = pts[grid] if axis == 0 else pts[grid].transpose(1, 0, 2)
            keep = np.unique(np.r_[np.arange(0, size + 1, 2), size])
            t = np.arange(size + 1)
            thin = np.stack([[np.interp(t, keep, g[keep, j, c]) for c in range(3)] for j in range(g.shape[1])], 0)
            gap = np.linalg.norm(thin.transpose(2, 0, 1) - g, axis=2).max()
            if gap < 1.5:
                out.append(dict(panel=pid, rows=size, enough=len(keep) - 1, gap_mm=float(gap)))
    return out


TRIAL = 0.3  # share of the effort for a net that is only laid to be compared


def choose(first, laid, ids, size, curves):
    """A panel can be divided in several ways: corners cut off, one pole, or left with its four sides. Which is best shows only in the finished net.
    So the other ways are laid too, each panel takes its cheapest, and the mix has to prove itself. A gap parts the net: what lies on its two sides shares no edge,
    so every part of the car is judged on its own, and one net tries a question for each of them at the same time"""
    changed = {base_name(p["id"]) for p in first["patches"] if p["id"] not in ids} | {base_name(p["id"]) for p in first["patches"] if any(q["bridge"] and ":" in q["path"].name and q["path"].name.split(":")[1] == p["id"] for side in p["sides"] for q in side)}
    changed = (changed & ids) - first["plain"]
    if not changed:
        return first
    parts = {k: frozenset(t["part"]) for k, t in enumerate(first["woven"]["parts"])}
    of = {i: k for k, names in parts.items() for i in names}
    asked = sorted({of[i] for i in changed})
    # a point at a gap with nobody across from it costs like a pole
    alone = lambda g: 1.5 * (g["woven"]["matched"]["points"] - g["woven"]["matched"]["face_to_face"]) if g["woven"].get("matched") else 0

    def weigh(g, ways):
        cost = weave.price(g["pts"], g["quads"], g["owner"], size, g["on_line"], {**curves, **g["woven"]["lids"]})
        out = {of[i]: len(t["left_out"]) for t in g["woven"]["parts"] for i in t["part"] if i in of}
        return dict(net=g, ways=dict(ways), cost=cost, out=out, part={k: (out.get(k, 0), sum(cost.get(i, 0) for i in names)) for k, names in parts.items()}, all=(len(g["woven"]["left_out"]), sum(cost.values()) + alone(g)))

    tried = [weigh(first, {i: "first" for i in changed})]

    def ask(ways):
        """One more net. None if it does not close"""
        for t in tried:
            if t["ways"] == ways:
                return t
        try:
            t = weigh(laid({i for i, w in ways.items() if w == "plain"}, {i: 0 for i, w in ways.items() if w == 0}), ways)
        except ValueError:
            return None
        tried.append(t)
        return t

    for way in (0, "plain"):
        ask({i: way for i in changed})
    refused, share, best = set(), dict.fromkeys(asked, 1.0), {}
    for _ in range(4):
        # Each panel would like its own cheapest way, but neighbours share edges. So the wishes of a part are tried together, and when that costs more than it gives, fewer of them
        best = {k: min(tried, key=lambda t: t["part"][k]) for k in asked}
        ways, wish = {i: best[of[i]]["ways"][i] for i in changed}, {k: [] for k in asked}
        for i in sorted(changed):
            cost, _name, way = min((t["cost"].get(i, 1e9), str(t["ways"][i]), t["ways"][i]) for t in tried)
            gain = best[of[i]]["cost"].get(i, 0) - cost
            if way != ways[i] and gain > 0.4 and (i, way) not in refused:
                wish[of[i]].append((-gain, i, way))
        for k, w in wish.items():
            wish[k] = sorted(w, key=lambda x: x[:2])[: max(1, int(np.ceil(share[k] * len(w))))]
            ways.update({i: way for _, i, way in wish[k]})
        if any(t["ways"] == ways for t in tried):
            break
        t = ask(ways)
        for k, w in wish.items():
            if w and (t is None or t["part"][k] >= best[k]["part"][k]):
                worse = {(i, way) for _, i, way in w if t is None or t["cost"].get(i, 1e9) > best[k]["cost"].get(i, 0) - 0.2}
                refused |= worse if t is not None and worse else {(i, way) for _, i, way in w} if len(w) == 1 else set()
                share[k] *= 0.5
    # What no panel wished for by itself can still be best for the part: a guide sends its rows on into the neighbours. So the dearest panels are turned over one by one, in all parts at once
    asked_ = {k: set() for k in asked}
    for _ in range(TURNS):
        best = {k: min(tried, key=lambda t: t["part"][k]) for k in asked}
        ways, go = {i: best[of[i]]["ways"][i] for i in changed}, False
        for k in asked:
            quads = sum(o in parts[k] for o in map(base_name, best[k]["net"]["owner"]))
            if best[k]["part"][k][1] < 0.35 * quads:  # calm enough
                continue
            dear = sorted((i for i in changed if of[i] == k), key=lambda i: -best[k]["cost"].get(i, 0))
            turn = next(((i, w) for i in dear for w in ("first", 0, "plain") if w != ways[i] and (i, w, ) not in asked_[k]), None)
            if turn:
                asked_[k].add(turn)
                ways[turn[0]], go = turn[1], True
        if not go:
            break
        ask(ways)
    best = {k: min(tried, key=lambda t: t["part"][k]) for k in asked}
    ask({i: best[of[i]]["ways"][i] for i in changed})
    done = min(tried, key=lambda t: t["all"])
    done["net"]["woven"]["divided"] = {i: str(w) for i, w in done["ways"].items()}
    return done["net"]


def build(spec, lines, sag):
    longest = float(spec.get("longest_mm", 420))
    even = spec.get("even_mm")
    check(even is None or 12 <= even <= 300, "Use even_mm 12..300")
    check(0.5 <= sag <= 20 and 80 <= longest <= 800, "Use sag_mm 0.5..20 and longest_mm 80..800")
    if even is not None:
        sag, longest = None, spec.get("wide") or float(even)
    raw, nodes, snap = layout(spec, lines)
    patches = net.resolve(raw, lines.curves)
    gap = max(net.orient(p, snap) for p in patches)
    tidy = even is not None and spec.get("weave", False)
    square = guide.squared(patches) if tidy and spec.get("guides", {}) is not False else []
    pins = pin(patches)
    guides, cuts, ask_ = [], {}, spec.get("guides", {})
    if tidy and ask_ is not False:  # what helps the squares and is not on the car
        check(set(ask_) <= {p["id"] for p in patches} or spec.get("part_of_car"), "guides: no such panel: " + ", ".join(sorted(set(ask_) - {p["id"] for p in patches})))
        for p in list(patches):
            if ask_.get(p["id"]):
                k = patches.index(p)
                patches[k : k + 1] = guide.drawn(p, ask_[p["id"]], nodes)
                guides.append(dict(panel=p["id"], guides=len(ask_[p["id"]]), by="plan"))
            elif p["id"] not in ask_ and p["id"] not in {j for j in (spec.get("carve") or {}).values()}:
                parts, told = guide.find(p, longest, {n: c.p for n, c in lines.curves.items()}, spec.get("strips", ()))
                if told and told["guides"]:
                    cuts[p["id"]] = parts
                if told:
                    guides.append(dict(told, by="net"))
    whole, given = patches, {n: c.p for n, c in lines.curves.items()}
    beside, seen = spec.get("beside") or {}, {}
    creases = {lines.name(k): v for k, v in (spec.get("creases") or {}).items()} if isinstance(spec.get("creases"), dict) else {}

    tight = set()  # panels that had no room for more than their four sides once will not have it the next time

    def laid(plain=(), ways=None):
        """The net with each panel divided in one certain way"""
        plain = set(plain) | tight
        while True:
            try:
                patches, poles = true_corners([dict(p, sides=[[dict(q) for q in side] for side in p["sides"]]) for p in whole], spec.get("strips", ()), tidy, plain, ways, cuts)
                faults = corner_faults(patches)
                corners = net.split(patches, snap)
                rows = net.edges(patches, snap)
                part, twins = detach(patches, rows, spec.get("detach") or ()) if tidy else (None, ())
                counts = allocate(patches, rows, sag, longest, spec.get("rows", {}), twins, facing(rows, beside) if tidy else {})
                own = spacing(rows, counts, sag, longest)
                rhythm_of = settle(rows, flow(patches, rows, counts, own), own, sag or 0.8)
                for a, b in twins:
                    if counts[a] == counts[b]:
                        rhythm_of[a] = rhythm_of[b] = (np.asarray(rhythm_of[a]) + rhythm_of[b]) / 2
                pts, quads, chain, owner = net.mesh(patches, rows, counts, corners, rhythm_of)
                if tidy:
                    overlap(pts, quads, owner)
                on_line, woven = None, None
                if tidy:  # the patches say where the lines run, this says how the squares lie between them
                    pts, quads, owner, on_line, woven = weave_parts(pts, quads, owner, chain, rows, part, dict(given), longest, [(n, p, [given[f"{n}_{i}"] for i in range(4)]) for n, p in (spec.get("carve") or {}).items()],
                                                                    tuple(spec.get("detach") or ()), snap, beside, spec.get("part_of_car") or [pts[:, 0].mean(), np.median(pts[:, 2])], spec.get("banks") or (), seen, creases)  # fmt: skip
                break
            except ValueError as error:  # where two panels leave each other no room, the one named keeps its four plain sides
                named = {base_name(p["id"]) for p in whole if re.search(rf"\b{re.escape(base_name(p['id']))}\b", str(error))} - plain
                if not named:
                    raise
                plain |= named
                tight.update(named)
        return dict(patches=patches, poles=poles, faults=faults, corners=corners, rows=rows, counts=counts, pts=pts, quads=quads, chain=chain, owner=owner, on_line=on_line, woven=woven, plain=plain, ways=dict(ways or {}))

    if not tidy:
        got = laid()
    else:  # which way to divide each panel is seen in nets that have hardly settled. Only the one that is taken is worth the whole effort
        weave.EFFORT = TRIAL
        try:
            tried = choose(laid(), laid, {base_name(p["id"]) for p in whole}, longest, given)
        finally:
            weave.EFFORT = 1.0
        got = laid({i for i, w in tried["ways"].items() if w == "plain"} | set(tried["plain"]), {i: w for i, w in tried["ways"].items() if w != "plain"} or None)
        got["woven"]["divided"] = tried["woven"].get("divided", {})
    patches, poles, faults, corners, rows, counts, pts, quads, chain, owner, on_line, woven = (got[k] for k in ("patches", "poles", "faults", "corners", "rows", "counts", "pts", "quads", "chain", "owner", "on_line", "woven"))
    if tidy:
        for g in guides:  # a cut that did not prove itself in the whole net was not taken
            g["used"] = g["panel"] not in got["plain"] and (g["by"] == "plan" or bool(g["guides"]) and got["ways"].get(g["panel"], 2) == 2)
        woven["guides"], woven["square_corners"] = guides, square
        check(not woven["left_out"], "No calm block of squares around " + ", ".join(woven["left_out"]) + ". It lies too close to an edge of its panel")
    else:
        quads = net.unify(quads, owner)
        on_line = defaultdict(set)
        for r, ids in zip(rows, chain):
            if not r["bridge"]:
                for a, b in zip(ids[:-1], ids[1:]):
                    on_line[tuple(sorted((int(a), int(b))))] |= r["names"]
    pts, quads, owner, _, other, shift = net.mirror(pts, quads, owner, {}, snap, not spec.get("part_of_car"))
    for (a, b), names in list(on_line.items()):
        on_line[tuple(sorted((int(other[a]), int(other[b]))))] |= names
    stage = spec.get("stage", "lines")
    check(stage in ("lines", "surface"), "stage is lines or surface")
    center = {n for n, c in lines.curves.items() if np.abs(c.p[:, 1]).max() < 5}
    names = {n for s in on_line.values() for n in s}
    folds = spec.get("creases", {})
    folds = {k: {} for k in folds} if isinstance(folds, list) else folds
    check(all(set(v) <= {"radius_mm", "fade_mm"} for v in folds.values()), "creases: use radius_mm and fade_mm")
    folds = {lines.name(k): v for k, v in folds.items()}
    if spec.get("part_of_car"):  # one material of several: the other folds belong to its neighbours
        folds = {k: v for k, v in folds.items() if k in names}
    hard = names - center if stage == "lines" else set(folds)
    check(hard <= names, "creases: these lines are not edges of the cage: " + ", ".join(sorted(hard - names)))
    sharp = [e for e, n in on_line.items() if n & hard]
    topo = net.Topology(quads, len(pts), sharp)
    if topo.bad:
        who = {str(owner[f]).split("~")[0] for f, q in enumerate(quads) for i in range(4) if tuple(sorted((int(q[i]), int(q[(i + 1) % 4])))) in {tuple(sorted(map(int, e))) for e in topo.bad}}
        check(False, f"Three or more faces meet at an edge. Two panels overlap: {', '.join(sorted(who))}, near {pts[list(topo.bad[0])].mean(0).round().astype(int).tolist()}")
    topo.corner = set()
    for v in range(topo.n):
        line = topo.line[v] if v in topo.line else []
        if len(line) == 2:
            d = [pts[x] - pts[v] for x in line]
            turn = d[0] @ d[1] / max(np.linalg.norm(d[0]) * np.linalg.norm(d[1]), 1e-9)
            if turn > np.cos(np.radians(140)) or len(topo.vf[v]) == 1:
                topo.corner.add(v)
    topo.line = defaultdict(list, {k: v for k, v in topo.line.items() if v})
    N = net.normals(pts, quads)
    about = spec.get("part_of_car") or [pts[:, 0].mean(), np.median(pts[:, 2])]
    rel = pts - [about[0], 0, about[1] * 0.6]
    rel[:, 0] *= 0.35
    if (N * rel).sum() < 0:
        quads = quads[:, [0, 3, 2, 1]]
        corner = topo.corner
        topo = net.Topology(quads, len(pts), sharp)
        topo.corner = corner
    if stage == "surface":
        strength, radius = temper(sorted(topo.sharp - topo.border), on_line, folds, lines, pts, float(spec.get("fold_radius_mm", FOLD_MM)))
        topo.strength = {tuple(e): float(w) for e, w in zip(sorted(topo.sharp - topo.border), strength)}
    else:
        strength = radius = None
    limit = float(spec.get("push_mm", 12))
    check(0 <= limit <= 25, "Use push_mm from 0 to 25")
    control, target = push(topo, pts, limit, {v for e in on_line for v in e}) if limit else (pts, net.limit_matrix(topo) @ pts)
    half = len(raw)
    return dict(strength=strength, radius=radius, points=pts, control=control, target=target, quads=quads, owner=owner, topo=topo, on_line=on_line,
                names=names, center=center, sharp=sorted(topo.sharp - topo.border), corners=sorted(topo.corner),
                faults=faults, poles=poles, pins=pins, snap_mm=gap, center_shift_mm=shift, panels=half, stage=stage, rows=rows,
                counts=counts, patches=patches, chain=chain, woven=woven,
                free=sum(1 for r in rows if r["bridge"]))  # fmt: skip


def from_the_front(rule, X):
    """A fold here tells its fade from the start of its line to the end, cage.py from the front of the car to the back. On a line that was drawn from back to front the crease died at the wrong end:
    the shoulder of a real car melted away at the front door, where it runs on sharp as a knife, and stood sharp in the rear door, where it fades"""
    fade = rule.get("fade_mm")
    if X is None or not isinstance(fade, (list, tuple)) or len(fade) != 2 or X[0][0] <= X[-1][0]:
        return rule
    return dict(rule, fade_mm=[fade[1], fade[0]])


def temper(sharp, on_line, folds, lines, pts, usual):
    """How strong each folded edge is. A ridge that fades loses its angle gradually instead of stopping."""
    strength, radius = [], []
    for e in sharp:
        best, r = 0.0, usual
        for n in on_line.get(tuple(e), set()) & set(folds):
            row = folds[n]
            q = (pts[e[0]] + pts[e[1]]) / 2 * [1, lines.side if (pts[e[0], 1] + pts[e[1], 1]) * lines.side < 0 else 1, 1]
            q[1] = abs(q[1]) * lines.side
            c = lines.curves[n]
            t = c.near(q)[0] * c.length
            w = 1.0
            fade = row.get("fade_mm")
            if fade is not None:
                a, b = (fade, fade) if isinstance(fade, (int, float)) else fade
                front_first = c.p[0, 0] <= c.p[-1, 0]
                a, b = (a, b) if front_first else (b, a)
                for near, length in ((t, a), (c.length - t, b)):
                    if length:
                        x = min(1.0, near / length)
                        w = min(w, x * x * (3 - 2 * x))
            if w >= best:
                best, r = w, float(row.get("radius_mm", usual))
        strength.append(best)
        radius.append(r)
    return np.array(strength), np.array(radius)


def unused(lines, made, leave):
    """Approved lines that never became an edge. A car whose gaps float over the mesh cannot be cut or edited."""
    out = []
    inside = {k for n in made["names"] for k in lines.parts.get(n, [])}
    for n in lines.curves:
        if n in made["names"] or n in inside or n in lines.parts or lines.roles.get(n) not in EDGE_ROLES:
            continue
        if any(fnmatchcase(n, k) or fnmatchcase(n.removesuffix(".direct"), k) for k in leave):
            continue
        d = net.project(lines.curves[n].at(np.linspace(0, 1, 41)), made["target"], made["quads"])["distance"]
        out.append(dict(curve=n, role=lines.roles[n], median_mm=float(np.median(d))))
    return sorted(out, key=lambda r: -r["median_mm"])


def grids(made):
    """Number of rows of each panel, read back from the finished half."""
    out = {}
    owner = np.array(made["owner"])
    for p in made["patches"]:
        m = sum(made["counts"][q["edge"]] for q in p["sides"][0])
        n = sum(made["counts"][q["edge"]] for q in p["sides"][1])
        first = int(np.flatnonzero(owner == p["id"])[0])
        block = made["quads"][first : first + m * n].reshape(n, m, 4)
        # Each quad keeps its grid order, only the winding may be flipped, so read the shared corners.
        g = np.empty((n + 1, m + 1), int)
        ok = True
        for i in range(n):
            for j in range(m):
                here = set(block[i, j])
                right = here & set(block[i, j + 1]) if j + 1 < m else here - (here & set(block[i, j - 1])) if j else here
                down = here & set(block[i + 1, j]) if i + 1 < n else here - (here & set(block[i - 1, j])) if i else here
                se, sw, ne = right & down, down - right, right - down
                if min(m, n) < 2 or not (len(se) == len(sw) == len(ne) == 1):
                    ok = False
                    break
                g[i + 1, j + 1], g[i + 1, j], g[i, j + 1] = next(iter(se)), next(iter(sw)), next(iter(ne))
                g[i, j] = next(iter(here - se - sw - ne))
            if not ok:
                break
        out[p["id"]] = (n, m, g if ok else None)
    return out


def describe(spec, lines, made, file, intent):
    """Judge the layout itself. Everything here can be read before Blender draws a face."""
    issues = []
    for pid, q, angle, action in made["faults"]:
        flag(issues, "PANEL_CORNER", pid, action, "REVIEW", xyz_mm=q, inside_deg=float(angle))
    leave = spec.get("leave_out", {})
    check(isinstance(leave, dict) and all(leave.values()), "leave_out maps a curve to the reason it is not an edge")
    lost = unused(lines, made, leave)
    if lost:
        flag(issues, "LINE_NOT_EDGE", lost[0]["curve"],
             "Approved lines float over the cage. Make them panel sides, or give the reason in leave_out.",
             "REVIEW", curves=lost)  # fmt: skip
    half = len(made["quads"]) // 2
    size = grids(made)
    thin = spare(None, made["points"], None, {k: v for k, v in size.items() if v[2] is not None})
    if thin:
        flag(issues, "SPARE_ROWS", thin[0]["panel"], "These panels keep their shape with fewer rows. Set them in rows.",
             "REVIEW", panels=thin)  # fmt: skip
    from design import dents, match

    unread = sorted(p["id"] for p in made["patches"] if match(intent["forms"], p["id"]) is None)
    if unread:
        flag(issues, "PANEL_WITHOUT_FORM", unread[0], "Say in the reading whether these panels are convex, flat or hollow, and why.",
             "REVIEW", panels=unread)  # fmt: skip
    wrong = dents(intent["forms"], None, size, made["target"], net.normals(made["target"], made["quads"]))
    if wrong:
        flag(issues, "PANEL_AGAINST_FORM", wrong[0]["panel"],
             "The skin goes the other way than the car does here. Repair the depth of the lines around it. Do not add rows.",
             "REVIEW", panels=wrong)  # fmt: skip
    budget = int(spec.get("quad_budget", 600))
    if half > budget:
        flag(issues, "TOO_MANY_QUADS", spec["object"],
             "Do not add polygons to chase a shape. Raise sag_mm, lower rows, or fix the line that causes it.",
             "REVIEW", half=half, budget=budget)  # fmt: skip
    h = net.health(made["target"], made["quads"])
    np.savez(file, control=made["control"], target=made["target"], quads=made["quads"],
             sharp=np.array(made["sharp"], int).reshape(-1, 2), corners=np.array(made["corners"], int),
             border=np.array(sorted(made["topo"].border), int).reshape(-1, 2), owner=np.array(made["owner"]),
             fold=h["fold"], aspect=h["aspect"], rounds=6,
             **({} if made["strength"] is None else dict(strength=made["strength"], radius=made["radius"])))  # fmt: skip
    groups = defaultdict(set)
    for e, names in made["on_line"].items():
        for n in names:
            groups[n.removesuffix(".direct")].add(e)
    how = dict(
        half_quads=half,
        half_points=int(len(made["points"]) - len(set(np.flatnonzero(np.abs(made["points"][:, 1]) < 1e-6)))) // 2
        + int((np.abs(made["points"][:, 1]) < 1e-6).sum()),
        panels_named_by_hand=made["panels"],
        rows_set_by_hand=len(spec.get("rows", {})),
        lines_as_edges=len(made["names"]),
        lines_left_out=len(lost) + len(leave),
        free_edges=made["free"],
        subdivision="live modifier, not applied",
    )
    return dict(quad_mm=None, quads=len(made["quads"]), pieces=int(net.pieces(made["quads"], len(made["target"]))),
                snap_mm=made["snap_mm"], center_shift_mm=made["center_shift_mm"], bridges=[], openings=[],
                creases=[], unlisted=[], rows={k: list(v[:2]) for k, v in size.items()},
                layout=issues, how=how, groups={k: sorted(v) for k, v in sorted(groups.items())})  # fmt: skip


def run(src, dst, blend, background, trial):
    spec = read(src)
    check(not set(spec) - FIELDS, "Unexpected field: " + ", ".join(sorted(set(spec) - FIELDS)))
    check(spec.get("object") and (spec.get("panels") or spec.get("layout")), "Supply object and panels, or a layout")
    check(spec.get("design"), "Read the car first. design.json says what each line and panel is for, see design.md")
    import design

    whole = merge(spec, src.parent)
    intent = design.load((src.parent / spec["design"]).resolve(strict=True))
    receipt = read(src.parent / spec["line_approval"])
    bindings = read(receipt["report"])["bindings"]
    background("line_export.py", [dst / "native.json"], blend)
    saved = {n: c for n, c in read(dst / "native.json")["curves"].items() if n in bindings}
    lines = Lines(saved, bindings)
    lines.rename(spec.get("names", {}))
    if spec.get("layout"):
        complete(whole, lines)
    tries = spec.get("sag_mm", [4, 3, 2])
    tries = tries if isinstance(tries, list) else [tries]
    check(1 <= len(tries) <= 5 and tries == sorted(tries, reverse=True), "List sag_mm from coarse to fine")
    # Coarse first. The first cage that keeps its lines wins, so nobody adds polygons one by one afterwards.
    files, notes = [], []
    for i, sag in enumerate(tries):
        made = build(whole, lines, float(sag))
        file = dst / f"plan-{i}.npz"
        note = describe(whole, lines, made, file, intent)
        files.append(file.name)
        notes.append(dict(note, sag_mm=sag))
        if i and notes[-1]["quads"] == notes[-2]["quads"]:
            files.pop(), notes.pop()
    samples = {}
    for i, p in enumerate(made["patches"]):
        for side in p["sides"]:
            for q in side:
                if not q["bridge"]:
                    n = max(9, int(abs(q["b"] - q["a"]) * q["path"].length / 20))
                    kind = "section" if lines.roles.get(q["path"].name) == "section" else "guide"
                    samples[f"{kind}/{i}-{len(samples)}/{q['path'].name}"] = q["path"].at(np.linspace(q["a"], q["b"], n))
    for want in spec.get("check", []):
        n = lines.name(want)
        samples["check/" + n] = lines.curves[n].at(np.linspace(0, 1, 121))
    np.savez(dst / "samples.npz", **samples)
    write(dst / "plan.json", dict(spec=spec, files=files, notes=notes, stage=made["stage"]))
    args = [src, dst / "body.json", dst / "plan.json", "--work", dst / "Cage.blend"]
    if trial:
        args += ["--trial", dst / "Trial.blend"]
    background("cage_build.py", args, blend)
    from cage_view import picture

    out = read(dst / "body.json")
    if "chosen" not in out:
        write(dst / "report.json", out)
        return out
    k = out["chosen"]
    picture(dst / files[k], dst / "skin.npz", dst / "cage.jpg", notes[k]["groups"], made["center"], lines)
    import blemish

    small = blemish.inspect(dst / files[k], dst / "skin.npz", notes[k]["groups"], lines.side)
    drawn = blemish.sheet(small, dst / files[k], dst / "skin.npz", dst / "blemishes.jpg")
    torn = [r for r in small if r["kind"] == "folded skin" and r["value"] > 120]
    if torn:
        flag(out["issues"], "TORN_CORNER", torn[0]["where"], "The skin folds back on itself. Move the panel corner or the line end there.",
             places=torn[:12])  # fmt: skip
        out["status"] = "FAIL"
        out["trial"] = None
        (dst / "Trial.blend").unlink(missing_ok=True)
    # Nothing on a real car looks nibbled. Only a place with its reason and picture may stay.
    waived = spec.get("exceptions", [])
    for r in waived:
        check(isinstance(r, dict) and len(r.get("xyz_mm", [])) == 3 and len(str(r.get("reason", "")).strip()) >= 10 and r.get("seen_in"),
              "exceptions: give xyz_mm, radius_mm, reason and seen_in")  # fmt: skip
    ugly = [r for r in small if r["kind"] in ("folded skin", "dent", "lump", "wavy line")
            and not any(np.linalg.norm(np.abs(r["xyz_mm"]) - np.abs(e["xyz_mm"])) < float(e.get("radius_mm", 120)) for e in waived)]  # fmt: skip
    if ugly and made["stage"] == "surface":
        flag(out["issues"], "NIBBLED_SURFACE", spec["object"], "Dents, lumps, folds or wavy edges remain. Fix the line or panel that causes each one. "
             "Never smooth them over and never call them detail.", count=len(ugly), places=ugly[:20])  # fmt: skip
        out["status"] = "FAIL"
        out["trial"] = None
        (dst / "Trial.blend").unlink(missing_ok=True)
    if small:
        flag(out["assumptions"], "SMALL_BLEMISHES", spec["object"],
             "Open blemishes.jpg and clear these before showing the body. The large checks cannot see them.", "REVIEW",
             count=len(small), kinds=dict(Counter(r["kind"] for r in small)), places=small[:40])  # fmt: skip
    out["brief"].update(blemishes=len(small), close_ups="blemishes.jpg" if drawn else None)
    write(dst / "report.json", out)
    return out
