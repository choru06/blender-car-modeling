"""Polygon cage from approved lines. Every panel edge is a named line, and the plan is fixed before any face exists.

No solver decides the shape here. Lines become edge chains, facing chains get the same number of
points, panels are filled between them, and subdivision only rounds the result.
"""

from collections import Counter, defaultdict
from fnmatch import fnmatchcase
import re
import numpy as np
from quality import check, flag, read, result, write
import shell_net as net
from shell_plan import _half

FIELDS = {
    "line_approval", "object", "root", "nodes", "panels", "stage", "creases", "rows", "sag_mm", "longest_mm",
    "snap_mm", "push_mm", "leave_out", "level", "guide_mm", "base_p95_mm", "check_mm", "check", "max_aspect",
    "fold_radius_mm", "quad_budget", "design", "section_mm",
}  # fmt: skip
EDGE_ROLES = ("shut", "opening", "assembly", "glass", "hard_edge", "soft_roll", "trim")


class Lines:
    """Approved curves of one half, reachable with or without the .direct suffix."""

    def __init__(self, saved, bindings):
        one = [n for n in saved if n.endswith(".direct")]
        y = np.concatenate([np.asarray(saved[n]["points_mm"])[:, 1] for n in one]) if one else np.ones(1)
        self.side = float(np.sign(np.median(y))) or 1.0
        self.curves, self.short, self.roles = {}, {}, {}
        for n, c in saved.items():
            if n.endswith(".opposite"):
                continue
            p = net.Path(n, c["points_mm"], c["cyclic"])
            if not c["cyclic"]:
                p = net.Path(n, _half(p, self.side))
            self.curves[n] = p
            self.short[n.removesuffix(".direct")] = n
            self.roles[n] = bindings.get(n, {}).get("role")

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
        raise ValueError(f"{text}: use start, end, center, 0..1, x=, y=, z= or a node name") from None


def piece(text, lines, nodes, snap, where):
    """Curve: a > b follows a line. a > b alone is a free edge where no line exists."""
    if isinstance(text, dict):
        check(set(text) == {"free", "via_mm"}, f"{where}: a curved free edge needs free and via_mm")
        a, b = (locate(k, lines, nodes) for k in text["free"].split(">"))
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


def corner_faults(patches):
    """A panel that turns back on itself in the middle of a side always folds its quads there."""
    out = []
    for p in patches:
        ring, corner = [], []
        for side in p["sides"]:
            for k, q in enumerate(side):
                ring.append(q["path"].at(np.linspace(q["a"], q["b"], 9)))
                corner.append(k == 0)
        loop = np.vstack([r[:-1] for r in ring])
        c = loop.mean(0)
        n = np.cross(loop - c, np.roll(loop, -1, 0) - c).sum(0)
        n /= max(np.linalg.norm(n), 1e-9)
        for k, r in enumerate(ring):
            before = ring[k - 1]
            u, v = before[-1] - before[-3], r[2] - r[0]
            u, v = u - n * (u @ n), v - n * (v @ n)
            if min(np.linalg.norm(u), np.linalg.norm(v)) < 1:
                continue
            turn = np.degrees(np.arctan2(np.cross(u, v) @ n, u @ v))
            inside = 180 - turn
            if corner[k] and not 12 < inside < 200:
                out.append((p["id"], r[0], inside, "This panel corner is folded over. Move it or split the panel."))
            if not corner[k] and not 110 < inside < 235:
                out.append((p["id"], r[0], inside, "The outline turns sharply inside one side. Make this point a panel corner."))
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
    wide = max(3, int(40 / max(h, 1e-6)) | 1)
    k = np.convolve(np.pad(k, wide // 2, "edge"), np.ones(wide) / wide, "valid")[: len(q)]
    need = np.maximum(1 / longest, np.sqrt(k / (8 * sag)))
    total = np.r_[0, np.cumsum((need[1:] + need[:-1]) / 2 * h)]
    return float(total[-1]), even / s[-1], total / total[-1]


def spacing(rows, counts, sag, longest):
    out = []
    for r, n in zip(rows, counts):
        x = np.linspace(0, 1, n + 1)
        if not r["bridge"]:
            _, at, load = rhythm(r["path"], *r["span"], sag, longest)
            # Half even, half by bend. A pure bend rhythm would stretch the quads beside a tight corner.
            x = 0.5 * x + 0.5 * np.interp(x, load, at)
        out.append(x)
    return out


def allocate(patches, rows, sag, longest, asked):
    ideal = []
    for r in rows:
        if r["bridge"]:
            ideal.append(max(1.0, r["length"] / longest))
        else:
            ideal.append(max(1.0, rhythm(r["path"], *r["span"], sag, longest)[0]))
    fixed = {}
    ids = {p["id"]: p for p in patches}
    for pid, pair in asked.items():
        check(pid in ids and len(pair) == 2, f"rows: {pid} needs [along the first side, along the second side]")
        for k in (0, 1):
            if pair[k]:
                fixed[pid, k] = int(pair[k])
    return net.allocate(patches, rows, 1.0, np.array(ideal), fixed)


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


def build(spec, lines, sag):
    longest = float(spec.get("longest_mm", 420))
    check(0.5 <= sag <= 20 and 80 <= longest <= 800, "Use sag_mm 0.5..20 and longest_mm 80..800")
    raw, nodes, snap = layout(spec, lines)
    patches = net.resolve(raw, lines.curves)
    gap = max(net.orient(p, snap) for p in patches)
    faults = corner_faults(patches)
    corners = net.split(patches, snap)
    rows = net.edges(patches, snap)
    counts = allocate(patches, rows, sag, longest, spec.get("rows", {}))
    pts, quads, chain, owner = net.mesh(patches, rows, counts, corners, spacing(rows, counts, sag, longest))
    quads = net.unify(quads)
    on_line = defaultdict(set)
    for r, ids in zip(rows, chain):
        if not r["bridge"]:
            for a, b in zip(ids[:-1], ids[1:]):
                on_line[tuple(sorted((int(a), int(b))))] |= r["names"]
    corner_ids = set(range(len(corners)))
    pts, quads, owner, _, other, shift = net.mirror(pts, quads, owner, {}, snap)
    for (a, b), names in list(on_line.items()):
        on_line[tuple(sorted((int(other[a]), int(other[b]))))] |= names
    stage = spec.get("stage", "lines")
    check(stage in ("lines", "surface"), "stage is lines or surface")
    center = {n for n, c in lines.curves.items() if np.abs(c.p[:, 1]).max() < 5}
    names = {n for s in on_line.values() for n in s}
    hard = names - center if stage == "lines" else {lines.name(k) for k in spec.get("creases", [])}
    check(hard <= names, "creases: these lines are not edges of the cage: " + ", ".join(sorted(hard - names)))
    sharp = [e for e, n in on_line.items() if n & hard]
    topo = net.Topology(quads, len(pts), sharp)
    check(not topo.bad, "Three or more faces meet at an edge. Two panels overlap.")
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
    rel = pts - [pts[:, 0].mean(), 0, np.median(pts[:, 2]) * 0.6]
    rel[:, 0] *= 0.35
    if (N * rel).sum() < 0:
        quads = quads[:, [0, 3, 2, 1]]
        corner = topo.corner
        topo = net.Topology(quads, len(pts), sharp)
        topo.corner = corner
    limit = float(spec.get("push_mm", 12))
    check(0 <= limit <= 25, "Use push_mm from 0 to 25")
    control, target = push(topo, pts, limit, {v for e in on_line for v in e}) if limit else (pts, net.limit_matrix(topo) @ pts)
    half = len(patches)
    return dict(points=pts, control=control, target=target, quads=quads, owner=owner, topo=topo, on_line=on_line,
                names=names, center=center, sharp=sorted(topo.sharp - topo.border), corners=sorted(topo.corner),
                faults=faults, snap_mm=gap, center_shift_mm=shift, panels=half, stage=stage, rows=rows,
                counts=counts, patches=patches, chain=chain,
                free=sum(1 for r in rows if r["bridge"]))  # fmt: skip


def unused(lines, made, leave):
    """Approved lines that never became an edge. A car whose gaps float over the mesh cannot be cut or edited."""
    out = []
    for n in lines.curves:
        if n in made["names"] or lines.roles.get(n) not in EDGE_ROLES:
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
             fold=h["fold"], aspect=h["aspect"])  # fmt: skip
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
    check(spec.get("object") and spec.get("panels"), "Supply object and panels")
    check(spec.get("design"), "Read the car first. design.json says what each line and panel is for, see design.md")
    import design

    intent = design.load((src.parent / spec["design"]).resolve(strict=True))
    receipt = read(src.parent / spec["line_approval"])
    bindings = read(receipt["report"])["bindings"]
    background("line_export.py", [dst / "native.json"], blend)
    saved = {n: c for n, c in read(dst / "native.json")["curves"].items() if n in bindings}
    lines = Lines(saved, bindings)
    tries = spec.get("sag_mm", [4, 3, 2])
    tries = tries if isinstance(tries, list) else [tries]
    check(1 <= len(tries) <= 5 and tries == sorted(tries, reverse=True), "List sag_mm from coarse to fine")
    # Coarse first. The first cage that keeps its lines wins, so nobody adds polygons one by one afterwards.
    files, notes = [], []
    for i, sag in enumerate(tries):
        made = build(spec, lines, float(sag))
        file = dst / f"plan-{i}.npz"
        note = describe(spec, lines, made, file, intent)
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
    if small:
        flag(out["assumptions"], "SMALL_BLEMISHES", spec["object"],
             "Open blemishes.jpg and clear these before showing the body. The large checks cannot see them.", "REVIEW",
             count=len(small), kinds=dict(Counter(r["kind"] for r in small)), places=small[:40])  # fmt: skip
    out["brief"].update(blemishes=len(small), close_ups="blemishes.jpg" if drawn else None)
    write(dst / "report.json", out)
    return out
