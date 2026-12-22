"""Turn a few named rows into the full patch list. The agent picks curves, not coordinates."""

from fnmatch import fnmatchcase
import numpy as np
from quality import check, flag, read, result, write
import shell_net as net


class Row(net.Path):
    """Several saved curves chained nose to tail. Spans without a curve stay marked as gaps."""

    def __init__(self, name, parts, side=0, nose=None, tail=None):
        ordered = []
        for p in parts:
            check(not p.closed, f"{p.name}: a row needs open curves")
            pts = _half(p, side) if side else p.p
            pts = pts if pts[0, 0] <= pts[-1, 0] else pts[::-1]
            check(np.ptp(pts[:, 0]) > 20, f"{p.name}: a row must run along the car")
            ordered.append((p.name, pts))
        ordered.sort(key=lambda e: e[1][:, 0].min())
        # A row may close on the centre profile, so the front and rear faces are not left open.
        self.closes = []
        if nose is not None:
            ordered.insert(0, ("nose", nose))
            self.closes.append("nose")
        if tail is not None:
            ordered.append(("tail", tail))
            self.closes.append("tail")
        chain, holes, self.gaps_mm = [ordered[0][1]], [], []
        for (na, a), (nb, b) in zip(ordered[:-1], ordered[1:]):
            step = float(np.linalg.norm(b[0] - a[-1]))
            if b[0, 0] < a[-1, 0] - 60:
                raise ValueError(f"{na} and {nb} overlap by {a[-1, 0] - b[0, 0]:.0f} mm. Put one of them in fit.")
            if step > 1:
                across = np.array([0, side, 0.0])
                ta = across if len(a) == 1 else _tangent(a[::-1]) * -1
                tb = -across if len(b) == 1 else _tangent(b)
                t = np.linspace(0, 1, max(5, int(step / 15)))[1:-1, None]
                h = (
                    (1 + 2 * t) * (1 - t) ** 2 * a[-1] + t * (1 - t) ** 2 * step * ta
                    + t * t * (3 - 2 * t) * b[0] + t * t * (t - 1) * step * tb
                )  # fmt: skip
                holes.append((sum(len(c) for c in chain) - 1, sum(len(c) for c in chain) + len(h)))
                chain.append(h)
                self.gaps_mm.append(dict(after=na, before=nb, mm=step, x=[float(a[-1, 0]), float(b[0, 0])]))
            chain.append(b)
        super().__init__(name, np.vstack(chain))
        self.sources = [n for n, q in ordered if len(q) > 1]
        full = np.vstack(chain)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(full, axis=0), axis=1))]
        self.holes = [(s[i] / s[-1], s[min(j, len(s) - 1)] / s[-1]) for i, j in holes]
        self.spans, at, left = [], 0, [len(h) for h in chain]
        named = iter(ordered)
        for size, piece in zip(left, chain):
            # Bridges between two curves are not in the ordered list and stay unnamed.
            if any(i + 1 == at for i, _ in holes):
                at += size
                continue
            n, _ = next(named)
            self.spans.append((n, s[at] / s[-1], s[at + size - 1] / s[-1]))
            at += size

    def source(self, t):
        """The saved curve that a station of this row belongs to."""
        return next((n for n, a, b in self.spans if a - 1e-6 <= t <= b + 1e-6), None)

    def real(self, t):
        return not any(a + 1e-6 < t < b - 1e-6 for a, b in self.holes)

    def along(self, x):
        """Station at one length position. Rows may bend back slightly near their ends."""
        k = np.flatnonzero((self.p[:-1, 0] - x) * (self.p[1:, 0] - x) <= 0)
        if not len(k):
            return None
        i = int(k[len(k) // 2])
        d = self.p[i + 1, 0] - self.p[i, 0]
        return float(self.s[i] + (self.s[i + 1] - self.s[i]) * ((x - self.p[i, 0]) / d if abs(d) > 1e-9 else 0))


def _half(path, side):
    """Bumper lines often run across the whole car. Keep the half on the working side."""
    y = path.p[:, 1] * side
    if y.min() >= -1 or y.max() <= 1:
        return path.p
    t = path.near(path.p[int(np.abs(y).argmin())])[0]
    for a, b in ((0.0, t), (t, 1.0)):
        q = path.at(np.linspace(a, b, max(5, int(abs(b - a) * path.length / 12))))
        if np.median(q[:, 1] * side) > 0:
            q[int(np.abs(q[:, 1]).argmin()), 1] = 0
            return q
    raise ValueError(f"{path.name}: no usable half")


def _profile(name, curves, centre_end, low_end, which, snap, issues):
    """The centre line of the front or rear face, from the centre row down to the lowest row."""
    if name:
        check(name in curves, f"No approved curve named {name}")
        p = curves[name].p
        check(np.abs(p[:, 1]).max() < 5, f"{name}: the {which} profile must lie on the center plane")
        p = p if p[0, 2] >= p[-1, 2] else p[::-1]
        return p, False
    if abs(low_end[1]) > snap:
        return None, False
    flag(issues, "OPEN_END", which, f"No centre profile for the {which} face. A plain curve was assumed. Draw it.",
         "REVIEW")  # fmt: skip
    return np.linspace(centre_end, low_end, 25), True


def _tangent(p):
    d = np.cumsum(np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1)])
    j = min(len(p) - 1, max(1, int(np.searchsorted(d, 60))))
    v = p[j] - p[0]
    return v / np.linalg.norm(v)


def _match(names, wanted):
    hits = sorted(n for n in names if fnmatchcase(n, wanted))
    check(hits, f"No approved curve matches {wanted}")
    return hits


def expand(grid, curves, bindings, snap):
    """Return patches, extra curves, fit candidates and everything that had to be assumed."""
    check(len(grid.get("rows", [])) >= 2, "Name at least two rows, from the roof centre down to the sill")
    issues = []
    picked = []
    for names in grid["rows"]:
        names = names if isinstance(names, list) else [names]
        picked.append([curves[n] for w in names for n in _match(curves, w)])
    one = [p for parts in picked[1:] for p in parts if p.p[:, 1].min() * p.p[:, 1].max() > -1]
    check(one, "Name at least one curve that stays on one side of the car")
    side = float(np.sign(np.median(np.vstack([p.p for p in one])[:, 1])))
    rows = [Row("row#1", picked[0])]
    draft = [Row("row", parts, side) for parts in picked[1:]]
    ends = {}
    for which, at in (("nose", 0), ("tail", -1)):
        shape, guessed = _profile(grid.get(which), curves, rows[0].p[at], draft[-1].p[at], which, snap, issues)
        if shape is None:
            continue
        path = net.Path("face#" + which, shape)
        path.guessed = guessed
        t0, gap = path.near(rows[0].p[at])
        check(gap <= max(60, snap), f"{grid.get(which)}: {gap:.0f} mm from the end of the centre row")
        ends[which] = path
    if ends:
        parts = picked[0]
        rows[0] = Row("row#1", parts, 0, *[
            None if w not in ends or np.linalg.norm(ends[w].p[0] - rows[0].p[k]) < 1 else ends[w].p[:1]
            for w, k in (("nose", 0), ("tail", -1))])  # fmt: skip
    top_z = {w: e.p[0, 2] for w, e in ends.items()}
    for k, (parts, r) in enumerate(zip(picked[1:], draft)):
        join = {}
        for w, at in (("nose", 0), ("tail", -1)):
            if w not in ends:
                join[w] = None
                continue
            e = ends[w]
            if k == len(draft) - 1:
                t = 1.0
            else:
                # Meet the face at the row's own height, but keep room for the rows above and below.
                share = (k + 1) / len(draft)
                want = np.clip((top_z[w] - r.p[at, 2]) / max(np.ptp(e.p[:, 2]), 1), share * 0.4, 1 - (1 - share) * 0.4)
                t = float(e.s[int(np.abs(e.p[:, 2] - (top_z[w] - want * np.ptp(e.p[:, 2]))).argmin())])
            q = e.at(t)
            join[w] = None if np.linalg.norm(q - r.p[at]) < 1 else q[None]
        rows.append(Row(f"row#{k + 2}", parts, side, join["nose"], join["tail"]))
    used = {n for r in rows for n in r.sources}
    check(all((r.p[:, 1] * side).min() > -snap for r in rows[1:]), "Take every row below the centre from one side")
    used |= {grid[w] for w in ("nose", "tail") if grid.get(w)}
    book = {**curves, **{r.name: r for r in rows}, **{e.name: e for e in ends.values()}}
    arches = []
    for w in grid.get("arches", []):
        for n in _match(curves, w):
            p = curves[n].p
            feet = sorted((p[0, 0], p[-1, 0]))
            arches.append(dict(name=n, lo=feet[0], hi=feet[1]))
            used.add(n)
    arches.sort(key=lambda a: a["lo"])
    first, last = max(r.p[0, 0] for r in rows), min(r.p[-1, 0] for r in rows)
    # Sections that really cross two rows can carry the columns. The rest only guide the shape.
    crossing = {}
    for n, c in curves.items():
        role = bindings.get(n, {}).get("role")
        if n in used or c.closed or role != "section" or np.ptp(c.p[:, 0]) > 400:
            continue
        hits = {}
        for k, r in enumerate(rows):
            t, _ = net.station(c, "@" + r.name, book)
            u, gap = r.near(c.at(t))
            if gap <= max(60, snap):
                hits[k] = (t, u, gap)
        if len(hits) >= 2:
            crossing[n] = hits
    room = float(grid.get("arch_margin_mm", 90))
    columns = []

    def add(x, why):
        if all(abs(x - c["x"]) > 120 for c in columns):
            columns.append(dict(x=float(x), why=why))

    inside = lambda x: any(a["lo"] - room * 0.5 < x < a["hi"] + room * 0.5 for a in arches)
    middle = {n: float(np.median(curves[n].p[:, 0])) for n in crossing}
    for a in arches:
        for foot, sign in ((a["lo"], -1), (a["hi"], 1)):
            near = [n for n, x in middle.items() if room * 0.5 <= sign * (x - foot) <= room * 3.5]
            near.sort(key=lambda n: (-len(crossing[n]), abs(middle[n] - foot)))
            x = middle[near[0]] if near else foot + sign * room
            if near or first + 40 < x < last - 40:
                add(x, near[0] if near else "arch " + a["name"])
    for x in grid.get("columns", []):
        add(x, "requested")
    for n in sorted(crossing, key=lambda n: -len(crossing[n])):
        if first + 150 < middle[n] < last - 150 and not inside(middle[n]):
            add(middle[n], n)
    columns = [c for c in columns if first + 40 < c["x"] < last - 40]
    columns.sort(key=lambda c: c["x"])
    low = rows[-1]
    for a in arches:
        solid = [(max(p.p[0, 0], low.p[0, 0]), p.p[-1, 0]) for p in [net.Path(n, _half(curves[n], side)) for n in low.sources]]
        solid = [(min(q), max(q)) for q in solid]
        for where, ok in (("in front of", any(q[0] < a["lo"] - 5 for q in solid)), ("behind", any(q[1] > a["hi"] + 5 for q in solid))):
            check(ok, f"{a['name']}: the lowest row has no curve {where} this wheel opening. Add the lower bumper line"
                      f" to the last row, for example a full-width lip.")
    stations = [[0.0, *[r.along(c["x"]) for c in columns], 1.0] for r in rows]
    for r, line in zip(rows, stations):
        check(None not in line and np.all(np.diff(line) > 0), f"{r.name} ({', '.join(r.sources)}) turns back on itself")
    # Free inner edges may use any section that passes both of their ends.
    patches, assumed = [], []
    total = len(columns) + 2

    def rung(i, k):
        """The edge between row k and row k+1 at column i, always from the upper to the lower row."""
        a, b = rows[k].at(stations[k][i]), rows[k + 1].at(stations[k + 1][i])
        face = ends.get("nose" if i == 0 else "tail") if i in (0, total - 1) else None
        if face is not None:
            (ta, ga), (tb, gb) = face.near(a), face.near(b)
            if max(ga, gb) <= snap:
                return dict(curve=face.name, span=[ta, tb])
        best = None
        for n in crossing:
            c = curves[n]
            (ta, ga), (tb, gb) = c.near(a), c.near(b)
            if max(ga, gb) <= snap and abs(ta - tb) * c.length > 5 and (best is None or ga + gb < best[0]):
                best = ga + gb, dict(curve=n, span=[ta, tb])
        if best:
            used.add(best[1]["curve"])
            return best[1]
        if i in (0, total - 1):
            assumed.append(f"{'nose' if i == 0 else 'tail'} edge between row {k + 1} and row {k + 2}")
        return dict(bridge=[f"row#{k + 1}@{stations[k][i]!r}", f"row#{k + 2}@{stations[k + 1][i]!r}"])

    rungs = {(i, k): rung(i, k) for i in range(total) for k in range(len(rows) - 1)}
    xs = [-np.inf, *[c["x"] for c in columns], np.inf]
    for i in range(total - 1):
        for k in range(len(rows) - 1):
            name = f"R{k + 1}C{i + 1}"
            hole = [a for a in arches if xs[i] < (a["lo"] + a["hi"]) / 2 < xs[i + 1]] if k == len(rows) - 2 else []
            top = dict(curve=rows[k].name, span=[stations[k][i], stations[k][i + 1]])
            low = dict(curve=rows[k + 1].name, span=[stations[k + 1][i + 1], stations[k + 1][i]])
            if k == 0 and (i == 0 and "nose" in ends or i == total - 2 and "tail" in ends):
                patches += _turn(name, top, rungs[i + 1, k], low, rungs[i, k], i == 0, book)
                continue
            if not hole:
                patches.append(dict(id=name, sides=[top, rungs[i + 1, k], low, rungs[i, k]]))
                continue
            check(len(hole) == 1, name + ": two wheel openings share one column gap. Add a column between them.")
            patches += _around(name, curves[hole[0]["name"]], rows, k, stations, i, rungs, snap)
    fit = []
    for n, c in curves.items():
        if n in used:
            continue
        b = bindings.get(n, {})
        if b.get("role") == "section" or b.get("role") in ("hard_edge", "soft_roll") and not c.closed:
            keep = c.p[:, 1] * side
            if keep.min() > -snap:
                fit.append(n)
    notes = dict(
        rows=[dict(curves=r.sources, gaps=r.gaps_mm, x_mm=[float(r.p[0, 0]), float(r.p[-1, 0])]) for r in rows],
        columns=columns,
        arches=[a["name"] for a in arches],
        drawn_edges=sum("curve" in v for v in rungs.values()),
        free_edges=sum("bridge" in v for v in rungs.values()),
        assumed=sorted(set(assumed)),
    )
    for r in rows:
        for g in r.gaps_mm:
            x0, x1 = g["x"]
            if r is rows[-1] and any(a["lo"] - 60 <= x0 and x1 <= a["hi"] + 60 for a in arches):
                continue
            if g["mm"] > 250:
                flag(issues, "ROW_GAP", g["after"], f"No curve for {g['mm']:.0f} mm before {g['before']}. Draw this span.",
                     "REVIEW", mm=g["mm"])  # fmt: skip
    if assumed:
        flag(issues, "OPEN_END", "ends", "These open edges are guessed. Draw the lower nose or tail line.", "REVIEW",
             edges=sorted(set(assumed)))  # fmt: skip
    return dict(patches=patches, curves=book, fit=sorted(fit), notes=notes, issues=issues)


def _turn(name, top, right, low, left, front, book):
    """The cell where the roof line rolls into the front or rear face.

    Both lines lie on the center plane and continue each other, so this cell is a triangle in
    disguise. Three quads around one inner point avoid a flat corner on the mirror line.
    """

    def ends(side):
        if "bridge" in side:
            return [net.spots(r, book) for r in side["bridge"]]
        return [book[side["curve"]].at(t) for t in side["span"]]

    def cut(side):
        """Two halves of one side, and the point between them."""
        if "bridge" in side:
            a, b = ends(side)
            m = ((a + b) / 2).tolist()
            return dict(bridge=[side["bridge"][0], m]), dict(bridge=[m, side["bridge"][1]]), m
        a, b = side["span"]
        c, m = side["curve"], (a + b) / 2
        return dict(curve=c, span=[a, m]), dict(curve=c, span=[m, b]), f"{c}@{m!r}"

    face, column = (left, right) if front else (right, left)
    p = ends(face)[0]
    column_up, column_down, e = cut(column)
    low_a, low_b, f = cut(low)
    # low runs from the rear end to the front end of the cell.
    low_far, low_near = (low_a, low_b) if front else (low_b, low_a)
    mid = ((p + np.array(net.spots(e, book)) + np.array(net.spots(f, book))) / 3).tolist()
    start = p.tolist()
    return [
        dict(id=name + ".roof", sides=[top, column_up, dict(bridge=[e, mid]), dict(bridge=[mid, start])]),
        dict(id=name + ".side", sides=[column_down, low_far, dict(bridge=[f, mid]), dict(bridge=[mid, e])]),
        dict(id=name + ".face", sides=[face, low_near, dict(bridge=[f, mid]), dict(bridge=[mid, start])]),
    ]


def _around(name, arch, rows, k, stations, i, rungs, snap):
    """Three patches around a wheel opening. The sill row runs from each foot to its column."""
    top, low = rows[k], rows[k + 1]
    a, b = (0.0, 1.0) if arch.p[0, 0] <= arch.p[-1, 0] else (1.0, 0.0)
    lift = lambda f: a + (b - a) * f
    corner = {j: f"{top.name}@{stations[k][j]!r}" for j in (i, i + 1)}
    out = []
    for part, j, foot, f in (("front", i, a, 0.3), ("rear", i + 1, b, 0.7)):
        end = arch.at(foot)
        t, gap = low.near(end)
        base = stations[k + 1][j]
        real = gap <= snap and abs(t - base) * low.length > 5
        sill = (
            dict(curve=low.name, span=[base, t])
            if real
            else dict(bridge=[f"{low.name}@{base!r}", f"{arch.name}@{foot!r}"])
        )
        out.append(
            dict(id=f"{name}.{part}", sides=[
                sill, dict(curve=arch.name, span=[foot, lift(f)]),
                dict(bridge=[f"{arch.name}@{lift(f)!r}", corner[j]]), rungs[j, k]])
        )  # fmt: skip
    out.append(
        dict(id=f"{name}.top", sides=[
            dict(curve=arch.name, span=[lift(0.3), lift(0.7)]),
            dict(bridge=[f"{arch.name}@{lift(0.7)!r}", corner[i + 1]]),
            dict(curve=top.name, span=[stations[k][i + 1], stations[k][i]]),
            dict(bridge=[corner[i], f"{arch.name}@{lift(0.3)!r}"])])
    )  # fmt: skip
    return out


def ready(plan, curves, snap, size=140.0):
    """Check that the patches close and can be divided. Builds no surface."""
    patches = net.resolve(net.arches(plan["patches"], plan["curves"]), plan["curves"])
    gap = max(net.orient(p, snap) for p in patches)
    corners = net.split(patches, snap)
    rows = net.edges(patches, snap)
    counts = net.allocate(patches, rows, size)
    quads = sum(
        sum(counts[p["edge"]] for p in q["sides"][0]) * sum(counts[p["edge"]] for p in q["sides"][1])
        for q in patches
    )
    return dict(patches=len(patches), corners=len(corners), corner_gap_mm=gap, half_quads=int(quads))


def run(src, dst, blend, background):
    """Dry run before approval. It finds missing curves while drawing them is still cheap."""
    spec = read(src)
    known = {"rows", "arches", "columns", "nose", "tail", "arch_margin_mm", "snap_mm", "bindings", "lines"}
    check(not set(spec) - known, "Unexpected field: " + ", ".join(sorted(set(spec) - known)))
    background("line_export.py", [dst / "native.json"], blend)
    geo = read(dst / "native.json")
    tags = geo.get("tags", {})
    if spec.get("bindings"):
        tags = {**tags, **read((src.parent / spec["bindings"]).resolve(strict=True))["bindings"]}
    from estimate import classify

    bindings = {n: classify(n, tags.get(n, {}), spec.get("lines", {})) for n in geo["curves"]}
    curves = {n: net.Path(n, c["points_mm"], c["cyclic"]) for n, c in geo["curves"].items()}
    snap = float(spec.get("snap_mm", 5))
    grid = {k: spec[k] for k in ("rows", "arches", "columns", "nose", "tail", "arch_margin_mm") if k in spec}
    issues, out = [], {}
    try:
        plan = expand(grid, curves, bindings, snap)
        issues += plan["issues"]
        out = dict(plan["notes"], fit=plan["fit"], check=ready(plan, curves, snap))
        put = dict(
            line_approval="approved/approval.json", object="Body", mirror=True, snap_mm=snap, grid=grid,
            fit=plan["fit"], check=[], creases=[],
        )  # fmt: skip
        write(dst / "shell.json", put)
    except ValueError as exc:
        flag(issues, "NETWORK_OPEN", "rows", str(exc))
    if not issues:
        flag(issues, "PLAN_ONLY", "vehicle", "Move some fitted sections to check, then get approval.", "REVIEW")
    data = dict(
        status=result(issues), scope="Patch layout only. No surface and no approval.", issues=issues, plan=out,
        ready_for_panel_trial=False,
        brief=dict({k: len(out[k]) for k in ("columns", "arches", "fit") if k in out}, **out.get("check", {}),
                   drawn=out.get("drawn_edges"), free=out.get("free_edges"),
                   next=[i["action"] for i in issues][:3]),
    )  # fmt: skip
    write(dst / "report.json", data)
    return data
