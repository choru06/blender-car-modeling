"""Read the car before modelling it. The agent states what every line and panel is for, then the 3D lines must agree."""

from fnmatch import fnmatchcase
import numpy as np
from quality import array, check, flag, read, result, write
import shell_net as net
from shell_plan import _half

KINDS = {
    "gap": "a joint between parts. It follows the surface and never shapes it",
    "graphic": "the outline of glass, a lamp, a grille or trim",
    "bone": "a convex ridge under taut skin, like the top of a fender",
    "shoulder": "the ledge that carries the glasshouse on the body",
    "undercut": "a convex edge with a hollow below it that catches a shadow",
    "light_catcher": "a low surface turned up to the sky, usually above the sill",
    "silhouette": "the outer contour of the volume",
    "opening": "the border of a wheel opening or duct",
}
FORMS = {"convex", "flat", "concave", "s_curve", "free"}
SHAPES = {"bone", "shoulder", "undercut", "light_catcher"}
# Wide sanity bands for passenger cars. They question a reading, they never correct a measured car.
BANDS = dict(wheelbase_in_wheels=(2.6, 4.5), screen_rake_deg=(18, 65), tumblehome_deg=(0, 40), glass_share=(0.2, 0.55))


def load(path):
    """The written reading. Called again by cage, so a missing answer stops the build as well."""
    d = read(path)
    known = {"vehicle", "theme", "body", "volumes", "lines", "forms", "measure", "seen", "notes"}
    check(not set(d) - known, "Unexpected field: " + ", ".join(sorted(set(d) - known)))
    for key in ("vehicle", "theme", "body"):
        check(isinstance(d.get(key), str) and len(d[key].split()) >= (1 if key != "theme" else 5),
              f"design: write {key} in your own words after looking at the photos")  # fmt: skip
    check(len(d.get("volumes", {})) >= 3, "design: describe at least three volumes, how they sit on each other and why")
    check(d.get("lines") and d.get("forms"), "design: lines and forms are required")
    for name, row in d["lines"].items():
        check(row.get("kind") in KINDS, f"design: {name} needs a kind: " + ", ".join(KINDS))
        check(row.get("rank") in (1, 2, 3), f"design: {name} needs rank 1 (seen first), 2 or 3")
        check(row.get("why"), f"design: say what {name} does for the car")
        if row["kind"] in SHAPES:
            check(row.get("starts") and row.get("ends"),
                  f"design: {name} shapes the skin. Say where it starts and ends, and whether it fades there")  # fmt: skip
    for name, row in d["forms"].items():
        check(row.get("form") in FORMS and row.get("why"), f"design: {name} needs a form ({', '.join(sorted(FORMS))}) and why")
    return d


def match(table, name):
    hits = [k for k in table if fnmatchcase(name, k) or fnmatchcase(name.removesuffix(".direct"), k)]
    return table[max(hits, key=len)] if hits else None


def compare_live(path, spec, curves, used, issues):
    """Check the actual fitted lines against the designer's intent without a Blender restart."""
    plan = load(path)
    roles = {}
    for name in sorted(used):
        if name.startswith(("F_", "C_")):
            continue
        answer = match(plan["lines"], name)
        if not answer:
            flag(issues, "ROLE_UNKNOWN", name, "Identify what this edge does in design.lines.", "REVIEW")
            continue
        kind = roles[name] = answer["kind"]
        fold = any(fnmatchcase(name, p) for p in spec.get("folds", ()))
        gap = any(fnmatchcase(name, p) for p in spec.get("gaps", ()))
        if kind == "gap" and (fold or not gap):
            flag(issues, "GAP_ROLE", name, "Use the sheet for depth and cut this joint in gaps. Check any independent crease.", "REVIEW")
        if kind == "silhouette" and (gap or fold):
            flag(issues, "VIEW_CONTOUR", name, "A moving silhouette cannot justify a fixed gap or crease.", "REVIEW")
        if kind in SHAPES and answer["rank"] == 1 and not fold:
            flag(issues, "PRIMARY_FORM", name, "Confirm this major form on sections and in reflections. A broad roll may need no fold.", "REVIEW")
    metrics = {}
    if plan.get("measure"):
        names = set()
        for group in plan["measure"].get("lines", {}).values():
            names.update([group] if isinstance(group, str) else group)
        paths = {n: net.Path(n, curves[n], False) for n in names if n in curves}
        metrics = proportions(plan["measure"], paths)
    for key, seen in plan.get("seen", {}).items():
        if key not in metrics:
            flag(issues, "SEEN_NOT_MEASURED", key, "Provide the rails for this design ratio.", "REVIEW")
        elif abs(metrics[key] - seen) > (3 if key.endswith("_deg") else max(0.02, abs(seen)*0.04)):
            flag(issues, "PROPORTION_DISAGREES", key, "Check this ratio in an independent view.", "REVIEW",
                 value=metrics[key], seen=seen)
    return dict(roles=roles, proportions=metrics, theme=plan["theme"])


def at_x(path, x):
    p = path.at(np.linspace(0, 1, 2001))
    i = int(np.abs(p[:, 0] - x).argmin())
    return p[i] if abs(p[i, 0] - x) < 60 else None


def slope(path):
    d = np.ptp(path.p[:, [0, 2]], axis=0)
    return float(np.degrees(np.arctan2(d[1], d[0])))


def proportions(m, curves):
    """The numbers a designer checks first, taken from the 3D lines."""
    out = {}
    front, rear, wheel = array(m["front_hub"], (2,), "front_hub"), array(m["rear_hub"], (2,), "rear_hub"), float(m["wheel_mm"])
    base = float(rear[0] - front[0])
    check(base > 500 and wheel > 200, "Give hubs as [x, z] in mm with the nose toward -X, and the tyre diameter")
    out["wheelbase_in_wheels"] = base / wheel
    used = m.get("lines", {})
    check(not set(used) - {"screen", "backlight", "belt", "roof_rail", "sill", "roof", "nose", "tail"}, "Unknown measure line")
    c = {}
    for k, names in used.items():
        names = names if isinstance(names, list) else [names]
        for n in names:
            check(n in curves, f"No curve named {n}")
        c[k] = [curves[n] for n in names]
    if "screen" in c:
        p = c["screen"][0].p
        foot = p[p[:, 2].argmin()]
        out["dash_to_axle"] = float((foot[0] - front[0]) / base)
        out["screen_rake_deg"] = slope(c["screen"][0])
    if "backlight" in c:
        out["backlight_rake_deg"] = slope(c["backlight"][0])
    if "nose" in c:
        out["front_overhang_in_wheels"] = float((front[0] - min(q.p[:, 0].min() for q in c["nose"])) / wheel)
    if "tail" in c:
        out["rear_overhang_in_wheels"] = float((max(q.p[:, 0].max() for q in c["tail"]) - rear[0]) / wheel)
    if "roof" in c:
        out["height_in_wheels"] = float(max(q.p[:, 2].max() for q in c["roof"]) / wheel)
    if "belt" in c and "roof_rail" in c:
        belt, rail = c["belt"][0], c["roof_rail"][0]
        lo, hi = max(belt.p[:, 0].min(), rail.p[:, 0].min()), min(belt.p[:, 0].max(), rail.p[:, 0].max())
        b, r = at_x(belt, (lo + hi) / 2), at_x(rail, (lo + hi) / 2)
        if b is not None and r is not None:
            out["tumblehome_deg"] = float(np.degrees(np.arctan2(abs(b[1]) - abs(r[1]), r[2] - b[2])))
            s = at_x(c["sill"][0], (lo + hi) / 2) if "sill" in c else None
            if s is not None:
                out["glass_share"] = float((r[2] - b[2]) / (r[2] - s[2]))
        out["belt_rise_deg"] = float(np.degrees(np.arctan2(belt.p[belt.p[:, 0].argmax(), 2] - belt.p[belt.p[:, 0].argmin(), 2],
                                                           np.ptp(belt.p[:, 0]))))  # fmt: skip
    return out


def crossings(curves, tags, low=6.0, high=60.0):
    """Two lines that meet in a view but not in depth. The skin between them can only dent."""
    out = []
    keep = {n: p for n, p in curves.items() if tags.get(n) != "trim"}
    names = sorted(keep)
    dense = {n: keep[n].at(np.linspace(0, 1, max(60, int(keep[n].length / 12)))) for n in names}
    for axis, plane in ((1, (0, 2)), (0, (1, 2)), (2, (0, 1))):
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                A, B = dense[a], dense[b]
                if np.any(A.min(0)[list(plane)] > B.max(0)[list(plane)] + 5) or np.any(B.min(0)[list(plane)] > A.max(0)[list(plane)] + 5):
                    continue
                d = np.linalg.norm(A[:, None, plane] - B[None, :, plane], axis=2)
                k, m = np.unravel_index(d.argmin(), d.shape)
                gap = abs(A[k, axis] - B[m, axis])
                if d[k, m] > 8 or not low < gap < high:
                    continue
                # Only where both lines face this view. A line running away from it says nothing about depth.
                ta, tb = (P[min(j + 1, len(P) - 1)] - P[max(j - 1, 0)] for P, j in ((A, k), (B, m)))
                if max(abs(t[axis]) / max(np.linalg.norm(t), 1e-9) for t in (ta, tb)) > 0.6:
                    continue
                # Stacked bumper lines run in parallel above each other and never meet. Only the side view shows
                # two lines merging into one ridge at a flat angle.
                fa, fb = ta[list(plane)], tb[list(plane)]
                along = abs(fa @ fb) / max(np.linalg.norm(fa) * np.linalg.norm(fb), 1e-9)
                if axis != 1 and along > np.cos(np.radians(25)):
                    continue
                out.append(dict(curves=[a, b], view="xyz"[axis], gap_mm=float(gap), xyz_mm=A[k].tolist()))
    best = {}
    for r in out:
        key = tuple(r["curves"])
        if key not in best or r["gap_mm"] < best[key]["gap_mm"]:
            best[key] = r
    return sorted(best.values(), key=lambda r: -r["gap_mm"])


def reading(d, metrics):
    """A short text the user can correct in one glance."""
    first = [n for n, r in d["lines"].items() if r["rank"] == 1]
    out = [d["vehicle"] + ", " + d["body"], d["theme"], ""]
    out += [f"- {k}: {v}" for k, v in d["volumes"].items()]
    out += ["", "Lines seen first: " + ", ".join(first)]
    out += [f"- {n}: {r['why']}" + (f" ({r['starts']} > {r['ends']})" if r.get("starts") else "")
            for n, r in d["lines"].items() if r["kind"] in SHAPES]  # fmt: skip
    if metrics:
        out += ["", "Proportions from the 3D lines"] + [f"- {k}: {v:.2f}" for k, v in metrics.items()]
    return "\n".join(out) + "\n"


def run(src, dst, blend, background):
    d = load(src)
    issues, metrics, meet = [], {}, []
    if blend:
        background("line_export.py", [dst / "native.json"], blend)
        saved = read(dst / "native.json")
        curves, tags = {}, {}
        for n, c in saved["curves"].items():
            if n.endswith(".opposite"):
                continue
            p = net.Path(n, c["points_mm"], c["cyclic"])
            side = 1.0 if np.median(p.p[:, 1]) >= -1 else -1.0
            q = p if c["cyclic"] else net.Path(n, _half(p, side))
            curves[n] = curves[n.removesuffix(".direct")] = q
            tags[n] = saved.get("tags", {}).get(n, {}).get("role")
        real = {n: curves[n] for n in tags}
        blank = [n for n in real if tags[n] != "section" and match(d["lines"], n) is None]
        if blank:
            flag(issues, "LINE_WITHOUT_REASON", blank[0], "Say what these lines are for, or delete them.", "REVIEW", curves=blank)
        empty = [k for k in d["lines"] if not any(match({k: 1}, n) for n in real)]
        if empty:
            flag(issues, "LINE_NOT_DRAWN", empty[0], "The reading names lines that do not exist yet.", "REVIEW", lines=empty)
        if d.get("measure"):
            metrics = proportions(d["measure"], curves)
        for r in crossings(real, tags)[:20]:
            meet.append(r)
            flag(issues, "LINES_MISS_IN_DEPTH", " / ".join(r["curves"]),
                 "They cross in one view but not in space. Repair the depth of the weaker line before any surface.",
                 "REVIEW", gap_mm=r["gap_mm"], view=r["view"], xyz_mm=r["xyz_mm"])  # fmt: skip
    for k, (lo, hi) in BANDS.items():
        if k in metrics and not lo <= metrics[k] <= hi:
            flag(issues, "UNUSUAL_PROPORTION", k, "Look at the side photo again. This would be rare on a road car.", "REVIEW",
                 value=metrics[k], usual=[lo, hi])  # fmt: skip
    for k, v in d.get("seen", {}).items():
        check(isinstance(v, (int, float)), f"seen: {k} needs a number measured in a photo")
        if k not in metrics:
            flag(issues, "SEEN_NOT_MEASURED", k, "Supply the lines for this proportion in measure.", "REVIEW")
            continue
        off = abs(metrics[k] - v)
        limit = 3.0 if k.endswith("_deg") else max(0.02, abs(v) * 0.04)
        if off > limit:
            flag(issues, "PROPORTION_DISAGREES", k, "The photo and the 3D lines tell different stories. Find out which is wrong.",
                 value=metrics[k], seen=v, limit=limit)  # fmt: skip
    shaping = [n for n, r in d["lines"].items() if r["kind"] in SHAPES and r["rank"] == 1]
    if len(shaping) > 3:
        flag(issues, "NO_HIERARCHY", shaping[0], "A side has one main idea. Rank its supporting lines 2 or 3.", "REVIEW", lines=shaping)
    (dst / "reading.txt").write_text(reading(d, metrics), encoding="utf-8")
    data = dict(status=result(issues), scope="Design reading and its agreement with the 3D lines. No surface, no approval.",
                issues=issues, proportions=metrics, crossings=meet, ready_for_panel_trial=False,
                brief=dict(lines=len(d["lines"]), forms=len(d["forms"]), depth_conflicts=len(meet),
                           proportions={k: round(v, 2) for k, v in metrics.items()}))  # fmt: skip
    write(dst / "report.json", data)
    return data


def dents(forms, owner, grids, pts, normal):
    """Compare each built panel with the form the reading gave it."""
    out = []
    for pid, (_, _, g) in grids.items():
        row = match(forms, pid)
        if row is None or g is None or row["form"] in ("free", "s_curve"):
            continue
        worst = (0.0, None)
        for lines in (g, g.T):
            if lines.shape[1] < 3:
                continue
            for ids in lines[1:-1] if len(lines) > 2 else lines:
                a, b = pts[ids[0]], pts[ids[-1]]
                span = max(np.linalg.norm(b - a), 1e-6)
                u = (b - a) / span
                rel = pts[ids[1:-1]] - a
                off = rel - (rel @ u)[:, None] * u
                rise = (off * normal[ids[1:-1]]).sum(1)
                bad = -rise if row["form"] == "convex" else rise if row["form"] == "concave" else np.abs(rise) - 0.02 * span
                k = int(bad.argmax())
                if bad[k] > worst[0]:
                    worst = float(bad[k]), pts[ids[1 + k]].tolist()
        if worst[0] > 3:
            out.append(dict(panel=pid, form=row["form"], against_mm=worst[0], xyz_mm=worst[1]))
    return sorted(out, key=lambda r: -r["against_mm"])
