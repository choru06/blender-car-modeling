"""Lay approved parting lines onto the finished body and prepare the final cut. Cuts nothing."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
import numpy as np
from mathutils import Vector
from curve_math import bezier_samples, by_length, closest, fit
from panel_audit import Panel
from qa_native import coords
from quality import check, flag, read, result, summary, valid_name, write
from rails import bezier
from sheet import CORNER_MM, EDGE_MM, FLANGE_BEND_MM, FLANGE_MM, HEM_MM, SHEET_MM, radius_field
import rounding
import making


def load(name, mm):
    ob = bpy.context.scene.objects.get(name)
    check(ob is not None and ob.type == "CURVE", f"No approved curve named {name}")
    xyz, closed = coords(ob)
    return bezier_samples(*xyz, closed, 48) * mm, closed


def chain(names, mm, snap):
    """Join the pieces of one opening in any order and direction."""
    parts = [load(n, mm) for n in names]
    if len(parts) == 1:
        return parts[0]
    check(not any(c for _, c in parts), "Use one closed curve, or several open ones")
    left = [(n, p) for n, (p, _) in zip(names[1:], parts[1:])]
    path = parts[0][0]
    while left:
        best = min(
            (np.linalg.norm(path[-1] - (q[0] if f else q[-1])), i, f)
            for i, (_, q) in enumerate(left)
            for f in (True, False)
        )
        gap, i, forward = best
        n, q = left.pop(i)
        check(gap <= snap, f"{n} is {gap:.1f} mm from its neighbour. Repair the joint in the draft.")
        path = np.vstack([path, (q if forward else q[::-1])[1:]])
    closed = np.linalg.norm(path[0] - path[-1]) <= snap
    if closed:
        path[-1] = path[0]
    return path, bool(closed)


def spread(p, step):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    n = max(12, int(s[-1] / step))
    return np.stack([np.interp(np.linspace(0, s[-1], n + 1), s, x) for x in p.T], 1)


def tightest(p):
    """Smallest radius along a closed line, over steps of about 5 mm."""
    q = by_length(p, max(24, int(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() / 5)))[:-1]
    a, b = q - np.roll(q, 1, 0), np.roll(q, -1, 0) - q
    la, lb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    turn = np.arccos(np.clip((a * b).sum(1) / (la * lb), -1, 1))
    return float(((la + lb) / 2 / np.maximum(turn, 1e-6)).min())


def lay(panel, p):
    hits = [panel.tree.find_nearest(Vector(q)) for q in p]
    return (
        np.array([tuple(h[0]) for h in hits]),
        np.array([tuple(h[1]) for h in hits]),
        np.array([h[3] for h in hits]),
    )


def rim(panel):
    f = np.asarray(panel.faces)
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    u, n = np.unique(e, axis=0, return_counts=True)
    return panel.p[np.unique(u[n == 1])], u[n == 1]


def ring_at(panel, border, spot):
    """The closed border loop of the sheet that passes a point."""
    link = {}
    for a, b in border.tolist():
        link.setdefault(a, []).append(b)
        link.setdefault(b, []).append(a)
    ids = np.array(list(link))
    start = int(ids[np.linalg.norm(panel.p[ids] - spot, axis=1).argmin()])
    loop, last, now = [start], None, start
    while True:
        step = next((k for k in link[now] if k != last), None)
        if step is None or step == start:
            break
        loop.append(step)
        last, now = now, step
    return np.asarray(panel.p[loop + [start]], float)


def fold_lines(master, mm):
    """Points along the pressed fold lines of the body, and how far their round reaches."""
    rounds = [m for m in master.modifiers if m.type == "BEVEL" and m.limit_method == "WEIGHT"]
    if not rounds or "fold_reach_mm" not in master:
        return [], 0.0
    for m in rounds:
        m.show_viewport = False
    bpy.context.view_layer.update()
    ev = master.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    tag = np.empty(len(me.edges), "f")
    me.attributes["bevel_weight_edge"].data.foreach_get("value", tag)
    world = np.array(ev.matrix_world)
    out = []
    for i in np.where(tag > 1e-4)[0]:
        a, b = (world[:3, :3] @ np.array(me.vertices[v].co) + world[:3, 3] for v in me.edges[i].vertices)
        out += [(a + (b - a) * t) * mm for t in (0, 0.25, 0.5, 0.75, 1)]
    ev.to_mesh_clear()
    for m in rounds:
        m.show_viewport = True
    bpy.context.view_layer.update()
    return np.round(out, 2).tolist(), float(master["fold_reach_mm"])


def along(path, q):
    """Unit direction of a path beside a point."""
    k = int(np.linalg.norm(path - q, axis=1).argmin())
    d = path[min(k + 2, len(path) - 1)] - path[max(k - 2, 0)]
    return d / np.linalg.norm(d)


def meet(panel, line, rail, join, width, room):
    """End a line on another one: trim an overshoot, or carry on straight ahead.

    The tool ends square to its own line. Where two lines meet at a slant it stops early, so that it
    cannot nick the far panel. The rounded corners open what is left.
    """
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    fine = np.linspace(max(0, s[-1] - 3 * join), s[-1], 200)
    tail = np.stack([np.interp(fine, s, x) for x in line.T], 1)
    d, foot, _ = closest(rail, tail)
    k = int(d.argmin())
    if d[k] < 1.0:
        end, stop = foot[k], fine[k]
    else:
        way = along(line, line[-1])
        reach = line[-1] + way * np.linspace(0, 2 * join, 200)[:, None]
        d, foot, _ = closest(rail, reach)
        end, stop = foot[int(d.argmin())], s[-1]
    end = np.array(panel.tree.find_nearest(Vector(end))[0])
    # Leave room for the last span, so the end does not kink.
    kept = line[s < stop - 6]
    line = np.vstack([kept, end])
    angle = float(np.degrees(np.arccos(np.clip(abs(along(line, end) @ along(rail, end)), 0, 1))))
    a = np.radians(max(angle, 5))
    rest = max(0.0, (width * np.cos(a) - 0.4 * room) / np.sin(a))
    if rest > 0:
        d = line[-1] - line[-2]
        line = np.vstack([line[:-1], end - d / np.linalg.norm(d) * min(rest, 0.8 * np.linalg.norm(d))])
    return line, end, angle, float(rest)


def run(spec, out, trial=None):
    scene = bpy.context.scene
    mm = scene.unit_settings.scale_length * 1000
    master = scene.objects[spec["master"]]
    check(master.type == "MESH", "Choose the uncut body")
    # At level 2 the last row of display normals leans by about a degree on a curved rim. That is
    # sampling, not a dent, and it halves with each level. Cut and inspect at level 3.
    level = int(spec.get("level", 3))
    check(level in (2, 3, 4), "Use level 2..4")
    for m in master.modifiers:
        if m.type == "SUBSURF":
            m.levels = m.render_levels = level
    bpy.context.view_layer.update()
    folds, fold_reach = fold_lines(master, mm)
    panel = Panel(master, bpy.context.evaluated_depsgraph_get(), mm)
    edge, border = rim(panel)
    snap, reach = float(spec.get("snap_mm", 5)), float(spec.get("lift_mm", 12))
    issues, rows, cuts = [], {}, []
    from hierarchy import Vehicle

    rig = Vehicle(spec.get("root", "Vehicle"))
    mat = bpy.data.materials.new("Cut guide")
    mat.diffuse_color = (0.9, 0.25, 0.1, 1)
    asked = spec.get("gap_mm")
    bevel_mm = float(spec.get("bevel_mm", EDGE_MM))
    thickness = float(spec.get("thickness_mm", HEM_MM))
    assumed = []
    check(2.1 * bevel_mm <= thickness, "The inner and outer edge radius do not fit in this thickness_mm")
    want = spec.get("corner_mm", CORNER_MM)
    if "corner_mm" not in spec:
        assumed.append(f"Panel corners use a radius of {CORNER_MM:g} mm. Read it from a photo and set corner_mm.")
    if bevel_mm < SHEET_MM + 0.2:
        assumed.append(f"An edge radius of {bevel_mm:g} mm is sharper than folded {SHEET_MM:g} mm steel. Real hems start near {SHEET_MM + 0.2:g} mm.")

    def corner_radius(key):
        value = want.get(key, want.get("default", CORNER_MM)) if isinstance(want, dict) else want
        return radius_field(value, "corner_mm", max(1.0, 1.4 * bevel_mm))

    def up(q):
        return np.array(panel.tree.find_nearest(Vector(q))[1])
    join = float(spec.get("join_mm", 15))
    family = {}
    for key, names in spec["lines"].items():
        first = scene.objects.get(names[0] if isinstance(names, list) else names)
        family[key] = str(first.get("family", "")) if first else ""
    gaps = {}

    def set_gap(key, host=None):
        if isinstance(asked, dict) and key in asked:
            gaps[key] = float(asked[key])
        elif asked is not None and not isinstance(asked, dict):
            gaps[key] = float(asked)
        else:
            gaps[key] = making.gap_for(family[key], family.get(host, ""))
        check(0.3 <= gaps[key] <= 40, f"{key}: use a gap between 0.3 and 40 mm")

    for key in family:
        set_gap(key)
    if not isinstance(asked, (int, float)):
        assumed.append("Openings without a measured gap_mm use values that are usual in production.")
    laid = {}
    for key, names in spec["lines"].items():
        valid_name(key)
        path, closed = chain(names if isinstance(names, list) else [names], mm, snap)
        path, turns, missed = rounding.blunt(path, closed, corner_radius(key) + gaps[key] / 2, up, panel.tree)
        for q in missed:
            flag(issues, "CORNER_ROOM", key, "There is no room for this corner radius. Use a smaller corner_mm.",
                 "REVIEW", xyz_mm=q, radius_mm=corner_radius(key))  # fmt: skip
        path = rounding.follow(path)
        foot, normal, lift = lay(panel, path)
        rows[key] = dict(rounded_turns_deg=[round(t) for t in turns], curves=names, closed=closed, lift_mm=summary(lift), joins=[])
        if lift.max() > reach:
            i = int(lift.argmax())
            flag(issues, "SEAM_OFF_BODY", key,
                 "This line leaves the body. Correct the line or the body there. Do not raise lift_mm to hide it.",
                 mm=float(lift.max()), xyz_mm=path[i])  # fmt: skip
            continue
        laid[key] = dict(foot=np.vstack([foot[:-1], foot[:1]]) if closed else foot, closed=closed, ends={})
    # First see which end belongs to which line, then draw the hosts before their guests.
    for key, a in laid.items():
        for end in () if a["closed"] else (0, -1):
            tip = a["foot"][end]
            rival = {k: closest(b["foot"], tip[None])[0][0] for k, b in laid.items() if k != key}
            host = min(rival, key=rival.get, default=None)
            rim_mm = float(np.linalg.norm(edge - tip, axis=1).min())
            if host and rival[host] <= join and rival[host] < rim_mm:
                a["ends"][end] = host
            elif rim_mm <= float(spec.get("extend_mm", 25)):
                a["ends"][end] = None
            else:
                near = f" Nearest line: {host}, {rival[host]:.0f} mm away." if host else ""
                flag(issues, "SEAM_OPEN_END", f"{key}:{'start' if end == 0 else 'end'}",
                     "This end stops inside the body. Join it to another line or close the loop." + near,
                     edge_mm=rim_mm)  # fmt: skip
    order = sorted(laid, key=lambda k: any(laid[k]["ends"].values()))
    for key in order:
        hosts = [h for h in laid[key]["ends"].values() if h]
        if hosts:
            set_gap(key, hosts[0])
    made, spots = {}, []
    for key in order:
        a, row = laid[key], rows[key]
        foot, closed = a["foot"], a["closed"]
        for end, host in a["ends"].items():
            line = foot if end == -1 else foot[::-1]
            if host is None:
                # A free end must pass the open edge, or the panel stays attached by a sliver.
                way = line[-1] - line[-7]
                way /= np.linalg.norm(way)
                rim_mm = np.linalg.norm(edge - line[-1], axis=1).min()
                # The edge may run at a slant, so walk to where the sheet really ends.
                ahead = line[-1] + way * np.arange(0, 4 * rim_mm + 5, 0.5)[:, None]
                lies = rounding.outward_reach(panel.tree, ahead)
                line = np.vstack([line, line[-1] + way * (lies + 14)])
            else:
                rail = made.get(host, laid[host]["foot"])
                line, spot, angle, rest = meet(panel, line, rail, join, gaps[key] / 2 + 1.4 * bevel_mm, gaps[host])
                spots.append((key, host, spot))
                row["joins"].append(host)
                row["rest_mm"] = max(rest, row.get("rest_mm", 0))
                row.setdefault("joint_deg", []).append(round(angle))
                if angle < 30:
                    flag(issues, "SEAM_JOINT_ANGLE", key,
                         f"It meets {host} at {angle:.0f} degrees and leaves a needle of sheet metal. "
                         "Check which line ends where in the photo.",
                         "REVIEW", degrees=angle, xyz_mm=spot)  # fmt: skip
            foot = line if end == -1 else line[::-1]
        normal = lay(panel, foot)[1]
        out_axis = normal.sum(0) / max(np.linalg.norm(normal.sum(0)), 1e-9)
        row["min_normal_cos"] = float((normal @ out_axis).min())
        pts = foot[:-1] if closed else foot
        if row["rounded_turns_deg"]:
            c = rounding.through(pts / mm, closed)
        else:
            c, _ = fit(pts / mm, 0.0004, closed, maxcv=min(128, len(pts)))
        ob = bezier("Cut " + key, c, closed, mat, scene.collection)
        ob.data.bevel_depth = 0
        ob["role"] = "parting"
        ob["shape_basis"] = scene.get("guide_basis", "measured")
        bpy.context.view_layer.update()
        again = bezier_samples(*coords(ob)[0], closed, 24) * mm
        made[key] = again
        free = [h is None for h in (a["ends"].get(0, ""), a["ends"].get(-1, ""))]
        d = lay(panel, again[24 * free[0] : len(again) - 24 * free[1]])[2]
        row["on_skin_mm"] = float(d.max())
        row["fit_mm"] = float(closest(again, foot)[0].max())
        if row["fit_mm"] > 1.0:
            flag(issues, "SEAM_RIPPLE", key, "The laid line left the drawn one.", mm=row["fit_mm"])
        if d.max() > 1.5:
            flag(issues, "SEAM_RIPPLE", key, "The laid line cuts across a tight corner. Add marks there.", mm=float(d.max()))
        # A lamp or a filler door turns within a few centimetres and needs closer stations than a long line.
        pitch = float(spec.get("pitch_mm", 6))
        if "pitch_mm" not in spec and closed and np.linalg.norm(np.diff(again, axis=0), axis=1).sum() < 1500:
            pitch = float(np.clip(np.radians(10) * tightest(again), 2.5, pitch))
        # One direction serves a flat opening. A line that wraps around the body follows its skin.
        cuts.append(dict(id=key, rail=ob.name, gap_mm=gaps[key],
                         out=out_axis.tolist() if row["min_normal_cos"] >= 0.85 else "skin",
                         # Just deep enough for the sheet. A deep tool folds over itself in tight bends.
                         depth_mm=max(20.0, 6 * thickness), pitch_mm=round(pitch, 2),
                         samples=int(np.clip(np.linalg.norm(np.diff(again, axis=0), axis=1).sum() / 25, 81, 401)),
                         joins=row["joins"], rest_mm=row.get("rest_mm", 0.0)))  # fmt: skip
    keys = list(made)
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            pa, pb = (by_length(made[k], 400) for k in (a, b))
            d, _, _ = closest(pb, pa)
            joint = [q for x, y, q in spots if {x, y} == {a, b}]
            if any(len(laid[k]["ends"]) < 2 and not laid[k]["closed"] for k in (a, b)):
                continue  # already reported as an open end
            if not joint and d.min() < 1.0:
                # Two lines that cross completely.
                k = int(d.argmin())
                slope = np.degrees(np.arccos(np.clip(abs(along(pa, pa[k]) @ along(pb, pa[k])), 0, 1)))
                joint = [pa[k]] if slope > 30 else []
                spots += [(a, b, q) for q in joint]
            clear = np.array([all(np.linalg.norm(q - s) > 30 for s in joint) for q in pa])
            if (d[clear] < 1.25 * (gaps[a] + gaps[b])).any():
                k = int(np.where(clear, d, np.inf).argmin())
                flag(issues, "SEAMS_TOUCH", a, f"Runs too close beside {b} for two separate gaps.", "REVIEW",
                     mm=float(d[k]), xyz_mm=pa[k])  # fmt: skip
    panels = making.inspect(panel, made)
    pieces = [r["area_cm2"] for r in panels]
    for code, where, action, extra in making.judge(panels)[0]:
        flag(issues, code, where, action, "REVIEW", **extra)
    assumed += making.judge(panels)[1]
    # No panel has a sharp corner. Round every joint, and every end at an open edge of the sheet.
    joints, arcs, tips = [], [], [4.0 * thickness**2]

    def join_up(key, spot, arms, wide, floor=0.05, open_from=99):
        joint = dict(cut=key, xyz_mm=spot.tolist(), reach_mm=0.0)
        for a, b, angle, which in rounding.pairs(arms, up(spot)):
            goal = corner_radius(key)
            gap_mm = min(wide[w] for w in which)
            shift = tuple((wide[w] - gap_mm) / 2 - 0.15 * (w >= open_from) for w in which)
            bend = max(np.arccos(np.clip(rounding.tangent(q)[2] @ rounding.tangent(q)[min(60, len(q) - 3)], -1, 1)) / 15
                       for q in (a, b))  # fmt: skip
            # The corner tool runs a hair inside the openings it links. Walls that coincide cannot be cut.
            slack = min(0.15, floor + float(spec.get("pitch_mm", 6)) ** 2 * bend / 8)
            made_arc = rounding.arc(a, b, spot, up(spot), goal + gap_mm / 2 - slack, panel.tree,
                                   free=tuple(w >= open_from for w in which), shift=shift)  # fmt: skip
            if made_arc is None:
                flag(issues, "CORNER_ROOM", key, "There is no room for this corner radius. Use a smaller corner_mm.",
                     "REVIEW", xyz_mm=spot, radius_mm=goal)  # fmt: skip
                continue
            tips.append(rounding.offcut(goal + gap_mm, angle, thickness))
            joint["reach_mm"] = max(joint["reach_mm"], made_arc["reach"])
            arcs.append(dict(made_arc, radius=goal, slack=slack, gap=gap_mm))
        joints.append(joint)

    if not issues:
        for key, host, spot in spots:
            arms, wide = [], []
            for k in (key, host):
                line = made[k]
                if not laid[k]["closed"] and laid[k]["ends"].get(0) and np.linalg.norm(line[0] - spot) < join:
                    line = np.vstack([spot, line])
                if not laid[k]["closed"] and laid[k]["ends"].get(-1) and np.linalg.norm(line[-1] - spot) < join:
                    line = np.vstack([line, spot])
                arms += rounding.branches(line, spot, laid[k]["closed"], 90)
                wide += [gaps[k]] * (len(arms) - len(wide))
            join_up(key, spot, arms, wide)
        for key in keys:
            for end in [e for e, h in laid[key]["ends"].items() if h is None]:
                line = made[key] if end == -1 else made[key][::-1]
                ring = ring_at(panel, border, line[-1])
                line = rounding.dense(line)
                tail = line[-240:]
                way = tail[-1] - tail[0]
                d, foot, _ = closest(ring, tail)
                foot = foot[int(d.argmin())]
                # Beyond the edge there is no skin to lie on, so crossings are found in its tangent plane.
                foot = rounding.crossing(ring, tail, foot, up(foot))
                beside = rounding.outside(ring, foot, way, up(foot), gaps[key] / 2)
                spot = rounding.crossing(beside, tail, foot, up(foot))
                inward = max(rounding.branches(line, spot, False, 90), key=lambda q: -(q[-1] - q[0]) @ way)
                join_up(key, spot, [inward, *rounding.branches(beside, spot, False, 90)], [gaps[key]] * 3, 0.1, 1)
    # Tips behind a rounded corner come loose and are dropped by size. A real part must be clearly bigger.
    drop = 1.3 * max(tips)
    if panels and min(r["area_cm2"] for r in panels) * 200 < 1.5 * drop:
        flag(issues, "PART_LIKE_OFFCUT", min(panels, key=lambda r: r["area_cm2"])["lines"][0],
             "This part is as small as the waste of the corner rounding. Use a smaller corner_mm next to it.",
             "REVIEW", area_cm2=min(r["area_cm2"] for r in panels))  # fmt: skip
    tools = []
    width = max(gaps.values(), default=4) + 2.8 * bevel_mm + 2
    for a in arcs:
        # One tool may hold many corners as long as they keep clear of each other.
        for t in tools:
            if t[0]["gap"] == a["gap"] and all(closest(b["path"], a["path"])[0].min() > width for b in t):
                t.append(a)
                break
        else:
            tools.append([a])
    rounds = []
    for i, t in enumerate(tools):
        key = f"Corners{i + 1}"
        ob = rounding.curve("Cut " + key, [a["path"] for a in t], mm, mat, scene.collection)
        ob["role"] = "parting"
        ob["shape_basis"] = scene.get("guide_basis", "measured")
        slack = max(a["slack"] for a in t)
        rounds.append(dict(id=key, rail=ob.name, gap_mm=t[0]["gap"] - 2 * slack, slack_mm=slack, out="skin", pitch_mm=1.5, depth_mm=max(12.0, 4 * thickness),
                           arcs=[dict(radius_mm=a["radius"], centre_mm=a["centre"].tolist(),
                                      probe_mm=a["middle"][[len(a["middle"]) * n // 4 for n in (1, 2, 3)]].tolist())
                                 for a in t]))  # fmt: skip
    # The metal of a wheel opening turns inward. The fold stops short of every rounded corner.
    arches = [o.name for o in scene.objects if o.type == "CURVE" and str(o.get("family", "")).endswith("_arch")
              and np.linalg.norm(lay(panel, load(o.name, mm)[0][::12])[2], ord=np.inf) < reach]  # fmt: skip
    if "arches" in spec:
        arches = list(spec["arches"])
        for n in arches:
            load(n, mm)
    fold_mm = float(spec.get("flange_mm", FLANGE_MM))
    flange = None
    if arches and fold_mm > 0:
        check(fold_mm >= 2 * FLANGE_BEND_MM, "Use flange_mm 0 for none, or at least twice the bend radius")
        near = [j for j in joints if min(closest(load(n, mm)[0], [np.array(j["xyz_mm"])])[0][0] for n in arches) < 60]
        flange = dict(rails=sorted(arches), width_mm=fold_mm, radius_mm=float(spec.get("flange_radius_mm", FLANGE_BEND_MM)),
                      stops_mm=[j["xyz_mm"] for j in near],
                      clear_mm=max([j["reach_mm"] for j in near], default=0.0) + 10.0)  # fmt: skip
        if "flange_mm" not in spec:
            assumed.append(f"Wheel openings are folded inward by {FLANGE_MM:g} mm. Set flange_mm if a photo shows more or less.")
    parts = making.fittings(panel, made, {k: laid[k]["closed"] for k in made}, family, spec.get("parts")) if made else []
    # Glass and roof joints are not empty gaps on a real car. A rubber or painted strip closes them.
    strips = []
    glazed = {r["line"] for r in parts if r["kind"] in ("screen", "pane")}
    for k in made:
        kind = "seal" if k in glazed else "moulding" if family[k] == "roof" and k in spec["lines"] else None
        if not kind:
            continue
        ends = laid[k]["ends"]
        short = [0.0, 0.0]
        for i, e in enumerate((0, -1)):
            if not laid[k]["closed"]:
                host = ends.get(e)
                short[i] = gaps[host] / 2 + 1.0 if host else 16.0
        strips.append(dict(line=k, kind=kind, rail="Cut " + k, gap_mm=gaps[k], closed=laid[k]["closed"], short_mm=short))
    witness = []
    names = list(dict.fromkeys(spec.get("witness", [])))
    for n in list(names):
        # Both sides of the car must vouch for the body before it is split.
        twin = n.replace(".direct", ".opposite") if n.endswith(".direct") else n.replace(".opposite", ".direct")
        if twin not in names and twin in scene.objects:
            names.append(twin)
    for n in names:
        witness += load(n, mm)[0][:: max(1, len(load(n, mm)[0]) // 3)].tolist()
    data = dict(
        status=result(issues),
        scope="Parting lines on the uncut body. The cut is a separate step.",
        basis=scene.get("guide_basis", "measured"),
        issues=issues,
        assumed=assumed,
        lines=rows,
        corners=[dict(cut=j["cut"], xyz_mm=j["xyz_mm"]) for j in joints],
        panels_cm2=pieces,
        panels=panels,
        trial=None,
        ready_for_panel_trial=False,
        brief={k: round(r["lift_mm"]["maximum"], 1) for k, r in rows.items()},
        cut=dict(master=master.name, output=spec.get("output", "Panels"), root=spec.get("root", "Vehicle"),
                 thickness_mm=thickness, bevel_mm=bevel_mm, corners=rounds, joints=joints, flange=flange, offcut_mm2=round(drop, 1), expected_islands=len(pieces),
                 parts=parts, strips=strips,
                 # The agent confirms the body in both views before changing this word.
                 shape_review="pending", witness_mm=witness, witness_tolerance_mm=float(spec.get("witness_mm", 10)),
                 # Inspect every vertex of the body, not a sample.
                 flow=dict(budget=min(250000, len(panel.p) + 100),
                           **(dict(folds_mm=folds, fold_band_mm=fold_reach + 2.5) if folds else {})),
                 # Other samplings of the same line, judged with the same limits.
                 alternate_pitch_mm=[{c["id"]: round(min(25.0, max(1.0, c["pitch_mm"] * k)), 2) for c in cuts}
                                     | {c["id"]: round(c["pitch_mm"] * k, 2) for c in rounds}
                                     # A corner tool leaves a long line at a grazing angle. A few hundredths
                                     # of a millimeter of its width move that place, its stations do not.
                                     | {"Gap " + c["id"]: round(c["gap_mm"] - d, 3) for c in rounds}
                                     for k, d in ((0.92, 0.06), (1.09, 0.12), (0.84, 0.18), (1.17, 0.24), (0.77, 0.3))],
                 intersection_budget=max(160000, 4 * len(panel.faces)), cuts=cuts, line_approval=spec.get("line_approval")),
    )  # fmt: skip
    if not issues and trial:
        check(trial.suffix == ".blend" and not trial.exists(), "Fresh .blend required")
        rig.assign([scene.objects["Cut " + k] for k in [*made, *(r["id"] for r in rounds)]], "guides")
        bpy.ops.wm.save_as_mainfile(filepath=str(trial.resolve()), copy=True)
        data["trial"] = trial.name
        write(out.with_name("cut.json"), data["cut"])
    write(out, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("spec", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--trial", type=Path)
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    check(bpy.app.background and bpy.data.filepath, "Open the saved body file")
    from vehicle_approval import native_guard

    if native_guard(a.spec, a.report, "seams"):
        run(read(a.spec), a.report, a.trial)
