"""Lay approved parting lines onto the finished body and prepare the final cut. Cuts nothing."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree
from curve_math import bezier_samples, by_length, closest, fit
from panel_audit import Panel
from qa_native import coords
from quality import check, flag, read, result, summary, valid_name, write
from rails import bezier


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
    return panel.p[np.unique(u[n == 1])]


def along(path, q):
    """Unit direction of a path beside a point."""
    k = int(np.linalg.norm(path - q, axis=1).argmin())
    d = path[min(k + 2, len(path) - 1)] - path[max(k - 2, 0)]
    return d / np.linalg.norm(d)


def meet(panel, line, rail, join):
    """End a line exactly on another one: trim an overshoot, or carry on straight ahead."""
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
    angle = np.degrees(np.arccos(np.clip(abs(along(line, end) @ along(rail, end)), 0, 1)))
    return line, float(angle)


def islands(panel, paths, least_mm2=500):
    """Areas of the separate panels, counted on the uncut skin before anything is cut."""
    if not paths:
        return [1.0]
    f = np.asarray(panel.faces)
    p = np.asarray(panel.p, float)[f]
    centre = p.mean(1)
    radius = np.linalg.norm(p - centre[:, None], axis=2).max(1)
    dense = np.vstack([by_length(q, max(2, int(np.linalg.norm(np.diff(q, axis=0), axis=1).sum()))) for q in paths])
    tree = KDTree(len(dense))
    for i, q in enumerate(dense):
        tree.insert(q, i)
    tree.balance()
    blocked = np.array([tree.find(c)[2] < r + 0.5 for c, r in zip(centre, radius)])
    edge = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    owner = np.tile(np.arange(len(f)), 3)
    k = np.lexsort((edge[:, 1], edge[:, 0]))
    same = (edge[k][1:] == edge[k][:-1]).all(1)
    root = list(range(len(f)))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for a, b in zip(owner[k][1:][same].tolist(), owner[k][:-1][same].tolist()):
        if not blocked[a] and not blocked[b]:
            root[find(a)] = find(b)
    label = np.array([find(i) for i in range(len(f))])
    area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    size = np.bincount(label[~blocked], area[~blocked])
    return sorted((float(x) for x in size if x > least_mm2), reverse=True)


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
    panel = Panel(master, bpy.context.evaluated_depsgraph_get(), mm)
    edge = rim(panel)
    snap, reach = float(spec.get("snap_mm", 5)), float(spec.get("lift_mm", 12))
    issues, rows, cuts = [], {}, []
    from hierarchy import Vehicle

    rig = Vehicle(spec.get("root", "Vehicle"))
    mat = bpy.data.materials.new("Cut guide")
    mat.diffuse_color = (0.9, 0.25, 0.1, 1)
    gap_mm, bevel_mm = float(spec.get("gap_mm", 4)), float(spec.get("bevel_mm", 0.6))
    join = float(spec.get("join_mm", 15))
    laid = {}
    for key, names in spec["lines"].items():
        valid_name(key)
        path, closed = chain(names if isinstance(names, list) else [names], mm, snap)
        path = spread(path, 12.0)
        foot, normal, lift = lay(panel, path)
        rows[key] = dict(curves=names, closed=closed, lift_mm=summary(lift), joins=[])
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
    made, spots = {}, []
    for key in order:
        a, row = laid[key], rows[key]
        foot, closed = a["foot"], a["closed"]
        for end, host in a["ends"].items():
            line = foot if end == -1 else foot[::-1]
            if host is None:
                # A free end must pass the open edge, or the panel stays attached by a sliver.
                way = line[-1] - line[-7]
                rim_mm = np.linalg.norm(edge - line[-1], axis=1).min()
                line = np.vstack([line, line[-1] + way / np.linalg.norm(way) * (rim_mm + 12)])
            else:
                rail = made.get(host, laid[host]["foot"])
                line, angle = meet(panel, line, rail, join)
                spots.append((key, host, line[-1]))
                row["joins"].append(host)
                # The tool ends square to its own line and must stay inside the other opening.
                slip = (gap_mm / 2 + bevel_mm) / np.tan(np.radians(angle))
                if slip > 0.85 * gap_mm / 2:
                    flag(issues, "SEAM_JOINT_ANGLE", key,
                         f"It meets {host} at {angle:.0f} degrees. Turn the last stretch closer to a right angle.",
                         "REVIEW", degrees=float(angle), xyz_mm=line[-1])  # fmt: skip
            foot = line if end == -1 else line[::-1]
        normal = lay(panel, foot)[1]
        out_axis = normal.sum(0) / max(np.linalg.norm(normal.sum(0)), 1e-9)
        row["min_normal_cos"] = float((normal @ out_axis).min())
        pts = foot[:-1] if closed else foot
        c, _ = fit(pts / mm, 0.0004, closed, maxcv=min(120, len(pts)))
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
        if d.max() > 1.5:
            flag(issues, "SEAM_RIPPLE", key, "The laid line cuts across a tight corner. Add marks there.", mm=float(d.max()))
        # One direction serves a flat opening. A line that wraps around the body follows its skin.
        cuts.append(dict(id=key, rail=ob.name, gap_mm=gap_mm,
                         out=out_axis.tolist() if row["min_normal_cos"] >= 0.85 else "skin",
                         pitch_mm=float(spec.get("pitch_mm", 6)),
                         samples=int(np.clip(np.linalg.norm(np.diff(again, axis=0), axis=1).sum() / 25, 81, 401)),
                         joins=row["joins"]))  # fmt: skip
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
                joint = [pa[k]] if slope > 50 else []
            clear = np.array([all(np.linalg.norm(q - s) > 30 for s in joint) for q in pa])
            if (d[clear] < gap_mm * 2.5).any():
                k = int(np.where(clear, d, np.inf).argmin())
                flag(issues, "SEAMS_TOUCH", a, f"Runs too close beside {b} for two separate gaps.", "REVIEW",
                     mm=float(d[k]), xyz_mm=pa[k])  # fmt: skip
    pieces = islands(panel, list(made.values()))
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
        lines=rows,
        panels_cm2=[round(a / 100) for a in pieces],
        trial=None,
        ready_for_panel_trial=False,
        brief={k: round(r["lift_mm"]["maximum"], 1) for k, r in rows.items()},
        cut=dict(master=master.name, output=spec.get("output", "Panels"), root=spec.get("root", "Vehicle"),
                 thickness_mm=2.0, bevel_mm=bevel_mm, expected_islands=len(pieces),
                 # The agent confirms the body in both views before changing this word.
                 shape_review="pending", witness_mm=witness, witness_tolerance_mm=float(spec.get("witness_mm", 10)),
                 # Inspect every vertex of the body, not a sample.
                 flow=dict(budget=min(250000, len(panel.p) + 100)),
                 # Other samplings of the same line, judged with the same limits.
                 alternate_pitch_mm=[{c["id"]: round(min(25.0, max(1.0, c["pitch_mm"] * k)), 2) for c in cuts}
                                     for k in (0.92, 1.09, 0.84, 1.17, 0.77)],
                 intersection_budget=max(160000, 4 * len(panel.faces)), cuts=cuts, line_approval=spec.get("line_approval")),
    )  # fmt: skip
    if not issues and trial:
        check(trial.suffix == ".blend" and not trial.exists(), "Fresh .blend required")
        rig.assign([scene.objects["Cut " + k] for k in made], "guides")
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
