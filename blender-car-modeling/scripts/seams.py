"""Lay approved parting lines onto the finished body and prepare the final cut. Cuts nothing."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
import numpy as np
from mathutils import Vector
from curve_math import bezier_samples, closest, fit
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
    made = []
    for key, names in spec["lines"].items():
        valid_name(key)
        path, closed = chain(names if isinstance(names, list) else [names], mm, snap)
        path = spread(path, 12.0)
        foot, normal, lift = lay(panel, path)
        row = dict(curves=names, closed=closed, lift_mm=summary(lift))
        rows[key] = row
        if lift.max() > reach:
            i = int(lift.argmax())
            flag(issues, "SEAM_OFF_BODY", key,
                 "This line leaves the body. Correct the line or the body there. Do not raise lift_mm to hide it.",
                 mm=float(lift.max()), xyz_mm=path[i])  # fmt: skip
            continue
        if not closed:
            # A free end must pass the open edge, or the panel stays attached by a sliver.
            for end, inner in ((0, 6), (-1, -7)):
                gap = np.linalg.norm(edge - foot[end], axis=1).min()
                way = foot[end] - foot[inner]
                way /= np.linalg.norm(way)
                if gap <= float(spec.get("extend_mm", 25)):
                    tip = foot[end] + way * (gap + 12)
                    foot = np.vstack([tip, foot]) if end == 0 else np.vstack([foot, tip])
                    normal = np.vstack([normal[:1], normal]) if end == 0 else np.vstack([normal, normal[-1:]])
                else:
                    flag(issues, "SEAM_OPEN_END", f"{key}:{'start' if end == 0 else 'end'}",
                         "This end stops inside the body. Join it to another line or close the loop.",
                         edge_mm=float(gap))  # fmt: skip
        out_axis = normal.sum(0) / np.linalg.norm(normal.sum(0))
        row["min_normal_cos"] = float((normal @ out_axis).min())
        if row["min_normal_cos"] < 0.8:
            flag(issues, "SEAM_WRAPS", key,
                 "One cutting direction cannot follow this line around the body. Split it into two lines.",
                 "REVIEW", cosine=row["min_normal_cos"])  # fmt: skip
        pts = foot[:-1] if closed else foot
        c, _ = fit(pts / mm, 0.0004, closed, maxcv=min(120, len(pts)))
        ob = bezier("Cut " + key, c, closed, mat, scene.collection)
        ob.data.bevel_depth = 0
        ob["role"] = "parting"
        ob["shape_basis"] = scene.get("guide_basis", "measured")
        made.append(ob)
        bpy.context.view_layer.update()
        again = bezier_samples(*coords(ob)[0], closed, 24) * mm
        d = lay(panel, again if closed else again[24:-24])[2]
        row["on_skin_mm"] = float(d.max())
        if d.max() > 1.5:
            flag(issues, "SEAM_RIPPLE", key, "The laid line cuts across a tight corner. Add marks there.", mm=float(d.max()))
        cuts.append(dict(id=key, rail=ob.name, gap_mm=float(spec.get("gap_mm", 4)), out=out_axis.tolist(),
                         pitch_mm=float(spec.get("pitch_mm", 6))))  # fmt: skip
    for i, a in enumerate(made):
        for b in made[i + 1 :]:
            pa, pb = (bezier_samples(*coords(o)[0], coords(o)[1], 16) * mm for o in (a, b))
            d = closest(pa, pb)[0].min()
            if d < float(spec.get("gap_mm", 4)) * 2.5:
                flag(issues, "SEAMS_TOUCH", a.name, f"Too close to {b.name} for two separate gaps.", "REVIEW", mm=float(d))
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
        trial=None,
        ready_for_panel_trial=False,
        brief={k: round(r["lift_mm"]["maximum"], 1) for k, r in rows.items()},
        cut=dict(master=master.name, output=spec.get("output", "Panels"), root=spec.get("root", "Vehicle"),
                 thickness_mm=2.0, bevel_mm=0.6, expected_islands=1 + sum(r["closed"] for r in rows.values()),
                 # The agent confirms the body in both views before changing this word.
                 shape_review="pending", witness_mm=witness, witness_tolerance_mm=float(spec.get("witness_mm", 10)),
                 # Inspect every vertex of the body, not a sample.
                 flow=dict(budget=min(250000, len(panel.p) + 100)),
                 # Other samplings of the same line, judged with the same limits.
                 alternate_pitch_mm=[{c["id"]: round(min(25.0, max(1.0, c["pitch_mm"] * k)), 2) for c in cuts}
                                     for k in (0.92, 1.09, 0.84)],
                 intersection_budget=max(160000, 4 * len(panel.faces)), cuts=cuts, line_approval=spec.get("line_approval")),
    )  # fmt: skip
    if not issues and trial:
        check(trial.suffix == ".blend" and not trial.exists(), "Fresh .blend required")
        rig.assign(made, "guides")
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
