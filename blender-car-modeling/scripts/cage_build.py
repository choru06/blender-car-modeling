"""Save the planned cage in Blender and measure what subdivision makes of it."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
import numpy as np
from quality import check, flag, read, result, write
from shell_build import judge, make, radius_of, surface

# While every line is still sharp, a missing radius is the point of the exercise, not a defect.
LATER = {"HARD_EDGE"}


def dress_up(ob, note, stage):
    """Every line can be picked by name in Vertex Groups, and its edges are marked sharp for the eye."""
    for name, pairs in note["groups"].items():
        ob.vertex_groups.new(name="Line " + name).add(sorted({v for e in pairs for v in e}), 1.0, "REPLACE")
    if stage == "lines":
        at = ob.data.attributes.get("crease_edge")
        if at:
            hard = ob.data.attributes.new("sharp_edge", "BOOLEAN", "EDGE")
            for k, item in enumerate(at.data):
                hard.data[k].value = item.value > 0.5


def run(spec, plan, folder, out, work, trial):
    scene = bpy.context.scene
    mm = scene.unit_settings.scale_length * 1000
    name = spec["object"]
    check(name not in scene.objects, "Choose another body name")
    level = spec.get("level", 2)
    check(level in (1, 2, 3), "Use level 1..3")
    with np.load(folder / "samples.npz") as f:
        samples = {k: f[k] for k in f.files}
    stage = plan["stage"]

    def drift(ob, mm, kind):
        from mathutils.bvhtree import BVHTree
        from shell_build import reach

        p, tri = surface(ob, mm)
        tree = BVHTree.FromPolygons(p.tolist(), tri.tolist(), all_triangles=True)
        found = {}
        for key, pts in samples.items():
            if key.startswith(kind):
                found.setdefault(key.split("/", 2)[2], []).append(reach(tree, pts))
        return {k: dict(median_mm=float(np.median(np.concatenate(v))), max_mm=float(np.concatenate(v).max()))
                for k, v in found.items()}  # fmt: skip

    def attempt(file, note):
        with np.load(folder / file) as f:
            data = {k: f[k] for k in f.files}
        ob = make(name, data, level, mm, radius_of(spec))
        if stage == "lines":
            for m in [m for m in ob.modifiers if m.type == "BEVEL"]:
                ob.modifiers.remove(m)
            for key in ("fold_reach_mm", "fold_turn_deg", "fold_radius_mm"):
                if key in ob:
                    del ob[key]
        rec = judge(ob, data, note, samples, spec, mm)
        # Sections and centre profiles are the agent's own helpers. They get their own, stated limit.
        far = drift(ob, mm, "section/")
        rec["section_mm"] = {k: v["max_mm"] for k, v in far.items()}
        worst = max(rec["section_mm"].items(), key=lambda e: e[1], default=None)
        if worst and worst[1] > float(spec.get("section_mm", 10)):
            flag(rec["issues"], "SECTION_DRIFT", worst[0], "The skin leaves this helper section. Lower sag_mm or correct it.", mm=worst[1])
        waiting = [i for i in rec["issues"] if stage == "lines" and i["code"] in LATER]
        return ob, rec, waiting, [i for i in rec["issues"] if i not in waiting]

    tried, chosen = [], None
    for k, (file, note) in enumerate(zip(plan["files"], plan["notes"])):
        ob, rec, waiting, issues = attempt(file, note)
        tried.append(dict(sag_mm=note["sag_mm"], half_quads=note["how"]["half_quads"],
                          codes=sorted({i["code"] for i in issues}), guide_mm=max(rec["guide_mm"].values(), default=0)))  # fmt: skip
        if not issues:
            chosen = k
            break
        if k + 1 < len(plan["files"]):
            old = ob.data
            bpy.data.objects.remove(ob, do_unlink=True)
            bpy.data.meshes.remove(old)
    if chosen is None:
        # None passed. Show the one that follows its lines best instead of the densest one.
        best = min(range(len(tried)), key=lambda i: (len(tried[i]["codes"]), tried[i]["guide_mm"]))
        if best != len(tried) - 1:
            old = ob.data
            bpy.data.objects.remove(ob, do_unlink=True)
            bpy.data.meshes.remove(old)
            ob, rec, waiting, issues = attempt(plan["files"][best], plan["notes"][best])
        chosen = best
    note = plan["notes"][chosen]
    dress_up(ob, note, stage)
    assumptions = note["layout"] + rec["assumptions"]
    if stage == "lines":
        flag(assumptions, "LINES_STILL_SHARP", name,
             "Every line is a temporary sharp edge. Check the flow, then build stage surface with the real folds.",
             "REVIEW")  # fmt: skip
    estimated = scene.get("guide_basis") == "estimated"
    status = "FAIL" if issues else "REVIEW" if stage == "lines" else "ESTIMATE" if estimated else result(assumptions)
    p, tri = surface(ob, mm)
    np.savez(folder / "skin.npz", points=p, tri=tri)
    ob["shape_basis"] = "estimated" if estimated else "measured"
    ob["cage_stage"] = stage
    from hierarchy import Vehicle

    rig = Vehicle(spec.get("root", "Vehicle"))
    rig.assign([ob], "master")
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    # A failed cage is saved too. Nobody can correct a shape that was never shown.
    ob["cage_status"] = status
    bpy.ops.wm.save_as_mainfile(filepath=str(work.resolve()), copy=True)
    passed = status in ("PASS", "ESTIMATE")
    if passed and trial:
        check(trial.suffix == ".blend" and not trial.exists(), "Fresh .blend required")
        bpy.ops.wm.save_as_mainfile(filepath=str(trial.resolve()), copy=True)
    lines = drift(ob, mm, "guide/")
    mid = np.array([v["median_mm"] for v in lines.values()])
    write(out, dict(
        status=status, scope="One uncut polygon cage. Panel cuts, details and wheels are separate steps.",
        stage=stage, chosen=chosen, tried=tried, basis=ob["shape_basis"], how_made=note["how"], issues=issues + waiting,
        assumptions=assumptions, lines=lines, rows=note["rows"], measured=rec, work=work.name,
        trial=trial.name if passed and trial else None, ready_for_panel_trial=False,
        brief=dict(note["how"], tried=len(tried), line_median_mm=round(float(np.median(mid)), 2), lines_within_5_mm=int((mid < 5).sum()),
                   base_p95_mm=round(rec["base_mm"]["p95"], 2), picture="cage.jpg"),
    ))  # fmt: skip
    print("Cage", status, note["how"]["half_quads"], "quads per half")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("spec", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("plan", type=Path)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--trial", type=Path)
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    check(bpy.app.background and bpy.data.filepath, "Open the approved guide file in the background")
    from vehicle_approval import native_guard

    if not native_guard(a.spec, a.report, "cage"):
        sys.exit(0)
    plan = read(a.plan)
    check(plan["spec"] == read(a.spec), "The plan belongs to another request")
    run(read(a.spec), plan, a.plan.parent, a.report, a.work, a.trial)
