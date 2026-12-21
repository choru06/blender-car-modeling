import sys, bpy, numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"))
from align_edges import run
from quality import write

out = Path(sys.argv[-1])
assert bpy.app.background and not bpy.data.filepath
out.mkdir()


def gen(name, lock=False, curved=False):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    p = []
    faces = []
    cfg = dict(object="Sheet", landmark_order=["door"], boundaries=[], max_subd_drift_mm=0.03)
    for j, count in enumerate((7, 14)):
        start = len(p)
        split = [3, 5][j]
        xs = np.r_[np.linspace(0, 0.4, split + 1), np.linspace(0.4, 1, count - split)[1:]]
        for i, x in enumerate(xs):
            for k in range(3):
                idx = len(p)
                p.append(
                    (
                        x,
                        (k * 0.11 + 0.04) * (1 if j else -1),
                        0.8 + (0.12 * np.sin(x * np.pi) if curved else 0),
                    )
                )
                if i * k:
                    f = (idx - 4, idx - 1, idx, idx - 3)
                    faces.append(f if j else f[::-1])
        cfg["boundaries"].append(
            dict(vertices=list(range(start, len(p), 3)), landmarks=dict(door=start + 3 * split))
        )
    me = bpy.data.meshes.new("sheet cage")
    me.from_pydata(p, [], faces)
    me.update()
    ob = bpy.data.objects.new("Sheet", me)
    bpy.context.collection.objects.link(ob)
    sub = ob.modifiers.new("Smooth", "SUBSURF")
    sub.levels = sub.render_levels = 2
    sub.boundary_smooth = "PRESERVE_CORNERS"
    if lock:
        ob.vertex_groups.new(name="GuideLock").add(list(range(21)), 1, "REPLACE")
    if name == "flat":
        write(out / "match.json", cfg)
        bpy.ops.wm.save_as_mainfile(filepath=str((out / "open.blend").resolve()))
    r = run(cfg, out / (name + ".blend"))
    print(name, r["status"], len(r["operations"]), r["issues"])
    write(out / (name + ".json"), r)
    return r


a = gen("flat")
assert (
    a["status"] == "PASS"
    and len(a["operations"]) == 7
    and list(map(len, a["matched_indices"])) == [14, 14]
)
b = gen("locked", True)
assert b["status"] == "FAIL" and not (out / "locked.blend").exists()
c = gen("curved", False, True)
assert c["status"] == "FAIL" and not (out / "curved.blend").exists()
print("Strip tests pass")
