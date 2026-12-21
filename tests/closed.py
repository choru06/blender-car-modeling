from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"))
from quality import read, write
import bpy, numpy as np
from late_cut import run

out = Path(sys.argv[-1])
out.mkdir()
s = bpy.context.scene
assert bpy.app.background and bpy.data.filepath
spec = read(Path(bpy.data.filepath).parent / "cut.json")
o = s.objects["Rail"]
p = o.data.splines[0]
p.use_cyclic_u = True
for i, b in enumerate(p.bezier_points):
    t = i * np.pi / 2
    b.co = (0.5 + 0.231 * np.cos(t), 0.2 + 0.105 * np.sin(t), 0.712)
    b.handle_left_type = b.handle_right_type = "FREE"
    d = np.array([-0.231 * np.sin(t), 0.105 * np.cos(t), 0]) * 0.55228475
    b.handle_left = np.array(b.co) - d
    b.handle_right = np.array(b.co) + d
spec["bevel_mm"] = 0.28
spec["cleanup_mm"] = 0.45
spec["cuts"][0].update(id="access", pitch_mm=4)
bpy.context.view_layer.update()
write(out / "spec.json", spec)
bpy.ops.wm.save_as_mainfile(filepath=str((out / "shell.blend").resolve()))
r = run(spec, out / "cut.blend")
write(out / "report.json", r)
print("CYCLIC", r["status"], r["issues"][:3], r["cuts"]["access"]["lip_extent_mm"])
assert r["status"] == "PASS"
