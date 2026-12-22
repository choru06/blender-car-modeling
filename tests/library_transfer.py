"""Import the asset by name in a clean, unrelated source scene and exercise the live graph."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"))
from quality import read, write
from late_cut import run
from panel_library import NAMES
import bpy, numpy as np
from mathutils import Matrix

root = Path(sys.argv[-1])
root.mkdir()
assert bpy.app.background and bpy.data.filepath
src = Path(bpy.data.filepath)
spec = read(src.parent / "spec.json")
with bpy.data.libraries.load(str(Path(sys.argv[-2]).resolve()), link=False) as (
    old,
    new,
):
    assert sorted(old.node_groups) == sorted(NAMES)
    new.node_groups = [NAMES[-1]]
assert sorted(bpy.data.node_groups.keys()) == sorted(NAMES)
out = run(spec, root / "LibraryDemo.blend")
assert out["status"] == "PASS", out["issues"][:2]
bpy.ops.wm.open_mainfile(filepath=str((root / "LibraryDemo.blend").resolve()))
s = bpy.context.scene


def geometry():
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    p = s.objects["Panels"].evaluated_get(dg)
    return np.array([v.co[:] for v in p.data.vertices])


def compare(p, q):
    from mathutils.kdtree import KDTree

    tree = KDTree(len(p))
    for i, x in enumerate(p):
        tree.insert(x, i)
    tree.balance()
    return max(tree.find(x)[2] for x in q) * 1000


assert len(s.objects) == 6 and not any(o.name.endswith(".001") for o in s.objects)
assert len(s.objects["Vehicle"].children) == 5
g = geometry()
root_ob = s.objects["Vehicle"]
root_ob.location = (0.6, -0.4, 0.9)
root_ob.rotation_euler.z = 0.6
h = geometry()
print("root move drift mm", compare(g, h))
assert compare(g, h) < 0.10
root_ob.matrix_world = Matrix.Identity(4)
bpy.context.view_layer.update()
r = run(spec, recheck=True)
assert r["status"] == "PASS", r["issues"]
assert r["shading_deg"]["rim"]["maximum"] < 0.1 and r["shading_deg"]["lip"]["maximum"] < 0.1
assert r["shading_deg"]["tangent"]["n"] > 200 and r["shading_deg"]["tangent"]["maximum"] < 0.1
# Reproduce the specific regression where only the outer loop was corrected.
restore = bpy.data.node_groups["Vehicle | Restore skin normals"]
switch = next(n for n in restore.nodes if n.label == "Preserve wall shading").inputs["Switch"]
contact = switch.links[0].from_socket
skin_only = next(n for n in restore.nodes if n.label == "Within 4 degrees")
restore.links.new(skin_only.outputs[0], switch)
bpy.context.view_layer.update()
partial = run(spec, recheck=True)
assert partial["status"] == "FAIL"
assert partial["shading_deg"]["lip"]["maximum"] < 0.1
assert partial["shading_deg"]["tangent"]["maximum"] > 3
assert any(
    e["code"] == "CORNER_NORMAL_DRIFT" and e["where"].endswith("/tangent") for e in partial["issues"]
)
restore.links.new(contact, switch)
bpy.context.view_layer.update()
cut = bpy.data.node_groups["Vehicle | Slice sheet"]
output = next(n for n in cut.nodes if n.type == "GROUP_OUTPUT")
socket = output.inputs["Panels"]
original = socket.links[0].from_socket
bypass = next(n for n in cut.nodes if n.bl_idname == "GeometryNodeMergeByDistance")
cut.links.new(bypass.outputs[0], socket)
# The finished panel gets its shading from the master once more. Leave that out as well.
final = s.objects["Panels"].modifiers["06 | Restore skin normals"]
final.show_viewport = False
bpy.context.view_layer.update()
bad = run(spec, recheck=True)
assert "CORNER_NORMAL_DRIFT" in {q["code"] for q in bad["issues"]}
# Far beyond the 1 degree limit.
assert bad["shading_deg"]["lip"]["maximum"] > 5
write(
    root / "normals.json",
    dict(
        before=bad["shading_deg"],
        partial=partial["shading_deg"],
        after=r["shading_deg"],
    ),
)
cut.links.new(original, socket)
final.show_viewport = True
bpy.context.view_layer.update()
assert run(spec, recheck=True)["status"] == "PASS"
s.objects["Rail"].location.y += 0.016
relocated = geometry()
print("guide response mm", compare(g, relocated))
assert compare(g, relocated) > 1.0
s.objects["Rail"].location.y -= 0.016
s.objects["Shallow Crown"].data.vertices[17].co.z += 0.001
s.objects["Shallow Crown"].data.update()
edited = geometry()
print("master response mm", compare(g, edited))
assert compare(g, edited) > 0.2
try:
    run(spec, root / "duplicate.blend")
except ValueError as e:
    print("prevented duplicates:", e)
assert len(s.objects) == 6 and not (root / "duplicate.blend").exists()
write(
    root / "summary.json",
    dict(
        status="PASS",
        object_count=len(s.objects),
        groups=list(bpy.data.node_groups.keys()),
        transform_delta_mm=compare(g, h),
        rail_response_mm=compare(g, relocated),
        master_response_mm=compare(g, edited),
    ),
)
print("library transfer passes")
