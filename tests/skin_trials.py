"""A smooth source, a misleading split normal and a dent with shading held fixed."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import bpy
import numpy as np
from quality import write
from panel_audit import inspect, markers

assert bpy.app.background and bpy.data.filepath
out = Path(sys.argv[-1])
out.mkdir()
s = bpy.context.scene
dg = bpy.context.evaluated_depsgraph_get()
name = "Shallow Crown"
ob = s.objects[name]
mesh = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), depsgraph=dg)
obj = bpy.data.objects.new("Skin test", mesh)
s.collection.objects.link(obj)
ob.hide_set(True)
ob.hide_render = True
spec = dict(flow_checks=[dict(master=obj.name)])
clean = inspect(spec)
assert clean["status"] == "PASS", clean["issues"]
write(out / "clean.json", clean)
normals = np.array([n.vector[:] for n in mesh.corner_normals])
points = np.array([v.co[:] for v in mesh.vertices])
probes = []
for key, point in [("rim", [0.5, 0]), ("next", [0.5, 0.025]), ("field", [0.5, 0.2])]:
    id = int(np.argmin(np.linalg.norm(points[:, :2] - np.array(point), axis=1)))
    indices = [loop.index for loop in mesh.loops if loop.vertex_index == id]
    assert indices
    modified = normals.copy()
    modified[indices[0]] = [0.15, 0.0, 0.988686]
    mesh.normals_split_custom_set(modified.tolist())
    mesh.update()
    test = inspect(spec)
    write(out / (key + "-normal.json"), test)
    assert any(
        f["code"] == "MASTER_PINCH"
        and f["metric"] == "normal_deg"
        and f["vertex"] == id
        and f["where"].endswith("/" + key)
        for f in test["issues"]
    ), (id, test["issues"])
    z = mesh.vertices[id].co.z
    mesh.vertices[id].co.z -= 0.00055
    mesh.update()
    mesh.normals_split_custom_set(normals.tolist())
    mesh.update()
    dent = inspect(spec)
    write(out / (key + "-dent.json"), dent)
    assert any(
        f["code"] == "MASTER_PINCH"
        and f["metric"] == "height_mm"
        and f["vertex"] == id
        and f["where"].endswith("/" + key)
        for f in dent["issues"]
    ), (id, dent["issues"])
    metrics = dent["flow"][obj.name]["zones"][key]
    probes.append(
        dict(
            zone=key,
            vertex=id,
            dent_mm=metrics["height_mm"]["lower"]["maximum"],
            normal_deg=test["flow"][obj.name]["zones"][key]["normal_deg"]["lower"]["maximum"],
        )
    )
    if key == "rim":
        markers(dent, out / "Inspection.blend")
    mesh.vertices[id].co.z = z
    mesh.update()
    mesh.normals_split_custom_set(normals.tolist())
    mesh.update()
    assert inspect(spec)["status"] == "PASS"
spec["flow_checks"][0]["budget"] = 20
limited = inspect(spec)
assert limited["status"] == "REVIEW" and "FLOW_COVERAGE" in {f["code"] for f in limited["issues"]}
write(out / "defects.json", probes)
print("Validated source-only errors", probes)
