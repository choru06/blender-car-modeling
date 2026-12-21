import bpy, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"))
from quality import write
from interior_check import assess

out = Path(sys.argv[-1])
assert bpy.app.background and not bpy.data.filepath
out.mkdir()
bpy.ops.wm.read_factory_settings(use_empty=True)


def box(name, p, size):
    bpy.ops.mesh.primitive_cube_add(size=1, location=p)
    ob = bpy.context.object
    ob.name = name
    ob.scale = size
    return ob


roof = box("Roof", (0, 0, 1.4), (1.7, 1.55, 0.02))
pad = box("Knee pad", (-0.55, -0.35, 0.56), (0.08, 0.44, 0.22))
post = box("Column", (-0.37, -0.35, 0.814), (0.05, 0.12, 0.12))
bpy.ops.object.empty_add(location=(0.125, -0.35, 1.212))
bpy.context.object.name = "Head center"
cfg = dict(
    occupants=[
        dict(
            id="mock",
            basis="approved_fixture",
            state="mid test setting",
            points={
                "head": "Head center",
                "eye": [80, -350, 1150],
                "display": [-670, -350, 980],
                "shoulder": [92, -350, 995],
                "grip": [-340, -535, 954],
                "outer": [40, -550, 695],
                "hip": [60, -350, 480],
                "ankle": [-644, -350, 150],
                "up": [0, -350, 880],
                "armrest": [-40, -540, 655],
            },
            limbs=[
                dict(id="elbow", root="shoulder", target="grip", pole="outer", length_mm=[315, 325]),
                dict(id="knee", root="hip", target="ankle", pole="up", length_mm=[441, 433]),
            ],
            clearance=[
                dict(point="head", radius_mm=104, against=["Roof"], minimum_mm=20),
                dict(point="knee", radius_mm=63, against=["Knee pad"], minimum_mm=10),
            ],
            offsets=[dict(id="rest", a="armrest", b="elbow", axis=[0, 0, 1], range_mm=[-12, 190])],
            sight=[dict(eye="eye", target="display", obstacles=["Column"])],
        )
    ]
)
write(out / "occupant.json", cfg)
bpy.context.view_layer.update()
bpy.ops.wm.save_as_mainfile(filepath=str((out / "cabin.blend").resolve()))
valid = assess(cfg)
print(valid)
assert valid["status"] == "PASS"
write(out / "clear.json", valid)
roof.location.z = 1.307
post.location.z = 1.044
cfg["occupants"][0]["points"]["grip"][0] = -890
cfg["occupants"][0]["points"]["armrest"][2] = 1060
bpy.context.view_layer.update()
fail = assess(cfg, True)
write(out / "conflicting.json", fail)
print([q["code"] for q in fail["issues"]])
assert {"REACH_DISTANCE", "PROXY_CLEARANCE", "OCCUPANT_OFFSET", "SIGHT_OBSTRUCTED"} <= {
    q["code"] for q in fail["issues"]
}
bpy.ops.wm.save_as_mainfile(filepath=str((out / "conflicting.blend").resolve()))
