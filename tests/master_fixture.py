"""Analytic closed quad master for failure injection. No artist files involved."""

from pathlib import Path
import sys, json
import numpy as np
import bpy, bmesh
from mathutils import Vector

dest = Path(sys.argv[sys.argv.index("--") + 1])
dest.mkdir(parents=True, exist_ok=False)
assert bpy.app.background and not bpy.data.filepath
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add(size=2)
o = bpy.context.object
o.name = "Check skin"
o["test_ellipsoid"] = True
bm = bmesh.new()
bm.from_mesh(o.data)
bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=16, use_grid_fill=True)
for v in bm.verts:
    p = np.array(v.co)
    p /= np.linalg.norm(p)
    v.co = Vector(p * [2.185, 0.914, 0.554] + [0.0, 0.0, 0.706])
bm.to_mesh(o.data)
bm.free()
for f in o.data.polygons:
    f.use_smooth = True
m = o.modifiers.new("Catmull-Clark", "SUBSURF")
m.levels = m.render_levels = 2


def save(name, cfg):
    base = dest / name
    base.mkdir()
    (base / "scene.json").write_text(
        json.dumps(dict(shell=[o.name], guides={}, cameras={}, status="NEGATIVE CONTROL"))
    )
    (base / "check.json").write_text(json.dumps(cfg))
    bpy.ops.wm.save_as_mainfile(filepath=str(base / "Body.blend"), compress=True)


cfg = dict(
    master=o.name,
    symmetry_mm=0.1,
    samples=8500,
    car=dict(length=4350, width=1820, height=1258, box_policy="Analytic envelope measured above Z=0"),
    probes=[],
    source="Analytic ellipsoid. Reserved points are separate from the fitting sites.",
)
for j, (x, y) in enumerate(
    [(0, 0), (400, 125), (-570, 0), (-300, 340), (130, 460), (650, 330), (-850, 275), (330, 0)]
):
    z = 706 + 551.5 * np.sqrt(1 - (x / 2175.0) ** 2 - (y / 910.0) ** 2)
    cfg["probes"].append(
        dict(
            id="roof" + str(j),
            target_mm=[x, y, z],
            out=[0, 0, 1],
            role="fit" if j < 5 else "check",
            evidence="fixture",
        )
    )
for j, (x, z) in enumerate([(-120, 710), (300, 650), (-427, 805), (650, 580), (-275, 559), (555, 815)]):
    y = 910 * np.sqrt(1 - (x / 2175.0) ** 2 - ((z - 706) / 551.5) ** 2)
    side = 1 if j % 2 == 0 else -1
    cfg["probes"].append(
        dict(
            id="side" + str(j),
            target_mm=[x, y * side, z],
            out=[0, side, 0],
            role="fit" if j < 4 else "check",
            evidence="fixture",
        )
    )
save("Regular", cfg)
original = np.array([v.co[:] for v in o.data.vertices], dtype="f")
for v in o.data.vertices:
    x, y, z = np.array(v.co) * 1000
    sag = 24.0 * max(0, 1 - (x / 1770.0) ** 2 - (y / 960.0) ** 2 - ((z - 1240.0) / 440.0) ** 2) ** 2.7
    pinch = (
        17.0
        * max(0, 1 - (x / 1390.0) ** 2 - ((abs(y) - 895) / 480.0) ** 2 - ((z - 690.0) / 540.0) ** 2)
        ** 2.8
    )
    v.co.y -= float(np.sign(y) * pinch * 0.001)
    v.co.z -= float(sag * 0.001)
o.data.update()
save(
    "Damaged",
    dict(
        cfg,
        max_move_mm=32,
        fields=[
            dict(id="Roof", center_mm=[0, 0, 1250], radius_mm=[1800, 1000, 450], direction=[0, 0, 1]),
            dict(id="Sides", center_mm=[-10, 910, 700], radius_mm=[1400, 480, 560], direction=[0, 1, 0]),
        ],
    ),
)
for v in o.data.vertices:
    x, y, z = np.array(v.co) * 1000
    dimple = (
        26.0
        * max(
            0,
            1 - ((x - 650) / 420.0) ** 2 - ((abs(y) - 330.0) / 305.0) ** 2 - ((z - 1150.0) / 300.0) ** 2,
        )
        ** 2
    )
    v.co.z -= float(dimple * 0.001)
o.data.update()
save("Dimple", json.loads((dest / "Damaged/check.json").read_text()))
o.data.vertices.foreach_set("co", original.reshape(-1))
o.data.update()
bm = bmesh.new()
bm.from_mesh(o.data)
bmesh.ops.create_cube(bm, size=0.08)
bm.to_mesh(o.data)
bm.free()
save("Detached", cfg)
