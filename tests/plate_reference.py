"""A known independent open part with depth, crown, and shallow lower edge detail."""

import sys, math
from pathlib import Path
import bpy

root = Path(sys.argv[-1])
root.mkdir()
assert bpy.app.background and not bpy.data.filepath
bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
va, fa = [], []
nx, ny = 28, 130
# Shape never provided to the recovery step. Reference scoring can see only the frozen GLB.
for i in range(nx + 1):
    u = i / nx
    for j in range(ny + 1):
        y = (j / ny * 2 - 1) * 0.748
        t = y / 0.748
        x = -1.205 + 0.293 * t**2 + 0.861 * u - 0.186 * u * t**2
        z = (
            0.808
            + 0.029 * t**2
            + 0.404 * u
            - 0.109 * u * t**2
            + 0.017 * math.sin(math.pi * u) * math.cos(2.3 * t)
            + 0.007 * math.cos(t * 3.4 * math.pi) * (1 - u)
        )
        va.append((x, y, z))
        k = i * (ny + 1) + j
        if i and j:
            fa.append((k - ny - 2, k - 1, k, k - ny - 1))
m = bpy.data.meshes.new("Glass")
m.from_pydata(va, [], fa)
m.update()
for p in m.polygons:
    p.use_smooth = True
ob = bpy.data.objects.new("Glass", m)
s.collection.objects.link(ob)
bpy.ops.export_scene.gltf(
    filepath=str((root / "Reference.glb").resolve()), export_format="GLB", export_materials="NONE"
)
assert (root / "Reference.glb").is_file()
