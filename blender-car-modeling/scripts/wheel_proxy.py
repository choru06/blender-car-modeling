"""Build size references in a separate file, no wheel tracing."""

import bpy, math, sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hierarchy import Vehicle


def build(spec):
    rig = Vehicle(spec.get("root", "Vehicle"))
    col = rig.bucket("wheels")
    for i, name in enumerate(("front", "rear")):
        a = spec[name]
        width, ratio, diam = a["tyre"]
        bead = diam * 0.0127
        radius = bead + width * ratio / 100000
        x = (spec["front_overhang"] + i * spec["wheelbase"] - spec["length"] / 2) / 1000
        y = a["track"] / 2000
        half = width / 2000
        profile = [
            (bead, -half * 0.87),
            (bead, half * 0.87),
            (bead + 0.025, half),
            (radius - 0.016, half),
            (radius, half * 0.81),
            (radius, -half * 0.81),
            (radius - 0.016, -half),
            (bead + 0.025, -half),
        ]
        for side in [-1, 1]:
            prefix = ("Front" if i == 0 else "Rear") + (".Yp" if side == 1 else ".Yn")
            root = bpy.data.objects.new("Hub " + prefix, None)
            col.objects.link(root)
            root.empty_display_type = "PLAIN_AXES"
            root.empty_display_size = 0.08
            root.parent = rig.root
            root.location = (x, y * side, radius)
            for label, ring in [
                ("tyre", profile),
                (
                    "bead seat",
                    [
                        (bead * 0.9, -half * 0.84),
                        (bead * 0.9, half * 0.84),
                        (bead, half * 0.84),
                        (bead, -half * 0.84),
                    ],
                ),
            ]:
                n = len(ring)
                vs = [
                    (r * math.cos(j * math.pi / 48), z, r * math.sin(j * math.pi / 48))
                    for j in range(96)
                    for r, z in ring
                ]
                faces = [
                    (
                        (j + 1) % 96 * n + k,
                        (j + 1) % 96 * n + (k + 1) % n,
                        j * n + (k + 1) % n,
                        j * n + k,
                    )
                    for j in range(96)
                    for k in range(n)
                ]
                title = label.capitalize() + " " + prefix
                me = bpy.data.meshes.new(title)
                me.from_pydata(vs, [], faces)
                me.update()
                ob = bpy.data.objects.new(title, me)
                col.objects.link(ob)
                ob.parent = root
                ob["diameter_mm"] = 2000 * (radius if label == "tyre" else bead)
                ob.color = (0.054, 0.06, 0.067, 1) if label == "tyre" else (0.43, 0.54, 0.61, 1)
    return col


if __name__ == "__main__":
    src, out = map(Path, sys.argv[sys.argv.index("--") + 1 :])
    if not bpy.app.background or bpy.data.filepath or out.exists() or out.suffix != ".blend":
        raise ValueError("Fresh process and output required")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    build(json.loads(src.read_text()))
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            area.spaces.active.shading.color_type = "OBJECT"
    bpy.ops.wm.save_as_mainfile(filepath=str(out.resolve()))
