"""Find construction vertices in world units without relying on active UI selection."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
import numpy as np

from quality import check, read, write, array
from mesh_tracking import positions


def inspect(spec):
    s = bpy.context.scene
    mm = s.unit_settings.scale_length * 1000
    if "object" not in spec:
        return dict(
            status="INFO",
            mm_per_blender_unit=mm,
            objects=[
                dict(
                    name=o.name,
                    type=o.type,
                    vertices=len(o.data.vertices) if o.type == "MESH" else None,
                    stack=[m.type for m in o.modifiers if m.show_viewport],
                    role=o.get("role", ""),
                )
                for o in s.objects
                if o.type in ("MESH", "CURVE", "EMPTY")
            ],
        )
    ob = s.objects[spec["object"]]
    check(ob.type == "MESH" and ob.mode == "OBJECT", "Expected Object Mode control mesh")
    me = ob.data
    points = positions(me, np.array(ob.matrix_world), mm)
    if "near_mm" in spec:
        dist = np.linalg.norm(points - array(spec["near_mm"], (3,), "near_mm"), axis=1)
        ids = np.argsort(dist)[: int(spec.get("limit", 12))]
    else:
        ids = np.array(spec.get("vertices", [v.index for v in me.vertices if v.select]), dtype=int)
    check(
        len(ids) > 0 and len(ids) <= 500 and min(ids) >= 0 and max(ids) < len(points),
        "Provide near_mm or 1..500 indexed points",
    )
    counts = {}
    for f in me.polygons:
        for key in f.edge_keys:
            counts[key] = counts.get(key, 0) + 1
    ns = {int(i): [] for i in ids}
    for e in me.edges:
        a, b = e.vertices
        if a not in ns and b not in ns:
            continue
        info = dict(edge=e.index, seam=e.use_seam, faces=counts.get(e.key, 0))
        for name in ("sharp_edge", "crease_edge", "bevel_weight_edge"):
            at = me.attributes.get(name)
            if at:
                info[name] = at.data[e.index].value
        for i, j in [(a, b), (b, a)]:
            if i in ns:
                ns[i].append(dict(info, to=j))
    rows = []
    for i in ns:
        v = me.vertices[i]
        rows.append(
            dict(
                vertex=i,
                world_mm=points[i],
                adjacent=ns[i],
                groups=[ob.vertex_groups[g.group].name for g in v.groups if g.weight > 0],
            )
        )
    return dict(
        status="INFO",
        object=ob.name,
        world_mm_per_unit=mm,
        controls=rows,
        live_modifiers=[m.type for m in ob.modifiers if m.show_viewport],
    )


if __name__ == "__main__":
    src, out = map(Path, sys.argv[sys.argv.index("--") + 1 :])
    check(
        bpy.app.background and bpy.data.filepath and out.suffix == ".json" and not out.exists(),
        "Fresh output required",
    )
    write(out, inspect(read(src)))
