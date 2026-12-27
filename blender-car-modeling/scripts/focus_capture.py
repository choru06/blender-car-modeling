"""Read-only Blender snapshot for focus. Can also run inside an artist's build script."""

from fnmatch import fnmatchcase
from pathlib import Path
import json
import sys
import numpy as np


def values(coll, key, width, dtype):
    data = np.empty(len(coll) * width, dtype)
    coll.foreach_get(key, data)
    return data.reshape(-1, width) if width > 1 else data


def snapshot(me, matrix, mm, base=False):
    me.calc_loop_triangles()
    P = values(me.vertices, "co", 3, np.float32)
    P = ((P @ matrix[:3, :3].T + matrix[:3, 3]) * mm).astype(np.float32)
    tri = values(me.loop_triangles, "vertices", 3, np.int32)
    if base:
        starts = values(me.polygons, "loop_start", 1, np.int32)
        counts = values(me.polygons, "loop_total", 1, np.int32)
        loop = values(me.loops, "vertex_index", 1, np.int32)
        ids = np.flatnonzero(counts == 4)
        quads = loop[starts[ids, None] + np.arange(4)]
        sharp = values(me.edges, "use_edge_sharp", 1, bool)
        if "crease_edge" in me.attributes:
            sharp |= values(me.attributes["crease_edge"].data, "value", 1, np.float32) > 0
        return dict(
            base=P,
            base_tri=tri,
            quads=quads,
            quad_ids=ids,
            sharp=values(me.edges, "vertices", 2, np.int32)[sharp],
            face=values(me.loop_triangles, "polygon_index", 1, np.int32),
        )
    # Keep corner normals. A shared vertex can have two different shading normals.
    idx = values(me.loop_triangles, "loops", 3, np.int32)
    N = values(me.corner_normals, "vector", 3, np.float32) @ np.linalg.inv(matrix[:3, :3])
    N /= np.maximum(np.linalg.norm(N, axis=1)[:, None], 1e-12)
    return dict(points=P, tri=tri, normal=N.astype(np.float32)[idx])


def capture(spec, dst):
    """Collect original editable meshes and viewport-evaluated triangles. No selection changes."""
    import bpy

    dst = Path(dst)
    dst.mkdir(exist_ok=True, parents=True)
    mm = bpy.context.scene.unit_settings.scale_length * 1000
    dg = bpy.context.evaluated_depsgraph_get()
    names, skip = spec.get("objects", ["*"]), spec.get("exclude", [])
    if not isinstance(names, list) or not isinstance(skip, list):
        raise ValueError("objects and exclude take lists of Blender name patterns")
    manifest, chunks = [], {}
    objects = sorted(bpy.context.view_layer.objects, key=lambda x: x.name)
    for obj in objects:
        if obj.type not in ("MESH", "CURVE", "SURFACE", "FONT") or obj.hide_render:
            continue
        if not any(fnmatchcase(obj.name, n) for n in names) or any(fnmatchcase(obj.name, n) for n in skip):
            continue
        ev = obj.evaluated_get(dg)
        me = ev.to_mesh()
        try:
            if me is None or not len(me.polygons):
                continue
            data = snapshot(me, np.array(ev.matrix_world), mm)
            row = dict(
                name=obj.name,
                triangles=len(data["tri"]),
                type=obj.type,
                modifiers=[m.type for m in obj.modifiers if m.show_viewport],
            )
            if obj.type == "MESH" and obj.data.polygons:
                data.update(snapshot(obj.data, np.array(obj.matrix_world), mm, base=True))
                row.update(
                    faces=len(obj.data.polygons), quads=len(data["quads"]), vertices=len(obj.data.vertices)
                )
                # Show the construction cage on the camera-facing side as well. Keep
                # the source topology and its indices unchanged for diagnostics.
                reflections = []
                for mod in obj.modifiers:
                    if mod.type != "MIRROR" or not mod.show_viewport:
                        continue
                    if any(mod.use_bisect_axis):
                        row["bisect_preview"] = "source only"
                        continue
                    frame = np.array((mod.mirror_object or obj).matrix_world, float)
                    frame[:3, 3] *= mm
                    for axis, use in enumerate(mod.use_axis):
                        if use:
                            flip = np.eye(4)
                            flip[axis, axis] = -1
                            reflect = frame @ flip @ np.linalg.inv(frame)
                            reflections += [reflect] + [reflect @ r for r in reflections]
                    break
                if reflections:
                    data["reflections"] = np.array(reflections)
            chunks.update({str(len(manifest)) + "_" + k: value for k, value in data.items()})
            manifest.append(row)
        finally:
            ev.to_mesh_clear()
    if not manifest:
        raise ValueError("No render-enabled geometry matched these patterns in the active view layer")
    with (dst / "focus.npz").open("xb") as f:
        np.savez(f, objects=json.dumps(manifest, ensure_ascii=False), **chunks)
    return manifest


if __name__ == "__main__":
    spec, dst = sys.argv[sys.argv.index("--") + 1 :][:2]
    capture(json.loads(Path(spec).read_text(encoding="utf-8-sig")), dst)
