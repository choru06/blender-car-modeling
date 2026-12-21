"""Capture evaluated world-space depth & face normals for orthographic drawings."""

import sys, bpy, numpy as np, argparse
from mathutils.bvhtree import BVHTree
from pathlib import Path


def capture(out, axis, ppm, frame, auto_center, include, exclude=None, tilt=None, yaw=None, bank=None):
    dg = bpy.context.evaluated_depsgraph_get()
    verts = []
    faces = []
    names = []
    omit = set(exclude or [])
    requested = set(include or [])
    if not requested.isdisjoint(omit):
        raise ValueError("Objects cannot be both included and excluded")
    unknown = (requested | omit) - set(bpy.context.scene.objects.keys())
    if unknown:
        raise ValueError("Unknown object names " + repr(sorted(unknown)))
    for o in bpy.context.scene.objects:
        if (
            o.type not in ("MESH", "CURVE")
            or o.hide_render
            or o.name in omit
            or (requested and o.name not in requested)
        ):
            continue
        ev = o.evaluated_get(dg)
        m = ev.to_mesh()
        m.calc_loop_triangles()
        p = np.empty(len(m.vertices) * 3, np.float32)
        m.vertices.foreach_get("co", p)
        f = np.empty(len(m.loop_triangles) * 3, np.int32)
        m.loop_triangles.foreach_get("vertices", f)
        a = np.array(ev.matrix_world)
        p = (p.reshape(-1, 3) @ a[:3, :3].T + a[:3, 3]) * bpy.context.scene.unit_settings.scale_length
        if axis == "y":
            p = p[:, [1, 0, 2]] * [-1, 1, 1]
        if axis == "-y":
            p = p[:, [1, 0, 2]] * [1, -1, 1]
        if axis == "x":
            p = p * [-1, -1, 1]
        if len(p) and len(f):
            names.append(o.name)
            faces.extend((f.reshape(-1, 3) + len(verts)).tolist())
            verts.extend(p.tolist())
        ev.to_mesh_clear()
    if requested - set(names):
        raise ValueError("No visible faces for " + repr(sorted(requested - set(names))))
    if not faces:
        raise ValueError("No exterior faces selected")
    p = np.array(verts)
    lo = p.min(0)
    hi = p.max(0)
    print("DIMS", lo, hi, hi - lo, flush=True)
    origin = np.array([*(0.5 * (hi + lo))[:2], lo[2]]) if auto_center else np.zeros(3)
    p -= origin
    L, B, Z = frame
    if not (10 <= ppm <= 1600 and min(frame) > 0 and max(frame) * ppm <= 8192):
        raise ValueError("Check frame dimensions and pixels per meter")
    if (
        max(abs(p[:, 0])) >= L / 2
        or max(abs(p[:, 1])) >= B / 2
        or p[:, 2].min() <= -0.10
        or p[:, 2].max() >= Z - 0.10
    ):
        raise ValueError(
            "Clipped frame. Isolate the vehicle, check physical units and choose --frame length width height in meters."
        )
    tree = BVHTree.FromPolygons(p.tolist(), faces, all_triangles=True)
    maps = {}
    projections = {}
    for name, u, v, w, sz in [
        ("side", 0, 2, 1, (L, Z)),
        ("top", 0, 1, 2, (L, B)),
        ("front", 1, 2, 0, (B, Z)),
        ("rear", 1, 2, 0, (B, Z)),
        ("opposite", 0, 2, 1, (L, Z)),
    ]:
        W, H = [round(x * ppm) for x in sz]
        P = np.zeros((3, 4))
        P[0, u] = ppm
        P[0, 3] = W / 2
        P[1, v] = -ppm
        P[1, 3] = H / 2 if v == 1 else H - ppm * 0.1
        P[2, 3] = 1.0
        projections[name] = P.tolist()
        img = np.full((H, W, 4), np.nan, np.float32)
        pt = [0.0, 0.0, 0.0]
        d = [0.0, 0.0, 0.0]
        d[w] = 1 if name in ("side", "front") else -1
        pt[w] = -max(frame) * d[w]
        for j in range(H):
            pt[v] = ((H / 2 if v == 1 else H - ppm * 0.1) - j) / ppm
            for i in range(W):
                pt[u] = (i - W / 2) / ppm
                hit, n, _, _ = tree.ray_cast(pt, d, 2 * max(frame))
                if hit is not None:
                    img[j, i] = (hit[w], n[u], n[v], n[w])
        maps[name] = img
    for family, angle, keys in [
        ("tilt", tilt, ("tilt_fore", "tilt_aft")),
        ("yaw", yaw, ("yaw_p", "yaw_n")),
        ("bank", bank, ("bank_p", "bank_n")),
    ]:
        if angle is None:
            continue
        # Rotate around the physical station axis. A rolled edge can fall
        # behind a crest in a principal view even on an isolated component.
        if not 5 <= angle <= 85:
            raise ValueError("Use a rotation between 5 and 85 degrees")
        a = np.radians(angle)
        c, s = np.cos(a), np.sin(a)
        extent = 2 * max(frame)
        for key, sign in zip(keys, (1, -1)):
            if family == "tilt":
                R = np.array([[0, 1, 0], [sign * s, 0, c], [sign * c, 0, -s]])
            elif family == "yaw":
                R = np.array([[c, sign * s, 0], [0, 0, 1], [-sign * s, c, 0]])
            else:
                R = np.array([[1, 0, 0], [0, sign * s, c], [0, sign * c, -s]])
            W, H = np.rint((np.abs(R[:2]) @ frame) * ppm).astype(int)
            if max(W, H) > 8192 or W * H > 28000000:
                raise ValueError("Use smaller frames or lower resolution")
            center = H / 2 + (Z / 2 - 0.10) * R[1, 2] * ppm
            proj = np.zeros((3, 4))
            proj[:2, :3] = R[:2] * np.array([[ppm], [-ppm]])
            proj[:, 3] = [W / 2, center, 1]
            projections[key] = proj.tolist()
            rotated = p @ R.T
            tilted = BVHTree.FromPolygons(rotated.tolist(), faces, all_triangles=True)
            img = np.full((H, W, 4), np.nan, np.float32)
            lo, hi = np.floor(rotated.min(0) * ppm).astype(int), np.ceil(rotated.max(0) * ppm).astype(int)
            for j in range(max(0, int(center - hi[1]) - 2), min(H, int(center - lo[1]) + 3)):
                y = (center - j) / ppm
                for i in range(max(0, int(W / 2 + lo[0]) - 2), min(W, int(W / 2 + hi[0]) + 3)):
                    hit, n, _, _ = tilted.ray_cast(((i - W / 2) / ppm, y, -extent), (0, 0, 1), 2 * extent)
                    if hit is not None:
                        img[j, i] = (hit[2], n[0], n[1], n[2])
            maps[key] = img
    import json

    np.savez_compressed(out, ppm=ppm, frame=frame, centered=auto_center, origin=origin, **maps)
    import hashlib

    with out.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    out.with_suffix(".views.json").write_text(
        json.dumps(
            dict(
                views=projections,
                map_sha256=digest,
                origin_m=origin.tolist(),
                frame_m=frame,
                auto_center=auto_center,
                front=axis,
                tilt_deg=tilt,
                yaw_deg=yaw,
                bank_deg=bank,
                objects=sorted(names),
                excluded=sorted(omit),
                ppm=ppm,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--front", choices=["x", "y", "-x", "-y"], default="-x")
    p.add_argument("--ppm", type=int, default=200)
    p.add_argument("--frame", type=float, nargs=3, default=[5.0, 2.5, 1.6])
    p.add_argument("--auto-center", action="store_true")
    p.add_argument("--include", nargs="+")
    p.add_argument("--exclude", nargs="+")
    p.add_argument("--tilt", type=float, help="Additional front and rear elevated plates in degrees")
    p.add_argument("--yaw", type=float, help="Additional yawed plates for vertical stations")
    p.add_argument("--bank", type=float, help="Additional plates rotated about the length axis")
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    if a.out.exists() or a.out.suffix != ".npz" or not bpy.app.background:
        p.error("New NPZ in background required")
    if a.model:
        if bpy.data.filepath:
            p.error("Start fresh to import GLB")
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(a.model.resolve()))
    if a.out.with_suffix(".views.json").exists():
        p.error("Use a new sidecar")
    capture(a.out, a.front, a.ppm, a.frame, a.auto_center, a.include, a.exclude, a.tilt, a.yaw, a.bank)
