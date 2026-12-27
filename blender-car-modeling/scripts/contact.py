"""Blender geometry checks on the tessellation that will actually be used.
World coordinates are in metres. Touching, coincident and coplanar faces are excluded.
"""
from collections import Counter
import math
import numpy as np

EPS = 1.0e-5


def _dot(a, b):
    return (a * b).sum(axis=-1)


def through(A, B):
    """A segment of A crosses the relative interior of B. Test both directions."""
    cross = np.zeros(len(A), bool)
    x, y, z = B.transpose(1, 0, 2)
    u, v = y - x, z - x
    n = np.cross(u, v)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.e-13)
    uu, vv, uv = _dot(u, u), _dot(v, v), _dot(u, v)
    den = uu * vv - uv * uv
    for i in range(3):
        a, b = A[:, i], A[:, (i + 1) % 3]
        da, db = _dot(a - x, n), _dot(b - x, n)
        ok = (da * db < 0) & (abs(da) > EPS) & (abs(db) > EPS) & (den > 1.e-22)
        f = np.divide(da, da - db, out=np.zeros_like(da), where=ok)
        p = (a - x) + (b - a) * f[:, None]
        s, t = _dot(p, u), _dot(p, v)
        g = np.divide(vv * s - uv * t, den, out=np.zeros_like(den), where=ok)
        h = np.divide(uu * t - uv * s, den, out=np.zeros_like(den), where=ok)
        cross |= ok & (g > 1.e-4) & (h > 1.e-4) & (g + h < 1 - 1.e-4)
    return cross


def geometry(ob):
    me = ob.data
    me.calc_loop_triangles()
    xyz = np.empty(len(me.vertices) * 3, "f")
    faces = np.empty(len(me.loop_triangles) * 3, "i")
    me.vertices.foreach_get("co", xyz)
    me.loop_triangles.foreach_get("vertices", faces)
    m = np.asarray(ob.matrix_world, float)
    return xyz.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3], faces.reshape(-1, 3)


def bvh(p, f):
    from mathutils.bvhtree import BVHTree

    return BVHTree.FromPolygons(p.tolist(), f.tolist(), all_triangles=True, epsilon=0.)


def sheet(ob):
    """Non-neighbouring painted exterior faces on a finished Body. Tile the query
    to avoid materializing the quadratic number of *neighbour* candidate pairs."""
    p, t = geometry(ob)
    me = ob.data
    idx = np.empty(len(t), "i")
    me.loop_triangles.foreach_get("polygon_index", idx)
    mat = np.empty(len(me.polygons), "i")
    kind = np.empty_like(mat)
    own = np.empty_like(mat)
    me.polygons.foreach_get("material_index", mat)
    me.attributes["kind"].data.foreach_get("value", kind)
    me.attributes["panel"].data.foreach_get("value", own)
    import json
    names = json.loads(me["panels"])
    coats = [i for i, m in enumerate(me.materials) if m and m.name == "paint"]
    mask = (kind == 0) & np.isin(mat, coats)
    faces = t[mask[idx]]
    indices = idx[mask[idx]]
    report = dict(paint_triangles=len(faces), pairs=0, locations=[])
    if not len(faces):
        return report
    tree = bvh(p, faces)
    counts, first = Counter(), {}
    for offset in range(0, len(faces), 18000):
        chunk = faces[offset:offset + 18000]
        # Reindex just this chunk. The outer tree uses the original vertices.
        ids, local = np.unique(chunk.ravel(), return_inverse=True)
        pairs = np.asarray(bvh(p[ids], local.reshape(-1, 3)).overlap(tree))
        if not len(pairs):
            continue
        a, b = pairs.T
        a = a + offset
        keep = a < b
        a, b = a[keep], b[keep]
        keep = ~(faces[a, :, None] == faces[b, None, :]).any((1, 2))
        a, b = a[keep], b[keep]
        if not len(a):
            continue
        A, B = p[faces[a]], p[faces[b]]
        hit = through(A, B) | through(B, A)
        for i, j in zip(a[hit], b[hit]):
            pair = (int(indices[i]), int(indices[j]))
            labels = tuple(sorted(names[own[k]] for k in pair))
            counts[labels] += 1
            if labels not in first:
                first[labels] = dict(faces=pair, at_mm=(p[faces[[i, j]]].mean((0, 1)) * 1000).round(2).tolist())
    report["pairs"] = sum(counts.values())
    report["locations"] = [dict(panels=k, pairs=n, **first[k]) for k, n in counts.most_common()]
    return report


def group(items):
    pts, tri, names, offset = [], [], [], 0
    for name, (p, t) in items:
        pts.append(p)
        tri.append(t + offset)
        names.append(np.full(len(t), name, object))
        offset += len(p)
    return np.vstack(pts), np.vstack(tri), np.concatenate(names)


def sweep(node, meshes, angle):
    """Move one complete group against the other groups at fixed sample angles."""
    from mathutils import Matrix

    moving = [(name, shape) for name, parent, shape in meshes if parent == node.name]
    fixed = [(name, shape) for name, parent, shape in meshes if parent != node.name]
    if not moving or not fixed:
        return []
    p, t, owners = group(moving)
    q, r, other = group(fixed)
    tree = bvh(q, r)
    m = node.matrix_world.copy()
    result = []
    for a in sorted({0., angle, *(min(angle, x) for x in (4, 12, 27, round(.60 * angle), 56 if angle > 60 else 23))}):
        rot = np.array(m @ Matrix.Rotation(math.radians(a), 4, "Z") @ m.inverted())
        pos = p @ rot[:3, :3].T + rot[:3, 3]
        pairs = bvh(pos, t).overlap(tree)
        counts = Counter()
        for begin in range(0, len(pairs), 45000):
            i, j = np.asarray(pairs[begin:begin + 45000]).T
            A, B = pos[t[i]], q[r[j]]
            hit = through(A, B) | through(B, A)
            counts.update(zip(owners[i[hit]], other[j[hit]]))
        result.append(dict(deg=a, pairs=sum(counts.values()),
                           contacts=[dict(moving=k[0], fixed=k[1], pairs=n) for k, n in counts.most_common(12)]))
    return result
