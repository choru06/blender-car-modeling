"""Metric UVs for authored quad cages. No Blender dependency until a layer is written."""

from collections import deque
import os
from pathlib import Path
from tempfile import mkstemp

import numpy as np

from car_tools import _net
from focus_capture import values
from quality import check
from surface_audit import EPS, overlap


def _adjacency(q):
    """Record the two oppositely directed loop edges at each hinge."""
    graph = [[] for _ in q]
    edges = {}
    faces = set()
    for i, face in enumerate(q.tolist()):
        key = tuple(sorted(face))
        check(key not in faces, f"Duplicate quad at face {i}")
        faces.add(key)
        for s, a in enumerate(face):
            b = face[(s + 1) % 4]
            key = min(a, b), max(a, b)
            if key not in edges:
                edges[key] = (i, s, a)
                continue
            other = edges[key]
            check(other is not None, f"Non-manifold edge {key}")
            j, t, start = other
            check(start == b, f"Inconsistent winding at edge {key}")
            graph[i].append((j, s, t))
            graph[j].append((i, t, s))
            edges[key] = None
    return graph


def _walk(graph, seeds, unseen):
    """Grow one or more connected regions simultaneously."""
    groups = [[seed] for seed in seeds]
    unseen.difference_update(seeds)
    queue = deque(zip(seeds, groups))
    while queue:
        i, group = queue.popleft()
        for j, _, _ in graph[i]:
            if j in unseen:
                unseen.remove(j)
                group.append(j)
                queue.append((j, group))
    return groups


def _split(graph, ids, unit):
    """Prefer a continuous crease across the sheet over a stair-step cut through it."""
    unseen = set(ids)
    links = {i: [(j, unit[i] @ unit[j]) for j, _, _ in graph[i] if j in unseen] for i in ids}
    turn = max(1 - dot for row in links.values() for _, dot in row)
    if turn > 0.02:
        smooth = {i: [(j, None, None) for j, dot in row if 1 - dot < 0.8 * turn]
                  for i, row in links.items()}
        strips = [_walk(smooth, [i], unseen)[0] for i in ids if i in unseen]
        if len(strips) == 2:
            return strips
        if 2 < len(strips) <= len(ids) // 2:
            # On rounded returns many hinges turn equally. Bisect the strip graph
            # and retry whole regions before committing every hinge as a seam.
            label = {i: k for k, strip in enumerate(strips) for i in strip}
            coarse = [[(label[j], s, t) for i in strip for j, s, t in graph[i]
                       if j in label and label[i] != label[j]] for strip in strips]
            order, = _walk(coarse, [0], set(range(len(strips))))
            halves = _walk(coarse, [0, order[-1]], set(order))
            return [_walk(graph, [strips[h[0]][0]], {i for k in h for i in strips[k]})[0] for h in halves]
    return _walk(graph, [ids[0], ids[-1]], set(ids))


def _project(xyz, normal):
    """Project a sheet or a batch of separate quads, keeping the signed orientation."""
    normal = normal / np.linalg.norm(normal, axis=-1, keepdims=True)
    dx = xyz[..., 1, :] - xyz[..., 0, :]
    v = np.cross(normal, dx)
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    basis = np.stack([np.cross(v, normal), v], axis=-1)
    return (xyz - xyz[..., :1, :]) @ basis


def _unfold(graph, ids, local):
    """Hinge across a spanning tree. Complex multiplication rotates and matches an edge."""
    index = {i: k for k, i in enumerate(ids)}
    placed = {ids[0]}
    uv = local.copy()
    for k, i in enumerate(ids):  # breadth first
        for j, s, t in graph[i]:
            if j not in index or j in placed:
                continue
            placed.add(j)
            h = index[j]
            a, b = uv[k, (s + 1) % 4], uv[k, s]
            c, d = local[h, t], local[h, (t + 1) % 4]
            uv[h] = a + (local[h] - c) * ((b - a) / (d - c))
            uv[h, t], uv[h, (t + 1) % 4] = a, b
    return np.stack([uv.real, uv.imag], axis=-1)


def _bands(grid, edge):
    """Integrate physical lengths for each recovered station interval."""
    length = np.linalg.norm(edge, axis=2)
    uv = np.empty(grid.shape, float)
    for dim in range(2):
        x = grid[:, :, dim]
        y = np.roll(x, -1, axis=1)
        k = np.minimum(x, y)[x != y]
        step = np.bincount(k, length[x != y]) / np.bincount(k)
        uv[:, :, dim] = np.r_[0., step.cumsum()][x]
    return uv


def _sound(edge, uv, *, packed=False):
    """Bound both principal stretches at every corner, covering either Blender diagonal."""
    a = np.roll(uv, -1, axis=1) - uv
    b = np.roll(a, -1, axis=1)
    turn = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    if not np.all(turn > (EPS if packed else 0)):
        return False
    # Compare UV and spatial Gram matrices on every tangent direction, including shear.
    for scale, sign in ((0.72, 1), (1.35, -1)):
        e = edge * scale
        diag = ((a * a).sum(2) - (e * e).sum(2)) * sign
        off = (a * b).sum(2) - (e * np.roll(e, -1, axis=1)).sum(2)
        if (diag < 0).any() or (diag * np.roll(diag, -1, axis=1) < off * off).any():
            return False
    return True


def _clear(uv):
    tris = uv[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3, 2)
    pairs, _ = overlap(tris)
    return pairs == 0  # an exhausted audit budget is also a rejection


def _layout(graph, ids, q, xyz, edge, corner):
    def usable(uv):
        return _sound(edge, uv) and _clear(uv / np.ptp(uv, axis=(0, 1)).max())

    # A common plane keeps all shared vertices welded, including poles. Bisect
    # the extreme corner normals so a small return is not dwarfed by the main panel.
    n = corner.reshape(-1, 3)
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    a = n[np.argmin(n @ n.sum(0))]
    b = n[np.argmin(n @ a)]
    if a @ b > 0:
        for normal in (a + b, corner.sum((0, 1))):
            if (n @ normal > 0).all():
                uv = _project(xyz.reshape(-1, 3), normal).reshape(-1, 4, 2)
                if usable(uv):
                    return uv
    if len(ids) == 1:
        raise ValueError(f"Excessive distortion at face {ids[0]}")
    # Unit squares find station correspondences and a cut on closed bands.
    # Only weld a station when all incident loops refer to the same control.
    square = np.broadcast_to([0j, 1, 1 + 1j, 1j], (len(ids), 4))
    grid = _unfold(graph, ids, square).astype(int)
    grid -= grid.min((0, 1))
    key = grid[..., 0] * (grid[..., 1].max() + 1) + grid[..., 1]
    _, first, k, count = np.unique(key.ravel(), return_index=True, return_inverse=True, return_counts=True)
    regular = np.array_equal(q.ravel()[first][k], q.ravel())
    if regular:
        uv = _bands(grid, edge)
        if usable(uv):
            return uv
    local = _project(xyz, corner.sum(1))
    net = _unfold(graph, ids, local[..., 0] + 1j * local[..., 1])
    if regular:
        # Reconcile small disagreements around loops on tapered or skewed sheets.
        mean = np.stack([np.bincount(k, x) / count for x in net.reshape(-1, 2).T], axis=1)
        uv = mean[k].reshape(net.shape)
        if usable(uv):
            return uv
    # A hinged net is useful for lamps, boxes and folded returns. Avoid a long
    # tree of cracks through a doubly curved sheet.
    if len(ids) <= 12 or sum(len(graph[i]) for i in ids) <= 2 * len(ids):
        if usable(net):
            return net


def _pack(charts, count):
    """Shelf pack in physical units. One uniform scale for the whole original object."""
    items = []
    for ids, uv in charts:
        w, h = np.ptp(uv, axis=(0, 1))
        if h > w:
            uv = uv[..., ::-1] * [-1, 1]
            w, h = h, w
        items.append((w, h, ids, uv - uv.min((0, 1))))
    width = max(max(w for w, *_ in items), np.sqrt(sum(w * h for w, h, *_ in items)))
    gap = width / 256
    x = y = row = 0.
    result = np.empty((count, 4, 2))
    for w, h, ids, uv in sorted(items, key=lambda item: -item[1]):
        if x and x + w > width:
            x, y, row = 0., y + row + gap, 0.
        result[ids] = uv + [x, y]
        x += w + gap
        row = max(h, row)
    size = result.max() + 2 * gap
    return ((result + gap) / size).astype(np.float32), size


def charts(points, quads):
    """Return (faces, 4, 2) float32 UVs in input loop order. Raise on unsafe layouts."""
    p, q = _net(points, quads)
    graph = _adjacency(q)
    xyz = p[q]
    edge = np.roll(xyz, -1, axis=1) - xyz
    corner = np.cross(edge, np.roll(edge, -1, axis=1))
    normals = corner.sum(1)
    bad = np.flatnonzero(((corner * normals[:, None]).sum(2) <= 0).any(1))
    if len(bad):
        raise ValueError(f"Degenerate, concave or folded quad at face {bad[0]}")
    unit = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    remaining = set(range(len(q)))
    islands = []
    for root in range(len(q)):
        if root not in remaining:
            continue
        component, = _walk(graph, [root], remaining)
        pending = [component]
        before = len(islands)
        while pending:
            ids = pending.pop()
            uv = _layout(graph, ids, q[ids], xyz[ids], edge[ids], corner[ids])
            if uv is None:
                pending.extend(_split(graph, ids, unit))
            else:
                islands.append((ids, uv))
        check(len(islands) - before <= (len(component) + 1) // 2,
              f"Too many seams near face {root}. Split the cage at a turn")
    uv, size = _pack(islands, len(q))
    stored = uv.astype(float)
    check(_sound(edge / size, stored, packed=True), "UV fold, collapse or excessive stretch after packing")
    check(_clear(stored), "UV overlap or audit limit after packing. Split the mesh")
    return uv


def add_charts(ob):
    """In Blender Object Mode, append a Charts layer to a local single-user cage."""
    check(ob.type == "MESH" and ob.mode == "OBJECT", ob.name + ": expected a mesh in Object Mode")
    me = ob.data
    check(me.users == 1 and all(x.is_editable and not x.library and not x.override_library for x in (ob, me)),
          ob.name + ": use local single-user data")
    check("Charts" not in me.attributes, ob.name + ": Charts already exists")
    check((values(me.polygons, "loop_total", 1, np.int32) == 4).all(), ob.name + ": expected quads")
    p = values(me.vertices, "co", 3, np.float32)
    q = values(me.loops, "vertex_index", 1, np.int32).reshape(-1, 4)
    try:
        uv = charts(p @ np.asarray(ob.matrix_world, float)[:3, :3].T, q)
    except ValueError as exc:
        raise ValueError(f"{ob.name}: {exc}") from exc
    layer = me.uv_layers.new(name="Charts", do_init=False)
    check(layer is not None, ob.name + ": no UV layer available")
    layer.uv.foreach_set("vector", uv.ravel())
    layer.active_render = True
    me.uv_layers.active = layer
    return layer


def chart_copy(destination, *, names=None):
    """In disposable background Blender, save a fresh copy. Default to meshes missing UVs."""
    import bpy

    check(bpy.app.background and bpy.data.filepath, "Open a saved source in background Blender")
    dest = Path(destination)
    dest = dest.parent.resolve(strict=True) / dest.name
    check(dest.suffix.lower() == ".blend" and ":" not in dest.name and not dest.exists() and not dest.is_symlink(),
          "Expected a fresh .blend path")
    objects = bpy.context.scene.objects
    if names is None:
        names = [ob.name for ob in objects if ob.type == "MESH" and ob.data.polygons and not ob.data.uv_layers]
    check(not isinstance(names, str), "Pass a list of object names")
    names = list(names)
    check(names and len(set(names)) == len(names) and all(n in objects for n in names),
          "Select one or more distinct mesh names")
    for name in names:
        add_charts(objects[name])
    # Stage beside the destination so relative external links retain the right base.
    fd, tmp = mkstemp(dir=dest.parent, suffix=".blend")
    os.close(fd)
    stage = Path(tmp)
    try:
        bpy.context.preferences.filepaths.save_version = 0
        result = bpy.ops.wm.save_as_mainfile(filepath=str(stage), copy=True, compress=True, relative_remap=True)
        check("FINISHED" in result and stage.stat().st_size, "Could not save UV copy")
        if os.name == "nt":
            stage.rename(dest)
        else:
            dest.hardlink_to(stage)
    finally:
        stage.unlink(missing_ok=True)
    return names
