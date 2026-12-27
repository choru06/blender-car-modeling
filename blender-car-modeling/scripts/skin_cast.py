"""Project an artist's curves onto an evaluated vehicle or a live skin.npz.
Millimetres throughout. Each Skin is a snapshot. Rebuild after editing the source.
"""

from pathlib import Path
import numpy as np

from quality import array, check

# Horizontal axis, vertical axis, depth axis and side facing the observer.
VIEWS = {
    "right": (0, 2, 1, 1),
    "left": (0, 2, 1, -1),
    "front": (1, 2, 0, -1),
    "rear": (1, 2, 0, 1),
    "top": (0, 1, 2, 1),
}


def _blender_surface(objects, material):
    """World-space triangles without applying modifiers or changing selection."""
    import bpy
    from focus_capture import values

    if isinstance(objects, bpy.types.Object):
        objects = [objects]
    deps = bpy.context.evaluated_depsgraph_get()
    scale = bpy.context.scene.unit_settings.scale_length * 1000
    points, faces = [], []
    start = 0
    for ob in objects:
        check(ob.type == "MESH", "Pass selected body mesh objects")
        evaluated = ob.evaluated_get(deps)
        mesh = evaluated.to_mesh()
        try:
            if not mesh or not len(mesh.polygons):
                continue
            mesh.calc_loop_triangles()
            T = values(mesh.loop_triangles, "vertices", 3, np.int32)
            if material is not None:
                slots = [
                    i
                    for i, s in enumerate(evaluated.material_slots)
                    if s.material and s.material.name == material
                ]
                T = T[np.isin(values(mesh.loop_triangles, "material_index", 1, np.int32), slots)]
            if not len(T):
                continue
            P = values(mesh.vertices, "co", 3, np.float32)
            M = np.asarray(evaluated.matrix_world)
            points.append((P @ M[:3, :3].T + M[:3, 3]) * scale)
            faces.append(T + start)
            start += len(P)
        finally:
            evaluated.to_mesh_clear()
    check(points, "No evaluated triangles matched the chosen source and material")
    return np.vstack(points)[np.vstack(faces)]


def _triangles(source, material):
    if isinstance(source, (Path, str)):
        with np.load(source, allow_pickle=False) as data:
            return _triangles(data, material)
    if not hasattr(source, "keys") or hasattr(source, "matrix_world"):
        return _blender_surface(source, material)
    P = array(source["points"], (None, 3), "points")
    F = np.asarray(source["tri"])
    check(
        F.ndim == 2
        and F.shape[1] == 3
        and F.dtype.kind in "iu"
        and len(F)
        and F.min() >= 0
        and F.max() < len(P),
        "Expected indexed triangles",
    )
    if material is not None:
        mat = np.flatnonzero(np.asarray(source["names"]) == material)
        check(len(mat) == 1, f"Unknown or ambiguous master material {material}")
        F = F[np.asarray(source["mat"]) == mat[0]]
        check(len(F), f"No triangles for {material}")
    return P[F]


def _index(xy, radius):
    # Both backends supply candidates only. Exact inclusion and depth use float64 below.
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        from mathutils.kdtree import KDTree

        native = KDTree(len(xy))
        for i, (x, y) in enumerate(xy):
            native.insert((x, y, 0), i)
        native.balance()
        tolerance = (np.abs(xy).max() + radius + 1) * 1e-6
        return lambda uv: [[j for _, j, _ in native.find_range((x, y, 0), radius + tolerance)] for x, y in uv]
    tree = cKDTree(xy)
    return lambda uv: tree.query_ball_point(uv, radius)


class _Depth:
    """Outermost triangle by orthographic depth or perspective reciprocal depth."""

    def __init__(self, T):
        self.T = T
        p = T[:, :, :2]
        centre = p.mean(1)
        radius = np.linalg.norm(p - centre[:, None], axis=2).max(1)
        bins = np.ceil(np.log2(np.maximum(radius, 1.0))).astype(int)
        self.groups = []
        for b in np.unique(bins):
            ids = np.flatnonzero(bins == b)
            self.groups.append((_index(centre[ids], 2.0 ** int(b) + 1e-6), ids))

    def depth(self, uv):
        hits = np.full(len(uv), -np.inf)
        for candidates, ids in self.groups:
            choices = candidates(uv)
            rows = np.repeat(np.arange(len(uv)), [len(c) for c in choices])
            if not len(rows):
                continue
            a, b, c = self.T[ids[np.concatenate(choices).astype(int)]].transpose(1, 0, 2)
            u, v, p = b - a, c - a, uv[rows] - a[:, :2]
            cross = lambda x, y: x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]
            det = cross(u, v)
            s, t = cross(p, v) / det, cross(u, p) / det
            inside = (s >= -1e-7) & (t >= -1e-7) & (s + t <= 1.0000001)
            depth = a[:, 2] + s * u[:, 2] + t * v[:, 2]
            np.maximum.at(hits, rows[inside], depth[inside])
        return hits


def _checked(P, valid, partial):
    lost = np.flatnonzero(~valid)
    if partial:
        P[lost] = np.nan
    else:
        check(
            not len(lost),
            f"Master missed {len(lost)} stations, first indices {lost[:5].tolist()}. Split at the occlusion.",
        )
    return P


class Skin:
    """Reuse one evaluated sheet for arch loops, trim, panel joints or photo picks."""

    def __init__(self, source, view="right", material=None):
        check(view in VIEWS, "view must be right, left, front, rear or top")
        i, j, k, sign = VIEWS[view]
        self.axes, self.sign = [i, j, k], sign
        self.outward = np.eye(3)[k] * sign
        self.triangles = _triangles(source, material)
        self._ortho = self._photo = None

    def project(self, uv, *, partial=False):
        """Nx2 drawing coordinates to Nx3 outermost XYZ. Misses raise unless partial."""
        uv = array(uv, (None, 2), "drawing")
        i, j, k = self.axes
        if self._ortho is None:
            T = self.triangles[:, :, self.axes]
            T[:, :, 2] *= self.sign
            delta = T[:, 1:] - T[:, :1]
            N = np.cross(delta[:, 0], delta[:, 1])
            valid = (T[:, :, 2].max(1) >= 0) & (np.abs(N[:, 2]) > 0.02 * np.linalg.norm(N, axis=1))
            self._ortho = _Depth(T[valid])
        hits = self._ortho.depth(uv)
        P = np.c_[uv, hits * self.sign][:, np.argsort(self.axes)]
        return _checked(P, np.isfinite(hits) & (hits >= 0), partial)

    def pick(self, shots, view, pixels, *, partial=False):
        """Camera pixels to XYZ on this sheet. Only supplied objects can occlude a hit."""
        uv = array(pixels, (None, 2), "pixels")
        M = shots.P[view]
        if self._photo is None or not np.array_equal(M, self._photo[0]):
            Q = self.triangles @ M[:, :3].T + M[:, 3] * 1000
            check((Q[:, :, 2] > 1e-5).all(), "Choose a surface entirely in front of the camera")
            Q[:, :, :2] /= Q[:, :, 2:]
            Q[:, :, 2] = 1 / Q[:, :, 2]
            a, b = (Q[:, 1:, :2] - Q[:, :1, :2]).transpose(1, 0, 2)
            self._photo = (M.copy(), _Depth(Q[np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 1e-9]))
        inv = self._photo[1].depth(uv)
        valid = np.isfinite(inv) & (inv > 0)
        depth = np.divide(1.0, inv, out=np.zeros_like(inv), where=valid)
        P = (np.c_[uv, np.ones(len(uv))] * depth[:, None] - M[:, 3] * 1000) @ np.linalg.inv(M[:, :3]).T
        return _checked(P, valid & (P[:, self.axes[2]] * self.sign >= 0), partial)

    def relief(self, a, b, *, master=None, span=(0.2, 0.8), minimum=0.5, count=121, trace=False):
        """Signed exterior-axis offset in mm against a master or fitted shoulders."""
        from relief import skin_relief

        return skin_relief(self, a, b, master=master, span=span, minimum=minimum, count=count, trace=trace)

    def rows(self, uv, offsets, *, lift_mm=None):
        """Mitered drawing-plane offsets on the surface. Closed paths have no duplicate column."""
        paths, closed = _paths(uv, offsets, "strip")
        xyz = self.project(paths.reshape(-1, 2)).reshape(*paths.shape[:2], 3)
        if lift_mm is not None:
            xyz += array(lift_mm, (len(xyz),), "lift_mm")[:, None, None] * self.outward
        return xyz

    def strip(self, name, uv, offsets, *, lift_mm=None, level=0, **options):
        """Build a separate selectable Blender mesh. Does not cut the source."""
        from car_tools import panel

        xyz = self.rows(uv, offsets, lift_mm=lift_mm)
        return panel(name, xyz, self.outward, closed=len(uv) != xyz.shape[1], level=level, **options)


def _paths(uv, offsets, name):
    uv = array(uv, (None, 2), name)
    check(len(uv) >= 2, f"{name}: too few stations")
    closed = np.linalg.norm(uv[0] - uv[-1]) < 1e-6
    uv = uv[:-1] if closed else uv
    check(len(uv) >= (3 if closed else 2), f"{name}: too few stations")
    v = np.diff(np.vstack([uv, uv[:1]]) if closed else uv, axis=0)
    d = np.linalg.norm(v, axis=1)
    check((d > 1e-5).all(), f"{name}: repeated station")
    n = np.c_[-v[:, 1], v[:, 0]] / d[:, None]
    a, b = (np.roll(n, 1, 0), n) if closed else (np.vstack([n[0], n]), np.vstack([n, n[-1]]))
    w = 1 + (a * b).sum(1)
    check((w > 0.2).all(), f"{name}: a reversal needs a separate corner")
    direction = (a + b) / w[:, None]
    step = np.r_[0, array(offsets, (None,), "rows_mm")]
    check(
        (np.diff(step) > 0).all() or (np.diff(step) < 0).all(), "rows_mm must grow away from zero on one side"
    )
    paths = uv[None] + step[:, None, None] * direction[None]
    if len(step) > 1:
        Q = _row_quads(len(uv), len(step), closed)
        projected = paths.reshape(-1, 2)[Q]
        edge = np.roll(projected, -1, 1) - projected
        turn = edge[:, :, 0] * np.roll(edge[:, :, 1], -1, 1) - edge[:, :, 1] * np.roll(edge[:, :, 0], -1, 1)
        check((turn * np.sign(step[1]) > 1e-8).all(), f"{name}: offset crosses a corner. Reduce row widths.")
    return paths, closed


def _row_quads(count, nrows, closed):
    row = np.arange(count)
    a = row if closed else row[:-1]
    b = (a + 1) % count
    return np.vstack([np.c_[a, b, b + count, a + count] + i * count for i in range(nrows - 1)])


def bands(uv, offsets, master, name):
    """Host-side proposal curves and matching oriented topology."""
    paths, closed = _paths(uv, offsets, name)
    X = master.project(paths.reshape(-1, 2)).reshape(*paths.shape[:2], 3)
    lines = {
        name if i == 0 else f"{name}_Row{i}": np.vstack([p, p[:1]]) if closed else p for i, p in enumerate(X)
    }
    if len(paths) == 1:
        return lines, None
    Q = _row_quads(X.shape[1], len(paths), closed)
    P = X.reshape(-1, 3)
    probe = np.cross(P[Q[:, 1]] - P[Q[:, 0]], P[Q[:, 3]] - P[Q[:, 0]])
    if (probe[:, master.axes[2]] * master.sign).mean() < 0:
        Q = Q[:, ::-1]
    return lines, (P, Q)
