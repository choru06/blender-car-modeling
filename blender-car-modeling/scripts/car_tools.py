"""Small tools for an agent's own Blender script. Millimetres in, Blender metres out.

Only NumPy and the standard library are needed for the math functions.
"""

from numbers import Integral, Real
import warnings

import numpy as np
from quality import array, check, read, projection, project, intersect, squareness
from fender import arch_rows as arch_rows
from cue_view import Cues as Cues
from relief import relief_profile as relief_profile
from relief_form import relief_key as relief_key
from skin_cast import Skin as Skin


class Shots:
    """Use solved camera JSON in host Python or Blender. No image decoding or camera refit."""

    def __init__(self, request):
        data = request if isinstance(request, dict) else read(request)
        self.cameras = data.get("cameras", data)
        self.P = {k: projection(v) for k, v in self.cameras.items()}

    def pixel(self, view, xyz_mm):
        return project(self.P[view], np.asarray(xyz_mm, float) / 1000)

    def camera(self, view, *, name=None, collection=None, activate=False):
        """Copy a solved pinhole pose into Blender. Only activate changes the scene frame."""
        import bpy
        from mathutils import Matrix

        c = self.cameras[view]
        w, h = c["width"], c["height"]
        check(
            all(type(x) is int and x > 0 for x in (w, h)) and c["f_px"] > 0, "Invalid image or focal length"
        )
        u, v = array(c.get("principal", [w / 2, h / 2]), (2,), "principal")
        scene = bpy.context.scene
        data = bpy.data.cameras.new(name or view)
        data.sensor_fit = "HORIZONTAL"
        data.sensor_width = 36
        data.lens = 36 * c["f_px"] / w
        data.shift_x = (0.5 * w - u) / w
        data.shift_y = (v - 0.5 * h) / w
        scale = scene.unit_settings.scale_length
        data.clip_start = 0.01 / scale
        data.clip_end = 1000 / scale
        ob = bpy.data.objects.new(data.name, data)
        (collection if collection is not None else bpy.context.collection).objects.link(ob)
        pose = np.array(c["matrix_world"], float)
        pose[:3, 3] /= scale
        ob.matrix_world = Matrix(pose)
        ob["reference_size_px"] = [w, h]
        if activate:
            scene.camera = ob
            scene.render.resolution_x, scene.render.resolution_y = w, h
            scene.render.resolution_percentage = 100
            scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
            scene.render.use_border = False
        return ob

    def on(self, view, pixels, *, x=None, y=None, z=None):
        """Intersect one or many pixel rays with a plane. The chosen coordinate is a prior."""
        axis = [i for i, v in enumerate((x, y, z)) if v is not None]
        check(len(axis) == 1, "Supply one fixed x, y or z in mm")
        axis = axis[0]
        uv = np.asarray(pixels, float)
        check(
            uv.ndim in (1, 2) and uv.shape[-1] == 2 and np.isfinite(uv).all(),
            "Use [x,y] pixels or an array of pixels",
        )
        P = self.P[view]
        world = np.asarray(self.cameras[view]["matrix_world"])
        origin = world[:3, 3] * 1000
        dirs = np.c_[uv.reshape(-1, 2), np.ones(uv.size // 2)] @ np.linalg.inv(P[:, :3]).T
        check((np.abs(dirs[:, axis]) > 1e-8).all(), "Ray is parallel to the chosen plane")
        distance = (float((x, y, z)[axis]) - origin[axis]) / dirs[:, axis]
        check((distance > 0).all(), "Plane lies behind this camera")
        points = origin + distance[:, None] * dirs
        return points[0] if uv.ndim == 1 else points

    def tie(self, pixels, noise_px=1.0):
        """Triangulate a named physical corner. Returns XYZ in mm and a conditioning report."""
        point, metrics = intersect(self.P, pixels, noise_px)
        return point * 1000, metrics


def sample(path, count):
    """Equal arclength samples of one open polyline. Split at known corners before calling."""
    P = np.asarray(path, float)
    check(P.ndim == 2 and P.shape[1] == 3 and len(P) > 1 and np.isfinite(P).all(), "Use an XYZ polyline")
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    check(
        np.all(np.diff(s) > 1e-8) and type(count) is int and count >= 2,
        "Use distinct stations and at least two samples",
    )
    return np.stack([np.interp(np.linspace(0, s[-1], count), s, c) for c in P.T], 1)


def patch(bottom, top, left, right):
    """Coons patch through four ordered discrete boundary curves. Preserve chosen row counts."""
    a, b, c, d = map(lambda x: np.asarray(x, float), (bottom, top, left, right))
    check(
        all(x.ndim == 2 and x.shape[1] == 3 and len(x) >= 2 and np.isfinite(x).all() for x in (a, b, c, d)),
        "Use finite 3D rail arrays",
    )
    check(a.shape == b.shape and c.shape == d.shape, "Match the number of stations on opposite rails")
    check(
        np.allclose([a[0], a[-1], b[0], b[-1]], [c[0], d[0], c[-1], d[-1]], atol=1e-5, rtol=0),
        "Corners do not meet. Order both long rails the same way and both ends bottom to top",
    )

    def parameter(*rails):
        lengths = [np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(r, axis=0), axis=1))] for r in rails]
        check(all((np.diff(l) > 1e-8).all() for l in lengths), "Repeated station on a boundary")
        return np.mean([l / l[-1] for l in lengths], axis=0)

    u, v = parameter(a, b)[None, :, None], parameter(c, d)[:, None, None]
    base = (1 - v) * a + v * b
    return base + (1 - u) * (c[:, None] - base[:, :1]) + u * (d[:, None] - base[:, -1:])


def grid(rows, outward, closed=False):
    """Explicit station correspondence. A closed strip has no repeated end column."""
    R = np.asarray(rows, float)
    check(
        R.ndim == 3
        and R.shape[2] == 3
        and R.shape[0] >= 2
        and R.shape[1] >= 2 + int(closed)
        and np.isfinite(R).all(),
        "Supply rows with matching XYZ stations",
    )
    P = R.reshape(-1, 3)
    ids = np.arange(len(P)).reshape(R.shape[:2])
    a = ids[:-1] if closed else ids[:-1, :-1]
    b = np.roll(ids[:-1], -1, 1) if closed else ids[:-1, 1:]
    Q = np.stack([a, b, b + ids.shape[1], a + ids.shape[1]], -1).reshape(-1, 4)
    N = np.cross(P[Q[:, 2]] - P[Q[:, 0]], P[Q[:, 3]] - P[Q[:, 1]])
    check(
        (np.linalg.norm(N, axis=1) > 1e-8).all(),
        "Degenerate quad. Check rail ordering or closed-loop endpoints",
    )
    sign = N.sum(0) @ np.asarray(outward, float)
    check(abs(sign) > 1e-8, "Outward direction is ambiguous. Split at a surface turn")
    return P, Q if sign > 0 else Q[:, ::-1].copy()


def rounded_panel(width_mm, height_mm, radius_mm, *, spans=(20, 6), corner_steps=2):
    """Centred XY cap facing +Z. Return points, quads and a CCW border without a repeated end.

    Use spans for straight intervals in X and Y and corner_steps for each 45-degree arc.
    """
    dims = width_mm, height_mm, radius_mm
    check(all(isinstance(v, Real) and not isinstance(v, bool) for v in dims), "Use numeric dimensions in mm")
    w, h, r = array(dims, (3,), "dimensions")
    check(0 < r < min(w, h) / 2, "Use a positive radius smaller than half the shorter side")
    check(
        isinstance(spans, (tuple, list, np.ndarray)) and np.shape(spans) == (2,)
        and all(isinstance(n, Integral) and not isinstance(n, bool) and n > 0 for n in (*spans, corner_steps)),
        "Use two positive integer spans and a positive integer corner_steps",
    )
    half = np.array([w, h]) / 2 - r
    k = int(corner_steps)
    pad = 2 * r / 3
    step = pad / k
    transition = 3.5 * step  # Stay below the 4:1 density jump at the tangent.

    def stations(a, n):
        centre = np.linspace(-a, a, n + 1)
        if n > 2 and 2 * a / n > transition:
            centre[1:-1] = np.linspace(-a + transition, a - transition, n - 1)
        end = a + np.linspace(step, pad, k)
        return np.r_[-end[::-1], centre, end]

    x, y = np.meshgrid(*(stations(a, int(n)) for a, n in zip(half, spans)))
    p, q = grid(np.dstack((x, y, np.zeros_like(x))), [0, 0, 1])
    ids = np.arange(len(p)).reshape(x.shape)
    rim = np.r_[ids[0, :-1], ids[:-1, -1], ids[-1, :0:-1], ids[:0:-1, 0]]

    # A single outer ring shares each diagonal. On a half-arc the direction
    # is (1, tan(theta)) or its transpose, with equal angular steps.
    centres = np.clip(p[rim, :2], -half, half)
    ray = np.tan((p[rim, :2] - centres) * (np.pi / 4 / pad))
    outline = centres + r * ray / np.linalg.norm(ray, axis=1, keepdims=True)
    border = len(p) + np.arange(len(rim))
    strip = np.column_stack((rim, border, np.roll(border, -1), np.roll(rim, -1)))

    # Pull the four inner corners in until their three edges meet at 120 degrees.
    poles = ids[[0, 0, -1, -1], [0, -1, -1, 0]]
    p[poles, :2] -= np.sign(p[poles, :2]) * step * (1 - 1 / np.sqrt(3)) / 2
    return np.vstack((p, np.c_[outline, np.zeros(len(rim))])), np.vstack((q, strip)), border


def three_sided(ab, bc, ca, outward, *, centre=None, spokes=None):
    """Fill a rounded triangular plan with three connected quad patches and a movable 3-pole.

    Borders meet head-to-tail. Their nodes come first in the returned net, followed by the
    pole and internal controls. No proximity welding. Works on one visible side of a panel.
    """
    sides = [array(s, (None, 3), "side") for s in (ab, bc, ca)]
    size = np.array([len(s) - 1 for s in sides])
    check(min(size) >= 2 and size.sum() % 2 == 0, "Use at least two spans per rail and an even perimeter")
    check(
        all(np.linalg.norm(s[-1] - sides[(i + 1) % 3][0]) < 1e-5 for i, s in enumerate(sides)),
        "Order the three sides A to B, B to C, C to A with shared endpoints",
    )
    count = size.sum() // 2 - np.roll(size, 1)
    check(count.min() > 0, "Each side must have fewer spans than the other two combined")
    boundary = np.vstack([s[:-1] for s in sides])
    m = len(boundary)
    offsets = np.r_[0, np.cumsum(size)[:-1]]
    knots = offsets + count
    midpoint = boundary[knots]
    if spokes is None:
        centre = midpoint.mean(axis=0) if centre is None else array(centre, (3,), "centre")
        spokes = [np.linspace(p, centre, k + 1) for p, k in zip(midpoint, np.roll(count, -1))]
    else:
        check(centre is None and len(spokes) == 3, "Supply three paths to a common pole or one centre")
        spokes = [array(v, (k + 1, 3), "spoke") for v, k in zip(spokes, np.roll(count, -1))]
        centre = spokes[0][-1]
        check(
            all(
                np.linalg.norm(v[0] - p) < 1e-5 and np.linalg.norm(v[-1] - centre) < 1e-5
                for v, p in zip(spokes, midpoint)
            ),
            "Run each spoke from its boundary split to the same pole",
        )
    P = [*boundary, centre]
    shared = []
    for start, path in zip(knots, spokes):
        shared.append(np.r_[start, np.arange(len(P), len(P) + len(path) - 2), m])
        P.extend(path[1:-1])
    faces = []
    for i, origin in enumerate(offsets):
        nx, ny = count[i], count[(i + 1) % 3]
        ids = np.empty((ny + 1, nx + 1), int)
        ids[0] = (origin + np.arange(nx + 1)) % m
        ids[:, 0] = (origin - np.arange(ny + 1)) % m
        ids[-1] = shared[i - 1]
        ids[:, -1] = shared[i]
        rows = patch(boundary[ids[0]], spokes[i - 1], boundary[ids[:, 0]], spokes[i])
        internal = rows[1:-1, 1:-1].reshape(-1, 3)
        ids[1:-1, 1:-1] = np.arange(len(P), len(P) + len(internal)).reshape(ny - 1, nx - 1)
        P.extend(internal)
        faces.append(np.stack([ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]], -1).reshape(-1, 4))
    P, Q = np.asarray(P), np.vstack(faces)
    edges = np.roll(P[Q], -1, axis=1) - P[Q]
    turns = np.cross(edges, np.roll(edges, -1, axis=1)) @ array(outward, (3,), "outward")
    check(
        np.all(turns > 1e-9) or np.all(turns < -1e-9),
        "A corner folds or turns away. Move the pole, adjust spokes, or split the boundary differently",
    )
    return P, Q if turns[0, 0] > 0 else Q[:, ::-1].copy()


def _net(P, Q):
    P = array(P, (None, 3), "control points")
    Q = np.asarray(Q)
    check(
        Q.ndim == 2
        and Q.shape[1] == 4
        and Q.dtype.kind in "iu"
        and len(Q)
        and Q.min() >= 0
        and Q.max() < len(P)
        and np.all(np.diff(np.sort(Q.astype(np.int64), axis=1), axis=1) > 0),
        "Use four distinct valid vertex indices per quad",
    )
    return P, Q.astype(np.int64, copy=False)


def _border(Q):
    # Directed use of each edge must cancel at a shared boundary.
    edges = {}
    for a, b in zip(Q.ravel().tolist(), np.roll(Q, -1, axis=1).ravel().tolist()):
        k = (a, b) if a < b else (b, a)
        check(k not in edges or edges[k] == (b, a), "Inconsistent winding or more than two faces on an edge")
        edges[k] = (a, b) if k not in edges else None
    return {v for v in edges.values() if v is not None}


def stitch(parts, seams, *, tolerance_mm=0.001):
    """Join numbered quad nets only on named, matching chains. Keep the earliest control.

    Each seam is (part, local_vertex_ids, part, local_vertex_ids). Order both
    chains in the same physical direction. Leave design gaps out of the list.
    """
    check(
        type(tolerance_mm) in (float, int) and np.isfinite(tolerance_mm) and tolerance_mm >= 0,
        "Use a nonnegative tolerance in mm",
    )
    nets = [_net(*x) for x in parts]
    check(len(nets) >= 2 and len(seams), "Supply at least two patches and a seam")
    offsets = np.cumsum([0] + [len(p) for p, q in nets])
    P = np.vstack([p for p, q in nets])
    Q = np.vstack([q + start for start, (p, q) in zip(offsets, nets)])
    border = _border(Q)
    parent = np.arange(len(P))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    def chain(part, ids):
        check(
            isinstance(part, (int, np.integer)) and not isinstance(part, bool) and 0 <= part < len(nets),
            "Invalid seam patch",
        )
        a = np.asarray(ids)
        check(
            a.ndim == 1
            and len(a) >= 2
            and a.dtype.kind in "iu"
            and a.min() >= 0
            and a.max() < len(nets[part][0]),
            "Use valid local boundary indices",
        )
        return a.astype(int) + offsets[part]

    for first, a, second, b in seams:
        check(first != second, "Join distinct patches")
        x, y = chain(first, a), chain(second, b)
        check(len(x) == len(y), "Match the number of seam stations")
        check(np.max(np.linalg.norm(P[x] - P[y], axis=1)) <= tolerance_mm, "Seam stations do not meet in mm")
        for i, j, u, v in zip(x, x[1:], y, y[1:]):
            ab, cd = ((i, j), (v, u)) if (i, j) in border else ((j, i), (u, v))
            check(ab in border and cd in border, "Seam must follow unused, oppositely wound boundary edges")
            border.remove(ab)
            border.remove(cd)
        for i, j in zip(x, y):
            lo, hi = sorted((root(i), root(j)))
            parent[hi] = lo

    for i in range(len(parent)):
        parent[i] = root(i)
    check(
        np.max(np.linalg.norm(P - P[parent], axis=1)) <= tolerance_mm,
        "Joined corner would move further than tolerance_mm",
    )
    keep, remap = np.unique(parent, return_inverse=True)
    out = _net(P[keep], remap[Q])
    check(len(_border(out[1])) == len(border), "Undeclared seam. Specify all joined edges.")
    check(len(np.unique(np.sort(out[1], axis=1), axis=0)) == len(Q), "Duplicate face after stitching")
    return out


def panel(
    name,
    rows,
    outward,
    *,
    closed=False,
    mirror=False,
    level=2,
    material=None,
    collection=None,
    min_corner=None,
):
    """Build only the agent-selected strip. No edits to other objects, lights or cameras."""
    P, Q = grid(rows, outward, closed)
    return mesh(
        name,
        P,
        Q,
        level=level,
        material=material,
        collection=collection,
        mirror=mirror,
        min_corner=min_corner,
    )


def _corners(name, P, Q, minimum):
    """One local diagnostic before creating datablocks. Keep a sketch editable by default."""
    if minimum is not None:
        check(type(minimum) in (int, float) and 0 <= minimum < 1, "min_corner must be in [0,1)")
    scores = squareness(P, Q)
    diagonal = np.cross(P[Q[:, 2]] - P[Q[:, 0]], P[Q[:, 3]] - P[Q[:, 1]])
    scores[np.linalg.norm(diagonal, axis=1) <= 2e-8] = 0.0
    bad = np.flatnonzero((scores <= 0) | (scores < (minimum or 0)))
    if not len(bad):
        return
    i = int(scores.argmin())
    hint = (
        f"{name}: {len(bad)} {'folded' if minimum is None else 'failed'} quads. "
        f"Face {i}, vertices {Q[i].tolist()}, corner {scores[i]:.4f}. "
        "Check rail order and station pairing. For a wheel arch use arch_rows."
    )
    if minimum is None:
        warnings.warn(hint, RuntimeWarning, stacklevel=3)
    else:
        raise ValueError(hint)


def mesh(name, P, Q, *, level=2, material=None, collection=None, mirror=False, min_corner=None):
    """Create a separate editable Blender mesh from an indexed quad net in mm."""
    import bpy

    P, Q = _net(P, Q)
    levels = (level, level) if type(level) is int else level
    check(
        isinstance(levels, (tuple, list))
        and len(levels) == 2
        and all(type(v) is int and 0 <= v <= 4 for v in levels),
        "Use a subdivision level or (viewport, render) pair from 0 to 4",
    )
    check(not mirror or P[:, 1].min() >= -1e-6 or P[:, 1].max() <= 1e-6, "Mirror only a half cage")
    _corners(name, P, Q, min_corner)
    scale = bpy.context.scene.unit_settings.scale_length * 1000
    me = bpy.data.meshes.new(name)
    me.from_pydata((P / scale).tolist(), [], Q.tolist())
    me.update()
    me.polygons.foreach_set("use_smooth", np.ones(len(Q), bool))
    ob = bpy.data.objects.new(name, me)
    (collection if collection is not None else bpy.context.collection).objects.link(ob)
    if material is not None:
        me.materials.append(material)
    if mirror:
        m = ob.modifiers.new("Opposite side", "MIRROR")
        m.use_axis = (False, True, False)
        m.use_clip = True
        m.merge_threshold = 0.01 / scale
    if any(levels):
        m = ob.modifiers.new("Inspect limit", "SUBSURF")
        m.levels, m.render_levels = levels
        m.boundary_smooth = "PRESERVE_CORNERS"
    return ob


def ring(profile, segments=48, axis=(0, 1, 0)):
    """Spin a closed radial/axial section around a hub. Return local XYZ and quads."""
    data = array(profile, (None, 2), "radius and axial offset")
    check(len(data) >= 3 and data[:, 0].min() > 1e-6, "Use a closed section clear of the spin axis")
    check(type(segments) is int and segments >= 3, "Use three or more angular stations")
    direction = array(axis, (3,), "axis")
    length = np.linalg.norm(direction)
    check(length > 1e-9, "Supply a nonzero spin axis")
    k = direction / length
    first = np.eye(3)[np.argmin(np.abs(k))]
    u = first - first.dot(k) * k
    u = u / np.linalg.norm(u)
    v = np.cross(k, u)
    r, z = data.T
    check(
        (np.linalg.norm(data - np.roll(data, 1, axis=0), axis=1) > 1e-6).all(),
        "Omit the duplicate profile end",
    )
    area = r @ np.roll(z, -1) - z @ np.roll(r, -1)
    check(abs(area) > 1e-7, "Section has no enclosed area")
    angle = np.arange(segments)[:, None] * (2 * np.pi / segments)
    radial = np.cos(angle) * u + np.sin(angle) * v
    X = r[:, None, None] * radial + z[:, None, None] * k
    a = np.arange(len(r) * segments).reshape(len(r), segments)
    b = np.roll(a, -1, 1)
    Q = np.stack([a, b, np.roll(b, -1, 0), np.roll(a, -1, 0)], -1).reshape(-1, 4)
    return X.reshape(-1, 3), Q if area > 0 else Q[:, ::-1].copy()


def revolve(
    name, profile, centre_mm, *, axis=(0, 1, 0), segments=48, level=1, material=None, collection=None
):
    """Editable bead, tyre, lip, seal or rotor around a hub-local pivot."""
    import bpy

    centre = array(centre_mm, (3,), "centre_mm")
    P, Q = ring(profile, segments, axis)
    ob = mesh(name, P, Q, level=level, material=material, collection=collection)
    ob.location = centre / (1000 * bpy.context.scene.unit_settings.scale_length)
    return ob
