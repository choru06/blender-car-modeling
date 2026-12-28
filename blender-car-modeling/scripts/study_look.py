"""Quick studio lighting on one registered guide. All shading is in linear RGB."""

import cv2 as cv
import numpy as np

from mesh_study import _output, _width
from preview_raster import visible
from quality import check
from review_maps import _bands
from review_sheet import _photo
from shape_view import pixel_grid
from study_export import _palette


# Base colour, metallic and roughness from shape_scene.create (Blender only).
_DEFAULTS = {
    "paint":    ((.60, .64, .63), .36, .34),
    "rim":      ((.24, .27, .29), .86, .58),
    "rubber":   ((.012, .014, .015), .04, .58),
    "glass":    ((.019, .041, .049), .36, .16),
    "plastic":  ((.063, .070, .076), .04, .58),
    "lamp":     ((.13, .15, .14), .04, .16),
    "chrome":   ((.62, .69, .71), .86, .16),
    "graphite": ((.021, .022, .023), .04, .58),
    "red":      ((.21, .006, .003), .04, .16),
}


def _materials(names, palette):
    names, index = np.unique(names, return_inverse=True)
    values = []
    for name in names:
        rgb, metal, rough = _DEFAULTS.get(name, (_DEFAULTS["paint"][0], .04, .58))
        item = palette.get(name, {})
        base = np.asarray(item.get("rgb", rgb))
        m = item.get("metallic", metal)
        diffuse = base * (1 - m)
        specular = .04 * (1 - m) + base * m
        # Emission is unbounded on input. Limit it past display white before casting.
        emission = np.minimum(base * item.get("emission", 0), 100)
        values.append((*diffuse, *specular, *emission, item.get("roughness", rough)))
    return np.asarray(values, np.float32)[index]


def _unit(v):
    return v / np.maximum(np.sqrt(np.einsum("ij,ij->i", v, v)), 1.e-12)[:, None]


def _normals(study, data):
    p, q = data["points"], data["quads"]
    # Both triangles of a flat quad share its diagonal-cross normal.
    face = np.cross(p[q[:, 2]] - p[q[:, 0]], p[q[:, 3]] - p[q[:, 1]])
    if not data["smooth"].any():
        return None, face
    vertex = np.zeros_like(p)
    for corner in q.T:
        np.add.at(vertex, corner, face)
    # The exported Y Mirror merges only exact centre vertices. Their two
    # area-weighted normals sum to a vector with zero lateral component.
    start = 0
    for name, part in study._parts.items():
        end = start + len(part.points)
        if name.endswith("~") or name + "~" in study._parts:
            vertex[start:end, 1][part.points[:, 1] == 0] = 0
        start = end
    return _unit(vertex), face


def _sample(x, y, tri, xy, vertex):
    """Interpolate normals weighted by reciprocal depth, then normalize once."""
    a, b, c = xy[tri].transpose(1, 0, 2)
    dx, dy = x - a[:, 0], y - a[:, 1]
    ux, uy = (b - a).T
    vx, vy = (c - a).T
    area = ux * vy - uy * vx  # visible() already excluded degenerate triangles
    r, s = (dx * vy - dy * vx) / area, (dy * ux - dx * uy) / area
    weights = np.stack((1 - r - s, r, s), axis=1)
    return np.einsum("ij,ijk->ik", weights, vertex[tri])


def _shade(n, eye, materials):
    diffuse, spec, emission = materials[:, :3], materials[:, 3:6], materials[:, 6:9]
    rough = materials[:, 9]
    cosine = np.einsum("ij,ij->i", n, eye)
    n[cosine < 0] *= -1
    cosine = np.minimum(np.abs(cosine), 1)
    rx, ry, rz = (2 * cosine[:, None] * n - eye).T
    # A long key along the shoulder, an overhead strip and a lower bounce.
    # Broaden each reflection and reduce its peak as the finish gets rougher.
    spread = rough * rough
    sky = .5 + .5 * np.tanh((rz - .04) / (.05 + spread))
    key = np.exp(-((rz - .39 - .11 * rx) / (.035 + .34 * spread)) ** 2)
    top = np.exp(-((rx + .36) / (.085 + .42 * spread)) ** 2) * np.maximum(rz, 0)
    side = np.exp(-((abs(ry) - .78 + .18 * rz) / (.045 + .35 * spread)) ** 2)
    bounce = np.exp(-((rz + .54) / (.085 + .36 * spread)) ** 2)
    boxes = 2.8 * key + 2.2 * top + .82 * side * np.maximum(0, 1 - abs(1.5 * rz - .3)) + .78 * bounce
    studio = .075 + .46 * sky + boxes / (1 + 8 * spread)
    light = .40 + .21 * n[:, 2] + .42 * np.maximum(0, n @ np.array([-.44, -.35, .83], np.float32))
    fresnel = ((1 - cosine) ** 5 * (1 - rough))[:, None]
    rgb = diffuse * light[:, None] * (1 - fresnel) + (spec + (1 - spec) * fresnel) * studio[:, None] + emission
    # Roll off bright reflections before the sRGB display transfer.
    high = np.maximum(rgb - .72, 0)
    rgb = np.minimum(rgb, .72) + high / (1 + high / .28)
    srgb = np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - .055)
    return np.rint(srgb[:, ::-1] * 255).astype(np.uint8)


def _studio(shape, xy, points, cam):
    h, w = shape
    ramp = np.interp(np.linspace(0, 1, h), [0, .64, 1], [152, 226, 201])
    paper = np.broadcast_to(ramp[:, None], shape).astype(np.uint8)
    # Only geometry near Z=0 can suggest contact. Blur a small footprint
    # mask instead of adding a ground plane to the visibility buffer.
    contact = xy[np.abs(points[:, 2]) <= 12]
    if len(contact) >= 3 and cam.kind != "top":
        mask = np.zeros(((h + 3) // 4, (w + 3) // 4), np.float32)
        pts = np.rint(contact / 4).clip(-1e6, 1e6).astype(np.int32)
        cv.fillConvexPoly(mask, cv.convexHull(pts), 115)
        x, y = pts.T
        inside = (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
        mask[y[inside], x[inside]] = 182
        radius = max(1, w // 300)
        mask = cv.dilate(mask, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2))
        mask = cv.GaussianBlur(mask, (0, 0), max(.7, w / 425))
        paper = cv.subtract(paper, cv.resize(mask.astype(np.uint8), (w, h)))
    return cv.merge((paper + 4, paper + 2, paper))


def _edges(photo, size, ids, data):
    image = cv.resize(_photo(photo, size), ids.shape[::-1], interpolation=cv.INTER_AREA)
    # The two sides of a live mirror are one part, even where they meet.
    _, parts = np.unique([n.removesuffix("~") for n in data["names"]], return_inverse=True)
    labels = np.append(parts[data["part"]], -1).astype(np.int32)[ids]
    edge = np.zeros(ids.shape, bool)
    edge[1:] = labels[1:] != labels[:-1]
    edge[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    image[edge] = (246, 195, 30)
    contour = cv.morphologyEx((ids >= 0).astype(np.uint8), cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    image[contour > 0] = (88, 246, 56)
    return image


def look(study, view, path=None, *, palette=None, width=960, edges=False):
    """Return a studio preview, optionally beside visible part edges on the guide photo."""
    _width(width)
    check(type(edges) is bool, "edges must be a boolean")
    guide = study._views.get(view) if isinstance(view, str) else None
    check(guide and guide.get("use") != "check" and (guide.get("camera") or guide.get("ortho")),
          "Choose a calibrated guide view")
    palette = _palette(palette)
    _, cam, photo, _, _ = study._guides({view})[0]
    check(not edges or photo is not None, "edges requires a guide photo")
    h, scale = pixel_grid(cam.size, width)
    check(16 <= h <= 3000, "Use a landscape or portrait view")
    data = study._packed()
    p, tri = data["points"], data["tri"]
    uv, z = cam.project(p)
    xy = (uv + .5) * scale - .5
    depth = z if cam.kind else -1 / z
    ids = visible(xy, depth, tri, (width, h))
    check(ids.max() >= 0, "No geometry in this view. Check centre, scale or camera.")
    image = _studio(ids.shape, xy, p, cam)
    materials = _materials(data["materials"], palette)
    vertex, face = _normals(study, data)
    if cam.kind:
        eye = cam.axes[2:3].astype(np.float32)
    else:
        if vertex is not None:
            vertex *= depth[:, None]
        # One camera ray term per output column and row, including crop shift.
        origin = (cam.origin + .5) * scale - .5
        right = np.outer((np.arange(width) - origin[0]) / (cam.f * scale[0]), cam.axes[0])
        down = np.outer((np.arange(h) - origin[1]) / (cam.f * scale[1]), cam.axes[1]) + cam.axes[2]
    quads = None if data["smooth"].all() else study._faces()
    for rows in _bands(ids.shape):
        y, x = np.nonzero(ids[rows] >= 0)
        if not len(x):
            continue
        y += rows.start
        f = ids[y, x]
        part = data["part"][f]
        smooth = data["smooth"][part]
        if smooth.all():
            n = _sample(x, y, tri[f], xy, vertex)
        else:
            n = face[quads[f]]
            if smooth.any():
                n[smooth] = _sample(x[smooth], y[smooth], tri[f[smooth]], xy, vertex)
        if not cam.kind:
            eye = -_unit(right[x] + down[y]).astype(np.float32)
        image[y, x] = _shade(_unit(n).astype(np.float32), eye, materials[part])
    image = cv.GaussianBlur(image, (3, 3), .48)
    if edges:
        image = np.hstack((image, _edges(photo, cam.size, ids, data)))
    return _output(image, path)
