"""A contact sheet for arbitrary authored Blender meshes. No live layout required."""

import json

import cv2 as cv
import numpy as np

import mesh_quality
from preview_raster import visible
from quality import check, read, write, projection, project


def geometry(path):
    items = []
    with np.load(path, allow_pickle=False) as z:
        for i, row in enumerate(json.loads(z["objects"].item())):
            prefix = str(i) + "_"
            items.append((row, {k[len(prefix) :]: z[k] for k in z.files if k.startswith(prefix)}))
    return items


def joined(items, cage):
    vertices, triangles, face_ids, normals = [], [], [], []
    offset = first = 0
    for row, data in items:
        if cage:
            if "base" not in data:
                continue
            p, t = data["base"], data["base_tri"]
            face_ids.append(data["face"] + first)
            first += row["faces"]
            for R in data.get("reflections", ()):
                vertices.append(p @ R[:3, :3].T + R[:3, 3])
                triangles.append(t + offset)
                offset += len(p)
                face_ids.append(data["face"] + first)
                first += row["faces"]
        else:
            p, t = data["points"], data["tri"]
            normals.append(data["normal"])
        vertices.append(p)
        triangles.append(t + offset)
        offset += len(p)
    if not vertices:
        return None
    return np.vstack(vertices), np.vstack(triangles), np.concatenate(face_ids if cage else normals)


def frame(view, X, size, cameras):
    w, h = size
    half = view.get("half")
    check(half in (None, "left", "right"), "half accepts left or right")
    clip = {None: 0, "left": -1, "right": 1}[half]
    if "photo" in view:
        key = view["photo"]
        check(key in cameras, f"Missing camera {key}")
        c = cameras[key]
        rect = np.asarray(view.get("box_px", [0, 0, c["width"], c["height"]]), float)
        lo, hi = rect[:2], rect[2:]
        check(np.all(lo >= 0) and np.all(hi > lo) and np.all(hi <= [c["width"], c["height"]]), "Invalid box_px")
        k = min(w / (hi - lo)[0], h / (hi - lo)[1])
        M = np.asarray(c["matrix_world"])
        axes = M[:3, :3]
        eye = M[:3, 3] * 1000
        P = projection(c)
        centre = (lo + hi) / 2

        def uv(points):
            return (project(P, points / 1000) - centre) * k + [w / 2, h / 2], (points - eye) @ axes[:, 2]

        uv.eye = eye
        uv.half = clip
        warp = np.array([[k, 0, w / 2 - k * centre[0]], [0, k, h / 2 - k * centre[1]]])
        return uv, axes, warp
    az, el = np.radians(view.get("from", [225, 14]))
    back = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
    right = np.array([-np.sin(az), np.cos(az), 0])
    axes = np.stack([right, np.cross(back, right), back], 1)
    bounds = X @ axes
    centre = np.asarray(view["at_mm"]) @ axes if "at_mm" in view else (bounds.max(0) + bounds.min(0)) / 2
    k = (
        h / (2 * view["half_mm"])
        if view.get("half_mm")
        else 0.92 * min(np.array([w, h]) / np.maximum(np.ptp(bounds[:, :2], 0), 1))
    )
    check(k > 0, "half_mm must be positive")

    def uv(points):
        loc = points @ axes - centre
        return loc[:, :2] * [k, -k] + [w / 2, h / 2], loc[:, 2]

    uv.half = clip
    return uv, axes, None


def raster(p, tri, camera, size):
    uv, depth = camera(p)
    z = -1 / depth if hasattr(camera, "eye") else depth
    side = p[:, 1] * camera.half if getattr(camera, "half", 0) else None
    return uv, z, visible(uv, z, tri, size, side)


def fields(mesh, camera, axes, size, angle):
    P, T, N = mesh
    xy, z, ids = raster(P, T, camera, size)
    y, x = np.nonzero(ids >= 0)
    check(len(x), "No geometry in this view. Check centre, scale or camera.")
    flat = np.full((*ids.shape, 3), [40, 35, 31], np.uint8)
    stripe = flat.copy()
    for start in range(0, len(x), 50000):
        u, v = x[start : start + 50000], y[start : start + 50000]
        f = ids[v, u]
        a, b, c = xy[T[f]].transpose(1, 0, 2)
        d = b - a
        e = c - a
        p = np.c_[u, v] - a
        cross = lambda a, b: a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        det = cross(d, e)
        det[np.abs(det) < 1e-10] = 1e-10
        r, s = cross(p, e) / det, cross(d, p) / det
        weights = np.clip(np.c_[1 - r - s, r, s], 0, 1)
        if hasattr(camera, "eye"):
            weights *= z[T[f]]
            weights /= weights.sum(1, keepdims=True)
        n = np.einsum("ij,ijk->ik", weights, N[f]) @ axes
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        a = np.radians(angle)
        light = np.array([np.cos(a), np.sin(a), 0.0])
        if hasattr(camera, "eye"):
            eye = (camera.eye - np.einsum("ij,ijk->ik", weights, P[T[f]])) @ axes
            eye /= np.maximum(np.linalg.norm(eye, axis=1, keepdims=True), 1e-9)
            refl = 2 * np.sum(n * eye, axis=1) * (n @ light) - eye @ light
        else:
            refl = 2 * n[:, 2] * (n @ light)
        lit = 0.23 + 0.62 * np.abs(n @ [-0.30, 0.66, 0.68]) + 0.12 * np.abs(n[:, 2]) ** 6
        flat[v, u] = np.clip(lit[:, None] * [223, 216, 204], 0, 255)
        stripe[v, u] = ((0.49 + 0.4 * np.tanh(4 * np.sin(33 * refl)))[:, None] * [248, 240, 228]).astype(
            np.uint8
        )
    return flat, stripe, (ids >= 0).astype(np.uint8)


def wire(raw, camera, axes, size):
    w, h = size
    out = np.full((h, w, 3), [235, 236, 233], np.uint8)
    if raw is None:
        return out
    P, T, face = raw
    _, _, ids = raster(P, T, camera, size)
    valid = ids >= 0
    a, b, c = P[T[ids[valid]]].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    k = np.abs(n @ axes[:, 2]) / np.maximum(1e-12, np.linalg.norm(n, axis=1))
    out[valid] = np.minimum(255, (0.58 + 0.38 * k)[:, None] * [206, 192, 179])
    label = np.where(valid, face[np.maximum(0, ids)], -1)
    edge = np.zeros_like(valid)
    edge[:, 1:] |= label[:, 1:] != label[:, :-1]
    edge[1:, :] |= label[1:, :] != label[:-1, :]
    out[edge] = [47, 38, 32]
    return out


def title(im, text):
    out = cv.copyMakeBorder(im, 30, 0, 0, 0, cv.BORDER_CONSTANT, value=(40, 35, 31))
    cv.putText(out, text[:75], (10, 20), cv.FONT_HERSHEY_SIMPLEX, 0.48, (234, 237, 233), 1, cv.LINE_AA)
    return out


def diagnose(items):
    issues = []
    for row, data in items:
        if not row.get("quads"):
            continue
        # Preserve original Blender face and vertex IDs for local edits.
        q = data["quads"]
        ids, index = np.unique(q.ravel(), return_inverse=True)
        mapping = np.full(len(data["base"]), -1)
        mapping[ids] = np.arange(len(ids))
        sharp = mapping[data["sharp"]]
        audit = mesh_quality.analyse(
            data["base"][ids], index.reshape(-1, 4), [row["name"]] * len(q), sharp[(sharp >= 0).all(1)]
        )
        row["quad_region"] = {k: v for k, v in audit.items() if k != "issues"}
        for issue in audit["issues"]:
            for sample in issue.get("samples", []):
                sample["face"] = int(data["quad_ids"][sample["face"]])
                if "vertex" in sample:
                    sample["vertex"] = int(ids[sample["vertex"]])
            if row["quads"] < row["faces"] and issue["code"] == "SPLIT_FAN":
                issue["severity"] = "REVIEW"
                issue["action"] = "Check adjoining non-quads before deciding whether the vertex fan is split."
            issues.append(issue)
    return sorted(issues, key=lambda i: (i["severity"] != "FAIL", -i.get("count", 1)))


def run(src, dst, blend, background):
    spec = read(src)
    allowed = {"objects", "exclude", "snapshot", "views", "width", "rig", "angle", "topology"}
    check(set(spec) <= allowed, "focus uses " + ", ".join(sorted(allowed)))
    check(bool(blend) != bool(spec.get("snapshot")), "Supply --blend or snapshot")
    keep = dst / "focus.npz"
    if blend:
        background("focus_capture.py", [src, dst], blend)
    else:
        check(not ({"objects", "exclude"} & set(spec)), "Select objects at capture time")
        keep = src.parent / spec["snapshot"]
    items = geometry(keep)
    issues = diagnose(items) if spec.get("topology", True) else []
    raw, model = joined(items, True), joined(items, False)
    W = int(spec.get("width", 550))
    check(200 <= W <= 2048, "width per pane is 200 to 2048")
    H = round(0.66 * W)
    size = (W, H)
    rig = (src.parent / spec["rig"]).resolve() if spec.get("rig") else None
    request = read(rig) if rig else {}
    views = spec.get("views", [{"from": [225, 14]}, {"from": [318, 12]}])
    check(isinstance(views, list) and views, "Give at least one view")
    pictures = []
    for i, view in enumerate(views, 1):
        check(
            set(view) <= {"from", "at_mm", "half_mm", "photo", "box_px", "half"},
            "Use from, at_mm and half_mm or photo and box_px, optional half",
        )
        camera, axes, warp = frame(view, model[0], size, request.get("cameras", {}))
        plain, zebra, mask = fields(model, camera, axes, size, float(spec.get("angle", 25)))
        cv.imencode(".png", mask * 255)[1].tofile(dst / f"mask-{i}.png")
        panels = [
            title(wire(raw, camera, axes, size), "01   /   ORIGINAL CAGE"),
            title(plain, "02   /   EVALUATED"),
            title(zebra, "03   /   STRIPES"),
        ]
        if warp is not None:
            name = view["photo"]
            if name in request.get("images", {}):
                im = cv.imdecode(np.fromfile(rig.parent / request["images"][name], np.uint8), cv.IMREAD_COLOR)
                cam = request["cameras"][name]
                check(
                    im is not None and im.shape[:2] == (cam["height"], cam["width"]), f"{name}: frame mismatch"
                )
                im = cv.warpAffine(im, warp, size)
                cv.drawContours(
                    im,
                    cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0],
                    -1,
                    (40, 185, 255),
                    1,
                    cv.LINE_AA,
                )
                panels.insert(0, title(im, "00   /   REFERENCE + OUTLINE"))
        file = f"view-{i}.jpg"
        cv.imencode(".jpg", np.hstack(panels), [cv.IMWRITE_JPEG_QUALITY, 94])[1].tofile(dst / file)
        pictures.append(file)
    objects = [r for r, _ in items]
    spans = np.ptp(model[0].astype(float), axis=0).round(1).tolist()
    first = []
    for r in issues[:3]:
        f = (r.get("samples") or [{}])[0].get("face", "?")
        first.append(f"{r['where']} / face {f} / {r['code']}")
    status = "FAIL" if any(r["severity"] == "FAIL" for r in issues) else "REVIEW" if issues else "INFO"
    summary = dict(objects=len(objects), size_mm=spans, first=first, look_at=pictures)
    report = dict(
        status=status,
        scope="Active view layer. Source mesh faces, viewport evaluated surface and shading normals. Inspect visually.",
        objects=objects,
        issues=issues,
        views=views,
        brief=summary,
    )
    write(dst / "report.json", report)
    return report
