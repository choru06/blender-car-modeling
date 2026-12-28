"""Measure the apparent supporting contour of a named volume under a frozen camera.
A sample is a screen-space scanline, not a fixed vertex correspondence. Units are pixels.
"""

import numpy as np
import cv2 as cv
from body_sketch import select, axle_shift, heights
from quality import camera_record, camera_sources, check, file_id, read, reserved_sources


AXES = {
    "side": (0, 2, 1, -1),
    "right": (0, 2, -1, 1),
    "front": (1, 2, -1, -1),
    "rear": (1, 2, 1, 1),
    "top": (0, 1, 1, 1),
}
DIRECTIONS = {"up": (0, -1), "down": (0, 1), "left": (1, -1), "right": (1, 1)}
COLOURS = {
    "paint": (190, 195, 191),
    "glass": (45, 62, 70),
    "rim": (145, 154, 157),
    "rubber": (31, 34, 35),
    "red": (172, 44, 36),
    "lamp": (129, 166, 176),
    "graphite": (58, 64, 65),
    "plastic": (71, 81, 84),
    "chrome": (204, 210, 208),
}


class Camera:
    def __init__(self, settings, dimensions):
        self.kind = settings.get("ortho", "")
        self.size = tuple(integer(n) for n in settings["size"])
        check(len(self.size) == 2 and max(self.size) <= 30000, "Supply view size [width,height]")
        w, h = self.size
        self.pose = settings.get("camera")
        check(bool(self.kind) != bool(self.pose), "Choose an orthographic datum or a registered camera")
        if self.kind:
            check("camera_frame" not in settings, "camera_frame only applies to perspective cameras")
            check(self.kind in AXES, "Use side, right, front, rear or top")
            if "axles" in settings:
                check(self.kind in ("side", "right"), "Axles calibrate the side view only")
                a, b = np.asarray(settings["axles"], float)
                front_h, rear_h = heights(dimensions)
                k = abs(b[0] - a[0]) / dimensions["wheelbase"]
                check(
                    (b[0] - a[0]) * AXES[self.kind][2] > 1
                    and abs(b[1] - a[1] + k * (rear_h - front_h)) < 0.01 * abs(b[0] - a[0]) + 1,
                    "Level the side drawing or use camera registration",
                )
                self.scale = np.array([k, k])
                self.origin = np.array(
                    [
                        0.5 * (a[0] + b[0]),
                        0.5 * (a[1] + b[1] + k * (front_h + rear_h)),
                    ]
                )
            else:
                self.origin = np.asarray(settings.get("origin", [w * 0.5, h * 0.83]), float)
                if "px_per_m" in settings:
                    resolution = settings["px_per_m"]
                else:
                    check(dimensions.get("length", 0) > 0, "Supply px_per_m or vehicle length")
                    resolution = 1000 * w / (dimensions["length"] * 1.1)
                self.scale = (
                    np.broadcast_to(
                        np.asarray(resolution, float),
                        (2,),
                    )
                    / 1000
                )
            check(
                (self.scale > 0).all()
                and self.origin.shape == (2,)
                and np.isfinite([self.origin, self.scale]).all(),
                "Invalid view scale",
            )
            a, b, u, side = AXES[self.kind]
            depth = ({0, 1, 2} - {a, b}).pop()
            self.axes = np.eye(3)[[a, b, depth]] * np.array([u, -1, side])[:, None]
        else:
            obj = self.pose
            check(
                tuple([obj["width"], obj["height"]]) == self.size, "Camera and photograph dimensions differ"
            )
            m = np.array(obj["matrix_world"], float)
            self.origin = np.asarray(obj["principal"], float)
            self.f = float(obj["f_px"])
            check(
                m.shape == (4, 4)
                and np.isfinite(m).all()
                and np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-4)
                and np.linalg.det(m[:3, :3]) > 0
                and np.allclose(m[3], [0.0, 0.0, 0.0, 1.0], atol=1.0e-8, rtol=0)
                and np.isfinite(self.f)
                and self.f > 0
                and self.origin.shape == (2,)
                and np.isfinite(self.origin).all(),
                "Use a rigid right-handed Blender camera and positive focal length",
            )
            dx = axle_shift(dimensions, settings.get("camera_frame", "axles"))
            if dx:
                m = m.copy()
                m[0, 3] += dx * 0.001
                self.pose = dict(obj, matrix_world=m.tolist())
            self.centre = 1000 * m[:3, 3]
            self.axes = m[:3, :3].T * np.array([1, -1, -1])[:, None]

    def project(self, P):
        if self.kind:
            p = P @ self.axes.T
            return p[:, :2] * self.scale + self.origin, p[:, 2]
        p = (P - self.centre) @ self.axes.T
        check(
            (p[:, 2] > 1).all(),
            "A vertex is behind or too close to the camera. Check axes, scale and selection.",
        )
        return p[:, :2] * (self.f / p[:, 2, None]) + self.origin, -p[:, 2]

    def lift(self, uv, depth):
        if self.kind:
            return np.column_stack([(uv - self.origin) / self.scale, depth]) @ self.axes
        return (
            self.centre
            + np.column_stack([(uv - self.origin) * (-depth[:, None] / self.f), -depth]) @ self.axes
        )

    def spec(self):
        if self.kind:
            return dict(
                size=self.size,
                ortho=self.kind,
                origin=self.origin.tolist(),
                px_per_m=(self.scale * 1000).tolist(),
            )
        return dict(size=self.size, camera=self.pose)


def integer(value):
    check(type(value) is int and 1 < value <= 30000, "Expected a positive image size")
    return value


def at_scanlines(uv, z, edges, points, orientation, perspective=False, support=False):
    """Exact extrema of projected triangle edges. Each answer retains its own interpolated depth."""
    axis, sense = DIRECTIONS[orientation]
    scan = points[:, axis]
    value = 1 - axis
    rank = np.argsort(scan)
    pos = scan[rank]
    result = np.full(len(scan), -np.inf)
    depths = np.zeros(len(scan))
    slopes = np.zeros(len(scan))
    ends = np.zeros((len(scan), 2), int)
    fractions = np.zeros(len(scan))
    for first in range(0, len(edges), 120000):
        sides = edges[first : first + 120000]
        u = uv[sides, axis]
        lo, hi = np.minimum(u[:, 0], u[:, 1]), np.maximum(u[:, 0], u[:, 1])
        left = np.searchsorted(pos, lo - 1e-8, side="left")
        right = np.searchsorted(pos, hi + 1e-8, side="right")
        ids = np.flatnonzero((right > left) & (hi - lo > 1.0e-9))
        if not len(ids):
            continue
        count = (right - left)[ids]
        stops = np.cumsum(count)
        for offset in range(0, int(stops[-1]), 200000):
            seq = np.arange(offset, min(stops[-1], offset + 200000))
            which = stops.searchsorted(seq, side="right")
            cur = ids[which]
            site = rank[left[cur] + seq + count[which] - stops[which]]
            i, j = sides[cur].T
            t = (scan[site] - u[cur, 0]) / (u[cur, 1] - u[cur, 0])
            v = (uv[i, value] * (1 - t) + uv[j, value] * t) * sense
            # Prefer the closest surface if projected boundaries coincide.
            dep = 1 / ((1 - t) / z[i] + t / z[j]) if perspective else z[i] * (1 - t) + z[j] * t
            best = np.full(len(scan), -np.inf)
            np.maximum.at(best, site, v)
            first_keep = np.flatnonzero(v == best[site])
            a = site[first_keep]
            best_depth = np.full(len(scan), -np.inf)
            np.maximum.at(best_depth, a, dep[first_keep])
            use = first_keep[
                (dep[first_keep] == best_depth[a])
                & ((best[a] > result[a]) | ((best[a] == result[a]) & (best_depth[a] > depths[a])))
            ]
            k = site[use]
            result[k], depths[k] = v[use], dep[use]
            slopes[k] = (uv[j[use], value] - uv[i[use], value]) / (uv[j[use], axis] - uv[i[use], axis])
            if support:
                ends[k] = sides[cur[use]]
                fractions[k] = t[use] * dep[use] / z[j[use]] if perspective else t[use]
    answer = points.copy()
    answer[:, value] = result * sense
    result = (answer, depths, slopes, np.isfinite(result))
    return (*result, ends, fractions) if support else result


def view_data(name, config, d, base):
    detail = dict(config)
    sources = camera_sources(detail, base, name)
    reserved = False
    held = set()
    im = None
    if "image" in detail:
        from PIL import Image

        p = (base / detail["image"]).resolve(strict=True)
        with Image.open(p) as src:
            check(
                src.getexif().get(274, 1) in (0, 1) and src.width * src.height <= 70000000,
                "Use a reasonably sized, upright image",
            )
            check("size" not in detail or detail["size"] == list(src.size), name + ": photo size changed")
            detail["size"] = list(src.size)
        im = p
    root = base
    if "camera" in detail and isinstance(detail["camera"], str):
        path = base / detail["camera"]
        obj = read(path)
        root = path.parent
        held = reserved_sources(obj, root)
        if "cameras" in obj:
            sources |= camera_sources(obj, root, detail.get("id", name))
            reserved = obj.get("use") in ("held", "check")
        detail["camera"] = camera_record(obj, detail, name)
    if detail.get("camera"):
        sources |= camera_sources(detail["camera"], root, detail.get("id", name))
        reserved |= detail["camera"].get("use") in ("held", "check")
        check(not reserved or detail.get("use") == "check", f"{name}: choose a working camera")
        detail.setdefault("size", [detail["camera"]["width"], detail["camera"]["height"]])
    cam = Camera(detail, d)
    if not cam.kind:
        sources.add(("pose", tuple(np.asarray(detail["camera"]["matrix_world"])[:3, 3].round(6))))
    cam.sources = sources
    cam.reserved = held
    return cam, im


class _Features(list):
    """Keep each side-dependent selection next to its frozen image measurements."""

    def __init__(self):
        super().__init__()
        self.sides = {}


def _edges(model, target, omit, side):
    ok = select(model, target) & ~select(model, omit)
    tri = model["tri"][ok[model["part"]]]
    if side != "both":
        tri = tri[model["points"][tri, 1].mean(1) * (-1 if side == "left" else 1) > 0.0]
    edges = np.vstack((tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]))
    if len(edges) < 4000000:
        # A scalar index avoids lexicographic row sorts for every repeated measure.
        span = len(model["points"])
        code = np.minimum(edges[:, 0], edges[:, 1]).astype(np.int64) * span
        code += np.maximum(edges[:, 0], edges[:, 1])
        code = np.unique(code)
        edges = np.column_stack((code // span, code % span))
    return edges


def reselect(model, cases):
    """Refresh side filters after a centre crossing. Keep cameras, marks and common edge pools."""
    pools, out = {}, []
    for view, cam, im, usage, features in cases:
        result = list(features)
        for i, selection in getattr(features, "sides", {}).items():
            label, direction, pts, original, tol, weight = features[i]
            key = id(original)
            if key not in pools:
                pools[key] = _edges(model, *selection)
            result[i] = (label, direction, pts, pools[key], tol, weight)
        out.append((view, cam, im, usage, result))
    return out


def prepare(model, specs, d, base, *, images=None):
    cases = []
    pools = {}
    stamps = {}
    setups = {}
    for view, v in specs.items():
        check(isinstance(view, str) and view and len(view) <= 48, "Name each view")
        cam, im = view_data(view, v, d, base)
        usage = v.get("use", "guide")
        check(usage in ("guide", "check"), "use must be guide or check")
        check(
            set(v)
            <= {
                "id",
                "size",
                "image",
                "sha256",
                "camera",
                "camera_frame",
                "ortho",
                "origin",
                "px_per_m",
                "axles",
                "use",
                "features",
                "note",
            },
            "Unknown camera or view option",
        )
        stamp = file_id(im) if im else None
        if "sha256" in v:
            check(stamp and stamp == v["sha256"], f"{view}: input photo differs from the marked image")
        if stamp:
            cam.sources.add(("photo", stamp))
        if images:
            cam.sources.update(camera_sources({"images": images}, base, view))
        for source in cam.reserved:
            check(stamps.setdefault(source, "check") == "check", f"{view}: choose independent check evidence")
        for source in cam.sources:
            check(
                stamps.setdefault(source, usage) == usage,
                (f"{view}: the same image cannot be both guide and check" if source[0] == "photo"
                 else f"{view}: choose an independent check camera"),
            )
        # Cropping, changing magnification or renaming a camera does not create a new view.
        setup = (
            ("ortho", cam.kind)
            if cam.kind
            else ("persp", *np.round(cam.centre, 3), *np.round(cam.axes.ravel(), 7))
        )
        check(setups.setdefault(setup, usage) == usage, f"{view}: choose an independent check camera")
        feats = _Features()
        for label, entry in v.get("features", {}).items():
            check(isinstance(label, str) and label and len(label) <= 80, "Use short feature names")
            check(
                set(entry)
                <= {"edge", "parts", "except", "mark", "mm", "per_1000", "importance", "note", "side"}
                and entry.get("edge") in DIRECTIONS,
                f"{label}: check edge, mark and parts",
            )
            pts = np.asarray(entry["mark"], float)
            check(
                pts.ndim == 2
                and pts.shape[1] == 2
                and np.isfinite(pts).all()
                and 0 < len(pts) <= 512
                and (pts >= 0).all()
                and (pts < np.asarray(cam.size)).all(),
                label + ": mark points must be visible pixels",
            )
            target = entry.get("parts", "*")
            side = entry.get("side", "both")
            check(side in ("left", "right", "both"), "side must be left, right or both")
            selection = (target, entry.get("except", []), side)
            if side != "both":
                feats.sides[len(feats)] = selection
            key = repr(selection)
            if key not in pools:
                pools[key] = _edges(model, *selection)
            check(not ("mm" in entry and "per_1000" in entry), label + ": supply one tolerance only")
            unit = float(entry.get("per_1000", 0))
            tol = unit * cam.size[0] / 1000
            if "mm" in entry:
                check(bool(cam.kind), "Use per_1000 for a perspective view, never mm")
                tol = cam.scale[1 - DIRECTIONS[entry["edge"]][0]] * float(entry["mm"])
            check(
                tol >= 0 and 0 < float(entry.get("importance", 1)) <= 1000,
                "Use positive feature importance and nonnegative limits",
            )
            feats.append((label, entry["edge"], pts, pools[key], tol, float(entry.get("importance", 1))))
        cases.append((view, cam, im, usage, feats))
    return cases


def scans(uv, z, features, perspective):
    batches = {}
    for index, (_, direction, marks, edges, *_) in enumerate(features):
        batches.setdefault((direction, id(edges)), []).append((index, marks, edges))
    parts = {}
    for (direction, _), items in batches.items():
        marks = np.concatenate([v[1] for v in items])
        measured = at_scanlines(uv, z, items[0][2], marks, direction, perspective, True)
        i = 0
        for index, ps, _ in items:
            parts[index] = tuple(v[i : i + len(ps)] for v in measured)
            i += len(ps)
    return [parts[k] for k in range(len(features))]


def evaluate(P, cases):
    rows = []
    for view, cam, _, usage, features in cases:
        uv, z = cam.project(P)
        for (label, direction, marks, edges, tol, w), sample in zip(
            features, scans(uv, z, features, not cam.kind)
        ):
            hits, depth, slope, ok, ends, fraction = sample
            j = 1 - DIRECTIONS[direction][0]
            err = (hits[:, j] - marks[:, j])[ok]
            pix = 1000 / cam.size[0]
            info = dict(
                view=view,
                feature=label,
                use=usage,
                edge=direction,
                samples=len(marks),
                missed=int((~ok).sum()),
            )
            world = cam.lift(hits[ok], depth[ok])
            if len(err):
                worst = int(np.argmax(abs(err)))
                change = float(-err[worst])
                step = (["left", "right"] if j == 0 else ["up", "down"])[int(change >= 0)]
                info.update(
                    p50=round(float(np.median(abs(err))) * pix, 3),
                    p95=round(float(np.percentile(abs(err), 95)) * pix, 3),
                    peak=round(float(abs(change)) * pix, 3),
                    sense=step,
                    near_mm=np.round(world[worst], 1).tolist(),
                    target=marks[ok][worst].tolist(),
                    seen=np.round(hits[ok][worst], 2).tolist(),
                )
                if cam.kind:
                    info["shift_mm"] = round(float(abs(change) / cam.scale[j]), 1)
            if tol > 0:
                info["budget"] = round(tol * pix, 4)
            info["state"] = (
                "MISSING"
                if not ok.all()
                else ("MEASURED" if not tol else "OUTSIDE" if np.max(abs(err)) > tol + 1e-7 else "IN_BUDGET")
            )
            rows.append(
                dict(
                    info=info,
                    cam=cam,
                    marks=marks,
                    ok=ok,
                    hit=hits,
                    slope=slope[ok],
                    err=err,
                    ends=ends[ok],
                    fraction=fraction[ok],
                    j=j,
                    xyz=world,
                    weight=w,
                    tol=tol,
                )
            )
    return rows


def scores(rows):
    info = {}
    for use in ("guide", "check"):
        selected = [r for r in rows if r["info"]["use"] == use]
        data = [np.abs(r["err"]) * 1000 / r["cam"].size[0] for r in selected if len(r["err"])]
        if not selected:
            continue
        k = info[use] = dict(
            missing=sum(r["info"]["missed"] for r in selected),
            groups=len(selected),
            outside=sum(r["info"]["state"] == "OUTSIDE" for r in selected),
        )
        if data:
            e = np.concatenate(data)
            k.update(
                n=len(e),
                p50=round(float(np.median(e)), 3),
                p95=round(float(np.percentile(e, 95)), 3),
                worst=round(float(e.max()), 3),
            )
    return info


def palette(model):
    return np.asarray([COLOURS.get(k, (150, 157, 157)) for k in model["materials"]], float)[:, ::-1]


def pixel_grid(size, width):
    """Use the two actual resize factors after rounding a rectangular image to whole pixels."""
    w, h = size
    height = round(h * width / w)
    return height, np.array([width / w, height / h])


def preview(model, cam, width, mask_only=False):
    from preview_raster import visible

    h, scale = pixel_grid(cam.size, width)
    check(16 <= h <= 3000, "Use a landscape or portrait view")
    P, T = model["points"], model["tri"]
    uv, z = cam.project(P)
    size = (width, h)
    ids = visible((uv + 0.5) * scale - 0.5, z if cam.kind else -1 / z, T, size)
    vis = ids >= 0
    if mask_only:
        return vis, ids
    image = np.empty((h, width, 3), np.uint8)
    image[:] = (224, 228, 227)
    a, b, c = P[T].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    normals /= np.maximum(1.0e-9, np.linalg.norm(normals, axis=1, keepdims=True))
    l = 0.60 + 0.32 * np.maximum(0, normals[:, 2]) + 0.18 * np.abs(normals @ cam.axes[2])
    # Quantize once per triangle and bound temporary gathers even on a 4K guide.
    shade = np.clip(palette(model)[model["part"]] * l[:, None], 0, 255).astype(np.uint8)
    step = max(1, 65536 // width)
    for first in range(0, h, step):
        rows = slice(first, first + step)
        hit = vis[rows]
        image[rows][hit] = shade[ids[rows][hit]]
    return image, ids


def sheet(model, cases, rows, dst, width):
    board = []
    for ind, (name, cam, photo, use, features) in enumerate(cases):
        m, ids = preview(model, cam, width)
        _, scale = pixel_grid(cam.size, width)
        has_photo = photo is not None
        if has_photo:
            src = cv.imread(str(photo))
            check(src is not None, f"Cannot read {name}")
            photo = cv.resize(src, (width, len(m)), interpolation=cv.INTER_AREA)
        else:
            photo = m.copy()
        hits = ids >= 0
        contour = cv.morphologyEx(hits.astype(np.uint8), cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        photo[contour > 0] = (206, 145, 10)
        for r in [item for item in rows if item["info"]["view"] == name]:
            for j, aim in enumerate(r["marks"]):
                q = tuple(np.round((aim + 0.5) * scale - 0.5).astype(int))
                if r["ok"][j]:
                    got = tuple(np.round((r["hit"][j] + 0.5) * scale - 0.5).astype(int))
                    cv.line(photo, q, got, (38, 64, 228), 2, cv.LINE_AA)
                    cv.circle(photo, got, 3, (240, 169, 30), -1, cv.LINE_AA)
                    cv.circle(m, got, 2, (16, 89, 176), -1, cv.LINE_AA)
                cv.circle(photo, q, 3, (44, 230, 254) if r["ok"][j] else (20, 15, 244), -1, cv.LINE_AA)
        row = np.hstack([photo, m]) if features or has_photo else m
        stripe = np.full((34, row.shape[1], 3), (46, 39, 26), np.uint8)
        text = f"{ind + 1:02d}    {name.encode('ascii', 'replace').decode()[:34]}    /    {use.upper()}"
        cv.putText(stripe, text, (15, 23), cv.FONT_HERSHEY_SIMPLEX, 0.53, (235, 242, 239), 1, cv.LINE_AA)
        out = np.vstack([stripe, row])
        fn = f"view-{ind + 1:02d}.jpg"
        check(cv.imwrite(str(dst / fn), out, [cv.IMWRITE_JPEG_QUALITY, 94]), "Could not write image")
        board.append((fn, out))
    if board:
        W = max(im.shape[1] for _, im in board)
        dims = [
            cv.copyMakeBorder(im, 0, 0, 0, W - im.shape[1], cv.BORDER_CONSTANT, value=(38, 39, 34))
            for _, im in board[:5]
        ]
        main = np.vstack(dims)
        factor = min(1.0, 1500 / W, 1600 / len(main))
        cv.imwrite(
            str(dst / "board.jpg"), cv.resize(main, None, fx=factor, fy=factor, interpolation=cv.INTER_AREA)
        )
    return [n for n, _ in board]
