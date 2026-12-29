"""Sparse metric proposals from calibrated photos. No image I/O or camera refitting."""

from pathlib import Path

import numpy as np

from car_tools import Shots
from quality import array, camera_record, camera_sources, check, intersect, read, reserved_sources


def _camera(raw, frame, dims, width):
    check(frame in ("bounds", "axles"), "camera_frame must be bounds or axles")
    m = array(raw["matrix_world"], (4, 4), "matrix_world").copy()
    if frame == "bounds":
        # Same shift as body_sketch.axle_shift without importing SciPy in Blender.
        keys = ("length", "wheelbase", "front")
        check(
            isinstance(dims, dict) and all(k in dims for k in keys),
            "bounds needs dimensions with length, wheelbase and front in mm",
        )
        length, wheelbase, front = array([dims[k] for k in keys], (3,), "dimensions")
        check(length >= wheelbase + front and wheelbase > 0 and front >= 0, "Invalid axle dimensions")
        m[0, 3] += ((length - wheelbase) / 2 - front) / 1000
    w, h, f = raw["width"], raw["height"], raw["f_px"]
    check(
        all(type(x) is int and x > 0 for x in (w, h)) and np.isfinite(f) and f > 0,
        "Invalid camera size or lens",
    )
    p = array(raw.get("principal", [w / 2, h / 2]), (2,), "principal")
    s = width / w if width else 1.0
    return dict(
        raw,
        matrix_world=m.tolist(),
        camera_frame="axles",
        width=width or w,
        height=max(1, round(h * s)),
        f_px=f * s,
        principal=((p + 0.5) * s - 0.5).tolist(),
    )


def _noise(noise_px):
    check(
        type(noise_px) in (float, int) and np.isfinite(noise_px) and noise_px > 0,
        "Use positive finite noise_px in displayed pixels",
    )


def _skip(reason, **info):
    return None, {"sigma_mm": None, **info, "warning": reason}


def _proposal(xyz_mm, info):
    info["sigma_mm"] = float(info["sigma_mm"])
    if info["angle_deg"] < 1 or info["sigma_mm"] > 100:
        return _skip("Weak depth. Use a wider crossing or a sharper trace", **info)
    return xyz_mm, info


class Guides(Shots):
    """Shots in one displayed pixel frame and axle-centred mm. See references/photo-guides.md."""

    def __init__(self, request, *, width=None, camera_frame="axles", dimensions=None):
        check(width is None or type(width) is int and width > 0, "Use a positive integer width")
        check(camera_frame in ("bounds", "axles"), "camera_frame must be bounds or axles")
        path = None if isinstance(request, dict) else Path(request)
        data = read(path) if path else request
        check(isinstance(data, dict), "Supply a camera dictionary or request file")
        views = data.get("views", data.get("cameras", data))
        check(isinstance(views, dict) and views, "Supply calibrated camera views")
        if "matrix_world" in views:
            views = {"camera": views}
        dims = data.get("dimensions", {}) if dimensions is None else dimensions
        default = data.get("camera_frame", camera_frame)
        cameras, files = {}, {}
        self._observations = {}
        self._reserved = set()
        root = path.parent if path else Path.cwd()
        for key, view in views.items():
            check(isinstance(view, dict), f"{key}: supply a camera or view object")
            raw = view.get("camera", view)
            identities = camera_sources(view, root, key)
            if views is not data:
                identities |= camera_sources(data, root, key)
            reserved = view.get("use", "guide") != "guide"
            if views is not data:
                reserved |= data.get("use") in ("held", "check")
            if isinstance(raw, (str, Path)):
                source = root / raw
                if source not in files:
                    files[source] = read(source)
                    self._reserved.update(reserved_sources(files[source], source.parent))
                obj = files[source]
                raw = camera_record(obj, view, key)
                if "cameras" in obj:
                    identities |= camera_sources(obj, source.parent, view.get("id", key))
                    reserved |= obj.get("use", "guide") != "guide"
                identities |= camera_sources(raw, source.parent, view.get("id", key))
            elif isinstance(raw, dict):
                identities |= camera_sources(raw, root, key)
            check(isinstance(raw, dict) and "matrix_world" in raw, f"{key}: need a calibrated pinhole camera")
            frame = view.get("camera_frame", raw.get("camera_frame", default))
            cameras[key] = _camera(raw, frame, dims, width)
            centre = tuple(np.asarray(cameras[key]["matrix_world"])[:3, 3].round(6))
            identities.add(("centre", centre))
            identities.add(("pose", tuple(np.asarray(raw["matrix_world"])[:3, 3].round(6))))
            self._observations[key] = identities
            if reserved or raw.get("use", "guide") != "guide":
                self._reserved.update(identities)
        super().__init__({"cameras": cameras})

    def pairs(self, views, point_mm, **options):
        """Shortlist working views for one physical point, with local ray angles."""
        from view_pairs import pairs

        return pairs(self, views, point_mm, **options)

    def _working(self, keys):
        used = set()
        for key in keys:
            check(key in self.cameras and not self._observations[key] & self._reserved, "Choose working cameras")
            check(not self._observations[key] & used, "Repeated working photo or camera centre")
            used.update(self._observations[key])

    def tie(self, pixels, noise_px=1.0):
        """Use the same working-view identities for individual ties and landmark columns."""
        _noise(noise_px)
        self._working(pixels)
        return super().tie(pixels, noise_px)

    def on(self, view, pixels, *, x=None, y=None, z=None):
        self._working([view])
        return super().on(view, pixels, x=x, y=y, z=z)

    def anchors(self, pixels, *, noise_px=1.0):
        """Triangulate matching landmark columns. Return one (xyz_mm or None, diagnostics) per row."""
        _noise(noise_px)
        check(isinstance(pixels, dict) and len(pixels) >= 2, "Use two or more working views")
        count = None
        self._working(pixels)
        for marks in pixels.values():
            check(isinstance(marks, (tuple, list)) or isinstance(marks, np.ndarray) and marks.ndim > 0,
                  "Use lists of clicks")
            count = len(marks) if count is None else count
            check(0 < len(marks) == count, "Give all views the same number of clicks. Use None for hidden points")
        results = []
        for i in range(count):
            row = {}
            for name, values in pixels.items():
                if values[i] is None:
                    continue
                point = array(values[i], (2,), "click")
                c = self.cameras[name]
                check((point >= 0).all() and (point < [c["width"], c["height"]]).all(),
                      f"{name}: click {i} outside image")
                row[name] = point
            if len(row) < 2:
                results.append(_skip("Need two visible observations"))
                continue
            try:
                xyz, info = self.tie(row, noise_px=noise_px)
            except ValueError as exc:
                results.append(_skip(str(exc)))
                continue
            if max(info["errors_px"].values()) > 3 * noise_px:
                results.append(_skip("Check landmark identity or camera", errors_px=info["errors_px"]))
            else:
                results.append(_proposal(xyz, info))
        return results

    def pick(self, view, pixels, sheet, *, noise_px=1.0):
        """Place displayed clicks on one open H x W array of axle-mm stations."""
        from photo_pick import pick

        _noise(noise_px)
        self._working([view])
        return pick(self.P[view], pixels, sheet, noise_px)

    def pair(self, view, point, mate, noise_px=1.0):
        """Return (first XYZ mm, diagnostics) for physical mirror mates or (None, warning info)."""
        _noise(noise_px)
        self._working([view])
        a, b = array([point, mate], (2, 2), "mirror clicks")
        P = self.P[view]
        if abs(self.cameras[view]["matrix_world"][1][3]) < 1e-9:
            return _skip("Unobservable depth. Camera is on Y=0")
        if np.linalg.norm(a - b) <= 2 * noise_px:
            return _skip("Mirror clicks are indistinguishable at this noise")
        # Reflect the world Y column, never flip image pixels or build a left-handed camera pose.
        try:
            xyz, info = intersect({"point": P, "mate": P * [1, -1, 1, 1]}, {"point": a, "mate": b}, noise_px)
        except ValueError as exc:
            return _skip(str(exc))
        if np.linalg.norm(list(info["errors_px"].values())) > 3 * noise_px:
            del info["sigma_mm"]
            return _skip("Clicks disagree with bilateral symmetry", **info)
        return _proposal(xyz * 1000, info)

    def follow(self, view, points, other_view, polyline, noise_px=1.0):
        """One proposal per source click on the same physical seam. Never use apparent contours."""
        return self._follow(view, points, other_view, polyline, noise_px, False)

    def mirror_trace(self, view, points, opposite, noise_px=1.0):
        """Trace a bilateral feature in one view. Each result is conditional on exact symmetry."""
        return self._follow(view, points, view, opposite, noise_px, True)

    def _follow(self, view, points, other_view, polyline, noise_px, mirror):
        _noise(noise_px)
        self._working(dict.fromkeys((view, other_view)))
        clicks = array(points, (None, 2), "source clicks")
        path = array(polyline, (None, 2), "target polyline")
        edges = np.diff(path, axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        check(
            len(clicks) and len(edges) and (lengths > 1e-8).all(), "Use clicks and distinct segment endpoints"
        )
        A, B = self.P[view], self.P[other_view]
        ca, cb = (np.asarray(self.cameras[k]["matrix_world"])[:3, 3] for k in (view, other_view))
        if mirror:
            cam = self.cameras[view]
            for xy in (clicks, path):
                check((xy >= 0).all() and (xy < [cam["width"], cam["height"]]).all(),
                      "Choose visible points on the two physical edges")
            B = B * [1., -1., 1., 1.]
            cb = cb * [1., -1., 1.]
        if np.linalg.norm(ca - cb) < 1e-9:
            return [_skip("Unobservable depth. Same camera centre") for _ in clicks]
        # Project the source centre and each source ray direction into the second photo.
        e = B[:, :3] @ (ca - cb)
        F = np.cross(e, (B[:, :3] @ np.linalg.inv(A[:, :3])).T).T
        lines = np.c_[clicks, np.ones(len(clicks))] @ F.T
        # A noisy source click also moves the epipolar line at each target vertex.
        motion = np.linalg.norm(path @ F[:2, :2] + F[2, :2], axis=1)
        min_norm = 2 * noise_px * np.linalg.norm(F[:2, :2])
        result = []
        for uv, line in zip(clicks, lines):
            norm = np.linalg.norm(line[:2])
            if norm <= min_norm:
                result.append(_skip("Unstable epipolar line near the epipole"))
                continue
            d = (path @ line[:2] + line[2]) / norm
            d[np.abs(d) < 1e-7] = 0
            near = np.abs(d) <= 2 * noise_px * np.hypot(1, motion / norm)
            xyz, info = self._crossing(A, uv, B, path, edges, lengths, d, near, noise_px)
            if mirror and xyz is not None and np.linalg.norm(uv - info["match_px"]) <= 2 * noise_px:
                xyz, info = _skip("Mirror edges are indistinguishable at this noise")
            result.append((xyz, info))
        if mirror:
            for _, info in result:
                info["assumption"] = "bilateral symmetry"
        return result

    @staticmethod
    def _crossing(A, uv, B, path, edges, lengths, d, near, noise):
        products = d[:-1] * d[1:]
        hits = np.flatnonzero(products <= 0)
        if not len(hits):
            return _skip("No epipolar crossing on the traced span")
        # Count a shared vertex once, retaining both tangents for uncertainty.
        if np.any((d[:-1] == 0) & (d[1:] == 0)):
            return _skip("Tangent. Segment lies on the epipolar line")
        count = int(np.count_nonzero(products < 0) + np.count_nonzero(d == 0))
        if count > 1:
            return _skip("Ambiguous crossings. Split at known landmarks", matches=count)
        i = int(hits[0])
        if len(hits) == 2 and d[i] * d[i + 2] > 0:
            return _skip("Tangent. Polyline turns back at the epipolar line")
        slope = np.diff(d)
        if (
            np.any(near[1:-1] & (slope[:-1] * slope[1:] <= 0))
            or (near[0] and d[0] * slope[0] > 0)
            or (near[-1] and d[-1] * slope[-1] < 0)
        ):
            return _skip("Ambiguous within click noise. Isolate the physical span")
        sin = np.min(np.abs(slope[hits]) / lengths[hits])
        angle = float(np.degrees(np.arcsin(min(1.0, sin))))
        if angle < 5:
            return _skip("Nearly tangent epipolar crossing", crossing_deg=angle)
        xy = path[i] + edges[i] * (d[i] / (d[i] - d[i + 1]))
        detail = dict(match_px=xy.tolist(), segment=i, crossing_deg=angle)
        try:
            xyz, info = intersect({"a": A, "b": B}, {"a": uv, "b": xy}, noise)
            xyz *= 1000
        except ValueError as exc:
            return _skip(str(exc), **detail)
        # A line supplies one scalar constraint. Treating xy as a second click
        # would badly understate depth uncertainty near a grazing intersection.
        jac = []
        for P, pixel in ((A, uv), (B, xy)):
            depth = P[2, :3] @ (xyz / 1000) + P[2, 3]
            jac.append((P[:2, :3] - pixel[:, None] * P[2, :3]) / depth)
        normals = edges[hits, ::-1] * [-1, 1] / lengths[hits, None]
        s = min(np.linalg.svd(np.vstack([jac[0], row]), compute_uv=False)[-1] for row in normals @ jac[1])
        if s <= 1e-9:
            return _skip("Unobservable depth along trace", **detail)
        return _proposal(xyz, dict(detail, angle_deg=info["angle_deg"], sigma_mm=1000 * noise / s))
