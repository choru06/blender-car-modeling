"""Working-photo observations from rough strokes. Independent of the current mesh."""

from collections import Counter
from copy import copy
from dataclasses import dataclass
import hashlib
import json

import cv2 as cv
import numpy as np

from mesh_study import _output
from quality import array, check, file_id
from shape_view import DIRECTIONS, pixel_grid
import stroke_pixels


def _camera_id(cam):
    return json.dumps(cam.spec(), sort_keys=True, separators=(",", ":"))


def _frame(study, view):
    check(isinstance(view, str) and view in study._views and study._views[view].get("use") != "check",
          "Choose a working camera")
    _, cam, path, _, _ = study._guides({view})[0]
    check(path is not None, "Give the working view an image path")
    check(max(cam.size) < 32767, "Use an OpenCV-compatible resolution")
    return cam, path


def _verify(study, strokes):
    check(strokes and all(isinstance(t, Stroke) for t in strokes), "Supply working photo strokes")
    views = [t.view for t in strokes]
    check(len(set(views)) == len(views), "Give one trace per working camera")
    used, cams = set(), []
    cases = {k: (c, path) for k, c, path, _, _ in study._guides(set(views))}
    for t in strokes:
        check(t.view in cases, "Unknown or withheld view")
        cam, path = cases[t.view]
        check(path and file_id(path) == t.sha256 and _camera_id(cam) == t.camera,
              "Photo or camera changed. Inspect it and trace again")
        key = (("ortho", cam.kind) if cam.kind else ("eye", tuple(cam.centre.round(3))))
        sources = cam.sources | {key}
        check(not used & sources, "Use different working photos and camera centres")
        used.update(sources)
        cams.append(cam)
    return cams


@dataclass(frozen=True, repr=False)
class Stroke:
    """One observation per sample, in source pixels. Unobserved rows are NaN."""
    view: str
    kind: str
    sha256: str
    camera: str
    seed: np.ndarray
    points: np.ndarray
    width_px: np.ndarray
    reason: np.ndarray

    @property
    def ok(self):
        return self.reason == "edge"

    def summary(self):
        good = self.ok
        offset = np.linalg.norm(self.points[good] - self.seed[good], axis=1)
        out = dict(view=self.view, kind=self.kind, total=len(good), found=int(good.sum()),
                   skipped=dict(Counter(self.reason[~good].tolist())))
        if len(offset):
            out["median_move_px"] = round(float(np.median(offset)), 2)
            if self.kind in ("dark", "bright"):
                out["median_band_px"] = round(float(np.median(self.width_px[good])), 2)
        return out

    def __repr__(self):
        return f"Stroke({self.summary()})"

    def span(self, start, stop):
        """Select a reviewed continuous run by original sample index, stop excluded."""
        check(type(start) is type(stop) is int and 0 <= start < stop <= len(self.points)
              and stop - start >= 3 and self.ok[start:stop].all(), "Choose a supported span of at least three samples")
        arrays = (self.seed, self.points, self.width_px, self.reason)
        return Stroke(self.view, self.kind, self.sha256, self.camera, *(a[start:stop] for a in arrays))

    def runs(self):
        """Available start and stop pairs. Never connect an unseen stretch."""
        changes = np.flatnonzero(np.diff(np.r_[False, self.ok, False]))
        return [(int(a), int(b)) for a, b in changes.reshape(-1, 2) if b - a >= 3]


class Photo:
    """One decoded working image. Trace several features, then release it."""

    def __init__(self, study, view, width=None):
        cam, path = _frame(study, view)
        self.view = view
        self.camera = _camera_id(cam)
        self._cam = cam
        if width is None:
            width = cam.size[0]
        check(type(width) is int and 2 <= width <= 30000, "Supply the full displayed width")
        height, self.scale = pixel_grid(cam.size, width)
        check(2 <= height <= 30000, "Invalid display height")
        self.size = (width, height)
        raw = np.fromfile(path, np.uint8)
        self.sha256 = hashlib.sha256(raw).hexdigest()
        check(("photo", self.sha256) in cam.sources, "Photo changed while opening it")
        self._im = cv.imdecode(raw, cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
        check(self._im is not None and self._im.shape[1::-1] == cam.size, "Cannot decode registered photograph")

    def display(self, pixels):
        """Map source pixel centres to this full-frame display."""
        return (np.asarray(pixels) + .5) * self.scale - .5

    def project(self, points_mm):
        """Suggest where to look on the display. A projection is never an observation."""
        p = array(points_mm, (None, 3), "axle-frame mm")
        return self.display(self._cam.project(p)[0])

    def trace(self, clicks, *, radius, kind="outline", spacing=5, polarity="either", path=None):
        """Search across an agent's stroke. Distances and inputs are in displayed pixels."""
        check(kind in ("outline", "edge", "dark", "bright"), "Use outline, edge, dark or bright")
        check(polarity in ("either", "lighter", "darker") and
              (kind in ("outline", "edge") or polarity == "either"), "Check transition polarity")
        check(all(type(x) in (int, float) and 0 < x < 30000 for x in (radius, spacing)),
              "Choose positive finite spacing and radius")
        p = array(clicks, (None, 2), "guide stroke")
        check(2 <= len(p) <= 128 and (p >= 0).all() and (p < self.size).all(), "Use 2..128 visible clicks")
        p = ((p + .5) / self.scale - .5).clip(0, np.asarray(self._cam.size) - 1)
        search = radius / self.scale[0]
        check(1 <= search <= 128, "Choose a radius equivalent to 1..128 native pixels")
        xy, tangent = stroke_pixels.path(p, spacing / self.scale[0])
        found, widths, why = stroke_pixels.sample(self._im, xy, tangent, search, kind, polarity)
        for a in (xy, found, widths, why):
            a.setflags(write=False)
        row = Stroke(self.view, kind, self.sha256, self.camera, xy, found, widths, why)
        if path is not None:
            self._preview(row, search, path)
        return row

    def _preview(self, row, search, path):
        pad = max(24., search + 12)
        lo = np.floor(np.maximum(row.seed.min(0) - pad, 0)).astype(int)
        hi = np.ceil(np.minimum(row.seed.max(0) + pad + 1, self._cam.size)).astype(int)
        factor = min(4., 1200 / (hi - lo).max())
        size = np.maximum(2, np.rint((hi - lo) * factor).astype(int))
        image = cv.resize(self._im[lo[1]:hi[1], lo[0]:hi[0]], tuple(size),
                          interpolation=cv.INTER_AREA if factor < 1 else cv.INTER_LINEAR)
        def pixel(x):
            return np.rint((x - lo + .5) * (size / (hi - lo)) - .5).astype(np.int32)

        seed = pixel(row.seed)
        cv.polylines(image, [seed], False, (68, 175, 255), 1, cv.LINE_AA)
        for c in seed[~row.ok]:
            cv.drawMarker(image, c, (27, 50, 255), cv.MARKER_TILTED_CROSS, 6, 1)
        for c in pixel(row.points[row.ok]):
            cv.circle(image, c, 2, (255, 250, 25), -1, cv.LINE_AA)
        _output(image, path)


def observed(study, feature, edge, strokes, **options):
    """Add reviewed outline observations to a separate Study, retaining original marks."""
    check(isinstance(edge, str) and edge in DIRECTIONS, "Choose an extremum direction")
    check(not options.keys() - {"parts", "side", "omit", "per_1000"}, "Use native outline marks")
    _verify(study, strokes)
    result = copy(study)
    for row in strokes:
        check(row.kind == "outline", "Use only apparent outlines here. Keep interior lines separate")
        hits = row.points[row.ok]
        check(len(hits) >= 3, "Too few supported contour samples. Narrow the stroke or change angle")
        u = hits[:, DIRECTIONS[edge][0]]
        check(np.all(np.diff(u) > 0) or np.all(np.diff(u) < 0), "Split at a turn or change the scan direction")
        result.mark(row.view, feature, edge, hits, **options)
        target = result._views[row.view]
        check(target["sha256"] == row.sha256, "Image changed during tracing")
        target["features"][feature]["note"] = "Working photo stroke. Inspect the support before editing."
    return result
