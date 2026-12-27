"""Inspect selected pixels on a previously generated cue set. Requires NumPy only, also in Blender."""

from pathlib import Path
import numpy as np
from quality import check, read, file_id


def crop_pixels(uv, shape, size):
    """Original-frame (x,y) pixel index -> working array indices."""
    h, w = shape
    W, H = size
    q = np.asarray(uv, float)
    check(
        q.shape[-1:] == (2,) and np.isfinite(q).all() and (q >= 0).all() and (q < [W, H]).all(),
        "Point is outside the source image",
    )
    return np.minimum(np.floor((q + 0.5) * [w / W, h / H]).astype(int), [w - 1, h - 1])


class Cues:
    """Estimated fields. Only compare physical features in the same view.
    Use a fresh anchor or another photo to test the observation before editing.
    """

    def __init__(self, folder, *, _report=None):
        self.folder = Path(folder)
        self.report = read(self.folder / "report.json") if _report is None else _report
        check(
            self.report.get("schema") == "photo-cues/1" and self.report.get("backend") in ("da3", "v2"),
            "Choose a generated depth set",
        )
        self.views = self.report["views"]
        self._cache = {}

    def arrays(self, key):
        """Load just one frame. The returned arrays are read-only. support marks valid measurements."""
        check(key in self.views, "Unknown view")
        if key not in self._cache:
            meta = self.views[key]
            f = self.folder / meta["file"]
            check(
                f.parent.resolve() == self.folder.resolve() and f.suffix == ".npz" and not f.is_symlink(),
                "Fields must be local npz files",
            )
            check(meta["sha256"] == file_id(f), "This frame has changed. Recompute the set")
            with np.load(f, allow_pickle=False) as z:
                data = {k: z[k] for k in z.files}
            for v in data.values():
                v.setflags(write=False)
            self._cache[key] = data
        return self._cache[key]

    def point(self, key, xy, radius=1):
        """Median in a small neighbourhood of one source pixel. No invented metric scale."""
        data = self.arrays(key)
        check(type(radius) is int and 0 <= radius <= 8, "Use a radius from 0 to 8 working pixels")
        check(np.shape(xy) == (2,), "Use one x,y point")
        ok = data["support"]
        i, j = crop_pixels(xy, ok.shape, self.views[key]["size_px"])
        rows = slice(max(0, j - radius), j + radius + 1)
        cols = slice(max(0, i - radius), i + radius + 1)
        select = ok[rows, cols]
        if not ok[j, i] or select.mean() < 0.65:
            return {"valid": False}
        field = "relative_z" if "relative_z" in data else "disparity"
        grid = data[field][rows, cols][select]
        q = float(np.median(grid))
        mad = float(np.median(np.abs(grid - q)))
        out = dict(valid=True, **{field: q}, mad=mad)
        if "normal_ok" in data and data["normal_ok"][j, i]:
            normals = data["normal"][rows, cols][data["normal_ok"][rows, cols]]
            n = normals.mean(0)
            if np.linalg.norm(n) > 0.93:
                out["normal"] = (n / np.linalg.norm(n)).round(5).astype(float).tolist()
        if "confidence" in data:
            out["confidence"] = float(np.median(data["confidence"][rows, cols][select]))
        return out

    def compare(self, key, a, b, radius=1, *, cross=None):
        """Ordinal hint only. Ties, masks and strong edge contamination produce an abstention."""
        if cross is not None:
            check(key in self.views and key in cross.views, "Both sets must contain this photo")
            primary, secondary = self.views[key], cross.views[key]
            check(
                primary["source_sha256"] == secondary["source_sha256"]
                and primary["size_px"] == secondary["size_px"],
                "Cannot cross-check different source photos",
            )
            check(
                primary["sha256"] != secondary["sha256"]
                and any(
                    self.report.get(k) != cross.report.get(k)
                    for k in ("backend", "conditioned", "gray_input", "order")
                ),
                "Repeated inference is not corroboration. Change the model, inputs or pose conditioning.",
            )
            a1 = self.compare(key, a, b, radius)["near"]
            a2 = cross.compare(key, a, b, radius)["near"]
            if a1 == a2 and a1 != "unknown":
                return dict(near=a1, votes=[a1, a2])
            return dict(near="unknown", reason="uncertain or conflicting views", votes=[a1, a2])
        first, second = [self.point(key, p, radius) for p in (a, b)]
        if not first["valid"] or not second["valid"]:
            return dict(near="unknown", reason="outside support")
        if "relative_z" in first:
            left, right = first["relative_z"], second["relative_z"]
            delta = right - left
            floor = 0.01 * min(left, right)
        else:
            delta = first["disparity"] - second["disparity"]
            a, b = self.views[key]["range"]
            floor = 0.01 * (b - a)
        if abs(delta) <= max(floor, 3 * (first["mad"] + second["mad"])):
            return dict(near="unknown", reason="small or noisy difference")
        return dict(near="a" if delta > 0 else "b")

    def relief(self, key, a, b, *, span=(0.2, 0.8), trace=False):
        """Single-image hint on a curved base. Check another angle before interpreting."""
        from relief import photo_relief

        return photo_relief(self, key, a, b, span=span, trace=trace)

    def section(self, key, a, b, count=9):
        """Signed departure in inverse depth from the image-space chord. Positive = toward camera.
        The scale is the view's own robust inverse-depth span, never metres or panel thickness.
        A recess on a crowned panel can still be positive. For relief use the flanks.
        """
        check(type(count) is int and 3 <= count <= 201, "Use 3..201 stations")
        check(
            np.shape(a) == np.shape(b) == (2,) and not np.array_equal(a, b), "Supply distinct image positions"
        )
        data = self.arrays(key)
        start, end = crop_pixels([a, b], data["support"].shape, self.views[key]["size_px"])
        steps = int(np.abs(end - start).max())
        check(steps >= count - 1, "The section is shorter than the sampling grid. Reduce count.")
        path = np.rint(np.linspace(start, end, steps + 1)).astype(int)
        if not data["support"][path[:, 1], path[:, 0]].all():
            return dict(usable=False, reason="section crosses a mask")
        if "relative_z" in data:
            z = data["relative_z"][path[:, 1], path[:, 0]]
            if np.max(np.abs(np.diff(np.log(z)))) > 0.04:
                return dict(usable=False, reason="depth step within section")
        points = [self.point(key, p) for p in np.linspace(a, b, count)]
        if not all(v["valid"] for v in points):
            return dict(usable=False, reason="masked or missing station")
        inv = np.array([1 / x["relative_z"] if "relative_z" in x else x["disparity"] for x in points])
        lo, hi = self.views[key]["range"]
        check(hi > lo, "No depth variation")
        curve = (inv - np.linspace(inv[0], inv[-1], count)) / (hi - lo)
        return dict(
            usable=True, relative_bow=curve.round(5).tolist(), normal=[v.get("normal") for v in points]
        )
