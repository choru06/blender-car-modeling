"""Local patch trials against a frozen guide set. NumPy queries do not write files or launch Blender."""
from copy import copy
from dataclasses import replace

import numpy as np

import body_sketch
import shape_view
from quality import array, check, squareness
from shape import identity
from shape_change import compare, residuals, warning


class Probe:
    """Keep triangle selection and stationary screen extrema while varying an artist's own vertices."""

    def __init__(self, study, names):
        check(names and all(isinstance(n, str) and n in study._parts and not n.endswith("~") for n in names)
              and len(set(names)) == len(names), "Select unique original patch names")
        self._source = copy(study)
        self._source._parts = parts = study._parts.copy()
        data = self._source._packed()
        self.points = np.vstack([parts[n].points for n in names])
        self.slices = {}
        mirrored = []
        start = 0
        for name in names:
            end = start + len(parts[name].points)
            self.slices[name] = slice(start, end)
            if name + "~" in parts:
                mirrored.append(name)
            start = end
        self._mirrored = mirrored
        self._shape = self.points.shape
        # Reindex the selected blocks, including their mirrored copies. Patches
        # added to a Study always have separate vertex blocks, even at joins.
        lookup = np.full(len(data["points"]), -1, np.int32)
        pos = offset = 0
        self._indices = []
        for k, part in parts.items():
            count = len(part.points)
            source = k.removesuffix("~")
            if source in self.slices:
                self._indices.append((self.slices[source], k.endswith("~")))
                lookup[pos:pos+count] = np.arange(offset, offset+count)
                offset += count
            pos += count
        views = {k for k, v in study._views.items() if v.get("use") != "check" and v.get("features")}
        check(views, "A probe needs at least one guide with marks")
        cases = study._guides(views, features=True)
        self._views = {k: study._views[k] for k in views}
        self._evidence = identity(cases, self._views, study._dimensions)
        self._before = shape_view.evaluate(data["points"], cases)
        self._side = any(f.get("side", "both") != "both" for k in views
                         for f in study._views[k]["features"].values())
        if self._side:
            tri = data["tri"]
            mask = lookup[tri[:, 0]] >= 0
            self._tri = lookup[tri[mask]]
            self._signs = np.sign(data["points"][tri[mask], 1].mean(1))
        self._cases = []
        self.marks = {}
        pools = {}
        index = 0
        for view, cam, _, _, features in cases:
            moving, fixed = [], []
            uv, z = cam.project(data["points"])
            for label, edge, points, edges, tol, weight in features:
                key = id(edges)
                if key not in pools:
                    active = lookup[edges[:, 0]] >= 0
                    pools[key] = (lookup[edges[active]], edges[~active])
                a, b = pools[key]
                moving.append((label, edge, points, a, tol, weight))
                fixed.append((label, edge, points, b, tol, weight))
                self.marks[view, label] = slice(index, index + len(points))
                index += len(points)
            still = shape_view.scans(uv, z, fixed, not cam.kind)
            self._cases.append((cam, moving, still))

    def _validate(self, points):
        P = array(points, self._shape, "patch coordinates")
        for name in self._mirrored:
            p = P[self.slices[name]]
            check(p[:, 1].min() >= -0.05 and p[:, 1].max() > 0.05, name + ": keep the mirrored +Y half")
            seam = self._source._parts[name].points[:, 1] == 0
            check(not np.any(p[seam, 1]), name + ": preserve the centre seam")
        return P

    def residuals(self, points):
        """Projected minus marked coordinate per 1000 px, in guide/feature/mark order. NaN for a miss."""
        P = self._validate(points)
        active = np.vstack([P[s] * [1, -1, 1] if flip else P[s] for s, flip in self._indices])
        active[:, 0] += self._source._shift
        if self._side:
            signs = np.sign(active[self._tri, 1].mean(1))
            check(np.array_equal(signs, self._signs), "A triangle changed sides. Start a new probe.")
        result = []
        for cam, features, still in self._cases:
            uv, z = cam.project(active)
            dynamic = shape_view.scans(uv, z, features, not cam.kind)
            for feature, old, new in zip(features, still, dynamic):
                _, edge, marks = feature[:3]
                axis, sense = shape_view.DIRECTIONS[edge]
                j = 1 - axis
                extreme = np.minimum if sense < 0 else np.maximum
                hit = extreme(old[0][:, j], new[0][:, j])
                result.append(np.where(old[3] | new[3], (hit - marks[:, j]) * (1000 / cam.size[0]), np.nan))
        return np.concatenate(result)

    def review(self, points, *, limit=3):
        """Rebuild a separate snapshot. Check full guide projections and local quad corners."""
        check(type(limit) is int and limit >= 0, "Use a nonnegative integer limit")
        P = self._validate(points)
        candidate = copy(self._source)
        candidate._parts = parts = self._source._parts.copy()
        candidate._model = None
        folds = []
        for name, s in self.slices.items():
            before = parts[name]
            parts[name] = part = replace(before, points=P[s].copy())
            if name in self._mirrored:
                parts[name + "~"] = body_sketch.reflected(part)
            score = squareness(part.points, part.quads)
            bad = np.flatnonzero(score <= 0)
            if len(bad):
                folds.append(dict(part=name, folded=len(bad), face=int(bad[0])))
        cases = candidate._guides(self._views, features=True)
        check(identity(cases, self._views, candidate._dimensions) == self._evidence,
              "Guide photo or camera changed. Start a new probe.")
        after = shape_view.evaluate(candidate._packed()["points"], cases)
        local = []
        changed = 0
        for a, b in zip(self._before, after):
            old, new = residuals(a), residuals(b)
            changed += sum(a != b for a, b in zip(old, new))
            event = warning(compare(old, new, b))
            if event:
                event.pop("support_edge", None)
                local.append(dict(view=b["info"]["view"], feature=b["info"]["feature"], **event))
        local.sort(key=lambda x: (x.get("lost", 0), x.get("increase", 0)), reverse=True)
        return candidate, dict(before=shape_view.scores(self._before), after=shape_view.scores(after),
                               changed=changed, folds=folds, regressions=len(local), first=local[:limit])
