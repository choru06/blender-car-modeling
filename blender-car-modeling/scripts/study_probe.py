"""Local patch trials against a frozen guide set. NumPy queries do not write files or launch Blender."""
from copy import copy
from dataclasses import replace

import numpy as np

import body_sketch
import shape_view
from quality import array, check, squareness
from shape import identity
from shape_change import compare, residuals, warning


_FOLD_OPENING = np.deg2rad(30)


def _normals(points, quads):
    a, b, c, d = points[quads].transpose(1, 0, 2)
    n = np.cross(c - a, d - b)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _adjacent(quads, size):
    # Match undirected edges by vertex ID. Only two incident faces define a hinge.
    a, b = quads.ravel(), np.roll(quads, -1, axis=1).ravel()
    key = np.minimum(a, b) * size + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(key[order]) != 0, True])
    pairs = starts[:-1][np.diff(starts) == 2]
    i, j = order[pairs], order[pairs + 1]
    # Express both normals with consistent winding even for hand-authored quads.
    return i // 4, j // 4, np.where(a[i] == b[j], 1, -1), key[i]


def _fold_hint(before, part):
    """Count suspect source faces once and identify a shared edge when available."""
    old, new, q = before.points, part.points, part.quads
    bad = squareness(new, q) <= 0
    n0, n1 = _normals(old, q), _normals(new, q)
    turn = (n0 * n1).sum(1)
    flipped = np.flatnonzero(turn < -np.cos(_FOLD_OPENING))
    if len(flipped):
        # A congruent face can simply have rotated. Check all four sides and
        # both diagonals, then let the shared-edge test catch a rigid flap.
        u, v = np.triu_indices(4, 1)
        faces = q[flipped]
        a, b = faces[:, u], faces[:, v]
        d0 = np.linalg.norm(old[a] - old[b], axis=2)
        d1 = np.linalg.norm(new[a] - new[b], axis=2)
        bad[flipped] |= ~np.isclose(d0, d1).all(1)

    i, j, sign, edges = _adjacent(q, len(new))

    def opening(n):
        # A flat sheet opens 180 degrees. Overlapping faces open zero.
        return np.arccos(np.clip(-sign * (n[i] * n[j]).sum(1), -1, 1))

    # Require substantial closure even for a crease already near the cutoff.
    # Leave a small margin for roundoff at zero opening after a rigid turn.
    hinges = np.flatnonzero(opening(n1) + 1e-7 < np.minimum(_FOLD_OPENING, opening(n0) / 2))
    detail = {}
    if len(hinges):
        # Point to the face that turned farther from its original normal.
        a, b = i[hinges], j[hinges]
        swap = turn[a] > turn[b]
        primary = np.where(swap, b, a)
        bad[primary] = True
        face = int(primary[0])
        edge = divmod(int(edges[hinges[0]]), len(new))
        detail = dict(neighbor=int(a[0] if swap[0] else b[0]), edge=list(edge))
    elif bad.any():
        face = int(np.flatnonzero(bad)[0])
    else:
        return None
    return dict(part=part.name, folded=int(bad.sum()), face=face, **detail)


def _edge_derivative(cam, axis, sense, fixed, moving):
    """Differentiate one winning segment at a fixed screen scan coordinate."""
    hit, depth, slope, ok, ends, t = moving
    j = 1 - axis
    # Give exact ties to the stationary part. Keep the scan's choice among
    # moving edges. Inverse-depth interpolation can round an endpoint just inside.
    use = (ok & (sense * hit[:, j] > sense * fixed[0][:, j])
           & (hit[:, j] >= 0) & (hit[:, j] < cam.size[j])
           & (t > 1e-8) & (t < 1 - 1e-8) & (abs(slope) <= 8))
    values = np.zeros((len(hit), 2, 3))
    if not use.any():
        return ends, values

    # At the intersection, screen motion contributes dv - slope * du.
    normal = np.ones((use.sum(), 2))
    normal[:, axis] = -slope[use]
    if cam.kind:
        grad = (normal * cam.scale) @ cam.axes[:2]
    else:
        radial = (normal * (hit[use] - cam.origin)).sum(1)
        grad = np.column_stack((normal * cam.f, -radial)) @ cam.axes / -depth[use, None]
    # scans() supplies the world fraction, already corrected for inverse depth.
    weights = np.column_stack((1 - t[use], t[use]))
    values[use] = weights[:, :, None] * grad[:, None, :] * (1000 / cam.size[0])
    return ends, values


class Probe:
    """Keep triangle selection and stationary screen extrema while varying an artist's own vertices."""

    def __init__(self, study, names):
        check(names and all(isinstance(n, str) and n in study._parts and not n.endswith("~") for n in names)
              and len(set(names)) == len(names), "Select unique original patch names")
        self._source = copy(study)
        self._source._parts = parts = study._parts.copy()
        self._source._corners = study._corners.copy()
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
        cases, self._before = study._measure()
        self._views = {k: study._views[k] for k in views}
        self._evidence = identity(cases, self._views, study._dimensions)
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
        return self._measure(points)

    def _measure(self, points, derivatives=None):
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
                if derivatives is not None:
                    derivatives.append(_edge_derivative(cam, axis, sense, old, new))
        return np.concatenate(result)

    def linearize(self, points=None):
        """Return residuals and a local CSR Jacobian in input XYZ mm order.

        Freeze the winning edge. Misses, stationary winners and unsafe
        crossings keep their residuals and have empty derivative rows.
        """
        from scipy.sparse import csr_matrix

        blocks = []
        err = self._measure(self.points if points is None else points, blocks)
        ends, values = map(np.concatenate, zip(*blocks))

        # Scans index the packed assembly. Map each endpoint back to the
        # requested patch order and reflect only its Y derivative.
        spans, flipped = zip(*self._indices)
        stops = np.cumsum([s.stop - s.start for s in spans])
        block = stops.searchsorted(ends, side="right")
        vertex = ends + (np.array([s.stop for s in spans]) - stops)[block]
        if self._mirrored:
            free = np.ones(len(self.points), bool)
            for name in self._mirrored:
                free[self.slices[name]] = self._source._parts[name].points[:, 1] != 0
            values[:, :, 1] *= np.where(np.asarray(flipped)[block], -1, 1) * free[vertex]

        cols = 3 * vertex[:, :, None] + np.arange(3)
        J = csr_matrix((values.ravel(), cols.ravel(), np.arange(0, values.size + 1, 6)),
                       shape=(len(err), self.points.size))
        J.eliminate_zeros()
        J.sort_indices()
        return err, J

    def review(self, points, *, limit=3):
        """Rebuild a snapshot and check guide projections, quad corners and changes in orientation."""
        check(type(limit) is int and limit >= 0, "Use a nonnegative integer limit")
        P = self._validate(points)
        candidate = copy(self._source)
        candidate._parts = parts = self._source._parts.copy()
        candidate._corners = self._source._corners.copy()
        candidate._model = None
        candidate._working = None
        folds = []
        peak = 0.0
        for name, s in self.slices.items():
            candidate._corners.pop(name, None)
            before = parts[name]
            peak = max(peak, float(np.linalg.norm(P[s] - before.points, axis=1).max()))
            parts[name] = part = replace(before, points=P[s].copy())
            if name in self._mirrored:
                parts[name + "~"] = body_sketch.reflected(part)
            hint = _fold_hint(before, part)
            if hint:
                folds.append(hint)
        cases, after = candidate._measure()
        check(identity(cases, self._views, candidate._dimensions) == self._evidence,
              "Guide photo or camera changed. Start a new probe.")
        local = []
        response = {}
        for a, b in zip(self._before, after):
            old, new = residuals(a), residuals(b)
            diff = compare(old, new, b)
            # A large depth move can be invisible from one camera. Separate a
            # projected shift from an improvement, a lost mark and new coverage.
            stats = response.setdefault(b["info"]["view"], dict(
                shifted=0, closer=0, farther=0, lost=0, gained=0, peak_per_1000=0.0))
            stats["lost"] += len(diff["lost"])
            stats["gained"] += len(diff["gained"])
            for x, y in zip(old, new):
                if x is None or y is None or x == y:
                    continue
                stats["shifted"] += 1
                stats["closer"] += abs(y) < abs(x)
                stats["farther"] += abs(y) > abs(x)
                stats["peak_per_1000"] = max(stats["peak_per_1000"], round(abs(y - x), 5))
            event = warning(diff)
            if not event:
                j = b["j"]
                extent = b["cam"].size[j]
                covered = a["ok"] & (a["hit"][:, j] >= 0) & (a["hit"][:, j] < extent)
                visible = (b["hit"][:, j] >= 0) & (b["hit"][:, j] < extent)
                outside = b["ok"] & (covered | ~a["ok"]) & ~visible
                gained = b["ok"] & ~a["ok"]
                delta = abs(b["hit"][:, j] - b["marks"][:, j])
                over = gained & (b["tol"] > 0) & (delta > b["tol"] + 1.e-7)
                if (outside | over).any():
                    i = int(np.argmax(outside | over))
                    event = dict(index=i, before=old[i], after=new[i], target=b["marks"][i].tolist(),
                                 reason="Off-image hit" if outside[i] else "New mark outside budget")
            if event:
                event.pop("support_edge", None)
                local.append(dict(view=b["info"]["view"], feature=b["info"]["feature"], **event))
        local.sort(key=lambda x: (x.get("lost", 0), x.get("increase", 0)), reverse=True)
        changed = sum(r["shifted"] + r["lost"] + r["gained"] for r in response.values())
        return candidate, dict(before=shape_view.scores(self._before), after=shape_view.scores(after),
                               max_motion_mm=round(peak, 5), response=response,
                               changed=changed, folds=folds, regressions=len(local), first=local[:limit])
