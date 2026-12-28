"""Signed guide-mark errors for one authored, open rail. Only NumPy is required."""

from functools import cached_property
from itertools import combinations
from pathlib import Path

import numpy as np

from photo_guides import Guides
from quality import array, camera_paths, check, file_id, project, read


# Same scan axes and screen extrema as shape_view, without its rendering dependencies.
_EDGES = {"up": (0, np.fmin), "down": (0, np.fmax), "left": (1, np.fmin), "right": (1, np.fmax)}
_EPS = 1e-8  # native pixels, including roundoff at scan-aligned segments
_MIN_RESPONSE = .01  # RMS pixels per 1000 width for one mm of peak travel


def _hits(x, y, scan, outer, *, support=False):
    """Intersect in pixel space. Only a strictly monotone projection admits one lookup."""
    dx = np.diff(x)
    if (dx > _EPS).all() or (dx < -_EPS).all():
        if support:
            return None  # only one branch
        if dx[0] < 0:
            x, y = x[::-1], y[::-1]
        hit = np.interp(scan, x, y)
        hit[(scan < x[0] - _EPS) | (scan > x[-1] + _EPS)] = np.nan
        return hit

    lo = np.minimum(x[:-1], x[1:]) - _EPS
    hi = np.maximum(x[:-1], x[1:]) + _EPS
    i, j = np.nonzero((scan[:, None] >= lo) & (scan[:, None] <= hi))
    # A segment on the scanline contributes its outer endpoint, even at a repeated station.
    flat = np.abs(dx[j]) <= _EPS
    t = np.divide(scan[i] - x[j], dx[j], out=np.zeros(len(i)), where=~flat).clip(0, 1)
    value = y[j] + t * (y[j + 1] - y[j])
    k = j[flat]
    value[flat] = outer(y[k], y[k + 1])
    hit = np.full(len(scan), np.nan)
    outer.at(hit, i, value)
    if support:
        # All incident endpoints of winning segments, including ties at vertices.
        active = abs(value - hit[i]) < 1.e-7
        rows = [set() for _ in scan]
        for mark, edge in zip(i[active], j[active]):
            rows[mark].update((edge, edge + 1))
        return rows
    return hit


def _identity(view, camera, base):
    # Match shape_view's pose precision after converting bounds to the axle frame.
    if camera:
        m = np.asarray(camera["matrix_world"])
        yield ("camera", *m[:3, 3].round(6), *m[:3, :3].ravel().round(7))
    if view.get("sha256"):
        yield ("photo", view["sha256"].lower())
    if view.get("image"):
        path = (base / view["image"]).resolve()
        yield ("photo", path)
        if path.is_file():
            yield ("photo", file_id(path))


def _scores(r, slices):
    """Equal standing for each photo, even when one has many more marks."""
    return np.array([(np.sqrt(np.mean(r[s] ** 2)), np.percentile(abs(r[s]), 95), max(abs(r[s])))
                     for s in slices])


def _conditioned(j):
    # Columns describe one mm of peak travel. A ratio alone misses a single near-null mode.
    singular = np.linalg.svd(j, compute_uv=False)
    return len(singular) == j.shape[1] and singular[-1] >= max(_MIN_RESPONSE, singular[0] / 30)


def _intersects(points):
    """Test 3D segments, including an endpoint landing inside a non-adjacent span."""
    delta = np.diff(points, axis=0)
    if ((delta > 0).all(0) | (delta < 0).all(0)).any():
        return False
    lengths = np.linalg.norm(delta, axis=1, keepdims=True)
    if (lengths <= 1.e-8).any():
        return True
    unit = delta / lengths
    if (np.linalg.norm(unit[:-1] + unit[1:], axis=1) < 1.e-8).any():
        return True
    tol = 1.e-6  # mm
    lo = np.minimum(points[1:], points[:-1])
    hi = np.maximum(points[1:], points[:-1])

    def dot(a, b):
        return np.einsum("ij,ij->i", a, b)

    # Sweep along the longest axis. Closest points are an endpoint against
    # the other segment or the internal closest points of two skew lines.
    k = np.argmax(np.ptp(points, axis=0))
    order = np.argsort(lo[:, k])
    active = set()
    for i in order:
        active = {j for j in active if hi[j, k] >= lo[i, k] - tol}
        ids = [j for j in active if abs(i - j) > 1]
        active.add(i)
        if not ids:
            continue
        j = np.asarray(ids)
        j = j[((lo[i] <= hi[j] + tol) & (lo[j] <= hi[i] + tol)).all(1)]
        if not len(j):
            continue
        u, v = np.broadcast_to(delta[i], (len(j), 3)), delta[j]
        w = points[j] - points[i]
        for x, e in ((w, u), (w + v, u), (-w, v), (u - w, v)):
            t = np.clip(dot(x, e) / dot(e, e), 0, 1)
            if (np.linalg.norm(x - t[:, None] * e, axis=1) <= tol).any():
                return True
        n = np.cross(u, v)
        den = dot(n, n)
        s = dot(np.cross(w, v), n)
        t = dot(np.cross(w, u), n)
        interior = (den > 0) & (s > 0) & (s < den) & (t > 0) & (t < den)
        if (interior & (abs(dot(w, n)) <= tol * np.sqrt(den))).any():
            return True
    return False


class RailResidual:
    """Cache calibrated guide scans for one feature. See references/rail-residual.md."""

    def __init__(self, reference_file, feature, views=None, *, miss=None):
        path = None if isinstance(reference_file, dict) else Path(reference_file)
        data = read(path) if path else reference_file
        base = path.parent.resolve() if path else Path.cwd()
        specs = data["views"]
        names = {views} if isinstance(views, str) else set(specs if views is None else views)
        check(names <= specs.keys(), "Unknown view")
        selected = {
            k: v for k, v in specs.items()
            if k in names and v.get("use") == "guide" and feature in v.get("features", {})
        }
        check(selected, f"No explicit guide marks for {feature!r}")
        held = {k: v for k, v in specs.items() if v.get("use") in ("check", "held")}
        poses = {}
        for k, v in (selected | held).items():
            if "camera" not in v and k in held:
                continue
            cam = v.get("camera")
            check(cam is not None, f"{k}: supply a calibrated camera")
            poses[k] = {key: v[key] for key in ("id", "camera_frame", "use", "sha256") if key in v}
            if v.get("image"):
                poses[k]["image"] = base / v["image"]
            poses[k]["camera"] = base / cam if isinstance(cam, str) else camera_paths(cam, base)
        images = data.get("images", {})
        resolved = {k: base / v for k, v in images.items() if k in specs and isinstance(v, (str, Path))}
        guides = Guides(dict(data, views=poses, images=resolved))
        self._declared = {k: guides._observations[k] for k in selected}
        reserved = {key for k, v in held.items() for key in _identity(v, guides.cameras.get(k), base)}
        reserved.update(guides._reserved)
        reserved.update(("photo", name.resolve()) for k, name in resolved.items() if k in held)
        self.slices = {}
        self._scans = {}
        self._limits = {}
        self._centres = []
        self._sources = {}
        self._miss = miss
        if miss is not None:
            check(np.isfinite(miss) and miss > 0, "Use a positive finite miss penalty")
        start = 0
        for k, v in selected.items():
            cam = guides.cameras[k]
            self._centres.append(np.asarray(cam["matrix_world"])[:3, 3] * 1000)
            self._sources[k] = (dict(image=v.get("image"), sha256=v.get("sha256")), cam, base)
            size = [cam["width"], cam["height"]]
            check(list(v.get("size", size)) == size, f"{k}: camera and photo size differ")
            entry = v["features"][feature]
            check(entry.get("edge") in _EDGES, f"{k}: invalid edge")
            axis, outer = _EDGES[entry["edge"]]
            marks = array(entry.get("mark"), (None, 2), "mark")
            check(len(marks) and (marks >= 0).all() and (marks < size).all(), f"{k}: invalid marks")
            self.slices[k] = slice(start, start + len(marks))
            start += len(marks)
            matrix = guides.P[k][[axis, 1 - axis, 2]]
            self._scans[k] = (matrix, marks[:, axis], marks[:, 1 - axis], outer, 1000 / size[0], size[1 - axis])
            if "per_1000" in entry:
                self._limits[k] = entry["per_1000"]
        if reserved:
            for k, keys in self._identities.items():
                for key in keys:
                    check(key not in reserved, f"{k}: shared {key[0]} with a held view")

    @cached_property
    def _identities(self):
        # Preserve cheap raw measurements when no held identities need checking.
        return {k: set(_identity(*source)) | self._declared[k] for k, source in self._sources.items()}

    def _raw(self, points_mm, *, require_visible=False):
        xyz = array(points_mm, (None, 3), "rail") / 1000
        check(len(xyz) >= 2, "Supply at least two rail stations")
        errors = []
        for k, (matrix, scan, target, outer, scale, extent) in self._scans.items():
            x, y = project(matrix, xyz).T
            hit = _hits(x, y, scan, outer)
            if require_visible:
                # The fixed scan coordinate is already in frame. Test the outer hit, not the stations.
                outside = (hit < 0) | (hit >= extent)
                if outside.any():
                    raise ValueError(f"{k}: intersection outside image at mark {outside.argmax()}")
            errors.append((hit - target) * scale)
        return np.concatenate(errors)

    def __call__(self, points_mm):
        """Projected minus marked coordinate per 1000 native pixels of image width."""
        result = self._raw(points_mm)
        if self._miss is not None:
            result[np.isnan(result)] = self._miss
        return result

    def by_view(self, points_mm):
        """Split one evaluation into arrays in reference order."""
        errors = self(points_mm)
        return {k: errors[s] for k, s in self.slices.items()}

    def _branches(self, points, key):
        matrix, scans, _, outer, _, _ = self._scans[key]
        x, y = project(matrix, points / 1000).T
        return _hits(x, y, scans, outer, support=True)

    def propose(self, base_points_mm, modes_mm, *, max_move_mm=10.0):
        """Try signed fractions of K authored N×3 displacements. Return (rail, evidence)."""
        base = array(base_points_mm, (None, 3), "rail")
        modes = array(modes_mm, (None, len(base), 3), "modes_mm")
        check(len(base) >= 2 and len(modes), "Supply a rail and at least one mode")
        max_move_mm = array(max_move_mm, (), "max_move_mm").item()
        check(max_move_mm > 0, "Use a positive travel limit")

        def reject(reason):
            return base_points_mm, dict(accepted=False, reason=reason, views=list(self.slices))

        if len(self.slices) < 2:
            return reject("Need at least two independent guides")
        if any(a & b for a, b in combinations(self._identities.values(), 2)):
            return reject("Need independent guides without shared photos or poses")
        lengths = np.linalg.norm(modes, axis=2)
        span = lengths.max(axis=1)
        if (span < 1e-8).any():
            return reject("Empty mode")
        moving = base[lengths.any(axis=0)]
        for a, b in combinations(self._centres, 2):
            u, v = moving - a, moving - b
            denom = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
            if (np.abs((u * v).sum(axis=1)) >= np.cos(np.deg2rad(3)) * denom).any():
                return reject("Weak depth at a moving station")

        # Always inspect real hits, even if __call__ replaces misses with a finite cost.
        def measure(q, *, probe=False):
            r = self._raw(q, require_visible=not probe)
            if not np.isfinite(r).all():
                missing = [k for k, s in self.slices.items() if not np.isfinite(r[s]).all()]
                raise ValueError(f"Missing scan in {', '.join(missing)}")
            return r

        slices = list(self.slices.values())
        unit = modes / span[:, None, None]
        try:
            r = measure(base)
            # A derivative probe can straddle the image edge even for a valid inward step.
            j = np.column_stack([(measure(base + .1 * m, probe=True) - measure(base - .1 * m, probe=True)) / .2
                                 for m in unit])
        except ValueError as exc:
            return reject(str(exc))
        before = _scores(r, slices)
        rows = [j[s] / np.sqrt(len(j[s])) for s in slices]
        if not _conditioned(np.vstack(rows) / np.sqrt(len(rows))):
            return reject("Weak or ill-conditioned modes")

        protected = {}
        for k, value in self._limits.items():
            budget = array(value, (), f"{k}: per_1000").item()
            check(budget >= 0, f"{k}: supply a nonnegative per_1000")
            if budget:
                protected[k] = budget, abs(r[self.slices[k]]) <= budget

        def score(q):
            errors = measure(q)
            for k, (budget, within) in protected.items():
                crossed = within & (abs(errors[self.slices[k]]) > budget)
                if crossed.any():
                    raise ValueError(f"{k}: mark {crossed.argmax()} exceeds per_1000 tolerance")
            return _scores(errors, slices)

        def improves(scores):
            return ((scores[..., 0] < before[:, 0] - 1e-6).all()
                    and (scores[..., 1:] <= before[:, 1:] + 1e-8).all())

        def trial(step):
            delta = np.einsum("k,kij->ij", step, unit)
            peak = np.linalg.norm(delta, axis=1).max()
            scale = max_move_mm / peak if peak > max_move_mm else 1.
            return base + delta * scale, step / span * scale

        # Each photo predicts a step alone. Veto a direction if any of these predictions
        # fails on another guide. Never compensate one photo's regression with another's gain.
        energy = np.array([(a * a).sum(axis=0) for a in rows])
        gradient = np.array([(j[s] * r[s, None]).mean(axis=0) for s in slices])
        limit = np.minimum(span, max_move_mm)
        steps = np.clip(-gradient / np.maximum(energy, 1e-12), -limit, limit)
        keep = (energy >= _MIN_RESPONSE ** 2).all(axis=0)
        keep &= (steps > 0).all(axis=0) | (steps < 0).all(axis=0)
        predictions = None
        try:
            for k in np.flatnonzero(keep):
                tests = np.stack([score(base + step * unit[k]) for step in steps[:, k]])
                keep[k] = improves(tests)
                if keep[k]:
                    predictions = tests
            if predictions is None:
                return reject("No mode improved every guide independently")
            steps[:, ~keep] = 0
            if keep.sum() > 1:
                # Refit overlapping displacements together, still training on one photo at a time.
                for step, a, s in zip(steps, rows, slices):
                    if not _conditioned(a[:, keep]):
                        return reject("Ambiguous directions within a guide")
                    joint = np.linalg.lstsq(j[s][:, keep], -r[s], rcond=None)[0]
                    if (step[keep] * joint <= 0).any():
                        return reject("Joint fit reverses a direction")
                    step[keep] = np.clip(joint, -limit[keep], limit[keep])
                predictions = np.stack([score(trial(step)[0]) for step in steps])
                if not improves(predictions):
                    return reject("Combined modes regress across guides")
            points, coefficients = trial(np.median(steps, axis=0))
            after = score(points)
            if not improves(after):
                return reject("Combined step regresses a guide")
        except ValueError as exc:
            return reject(str(exc))
        if _intersects(points):
            return reject("Rail segments intersect or collapse. Check the return or split at the corner")
        for k in self.slices:
            old, new = (self._branches(p, k) for p in (base, points))
            if ((old is None) != (new is None)
                    or old is not None and any(a.isdisjoint(b) for a, b in zip(old, new))):
                return reject(f"{k}: projected support changed. Split the rail at the turn")
        rms = {k: [float(a), float(b)] for k, a, b in zip(self.slices, before[:, 0], after[:, 0])}
        # Rows are training photos. Exclude the self-prediction from each column.
        np.fill_diagonal(predictions[:, :, 0], -np.inf)
        cross_rms = dict(zip(self.slices, predictions[:, :, 0].max(axis=0).tolist()))
        peak = float(np.linalg.norm(points - base, axis=1).max())
        return points, dict(accepted=True, coefficients=coefficients.tolist(), rms=rms, cross_rms=cross_rms, peak_mm=peak)
