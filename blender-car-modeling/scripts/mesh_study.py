"""In-memory previews and optional native export of an author's own millimetre quad nets."""

from copy import copy
from pathlib import Path
import json

import cv2 as cv
import numpy as np

import body_sketch as body
import car_tools
import shape_view
from quality import check, file_id, read, squareness


def _output(image, path):
    if path is not None:
        path = Path(path)
        ext = path.suffix.lower()
        check(ext in (".png", ".jpg", ".jpeg"), "Choose a new PNG or JPEG path")
        ok, data = cv.imencode(ext, image)
        check(ok, "Cannot encode preview")
        with path.open("xb") as f:
            f.write(data)
    return image


def _width(width):
    check(type(width) is int and 32 <= width <= 4096, "Use a preview width of 32..4096 pixels")


class Study:
    """Snapshot named patches for guide-only review. Only save_blend starts Blender."""

    def __init__(self, reference, *, dimensions=None, geometry_frame="axles"):
        path = Path(reference).resolve(strict=True)
        ref = read(path)
        self._base = path.parent
        self._dimensions = body.check_dimensions(ref.get("dimensions", dimensions))
        check(dimensions is None or dimensions == self._dimensions, "Reference dimensions differ")
        self._shift = body.axle_shift(self._dimensions, geometry_frame)
        self._views = ref.get("views")
        self._images = ref.get("images", {})
        check(isinstance(self._views, dict), "Expected a shape reference with views")
        for v in self._views.values():
            check(v.get("use", "guide") in ("guide", "check"), "use must be guide or check")
        self._parts = {}
        self._model = None
        self._working = None
        self._corners = {}

    def add(
        self, name, points, quads, role="body", material="paint", owner="body", mirror=False, smooth=True
    ):
        """Add a snapshot. A reflected copy is opt-in and reverses winding."""
        check(
            all(isinstance(s, str) and s.strip() for s in (name, role, material, owner)),
            "Supply part name, role, material and owner",
        )
        check(name not in self._parts and not name.endswith("~"), "Use unique names without a trailing ~")
        check(type(mirror) is bool and type(smooth) is bool, "mirror and smooth are booleans")
        p, q = car_tools._net(points, quads)
        parts = [body.Part(name, role, material, owner, p.copy(), q.copy(), smooth=smooth)]
        if mirror:
            check(p[:, 1].min() >= -0.05 and p[:, 1].max() > 0.05, name + ": mirror requires a +Y half")
            parts.append(body.reflected(parts[0]))
        self._parts.update((part.name, part) for part in parts)
        self._model = None
        self._working = None
        return self

    def grid(self, sheet, out, name=None, *, closed=False, **options):
        """Use car_tools.grid on a (rows, stations, 3) sheet."""
        if name is None:
            i = len(self._parts) + 1
            while f"grid{i}" in self._parts:
                i += 1
            name = f"grid{i}"
        return self.add(name, *car_tools.grid(sheet, out, closed=closed), **options)

    def _packed(self):
        if self._model is None:
            data = body.pack(self._parts.values())
            data["points"][:, 0] += self._shift
            self._model = data
        return self._model

    def save_blend(self, path, *, palette=None, blender="blender", uv="grid"):
        """Write a fresh, editable .blend in an isolated process and return its absolute Path."""
        from study_export import save

        return save(self, path, palette, blender, uv=uv)

    def photo(self, view, *, width=None):
        """Open one working photograph for repeated guided traces."""
        from photo_strokes import Photo

        return Photo(self, view, width)

    def with_contour(self, feature, edge, *strokes, **options):
        """Copy the Study and mark the supported samples of reviewed working outlines."""
        from photo_strokes import observed

        return observed(self, feature, edge, strokes, **options)

    def photo_rail(self, first, second, *witnesses, count, noise_px=1., max_sigma_mm=10.):
        """Return a sparse millimetre rail and diagnostics for a physical edge in two views."""
        from photo_rail import rail

        return rail(self, first, second, witnesses, count, noise_px, max_sigma_mm)

    def first_form(self, *, lines, outline_limit):
        """Read the silhouette and the on-skin character lines in the same pass."""
        from master_form import first_form

        return first_form(self, lines=lines, outline_limit=outline_limit)

    def partition(self, name, at, out, *, names, owners, **options):
        """Replace a regular sheet in a copy with two real folded panels."""
        from split_skin import partition

        return partition(self, name, at, out, names=names, owners=owners, **options)

    def guides(self, width=None):
        """Return working pinhole tools, even before the first panel exists."""
        from photo_guides import Guides

        # Prepare camera identities without opening any marks or packing geometry.
        specs = {k: dict(v, features={}) for k, v in self._views.items()
                 if v.get("camera") or v.get("use") == "check"}
        cases = shape_view.prepare({}, specs, self._dimensions, self._base, images=self._images)
        views, images = {}, {}
        for k, c, image, use, _ in cases:
            if c.kind:
                continue
            # Resolve nested aim manifests beside their own source file.
            v = specs[k]
            item = dict(use=use, camera_frame=v.get("camera_frame", "axles"))
            if isinstance(v["camera"], str):
                item["camera"] = self._base / v["camera"]
                if "id" in v:
                    item["id"] = v["id"]
            else:
                item.update(camera=c.pose, camera_frame="axles")
            if image:
                item.update(image=image, sha256=file_id(image))
            if isinstance(self._images, dict) and isinstance(self._images.get(k), str):
                images[k] = self._base / self._images[k]
            views[k] = item
        check(any(v["use"] == "guide" for v in views.values()), "Supply at least one calibrated perspective guide")
        guides = Guides(dict(views=views, images=images, dimensions=self._dimensions), width=width)
        for k, v in views.items():
            if v["use"] == "check":
                del guides.cameras[k], guides.P[k]
        return guides

    def _guides(self, names, *, features=False):
        # Retain check camera and image identity checks, never prepare held marks.
        specs = {}
        for name, v in self._views.items():
            held = v.get("use") == "check"
            if held or name in names:
                specs[name] = v if features and not held else dict(v, features={})
        cases = shape_view.prepare(self._packed() if features else {}, specs, self._dimensions, self._base,
                                   images=self._images)
        return [case for case in cases if case[3] == "guide"]

    def mark(self, view, feature, edge, pixels, *, width=None, parts="*", side="both", omit=(), per_1000=0):
        """Append a new working contour from native pixels or a full, uncropped preview."""
        from quality import array

        check(view in self._views and self._views[view].get("use", "guide") == "guide",
              "Choose a working camera")
        original = self._views[view]
        features = original.get("features", {})
        check(isinstance(feature, str) and feature.strip() and len(feature) <= 80 and feature not in features,
              "Use a new feature name")
        check(edge in shape_view.DIRECTIONS and side in ("both", "left", "right"), "Check direction and side")
        check(type(per_1000) in (int, float) and np.isfinite(per_1000) and per_1000 >= 0,
              "Provide a nonnegative per_1000 budget")
        points = array(pixels, (None, 2), "pixel marks")
        _, cam, photo, _, _ = self._guides({view})[0]
        if width is not None:
            check(type(width) is int and 1 < width <= 30000, "Use the uncropped displayed width")
            h, scale = shape_view.pixel_grid(cam.size, width)
            check(h > 1, "Invalid display height")
            check((points >= 0).all() and (points < [width, h]).all(), "Clicks outside displayed image")
            points = (points + .5) / scale - .5
            if width > cam.size[0]:
                # Upscaling repeats the first and last native pixel at the border.
                points = points.clip(0, np.asarray(cam.size) - 1)
        check(0 < len(points) <= 512 and (points >= 0).all() and (points < cam.size).all(),
              "Use 1..512 visible marks")
        entry = dict(edge=edge, mark=points.tolist(), side=side, per_1000=per_1000)
        for k, values in (("parts", parts), ("except", omit)):
            check(isinstance(values, (str, tuple, list)), "Use part selectors")
            values = [values] if isinstance(values, str) else list(values)
            check(all(isinstance(v, str) and v for v in values) and (values or k == "except"), "Use part selectors")
            entry[k] = values
        updated = dict(original, features={**features, feature: entry})
        if photo:
            updated["sha256"] = file_id(photo)
        # Do not mutate existing probes' frozen view dictionaries.
        self._views = {**self._views, view: updated}
        self._working = None
        return self

    def _measure(self):
        """Share a single guide evaluation across scores, diagnostics, probes and sheets."""
        names = {k for k, v in self._views.items() if v.get("use") != "check" and v.get("features")}
        if not names:
            return [], []
        data = self._packed()
        # Blender jobs and authors can replace files in place. Validate bytes
        # even when size and timestamps match. Do not include held marks.
        specs = {k: v if k in names else dict(v, features={}) for k, v in self._views.items()
                 if k in names or v.get("use") == "check"}
        files = {v[k] for v in specs.values() for k in ("camera", "image") if isinstance(v.get(k), str)}
        key = (json.dumps([self._dimensions, specs], separators=(",", ":")),
               {name: file_id(self._base / name) for name in files})
        if self._working is not None and self._working[0] is data and self._working[1] == key:
            return self._working[2]
        cases = self._guides(names, features=True)
        result = (cases, shape_view.evaluate(data["points"], cases))
        unique = {id(f[3]): f[3].nbytes for view in cases for f in view[4]}
        self._working = (data, key, result) if sum(unique.values()) <= 32 * 1024**2 else None
        return result

    def _measured_rows(self):
        return self._measure()[1]

    def scores(self):
        """Contour error per 1000 px of original width. Empty if no guide has marks."""
        return shape_view.scores(self._measured_rows())

    def probe(self, *names):
        """Cache the rest of a guide assembly for repeated, local vertex trials."""
        from study_probe import Probe

        return Probe(self, names)

    def net(self, name):
        """Get independent copies of the points and quad indices in the input frame."""
        check(name in self._parts, "Unknown patch")
        part = self._parts[name]
        return part.points.copy(), part.quads.copy()

    def patches(self, patterns="*"):
        """Source metadata in author order. Names, materials, owners and roles accept selectors."""
        keys = dict(names=list(self._parts), roles=[], owners=[], materials=[])
        for part in self._parts.values():
            keys["roles"].append(part.role)
            keys["owners"].append(part.owner)
            keys["materials"].append(part.material)
        result = {}
        for part, match in zip(self._parts.values(), body.select(keys, patterns)):
            if match:
                name = part.name.removesuffix("~")
                result[name] = dict(role=part.role, material=part.material, owner=part.owner,
                                    smooth=part.smooth, mirror=name + "~" in self._parts)
        return result

    def with_nets(self, changes, *, remove=()):
        """Return a separate assembly after replacing topology on named original patches."""
        check(isinstance(changes, dict) and isinstance(remove, (tuple, list)), "Use a patch map and removal list")
        specs = self.patches()
        labels = [*changes, *remove]
        check(all(isinstance(n, str) and n in specs for n in labels) and len(set(labels)) == len(labels),
              "Name each existing original patch once")
        result = copy(self)
        result._parts = {}
        result._corners = {}
        result._model = result._working = None
        for name, options in specs.items():
            if name in remove:
                continue
            if name in changes:
                net = changes[name]
                check(isinstance(net, (tuple, list)) and len(net) == 2, name + ": supply (points, quads)")
                result.add(name, *net, **options)
            else:
                result._parts[name] = self._parts[name]
                if name in self._corners:
                    result._corners[name] = self._corners[name]
                if options["mirror"]:
                    result._parts[name + "~"] = self._parts[name + "~"]
        return result

    def evidence(self, view, feature, index, path=None):
        """Compare the mark with native photo transitions and the projected boundary."""
        from mark_evidence import evidence

        return evidence(self, view, feature, index, path=path)

    def look(self, view, path=None, *, palette=None, width=960, edges=False):
        """Render the working camera with material highlights and optional part edges on the photo."""
        from study_look import look

        return look(self, view, path=path, palette=palette, width=width, edges=edges)

    def openings(self, view, path=None, *, width=960, limit=5):
        """Find enclosed background rays and name the visible parts around them."""
        from review_openings import inspect

        return inspect(self, view, path, width, limit)

    def standoff(self, panel, trim, out):
        """Return the signed range along out for the two patches across both quad triangulations."""
        from panel_standoff import measure

        return measure(self, panel, trim, out)

    def reflow(self, name, *, max_move_mm, fixed=(), sharp=(), clearance=()):
        """Inspect a fixed-rim panel edit in the context of every marked guide."""
        from panel_flow import propose
        from panel_standoff import guard
        from shape_bounds import ACCESSORIES, within_body

        probe = self.probe(name)
        bounds = guard(self, name, clearance)
        q = self._parts[name].quads
        moved, report = propose(probe.points, q, max_move_mm=max_move_mm, fixed=fixed, sharp=sharp)
        if "locked_corner" in report:
            corner = report["locked_corner"]
            # Coincident controls can belong to separate moving panels.
            contacts = []
            for other, part in self._parts.items():
                if other == name:
                    continue
                ids = np.flatnonzero(np.linalg.norm(part.points - corner["at_mm"], axis=1) <= .001)
                if len(ids):
                    contacts.append([other, int(ids[0])])
            corner["coincident"] = contacts[:6]
            corner["more"] = max(0, len(contacts) - 6)
        if report["status"] != "REVIEW":
            return self, report
        candidate, change = probe.review(moved)
        report["guides"] = change
        if change["regressions"] or change["folds"]:
            return self, dict(report, status="REJECTED", reason="Check the local guide or fold warnings.")
        if (self._parts[name].role not in ACCESSORIES
                and not within_body(self._packed(), self._dimensions, candidate._packed()["points"])):
            return self, dict(report, status="REJECTED", reason="Check the body envelope and selection.")
        if bounds:
            report["clearance"] = bounds
            for item in bounds:
                after = candidate.standoff(name, item["trim"], item["out"])
                item["after"] = after
                if after["minimum_mm"] is None or after["minimum_mm"] < item["limit_mm"]:
                    return self, dict(report, status="REJECTED", reason="Check clearance to " + item["trim"])
        return candidate, report

    def try_section(self, view, feature, *, axes, radius, max_mm, index=None, lock=(), harm=1., strain=.12):
        """Test a bounded change to neighboring panels. Return a separate study or the original on refusal."""
        from section_trial import trial

        return trial(self, view, feature, axes=axes, radius=radius, max_mm=max_mm, index=index,
                     lock=lock, harm=harm, strain=strain)

    def review_sheet(self, folder, previous=None, *, width=720, views=None, masks=None, cache=True, limit_mm=12):
        """One fixed-camera guide board with silhouette, surface and depth checks. No Blender launch."""
        from review_sheet import study

        options = dict(width=width, masks={} if masks is None else masks, cache=cache, limit_mm=limit_mm)
        if views is not None:
            options["views"] = views
        return study(self, folder, previous, **options)

    def diagnose(self, limit=5, *, samples=False):
        """Return leading guide corrections and optionally each signed sample. Never inspect held marks."""
        check(type(limit) is int and limit >= 0 and type(samples) is bool, "Use a nonnegative limit and boolean samples")
        rows = self._measured_rows()
        report = dict(scores=shape_view.scores(rows), first=[])
        if samples:
            report["samples"] = {}
        # body.pack appends every named patch as a contiguous block. Indices
        # refer to the author's own rows (including a reflected instance).
        parts = list(self._parts.values())
        starts = np.cumsum([0] + [len(p.points) for p in parts])
        for row in rows:
            info = row["info"]
            view, feature = info["view"], info["feature"]
            wanted = np.flatnonzero(row["ok"])
            axis = "xy"[row["j"]]
            scale = 1000.0 / row["cam"].size[0]

            def sample(k):
                pair = row["ends"][k]
                j = int(np.searchsorted(starts, pair[0], side="right")) - 1
                p = parts[j]
                w = row["fraction"][k]
                weights = np.array([1 - w, w])
                active = weights > 1e-9
                return dict(
                    index=int(wanted[k]), part=p.name, owner=p.owner,
                    vertices=(pair[active] - starts[j]).tolist(), weights=np.round(weights[active], 7).tolist(),
                    near_mm=np.round(row["xyz"][k], 2).tolist(),
                    shift_px=round(float(-row["err"][k]), 3),
                    shift_per_1000=round(float(-row["err"][k] * scale), 4),
                )

            entry = dict(view=view, feature=feature, axis=axis, missing=info["missed"], state=info["state"])
            if len(wanted):
                entry.update(sample(int(np.argmax(abs(row["err"])))), p95=info["p95"], move=info["sense"])
            if entry["missing"]:
                entry["first_missing"] = int(np.flatnonzero(~row["ok"])[0])
            report["first"].append(entry)
            if samples:
                trace = [None] * len(row["ok"])
                for k, i in enumerate(wanted):
                    trace[i] = sample(k)
                report["samples"].setdefault(view, {})[feature] = trace
        report["first"].sort(key=lambda x: (not x["missing"], -abs(x.get("shift_per_1000", 0))))
        report["first"] = report["first"][:limit]
        return report

    def _faces(self):
        # pack emits all 012 triangles, then all 023 triangles *within each part*.
        labels, start = [], 0
        for part in self._parts.values():
            end = start + len(part.quads)
            block = np.arange(start, end, dtype=np.int32)
            labels.extend((block, block))
            start = end
        return np.concatenate(labels)

    def overlay(self, view, path=None, *, width=720, wire=False, alpha=0.28):
        """One calibrated guide in BGR. Set alpha=0 for just the outline on a photo."""
        _width(width)
        check(view in self._views and self._views[view].get("use") != "check", "Choose a guide view")
        check(0 <= alpha <= 1, "Use opacity in [0,1]")
        _, cam, photo, _, _ = self._guides({view})[0]
        image, ids = shape_view.preview(self._packed(), cam, width, mask_only=photo is not None and not alpha)
        hit = ids >= 0
        if photo is not None:
            src = cv.imdecode(np.fromfile(photo, np.uint8), cv.IMREAD_COLOR)
            check(src is not None and src.shape[1::-1] == cam.size, "Guide image size changed")
            base = cv.resize(src, (width, len(hit)), interpolation=cv.INTER_AREA)
            if alpha:
                mixed = cv.addWeighted(base, 1 - alpha, image, alpha, 0)
                cv.copyTo(mixed, hit.astype(np.uint8), base)
            image = base
        if wire:
            face = np.append(self._faces(), np.int32(-1))[ids]
            edge = np.zeros_like(hit)
            edge[:, 1:] = face[:, 1:] != face[:, :-1]
            edge[1:] |= face[1:] != face[:-1]
            image[edge] = (38, 48, 52)
        contour = cv.morphologyEx(hit.astype(np.uint8), cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        image[contour > 0] = (206, 145, 10)
        return _output(image, path)

    def _renderer(self, width, wire):
        from focus import fields, frame, wire as draw_wire
        from shell_net import normals

        _width(width)
        data = self._packed()
        p, t = data["points"], data["tri"]
        size = (width, round(0.66 * width))
        if wire:
            mesh = (p, t, self._faces())
        else:
            n = normals(p, data["quads"])[t]
            flat = ~data["smooth"][data["part"]]
            if flat.any():
                a, b, c = p[t[flat]].transpose(1, 0, 2)
                n[flat] = np.cross(b - a, c - a)[:, None]
            mesh = (p, t, n)

        def draw(azimuth, elevation):
            camera, axes, _ = frame({"from": [azimuth, elevation]}, p, size, {})
            if wire:
                return draw_wire(mesh, camera, axes, size)
            return fields(mesh, camera, axes, size, 25)[0]

        return draw

    def render(self, path=None, *, width=720, azimuth=225, elevation=14, wire=False):
        """Auto-framed orthographic clay or visible quad wire study. Angles in degrees."""
        check(np.isfinite([azimuth, elevation]).all(), "Use finite angles")
        return _output(self._renderer(width, wire)(azimuth, elevation), path)

    def contact_sheet(self, *, tile=360, wire=False):
        """Four in-memory views with shared normals or quad labels. Tile width in pixels."""
        draw = self._renderer(tile, wire)
        height = round(0.66 * tile)
        sheet = np.empty((2 * height, 2 * tile, 3), np.uint8)
        for i, angles in enumerate(((225, 14), (45, 14), (270, 0), (270, 90))):
            y, x = (i // 2) * height, (i % 2) * tile
            dst = sheet[y : y + height, x : x + tile]
            try:
                dst[:] = draw(*angles)
            except ValueError as exc:
                # A single flat patch can be invisible exactly edge-on.
                if not str(exc).startswith("No geometry in this view"):
                    raise
                dst[:] = (40, 35, 31)
        return sheet

    def topology(self, min_corner=0.3):
        """Return affected source parts and their worst local quad. No duplicate mirror hints."""
        check(0 <= min_corner < 1, "min_corner must be in [0,1)")
        hints = {}
        for name, part in self._parts.items():
            if name.endswith("~"):
                continue
            p, q = part.points, part.quads
            cached = self._corners.get(name)
            if cached is None or cached[0] is not part:
                s = squareness(p, q)
                # The public API only adds or replaces complete part snapshots.
                # Limit retained scores to eight bytes per original quad.
                self._corners[name] = (part, s)
            else:
                s = cached[1]
            i = int(s.argmin())
            if s[i] > 0 and s[i] >= min_corner:
                continue
            hints[name] = dict(
                quads=len(q),
                folded=int((s <= 0).sum()),
                poor=int(((s > 0) & (s < min_corner)).sum()),
                minimum=round(float(s[i]), 5),
                face=i,
                vertices=q[i].tolist(),
                at_mm=p[q[i]].mean(0).round(2).tolist(),
            )
        return hints
