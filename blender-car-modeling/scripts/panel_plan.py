"""Executable, serializable cuts on editable master grids, with optional shared Blender dials."""

import json
import re
from copy import deepcopy
import numpy as np

from quality import check
from split_skin import _regular

SIZES = ("gap_mm", "radius_mm", "depth_mm")


def seam_check(note, *, name, gap_range_mm, max_flush_mm, max_offset_mm, samples=41, omit_ends=0, panels=None):
    """Make one car.py panel seam entry using the actual construction rail."""
    check(isinstance(name, str) and name.strip(), "Name this gap")
    labels = note["panels"] if panels is None else panels
    check(
        isinstance(labels, (tuple, list))
        and len(labels) == 2
        and labels[0] != labels[1]
        and all(isinstance(v, str) and v for v in labels),
        "Choose the two final panel names",
    )
    shift_mm = note["shift_mm"]
    p = np.asarray(note["points_mm"], dtype=float).copy()
    normals = np.asarray(note["outside"], dtype=float)
    check(
        p.ndim == 2
        and p.shape[1] == 3
        and p.shape == normals.shape
        and np.isfinite(p).all()
        and np.isfinite(normals).all(),
        "Invalid seam stations",
    )
    check(type(omit_ends) is int and omit_ends >= 0 and len(p) - 2 * omit_ends >= 2, "Keep at least two stations")
    check(type(samples) is int and 5 <= samples <= 2000, "Use 5..2000 samples")
    check(
        isinstance(gap_range_mm, (list, tuple))
        and len(gap_range_mm) == 2
        and all(
            type(v) in (int, float) and np.isfinite(v)
            for v in [*gap_range_mm, max_flush_mm, max_offset_mm, shift_mm]
        )
        and 0 < gap_range_mm[0] < gap_range_mm[1]
        and min(max_flush_mm, max_offset_mm) >= 0,
        "Specify the measured mouth range, flush and position tolerances in mm",
    )
    p[:, 0] += shift_mm
    if omit_ends:
        p, normals = p[omit_ends:-omit_ends], normals[omit_ends:-omit_ends]
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    check((np.diff(s) > 0).all(), "Repeated cut station")
    dirs = np.column_stack([np.interp(np.linspace(0, s[-1], samples), s, d) for d in normals.T])
    check((np.linalg.norm(dirs, axis=1) > 0.5).all(), "Opposing surface directions")
    return dict(
        id=name,
        a=labels[0],
        b=labels[1],
        points_mm=p.tolist(),
        out=dirs.tolist(),
        gap_range_mm=list(gap_range_mm),
        samples=samples,
        max_flush_mm=max_flush_mm,
        max_offset_mm=max_offset_mm,
        orientation=note["orientation"],
    )


def ranges(controls):
    check(isinstance(controls, dict) and len(controls) <= 16, "Use a small group of related controls")
    for key, triple in controls.items():
        check(
            isinstance(key, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,39}", key),
            "Name the dimension with an identifier, e.g. DoorGap_mm",
        )
        check(
            isinstance(triple, (list, tuple))
            and len(triple) == 3
            and all(type(v) in (float, int) and np.isfinite(v) for v in triple)
            and 0 < triple[0] < triple[1] < triple[2],
            key + " needs positive [min, nominal, max] mm",
        )


def variation(variants, label, name, low, basis, high):
    """Keep only moving vertices' parts. Arrays are in nominal study mm."""
    check(low.shape == basis.shape == high.shape, label + ": changing connectivity requires a rebuild")
    delta = np.stack((low - basis, high - basis))
    check(np.isfinite(delta).all(), "Non-finite control motion")
    if np.max(np.abs(delta)) > 1e-7:
        variants.setdefault(label, {})[name] = delta


class PanelPlan:
    """The uncut source is preserved. Each step names the strip to replace."""

    def __init__(self, study, cuts, controls):
        ranges(controls)
        check(
            isinstance(cuts, list) and cuts and all(isinstance(c, dict) for c in cuts),
            "Supply an ordered list of cuts",
        )
        self.cuts = deepcopy(cuts)
        self.controls = deepcopy(controls)
        self.source = study.with_nets({})
        used = {c[k][1:] for c in self.cuts for k in SIZES if isinstance(c.get(k), str) and c[k].startswith("$")}
        check(used == set(controls), "Bind each control to a gap, radius or depth using $name")

    def build(self, **dimensions):
        check(dimensions.keys() <= self.controls.keys(), "Unknown dimension")
        values = {}
        for key, (lo, nominal, hi) in self.controls.items():
            v = dimensions.get(key, nominal)
            check(type(v) in (int, float) and lo <= v <= hi, key + " outside author range")
            values[key] = v
        s, notes = self.source, []
        for step in self.cuts:
            options = dict(step)
            for key in SIZES:
                v = options.get(key)
                if isinstance(v, str) and v.startswith("$"):
                    options[key] = values[v[1:]]
            s, report = s.partition(**options)
            notes.append(report)
        return s, notes

    def recipe(self):
        selected = set(c["name"] for c in self.cuts)
        masters = []
        for name, opts in self.source.patches().items():
            if name in selected:
                grid, sign = _regular(*self.source.net(name))
                a, b = grid[1:, 1:] - grid[:-1, :-1], grid[1:, :-1] - grid[:-1, 1:]
                n = sign * np.cross(a, b).sum((0, 1))
                check(np.linalg.norm(n) > 1e-8, "Ambiguous parent orientation")
                masters.append(
                    dict(name=name, options=opts, rows_mm=grid.tolist(), out=(n / np.linalg.norm(n)).tolist())
                )
        data = dict(
            version=1, frame_shift_mm=self.source._shift, masters=masters, cuts=self.cuts, controls=self.controls
        )
        return json.loads(json.dumps(data, allow_nan=False, default=lambda v: v.tolist()))

    @classmethod
    def restore(cls, study, data):
        """Use the same project, with the affected panels absent. Other parts remain."""
        check(
            data.get("version") == 1 and data["frame_shift_mm"] == study._shift,
            "Use the original study coordinate frame",
        )
        source = study.with_nets({})
        for m in data["masters"]:
            source.grid(m["rows_mm"], m["out"], m["name"], **m["options"])
        return cls(source, data["cuts"], data["controls"])

    def rig(self):
        basis, notes = self.build()
        variants = {}
        for key, (lo, _, hi) in self.controls.items():
            small, _ = self.build(**{key: lo})
            large, _ = self.build(**{key: hi})
            for name in basis.patches():
                if small._parts[name] is large._parts[name] is basis._parts[name]:
                    continue
                parts = [s._parts[name] for s in (small, basis, large)]
                check(
                    all(np.array_equal(p.quads, parts[1].quads) for p in parts),
                    name + ": control changes topology",
                )
                variation(variants, key, name, *(p.points for p in parts))
            check(key in variants, key + ": no motion on any output panel")
        return basis, notes, variants

    def save_blend(self, path, *, palette=None, blender="blender", uv="charts"):
        from study_export import save

        study, _, variants = self.rig()
        return save(study, path, palette, blender, uv=uv, rig=(self.recipe(), variants))
