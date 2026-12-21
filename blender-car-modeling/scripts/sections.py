"""Evaluate car envelopes, reference points and signed section combs in world millimeters."""

import bpy, sys, argparse

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quality import read, write, flag, result, check


def unit(a):
    v = np.asarray(a, float)
    if v.shape != (3,) or np.linalg.norm(v) < 1e-8:
        raise ValueError("Invalid axis")
    return v / np.linalg.norm(v)


def measure(cfg):
    scene = bpy.context.scene
    mm = scene.unit_settings.scale_length * 1000
    dg = bpy.context.evaluated_depsgraph_get()
    trees = {}
    bounds = {}

    def load(name):
        if name in trees:
            return trees[name]
        obj = scene.objects[name].evaluated_get(dg)
        mesh = obj.to_mesh()
        try:
            pts = np.array([tuple(obj.matrix_world @ v.co) for v in mesh.vertices]) * mm
            bounds[name] = [pts.min(0), pts.max(0)]
            trees[name] = BVHTree.FromPolygons(pts.tolist(), [list(f.vertices) for f in mesh.polygons])
        finally:
            obj.to_mesh_clear()
        return trees[name]

    report = dict(dimensions=[], landmarks=[], sections=[])
    for test in cfg.get("dimensions", []):
        for name in test["objects"]:
            load(name)
        box = np.array([bounds[name] for name in test["objects"]])
        k = "xyz".index(test["axis"])
        actual = box[:, 1, k].max() - box[:, 0, k].min()
        report["dimensions"].append(dict(test, actual_mm=actual, error_mm=actual - test["target_mm"]))
    for test in cfg.get("landmarks", []):
        q = np.array(test["point_mm"])
        hit = load(test["object"]).find_nearest(Vector(q))[0]
        report["landmarks"].append(dict(test, error_mm=float(np.linalg.norm(q - np.array(hit)))))
    charts = []
    for spec in cfg.get("sections", []):
        origin = np.array(spec["center_mm"], float)
        u = unit(spec["along"])
        v = unit(spec["out"])
        if abs(u @ v) > 1e-6:
            raise ValueError("Axes must be perpendicular")
        span = float(spec["span_mm"])
        skip = float(spec.get("skip_mm", 0))
        reach = float(spec.get("reach_mm", 250))
        if not (0 <= skip < span and reach > 0):
            raise ValueError("Invalid sampling distances")
        row = dict(name=spec["name"], sides=[])
        plot = []
        for sign, key in ((-1, "left"), (1, "right")):
            tree = load(spec[key])
            ts = sign * np.linspace(skip, span, 31)
            ys = []
            for t in ts:
                hit = tree.ray_cast(Vector(origin + u * t + v * reach), Vector(-v), 2 * reach)[0]
                if hit is None:
                    break
                ys.append((np.array(hit) - origin) @ v)
            if len(ys) != len(ts):
                row["sides"].append(dict(status="miss", samples=len(ys)))
                continue
            poly = np.polynomial.Polynomial.fit(ts, ys, 4).convert()
            a, b, c = (poly.deriv(i)(0) for i in (1, 2, 3))
            curvature = b / (1 + a * a) ** 1.5
            rate = c / (1 + a * a) ** 2 - 3 * a * b * b / (1 + a * a) ** 3
            row["sides"].append(
                dict(
                    status="fit",
                    height_mm=poly(0),
                    angle_deg=np.degrees(np.arctan(a)),
                    k_per_m=curvature * 1000,
                    dk_ds_per_m2=rate * 1e6,
                    fit_rms_mm=np.mean((poly(ts) - ys) ** 2) ** 0.5,
                )
            )
            for t, h in zip(ts, ys):
                slope = poly.deriv()(t)
                plot.append((t, h, slope, poly.deriv(2)(t) / (1 + slope * slope) ** 1.5))
        if all(r["status"] == "fit" for r in row["sides"]):
            l, r = row["sides"]
            row["absolute_jump"] = {
                k: abs(l[k] - r[k]) for k in ["height_mm", "angle_deg", "k_per_m", "dk_ds_per_m2"]
            }
        report["sections"].append(row)
        charts.append((spec["name"], span, plot))
    return report, charts


def review(spec, preview=None):
    import copy

    data, charts = measure(spec)
    issues = []
    probe = copy.deepcopy(spec)
    for item in probe.get("sections", []):
        span = item["span_mm"]
        skip = item.get("skip_mm", 0.0)
        item["span_mm"] = skip + (span - skip) * 0.75
    sensitivity, _ = measure(probe)
    for i, row in enumerate(data["sections"]):
        other = sensitivity["sections"][i]
        conf = spec["sections"][i]
        where = row["name"]
        if "absolute_jump" not in row or "absolute_jump" not in other:
            flag(
                issues,
                "SECTION_MISS",
                where,
                "Inspect object ordering and occlusion. A missing side has no continuity verdict.",
                "REVIEW",
            )
            continue
        row["shorter_span_jump"] = other["absolute_jump"]
        row["sensitivity"] = {
            k: abs(x - row["absolute_jump"][k]) for k, x in other["absolute_jump"].items()
        }
        bounds = conf.get("limits", {})
        if not bounds:
            flag(
                issues,
                "NO_SECTION_LIMIT",
                where,
                "Set engineering or design thresholds for this section.",
                "REVIEW",
            )
        if max(s["fit_rms_mm"] for s in row["sides"] + other["sides"]) > conf.get(
            "fit_tolerance_mm", 0.08
        ):
            flag(
                issues,
                "UNSTABLE_SECTION",
                where,
                "Subdivide for inspection or pick a smaller, unobstructed neighborhood.",
                "REVIEW",
            )
        for key, limit in bounds.items():
            check(
                key in row["absolute_jump"] and limit > 0,
                "Use height_mm, angle_deg, k_per_m or dk_ds_per_m2 with positive thresholds",
            )
            values = [row["absolute_jump"][key], other["absolute_jump"][key]]
            if min(values) > limit:
                flag(
                    issues,
                    "SECTION_JUMP",
                    where,
                    "Inspect the local join or the intended hard break.",
                    metric=key,
                    values=values,
                    limit=limit,
                )
            elif max(values) > limit or abs(values[0] - values[1]) > limit * 0.4:
                flag(
                    issues,
                    "SPAN_SENSITIVE",
                    where,
                    "Verdict depends on the fitting neighborhood. Check tessellation and another section.",
                    "REVIEW",
                    metric=key,
                    values=values,
                    limit=limit,
                )
    for kind in ("dimensions", "landmarks"):
        for row in data[kind]:
            if "tolerance_mm" not in row:
                flag(
                    issues,
                    "MISSING_TOLERANCE",
                    kind,
                    "Define a measurement budget.",
                    "REVIEW",
                )
            elif abs(row["error_mm"]) > row["tolerance_mm"]:
                flag(
                    issues,
                    "MEASUREMENT_MISS",
                    kind,
                    "Compare against independent references.",
                    measurement=row,
                )
    check(any(data.values()), "Empty measurement specification")
    data.update(
        issues=issues,
        status=result(issues),
        scope="Directional section proxies. Not full surface continuity certification.",
    )
    if preview:
        check(
            not preview.exists() and preview.suffix == ".blend",
            "Use a fresh Blender copy",
        )
        col = bpy.data.collections.new("3D section combs")
        bpy.context.scene.collection.children.link(col)
        mm = bpy.context.scene.unit_settings.scale_length * 1000
        scale = float(spec.get("comb_mm_per_unit_curvature", 12.0))
        for item, (_, span, plot) in zip(spec.get("sections", []), charts):
            if len(plot) != 62:
                continue
            u = unit(item["along"])
            v = unit(item["out"])
            curve = bpy.data.curves.new("Comb " + item["name"], "CURVE")
            curve.dimensions = "3D"
            curve.bevel_depth = 0.22 / mm
            curve.bevel_resolution = 1
            ob = bpy.data.objects.new(curve.name, curve)
            col.objects.link(ob)
            ob.hide_render = True
            ob.show_in_front = True
            ob["mm at curvature 1/m"] = scale
            for t, h, a, k in plot:
                start = np.asarray(item["center_mm"]) + u * t + v * h
                end = start + (v - a * u) / np.sqrt(1 + a * a) * (scale * 1000 * k)
                line = curve.splines.new("POLY")
                line.points.add(1)
                line.points[0].co = (*list(start / mm), 1)
                line.points[1].co = (*list(end / mm), 1)
        bpy.ops.wm.save_as_mainfile(filepath=str(preview.resolve()), copy=True)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--preview", type=Path)
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    check(
        bpy.app.background and bpy.data.filepath and a.report.suffix == ".json" and not a.report.exists(),
        "Fresh report required",
    )
    data = review(read(a.spec), a.preview)
    write(a.report, data)
    print(data["status"], len(data["issues"]), "section issues")
