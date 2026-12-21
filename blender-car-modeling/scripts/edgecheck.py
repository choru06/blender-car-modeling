"""Blind scoring. Freeze the reconstructed SubD strips before reading the reference GLB."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy, bmesh
import numpy as np
from quality import check, flag, file_id, read, result, summary, write, array
from qa_native import verify, ordered_boundary, coords
from curve_math import bezier_samples


def freeze(names):
    bucket = next(c for c in bpy.data.collections if c.get("ribbon_check"))
    state = bucket.hide_viewport
    paths = {}
    try:
        bucket.hide_viewport = False
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        for name in names:
            (p, a, b), closed = coords(bpy.context.scene.objects[name])
            check(not closed, "Score one monotone open span at a time")
            trace = bezier_samples(p, a, b, False, 32)
            paths[name] = (
                ordered_boundary(bpy.context.scene.objects["QA " + name], trace[::2], False, dg) * 1000
            )
    finally:
        bucket.hide_viewport = state
    return paths


def perimeter(boundary):
    # Select by mesh connectivity only, without access to the tested curve.
    # Restrict to one dominant closed contour and much shorter holes.
    unused = set(boundary)
    groups = []
    while unused:
        group = [unused.pop()]
        for e in group:
            for v in e.verts:
                adjacent = [k for k in v.link_edges if k.is_boundary]
                if len(adjacent) != 2:
                    return None, []
                for k in adjacent:
                    if k in unused:
                        group.append(k)
                        unused.remove(k)
        groups.append((sum(k.calc_length() for k in group) * 1000, group))
    groups.sort(key=lambda g: -g[0])
    sizes = [g[0] for g in groups]
    if not groups or (len(groups) > 1 and sizes[0] < 3.0 * sizes[1]):
        return None, sizes
    return groups[0][1], sizes


def reference_edges(obj, datum, weld, mode):
    # The temporary bmesh is discarded. No source datablock is edited.
    m = bmesh.new()
    try:
        m.from_mesh(obj.data)
        m.transform(obj.matrix_world)
        if weld:
            bmesh.ops.remove_doubles(m, verts=list(m.verts), dist=weld / 1000)
        boundary = [edge for edge in m.edges if edge.is_boundary]
        info = dict(selection=mode, all_segments=len(boundary))
        check(
            mode in ("all", "perimeter"),
            "Use all boundaries or the dominant perimeter of one isolated sheet",
        )
        if mode == "perimeter":
            boundary, sizes = perimeter(boundary)
            info["contour_lengths_mm"] = sizes
            if boundary is None:
                return None, info
        info["selected_segments"] = len(boundary)
        e = np.array([[v.co[:] for v in edge.verts] for edge in boundary], float).reshape(-1, 2, 3)
    finally:
        m.free()
    axis = datum["front"]
    check(axis in ("x", "-x", "y", "-y"), "Unknown front direction")
    if axis == "x":
        e *= [-1, -1, 1]
    if axis == "y":
        e = e[:, :, [1, 0, 2]] * [-1, 1, 1]
    if axis == "-y":
        e = e[:, :, [1, 0, 2]] * [1, -1, 1]
    return e * 1000 - array(datum["offset_mm"], (3,), "reference origin"), info


def compare(path, edges, item, issues):
    name = item["guide"]
    dim = "xyz".index(item["axis"])
    box = array(item["bounds_mm"], (2, 3), "bounds")
    check((box[1] > box[0]).all(), "Ordered bounds required")
    check(0 < item["limit_mm"] < 100 and 0.1 <= item["step_mm"] <= 20, "Physical tolerances required")
    if np.all(np.diff(path[:, dim]) < 0):
        path = path[::-1]
    if not np.all(np.diff(path[:, dim]) > 0):
        flag(issues, "EDGE_BACKTRACK", name, "Use a monotone station axis. Split at genuine extrema.")
        return {}
    lo, hi = path[0, dim], path[-1, dim]
    n = 1 + int(np.ceil((hi - lo) / item["step_mm"]))
    check(3 <= n <= 50000, "Use 3..50000 edge stations")
    levels = np.linspace(lo, hi, n)
    x = np.column_stack([np.interp(levels, path[:, dim], q) for q in path.T])
    a, b = edges[:, 0], edges[:, 1]
    ids = ((np.maximum(a, b) >= box[0]) & (np.minimum(a, b) <= box[1])).all(1)
    ids &= abs(a[:, dim] - b[:, dim]) > 1e-7
    a, b = a[ids], b[ids]
    found, miss, ambiguous = [], [], []
    for j, z in enumerate(levels):
        t = (z - a[:, dim]) / (b[:, dim] - a[:, dim])
        q = (t >= -1.0e-8) & (t <= 1 + 1.0e-8)
        p = a[q] + (b[q] - a[q]) * t[q, None]
        p = p[((p >= box[0]) & (p <= box[1])).all(1)]
        if not len(p):
            miss.append(j)
        elif np.max(np.linalg.norm(p - p[0], axis=1)) > 0.002:
            ambiguous.append(j)
        else:
            found.append((j, p.mean(axis=0)))
    data = dict(
        samples=n,
        unique=len(found),
        missing=len(miss),
        ambiguous=len(ambiguous),
        source_segments=len(a),
        span_mm=[lo, hi],
        step_mm=(hi - lo) / (n - 1),
        limit_mm=item["limit_mm"],
    )
    if "span_mm" in item:
        expected = array(item["span_mm"], (2,), "span_mm")
        error = float(np.max(np.abs(expected - [lo, hi])))
        check(
            expected[1] > expected[0] and 0 < item["endpoint_mm"] <= item["limit_mm"],
            "Use ordered bounds and a positive endpoint tolerance",
        )
        data["endpoint_drift_mm"] = error
        if error > item["endpoint_mm"]:
            flag(
                issues,
                "EDGE_COVERAGE",
                name,
                "Restore the frozen station extent of this guide.",
                actual_mm=[lo, hi],
                target_mm=expected,
                peak_mm=error,
            )
    else:
        flag(
            issues,
            "EDGE_SPAN_UNSPECIFIED",
            name,
            "Declare span_mm and endpoint_mm before scoring.",
            "REVIEW",
        )
    if miss or ambiguous:
        flag(
            issues,
            "EDGE_NOT_UNIQUE",
            name,
            "Check open boundaries and the physical selection box. Never choose the nearest competing edge.",
            "REVIEW",
            **data,
        )
    if found:
        delta = np.array([x[j] - p for j, p in found])
        d = summary(np.linalg.norm(delta, axis=1))
        k = d["worst"]
        j, p = found[k]
        data.update(
            error_mm=d,
            signed_mean_mm=delta.mean(0),
            worst_station_mm=float(levels[j]),
            worst_delta_mm=delta[k],
            reference_mm=p,
        )
        if not miss and not ambiguous:
            # A small, nearly uniform displacement is easy to miss in a peak-only
            # budget. It often means two outlines came from different 3D edges.
            mean = delta.mean(axis=0)
            offset = float(np.linalg.norm(mean))
            fraction = float(np.mean((delta @ mean) > 0))
            bias = float(item.get("bias_mm", item["limit_mm"] * 0.5))
            check(0 < bias <= item["limit_mm"], "Use a bias tolerance inside the peak budget")
            data["bias_mm"] = offset
            data["bias_fraction"] = fraction
            if offset > bias and fraction >= 0.80:
                flag(
                    issues,
                    "EDGE_SYSTEMATIC_BIAS",
                    name,
                    "Inspect physical edge identity, inner roll, common datum and pixel conventions. Add a tilted view.",
                    "REVIEW",
                    mean_mm=mean,
                    aligned=fraction,
                    limit_mm=bias,
                    xyz_m=x[j] / 1000,
                )
            # A sampled secant is stable across different tessellations. It is
            # diagnostic only, particularly at intentional corners and short arcs.
            gt = np.array([p for _, p in found])
            w = min(n - 1, max(1, round(10.0 / data["step_mm"])))

            def directions(p):
                a = p[w:] - p[:-w]
                return a / np.linalg.norm(a, axis=1, keepdims=True)

            theta = np.degrees(np.arccos(np.clip((directions(x) * directions(gt)).sum(axis=1), -1, 1)))
            data["secant_deg"] = summary(theta)
            data["secant_span_mm"] = w * data["step_mm"]
            if "secant_deg" in item and max(theta) > item["secant_deg"]:
                flag(
                    issues,
                    "EDGE_DIRECTION",
                    name,
                    "Check real turning between these two stations.",
                    "REVIEW",
                    station_mm=levels[int(np.argmax(theta))],
                    maximum_deg=max(theta),
                )
        if d["maximum"] > item["limit_mm"]:
            flag(
                issues,
                "EDGE_REFERENCE_MISS",
                name,
                "Revisit the original correspondence and nearby curvature.",
                peak_mm=d["maximum"],
                xyz_m=x[j] / 1000,
            )
    return data


def run(path, override=None):
    cfg = read(path)
    manifest = override or (path.parent / cfg["controls"])
    spec = read(manifest)
    state = verify(spec)
    check(state["status"] == "PASS", "First resolve the native 3D rail verification")
    names = [s["guide"] for s in cfg["edges"]]
    check(
        names and len(set(names)) == len(names) and set(names) == set(state["rails"]),
        "Score all verified spans on both physical sides exactly once",
    )
    paths = freeze(names)
    ref = (path.parent / cfg["reference"]).resolve(strict=True)
    weld = float(cfg.get("weld_mm", 0.01))
    check(
        ref.suffix.lower() == ".glb" and 0 <= weld <= 0.05, "Use GLB in meters with <=0.05 mm seam weld"
    )
    report = dict(
        issues=[],
        edges={},
        source=file_id(ref),
        controls=file_id(manifest),
        trial=file_id(bpy.data.filepath),
        scope="Same-station comparison against open reference edges only",
        datum=spec["datum"],
        weld_mm=weld,
    )
    # Only inside a private background invocation after measuring the saved trial.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(ref))
    bpy.context.view_layer.update()
    cache = {}
    for item in cfg["edges"]:
        key = (item["object"], item.get("boundary", "all"))
        if key not in cache:
            cache[key] = reference_edges(bpy.context.scene.objects[key[0]], spec["datum"], weld, key[1])
        name = item["guide"]
        edges, info = cache[key]
        if edges is None:
            flag(
                report["issues"],
                "REFERENCE_PERIMETER_AMBIGUOUS",
                name,
                "Isolate a single sheet with a unique dominant perimeter. Inspect branches and missing faces.",
                "REVIEW",
                **info,
            )
            report["edges"][name] = dict(reference=info)
            continue
        report["edges"][name] = compare(paths[name], edges, item, report["issues"])
        report["edges"][name]["reference"] = info
    report["status"] = result(report["issues"])
    return report


if __name__ == "__main__":
    spec, dst, *extra = map(Path, sys.argv[sys.argv.index("--") + 1 :])
    check(
        bpy.app.background and bpy.data.filepath and not dst.exists(),
        "New report and saved background trial required",
    )
    write(dst, run(spec, *extra))
