"""Fit a single editable quad patch to ordered 3D source curves with dual-resolution tests."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from quality import read, write, array, check, summary, flag, result
from curve_math import bezier_samples, basis, interp
from qa_native import coords
from mesh_tracking import positions, triangles
from ribs import test_profiles, add_profiles
from stations import prepare_guide, redistribute


def read_guide(g, mm):
    if "curve" in g:
        ob = bpy.context.scene.objects[g["curve"]]
        check(
            # The guard only sets this basis after the user accepted this exact set of estimates.
            ob.get("role") != "candidate" or bpy.context.scene.get("guide_basis") == "estimated",
            "Cannot skin an unverified highlight or candidate rail",
        )
        (a, l, r), closed = coords(ob)
        check(not closed, "Split the closed guide at matching corners before lofting")
        points = bezier_samples(a, l, r, False, 64) * mm
    else:
        points = array(g["points_mm"], (None, 3), "points_mm")
    check(
        len(points) >= 2 and np.min(np.linalg.norm(np.diff(points, axis=0), axis=1)) > 1e-6,
        "Remove coincident guide points",
    )
    return prepare_guide(g, points, len(a) if "curve" in g else len(points))


def hermite(t, data, s):
    """Monotone cubic interpolation per world component between observed cross rails."""
    h = np.diff(t)
    delta = np.diff(data, axis=0) / h[:, None, None]
    slope = np.zeros_like(data)
    slope[0] = delta[0]
    slope[-1] = delta[-1]
    for j in range(1, len(t) - 1):
        a, b = delta[j - 1], delta[j]
        w0 = 2 * h[j] + h[j - 1]
        w1 = h[j] + 2 * h[j - 1]
        np.divide((w0 + w1) * a * b, w0 * b + w1 * a, where=a * b > 0, out=slope[j])
    i = np.clip(np.searchsorted(t, s, side="right") - 1, 0, len(t) - 2)
    size = h[i, None, None]
    u = ((s - t[i]) / h[i])[:, None, None]
    return (
        (1 + 2 * u) * (1 - u) ** 2 * data[i]
        + u * (1 - u) ** 2 * size * slope[i]
        + u * u * (3 - 2 * u) * data[i + 1]
        + u * u * (u - 1) * size * slope[i + 1]
    )


def inverse(M, axis):
    x = M.swapaxes(0, axis)
    n = len(x)
    B = basis(n, np.linspace(0, 1, n))
    return np.linalg.solve(B, x.reshape(n, -1)).reshape(x.shape).swapaxes(0, axis)


def build_control(rails, t, rows, cols, spec, physical, plan):
    u = np.linspace(0, 1, cols)
    seed = hermite(t, np.stack([interp(guide, u) for guide in rails]), np.linspace(0, 1, rows))
    seed = add_profiles(seed, rails, t, spec, physical, plan)
    # Invert both cubic smoothing dimensions, fixing the corners at the named landmarks.
    return inverse(inverse(seed, 1), 0)


def eval_grid(ob, mm, m, n, level):
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        p = positions(me, np.array(ev.matrix_world), mm)
        dims = ((m - 1) * 2**level + 1, (n - 1) * 2**level + 1)
        check(len(p) == dims[0] * dims[1], "Unexpected modifier topology")
        keys = []
        for name, count in zip(("station_v", "station_u"), dims):
            values = np.empty(len(p), "f")
            me.attributes[name].data.foreach_get("value", values)
            x = values * (count - 1)
            check(
                np.max(abs(x - np.rint(x))) < 0.02,
                "Parameter interpolation changed on this Blender build",
            )
            keys.append(np.rint(x).astype(int))
        grid = np.empty((*dims, 3))
        check(
            len(np.unique(keys[0] * dims[1] + keys[1])) == len(p),
            "Duplicate evaluation grid entries",
        )
        grid[tuple(keys)] = p
        return grid, p, triangles(me)
    finally:
        ev.to_mesh_clear()


def mesh(name, controls, level, mm, reverse):
    m, n, _ = controls.shape
    faces = []
    for i in range(m - 1):
        for j in range(n - 1):
            k = i * n + j
            f = (k, k + 1, k + n + 1, k + n)
            faces.append(f[::-1] if reverse else f)
    data = bpy.data.meshes.new(name + " cage")
    data.from_pydata((controls.reshape(-1, 3) / mm).tolist(), [], faces)
    data.update()
    for poly in data.polygons:
        poly.use_smooth = True
    u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, m))
    for k, a in [("station_u", u), ("station_v", v)]:
        field = data.attributes.new(k, "FLOAT", "POINT")
        field.data.foreach_set("value", a.flatten().astype("f"))
    ob = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(ob)
    sub = ob.modifiers.new("Design Catmull-Clark", "SUBSURF")
    sub.levels = sub.render_levels = level
    sub.boundary_smooth = "PRESERVE_CORNERS"
    return ob


def at_rows(grid, v):
    return np.stack([interp(line, v) for line in grid.transpose(1, 0, 2)], axis=1)


def deviation(grid, guides, ts):
    fit = at_rows(grid, ts)
    # Dense equal-parameter checks retain both shape and station identity.
    actual = np.stack([interp(line, np.linspace(0, 1, 1025)) for line in fit])
    return np.linalg.norm(guides - actual, axis=2)


def health(grid):
    u = np.diff(grid, axis=1)
    v = np.diff(grid, axis=0)
    n = np.cross(u[:-1], v[:, :-1])
    m = np.cross(u[1:], v[:, 1:])
    areas = np.linalg.norm(n, axis=2)
    n /= np.maximum(1.0e-10, areas[..., None])
    m /= np.maximum(1.0e-10, np.linalg.norm(m, axis=2)[..., None])
    cosines = [
        (n * m).sum(2).min(),
        (n[:-1] * n[1:]).sum(2).min(),
        (n[:, :-1] * n[:, 1:]).sum(2).min(),
    ]
    ratio = np.linalg.norm(u[:-1], axis=2) / np.maximum(np.linalg.norm(v[:, :-1], axis=2), 1e-10)
    return dict(
        min_area_mm2=float(areas.min()),
        peak_angle_deg=float(np.degrees(np.arccos(np.clip(min(cosines), -1.0, 1.0)))),
        worst_aspect=float(max(ratio.max(), 1 / max(1.0e-8, ratio.min()))),
    )


def evaluate(spec, ob, cage, guides, ts, mm, physical, plan):
    level = spec.get("level", 2)
    grid, p, faces = eval_grid(ob, mm, *cage.shape[:2], level)
    sub = ob.modifiers[0]
    sub.show_viewport = False
    try:
        raw, _, _ = eval_grid(ob, mm, *cage.shape[:2], 0)
    finally:
        sub.show_viewport = True
        bpy.context.view_layer.update()
    raw_error = deviation(raw, guides, ts)
    high_error = deviation(grid, guides, ts)
    low = at_rows(raw, np.linspace(0, 1, len(grid)))
    low = np.stack([interp(line, np.linspace(0, 1, grid.shape[1])) for line in low])
    separation = np.linalg.norm(low - grid, axis=2)
    issues = []
    stats = dict(
        shape=list(cage.shape[:2]),
        quads=(len(cage) - 1) * (cage.shape[1] - 1),
        smooth_health=health(grid),
        base_health=health(raw),
    )
    stats["station_plan"] = plan
    stats["ribs"] = test_profiles(spec, grid, raw, ts, physical, plan, guides, issues)
    for tag in ("smooth_health", "base_health"):
        h = stats[tag]
        if h["min_area_mm2"] < 1e-5 or h["peak_angle_deg"] > spec.get("max_turn_deg", 38.0):
            flag(
                issues,
                "TWIST_OR_FOLD",
                tag,
                "Check rail order and matching stations. Split the patch at a hard corner.",
                metrics=h,
            )
        if h["worst_aspect"] > spec.get("max_aspect", 12.0):
            flag(
                issues,
                "STRETCHED_QUADS",
                tag,
                "Redistribute row and column budgets.",
                "REVIEW",
                metrics=h,
            )
    for key, values in [
        ("smooth", high_error),
        ("base", raw_error),
        ("separation", separation),
    ]:
        ix = np.unravel_index(values.argmax(), values.shape)
        peak = values[ix]
        limit = float(spec[key + "_mm"])
        check(0 < limit < 500, "Use positive patch budgets in mm")
        stats[key] = dict(mm=summary(values.flatten()), worst_row_col=list(ix))
        if peak > limit:
            flag(
                issues,
                key.upper() + "_PATCH",
                spec["object"],
                "Add a control row near the worst station or improve the reference curves.",
                mm=peak,
                limit=limit,
            )
    tree = BVHTree.FromPolygons(p.tolist(), faces.tolist(), all_triangles=True)
    overlap = next(
        ((a, b) for a, b in tree.overlap(tree) if a < b and not set(faces[a]) & set(faces[b])),
        None,
    )
    if overlap is not None:
        flag(
            issues,
            "LOFT_INTERSECTION",
            spec["object"],
            "Check correspondences and panel orientation.",
            triangles=overlap,
        )
    checks = spec.get("checks_mm", [])
    if not checks and not stats["ribs"].get("heldout_count"):
        flag(
            issues,
            "LOFT_UNVERIFIED",
            spec["object"],
            "Supply independent shape stations between source curves.",
            "REVIEW",
        )
    elif checks:
        pts = array(checks, (None, 3), "checks_mm")
        dist = [tree.find_nearest(Vector(q))[3] for q in pts]
        stats["probes"] = summary(dist)
        if max(dist) > spec["probe_mm"]:
            flag(
                issues,
                "LOFT_PROBE_MISS",
                spec["object"],
                "Inspect the profile between the fitted curves.",
                mm=max(dist),
                xyz_m=pts[np.argmax(dist)] / 1000,
            )
    return dict(stats, status=result(issues), issues=issues)


# Missing measurements between guides. Mesh health and guide drift are never on this list.
UNKNOWN_SHAPE = {"NO_CROSS_SECTIONS", "RIB_UNRESOLVED", "RIB_BLIND_BAND", "LOFT_UNVERIFIED"}


def accept_estimate(report):
    """After an accepted estimate, unmeasured crown is recorded. Actual defects still reject."""
    report["assumptions"] = [i for i in report["issues"] if i["code"] in UNKNOWN_SHAPE]
    report["issues"] = [i for i in report["issues"] if i["code"] not in UNKNOWN_SHAPE]
    report["status"] = result(report["issues"]) if report["issues"] else "ESTIMATE"


def run(spec, out, trial=None, controls=None):
    scene = bpy.context.scene
    mm = scene.unit_settings.scale_length * 1000
    check(spec["object"] not in scene.objects, "Choose another patch name")
    if any("curve" in g for g in spec["guides"]) and "inspection" in scene:
        from qa_native import verify

        if not controls:
            write(
                out,
                dict(
                    status="REVIEW",
                    attempts=[],
                    issues=[
                        dict(
                            code="MISSING_MANIFEST",
                            where="scene",
                            severity="REVIEW",
                            action="Provide --controls for a fresh native check of the generated rails.",
                        )
                    ],
                ),
            )
            return
        review = verify(read(controls))
        names = {g["curve"] for g in spec["guides"] if "curve" in g}
        if not names <= review["rails"].keys():
            flag(
                review["issues"],
                "UNTESTED_RAIL",
                "scene",
                "The manifest does not verify every requested rail.",
            )
        if review["issues"]:
            write(
                out,
                dict(
                    status=result(review["issues"]),
                    attempts=[],
                    issues=review["issues"],
                ),
            )
            return
    estimated = scene.get("guide_basis") == "estimated"
    guides = [read_guide(g, mm) for g in spec["guides"]]
    check(len(guides) >= 2, "At least two physical guides are required")
    ts = np.array([r["v"] for r in spec["guides"]])
    check(
        ts[0] == 0 and ts[-1] == 1 and min(np.diff(ts)) > 0,
        "Guide v must increase from 0 to 1",
    )
    level = spec.get("level", 2)
    check(level in (1, 2, 3, 4), "Use level 1..4")
    attempts = []
    check(1 <= len(spec["budgets"]) <= 16, "Set one to sixteen [rows,columns] budgets")
    for m, n in spec["budgets"]:
        check(
            3 <= m <= 80 and 3 <= n <= 128 and (m - 1) * (n - 1) * 4**level <= 200000,
            "Patch budget too large, split the panel",
        )
        matched, physical, plan = redistribute(guides, spec, n)
        cage = build_control(matched, ts, m, n, spec, physical, plan)
        ob = mesh(spec["object"], cage, level, mm, spec.get("reverse_normals", False))
        report = evaluate(spec, ob, cage, matched, ts, mm, physical, plan)
        if estimated:
            accept_estimate(report)
        attempts.append(report)
        if report["status"] in ("PASS", "ESTIMATE"):
            break
        data = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        bpy.data.meshes.remove(data)
    payload = dict(status=report["status"], attempts=attempts, trial=None, issues=report["issues"])
    if estimated:
        payload.update(basis="estimated", assumptions=report["assumptions"])
    if report["status"] in ("PASS", "ESTIMATE") and trial:
        ob["shape_basis"] = "estimated" if estimated else "measured"
        check(trial.suffix == ".blend" and not trial.exists(), "Fresh .blend required")
        from hierarchy import Vehicle

        rig = Vehicle(spec.get("root", "Vehicle"))
        rig.assign([ob], "master")
        payload["layout"] = rig.audit()
        if payload["layout"]["issues"]:
            payload.update(status=payload["layout"]["status"], issues=payload["layout"]["issues"])
            write(out, payload)
            return
        bpy.ops.object.select_all(action="DESELECT")
        ob.select_set(True)
        bpy.context.view_layer.objects.active = ob
        for area in bpy.context.screen.areas:
            if area.type == "VIEW_3D":
                v = area.spaces.active
                v.region_3d.view_location = Vector(cage.mean((0, 1))) / mm
                v.region_3d.view_distance = max(
                    0.2, float(np.ptp(cage.reshape(-1, 3), axis=0).max()) * 1.55 / mm
                )
                v.overlay.show_floor = False
        bpy.ops.wm.save_as_mainfile(filepath=str(trial.resolve()), copy=True)
        payload["trial"] = trial.name
    write(out, payload)
    print("Loft", payload["status"], "grid", report["shape"], "attempts", len(attempts))


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("spec", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--trial", type=Path)
    p.add_argument("--controls", type=Path)
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    check(
        bpy.app.background and a.report.suffix == ".json" and not a.report.exists(),
        "New JSON and background process required",
    )
    if not bpy.data.filepath:
        bpy.ops.wm.read_factory_settings(use_empty=True)
    from vehicle_approval import native_guard

    if not native_guard(a.spec, a.report, "loft", a.controls):
        sys.exit(0)
    run(read(a.spec), a.report, a.trial, a.controls)
