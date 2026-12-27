"""Compare evaluated uncut skins on one fixed orthographic sample grid, offline."""

import json
from pathlib import Path

import numpy as np

from infer import Master, VIEWS
from quality import array, check, file_id, flag, read, result, write


def wire(P, Q, axes, sign, bounds):
    edges = np.unique(np.sort(np.c_[Q.ravel(), np.roll(Q, -1, 1).ravel()], 1), axis=0)
    E = P[edges][:, :, axes]
    lo, hi = bounds[:2], bounds[2:]
    keep = (
        (E[:, :, 2].mean(1) * sign >= 0) & (E[:, :, :2].min(1) <= hi).all(1) & (E[:, :, :2].max(1) >= lo).all(1)
    )
    return E[keep, :, :2].round(2).tolist() if keep.sum() <= 12000 else []


def sample(folder, view, material, bounds, uv):
    edges = []
    if folder.is_file():
        # A native Blender capture already contains the artist's object selection.
        # Never silently ignore an explicit material filter.
        check(material is None, "Select objects in focus and omit material when comparing captures")
        from focus import geometry

        items = geometry(folder)
        points, tri, start = [], [], 0
        axes = list(VIEWS[view][:3])
        for _, data in items:
            points.append(data["points"])
            tri.append(data["tri"] + start)
            start += len(data["points"])
            if "quads" in data:
                for T in [np.eye(4), *data.get("reflections", ())]:
                    P = data["base"] @ T[:3, :3].T + T[:3, 3]
                    edges.extend(wire(P, data["quads"], axes, VIEWS[view][3], bounds))
        path = folder
        skin = Master(dict(points=np.vstack(points), tri=np.vstack(tri)), view)
    else:
        path = folder / "skin.npz"
        skin = Master(path, view, material if material is not None else "paint")
        plan = folder / "plan.npz"
        if plan.is_file():
            with np.load(plan) as z:
                edges = wire(z["control"], z["quads"], skin.axes, skin.sign, bounds)
    xyz = skin.project(uv, partial=True)
    return (xyz[:, skin.axes[2]] * skin.sign, edges if len(edges) <= 12000 else [], file_id(path))


def slopes(a, steps, spacing):
    """Central secants on the actual measurement grid. Never span a missing sample."""
    z = a.reshape(steps[::-1])
    n = np.full((*z.shape, 3), np.nan)
    n[1:-1, 1:-1, 0] = (z[1:-1, :-2] - z[1:-1, 2:]) / (2 * spacing[0])
    n[1:-1, 1:-1, 1] = (z[:-2, 1:-1] - z[2:, 1:-1]) / (2 * spacing[1])
    n[:, :, 2] = np.where(np.isfinite(z), 1.0, np.nan)
    n = n.reshape(-1, 3)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def stats(a, ref, uv, valid):
    d = np.abs(a[valid] - ref[valid])
    peak = int(np.argmax(d))
    return dict(
        median_mm=round(float(np.median(d)), 5),
        p95_mm=round(float(np.percentile(d, 95)), 5),
        max_mm=round(float(d[peak]), 5),
        worst_uv_mm=uv[valid][peak].round(2).tolist(),
    )


def run(src, dst):
    d = read(src)
    check(
        set(d)
        <= {
            "master",
            "body",
            "before",
            "view",
            "material",
            "box_mm",
            "samples",
            "limit_mm",
            "normal_limit_deg",
        },
        "delta takes master, body, view, box_mm and optional before, material, samples, limit_mm, normal_limit_deg",
    )
    view, mat = d["view"], d.get("material")
    check(view in VIEWS, "Choose right, left, rear, front or top")
    box = array(d["box_mm"], (4,), "box_mm")
    check((box[:2] < box[2:]).all(), "box_mm is [u_min, v_min, u_max, v_max]")
    steps = d.get("samples", [101, 61])
    check(
        isinstance(steps, list)
        and len(steps) == 2
        and all(type(k) is int and 5 <= k <= 501 for k in steps)
        and np.prod(steps) <= 80000,
        "Use 5 to 501 samples on each axis, at most 80000 combined",
    )
    limit = d.get("limit_mm")
    check(limit is None or (np.isfinite(limit) and limit > 0), "limit_mm must be positive")
    angle = d.get("normal_limit_deg")
    check(angle is None or (np.isfinite(angle) and 0 < angle <= 180), "normal_limit_deg must be in (0,180]")
    grid = np.meshgrid(*(np.linspace(box[i], box[i + 2], n) for i, n in enumerate(steps)))
    uv = np.stack(grid, axis=2).reshape(-1, 2)
    values, cages, files, kinds = {}, {}, {}, {}
    for k in ("master", "before", "body"):
        if k in d:
            folder = (src.parent / d[k]).resolve(strict=True)
            values[k], cages[k], files[k] = sample(folder, view, mat, box, uv)
            kinds[k] = "capture" if folder.is_file() else "live"
    check("master" in values and "body" in values, "Supply the uncut master and the new body")
    valid = np.isfinite(np.stack(list(values.values()))).all(0)
    covered = int(valid.sum())
    check(covered, "No common visible samples. Check view, box_mm and material")
    rows = {k: stats(a, values["master"], uv, valid) for k, a in values.items() if k != "master"}
    spacing = (box[2:] - box[:2]) / (np.asarray(steps) - 1)
    normals = {k: slopes(np.where(valid, z, np.nan), steps, spacing) for k, z in values.items()}
    angles = {}
    for k, n in normals.items():
        ref = normals["master"]
        angles[k] = np.degrees(np.arctan2(np.linalg.norm(np.cross(n, ref), axis=1), np.sum(n * ref, axis=1)))
        ok = np.isfinite(angles[k])
        if k in rows and ok.any():
            rows[k].update(
                normal_p95_deg=round(float(np.percentile(angles[k][ok], 95)), 5),
                normal_max_deg=round(float(angles[k][ok].max()), 5),
                normal_worst_uv_mm=uv[np.nanargmax(angles[k])].round(2).tolist(),
            )
    issues = []
    if covered != len(uv):
        flag(
            issues,
            "GRID_INCOMPLETE",
            view,
            "Check occlusions. Unmeasured stations never count as zero.",
            "REVIEW",
        )
    if limit is None:
        flag(
            issues,
            "NO_BUDGET",
            view,
            "No movement budget was supplied. Inspect the measured departures.",
            "REVIEW",
        )
    else:
        # A hole in the optional 'before' surface cannot excuse a measured failure.
        observed = np.isfinite(values["body"]) & np.isfinite(values["master"])
        if np.max(np.abs(values["body"][observed] - values["master"][observed])) > limit:
            flag(
                issues,
                "MASTER_DRIFT",
                view,
                "The peak exceeds the specified depth limit.",
                "FAIL",
                **stats(values["body"], values["master"], uv, observed),
            )
    if angle is not None:
        ref = slopes(values["master"], steps, spacing)
        test = slopes(values["body"], steps, spacing)
        dev = np.degrees(np.arctan2(np.linalg.norm(np.cross(test, ref), axis=1), np.sum(test * ref, axis=1)))
        if not np.isfinite(dev).any():
            flag(issues, "NORMAL_UNMEASURED", view, "No valid interior stencil. Check coverage.", "REVIEW")
        elif np.nanmax(dev) > angle:
            flag(
                issues,
                "NORMAL_DRIFT",
                view,
                "The section slope exceeds the requested angle change.",
                "FAIL",
                peak_deg=float(np.nanmax(dev)),
                at_mm=uv[np.nanargmax(dev)].round(2).tolist(),
            )
    if "before" in rows and any(rows["body"][k] > rows["before"][k] for k in ("p95_mm", "max_mm")):
        flag(issues, "DRIFT_WORSE", view, "One or more local errors grew.", "REVIEW")
    data = dict(
        status=result(issues),
        scope="Visible depth of the uncut skin in one orthographic frame, in mm",
        inputs=files,
        kinds=kinds,
        samples=steps,
        view=view,
        material=mat or ("selection" if "capture" in kinds.values() else "paint"),
        box_mm=box.tolist(),
        limit_mm=limit,
        normal_limit_deg=angle,
        normal_samples=int(np.isfinite(angles["body"]).sum()),
        total=len(uv),
        measured=covered,
        scores=rows,
        issues=issues,
        brief=dict(measured=covered, **rows["body"], look_at="compare.html"),
    )
    write(dst / "report.json", data)
    np.savez_compressed(dst / "samples.npz", uv=uv, valid=valid, **values)
    canvas = dict(
        data,
        grid={k: [round(float(x), 5) if ok else None for x, ok in zip(a, valid)] for k, a in values.items()},
        angles={k: [round(float(x), 5) if np.isfinite(x) else None for x in a] for k, a in angles.items()},
        wire=cages,
    )
    encoded = json.dumps(canvas, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    template = Path(__file__).resolve().parents[1] / "assets/compare.html"
    (dst / "compare.html").write_text(
        template.read_text(encoding="utf8").replace("/*DATA*/null", encoded), encoding="utf8"
    )
    return data
