"""Suggest small 3D Catmull-Clark control edits using multi-view gap observations."""

from collections import Counter
import cv2 as cv
import numpy as np

from curve_math import basis, fit
from evidence import hidden
from photo_data import base, fold, lens_correction, load_image
from quality import array, check, file_id, flag, projection, read, result, valid_name, write
from seam_pixels import tangent_frame, observations
from seam_votes import station, compare


def control_step(ctrl, B, targets, supported, pins, closed):
    count = len(ctrl)
    D = np.roll(np.eye(count), 1, axis=0) + np.roll(np.eye(count), -1, axis=0) - 2 * np.eye(count)
    if not closed:
        D = D[1:-1]
    A = np.vstack([B[supported], np.sqrt(0.075 * len(B) / count) * D, 0.15 * np.eye(count)])
    rhs = np.vstack([targets[supported], np.zeros((len(D) + count, 3))])
    locked = np.zeros(count, bool)
    locked[pins] = True
    if not closed:
        locked[[0, -1]] = True
    # Controls spanning an unsupported interval stay frozen.
    influence = (B[supported] ** 2).sum(0) / np.maximum(1e-8, (B**2).sum(0))
    locked |= influence < 0.35
    free = np.flatnonzero(~locked)
    step = np.zeros_like(ctrl)
    if len(free):
        for _ in range(4):
            err = np.linalg.norm(A @ step - rhs, axis=1)
            w = np.ones(len(A))
            w[: supported.sum()] = np.sqrt(
                np.minimum(1.0, 3.0 / np.maximum(0.001, err[: supported.sum()]))
            )
            step[free] = np.linalg.lstsq(A[:, free] * w[:, None], rhs * w[:, None], rcond=None)[0]
    return step, free


def refine(rail, matrices, images, settings, issues):
    name = valid_name(rail["id"])
    check(len(name) <= 40, "Use at most 40 characters for a path name")
    check(rail.get("kind") == "parting", "This search applies only to confirmed physical panel gaps.")
    check(
        rail.get("evidence") == "physical" and bool(rail.get("source")),
        "Identify independent evidence for the panel junction before measuring its path.",
    )
    start = len(issues)
    closed = bool(rail.get("closed", False))
    if "cage_mm" in rail:
        ctrl = array(rail["cage_mm"], (None, 3), "3D cage")
    else:
        marks = array(rail["marks_mm"], (None, 3), "initial spatial marks") * 0.001
        ctrl = fit(marks, 0.001, closed, rail.get("max_cv", 16))[0] * 1000
    check(
        (4 if closed else 3) <= len(ctrl) <= 96 and np.max(abs(ctrl)) <= 20000,
        "Use an editable 3D cage in mm with enough controls for the span.",
    )
    check(np.min(np.linalg.norm(np.diff(ctrl, axis=0), axis=1)) > 0.1, "Collapse in initial cage.")
    pins = rail.get("pinned", [])
    check(
        isinstance(pins, list) and all(type(i) is int and 0 <= i < len(ctrl) for i in pins),
        "Invalid pinned control index",
    )
    train = rail["fit"]
    hold = rail["hold"]
    train_names = {base(k) for k in train}
    hold_names = {base(k) for k in hold}
    check(not train_names & hold_names, "Keep both sides of each entire photo in one partition")
    check(
        len(train_names) >= 3 and len(hold_names) >= 1,
        "Need three physical fitting views and a separate holdout",
    )
    check(all(k in matrices and base(k) in images for k in [*train, *hold]), "Missing registered image")
    mirror = bool(rail.get("mirror"))
    check(
        mirror or not any(k.endswith("~") for k in [*train, *hold]),
        "Declare mirror before paired measurements",
    )
    radius = float(rail.get("search_mm", 18.0))
    check(1 <= radius <= 45, "A local search requires search_mm between 1 and 45")
    n = int(
        np.clip(
            np.ceil(np.linalg.norm(np.diff(ctrl, axis=0), axis=1).sum() / 12), max(7 * len(ctrl), 36), 900
        )
    )
    t = np.linspace(0, 1, n, endpoint=not closed)
    B = basis(len(ctrl), t, closed)
    x = B @ ctrl
    tangent = (np.roll(x, -1, 0) - np.roll(x, 1, 0)) if closed else np.gradient(x, axis=0)
    norm = np.linalg.norm(tangent, axis=1)
    check(min(norm) > 0.01, "Degenerate spatial tangent")
    tangent /= norm[:, None]
    frames = tangent_frame(tangent)

    def scan(views):
        return observations(x * 0.001, t, tangent, frames, matrices, views, images, radius)

    rows = scan(train)
    sigma = rail.get("sigma_px", 0.8)
    check(0.4 <= sigma <= 1.25, "Set sigma_px from measured image uncertainty between 0.4 and 1.25")
    votes = [station(a, radius, min_angle=settings["min_angle_deg"], sigma_px=sigma) for a in rows]
    good = np.array([v["state"] == "supported" for v in votes])
    targets = np.zeros_like(x)
    for i, v in enumerate(votes):
        v["t"] = t[i]
        if good[i]:
            targets[i] = frames[i] @ v["offset_mm"]
    if good.mean() < 0.60:
        flag(
            issues,
            "SEAM_NO_CONSENSUS",
            name,
            "Find more matching pairs of visible banks and add angular separation.",
            "REVIEW",
        )
    step, free = control_step(ctrl, B, targets, good, pins, closed)
    moved = B @ step
    if len(free) == 0:
        flag(issues, "SEAM_FROZEN", name, "No safe controls. Revisit the initial 3D junctions.", "REVIEW")
    maximum = float(np.max(np.linalg.norm(moved, axis=1)))
    if maximum > radius or np.max(np.linalg.norm(step, axis=1)) > 1.7 * radius:
        flag(issues, "SEAM_OVERSTEP", name, "Refit the sparse starting points before a local refinement.")
    # Reproject the entire new 3D curve, including its changed tangent and perspective.
    trial = x + moved
    new_tangent = np.roll(trial, -1, 0) - np.roll(trial, 1, 0) if closed else np.gradient(trial, axis=0)
    new_tangent /= np.maximum(np.linalg.norm(new_tangent, axis=1)[:, None], 1e-12)

    def rescan(views):
        return observations(
            trial * 0.001, t, new_tangent, tangent_frame(new_tangent), matrices, views, images, radius
        )

    # Hold observations first enter here. They are never used to fit or select a step.
    test = scan(hold)
    old = compare(test)
    new = compare(rescan(hold))
    observed = compare(rescan(train))
    for k in hold:
        if (
            k not in old
            or k not in new
            or new[k]["visible"] < max(8, old[k]["visible"])
            or new[k]["matched"] < 0.65
        ):
            flag(
                issues,
                "SEAM_HOLDOUT",
                name + "/" + k,
                "Check illumination, occlusion and the 3D guide in this independent view.",
                "REVIEW",
            )
        elif new[k]["matched"] + 0.05 < old[k]["matched"] or (
            old[k]["median_px"] is not None and new[k]["median_px"] > old[k]["median_px"] + 0.35
        ):
            flag(
                issues,
                "SEAM_REGRESSED",
                name + "/" + k,
                "Preserve the initial guide. The unused camera became less consistent.",
            )
    for k, v in {**observed, **new}.items():
        if v["bright_only_fraction"] >= 0.25:
            flag(
                issues,
                "SEAM_HIGHLIGHT_ONLY",
                name + "/" + k,
                "Inspect the marked intervals under different lighting. Bright profiles have zero influence on the fit.",
                "REVIEW",
                fraction=v["bright_only_fraction"],
            )
    if mirror:
        for neg in (False, True):
            keys = [k for k in hold if k.endswith("~") == neg]
            if not keys:
                flag(
                    issues,
                    "SEAM_MISSING_SIDE",
                    name,
                    "Reserve real observations from the direct and opposite physical sides.",
                    "REVIEW",
                )
    if not np.any(good):
        step[:] = 0
    coverage = np.array([len({d["key"] for d in row}) for row in test])
    if (coverage > 0).mean() < 0.7:
        flag(
            issues,
            "SEAM_SPARSE_CHECK",
            name,
            "Reserve check photos covering the unseen intervals.",
            "REVIEW",
        )
    return dict(
        id=name,
        closed=closed,
        mirror=mirror,
        pinned=pins,
        source=rail["source"],
        support_fraction=float(good.mean()),
        stations=votes,
        reasons=dict(Counter(v["state"] for v in votes)),
        free=free,
        before_mm=ctrl,
        moves_mm=step,
        proposed_mm=ctrl + step,
        max_limit_shift_mm=maximum,
        fit_before=compare(rows),
        fit_after=observed,
        hold_before=old,
        hold_after=new,
        local_status=result(issues[start:]),
        unresolved_t=t[~good],
        use="Suggestion only. Unsupported intervals remain unresolved.",
    )


def run(src, proof, job, dst):
    case, report, req = map(read, (src, proof, job))
    check(report.get("project_sha256") == file_id(src), "The camera project changed. Register it again.")
    check(
        report.get("mode") == "body" and report.get("pose", {}).get("status") == "PASS",
        "3D refinement requires independently verified exterior cameras",
    )
    check(req.get("paths"), "Provide at least one physical seam hypothesis")
    pose = report["pose"]
    matrices = fold({k: projection(c) for k, c in pose["cameras"].items()})
    images = {}
    color = {}
    issues = []
    rows = []
    seen = set()
    for path in req["paths"]:
        check(path["id"].casefold() not in seen, "Repeated path name")
        seen.add(path["id"].casefold())
        for k in [*path["fit"], *path["hold"]]:
            name = base(k)
            raw = case["photos"][name]
            check(not hidden(path, raw), "Excluded or incompatible view " + k)
            if name not in images:
                check(
                    raw.get("image")
                    and file_id(src.parent / raw["image"]) == report["source_hashes"].get(name),
                    "Missing or altered frame " + name,
                )
                im, w, h = load_image(raw, src.parent)
                im, _ = lens_correction(raw, im, w, h)
                color[name] = im
                images[name] = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        rows.append(refine(path, matrices, images, pose["limits"], issues))
    flag(
        issues,
        "SEAM_REVIEW",
        "project",
        "Inspect proposed and fixed paths in 3D. Verify physical banks, lighting and independent marks in photos. A stable dark pattern alone cannot establish a panel junction.",
        "REVIEW",
    )
    data = dict(
        status=result(issues),
        scope="3D seam placement suggestions only",
        issues=issues,
        paths=rows,
        synthetic=report.get("synthetic", False),
        project_sha256=file_id(src),
        registration_sha256=file_id(proof),
        request_sha256=file_id(job),
        cameras=pose["cameras"],
        ready_for_panel_trial=False,
    )
    write(dst / "report.json", data)
    from seam_review import export

    export(data, matrices, color, dst / "review.html")
    return data
