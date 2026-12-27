"""Shape is measured before detail. Reuse exactly the same sheet of evidence across successive candidates."""

from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import numpy as np

from body_sketch import pack, surface, select, check_dimensions, datums, axle_shift
from quality import flag, read, write, result, check, file_id, squareness
from shape_view import prepare, evaluate, scores, sheet
from shape_change import compare, residuals, warning


def source_live(directory, spec):
    """Read a live body in millimetres. Ignore the flanges and hidden seals for the exterior review."""
    with np.load(directory / "finished.npz", allow_pickle=False) as f:
        active = f["kind"] == 0
        panel = np.asarray([str(n).split(".")[0].rstrip("~") for n in f["panel"][active]])
        mats = f["names"][f["mat"][: len(active)][active]]
        desc, which = np.unique(np.stack([panel, mats], 1), return_inverse=True, axis=0)
        V = f["points"]
        nodes, faces = np.unique(f["quads"][active].ravel(), return_inverse=True)
        q = faces.reshape(-1, 4)
        which = which.ravel()
    names, materials = desc.T
    return dict(
        points=V[nodes],
        quads=q,
        quad_part=which,
        tri=np.vstack((q[:, [0, 1, 2]], q[:, [0, 2, 3]])),
        part=np.r_[which, which],
        names=names,
        roles=names,
        materials=materials,
        owners=np.full(len(names), "body"),
        smooth=np.ones(len(names), bool),
    )


def validate_model(data):
    keys = {"points", "tri", "part", "names", "materials", "roles", "owners"}
    check(keys <= set(data), "Expected shape geometry with part names and roles")
    p, t, group = data["points"], data["tri"], data["part"]
    n = len(data["names"])
    check(
        n and all(data[k].shape == (n,) for k in ("names", "roles", "materials", "owners")), "Bad part labels"
    )
    check(p.ndim == 2 and p.shape[1] == 3 and len(p) > 2 and np.isfinite(p).all(), "Bad points")
    check(
        t.ndim == 2
        and t.shape[1] == 3
        and len(t)
        and t.dtype.kind in "iu"
        and t.min() >= 0
        and t.max() < len(p),
        "Bad triangles",
    )
    check(
        group.shape == (len(t),) and group.dtype.kind in "iu" and group.min() >= 0 and group.max() < n,
        "Bad part index",
    )
    return data


def classify(data, rules):
    if not rules:
        return
    values = {k: data[k].tolist() for k in ("roles", "owners", "materials")}
    for desc in reversed(rules):
        check(
            set(desc) <= {"match", "role", "owner", "material"} and isinstance(desc["match"], list),
            "classes uses match patterns",
        )
        ids = np.flatnonzero(select(data, desc["match"]))
        for key in ("role", "owner", "material"):
            if key in desc:
                for i in ids:
                    values[key + "s"][i] = desc[key]
    for key, items in values.items():
        data[key] = np.asarray(items)


def identity(cases, views, d):
    h = hashlib.sha256()
    h.update(json.dumps([d, {k: v.get("features", {}) for k, v in views.items()}], sort_keys=True).encode())
    for view, cam, im, role, features in cases:
        h.update(
            json.dumps(
                [view, cam.spec(), role, [(n, e, p.tolist(), t, w) for n, e, p, _, t, w in features]],
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        )
        if im:
            h.update(bytes.fromhex(file_id(im)))
    return h.hexdigest()


def location(r):
    return r["view"] + "/" + r["feature"]


def annotate_support(data, rows, issues):
    """Name what actually set an extreme, including trim in front of the intended surface."""
    wanted = []
    for row in rows:
        if len(row["err"]):
            k = int(np.argmax(np.abs(row["err"])))
            ends = row["ends"][k].tolist()
            row["info"]["support_edge"] = ends
            wanted.append((row["info"], ends))
    wanted.extend((i, [i["vertex"]]) for i in issues if i["code"] == "FORM_ENVELOPE" and "vertex" in i)
    wanted.extend((i, i["support_edge"]) for i in issues if "support_edge" in i)
    if not wanted:
        return
    # A seam vertex may belong to two surfaces. Intersect candidate labels across
    # both endpoints and avoid inventing a unique owner where there is none.
    index = {}
    for _, vertices in wanted:
        for vertex in vertices:
            index[vertex] = set()
    lookup = np.zeros(len(data["points"]), bool)
    lookup[list(index)] = True
    for start in range(0, len(data["tri"]), 150000):
        cells = data["tri"][start : start + 150000]
        i, j = np.nonzero(lookup[cells])
        for v, p in zip(cells[i, j].tolist(), data["part"][start + i].tolist()):
            index[v].add(p)
    for info, vertices in wanted:
        labels = set.intersection(*(index[v] for v in vertices))
        if len(labels) == 1:
            i = next(iter(labels))
            info["support_part"] = str(data["names"][i])
            info["support_owner"] = str(data["owners"][i])
        elif len(labels) > 1:
            info["shared_by"] = sorted({str(data["names"][i]) for i in labels})


def difference(previous, current, digest, issues):
    if not previous:
        return []
    report = read(previous / "report.json")
    check(
        report.get("evidence") == digest,
        "The evaluation cameras, marks, budgets or photos changed. Start a new comparison.",
    )
    old = {(r["view"], r["feature"]): r for r in report["features"]}
    comparison = []
    for measurement in current:
        row = measurement["info"]
        key = row["view"], row["feature"]
        if key not in old:
            continue
        before = old[key]
        regressed = row["missed"] > before["missed"]
        entry = dict(view=key[0], feature=key[1], new_misses=row["missed"] - before["missed"])
        # Earlier reports have only aggregate coverage. Retain the old comparison
        # for them, without guessing which original samples were measured.
        if "errors_per_1000" in before:
            entry.update(compare(before["errors_per_1000"], row["errors_per_1000"], measurement))
            regressed |= bool(warning(entry))
        else:
            entry["paired"] = None
        if "p95" in row and "p95" in before:
            change = round(row["p95"] - before["p95"], 3)
            entry["p95_change"] = change
            regressed |= bool(before["state"] == "IN_BUDGET" and row["state"] == "OUTSIDE")
        if regressed:
            flag(
                issues,
                "FORM_REGRESSION",
                location(row),
                "A previous sample lost coverage, exceeded its budget or moved farther from the reference. Inspect the named mark.",
                "REVIEW",
                view=row["view"],
                **warning(entry),
            )
        comparison.append(entry)
    return comparison


def run(src, dst, background, blend=None, previous=None, *, sheet_mode=False):
    spec, base = read(src), src.parent
    check(
        set(spec)
        <= {
            "sketch",
            "geometry",
            "live",
            "dimensions",
            "capture",
            "classes",
            "views",
            "board_width",
            "blender",
            "reference",
            "moves",
            "required",
            "notes",
            "fit",
            "storage",
            "joints",
            "envelope",
            "geometry_frame",
            "preview",
            "sheet",
        },
        "Unknown shape option",
    )
    board = spec.get("sheet", sheet_mode)
    check(type(board) is bool or isinstance(board, dict), "sheet takes true, false or review options")
    use_sheet = sheet_mode or isinstance(board, dict) or board is True
    if use_sheet:
        from review_sheet import render, turnaround

    storage = spec.get("storage", "lean")
    check(storage in ("lean", "report", "full"), "storage must be lean, report or full")
    choice = [k for k in ("sketch", "geometry", "live") if k in spec]
    check(len(choice) + int(bool(blend)) == 1, "Choose one sketch, geometry.npz, live folder or --blend")
    geometry = dst / "geometry.npz"
    sketch = None
    if "sketch" in spec:
        sketch = spec["sketch"]
        if isinstance(sketch, str):
            sketch = read((base / sketch).resolve(strict=True))
        data = pack(surface(sketch))
        if storage == "full":
            write(dst / "guides.json", sketch)
    elif "live" in spec:
        data = source_live(base / spec["live"], spec)
    else:
        if blend:
            opts = spec.get("capture", {})
            check(
                set(opts) <= {"include", "exclude", "classes"}, "capture accepts include, exclude and classes"
            )
            for key in ("include", "exclude"):
                check(
                    isinstance(opts.get(key, []), list)
                    and all(isinstance(v, str) for v in opts.get(key, [])),
                    "Use lists of object patterns",
                )
            write(dst / "selection.json", opts)
            with TemporaryDirectory(dir=dst) as stage:
                file = Path(stage) / "capture.npz"
                background("shape_scene.py", ["capture", dst / "selection.json", file], blend)
                with np.load(file, allow_pickle=False) as z:
                    data = {k: z[k] for k in z.files}
        else:
            with np.load(base / spec["geometry"], allow_pickle=False) as z:
                data = {k: z[k] for k in z.files}
    validate_model(data)
    classify(data, spec.get("classes"))
    if "views" in spec and "reference" in spec:
        raise ValueError("Choose a fixed reference file or inline views")
    refs = {}
    if "reference" in spec:
        ref = (base / spec["reference"]).resolve(strict=True)
        refs = read(ref)
        check(isinstance(refs, dict), "Use a reference with views and optional dimensions")
    d = check_dimensions(spec.get("dimensions", (sketch or {}).get("dimensions", refs.get("dimensions", {}))))
    if sketch and "dimensions" in spec:
        check(d == sketch["dimensions"], "Keep the sketch and reference dimensions identical")
    source = data
    shift = axle_shift(d, spec.get("geometry_frame", "axles"))
    if shift:
        check(sketch is None, "A sketch already uses the axle midpoint")
        data = dict(data, points=data["points"] + [shift, 0.0, 0.0])
    if "reference" in spec:
        check(
            "views" in refs and ("dimensions" not in refs or refs["dimensions"] == d),
            "Reference dimensions or views are inconsistent",
        )
        views = refs["views"]
        camera_base = ref.parent
    else:
        views = spec.get("views", {})
        camera_base = base
    check(isinstance(views, dict) and len(views) <= 20, "Use at most 20 views per job")
    issues = []
    if not views:
        scale = 1050000 / d["length"]
        views = turnaround(d) if use_sheet else {"side": dict(ortho="side", size=[1216, 540], origin=[608, 470], px_per_m=scale)}
        flag(
            issues,
            "FORM_NO_REFERENCE",
            "views",
            "Use this outline to set up an independent view and mark the major volumes.",
            "REVIEW",
        )
    cases = prepare(data, views, d, camera_base)
    digest = identity(cases, views, d)
    preview = spec.get("preview", True)
    check(
        type(preview) is bool
        or (
            isinstance(preview, list) and preview and all(isinstance(k, str) and k in views for k in preview)
        ),
        "preview takes true, false or view names",
    )
    selected = cases if preview is True else ([q for q in cases if q[0] in preview] if preview else [])
    check(use_sheet or selected or any(q[4] for q in cases), "Marks or a preview are needed to review the shape")
    rows = evaluate(data["points"], cases)
    original = scores(rows)
    corrections = None
    native = None
    envelope = None
    if "envelope" in spec:
        from shape_bounds import Envelope

        envelope = Envelope(data, d, spec["envelope"])
    if spec.get("moves"):
        from shape_fit import correct

        data, rows, corrections = correct(
            data, cases, rows, spec["moves"], spec.get("fit", {}), issues, d, envelope
        )
        write(dst / "moves.json", corrections)
    elif spec.get("fit"):
        raise ValueError("Declare the permitted moves before requesting a fit")
    extents = envelope.report(data["points"], issues) if envelope else None
    keep_geometry = storage == "full" or (
        storage == "lean" and (sketch is not None or (corrections is not None and not blend))
    )
    if keep_geometry:
        np.savez_compressed(geometry, **data)
    for row in rows:
        row["info"]["errors_per_1000"] = residuals(row)
    details = [r["info"] for r in rows]
    stats = scores(rows)
    prior = difference(previous, rows, digest, issues)
    annotate_support(data, rows, issues)
    for r in details:
        if r["state"] == "MISSING":
            flag(
                issues,
                "FORM_MISSING",
                location(r),
                "This part does not cover the marked scanline. Inspect projection, coverage, body layout and the part patterns.",
                "REVIEW",
                missing=r["missed"],
            )
        if r["state"] == "OUTSIDE":
            flag(
                issues,
                "FORM_OUTSIDE",
                location(r),
                "Inspect the supporting contour at the marked location. Correct the volume or its camera before downstream edits.",
                "FAIL",
                peak=r["peak"],
                budget=r["budget"],
                near_mm=r["near_mm"],
                sense=r["sense"],
                support_part=r.get("support_part"),
            )
    required = spec.get("required", [])
    check(
        isinstance(required, list) and all(isinstance(k, str) for k in required),
        "Use feature names for required",
    )
    for k in required:
        if not any(i["feature"] == k and not i["missed"] for i in details):
            flag(
                issues, "FORM_REQUIRED", k, "No usable mark group. Add the independent observation.", "REVIEW"
            )
    if not stats or any(i["state"] == "MEASURED" for i in details):
        flag(
            issues,
            "FORM_UNBUDGETED",
            "views",
            "Review unbudgeted contours. Set tolerances appropriate to the source and the shot.",
            "REVIEW",
        )
    if not stats.get("check", {}).get("n"):
        flag(issues, "FORM_NO_CHECK", "views", "Use a separate view before finishing.", "REVIEW")
    joints = {}
    if "joints" in spec:
        from shape_joints import inspect

        joints = inspect(data, sketch, spec["joints"], issues)
    topo = {}
    if "quads" in data:
        Q = data["quads"]
        low = squareness(data["points"], Q)
        bad = np.flatnonzero(low <= 0.0)
        topo = dict(quads=len(Q), folded=len(bad), minimum=round(float(np.min(low)), 5))
        if bad.size:
            flag(
                issues,
                "FORM_FOLDED",
                str(data["names"][data["quad_part"][bad[0]]]),
                "Re-route the guide or split the patch. Inspect topology before refining.",
                "FAIL",
                count=len(bad),
                at_mm=np.round(data["points"][Q[bad[0]]].mean(0), 1).tolist(),
            )
    width = spec.get("board_width", 720)
    check(type(width) is int and 160 <= width <= 2048, "board_width must be 160..2048")
    inspection = None
    if use_sheet:
        config = dict(board) if isinstance(board, dict) else {}
        if isinstance(preview, list):
            config.setdefault("views", preview)
        inspection = render(dst, data, cases, rows, digest, config, base, previous)
        images = []
        if inspection["transfers"]:
            suspect = inspection["transfers"][0]
            flag(issues, "FORM_SUPPORT_JUMP", location(suspect),
                 "A neighboring scan changed support abruptly. Check the panel end and visibility before moving a part.",
                 "REVIEW", index=suspect["index"], support_part=suspect["part"], other_part=suspect["other_part"])
        for name in inspection["mask_worse"]:
            flag(issues, "FORM_MASK_WORSE", name,
                 "Mask overlap or boundary distance worsened. Inspect the silhouette and mask before adopting the edit.",
                 "REVIEW")
        for name in inspection["unverified_masks"]:
            flag(issues, "FORM_MASK_UNCHECKED", name,
                 "GrabCut can include road shadows or other cars. Inspect and replace with a verified mask for scoring.",
                 "REVIEW")
    else:
        images = sheet(data, selected, rows, dst, width)
    if spec.get("blender") and blend:
        check(
            corrections is not None,
            "Request moves to produce an editable native proposal. Omit blender for read-only review.",
        )
        from shape_native import propose

        edit = corrections
        if shift:
            edit = dict(
                corrections,
                controls=[dict(m, at=[m["at"][0] - shift, *m["at"][1:]]) for m in corrections["controls"]],
            )
        native = propose(blend, dst, background, opts, source, edit)
        if native["status"] != "PASS":
            flag(
                issues,
                "FORM_NATIVE",
                "Proposed.blend",
                native.get("reason", "Native editing was not verified."),
                native["status"],
            )
        write(dst / "native.json", native)
    elif spec.get("blender"):
        check(
            "quads" in data and (sketch is not None or "live" in spec or "geometry" in spec),
            "The editable preview needs a quad sketch. Native captures stay unmodified.",
        )
        if keep_geometry:
            background("shape_scene.py", ["build", geometry, dst / "Shape.blend"], None)
        else:
            with TemporaryDirectory(dir=dst) as stage:
                file = Path(stage) / "surface.npz"
                np.savez(file, **data)
                background("shape_scene.py", ["build", file, dst / "Shape.blend"], None)
    # Keep the full audit and its status intact. Do not send the modeller
    # to a held (or merely unshown) view when the next step is a guide sheet.
    shown = inspection["views"] if inspection else views
    displayed = [r for r in rows if r["info"]["view"] in shown]
    brief_stats = scores(displayed) if inspection else stats
    rank = sorted(
        (r["info"] for r in displayed),
        key=lambda r: (r["missed"] / r["samples"], r.get("peak", 0) / max(0.1, r.get("budget", 1))),
        reverse=True,
    )
    first = [
        location(r)
        + " "
        + (str(r["missed"]) + " missed" if r["missed"] else str(r["peak"]) + " /1000 " + r["sense"])
        + (" @ " + r["support_part"] if (r["state"] == "OUTSIDE" or use_sheet) and r.get("support_part") else "")
        for r in rank[:3]
    ]
    priority = [
        f"{i['where']} {i['code']}"
        + (f" #{i['index']}" if "index" in i else "")
        + (f" +{i['increase']:.2f} /1000 {i['sense']}" if "increase" in i else "")
        + (" @ " + i["support_part"] if i.get("support_part") else "")
        for i in issues
        if "view" not in i or i["view"] in shown
        if i["code"].startswith("FORM_JOINT")
        or i["code"] in ("FORM_FOLDED", "FORM_NATIVE", "FORM_CHECK_WORSE", "FORM_REGRESSION", "FORM_ENVELOPE")
    ]
    first = (priority + first)[:3]
    if inspection and inspection["transfers"]:
        s = inspection["transfers"][0]
        first.insert(0, f'{location(s)} #{s["index"]} check support: {s["other_part"]} -> {s["part"]}')
    if inspection and inspection["mask_worse"]:
        first.insert(0, "Inspect mask regression in " + ", ".join(inspection["mask_worse"]))
    if inspection and inspection["unverified_masks"]:
        first.insert(1, "Verify automatic masks in " + ", ".join(inspection["unverified_masks"]))
    if native and native.get("file"):
        first.insert(0, native["file"] + " " + str(len(native["edited"])) + " meshes")
    status = result(issues)
    review = dict(
        status=status,
        scope="Measured exterior profiles. No finish, motion, topology or photographic equivalence certified.",
        units="marks in source pixels, screen errors per 1000 px of image width, world points in mm",
        evidence=digest,
        datums=datums(d),
        envelope=extents,
        features=details,
        images=images,
        before=original if corrections else None,
        scores=stats,
        changes=prior,
        issues=issues,
        native=native,
        joints=joints,
        source_shift_x_mm=shift,
        image_views={item[0]: file for item, file in zip(selected, images)},
        storage=dict(
            policy=storage,
            geometry=geometry.name if keep_geometry else None,
            assets_bytes=sum(p.stat().st_size for p in dst.iterdir() if p.is_file()),
        ),
        brief=dict(
            stage="shape",
            finished=False,
            measured=sum(s.get("n", 0) for s in brief_stats.values()),
            topology=topo,
            profile=brief_stats,
            first=first,
            look_at=["sheet.jpg"] if inspection else (["board.jpg"] if images else ["report.json"]),
            next="Resolve the major volume and opening errors, then recheck at the same angles.",
        ),
    )
    if inspection:
        review["brief"]["sheet_scope"] = dict(use=inspection["use"], shown=len(shown),
                                              unshown=len(cases) - len(shown))
        review["sheet"] = dict(file="sheet.jpg", details="sheet.json", paired=inspection["paired"],
                               use=inspection["use"], views=list(inspection["views"]), focus=inspection["focus"])
    write(dst / "report.json", review)
    return review
