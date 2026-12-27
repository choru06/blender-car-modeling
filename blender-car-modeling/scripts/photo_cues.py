"""Local, optional photo priors for an agent. This module never edits a model or downloads anything."""

from time import perf_counter
import hashlib
import numpy as np
import cv2 as cv
from quality import array, check, flag, file_id, read, write, projection
from cue_geometry import camera_cues
from cue_models import Depth, decode, resized_K, WEIGHTS, default_weights
from cue_view import Cues


def picture(dst, rgb):
    ok, data = cv.imencode(".jpg", cv.cvtColor(rgb, cv.COLOR_RGB2BGR), [cv.IMWRITE_JPEG_QUALITY, 94])
    check(ok, "Cannot encode cue sheet")
    data.tofile(dst)


def sheet(image, fields, interval):
    """Display RGB, actual luminance, near-bright depth and optional derived normals."""
    gray = cv.cvtColor(cv.cvtColor(image, cv.COLOR_RGB2GRAY), cv.COLOR_GRAY2RGB)
    used = fields["support"]
    inv = fields.get("disparity")
    if inv is None:
        z = fields["relative_z"]
        inv = np.divide(1, z, where=used, out=np.zeros_like(z))
    lo, hi = interval
    depth = np.repeat(
        np.clip(12 + 235 * (inv - lo) / (hi - lo), 0, 255).astype(np.uint8)[..., None], 3, axis=2
    )
    depth[~used] = [22, 29, 33]
    layers = [(image, "RGB"), (gray, "GRAY / brightness"), (depth, "DEPTH / near bright")]
    if "normal" in fields:
        n = np.clip(127.5 * (fields["normal"] + 1), 0, 255).astype(np.uint8)
        n[~fields["normal_ok"]] = [22, 29, 33]
        layers.append((n, "NORMAL / from Z"))

    def label(p, name):
        v = cv.copyMakeBorder(p, 23, 0, 0, 0, cv.BORDER_CONSTANT, value=(22, 29, 33))
        cv.putText(v, name, (7, 16), cv.FONT_HERSHEY_SIMPLEX, 0.43, (233, 239, 240), 1, cv.LINE_AA)
        return v

    panes = [label(p, n) for p, n in layers]
    return np.vstack([np.hstack(panes[:2]), np.hstack(panes[2:])]) if len(layers) == 4 else np.hstack(panes)


def validate_selection(images, select, hold):
    check(isinstance(images, dict) and images, "Supply images or an aim request with images")
    check(
        isinstance(hold, list)
        and all(isinstance(k, str) and k in images for k in hold)
        and len(hold) == len(set(hold)),
        "Name each held image once",
    )
    if select is None:
        select = [k for k in images if k not in hold]
    check(
        isinstance(select, list)
        and select
        and all(isinstance(k, str) and k in images for k in select)
        and len(select) == len(set(select)),
        "Select known, distinct photo names",
    )
    check(not set(hold).intersection(select), "Do not generate maps from held images")
    return select


def check_queries(cues, items, cross=None):
    check(isinstance(items, list) and len(items) <= 128, "Use up to 128 local queries")
    result = []
    for item in items:
        check(
            isinstance(item, dict)
            and set(item) <= {"view", "a", "b", "count", "label"}
            and {"view", "a"} <= set(item),
            "A query needs view, a, optional b, count and label",
        )
        view = item["view"]
        a, b = item["a"], item.get("b")
        check("count" not in item or b is not None, "A section requires both endpoints")
        check(cross is None or (b is not None and "count" not in item), "cross only checks pairs of pixels")
        if "count" in item:
            value = cues.section(view, a, b, item["count"])
        elif b is None:
            value = cues.point(view, a)
        else:
            value = cues.compare(view, a, b, cross=cross)
        result.append({**item, "result": value})
    return result


def _ask(d, base, dst):
    check(
        set(d) <= {"bundle", "queries", "cross"} and d.get("queries"),
        "Use bundle and a nonempty queries list",
    )
    cues = Cues(base / d["bundle"])
    cross = Cues(base / d["cross"]) if "cross" in d else None
    answers = check_queries(cues, d["queries"], cross)
    brief = []
    for i, r in enumerate(answers[:2]):
        v = r["result"]
        if "relative_bow" in v:
            values = v["relative_bow"]
            j = int(np.argmax(np.abs(values)))
            short = dict(station=j, relative_bow=values[j])
        elif v.get("valid"):
            short = {k: round(v[k], 4) for k in ("relative_z", "disparity") if k in v}
            if "normal" in v:
                short["normal"] = np.round(v["normal"], 3).tolist()
        else:
            short = v.get("near", "unknown")
        brief.append([r.get("label", str(i + 1)), short])
    report = dict(
        status="ESTIMATE",
        scope="Ordinal, same-view only. No physical distance.",
        answers=answers,
        source_sha256=file_id(cues.folder / "report.json"),
        brief=dict(first=brief, look_at=["report.json"]),
    )
    if cross is not None:
        report["cross_sha256"] = file_id(cross.folder / "report.json")
    write(dst / "report.json", report)
    return report


def run(src, dst, engine=None):
    t = perf_counter()
    d = read(src)
    check(isinstance(d, dict), "Supply a cue specification")
    base = src.parent
    if "bundle" in d:
        return _ask(d, base, dst)
    if "scan" in d:
        from cue_index import run as index

        return index(d, base, dst)
    allowed = {
        "backend",
        "weights",
        "images",
        "rig",
        "select",
        "hold",
        "masks",
        "threads",
        "device",
        "condition",
        "width",
        "show",
        "queries",
        "gray_input",
        "catalog",
    }
    check(set(d) <= allowed, "Unknown fields: " + str(sorted(set(d) - allowed)))
    backend = d.get("backend", "da3")
    check(backend in WEIGHTS, "Use da3 or v2")
    check(all(type(d.get(k, False)) is bool for k in ("condition", "gray_input")), "Use true or false")
    condition = d.get("condition", False)
    check(backend == "da3" or not condition, "v2 handles each photo independently")
    rigfile = (base / d["rig"]).resolve(strict=True) if "rig" in d else None
    rig = read(rigfile) if rigfile else {}
    catalog = {}
    if "catalog" in d:
        check("images" not in d and "select" in d, "Pick frames from a catalog with select")
        catalog = read(base / d["catalog"])
    photos = d.get("images", catalog.get("images", rig.get("images")))
    directory = base if "images" in d else rigfile.parent if rigfile else base
    held = d.get("hold", [])
    keys = validate_selection(photos, d.get("select"), held)
    check(len(keys) <= 16, "Split the set into overlapping groups of 16 frames or fewer")
    width = d.get("width", 504)
    check(
        type(width) is int and 168 <= width <= 1008 and width % 14 == 0,
        "width should be 168..1008, a multiple of 14",
    )
    masks = d.get("masks", {})
    check(isinstance(masks, dict) and set(masks) <= set(keys), "Supply masks only for selected photos")
    cams = rig.get("cameras", {})
    if rigfile:
        check(set(keys) <= set(cams), "Missing camera in supplied registration")
    if condition:
        check(rigfile and len(keys) > 1, "Conditioning requires a rig and at least two views")
    priority = d.get("show", keys[0])
    check(priority in keys, "show must be a selected image")
    imgs, sizes, meta, issues = [], [], {}, []
    used = set()
    source_hash = {k: file_id(directory / photos[k]) for k in [*held, *keys]}
    check(
        len(set(source_hash[k] for k in keys)) == len(keys)
        and not {source_hash[k] for k in held}.intersection(source_hash[k] for k in keys),
        "Duplicate photos or held content in a selected view",
    )
    for k in keys:
        check(not catalog or source_hash[k] == catalog["sha256"][k], "Photo changed since scan")
        image, size = decode(directory / photos[k], width)
        token = hashlib.sha256(image.tobytes()).digest()
        check(token not in used, "Repeated view pixels. Remove duplicate frames.")
        used.add(token)
        if rigfile:
            cam = cams[k]
            check(
                (cam["width"], cam["height"]) == size and cam["f_px"] > 0,
                "Registration size or lens mismatch for " + k,
            )
            projection(cam)
            if "images" in rig and k in rig["images"] and ("images" in d or catalog):
                check(
                    source_hash[k] == file_id(rigfile.parent / rig["images"][k]),
                    "Image does not match the registered frame",
                )
        imgs.append(image)
        sizes.append(size)
        meta[k] = dict(size_px=size, source_sha256=source_hash[k])
    if backend == "da3":
        check(
            len({a.shape for a in imgs}) == 1, "Different aspect ratios. Process separately, do not stretch."
        )
    if engine is None:
        weights = (base / d["weights"]).resolve() if "weights" in d else default_weights(backend)
        check(
            weights.is_file(), "Choose the offline kit or set weights to a local file. See references/cues.md"
        )
        engine = Depth(backend, weights, d.get("threads", 4), d.get("device", "cpu"))
    check(engine.backend == backend, "Wrong loaded checkpoint")
    feed = imgs
    if d.get("gray_input"):
        feed = [cv.cvtColor(cv.cvtColor(a, cv.COLOR_RGB2GRAY), cv.COLOR_GRAY2RGB) for a in imgs]
    tic = perf_counter()
    results = engine(feed, [cams[k] for k in keys] if condition else None)
    elapsed = perf_counter() - tic
    check(len(results) == len(keys), "Missing inferred views")
    for i, (k, img, size, raw) in enumerate(zip(keys, imgs, sizes, results), 1):
        shape = img.shape[:2]
        use = np.ones(shape, bool)
        item = meta[k]
        item["grid_px"] = [shape[1], shape[0]]
        if k in masks:
            path = base / masks[k]
            mask = cv.imdecode(np.fromfile(path, dtype=np.uint8), cv.IMREAD_UNCHANGED)
            check(
                mask is not None and mask.ndim == 2 and mask.shape == size[::-1] and mask.dtype == np.uint8,
                "Use an upright single-channel 8-bit mask at the source photo size",
            )
            use &= cv.resize(mask, (shape[1], shape[0]), interpolation=cv.INTER_NEAREST) > 127
            item["mask_sha256"] = file_id(path)
        if backend == "da3":
            z = np.asarray(raw["depth"], np.float32)
            conf = np.asarray(raw["depth_conf"], np.float32)
            check(z.shape == conf.shape == shape, "Depth grid does not cover frame")
            K = array(raw["intrinsics"], (3, 3), "predicted K")
            item["predicted_f_px"] = float(K[0, 0] * size[0] / shape[1])
            if rigfile:
                K = resized_K(cams[k], shape)
                mismatch = abs(item["predicted_f_px"] / cams[k]["f_px"] - 1)
                item["f_disagreement"] = round(mismatch, 4)
                if mismatch > 0.10:
                    flag(
                        issues, "FOCAL_DRIFT", k, "Check calibration and crop before judging slope.", "REVIEW"
                    )
            use &= np.isfinite(conf) & (conf > 1.01)
            fields = camera_cues(z, K, use)
            fields.update(K=K, confidence=np.where(fields["support"], conf, 0))
            item["normal_fraction"] = round(float(fields["normal_ok"].mean()), 4)
            inv = np.divide(1, z, where=fields["support"], out=np.zeros_like(z))
        else:
            inv = np.asarray(raw["disparity"], np.float32)
            check(inv.shape == shape, "Disparity grid does not cover frame")
            use &= np.isfinite(inv)
            fields = dict(disparity=np.where(use, inv, 0), support=use)
        ok = fields["support"]
        check(ok.sum() >= 64, "Insufficient depth support in " + k)
        lo, hi = np.percentile(inv[ok], [2, 98])
        check(hi - lo > 1e-8, "No usable depth variation in " + k)
        tag = f"view-{i:02d}"
        dest = dst / (tag + ".npz")
        np.savez(dest, **fields)
        item.update(
            file=dest.name,
            sha256=file_id(dest),
            range=[float(lo), float(hi)],
            sheet=tag + ".jpg",
            support_fraction=round(float(ok.mean()), 4),
        )
        picture(dst / item["sheet"], sheet(img, fields, (lo, hi)))
    report = dict(
        schema="photo-cues/1",
        status="REVIEW" if issues else "ESTIMATE",
        issues=issues,
        scope="Estimated priors only. Do not infer metric tolerances. A derived normal is not independent evidence.",
        backend=backend,
        model=WEIGHTS[backend][0],
        checkpoint=WEIGHTS[backend][-1],
        device=engine.device,
        gray_input=d.get("gray_input", False),
        conditioned=condition,
        registration=file_id(rigfile) if rigfile else None,
        order=keys,
        held=held,
        views=meta,
        inference_s=round(elapsed, 3),
        total_s=round(perf_counter() - t, 3),
        brief=dict(photos=len(keys), held=len(held), look_at=[meta[priority]["sheet"]]),
    )
    if d.get("queries"):
        report["answers"] = check_queries(Cues(dst, _report=report), d["queries"])
    write(dst / "report.json", report)
    return report
