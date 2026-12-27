"""Prepare a small, traceable photo set. Network access is opt-in and restricted to named Commons files."""
from pathlib import Path
from io import BytesIO
import hashlib
import json
import os
import re
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont
from quality import check, file_id, flag, read, write


ROLES = {"shape", "check", "detail", "open", "skip"}
VIEWS = ("side", "front", "rear", "front34", "rear34", "high")
SUGGEST = {
    "side": "side profile perpendicular press kit dimensions brochure",
    "front": "front straight studio",
    "rear": "rear straight studio",
    "front34": "front three quarter slow walkaround",
    "rear34": "rear three quarter opposite side",
    "high": "top view hood roof plan",
    "open": "doors open liftgate inner panel hood open",
}
LIMIT = 32 * 1024 * 1024
GRAY_VERSION = "L-1600-v1"
CW, CH = 338, 204
SHA = re.compile("[0-9a-f]{64}")


def _key(*values):
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _text(value):
    return isinstance(value, str) and bool(value.strip()) and "\0" not in value


def cached_path(previous, location, *tail):
    """Catalog pointers may refer to a verified asset in a sibling run, never a free-form file."""
    check(_text(location) and ":" not in location and "\\" not in location and tail, "Invalid cache location")
    check(all(_text(s) and s not in (".", "..") and "/" not in s for s in tail), "Invalid asset name")
    parts = tuple(location.split("/"))
    root = previous
    if parts != tail:
        check(len(parts) == len(tail) + 2 and parts[0] == ".." and parts[2:] == tail
              and parts[1] not in ("", ".", "..") and not parts[1].endswith((" ", ".")),
              "Expected a direct sibling run")
        root = previous.parent / parts[1]
    asset = root.joinpath(*tail)
    check(asset.resolve(strict=True) == asset and not asset.is_symlink(), "Unexpected cached asset")
    return asset


def _catalog(previous):
    if previous:
        try:
            path = cached_path(previous, "catalog.json", "catalog.json")
            data = read(path)
            if isinstance(data, dict) and isinstance(data.get("photos"), dict):
                return data
        except (OSError, ValueError, RecursionError):
            pass
    return {}


def relative(p, base):
    try:
        return os.path.relpath(p.resolve(), base.resolve()).replace(os.sep, "/")
    except ValueError:
        return p.resolve().as_posix()


def commons(title):
    """Only literal Commons filenames. The storage prefix is a MediaWiki path convention."""
    check(isinstance(title, str) and re.fullmatch(r"[^\\/:?#%|\x00-\x1f]{1,210}\.(?i:jpe?g|png|webp)", title),
          "Use a Commons photo filename, without the File: prefix")
    name = title.replace(" ", "_")
    key = hashlib.md5(name.encode(), usedforsecurity=False).hexdigest()
    escaped = urllib.parse.quote(name, safe="")
    return (f"https://upload.wikimedia.org/wikipedia/commons/{key[0]}/{key[:2]}/{escaped}",
            "https://commons.wikimedia.org/wiki/File:" + escaped)


class DirectOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Unexpected redirect on a Commons file. Check its current original filename.")


def download(url, target):
    agent = urllib.request.build_opener(DirectOnly)
    request = urllib.request.Request(url, headers={
        "User-Agent": "VehicleReference/1.0 (https://github.com/choru06/blender-car-modeling)"
    })
    with agent.open(request, timeout=25) as response:
        check(response.headers.get_content_type() in ("image/jpeg", "image/png", "image/webp"),
              "Expected a Commons photo")
        data = response.read(LIMIT + 1)
    check(len(data) <= LIMIT, "Reference exceeds 32 MiB. Supply a local file.")
    with Image.open(BytesIO(data)) as im:
        check(im.width * im.height < 70000000, "Image too large to preview")
        im.verify()
    target.parent.mkdir(exist_ok=True)
    with target.open("xb") as file:
        file.write(data)


def relative_key(raw):
    key = raw.get("series")
    return key.strip().casefold() if isinstance(key, str) else ""


def _map_options(opt):
    check(isinstance(opt, dict) and set(opt) <= {"backends", "width", "threads", "select", "weights", "show", "gray_input"},
          "maps accepts backends, width, threads, select, show, weights, gray_input")
    requested = opt.get("backends", [])
    check(isinstance(requested, list) and all(k in ("v2", "da3") for k in requested)
          and len(set(requested)) == len(requested), "Use v2 and/or da3 once")
    check(requested or not (set(opt) - {"backends"}), "Choose maps.backends before setting map options")
    weights = opt.get("weights", {})
    check(isinstance(weights, dict) and set(weights) <= set(requested) and all(_text(p) for p in weights.values()),
          "Use a local weights path for each named backend")
    width, threads = opt.get("width", 504), opt.get("threads", 4)
    check(type(width) is int and 168 <= width <= 1008 and not width % 14, "Map width is a multiple of 14 from 168 to 1008")
    check(type(threads) is int and 1 <= threads <= 32, "threads must be in 1..32")
    check(type(opt.get("gray_input", False)) is bool, "gray_input must be a boolean")
    if "select" in opt:
        names = opt["select"]
        check(isinstance(names, list) and 0 < len(names) <= 16 and all(_text(n) for n in names)
              and len(set(names)) == len(names), "Select 1..16 distinct active shape images")
    check("show" not in opt or _text(opt["show"]), "show must name a selected image")
    return requested


def _cached_map(previous, backend, signature, names, stocks):
    try:
        entry = _catalog(previous)["maps"][backend]
        if entry["key"] != signature or entry["views"] != names:
            return None
        old = cached_path(previous, entry["path"], backend)
        files = ["report.json", *(f"view-{i:02d}.{s}" for i in range(1, len(names)+1) for s in ("npz", "jpg"))]
        hashes = entry["files"]
        if set(hashes) != set(files) or any(file_id(cached_path(old, f, f)) != hashes[f] for f in files):
            return None
        report = read(old / "report.json")
        if (report["backend"] != backend or report["order"] != names or set(report["views"]) != set(names)
                or report["status"] not in ("REVIEW", "ESTIMATE")):
            return None
        for i, name in enumerate(names, 1):
            view = report["views"][name]
            if (view["sheet"] != f"view-{i:02d}.jpg" or view["file"] != f"view-{i:02d}.npz"
                    or view["sha256"] != hashes[view["file"]] or view["source_sha256"] != stocks[name]["sha256"]):
                return None
        return old, hashes, report
    except (OSError, KeyError, TypeError, ValueError, RecursionError):
        return None


def request_map(keys, stocks, dst, d, previous, issues):
    opt = d.get("maps", {})
    requested = _map_options(opt)
    if not requested:
        return {}
    names = opt.get("select", keys[:8])
    if not names and "show" not in opt:
        flag(issues, "NO_SHAPE_REFS", "photos", "Select usable closed-body views before estimating maps.", "REVIEW")
        return {}
    check(set(names) <= set(keys) and all(stocks[k]["role"] == "shape" for k in names),
          "Map selection must use distinct active shape images only")
    check("show" not in opt or opt["show"] in names, "show must be part of the map selection")
    check(len({stocks[k]["series"] for k in names}) == 1, "Choose the same car series for joint inference")
    import photo_cues
    from cue_models import WEIGHTS, default_weights

    outcome = {}
    for backend in requested:
        weight = Path(opt.get("weights", {}).get(backend, default_weights(backend)))
        config = dict(backend=backend, width=opt.get("width", 504), threads=opt.get("threads", 4),
                      images={k: stocks[k]["path"] for k in names}, select=names,
                      show=opt.get("show", names[0]), gray_input=opt.get("gray_input", False))
        params = {k: v for k, v in config.items() if k not in ("threads", "images")}
        params["photos"] = {k: stocks[k]["sha256"] for k in names}
        params["weights"] = WEIGHTS[backend][-1]
        scripts = Path(__file__).resolve().parent
        params["code"] = {k: file_id(scripts / k) for k in ("sourcekit.py", "cue_models.py", "photo_cues.py", "cue_geometry.py")}
        signature = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
        if backend in opt.get("weights", {}):
            config["weights"] = relative(weight, dst)
        job = dst / (backend + ".json")
        write(job, config)
        cache = _cached_map(previous, backend, signature, names, stocks) if previous else None
        if cache:
            folder, hashes, result = cache
        else:
            if not weight.is_file():
                flag(issues, "MAP_WEIGHTS_MISSING", backend, f"Open the photo board now. Use {job.name} with the weights bundle if a depth test is needed.", "REVIEW")
                continue
            folder = dst / backend
            folder.mkdir()
            try:
                result = photo_cues.run(job, folder)
            except (ImportError, ValueError, RuntimeError, OSError) as error:
                flag(issues, "MAP_UNAVAILABLE", backend, str(error)[:280], "REVIEW")
                continue
            hashes = {p.name: file_id(p) for p in folder.iterdir() if p.is_file()}
        if result["status"] == "REVIEW":
            flag(issues, "CHECK_MAPS", backend, f"Read {relative(folder, dst)}/report.json before using these cues.", "REVIEW")
        outcome[backend] = dict(key=signature, reused=bool(cache), path=relative(folder, dst), files=hashes,
                                first=relative(folder / result["views"][config["show"]]["sheet"], dst), views=names)
    return outcome


def _validate(d, fetch):
    check(isinstance(d, dict) and set(d) <= {"model", "series", "photos", "maps", "want"},
          "references expects model, series, photos, optional maps and want")
    check(_text(d.get("model")), "Identify the model, year and market")
    check(isinstance(d.get("series", ""), str), "series must be text")
    photos = d.get("photos", {})
    check(isinstance(photos, dict) and len(photos) <= 120, "Use up to 120 named reference images")
    desired = d.get("want", list(SUGGEST))
    check(isinstance(desired, list) and all(isinstance(k, str) and k in SUGGEST for k in desired)
          and len(set(desired)) == len(desired), "Choose distinct search views from " + ", ".join(SUGGEST))
    _map_options(d.get("maps", {}))
    check(type(fetch) is bool, "fetch must be a boolean")
    seen = set()
    for name, entry in photos.items():
        check(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,45}", name) and name.casefold() not in seen
              and not re.fullmatch("(?i)con|prn|aux|nul|com[1-9]|lpt[1-9]", name), "Use unique ASCII photo IDs")
        seen.add(name.casefold())
        check(isinstance(entry, dict) and set(entry) <= {"path","commons","source","credit","role","view","series","note","sha256"},
              f"{name}: use path or commons, role, view, series, source, credit, sha256 and note")
        check(("path" in entry) != ("commons" in entry), name + ": use either a local path or Commons filename")
        if "commons" in entry:
            commons(entry["commons"])
        else:
            check(_text(entry["path"]), name + ": supply a local photo path")
        check(all(isinstance(entry.get(k, ""), str) for k in ("role", "view", "series", "source", "credit", "note")),
              name + ": use text fields for photo metadata")
        check(entry.get("role", "shape") in ROLES and entry.get("view", "unknown") in (*VIEWS, "unknown", "detail", "open"),
              f"{name}: unknown role or view")
        if "sha256" in entry:
            check(isinstance(entry["sha256"], str) and SHA.fullmatch(entry["sha256"].lower()), name + ": invalid sha256")
    check(not fetch or sum("commons" in q and q.get("role") != "skip" for q in photos.values()) <= 16,
          "Fetch up to 16 Commons images in a batch")
    return photos, desired


def _source(name, entry, base, dst, previous, old, fetch, issues):
    if "path" in entry:
        path = (base / entry["path"]).resolve(strict=True)
        return path, entry.get("source", ""), file_id(path), 0
    url, source = commons(entry["commons"])
    dest = dst / "originals" / (name + Path(entry["commons"]).suffix.lower())
    if previous and old.get("source") == source:
        try:
            path = cached_path(previous, old.get("path"), "originals", dest.name)
            if path.stat().st_size <= LIMIT and file_id(path) == old.get("sha256"):
                return path, source, old["sha256"], path.stat().st_size
        except (OSError, ValueError):
            pass
    if not fetch:
        flag(issues, "REFERENCE_OFFLINE", name, "Supply its path or pass --fetch for the listed Commons files.", "REVIEW")
        return None
    try:
        download(url, dest)
        return dest, source, file_id(dest), 0
    except (OSError, ValueError) as exc:
        flag(issues, "REFERENCE_UNAVAILABLE", name, str(exc)[:170], "REVIEW")
        return None


def _photo_key(item, held):
    # A cached negative duplicate test applies only to this exact set of held originals.
    return _key("photo-v1", item["sha256"], item["size"], item["pixels"], item["focal35"],
                item.get("role") == "check", held)


def _restore_metadata(path, item, old, held):
    if (old.get("sha256") != item["sha256"] or "size" not in old or "focal35" not in old
            or (old.get("role") == "check") != (item["role"] == "check")
            or not isinstance(old.get("pixels"), str) or not SHA.fullmatch(old["pixels"])
            or old.get("analysis") != _photo_key(old, held)):
        return False
    with Image.open(path) as im:
        if old["size"] != list(im.size):
            return False
    item.update(size=old["size"], pixels=old["pixels"], focal35=old["focal35"], analysis=old["analysis"])
    return True


def _pixels(path, item, held):
    with Image.open(path) as im:
        check(im.width * im.height <= 70000000 and min(im.size) > 1, "Supply a reasonably sized image")
        item["size"] = list(im.size)
        exif = im.getexif()
        check(exif.get(274, 1) in (0, 1), "Supply an upright source before marking pixels")
        sub = exif.get_ifd(34665) if 34665 in exif else {}
        lens = sub.get(41989, exif.get(41989))
        item["focal35"] = float(lens) if lens else None
        pixels = im.convert("RGB")
    item["pixels"] = hashlib.sha256(pixels.resize((256, 192), Image.Resampling.BOX).tobytes()).hexdigest()
    item["analysis"] = _photo_key(item, held)
    return pixels


def _gray(previous, old, dst, name, item, pixels):
    target = dst / "gray" / (name + ".png")
    if previous and old.get("sha256") == item["sha256"] and old.get("gray_version") == GRAY_VERSION:
        try:
            path = cached_path(previous, old.get("gray"), "gray", target.name)
            if file_id(path) == old.get("gray_sha256"):
                with Image.open(path) as im:
                    w, h = item["size"]
                    if (im.format == "PNG" and im.mode == "L" and max(im.size) == min(1600, max(w, h))
                            and abs(im.width * h - im.height * w) <= max(w, h)):
                        item.update(gray=relative(path, dst), gray_sha256=old["gray_sha256"], gray_version=GRAY_VERSION)
                        return path.stat().st_size
        except (OSError, ValueError):
            pass
    target.parent.mkdir(exist_ok=True)
    if pixels is None:
        with Image.open(dst / item["path"]) as im:
            preview = im.convert("RGB").convert("L")
    else:
        preview = pixels.convert("L")
    preview.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    with target.open("xb") as f:
        preview.save(f, format="PNG", compress_level=3)
    item.update(gray=relative(target, dst), gray_sha256=file_id(target), gray_version=GRAY_VERSION)
    return 0


def _thumb(pixels):
    return ImageOps.contain(pixels, (CW, CH - 30), Image.Resampling.LANCZOS)


def _sheet(dst, previous, catalog, index, rows):
    """A board is reusable only as a complete page, including its exact labels and order."""
    filename = f"sheet-{index:02d}.jpg"
    size = (3 * CW, ((len(rows) + 2) // 3) * CH)
    layout = [(n, r["sha256"], r["view"], r["role"]) for n, r, _ in rows]
    target = dst / filename
    if previous:
        try:
            entry = catalog["sheets"][filename]
            digest = entry["sha256"]
            if entry["key"] == _key("sheet-v1", size, layout, digest):
                path = cached_path(previous, filename, filename)
                if path.stat().st_size <= 2 * 1024 * 1024:
                    data = path.read_bytes()
                    if hashlib.sha256(data).hexdigest() == digest:
                        with Image.open(BytesIO(data), formats=["JPEG"]) as im:
                            check(im.size == size and im.mode == "RGB", "Unexpected cached sheet")
                            im.load()
                        with target.open("xb") as f:
                            f.write(data)
                        return dict(key=entry["key"], sha256=digest)
        except (OSError, KeyError, TypeError, ValueError):
            pass
    board = Image.new("RGB", size, (22, 36, 42))
    draw = ImageDraw.Draw(board)
    font = ImageFont.load_default(size=15)
    for i, (name, item, thumb) in enumerate(rows):
        if thumb is None:
            with Image.open(dst / item["path"]) as im:
                thumb = _thumb(im.convert("RGB"))
        x, y = CW * (i % 3), CH * (i // 3)
        board.paste(thumb, (x + (CW - thumb.width) // 2, y))
        draw.text((x + 12, y + CH - 25), f"{name}   /   {item['view']}   /   {item['role']}",
                  font=font, fill=(229, 245, 241))
    with target.open("xb") as f:
        board.save(f, format="JPEG", quality=89)
    digest = file_id(target)
    return dict(key=_key("sheet-v1", size, layout, digest), sha256=digest)


def run(src, dst, previous=None, fetch=False):
    d, base = read(src), src.parent
    photos, desired = _validate(d, fetch)
    previous = previous.resolve(strict=True) if previous else None
    check(previous is None or previous.is_dir(), "--previous expects a catalog folder")
    catalog = _catalog(previous)
    last = catalog.get("photos", {})
    title = relative_key(d)
    stocks, paths, prior, issues = {}, {}, {}, []
    saved = 0
    for name, entry in photos.items():
        role, view = entry.get("role", "shape"), entry.get("view", "unknown")
        series = relative_key(entry) or title
        if role == "skip":
            continue
        if role == "check" and title and series != title:
            flag(issues, "DIFFERENT_SERIES", name, "Verify the held photo matches the model, year and market.", "REVIEW")
        if role == "shape" and title and series != title:
            flag(issues, "DIFFERENT_SERIES", name, "Retain as context only. Establish the exact year, package and market.", "REVIEW")
            role = "detail"
        if view in ("detail", "open") and role == "shape":
            role = view
        prior[name] = last[name] if isinstance(last.get(name), dict) else {}
        asset = _source(name, entry, base, dst, previous, prior[name], fetch, issues)
        if not asset:
            if role == "check":
                flag(issues, "MISSING_CHECK", name, "Restore this held photo before assessing the model.", "REVIEW")
            continue
        path, source, sha, reused = asset
        saved += reused
        check("sha256" not in entry or sha == entry["sha256"].lower(), f"Input changed: {name}")
        paths[name] = path
        stocks[name] = dict(path=relative(path, dst), sha256=sha, role=role, view=view, series=series,
                            source=source, credit=entry.get("credit", ""), note=entry.get("note", ""))

    held = {n: r["path"] for n, r in stocks.items() if r["role"] == "check"}
    visible = [n for n in stocks if n not in held]
    checks = sorted(stocks[n]["sha256"] for n in held)
    check(len(set(checks)) == len(checks), "Duplicate check photos")
    check(not set(checks).intersection(stocks[n]["sha256"] for n in visible), "Training/check leak: duplicate photo")
    cold = {n for n, item in stocks.items() if not _restore_metadata(paths[n], item, prior[n], checks)}
    # Check images never enter the page buffer, even when a previous run had other roles.
    fingerprints, active, sheets, rows = {}, {}, {}, []
    for name in [*held, *visible]:
        item = stocks[name]
        pixels = thumb = None
        if name in cold or (name in held and cold):
            pixels = _pixels(paths[name], item, checks)
            if held:
                fp = np.asarray(pixels.convert("L").resize((32, 24), Image.Resampling.BILINEAR), dtype=np.int16)
                for other, sample in fingerprints.items():
                    check(item["pixels"] != stocks[other]["pixels"] and np.abs(fp - sample).mean() >= 1.0,
                          f"Duplicate check or training/check leak between {name} and {other}")
                if name in held:
                    fingerprints[name] = fp
            if name not in held:
                thumb = _thumb(pixels)
        if name in held:
            continue
        if item["role"] == "shape":
            alias = active.setdefault(item["pixels"], name)
            if alias != name:
                item["role"] = "detail"
                flag(issues, "DUPLICATE_REFERENCE", name, f"Do not count another copy of {alias} as a different view.", "REVIEW")
            else:
                saved += _gray(previous, prior[name], dst, name, item, pixels)
        del pixels
        rows.append((name, item, thumb))
        if len(rows) == 12 or name == visible[-1]:
            index = len(sheets) + 1
            sheets[f"sheet-{index:02d}.jpg"] = _sheet(dst, previous, catalog, index, rows)
            rows = []

    views = {n: r["path"] for n, r in stocks.items() if r["role"] == "shape"}
    if views and not held and not any(i["code"] == "MISSING_CHECK" for i in issues):
        flag(issues, "MISSING_CHECK", "photos", "Reserve an independent check view before fitting.", "REVIEW")
    covered = {v["view"] for v in stocks.values() if v["role"] == "shape"}
    if any(v["role"] == "open" for v in stocks.values()):
        covered.add("open")
    prompts = {k: f"{d['model']} {SUGGEST[k]}" for k in desired if k not in covered}
    options = dict(d.get("maps", {}))
    if options.get("weights"):
        options["weights"] = {k: str((base / p).resolve()) for k, p in options["weights"].items()}
    maps = request_map(list(views), stocks, dst, dict(d, maps=options), previous, issues)
    write(dst / "catalog.json", dict(model=d["model"], series=title, photos=stocks, maps=maps, sheets=sheets))
    write(dst / "inputs.json", dict(images=views))
    write(dst / "checks.json", dict(images=held))
    write(dst / "search.json", prompts)
    saved += sum((dst / m["path"] / f).stat().st_size for m in maps.values() if m["reused"] for f in m["files"])
    storage = dict(reused_bytes=saved, new_asset_bytes=sum(p.stat().st_size for p in dst.rglob("*") if p.is_file() and p.suffix!=".json"),
                   policy="Keep the runs linked in catalog.json. Keep originals at their recorded pixel sizes, gray previews at most 1600 px.")
    next_step = "Review sheet-01.jpg and inspect the most useful missing view." if sheets else "Use search.json to collect candidate images."
    if any(i["code"] == "MISSING_CHECK" for i in issues):
        next_step = "Supply the missing independent check photo before fitting."
    report = dict(status="REVIEW" if issues else "INFO", scope="Image selection. The agent must check trim, pose, aliases and occlusions.",
                  storage=storage, issues=issues, missing=list(prompts), brief=dict(photos=len(stocks), active=len(views), held=len(held),
                  reused_mib=round(saved/1048576, 2),
                  maps={k: "reused" if item["reused"] else "computed" for k, item in maps.items()}, missing_views=list(prompts),
                  next=next_step,
                  look_at=["sheet-01.jpg"] if sheets else []))
    write(dst / "report.json", report)
    return report
