"""Audit one local folder visually before selecting frames. No inference or network use."""

from collections import defaultdict
import hashlib, re
from PIL import Image, ImageDraw, ImageFont, ImageOps
from quality import check, flag, file_id, read, write


def _sources(folder, shortlist):
    if shortlist and folder.is_file():
        catalog = read(folder)
        records = catalog.get("photos") if isinstance(catalog, dict) else None
        check(isinstance(records, dict) and 0 < len(records) <= 120, "Use a references catalog.json")
        photos, expected, held = {}, {}, []
        for name, item in records.items():
            check(isinstance(item, dict), "Invalid reference entry")
            if item.get("role") not in ("shape", "check"):
                continue
            check(isinstance(item.get("path"), str) and re.fullmatch("[a-f0-9]{64}", str(item.get("sha256"))),
                  "Expected reference path and sha256")
            photos[name] = folder.parent / item["path"]
            expected[name] = item["sha256"]
            if item["role"] == "check":
                held.append(name)
        return photos, expected, held
    check(folder.is_dir(), "scan takes a directory")
    order = lambda f: [(0, int(k)) if k.isdigit() else (1, k.casefold()) for k in re.split(r"(\d+)", f.name)]
    files = sorted(
        (
            p
            for p in folder.iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp")
            and p.is_file()
            and not p.is_symlink()
        ),
        key=order,
    )
    check(0 < len(files) <= 400, "Scan 1..400 local images at a time")
    photos = {p.stem: p for p in files}
    check(len(photos) == len(files), "Give all files distinct names excluding extensions")
    return photos, {}, []


def _page(rows, labels, pages, dst, ranked=False):
    font = ImageFont.load_default(size=15)
    cols = min(4, len(rows)) if ranked else 4
    cw, ch = 258, 195
    panel = Image.new("RGB", (cw * cols, ch * ((len(rows) + cols - 1) // cols)), (22, 29, 33))
    pages.append("index-%02d.jpg" % (len(pages) + 1))
    for i, (name, thumb) in enumerate(rows):
        view = labels[name]
        view["page"] = pages[-1]
        lens = view["exif_35mm"]
        line = view["id"] + ("   " + str(lens) + "mm eq." if lens else "")
        if ranked:
            line += "   " + " ".join(view["thumb"]["advice"])
        elif view["duplicate"]:
            line += "   COPY"
        x, y = (i % cols) * cw, (i // cols) * ch
        panel.paste(thumb, (x + (cw - thumb.width) // 2, y + (ch - 23 - thumb.height) // 2))
        ImageDraw.Draw(panel).text((x + 6, y + ch - 21), line, fill="#EEEFEF", font=font)
    panel.save(dst / pages[-1], quality=91)


def run(d, base, dst):
    check(set(d) <= {"scan", "hold", "shortlist", "view_hints"}, "Use scan, optional hold, shortlist and view_hints")
    limit = d.get("shortlist")
    if "shortlist" in d:
        check(type(limit) is int and 1 <= limit <= 16, "shortlist takes an integer from 1 to 16")
        from photo_select import Sample, choose, validate_hint

    check(limit or "view_hints" not in d, "view_hints requires shortlist")
    photos, expected, reserved = _sources((base / d["scan"]).resolve(strict=True), limit)
    hints = d.get("view_hints", {})
    check(isinstance(hints, dict) and hints.keys() <= photos.keys(), "view_hints takes known photo IDs")
    hold = d.get("hold", [])
    check(
        isinstance(hold, list)
        and all(isinstance(k, str) and k in photos for k in hold)
        and len(hold) == len(set(hold)),
        "hold takes distinct file stems",
    )
    hold = list(dict.fromkeys(reserved + hold))
    check(len(hold) < len(photos), "All images withheld")
    labels = {}
    batch = defaultdict(list)
    pages, issues = [], []
    held_id = {expected.get(k) or file_id(photos[k]) for k in hold}
    signatures, samples, rows = {}, {}, []
    for name, file in photos.items():
        if name in hold:
            continue
        digest = file_id(file)
        check(not expected or digest == expected[name], "Photo changed since references scan")
        if digest in held_id:
            flag(issues, "HELD_COPY", name, "Exclude this duplicate of a held image.", "REVIEW")
            continue
        if name in hints:
            validate_hint(hints[name])
        with Image.open(file) as im:
            exif = im.getexif()
            tag = exif.get(274, 1)
            lens = exif.get_ifd(34665).get(41989) if 34665 in exif else None
            lens = int(lens) if lens else None
            size = im.size
            check(size[0] * size[1] <= 100_000_000, "Resize overly large images before scanning")
            im.draft("RGB", (398, 320))
            thumb = ImageOps.exif_transpose(im).convert("RGB")
            thumb.thumbnail((254, 169))
        sig = hashlib.sha256(thumb.tobytes()).hexdigest()
        if limit:
            sig = (thumb.size, sig)
        other = signatures.get(sig)
        if other:
            flag(issues, "COPY", name, "Use only one of these views.", "REVIEW", also=other)
        elif not limit or (tag in (0, 1) and hints.get(name, {}).get("fits") is not False):
            signatures[sig] = name
        if tag not in (0, 1):
            flag(issues, "ROTATED_FRAME", name, "Bake EXIF rotation before calibration.", "REVIEW")
        caption = name if name.isascii() and name.isprintable() and len(name) < 19 else f"#{len(labels) + 1}"
        labels[name] = dict(
            id=caption,
            size_px=size,
            sha256=digest,
            exif_35mm=lens,
            orientation=tag,
            page=None,
            duplicate=other,
        )
        if name in hints:
            labels[name]["hint"] = hints[name]
        batch[str(lens or "unknown")].append(name)
        if not limit:
            rows.append((name, thumb))
            if len(rows) == 16:
                _page(rows, labels, pages, dst)
                rows.clear()
        elif tag in (0, 1) and not other and hints.get(name, {}).get("fits") is not False:
            # cue_models.decode at the default map width of 504 (36 blocks of 14).
            if 8 <= round(36 * size[1] / size[0]) <= 80:
                samples[name] = Sample(thumb, labels[name])
            else:
                flag(issues, "MAP_ASPECT", name, "Review the aspect ratio before making maps.", "REVIEW")
    check(labels, "No usable photos outside held copies")
    if limit:
        check(samples, "No upright working views suitable for default cue maps")
        rows = choose(samples, labels, limit)
    if rows:
        _page(rows, labels, pages, dst, ranked=bool(limit))
    report = dict(
        schema="cue-index/1",
        scope="Contact sheets and lens metadata only. Check generation, trim and angle by eye.",
        status="REVIEW" if issues else "INFO",
        issues=issues,
        views=labels,
        lens_groups=batch,
        held=hold,
        brief=dict(photos=len(labels), held=len(hold), look_at=pages),
    )
    if limit:
        selected = [name for name, _ in rows]
        report["scope"] = "Thumbnail suggestions only. Verify trim, lens and viewpoint by eye."
        report["shortlist"] = selected
        report["brief"].update(proposed=len(selected), next="Review shortlist.json")
        write(dst / "shortlist.json", dict(catalog="catalog.json", select=selected, backend="v2"))
    write(
        dst / "catalog.json",
        dict(images={k: photos[k] for k in labels}, sha256={k: v["sha256"] for k, v in labels.items()}),
    )
    write(dst / "report.json", report)
    return report
