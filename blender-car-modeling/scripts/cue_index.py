"""Audit one local folder visually before selecting frames. No inference or network use."""

from collections import defaultdict
import hashlib, re
from PIL import Image, ImageDraw, ImageOps
from quality import check, flag, file_id, write


def run(d, base, dst):
    check(set(d) <= {"scan", "hold"}, "Use scan and an optional list of held photo IDs")
    folder = (base / d["scan"]).resolve(strict=True)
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
    photos = {p.stem: str(p) for p in files}
    check(len(photos) == len(files), "Give all files distinct names excluding extensions")
    hold = d.get("hold", [])
    check(
        isinstance(hold, list)
        and all(isinstance(k, str) and k in photos for k in hold)
        and len(hold) == len(set(hold)),
        "hold takes distinct file stems",
    )
    check(len(hold) < len(files), "All images withheld")
    from PIL import ImageFont

    font = ImageFont.load_default(size=15)
    cols, rows = 4, 4
    cw, ch = 258, 195
    labels = {}
    batch = defaultdict(list)
    pages, issues = [], []
    held_id = {file_id(photos[k]) for k in hold}
    signatures = {}
    panel = None
    for file in files:
        name = file.stem
        if name in hold:
            continue
        digest = file_id(file)
        if digest in held_id:
            flag(issues, "HELD_COPY", name, "Exclude this duplicate of a held image.", "REVIEW")
            continue
        with Image.open(file) as im:
            exif = im.getexif()
            tag = exif.get(274, 1)
            lens = exif.get_ifd(34665).get(41989) if 34665 in exif else None
            lens = int(lens) if lens else None
            size = im.size
            check(size[0] * size[1] <= 100_000_000, "Resize overly large images before scanning")
            im.draft("RGB", (398, 320))
            thumb = ImageOps.exif_transpose(im).convert("RGB")
            thumb.thumbnail((cw - 4, ch - 26))
        sig = hashlib.sha256(thumb.tobytes()).hexdigest()
        other = signatures.get(sig)
        if other:
            flag(issues, "COPY", name, "Use only one of these views.", "REVIEW", also=other)
        else:
            signatures[sig] = name
        if tag not in (0, 1):
            flag(issues, "ROTATED_FRAME", name, "Bake EXIF rotation before calibration.", "REVIEW")
        caption = name if name.isascii() and name.isprintable() and len(name) < 19 else f"#{len(labels) + 1}"
        line = caption + ("   " + str(lens) + "mm eq." if lens else "") + ("   COPY" if other else "")
        i = len(labels) % (cols * rows)
        if i == 0:
            if panel is not None:
                panel.save(dst / pages[-1], quality=91)
            pages.append("index-%02d.jpg" % (len(pages) + 1))
            panel = Image.new("RGB", (cw * cols, ch * rows), (22, 29, 33))
        x, y = (i % cols) * cw, (i // cols) * ch
        panel.paste(thumb, (x + (cw - thumb.width) // 2, y + (ch - 23 - thumb.height) // 2))
        ImageDraw.Draw(panel).text((x + 6, y + ch - 21), line, fill="#EEEFEF", font=font)
        labels[name] = dict(
            id=caption,
            size_px=size,
            sha256=digest,
            exif_35mm=lens,
            orientation=tag,
            page=pages[-1],
            duplicate=other,
        )
        batch[str(lens or "unknown")].append(name)
    check(labels, "No usable photos outside held copies")
    panel.crop((0, 0, cw * cols, (i // cols + 1) * ch)).save(dst / pages[-1], quality=91)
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
    write(
        dst / "catalog.json",
        dict(images={k: photos[k] for k in labels}, sha256={k: v["sha256"] for k, v in labels.items()}),
    )
    write(dst / "report.json", report)
    return report
