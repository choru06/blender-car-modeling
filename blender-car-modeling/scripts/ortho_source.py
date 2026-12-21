"""Local raster/PDF intake for patent design sheets. No page is a trusted projection yet."""

import numpy as np
import cv2 as cv
from quality import check, flag, file_id, write


def pages(path, dpi=240):
    if path.suffix.lower() != ".pdf":
        im = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_GRAYSCALE | cv.IMREAD_IGNORE_ORIENTATION)
        check(im is not None, "Unsupported sheet image")
        yield 1, im
        return
    try:
        import pypdfium2 as pdf
    except ImportError as exc:
        raise ValueError("Use pypdfium2 for a local PDF or supply raster sheets") from exc
    doc = pdf.PdfDocument(str(path))
    try:
        for i in range(len(doc)):
            page = doc[i]
            try:
                scale = min(dpi / 72.0, 6000 / max(page.get_size()))
                bitmap = page.render(scale=scale, grayscale=True)
                try:
                    im = np.array(bitmap.to_numpy(), copy=True).reshape(bitmap.height, bitmap.width)
                finally:
                    bitmap.close()
                yield i + 1, im
            finally:
                page.close()
    finally:
        doc.close()


def figures(im):
    """Detect large spatially separated ink components. Avoid small captions, margins and page numbers."""
    h, w = im.shape
    check(min(h, w) >= 64 and max(h, w) <= 32000, "Check sheet dimensions")
    step = max(1, round(max(h, w) / 1900))
    small = cv.resize(im, (w // step, h // step), interpolation=cv.INTER_AREA) if step > 1 else im
    ink = (small < 181).astype(np.uint8)
    H, W = ink.shape
    n = max(3, round(min(H, W) * 0.008))
    grouped = cv.dilate(ink, np.ones((n, n), np.uint8))
    _, _, rects, _ = cv.connectedComponentsWithStats(grouped, 8)
    boxes = []
    for x, y, dx, dy, size in rects[1:]:
        if dx < W * 0.12 or dy < H * 0.064 or dx * dy < W * H * 0.024 or size < 0.015 * dx * dy:
            continue
        if dx > 0.99 * W and dy > 0.99 * H:
            continue
        # Use separate hypotheses for internal circles, text or other components
        # only if they are not inside an existing outer vehicle drawing.
        b = [
            max(0, (x - n) * step),
            max(0, (y - n) * step),
            min(w, (x + dx + n) * step),
            min(h, (y + dy + n) * step),
        ]
        boxes.append(list(map(int, b)))
    result = []
    for box in sorted(boxes, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1])):
        l, t, r, b = box
        if any(x <= l and y <= t and u >= r and v >= b for x, y, u, v in result):
            continue
        result.append(box)
    return sorted(result, key=lambda b: (b[1], b[0]))


def wheel_candidates(im):
    """Concentric ring support is a hint for a side elevation. Never reconstruct wheel geometry."""
    h, w = im.shape
    if w < 1.45 * h:
        return []
    mask = (im < 175).astype(np.uint8)
    contours, _ = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)
    rings = []
    for c in contours:
        if len(c) < 25:
            continue
        (u, v), (a, b), _ = cv.fitEllipse(c)
        if not (0.028 * w < a < 0.3 * w and 0.95 < min(a, b) / max(a, b) and 0.32 * h < v < 0.97 * h):
            continue
        radius = (a + b) / 4
        if np.std(np.linalg.norm(c[:, 0] - [u, v], axis=1)) > 0.04 * radius:
            continue
        rings.append([u, v, radius])
    groups = []
    for u, v, r in sorted(rings, key=lambda r: -r[2]):
        group = next((g for g in groups if np.hypot(g[0][0] - u, g[0][1] - v) < max(2.0, r * 0.06)), None)
        if group is None:
            groups.append([[u, v, r]])
        elif r < 0.85 * group[-1][2]:
            group.append([u, v, r])
    centers = [np.median(g, axis=0)[:2] for g in groups if len(g) >= 2]
    pairs = [
        (a, b)
        for a in centers
        for b in centers
        if 0.34 * w < b[0] - a[0] < 0.85 * w and abs(b[1] - a[1]) < 0.035 * h
    ]
    return [np.round(a, 2).tolist() for a in pairs[0]] if len(pairs) == 1 else []


def survey(src, dest):
    files = (
        [src]
        if src.is_file()
        else sorted(
            p
            for p in src.iterdir()
            if p.suffix.lower() in (".pdf", ".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff", ".webp")
            and p.is_file()
        )
    )
    records, views, issues = {}, {}, []
    cards = []

    def flush():
        if not cards:
            return
        n = 2 if len(cards) > 1 else 1
        if len(cards) % n:
            cards.append(np.full_like(cards[0], 246))
        image = np.vstack([np.hstack(cards[i : i + n]) for i in range(0, len(cards), n)])
        cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, 92])[1].tofile(
            dest / f"sheet-{(len(views) - 1) // 8 + 1:02d}.jpg"
        )
        cards.clear()

    for path in files:
        digest = file_id(path)
        for page, image in pages(path):
            boxes = figures(image)
            if not boxes:
                h, w = image.shape
                boxes = [[0, 0, w, h]]
                flag(
                    issues,
                    "ORTHO_PAGE",
                    path.name + "/" + str(page),
                    "Review this full sheet. Locate the exact figure manually.",
                    "REVIEW",
                )
            for box in boxes:
                x, y, r, b = box
                im = image[y:b, x:r]
                h, w = im.shape
                name = f"P{len(views) + 1:03d}"
                png = dest / (name + ".png")
                cv.imencode(".png", im)[1].tofile(png)
                hubs = wheel_candidates(im)
                sources = dict(
                    document=path.name, page=page, source_sha256=digest, xyxy=box, hub_candidates=hubs
                )
                records[name] = sources
                views[name] = dict(
                    image=png.name,
                    source_sha256=file_id(png),
                    orientation="unassigned",
                    anchors={},
                    checks={},
                    source=sources,
                )
                cell = np.full((318, 472, 3), 249, np.uint8)
                k = min(454 / w, 270 / h)
                ww, hh = max(1, int(w * k)), max(1, int(h * k))
                u, v = (472 - ww) // 2, (280 - hh) // 2
                cell[v : v + hh, u : u + ww] = cv.cvtColor(
                    cv.resize(im, (ww, hh), interpolation=cv.INTER_AREA), cv.COLOR_GRAY2BGR
                )
                for a, c in hubs:
                    cv.drawMarker(
                        cell, (u + round(a * k), v + round(c * k)), (40, 85, 220), cv.MARKER_CROSS, 13, 2
                    )
                cv.putText(
                    cell,
                    f"{name}    p{page}    {w} x {h}" + ("    axle hints" if hubs else ""),
                    (10, 302),
                    0,
                    0.57,
                    (28, 47, 59),
                    1,
                    cv.LINE_AA,
                )
                cards.append(cell)
                if len(cards) == 8:
                    flush()
    flush()
    check(views, "No usable drawing sheets")
    write(
        dest / "ortho.json",
        dict(source="", vehicle="", dimensions_mm={}, datums_mm={}, views=views, paths=[], rails=[]),
    )
    flag(
        issues,
        "ORTHO_UNASSIGNED",
        "sheets",
        "Assign physical axes, verify datum identities and exclude perspectives, sections and enlarged details.",
        "REVIEW",
    )
    data = dict(
        status="REVIEW",
        scope="Sheet hypotheses",
        views=records,
        issues=issues,
        ready_for_panel_trial=False,
        brief=dict(
            figures=len(views),
            axle_hints=sum(bool(i["hub_candidates"]) for i in records.values()),
            next="Review sheet images, edit ortho.json and run ortho on that file.",
        ),
    )
    write(dest / "report.json", data)
    return data
