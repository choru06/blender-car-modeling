"""Build a local, agent-owned photo workset. Retain original pixels and strip no metadata in place."""

import numpy as np
import cv2 as cv
import os
from quality import file_id, check, write, flag, result
from vehicle_plan import template


def camera_notes(path):
    # Keep only potentially useful optical tags. Never copy location, owner or device identifiers.
    try:
        from PIL import Image

        with Image.open(path) as im:
            root = im.getexif()
            ex = root.get_ifd(34665)
            return dict(
                orientation=int(root.get(274, 1)),
                lens_mm=float(ex[37386]) if ex.get(37386) else None,
                equiv_35_mm=float(ex[41989]) if ex.get(41989) else None,
            )
    except Exception:
        return {}


def run(source, dest):
    allow = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".avif", ".heic", ".heif"}
    check(source.is_dir(), "Point start at a directory of vehicle reference photos")
    items = sorted(
        (
            p
            for p in source.rglob("*")
            if p.suffix.lower() in allow and p.is_file() and dest not in p.parents
        ),
        key=lambda p: str(p).casefold(),
    )
    check(items, "No vehicle image files found")
    sources = {}
    photos = {}
    seen = []
    issues = []
    page = []
    contact = []

    def publish():
        while len(page) % 3:
            page.append(np.full_like(page[0], 242))
        sheet = np.vstack([np.hstack(page[i : i + 3]) for i in range(0, len(page), 3)])
        name = "survey-%02d.jpg" % (len(contact) + 1)
        ok, payload = cv.imencode(".jpg", sheet, [cv.IMWRITE_JPEG_QUALITY, 93])
        check(ok, "Contact sheet encoding failed")
        with (dest / name).open("xb") as f:
            f.write(payload.tobytes())
        contact.append(name)
        page.clear()

    for idx, path in enumerate(items):
        name = "V%03d" % (idx + 1)
        try:
            rel = os.path.relpath(path, dest).replace(os.sep, "/")
        except ValueError:
            rel = str(path)
        record = dict(
            image=rel,
            sha256=file_id(path),
            decision="unreviewed",
            reason="",
            optical_tags=camera_notes(path),
        )
        sources[name] = record
        im = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
        if im is None:
            flag(
                issues,
                "UNREADABLE_PHOTO",
                name,
                "Obtain a lossless supported version retaining the original crop.",
                "REVIEW",
            )
            continue
        h, w = im.shape[:2]
        record.update(size=[w, h])
        if record["optical_tags"].get("orientation", 1) != 1:
            flag(
                issues,
                "ORIENTATION_TAG",
                name,
                "Normalize a working copy, record the transform and restart before clicking.",
                "REVIEW",
            )
        gray = cv.resize(
            cv.cvtColor(im, cv.COLOR_BGR2GRAY), (80, 60), interpolation=cv.INTER_AREA
        ).astype(float)
        thumb = (gray - gray.mean()) / max(gray.std(), 1.0)
        for k, ref in seen:
            plain = np.mean((thumb - ref) ** 2)
            mirrored = np.mean((thumb[:, ::-1] - ref) ** 2)
            if min(plain, mirrored) < 0.005:
                record["likely_duplicate_of"] = k
                record["possibly_flipped"] = bool(mirrored < plain)
                flag(
                    issues,
                    "SIMILAR_FRAME",
                    name,
                    "Review duplicates, mirrored copies and repeated cameras. Keep independent views.",
                    "REVIEW",
                    other=k,
                )
                break
        seen.append((name, thumb))
        photos[name] = dict(
            image=rel,
            size=[w, h],
            variant="",
            side=None,
            frame="unknown",
            steering="unknown",
            conditions=dict(paint="", place="", weather="", time="", lighting=""),
            wheel_seeds={},
        )
        card = np.full((290, 412, 3), 242, np.uint8)
        r = min(398 / w, 244 / h)
        iw, ih = max(1, round(r * w)), max(1, round(r * h))
        x = 206 - iw // 2
        y = 128 - ih // 2
        card[y : y + ih, x : x + iw] = cv.resize(im, (iw, ih), interpolation=cv.INTER_AREA)
        cv.putText(card, name, (9, 276), cv.FONT_HERSHEY_DUPLEX, 0.59, (27, 38, 44), 1, cv.LINE_AA)
        cv.putText(
            card, f"{w} x {h}", (93, 276), cv.FONT_HERSHEY_SIMPLEX, 0.47, (69, 80, 86), 1, cv.LINE_AA
        )
        if "likely_duplicate_of" in record:
            cv.putText(
                card,
                "check " + record["likely_duplicate_of"],
                (265, 276),
                0,
                0.46,
                (24, 71, 171),
                1,
                cv.LINE_AA,
            )
        page.append(card)
        if len(page) == 12:
            publish()
    if page:
        publish()
    check(photos, "No decodable images")
    write(dest / "lineplan.json", template(sources))
    write(dest / "cameras-draft.json", dict(car={}, photos=photos, tracks={}, rails=[]))
    flag(
        issues,
        "AGENT_SURVEY",
        "project",
        "The agent must inspect these sources, identify the vehicle and measurements, find supplemental references as needed, and complete all line groups.",
        "REVIEW",
    )
    data = dict(
        status=result(issues),
        scope="Reference intake. No model or authorization yet.",
        issues=issues,
        count=len(sources),
        sheets=contact,
        usable_formats=len(photos),
        next="Agent reviews the references and builds 3D guides. Never request that the user fill the files.",
    )
    write(dest / "report.json", data)
    return data
