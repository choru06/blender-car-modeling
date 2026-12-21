"""Build a local, agent-owned photo workset. Retain original pixels and strip no metadata in place."""

import numpy as np
import cv2 as cv
import os
from quality import file_id, check, write, flag, result, read
import re
from photo_frames import active_frame, descriptor, match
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


def run(source, dest, previous=None):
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
    old = read(previous).get("sources", {}) if previous else {}
    if previous:
        check(old, "Pass the original lineplan.json to --previous")
    locations = {(previous.parent / v["image"]).resolve(): k for k, v in old.items()}
    next_id = max([int(k[1:]) for k in old if re.fullmatch(r"V[0-9]+", k)] + [0]) + 1
    # Reserve old IDs even when new files sort before their originals.
    items.sort(key=lambda p: (0, locations[p]) if p in locations else (1, str(p).casefold()))
    features = {}
    from axle_hints import suggest, panels

    counts = dict(page_candidates=0, same_exposure=0, unchanged=0, axle_hints=0)
    wheel_cards = []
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

    for path in items:
        name = locations.get(path)
        if not name:
            name = "V%03d" % next_id
            next_id += 1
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
        if name in old and old[name]["sha256"] == record["sha256"]:
            counts["unchanged"] += 1
        elif name in old:
            flag(
                issues,
                "SOURCE_REPLACED",
                name,
                "Re-measure this file. The prior pixels changed.",
                "REVIEW",
            )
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
        window = active_frame(im)
        if window:
            counts["page_candidates"] += 1
            record["page_candidate"] = window
            flag(
                issues,
                "PAGE_INSET",
                name,
                "Confirm the photographic window and retain the original pixel coordinates. The inset center is only a provisional hypothesis.",
                "REVIEW",
                **window,
            )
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
            if gray.std() < 2.0:
                break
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
        record["exposure_id"] = record["sha256"]
        d = descriptor(im, window)
        for peer, other in features.items():
            rpt = sources[peer]
            if rpt.get("likely_duplicate_of"):
                continue
            if record["sha256"] == rpt["sha256"]:
                hit = dict(
                    from_reference=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                    scale=1.0,
                    mirrored=False,
                    exact=True,
                )
            else:
                hit = match(other, d, rpt["size"], [w, h])
            if not hit:
                continue
            record.update(
                likely_duplicate_of=peer, possibly_flipped=hit["mirrored"], registration_hint=hit
            )
            break
        features[name] = d
        if "likely_duplicate_of" in record:
            counts["same_exposure"] += 1
            peer = record["likely_duplicate_of"]
            record["exposure_id"] = sources[peer]["exposure_id"]
            flag(
                issues,
                "REPEATED_EXPOSURE",
                name,
                "Use one geometry view. Check local trim differences and use the other crop for detail only.",
                "REVIEW",
                other=peer,
            )
        photos[name] = dict(
            image=rel,
            size=[w, h],
            variant="",
            side=None,
            frame="unknown",
            steering="unknown",
            conditions=dict(paint="", place="", weather="", time="", lighting=""),
            wheel_seeds={},
            exposure_id=record["exposure_id"],
            parts={},
            source_sha256=record["sha256"],
        )
        if window:
            photos[name]["page_candidate"] = window
        if record["optical_tags"].get("orientation", 1) == 1 and not record.get("possibly_flipped"):
            previous_record = old.get(name, {})
            if previous_record.get("sha256") == record["sha256"] and "axle_candidates" in previous_record:
                pairs = previous_record["axle_candidates"]
            else:
                pairs = suggest(im, window)
            record["axle_candidates"] = pairs
            if pairs:
                counts["axle_hints"] += 1
                photos[name]["axle_candidates"] = pairs
                wheel_cards.extend(panels(im, name, pairs))
        if record.get("registration_hint"):
            photos[name]["registration_hint"] = record["registration_hint"]
        if record.get("likely_duplicate_of"):
            photos[name]["detail_of"] = record["likely_duplicate_of"]
        if record.get("possibly_flipped"):
            photos[name]["mirrored"] = True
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
        if window:
            l, t, rr, bb = window["xyxy"]
            cv.rectangle(
                card,
                (x + round(l * r), y + round(t * r)),
                (x + round(rr * r), y + round(bb * r)),
                (0, 175, 248),
                1,
            )
        for u, v, rad in (record.get("axle_candidates") or [{"hints": []}])[0]["hints"]:
            cv.drawMarker(
                card,
                (x + round(u * r), y + round(v * r)),
                (67, 225, 253),
                cv.MARKER_CROSS,
                12,
                1,
                cv.LINE_AA,
            )
        page.append(card)
        if len(page) == 12:
            publish()
    if page:
        publish()
    for i in range(0, len(wheel_cards), 24):
        tiles = wheel_cards[i : i + 24]
        cols = min(6, len(tiles))
        tiles.extend(np.full_like(tiles[0], 36) for _ in range(-len(tiles) % cols))
        montage = np.vstack([np.hstack(tiles[j : j + cols]) for j in range(0, len(tiles), cols)])
        cv.imencode(".jpg", montage, [cv.IMWRITE_JPEG_QUALITY, 93])[1].tofile(
            dest / f"axles-{i // 24 + 1:02d}.jpg"
        )
    check(photos, "No decodable images")
    write(dest / "lineplan.json", template(sources))
    write(dest / "project.json", dict(case="cameras-draft.json", request="survey.json"))
    write(dest / "survey.json", dict(car={}, views={}, tracks={}, paths=[]))
    write(
        dest / "cameras-draft.json",
        dict(car={}, target_parts={}, photos=photos, tracks={}, rails=[], draft_paths=[]),
    )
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
        brief=dict(
            count=len(photos), **counts, next="choose distinct views and match parts, then firstpass"
        ),
        next="Agent reviews the references and builds 3D guides. Never request that the user fill the files.",
    )
    write(dest / "report.json", data)
    return data
