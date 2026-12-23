"""Pick useful stills from walkaround, review and driving videos. The agent looks at one sheet instead of an hour of film."""

import cv2 as cv
import numpy as np
from quality import check, file_id, flag, read, result, write

SMALL = 480


def grab(cap, at):
    cap.set(cv.CAP_PROP_POS_MSEC, at * 1000)
    ok, im = cap.read()
    return im if ok else None


def small(im):
    k = SMALL / max(im.shape[:2])
    return cv.cvtColor(cv.resize(im, None, fx=k, fy=k, interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY)


def bars(im):
    """Black borders shift the optical centre, so they are measured and removed."""
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    dark = lambda v: v < 18
    top = next((i for i, v in enumerate(g.max(1)) if not dark(v)), 0)
    low = next((i for i, v in enumerate(g.max(1)[::-1]) if not dark(v)), 0)
    left = next((i for i, v in enumerate(g.max(0)) if not dark(v)), 0)
    right = next((i for i, v in enumerate(g.max(0)[::-1]) if not dark(v)), 0)
    return left, top, right, low


def crisp(g):
    """Sharpness in the weaker direction. Motion blur wipes out one direction and leaves the other intact."""
    g = cv.GaussianBlur(g, (0, 0), 0.8).astype(np.float32)
    out = []
    for kernel in ([[1, -2, 1]], [[1], [-2], [1]]):
        lap = np.abs(cv.filter2D(g, cv.CV_32F, np.float32(kernel)))
        tiles = [np.percentile(t, 95) for row in np.array_split(lap, 4) for t in np.array_split(row, 4, 1)]
        out.append(float(np.sort(tiles)[-6:].mean()))
    return min(out)


def moved(a, b):
    """How far the view changed. None means there is nothing in common."""
    orb = cv.ORB_create(700)
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None or min(len(ka), len(kb)) < 20:
        return None
    pairs = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=True).match(da, db)
    pairs = [m for m in pairs if m.distance < 48]
    if len(pairs) < 18:
        return None
    p = np.float32([ka[m.queryIdx].pt for m in pairs])
    q = np.float32([kb[m.trainIdx].pt for m in pairs])
    return float(np.median(np.linalg.norm(p - q, axis=1))) / SMALL


def shots(video, spec):
    cap = cv.VideoCapture(str(video))
    check(cap.isOpened(), f"Cannot read {video.name}. Convert it to H.264 MP4 first")
    fps = cap.get(cv.CAP_PROP_FPS) or 25
    length = cap.get(cv.CAP_PROP_FRAME_COUNT) / fps
    start, end = float(spec.get("from", 0)), min(float(spec.get("to", length)), length)
    check(0 <= start < end, f"{video.name}: from and to are seconds inside the video")
    step = float(spec.get("every_s", 0.5))
    check(0.1 <= step <= 10, "Use every_s from 0.1 to 10")
    out, last, shot = [], None, 0
    for at in np.arange(start, end, step):
        im = grab(cap, at)
        if im is None:
            continue
        g = small(im)
        hist = cv.normalize(cv.calcHist([cv.resize(im, (160, 90))], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3), None).ravel()
        if last is not None and cv.compareHist(last, hist, cv.HISTCMP_CORREL) < 0.55:
            shot += 1
        last = hist
        out.append(dict(at=float(at), shot=shot, g=g, sharp=crisp(g)))
    return cap, out


def choose(rows, turn):
    """Inside each shot keep the sharpest frame of every new viewpoint."""
    kept = []
    for shot in sorted({r["shot"] for r in rows}):
        mine = [r for r in rows if r["shot"] == shot]
        level = np.median([r["sharp"] for r in mine])
        anchor, bucket = None, []

        def close():
            if bucket:
                best = max(bucket, key=lambda r: r["sharp"])
                if best["sharp"] > 0.6 * level:
                    kept.append(best)

        for r in mine:
            far = anchor is None or (moved(anchor["g"], r["g"]) or 1.0) > turn
            if far:
                close()
                anchor, bucket = r, []
            bucket.append(r)
        close()
    # The same scene often returns later in a film.
    out = []
    for r in sorted(kept, key=lambda r: -r["sharp"]):
        d = [moved(q["g"], r["g"]) for q in out]
        if all(v is None or v > turn * 0.7 for v in d):
            out.append(r)
    return out


def run(src, dst):
    spec = read(src)
    check(not set(spec) - {"videos", "keep", "turn"}, "Use videos, keep and turn")
    check(spec.get("videos"), "List local video files. Save them yourself where the source allows it, or take screenshots")
    keep, turn = int(spec.get("keep", 60)), float(spec.get("turn", 0.08))
    check(1 <= keep <= 400 and 0.02 <= turn <= 0.5, "Use keep 1..400 and turn 0.02..0.5")
    issues, items, sheet = [], [], []
    (dst / "stills").mkdir()
    share = max(3, keep // len(spec["videos"]))
    for v, row in enumerate(spec["videos"], 1):
        check(not set(row) - {"file", "source", "title", "variant", "from", "to", "every_s", "kind"}, "Unexpected video field")
        path = (src.parent / row["file"]).resolve(strict=True)
        if not row.get("variant"):
            flag(issues, "VARIANT_UNKNOWN", path.name, "Identify year, trim, bumpers and wheels before using these stills.", "REVIEW")
        if not row.get("source"):
            flag(issues, "SOURCE_UNKNOWN", path.name, "Record where the film comes from.", "REVIEW")
        cap, rows = shots(path, row)
        best = choose(rows, turn)[:share]
        if not best:
            flag(issues, "NO_SHARP_FRAME", path.name, "Use a slower part of the film or a higher resolution.", "REVIEW")
        for r in sorted(best, key=lambda r: r["at"]):
            im = grab(cap, r["at"])
            left, top, right, low = bars(im)
            h, w = im.shape[:2]
            im = im[top : h - low, left : w - right]
            if min(im.shape[:2]) < 200:
                continue
            name = f"film{v:02d}-shot{r['shot'] + 1:03d}-{r['at']:07.1f}s.png"
            ok, data = cv.imencode(".png", im)
            (dst / "stills" / name).write_bytes(data.tobytes())
            centre = [(w - 1) / 2 - left, (h - 1) / 2 - top]
            items.append(dict(file="stills/" + name, film=path.name, source=row.get("source"), at_s=round(r["at"], 2),
                              shot=f"{v}-{r['shot'] + 1}", size=[im.shape[1], im.shape[0]], sharpness=round(r["sharp"], 1),
                              variant=row.get("variant"), principal=centre if any((left, top, right, low)) else None,
                              kind=row.get("kind")))  # fmt: skip
            k = 300 / im.shape[1]
            t = np.full((200, 304, 3), 30, np.uint8)
            m = cv.resize(im, None, fx=k, fy=k, interpolation=cv.INTER_AREA)[:176]
            t[22 : 22 + m.shape[0], 2 : 2 + m.shape[1]] = m
            cv.putText(t, f"{len(items)}  {name[:-4]}", (5, 15), 0, 0.4, (255, 255, 255), 1, cv.LINE_AA)
            sheet.append(t)
        cap.release()
    for page in range(0, len(sheet), 40):
        tiles = sheet[page : page + 40]
        while len(tiles) % 5:
            tiles.append(np.full((200, 304, 3), 30, np.uint8))
        ok, data = cv.imencode(".jpg", np.vstack([np.hstack(tiles[i : i + 5]) for i in range(0, len(tiles), 5)]))
        (dst / f"stills-{page // 40 + 1}.jpg").write_bytes(data.tobytes())
    if items:
        flag(issues, "VIDEO_OPTICS", "stills",
             "Action cameras, phones and stabilisers change the field of view inside one film. Let each still have its own focal length "
             "and check straight lines before measuring.", "REVIEW")  # fmt: skip
    data = dict(status=result(issues), scope="Stills for looking and measuring. Nothing is verified yet.", issues=issues, stills=items,
                inputs={row["file"]: file_id((src.parent / row["file"]).resolve()) for row in spec["videos"]},
                ready_for_panel_trial=False,
                brief=dict(films=len(spec["videos"]), stills=len(items), shots=len({i["shot"] for i in items}), look_at="stills-1.jpg"))  # fmt: skip
    write(dst / "report.json", data)
    return data
