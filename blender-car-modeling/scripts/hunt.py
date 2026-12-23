"""Before any surface: is every visible line of the car drawn? Marks strong edges in the photos that no drawn line explains."""

import cv2 as cv
import numpy as np
from quality import check, flag, project, projection, read, result, write

# What to look for, zone by zone. Every entry gets lines, or a note where you looked for it.
CHECKLIST = {
    "shoulder": "Line or roll that separates body side and window area",
    "beltline": "Lower edge of the side windows, with any kick at the rear",
    "side_crease": "Upper or main crease through the door handles",
    "lower_crease": "Crease or hollow in the lower doors",
    "sill_crease": "Break above the rocker",
    "front_fender": "Ridge over the front wheel, from lamp to door",
    "rear_haunch": "Muscle over the rear wheel, where it starts and fades",
    "arch_flare": "Lip and flare around both wheel openings",
    "c_pillar": "Edges on the rear pillar and floating roof breaks",
    "hood_ribs": "Ribs and valleys on the hood besides the shut line",
    "hood_edge": "Front edge of the hood and how it rolls down",
    "brow": "Fold above lamps and grille",
    "bumper_front": "Horizontal and vertical breaks of the front bumper",
    "intake_frame": "Frames around grille, intakes and fog lamps",
    "skid_front": "Lower guard or splitter",
    "gate_creases": "Folds on the tailgate, plate recess and handle",
    "lamp_shelf": "Fold that runs through or below the tail lamps",
    "bumper_rear": "Breaks of the rear bumper and its corners",
    "skid_rear": "Lower guard or diffuser",
    "roof_edge": "Bend between roof and side, ditch or moulding",
    "roof_rack": "Rack with its gap and feet",
    "roof_end": "End of the roof sheet, spoiler edges",
    "glass_edge": "Outer edge of windscreen, rear and quarter glass",
    "material_border": "Every border between two colours or materials: paint and black plastic, silver trim, chrome strips, glass, lamps, mesh, reflectors",
    "small_angle": "Every edge with any angle at all, also the faint ones that only catch the light: chamfers, recess rims, steps beside lamps",
}


def answered(have, names, issues, severity="REVIEW"):
    """have: {"shoulder": ["Shoulder"], "hood_ribs": "none, looked at V02 V04 V10"}"""
    check(isinstance(have, dict) and not set(have) - set(CHECKLIST), "found uses: " + ", ".join(CHECKLIST))
    gaps = []
    for k, text in CHECKLIST.items():
        v = have.get(k)
        if isinstance(v, str) and len(v.strip()) >= 8:
            continue
        if isinstance(v, list) and v:
            lost = [n for n in v if n not in names]
            check(not lost, f"{k}: no drawn line named " + ", ".join(lost))
            continue
        gaps.append(k)
        flag(issues, "CHARACTER_LINE_OPEN", k, text + ". Draw it, or write in which pictures you looked and found none.", severity)
    return gaps


def chains(gray, inside, scale):
    """Long smooth edges. Short ones are texture, reflections of trees and small parts."""
    g = cv.GaussianBlur(gray, (0, 0), 1.2 * scale)
    found = cv.createLineSegmentDetector(cv.LSD_REFINE_STD).detect(g)[0]
    seg = [] if found is None else np.asarray(found, float).reshape(-1, 4)
    seg = [s for s in seg if inside[tuple(np.clip(((s[1] + s[3]) / 2, (s[0] + s[2]) / 2), 0, np.array(inside.shape) - 1).astype(int))]]
    seg = [s for s in seg if np.hypot(s[2] - s[0], s[3] - s[1]) > 9 * scale]
    # Join pieces that carry on in the same direction, so a curved crease becomes one entry.
    lines = [np.array(s, float).reshape(2, 2) for s in seg]
    lines.sort(key=lambda p: -np.linalg.norm(p[1] - p[0]))
    used, out = np.zeros(len(lines), bool), []
    for i, first in enumerate(lines):
        if used[i]:
            continue
        used[i] = True
        run = [first[0], first[1]]
        grew = True
        while grew:
            grew = False
            for end in (0, 1):
                tip, back = (run[0], run[1]) if end == 0 else (run[-1], run[-2])
                d = (tip - back) / max(np.linalg.norm(tip - back), 1e-6)
                best, pick = 14 * scale, None
                for j in np.flatnonzero(~used):
                    for a, b in ((0, 1), (1, 0)):
                        gap = lines[j][a] - tip
                        e = lines[j][b] - lines[j][a]
                        e /= max(np.linalg.norm(e), 1e-6)
                        far = np.linalg.norm(gap)
                        if far < best and e @ d > 0.9 and abs(gap[0] * d[1] - gap[1] * d[0]) < 4 * scale and gap @ d > -4 * scale:
                            best, pick = far, (j, a, b)
                if pick:
                    j, a, b = pick
                    used[j] = True
                    more = [lines[j][a], lines[j][b]]
                    run = [more[1], more[0], *run] if end == 0 else [*run, *more]
                    grew = True
        out.append(np.array(run))
    return out


def run(src, dst):
    spec = read(src)
    check(not set(spec) - {"request", "images", "found", "skip", "near_px", "least"}, "Use request, images, found, skip, near_px and least")
    req = read((src.parent / spec["request"]).resolve(strict=True))
    names = {p["id"] for p in req["paths"]}
    issues, rows, files = [], {}, []
    gaps = answered(spec.get("found", {}), names, issues)
    near, least = float(spec.get("near_px", 6)), float(spec.get("least", 0.05))
    total = 0
    for name, file in spec["images"].items():
        cam = req["cameras"].get(name)
        check(cam, f"No camera for {name}")
        im = cv.imdecode(np.fromfile((src.parent / file).resolve(strict=True), np.uint8), cv.IMREAD_COLOR)
        check(im is not None and im.shape[1] == cam["width"], f"{name}: camera and picture differ in size")
        h, w = im.shape[:2]
        scale = max(h, w) / 1600
        P, eye = projection(cam), np.array(cam["matrix_world"])[:3, 3]
        drawn, cloud = [], []
        for p in req["paths"]:
            X = np.asarray(p["marks_mm"], float)
            for s in (1, -1) if p.get("mirror") else (1,):
                q = project(P, X * [1, s, 1] / 1000)
                cloud.append(q)
                # The far flank is hidden behind the car. Its lines explain nothing here.
                y, x = np.median(X[:, 1]) * s, np.median(X[:, 0])
                if abs(eye[0]) > 0.6 * abs(eye[1]) and abs(x) > 1100 and x * eye[0] < 0:
                    continue
                if abs(y) < 350 or y * eye[1] > 0 or abs(eye[1]) < 1.2:
                    drawn.append(q)
        hull = cv.convexHull(np.vstack(cloud).astype(np.float32)).astype(int)
        inside = np.zeros((h, w), np.uint8)
        cv.fillConvexPoly(inside, hull, 255)
        wide = np.ptp(hull[:, 0, 0])
        inside = cv.erode(inside, np.ones((3, 3), np.uint8), iterations=max(1, int(3 * scale)))
        for box in spec.get("skip", {}).get(name, []):
            x0, y0, x1, y1 = (int(v) for v in box)
            inside[y0:y1, x0:x1] = 0
        known = np.full((h, w), 255, np.uint8)
        for q in drawn:
            cv.polylines(known, [np.round(q).astype(int).reshape(-1, 1, 2)], False, 0, 1)
        away = cv.distanceTransform(known, cv.DIST_L2, 5)
        show = cv.addWeighted(im, 0.55, np.full_like(im, 25), 0.45, 0)
        for q in drawn:
            cv.polylines(show, [np.round(q * 16).astype(int).reshape(-1, 1, 2)], False, (90, 170, 60), max(1, round(scale)), cv.LINE_AA, 4)
        mine = []
        for c in chains(cv.cvtColor(im, cv.COLOR_BGR2GRAY), inside, scale):
            size = np.linalg.norm(np.diff(c, axis=0), axis=1).sum()
            if size < least * wide:
                continue
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
            q = np.stack([np.interp(np.linspace(0, s[-1], 40), s, x) for x in c.T], 1)
            far = away[np.clip(q[:, 1], 0, h - 1).astype(int), np.clip(q[:, 0], 0, w - 1).astype(int)] > near * scale
            if far.mean() > 0.7:
                mine.append((size, c))
        mine.sort(key=lambda r: -r[0])
        rows[name] = []
        for k, (size, c) in enumerate(mine[:40], 1):
            rows[name].append(dict(n=k, length_px=round(float(size), 1), px=c.round(1)))
            cv.polylines(show, [np.round(c * 16).astype(int).reshape(-1, 1, 2)], False, (40, 190, 255), max(1, round(1.6 * scale)), cv.LINE_AA, 4)
            m = c[len(c) // 2]
            cv.putText(show, str(k), (int(m[0] + 4 * scale), int(m[1] - 4 * scale)), 0, 0.55 * scale, (255, 255, 255), max(1, round(1.2 * scale)), cv.LINE_AA)
        total += len(rows[name])
        x, y, bw, bh = cv.boundingRect(hull)
        pad = int(20 * scale)
        cut = show[max(0, y - pad) : y + bh + pad, max(0, x - pad) : x + bw + pad]
        f = min(1.0, 1800 / cut.shape[1]) if cut.shape[1] > 1800 else min(2.0, 1500 / cut.shape[1])
        ok, data = cv.imencode(".jpg", cv.resize(cut, None, fx=f, fy=f, interpolation=cv.INTER_CUBIC if f > 1 else cv.INTER_AREA), [1, 88])
        (dst / f"{name}.jpg").write_bytes(data.tobytes())
        files.append(f"{name}.jpg")
    if total:
        flag(issues, "EDGES_UNEXPLAINED", "photos", "Look at every number once. Draw what is a fold, gap or edge of the car. Reflections move when the camera moves, real lines stay on the body.",
             "REVIEW", count={k: len(v) for k, v in rows.items()})  # fmt: skip
    data = dict(status=result(issues), scope="Search aid. A number is a question, not a line.", issues=issues, edges=rows, open=gaps, ready_for_panel_trial=False,
                brief=dict(drawn=len(names), checklist_open=len(gaps), open=gaps[:12], edges=total, look_at=files))  # fmt: skip
    write(dst / "report.json", data)
    return data
