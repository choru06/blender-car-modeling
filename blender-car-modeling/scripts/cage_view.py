"""One picture without a renderer: lines as edges, the bare cage, and the rounded skin."""

import cv2 as cv
import numpy as np

SIZE = (900, 480)
COLORS = dict(shut=(70, 70, 255), opening=(255, 170, 40), trim=(255, 170, 40), assembly=(80, 230, 80),
              glass=(200, 120, 255), hard_edge=(0, 200, 255), soft_roll=(0, 200, 255))  # fmt: skip


def axes(eye):
    z = np.array(eye, float)
    z /= np.linalg.norm(z)
    r = np.cross([0, 0, 1], z)
    r /= np.linalg.norm(r)
    return r, np.cross(z, r), z


def draw(pts, faces, eye, fit, wire, light=(0.35, -0.2, 0.9)):
    """Painter's order is enough for a car body seen from outside."""
    r, u, z = axes(eye)
    centre, scale = fit
    q = pts - centre
    uv = np.stack([q @ r * scale + SIZE[0] / 2, -(q @ u) * scale + SIZE[1] / 2], 1)
    depth = (q @ z)[faces].mean(1)
    a = pts[faces]
    n = np.cross(a[:, 1] - a[:, 0], a[:, -1] - a[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
    front = n @ z > 0
    beam = np.array(light) @ np.array([r, u, z])
    tone = 55 + 150 * np.clip(n @ (beam / np.linalg.norm(beam)), 0, 1) + 25 * np.clip(n @ z, 0, 1)
    im = np.full((SIZE[1], SIZE[0], 3), 40, np.uint8)
    poly = np.round(uv[faces] * 16).astype(np.int32)
    for i in np.argsort(depth):
        c = int(tone[i]) if front[i] else 70
        cv.fillConvexPoly(im, poly[i], (c, c, c), cv.LINE_AA if wire else cv.LINE_8, 4)
        if wire:
            cv.polylines(im, [poly[i].reshape(-1, 1, 2)], True, (45, 45, 45), 1, cv.LINE_AA, 4)
    return im, uv


def picture(plan, body, target, groups, center, lines):
    with np.load(plan) as f:
        cage, quads = f["control"], f["quads"]
    with np.load(body) as f:
        skin, tri = f["points"], f["tri"]
    lo, hi = skin.min(0), skin.max(0)
    fit = (lo + hi) / 2, 800 / np.linalg.norm((hi - lo)[:2])
    side = 1.0 if np.median(cage[: len(cage) // 2, 1]) >= 0 else -1.0
    views = [(-1, 0.8 * side, 0.35), (1, 0.8 * side, 0.35)]
    normal = np.zeros_like(cage)
    f = np.cross(cage[quads[:, 2]] - cage[quads[:, 0]], cage[quads[:, 3]] - cage[quads[:, 1]])
    for k in range(4):
        np.add.at(normal, quads[:, k], f)
    rows = [[], [], []]
    for eye in views:
        z = axes(eye)[2]
        plain, _ = draw(skin, tri, eye, fit, False)
        rows[2].append(plain)
        marked = plain // 2 + 25
        _, uv = draw(cage, quads, eye, fit, True)
        for name, pairs in groups.items():
            name = lines.name(name)
            if name in center:
                continue
            for a, b in pairs:
                if min(normal[a] @ z, normal[b] @ z) > -1e-6:
                    p, q = (tuple(int(v * 16) for v in uv[k]) for k in (a, b))
                    cv.line(marked, p, q, COLORS.get(lines.roles.get(name), (220, 220, 220)), 2, cv.LINE_AA, 4)
        rows[0].append(marked)
        rows[1].append(draw(cage, quads, eye, fit, True)[0])
    for row, text in zip(rows, ("lines that are real edges", f"cage, subdivision off, {len(quads) // 2} quads per half", "subdivision on")):  # fmt: skip
        cv.putText(row[0], text, (12, 26), 0, 0.65, (255, 255, 255), 1, cv.LINE_AA)
    ok, data = cv.imencode(".jpg", np.vstack([np.hstack(r) for r in rows]), [cv.IMWRITE_JPEG_QUALITY, 90])
    if ok:
        target.write_bytes(data.tobytes())
