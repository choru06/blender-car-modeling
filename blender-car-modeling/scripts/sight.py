"""What an agent looks at instead of a viewport: the body with its materials and every line, both halves, from fixed sides."""

import cv2 as cv
import numpy as np
from cage_view import axes

VIEWS = {"front left": (-1, 0.75, 0.3), "rear left": (1, 0.75, 0.3), "side": (0.001, 1, 0.02), "front": (-1, 0.001, 0.12), "rear": (1, 0.001, 0.12), "top": (-0.15, 0.001, 1)}
TONE = {"paint": (150, 138, 128), "glass": (62, 56, 52), "gloss black": (44, 42, 40), "plastic": (66, 64, 62), "silver": (190, 190, 190), "satin": (112, 110, 108), "lamp": (175, 165, 150), "red": (60, 50, 165),
        "mesh": (34, 32, 30), "chrome": (225, 225, 225)}  # fmt: skip


def view(P, tri, eye, size, colours=None, box=None):
    r, u, z = axes(eye)
    uv = np.stack([P @ r, -(P @ u)], 1)
    lo, hi = (uv.min(0), uv.max(0)) if box is None else box
    f = min((size[0] - 40) / (hi[0] - lo[0]), (size[1] - 40) / (hi[1] - lo[1]))
    move = np.array(size) / 2 - f * (lo + hi) / 2
    q = np.round((uv * f + move) * 16).astype(np.int32)[tri]
    deep = (P @ z)[tri].mean(1)
    n = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]])
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
    seen = np.flatnonzero(n @ z > 0)
    ids = np.full((size[1], size[0]), -1, np.int32)
    for i in seen[np.argsort(deep[seen])]:
        cv.fillConvexPoly(ids, q[i], int(i), cv.LINE_8, 4)
    beam = r * -0.35 + u * 0.75 + z * 0.55
    k = 0.42 + 0.62 * np.clip(n @ (beam / np.linalg.norm(beam)), 0, 1) ** 1.3
    c = (np.full((len(tri), 3), 150.0) if colours is None else colours) * k[:, None]
    im = np.full((size[1], size[0], 3), 28, np.uint8)
    im[ids >= 0] = np.clip(c[ids[ids >= 0]], 0, 255).astype(np.uint8)
    return im, ids, deep, (r, u, z, f, move)


def lines_on(im, ids, deep, how, rows, slack=14):
    r, u, z, f, move = how
    for X, colour, width, *deeper in rows:
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
        X = np.stack([np.interp(np.linspace(0, s[-1], max(2, int(s[-1] * f / 3))), s, c) for c in X.T], 1)
        p = np.stack([X @ r, -(X @ u)], 1) * f + move
        i = np.clip(p.round().astype(int), 0, np.array(im.shape[1::-1]) - 1)
        t = ids[i[:, 1], i[:, 0]]
        ok = (t < 0) | (X @ z > deep[t] - (deeper[0] if deeper else slack))
        for a in range(len(p) - 1):
            if ok[a] and ok[a + 1]:
                cv.line(im, tuple(int(v * 16) for v in p[a]), tuple(int(v * 16) for v in p[a + 1]), colour, width, cv.LINE_AA, 4)
    return im


def sheet(skin, C, details, file, sides, loose=(), free=(), size=(1100, 620)):
    P, tri = skin["points"], skin["tri"]
    colours = np.array([TONE.get(str(m), TONE["paint"]) for m in skin["names"]], float)[skin["mat"]] if "mat" in skin else None
    mirror, rows = np.array([1, -1, 1]), []
    for n, X in C.items():
        if n.startswith(("F_", "C_")):
            continue
        rows += [(X * m, (30, 150, 255), 1) for m in (1, mirror)]
    for n, X in details.items():
        rows += [(X * m, (235, 215, 60), 1, 140 if n in free else 14) for m in ((1, mirror) if sides.get(n, "paired") == "paired" else (1,))]  # cyan
    out = []
    for name, eye in VIEWS.items():
        got = view(P, tri, eye, size, colours)
        im = lines_on(*got, rows)
        r, u, z, f, move = got[3]
        for x in loose:
            p = np.array(x["xyz_mm"])
            q = np.array([p @ r, -(p @ u)]) * f + move
            i = np.clip(q.round().astype(int), 0, np.array(size) - 1)
            t = got[1][i[1], i[0]]
            if t >= 0 and p @ z < got[2][t] - 25:
                continue
            cv.circle(im, tuple(int(v) for v in q), 9, (60, 60, 255), 2, cv.LINE_AA)
        cv.putText(im, name, (12, 26), 0, 0.7, (255, 255, 255), 1, cv.LINE_AA)
        out.append(im)
    big = np.vstack([np.hstack(out[i : i + 2]) for i in (0, 2, 4)])
    cv.imencode(".jpg", big, [cv.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(file))


def net(light, file, size=(1500, 860), names=("front left", "rear left", "side", "rear")):
    """The smooth metal with nothing but the lines of the cage on it, as Blender shows a subdivided mesh with Optimal Display. All rows between them hide how the net runs. light: light.npz of thrift.py"""
    P, tri, E = light["points"].astype(float), light["tri"], light["main"]
    colours = 0.45 * np.array([TONE.get(str(m), TONE["paint"]) for m in light["names"]], float)[light["mat"]] + 0.55 * 215  # pale, or dark lines drown on dark paint
    out = []
    A = P[tri[:, 0]]
    m = np.cross(P[tri[:, 1]] - A, P[tri[:, 2]] - A)
    for name in names:
        im, ids, deep, (r, u, z, f, move) = view(P, tri, VIEWS[name], (2 * size[0], 2 * size[1]), colours)
        p = np.stack([P @ r, -(P @ u)], 1) * f + move
        ok = np.ones(len(E), bool)
        flat = m @ z
        for t in (0.2, 0.5, 0.8):
            q, at = (x[E[:, 0]] * (1 - t) + x[E[:, 1]] * t for x in (p, P))
            i = np.clip(q.round().astype(int), 0, np.array(im.shape[1::-1]) - 1)
            hit = ids[i[:, 1], i[:, 0]]
            over = ((A[hit] - at) * m[hit]).sum(1) / np.where(np.abs(flat[hit]) < 1e-9, 1e-9, flat[hit])  # how far before the line the metal lies that is seen there
            ok &= (hit < 0) | (over < 6) | (np.abs(over) > 400)
        n = np.zeros_like(P)
        for k in range(3):
            np.add.at(n, tri[:, k], np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]]))
        ok &= ((n[E[:, 0]] + n[E[:, 1]]) @ z) > 0
        over = im.copy()
        cv.polylines(over, list(np.round(np.stack([p[E[ok, 0]], p[E[ok, 1]]], 1) * 16).astype(np.int32)), False, (20, 16, 12), 2, cv.LINE_AA, 4)
        im = cv.resize(cv.addWeighted(over, 0.8, im, 0.2, 0), size, interpolation=cv.INTER_AREA)
        cv.putText(im, name, (12, 30), 0, 0.8, (255, 255, 255), 1, cv.LINE_AA)
        out.append(im)
    big = np.vstack([np.hstack(out[i : i + 2]) for i in range(0, len(out), 2)])
    cv.imencode(".jpg", big, [cv.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(file))
