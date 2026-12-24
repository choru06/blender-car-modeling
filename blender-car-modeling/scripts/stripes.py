"""The metal before anything is cut into it, in striped light. A stripe that breaks, pinches or wriggles is a fault of the sheet, and no gap, part or
material laid over it later will hide that."""

from collections import defaultdict

import cv2
import numpy as np

import fairing
import judge
import shell_net as net
from cage_view import axes

EYES = {"front": (-1, 0.75, 0.3), "side": (0.001, 1, 0.06), "rear": (1, 0.75, 0.3), "above": (-0.45, 0.5, 1)}


def metal(m, levels=3):
    """The uncut skin with one normal per side of every fold, and how much it waves"""
    X, q, face, fold, _ = judge.fine(m, levels)
    w, ok = judge.waves(X, q, fold)
    Q, owner, _ = fairing.cut_open(q, len(X), fold)
    return X, q, face, w * ok, X[owner], Q, net.normals(X[owner], Q), owner


def draw(Y, Q, N, value, eye, size, bands=13.0):
    """Left the stripes, right where it waves"""
    r, u, z = axes(eye)
    Y, N = np.vstack([Y, Y * [1, -1, 1]]), np.vstack([N, N * [1, -1, 1]])
    Q = np.vstack([Q, Q[:, ::-1] + len(Y) // 2])
    value = np.r_[value, value]
    seen = N[Q].mean(1) @ z > 0.02
    uv = np.stack([Y @ r, -(Y @ u)], 1)
    lo, hi = uv.min(0), uv.max(0)
    f = min((size[0] - 30) / (hi[0] - lo[0]), (size[1] - 30) / (hi[1] - lo[1]))
    p = np.round(((uv - (lo + hi) / 2) * f + np.array(size) / 2) * 16).astype(np.int32)
    # long level lamps all around: what a point shows depends on where its mirrored look goes
    look = -z + 2 * (N @ z)[:, None] * N
    tall = np.degrees(np.arcsin(np.clip(look[:, 2], -1, 1)))
    grey = 40 + 200 * (0.5 + 0.5 * np.tanh(3.0 * np.sin(np.radians(tall * bands))))
    heat = np.clip(value / 0.8, 0, 1)
    a, b = np.full((size[1], size[0], 3), 28, np.uint8), np.full((size[1], size[0], 3), 28, np.uint8)
    deep = (Y @ z)[Q].mean(1)
    shade = 60 + 150 * np.clip(N @ (r * -0.35 + u * 0.75 + z * 0.55), 0, 1)
    for i in np.flatnonzero(seen)[np.argsort(deep[seen])]:
        g = float(grey[Q[i]].mean())
        cv2.fillConvexPoly(a, p[Q[i]], (g, g, g), cv2.LINE_8, 4)
        s, h = float(shade[Q[i]].mean()), float(heat[Q[i]].max())
        cv2.fillConvexPoly(b, p[Q[i]], (s * (1 - h), s * (1 - 0.75 * h), s * (1 - h) + 235 * h), cv2.LINE_8, 4)
    return np.hstack([a, b])


def look(m, look_of, file=None, size=(900, 520), least=0.35):
    """Numbers per panel, and the picture. look_of: panel name -> material"""
    X, q, face, w, Y, Q, N, owner = metal(m)
    owner_of = np.array([str(o).split("~")[0].split(".")[0] for o in m["owner"]], object)[face]
    shiny = np.array([look_of(p) in judge.SHOWN for p in owner_of])
    area = judge.areas(X, q)[1]
    by = defaultdict(list)
    half = X[q, 1].mean(1) > 0
    each = w[q].mean(1)
    for p in sorted(set(owner_of[shiny])):
        k = (owner_of == p) & half
        if k.any():
            hot = float(np.percentile(each[k], 97))
            at = X[q[k][each[k].argmax()]].mean(0)
            by[p] = dict(panel=p, waves_deg=round(float(np.average(each[k], weights=area[k])), 3), hot_deg=round(hot, 2), at_mm=at.round().astype(int).tolist())
    rows = sorted(by.values(), key=lambda r: -r["hot_deg"])
    k = shiny & half
    if file is not None:
        value = np.zeros(len(X))
        np.maximum.at(value, q[shiny].ravel(), np.repeat(each[shiny], 4))
        keep = (Y[Q, 1].mean(1) > 0)
        big = np.vstack([draw(Y, Q[keep], N, value[owner], e, size) for e in EYES.values()])
        cv2.imencode(".jpg", big, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(file))
    return dict(waves_deg=round(float(np.average(each[k], weights=area[k])), 3) if k.any() else None, worst=[r for r in rows if r["hot_deg"] > least][:8], panels=len(rows))
