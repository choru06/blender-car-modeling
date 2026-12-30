"""Drawings without perspective as rulers: registered designs show a car or a part from six sides, all at one scale.

A drawing is a camera so far away that nothing shrinks. So every tool that takes a photo takes a drawing as well."""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.optimize import least_squares
import law

FAR = 4e6
LOOK = {  # right, up and back towards the eye. The nose points to -X
    "right": ([-1, 0, 0], [0, 0, 1], [0, 1, 0]),
    "left": ([1, 0, 0], [0, 0, 1], [0, -1, 0]),
    "front": ([0, -1, 0], [0, 0, 1], [-1, 0, 0]),
    "rear": ([0, 1, 0], [0, 0, 1], [1, 0, 0]),
    "top": ([0, -1, 0], [1, 0, 0], [0, 0, 1]),
    "above": ([0, 1, 0], [-1, 0, 0], [0, 0, 1]),  # from above as well, with the nose up
    "bottom": ([0, 1, 0], [1, 0, 0], [0, 0, -1]),
}


def camera(size, view, mm, at=(0, 0, 0), px=(0, 0), turn=0.0):
    """One pixel is mm wide. The place `at` of the car (mm) lies on pixel px. size: width, height"""
    R = np.array(LOOK[view], float).T
    if turn:
        c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        R = R @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, (np.asarray(at, float) + R[:, 2] * FAR) / 1000
    return dict(width=int(size[0]), height=int(size[1]), f_px=FAR / mm, principal=[float(px[0]), float(px[1])], matrix_world=M.tolist(), drawing=dict(view=view, mm_per_px=mm))


def signal(g, kind, s=1.0):
    """How much a pixel looks like a gap (thin and dark), a border (another tone) or a fold (the tone turns)"""
    g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), s)
    if kind == "gap":
        xx, yy, xy = cv2.Sobel(g, cv2.CV_32F, 2, 0), cv2.Sobel(g, cv2.CV_32F, 0, 2), cv2.Sobel(g, cv2.CV_32F, 1, 1)
        return np.maximum((xx + yy) / 2 + np.sqrt((xx - yy) ** 2 / 4 + xy**2), 0)
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def snap(g, uv, reach=8.0, kind="border", step=3.0, stiff=3.0, s=1.0, least=0.12):
    """The edge of the drawing that runs along a line, found as one path and not point by point.

    g: grey picture. uv: the line in pixels. Returns the places on the edge and which of them are worth something"""
    n = max(4, int(np.linalg.norm(np.diff(uv, axis=0), axis=1).sum() / step))
    q = law.even(np.c_[uv, np.zeros(len(uv))], n)[:, :2]
    t = np.gradient(gaussian_filter1d(q, 2, axis=0, mode="nearest"), axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9
    w = np.stack([-t[:, 1], t[:, 0]], 1)
    r = np.arange(-reach, reach + 0.01, 0.5)
    at = q[:, None] + r[None, :, None] * w[:, None]
    lo = np.clip(np.floor(at.min((0, 1))).astype(int) - 24, 0, None)  # only the piece of the picture around the line
    hi = np.maximum(np.ceil(at.max((0, 1))).astype(int) + 25, lo + 1)
    piece = g[lo[1] : hi[1], lo[0] : hi[0]]
    E = map_coordinates(signal(piece, kind, s), [at[..., 1] - lo[1], at[..., 0] - lo[0]], order=1, mode="constant") if piece.size else np.zeros(at.shape[:2])
    inside = (q[:, 0] > 2) & (q[:, 1] > 2) & (q[:, 0] < g.shape[1] - 3) & (q[:, 1] < g.shape[0] - 3)
    top = np.percentile(E.max(1), 80) + 1e-6
    C = -np.minimum(E / top, 1.0) + 0.25 * (r / reach) ** 2
    pay = stiff * np.minimum((r[:, None] - r[None]) ** 2, 4.0)
    best, back = C[0], []
    for i in range(1, n):
        a = best[None] + pay
        k = a.argmin(1)
        back.append(k)
        best = a[np.arange(len(r)), k] + C[i]
    k = [int(best.argmin())]
    for b in back[::-1]:
        k.append(int(b[k[-1]]))
    k = np.array(k[::-1])
    j = np.clip(k, 1, len(r) - 2)
    a, b, c = (E[np.arange(n), j + d] for d in (-1, 0, 1))
    sub = np.clip(0.5 * (a - c) / np.minimum(a - 2 * b + c, -1e-6), -1, 1) * 0.5
    good = inside & (E[np.arange(n), k] > least * top) & (k > 0) & (k < len(r) - 1)
    return q + (r[j] + sub)[:, None] * w, good


def relief(g, k=2.0):
    """A shaded drawing in false colours. Grey tells how the metal faces, but the eye does not see two or three steps of it; here every fold is a change of colour.
    Read a line where two colours meet, never where the grey picture seems to show one"""
    g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 0.9)
    c = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    metal = c < 232  # the rest is paper
    lo, hi = np.percentile(c[metal], [2, 98]) if metal.any() else (0, 255)
    out = cv2.applyColorMap(np.clip((c - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    out[c > 238] = 30
    return out


def middle(g, share=0.35):
    """The mirror line of a drawing from the front, the rear or above"""
    h, w = g.shape
    m = int(w * share)
    rows = slice(int(h * 0.05), int(h * 0.95), 3)
    g = g.astype(float)
    return min((np.abs(g[rows, c - m : c][:, ::-1] - g[rows, c + k : c + k + m]).mean(), c + k / 2 - 0.5) for c in range(m + 1, w - m - 2) for k in (0, 1))[1]


def lay_on(g, uv, p0, kinds=("border",), turn=False, reach=14.0, aspect=False):
    """Scale and shift that put lines on a drawing. uv: list of n x 2 (mm to the right, mm down). p0: mm per pixel, px of the zero. Only what is asked for is free"""
    D = [np.minimum(cv2.distanceTransform((cv2.Canny(cv2.GaussianBlur(g, (0, 0), 0.8), lo, 3 * lo) == 0).astype(np.uint8), cv2.DIST_L2, 5), reach) for lo in (15,)]
    P = np.vstack(uv)

    def r(p):
        c, s = np.cos(p[3]), np.sin(p[3])
        q = np.stack([c * P[:, 0] - s * P[:, 1], (s * P[:, 0] + c * P[:, 1]) * p[4]], 1) / p[0] + p[1:3]
        return np.hstack([cv2.remap(d, q[:, 0].astype(np.float32)[None], q[:, 1].astype(np.float32)[None], cv2.INTER_LINEAR, borderValue=reach)[0] for d in D])

    free = [0, 1, 2] + [3] * turn + [4] * aspect
    full = lambda x: np.array([x[free.index(i)] if i in free else (0.0, 0, 0, 0, 1.0)[i] for i in range(5)])
    best = None
    for k in np.linspace(0.97, 1.03, 7):
        for a in np.radians((-0.8, 0, 0.8)) if turn else (0.0,):
            for dx in (-8, 0, 8):
                for dy in (-8, 0, 8):
                    x = np.array([p0[0] * k, p0[1] + dx, p0[2] + dy] + [a] * turn + [1.0] * aspect)
                    z = least_squares(lambda x: r(full(x)), x, x_scale=[0.01, 1, 1] + [0.002] * turn + [0.002] * aspect, loss="soft_l1", f_scale=1.0, diff_step=1e-4, max_nfev=30)
                    if best is None or z.cost < best.cost:
                        best = z
    return full(best.x), r(full(best.x))
