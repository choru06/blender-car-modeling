"""The finished skin from a hand's breadth away, in seconds and without Blender. Gaps, lips, bevels, everything as it will be handed over.

Nothing is smoothed for the picture: every pixel has the way the metal leans there, in a studio with one hard horizon. Good metal carries that horizon as one
calm line. Where it breaks, wriggles or frays, the metal is bad."""

import cv2
import numpy as np

COLOURS = {"paint": (168, 146, 128), "gloss black": (34, 31, 29), "plastic": (70, 67, 64), "glass": (62, 54, 47), "privacy": (44, 40, 37), "chrome": (205, 205, 205), "satin": (128, 125, 122),
           "silver": (150, 148, 146), "lamp": (190, 186, 180), "red": (44, 34, 150), "reflector": (44, 34, 175), "mesh": (34, 34, 34), "seal": (12, 12, 12)}  # fmt: skip


def load(file):
    with np.load(file, allow_pickle=False) as z:
        return dict(points=z["points"].astype(float), tri=z["tri"].astype(int), mat=z["mat"], normal=z["normal"].astype(np.float32), names=[str(n) for n in z["names"]])


def studio(R):
    """What a mirror shows that looks that way: dark floor, sharp horizon, bright wall, softer ceiling"""
    return np.interp(R[..., 2], [-1, -0.5, -0.03, 0.03, 0.3, 0.65, 1], [0.12, 0.2, 0.3, 1.0, 0.85, 0.55, 0.7])


def cover(X, T, normal, W, H, deep=np.inf):
    """Which triangle is seen in every pixel, how near it is there and how it leans. X: x, y (down) and nearness of the points. Every triangle is cut into rows of pixels,
    all rows are written far ones first, and only what is seen in the end is worked out finely"""
    A, B, C = (X[T[:, i]] for i in range(3))
    area = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (B[:, 1] - A[:, 1]) * (C[:, 0] - A[:, 0])
    lo, hi = np.minimum(np.minimum(A, B), C), np.maximum(np.maximum(A, B), C)
    i = np.flatnonzero((hi[:, 0] > 0) & (lo[:, 0] < W) & (hi[:, 1] > 0) & (lo[:, 1] < H) & (hi[:, 2] > -deep) & (area < -1e-9))  # y runs down, so what faces us has a negative area
    ids, depth, lean = np.full(W * H, -1, np.int64), np.full(W * H, -np.inf), np.zeros((W * H, 3), np.float32)
    i = i[np.argsort(A[i, 2] + B[i, 2] + C[i, 2], kind="stable")]
    y0, y1 = np.maximum(np.ceil(lo[i, 1] - 1e-6), 0).astype(int), np.minimum(np.floor(hi[i, 1] + 1e-6), H - 1).astype(int)
    i, y0, many = i[y1 >= y0], y0[y1 >= y0], (y1 - y0 + 1)[y1 >= y0]
    if len(i):
        k = np.repeat(np.arange(len(i)), many)
        y = np.arange(len(k)) - np.repeat(np.cumsum(many) - many, many) + y0[k]
        left, right = np.zeros(len(k)), np.full(len(k), W - 1.0)
        for P, Q in ((A, B), (B, C), (C, A)):  # inside is where all three edges have the pixel on their right side
            p, q = P[i], Q[i]
            dy, dx = (q[:, 1] - p[:, 1])[k], (q[:, 0] - p[:, 0])[k]
            tall = np.abs(dy) > 1e-9
            x = p[k, 0] + (y - p[k, 1]) * dx / np.where(tall, dy, 1.0)
            left = np.where(tall & (dy > 0), np.maximum(left, x - 1e-6), left)
            right = np.where(tall & (dy < 0), np.minimum(right, x + 1e-6), right)
        left, right = np.ceil(left), np.floor(right)
        ok = right >= left
        k, y, left, wide = k[ok], y[ok], left[ok].astype(int), (right - left)[ok].astype(int) + 1
        r = np.repeat(np.arange(len(k)), wide)
        x = np.arange(len(r)) - np.repeat(np.cumsum(wide) - wide, wide) + left[r]
        at, t = y[r] * W + x, i[k][r]
        # how near a triangle is changes evenly over the picture
        a, b, c, s = A[i], B[i], C[i], area[i]
        zx = ((b[:, 2] - a[:, 2]) * (c[:, 1] - a[:, 1]) - (c[:, 2] - a[:, 2]) * (b[:, 1] - a[:, 1])) / s
        zy = ((c[:, 2] - a[:, 2]) * (b[:, 0] - a[:, 0]) - (b[:, 2] - a[:, 2]) * (c[:, 0] - a[:, 0])) / s
        z = (a[:, 2][k] + (left - a[:, 0][k]) * zx[k] + (y - a[:, 1][k]) * zy[k])[r] + (x - left[r]) * zx[k][r]
        while len(at):
            ids[at], depth[at] = t, z  # of two in one pixel the later stays, and the nearer triangles come later. Where two cross that may be wrong, and is mended here
            wrong = z > depth[at]
            at, t, z = at[wrong], t[wrong], z[wrong]
        seen = np.flatnonzero(ids >= 0)
        t = ids[seen]
        a, b, c, px, py = A[t], B[t], C[t], seen % W, seen // W
        wb = ((px - a[:, 0]) * (c[:, 1] - a[:, 1]) - (py - a[:, 1]) * (c[:, 0] - a[:, 0])) / area[t]
        wc = ((b[:, 0] - a[:, 0]) * (py - a[:, 1]) - (b[:, 1] - a[:, 1]) * (px - a[:, 0])) / area[t]
        n = normal[t]
        n = (1 - wb - wc)[:, None] * n[:, 0] + wb[:, None] * n[:, 1] + wc[:, None] * n[:, 2]
        lean[seen] = n / (np.linalg.norm(n, axis=1)[:, None] + 1e-9)
    return ids, depth, lean


def raster(m, at, eye, half, size, up=(0, 0, 1), scale=2, deep=1500.0, seen=None):
    """-> for every pixel: triangle (-1 where there is none), the way the metal leans, how near. seen: where a camera shows every point, pixels and nearness, instead of a look from far away"""
    at, f = np.asarray(at, float), np.asarray(eye, float)
    f = f / np.linalg.norm(f)
    r = np.cross(up, f)
    r /= np.linalg.norm(r) + 1e-12
    u = np.cross(f, r)
    W, H = size[0] * scale, size[1] * scale
    k = W / 2 / half
    Q = m["points"] - at
    X = np.stack([Q @ r * k + W / 2, H / 2 - Q @ u * k, Q @ f], 1) if seen is None else np.asarray(seen, float) * [scale, scale, 1]
    deep = deep if seen is None else np.inf
    T = m["tri"]
    ids, depth, lean = cover(X, T, m["normal"], W, H, deep)
    return ids.reshape(H, W), lean.reshape(H, W, 3), depth.reshape(H, W), dict(right=r, up=u, eye=f, k=k)


def draw(m, at, eye, half, size=(900, 640), mode="studio", up=(0, 0, 1), scale=2, edges=None):
    """One picture. half: millimetres from its middle to its side. mode: studio, or stripes. edges: pairs of points to draw on top"""
    ids, n, z, view = raster(m, at, eye, half, size, up, scale)
    R = 2 * (n @ view["eye"])[..., None] * n - view["eye"]
    base = np.array([next((c for k, c in COLOURS.items() if str(q).lower().startswith(k)), (140, 130, 122)) for q in m["names"]], float)[m["mat"]][np.maximum(ids, 0)]
    if mode == "stripes":
        s = 0.5 + 0.5 * np.clip(np.sin(R[..., 2] * 24 + R[..., 0] * 3) * 6, -1, 1)
        im = np.repeat((35 + 205 * s)[..., None], 3, 2)
    else:
        light = np.clip(n @ np.array([0.15, 0.45, 0.88]), 0, 1)
        fresnel = 0.42 + 0.58 * (1 - np.abs(n @ view["eye"])) ** 3
        im = base * (0.35 + 0.4 * light)[..., None] + (studio(R) * fresnel * 150)[..., None]
    im[ids < 0] = 22
    im = cv2.resize(np.clip(im, 0, 255).astype(np.uint8), tuple(size), interpolation=cv2.INTER_AREA)
    if edges is not None and len(edges):
        Q = np.asarray(edges, float).reshape(-1, 3) - np.asarray(at, float)
        k = view["k"] / scale
        p = np.stack([Q @ view["right"] * k + size[0] / 2, size[1] / 2 - Q @ view["up"] * k], 1).reshape(-1, 2, 2)
        cv2.polylines(im, list(np.round(p * 16).astype(np.int32)), False, (40, 200, 255), 1, cv2.LINE_AA, 4)
    return im
