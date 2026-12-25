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


def raster(m, at, eye, half, size, up=(0, 0, 1), scale=2, deep=1500.0):
    """-> for every pixel: triangle (-1 where there is none), the way the metal leans, how near"""
    at, f = np.asarray(at, float), np.asarray(eye, float)
    f = f / np.linalg.norm(f)
    r = np.cross(up, f)
    r /= np.linalg.norm(r) + 1e-12
    u = np.cross(f, r)
    W, H = size[0] * scale, size[1] * scale
    k = W / 2 / half
    Q = m["points"] - at
    X = np.stack([Q @ r * k + W / 2, H / 2 - Q @ u * k, Q @ f], 1)
    T = m["tri"]
    A, B, C = (X[T[:, i]] for i in range(3))
    lo, hi = np.minimum(np.minimum(A, B), C), np.maximum(np.maximum(A, B), C)
    area = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (B[:, 1] - A[:, 1]) * (C[:, 0] - A[:, 0])
    ok = (hi[:, 0] > 0) & (lo[:, 0] < W) & (hi[:, 1] > 0) & (lo[:, 1] < H) & (hi[:, 2] > -deep) & (area < -1e-9)  # y runs down, so what faces us has a negative area
    ids, depth = np.full(W * H, -1, np.int64), np.full(W * H, -np.inf)
    lean = np.zeros((W * H, 3), np.float32)
    i = np.flatnonzero(ok)
    x0, y0 = np.maximum(np.floor(lo[i, 0]), 0).astype(int), np.maximum(np.floor(lo[i, 1]), 0).astype(int)
    x1, y1 = np.minimum(np.ceil(hi[i, 0]), W - 1).astype(int), np.minimum(np.ceil(hi[i, 1]), H - 1).astype(int)
    big = np.maximum(x1 - x0, y1 - y0) + 1
    steps = [4, 8, 16, 32, 64, 128, 256, 512, 4096]
    found = []
    for s0, s in zip([0, *steps[:-1]], steps):
        some = np.flatnonzero((big > s0) & (big <= s))
        for part in np.array_split(some, max(1, int(np.ceil(len(some) * min(s, 700) ** 2 / 6e6)))) if len(some) else ():
            w, h = int((x1 - x0)[part].max()) + 1, int((y1 - y0)[part].max()) + 1
            gx, gy = np.meshgrid(np.arange(w), np.arange(h))
            px, py = x0[part, None, None] + gx, y0[part, None, None] + gy
            t = i[part]
            a, b, c = A[t], B[t], C[t]
            s_ = area[t][:, None, None]
            wb = ((px - a[:, 0, None, None]) * (c[:, 1] - a[:, 1])[:, None, None] - (py - a[:, 1, None, None]) * (c[:, 0] - a[:, 0])[:, None, None]) / s_
            wc = ((b[:, 0] - a[:, 0])[:, None, None] * (py - a[:, 1, None, None]) - (b[:, 1] - a[:, 1])[:, None, None] * (px - a[:, 0, None, None])) / s_
            wa = 1 - wb - wc
            q = np.nonzero((wa >= -1e-6) & (wb >= -1e-6) & (wc >= -1e-6) & (px < W) & (py < H))
            wa, wb, wc = wa[q], wb[q], wc[q]
            j = q[0]
            z = wa * a[j, 2] + wb * b[j, 2] + wc * c[j, 2]
            n = m["normal"][t[j]]
            found.append((py[q] * W + px[q], z, t[j], (wa[:, None] * n[:, 0] + wb[:, None] * n[:, 1] + wc[:, None] * n[:, 2]).astype(np.float32)))
    if found:
        at_, z, t, n = (np.concatenate(x) for x in zip(*found))
        o = np.lexsort((z, at_))
        last = np.r_[at_[o][1:] != at_[o][:-1], True]
        o = o[last]
        ids[at_[o]], depth[at_[o]], lean[at_[o]] = t[o], z[o], n[o]
    lean /= np.linalg.norm(lean, axis=1)[:, None] + 1e-9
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
