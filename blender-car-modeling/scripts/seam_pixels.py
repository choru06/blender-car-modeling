"""Image-local votes for a pre-existing 3D gap. No silhouette, glare or wheel tracing."""

import numpy as np
import cv2 as cv

from photo_data import base, flip
from quality import check, project


def troughs(luma, step=0.5):
    """Detect a bounded, dark valley between two visible banks within one local exposure."""
    smooth = cv.GaussianBlur(luma.astype("f"), (5, 1), 0.85)
    deriv = np.gradient(smooth, step, axis=1)
    high = luma - smooth
    noise = 1.4826 * np.median(abs(high - np.median(high, axis=1)[:, None]), axis=1)
    dynamic = np.percentile(smooth, 85, axis=1)
    scale = np.maximum.reduce([np.full(len(luma), 4.0), 3.25 * noise, 0.055 * dynamic])
    dx = (np.arange(luma.shape[1]) - luma.shape[1] // 2) * step
    out = []
    for y, v in enumerate(smooth):
        threshold = scale[y]
        valleys = np.flatnonzero((v[1:-1] <= v[:-2]) & (v[1:-1] < v[2:])) + 1
        choices = []
        for m in valleys:
            if m < 4 or m + 4 >= len(v):
                continue
            lo, hi = max(0, m - 11), min(len(v), m + 12)
            a, b = lo + v[lo:m].argmax(), m + 1 + v[m + 1 : hi].argmax()
            prom = min(v[a], v[b]) - v[m]
            if prom < threshold:
                continue
            j = a + deriv[y, a:m].argmin()
            k = m + 1 + deriv[y, m + 1 : b + 1].argmax()
            strength = min(-deriv[y, j], deriv[y, k])
            if strength < 0.32 * threshold or not 1.0 <= dx[k] - dx[j] <= 7.0:
                continue

            def peak(i, s):
                if i == 0 or i + 1 == len(v):
                    return dx[i]
                l, c, r = s * deriv[y, i - 1 : i + 2]
                return dx[i] + step * np.clip(0.5 * (r - l) / max(0.01, 2 * c - l - r), -0.6, 0.6)

            left, right = peak(j, -1), peak(k, 1)
            mid = 0.5 * (left + right)
            if abs(dx[m] - mid) > 1.6:
                continue
            score = min(1.0, float(prom / (3 * threshold)), float(strength / threshold))
            choices.append((float(mid), score, float(right - left)))
        unique = []
        for q in sorted(choices, key=lambda d: -d[1]):
            if all(abs(q[0] - p[0]) > 1.15 for p in unique):
                unique.append(q)
        out.append(unique[:6])
    return out


def tangent_frame(tangent):
    a = np.eye(3)[np.argmin(np.abs(tangent), axis=1)]
    b = np.cross(tangent, a)
    b /= np.linalg.norm(b, axis=1)[:, None]
    return np.stack([b, np.cross(tangent, b)], axis=2)


def observations(x, t, tangent, frames, matrices, viz, images, search):
    rows = [[] for _ in t]
    for name, intervals in viz.items():
        M = matrices[name]
        im = images[base(name)]
        enable = np.zeros(len(x), bool)
        arr = np.asarray(intervals, float).reshape(-1, 2)
        check(
            len(arr) and np.all((arr >= 0) & (arr <= 1)) and np.all(arr[:, 0] < arr[:, 1]),
            "Set valid visible intervals for " + name,
        )
        for a, b in arr:
            enable |= (t >= a) & (t <= b)
        uv = project(M, x)
        z = x @ M[2, :3] + M[2, 3]
        J = (M[:2, :3] - uv[:, :, None] * M[2, :3]) / z[:, None, None]
        d = (J @ tangent[:, :, None])[:, :, 0]
        norm = np.linalg.norm(d, axis=1)
        d /= np.maximum(1e-9, norm[:, None])
        normal = d[:, ::-1] * [-1, 1]
        K = ((normal[:, None, :] @ J)[:, 0, :]) * 0.001
        A = (K[:, None, :] @ frames)[:, 0, :]
        Z = (M[2, :3] @ frames) * 0.001 / z[:, None]
        scale = np.linalg.norm(A, axis=1)
        # Reject tangents pointing toward the camera and samples outside the image.
        enable &= (norm * 0.001 > 0.08 * scale) & (scale > 0.025)
        width = np.clip(np.ceil(2 * (search * scale + 5)), 12, 112).astype(int)
        maxx = width.max()
        r = np.arange(-maxx, maxx + 1) * 0.5
        sample = uv[:, None, :] - 0.5 + normal[:, None, :] * r[None, :, None]
        inside = (sample >= 3) & (sample < np.array([im.shape[1], im.shape[0]]) - 3)
        enable &= np.all(inside.all(axis=2) | (abs(r) > width[:, None] * 0.5), axis=1)
        if not enable.any():
            continue
        luma = np.zeros((len(x), len(r)), np.float32)
        for along, weight in ((-1.3, 0.25), (0, 0.5), (1.3, 0.25)):
            points = (sample + d[:, None, :] * along).astype("f")
            luma += cv.remap(im, points, None, cv.INTER_LINEAR) * weight
        choices = troughs(luma)
        # Bright-only profiles are kept for diagnosis. They never enter the location solver.
        bright = troughs(255.0 - luma)
        for i in np.flatnonzero(enable):
            peaks = [p for p in choices[i] if abs(p[0]) <= min(50.0, search * scale[i] + 0.8)]
            high = [p for p in bright[i] if abs(p[0]) <= min(50.0, search * scale[i] + 0.8)]
            rows[i].append(
                dict(oid=name, key=base(name), side=flip(name), a=A[i], z=Z[i], peaks=peaks, high=high)
            )
    return rows
