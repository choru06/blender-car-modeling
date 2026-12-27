"""Camera-space fields and local checks from a depth prior. Coordinates in image pixels."""

import cv2 as cv
import numpy as np
from quality import check, array
from cue_view import crop_pixels as crop_pixels


def normals(depth, K, mask=None, sigma=1.4, jump=0.05):
    """Differentiate inverse optical depth, assuming a pinhole image with pixel centres i+.5.
    Return normals in right/up/towards-camera coordinates and a valid-stencil mask.
    Depth may be scaled by any positive constant. Affine disparity is NOT valid here.
    """
    z = np.asarray(depth, np.float32)
    check(z.ndim == 2 and min(z.shape) >= 9, "Use a depth grid at least 9 by 9")
    h, w = z.shape
    k = array(K, (3, 3), "intrinsics")
    check(
        k[0, 0] > 0 and k[1, 1] > 0 and np.allclose([k[1, 0], k[0, 1]], 0) and np.allclose(k[2], [0, 0, 1]),
        "Positive focal lengths and zero skew required",
    )
    check(0.25 <= sigma <= 8 and 0.00001 < jump < 1, "Invalid smoothing radius or relative jump")
    valid = np.isfinite(z) & (z > 0)
    if mask is not None:
        check(z.shape == np.shape(mask), "Depth and support dimensions differ")
        valid &= np.asarray(mask, bool)
    u = np.divide(1, z, out=np.zeros_like(z), where=valid)
    # Never bridge missing pixels or strong foreground/background discontinuities.
    lo, hi = cv.erode(u, None), cv.dilate(u, None)
    valid &= (lo > 0) & (hi - lo <= jump * lo)
    distance = cv.distanceTransform(valid.astype(np.uint8), cv.DIST_L2, 3)
    r = max(1, int(np.ceil(2 * sigma)))
    whole = distance > r + 1
    whole[: r + 1] = whole[-r - 1 :] = False
    whole[:, : r + 1] = whole[:, -r - 1 :] = False
    smooth = cv.GaussianBlur(u, (2 * r + 1, 2 * r + 1), sigma)
    a = cv.Sobel(smooth, cv.CV_32F, 1, 0, ksize=3, scale=1 / 8)
    b = cv.Sobel(smooth, cv.CV_32F, 0, 1, ksize=3, scale=1 / 8)
    x = np.arange(w, dtype=np.float32) + 0.5 - k[0, 2]
    y = np.arange(h, dtype=np.float32) + 0.5 - k[1, 2]
    # q=1/z is affine on a plane. Evaluate the tangent plane at the principal point.
    n = np.stack([-k[0, 0] * a, k[1, 1] * b, smooth - a * x - b * y[:, None]], axis=-1)
    mag = np.linalg.norm(n, axis=2)
    whole &= np.isfinite(mag) & (mag > 0)
    n[~whole] = 0
    n[whole] /= mag[whole, None]
    return n.astype(np.float32), whole


def camera_cues(depth, K, valid=None):
    # A second support mask is kept for raw point samples. Normals require more neighbours.
    z = np.asarray(depth, np.float32)
    ok = np.isfinite(z) & (z > 0)
    if valid is not None:
        check(np.shape(valid) == z.shape, "Support dimension mismatch")
        ok &= np.asarray(valid, bool)
    n, good = normals(z, K, ok)
    return dict(relative_z=np.where(ok, z, 0), support=ok, normal=n, normal_ok=good)
