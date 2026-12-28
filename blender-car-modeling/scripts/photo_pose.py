"""Register one pinhole guide from known axle-frame hardpoints. No photo or mesh I/O."""

import cv2 as cv
import numpy as np

from quality import array, check, rms


def _pairs(controls, checks, size):
    check(isinstance(controls, dict) and 6 <= len(controls) <= 256, "Supply 6..256 named controls")
    check(isinstance(checks, dict) and len(checks) <= 256 and controls.keys().isdisjoint(checks),
          "Use separate check IDs")
    pairs = {**controls, **checks}
    check(all(isinstance(k, str) and k.strip() for k in pairs), "Name each hardpoint")
    check(all(isinstance(v, (list, tuple)) and len(v) == 2 for v in pairs.values()),
          "Pair each XYZ in mm with one native UV")
    xyz = array([p for p, _ in pairs.values()], (len(pairs), 3), "XYZ mm")
    uv = array([q for _, q in pairs.values()], (len(pairs), 2), "UV pixels")
    check(abs(xyz).max() <= 1.e6, "Supply vehicle-scale XYZ in mm")
    check((uv >= 0).all() and (uv < size).all(), "Use visible native pixels inside the image")
    for a in (xyz, uv):
        check(len(np.unique(a, axis=0)) == len(a), "Use distinct XYZ and UV across controls and checks")
    return xyz, uv


def _spread(xyz, uv, size):
    # Principal-axis RMS spans catch tilted planes and diagonal image lines too.
    a = np.linalg.svd(xyz - xyz.mean(0), compute_uv=False) / np.sqrt(len(xyz))
    b = np.linalg.svd(uv - uv.mean(0), compute_uv=False) / np.sqrt(len(uv))
    check(a[0] >= 200 and a[2] >= max(30, .03 * a[0]),
          "Planar or clustered controls. Spread hardpoints across depth, width and height in mm")
    check(b[0] >= .08 * max(size) and b[1] >= .025 * min(size),
          "Insufficient image spread. Mark both ends and different heights")


def _fit(xyz, uv, K, limit):
    ok, r, t, ids = cv.solvePnPRansac(xyz, uv, K, None, iterationsCount=256, confidence=.999,
                                      reprojectionError=limit, flags=cv.SOLVEPNP_AP3P)
    check(ok and ids is not None, "No consistent pose. Check the lens, crop and point identities")
    keep = np.zeros(len(xyz), bool)
    keep[ids.ravel()] = True
    for _ in range(5):
        check(keep.sum() >= max(6, .7 * len(xyz)), "Too few consistent controls. Check the lens and clicks")
        r, t = cv.solvePnPRefineLM(xyz[keep], uv[keep], K, None, r, t)
        R = cv.Rodrigues(r)[0]
        q = xyz @ R.T + t.ravel()
        check((q[:, 2] > 1).all(), "Control behind or too close to the camera")
        p = q @ K.T
        errors = np.linalg.norm(p[:, :2] / p[:, 2:] - uv, axis=1)
        active = errors <= limit
        if np.array_equal(keep, active):
            return R, t.ravel(), keep, errors, q[keep]
        keep = active
    raise ValueError("Unstable inliers. Recheck marginal clicks")


def _precision(q, K, noise_px):
    # At camera-space identity, infinitesimal rotations pivot at the eye.
    # Translation columns describe motion of the centre in orthonormal camera axes.
    _, jac = cv.projectPoints(q, np.zeros(3), np.zeros(3), K, None)
    _, s, vt = np.linalg.svd(jac[:, :6], full_matrices=False)
    check(s[-1] > 1.e-12 * s[0], "Degenerate camera pose")
    perturb = vt.T * (noise_px / s)
    angle = float(np.degrees(np.linalg.norm(perturb[:3], 2)))
    centre = float(np.linalg.norm(perturb[3:], 2))
    check(angle <= 1 and centre <= 100, "Weak pose. Use sharper or more widely separated controls")
    return angle, centre


def register(controls, *, size, f_px, principal=None, checks=None, noise_px=1.0):
    """Return (Blender camera dict, diagnostics) or raise ValueError. See references/photo-pose.md.

    Map names to (XYZ mm, UV px) pairs. Supply a fixed square-pixel lens.
    Optional independent check pairs may veto the result and never enter the fit.
    """
    check(isinstance(size, (list, tuple)) and len(size) == 2
          and all(type(n) is int and 2 <= n <= 30000 for n in size), "Use native size [width, height]")
    w, h = size
    check((type(f_px) in (float, int) or isinstance(f_px, (np.floating, np.integer)))
          and 0 < f_px <= 1.e7, "Supply calibrated f_px")
    check(type(noise_px) in (float, int) and 0 < noise_px <= .005 * max(size), "Check noise_px")
    u, v = array([w / 2, h / 2] if principal is None else principal, (2,), "principal")
    K = np.array([[f_px, 0, u], [0, f_px, v], [0, 0, 1.]])
    checks = {} if checks is None else checks
    xyz, uv = _pairs(controls, checks, size)
    n = len(controls)
    _spread(xyz[:n], uv[:n], size)
    limit = 3 * noise_px
    try:
        R, t, keep, errors, q = _fit(xyz[:n], uv[:n], K, limit)
        _spread(xyz[:n][keep], uv[:n][keep], size)
        fit = rms(errors[keep])
        check(fit <= 2 * noise_px, "Large residuals. Check the lens, crop or hardpoints")
        angle, centre = _precision(q, K, noise_px)
    except (cv.error, np.linalg.LinAlgError) as exc:
        raise ValueError("Cannot solve pose. Check the lens and controls") from exc

    held = {}
    for name, point, click in zip(checks, xyz[n:], uv[n:]):
        p = K @ (R @ point + t)
        check(p[2] > 1, f"Check {name} behind or too close to the camera")
        held[name] = float(np.linalg.norm(p[:2] / p[2] - click))
        check(held[name] <= limit, f"Check {name} misses by {held[name]:.2f} px")

    m = np.eye(4)
    m[:3, :3] = R.T * [1, -1, -1]
    m[:3, 3] = -R.T @ t / 1000
    camera = dict(width=w, height=h, principal=[float(u), float(v)], f_px=float(f_px), matrix_world=m.tolist())
    report = dict(inliers=[k for k, ok in zip(controls, keep) if ok],
                  rejected=[k for k, ok in zip(controls, keep) if not ok],
                  rms_px=fit, errors_px=dict(zip(controls, errors.tolist())), checks_px=held,
                  rotation_sigma_deg=angle, centre_sigma_mm=centre)
    return camera, report
