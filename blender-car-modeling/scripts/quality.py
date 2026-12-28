"""Shared diagnostics. No host-only modules so the same contract works in Blender."""

from pathlib import Path
import hashlib
import json
import math
import re

import numpy as np


def check(ok, message):
    if not ok:
        raise ValueError(message)


def file_id(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def camera_sources(record, base, key):
    """Read declared identities only. Paths belong to the file that declared them."""
    refs = set()
    stamp = record.get("sha256")
    if stamp:
        check(isinstance(stamp, str), "Invalid photo digest")
        refs.add(("photo", stamp.lower()))
    images = record.get("images")
    for name in (record.get("image"), images.get(key) if isinstance(images, dict) else None):
        if name:
            check(isinstance(name, (str, Path)), "Invalid image path")
            refs.add(("photo", (base / name).resolve()))
    return refs


def camera_paths(pose, base):
    """Keep relative image paths tied to the originating file when forwarding an inline pose."""
    if not isinstance(pose, dict):
        return pose
    out = dict(pose)
    if pose.get("image"):
        out["image"] = str((base / pose["image"]).resolve())
    if isinstance(pose.get("images"), dict):
        out["images"] = {k: str((base / v).resolve()) for k, v in pose["images"].items() if v}
    return out


def reserved_sources(rig, base):
    """Reserve check images even when an external camera file is only partially selected."""
    refs = set()
    raw = rig.get("cameras", rig)
    if "matrix_world" in rig or not isinstance(raw, dict):
        return refs
    for name, item in raw.items():
        if not isinstance(item, dict) or item.get("use") not in ("held", "check"):
            continue
        refs |= camera_sources(item, base, name)
        if "cameras" in rig:
            refs |= camera_sources(rig, base, name)
        if "matrix_world" in item:
            refs.add(("pose", tuple(array(item["matrix_world"], (4, 4), "matrix_world")[:3, 3].round(6))))
    return refs


def camera_record(obj, view, key):
    """Read a single pose or select a named camera from an aim request."""
    check(isinstance(obj, dict), f"{key}: expected a camera or an aim request")
    if "matrix_world" in obj:
        check("id" not in view, f"{key}: a single camera file has no named cameras. Omit id")
        return obj
    name = view.get("id", key)
    poses = obj.get("cameras", obj)
    check(isinstance(name, str) and isinstance(poses, dict) and isinstance(poses.get(name), dict),
          f"{key}: no camera named {name}")
    return poses[name]


def read(path):
    def pairs(items):
        out = {}
        for k, v in items:
            check(k not in out, f"Duplicate key: {k!r}")
            out[k] = v
        return out

    def reject(x):
        raise ValueError(f"Nonfinite JSON value: {x}")

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig"),
        object_pairs_hook=pairs,
        parse_constant=reject,
    )


def write(path, result):
    def convert(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, Path):
            return str(v)
        raise TypeError(type(v).__name__)

    text = json.dumps(result, default=convert, ensure_ascii=False, indent=2, allow_nan=False)
    with Path(path).open("x", encoding="utf-8") as target:
        target.write(text + "\n")


def array(x, shape, what):
    try:
        a = np.asarray(x, dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{what}: expected finite numeric array {shape}") from exc
    check(
        a.ndim == len(shape)
        and all(k is None or k == s for k, s in zip(shape, a.shape))
        and np.isfinite(a).all(),
        f"{what}: expected finite array {shape}, got {a.shape}",
    )
    return a


def valid_name(x):
    check(
        isinstance(x, str)
        and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,47}", x)
        and not x.endswith("."),
        f"Use short unique alphanumeric IDs, got {x!r}",
    )
    return x


def angle(a, b):
    m = np.linalg.norm(a) * np.linalg.norm(b)
    if m < 1e-12:
        return 180.0
    return math.degrees(math.acos(float(np.clip(np.dot(a, b) / m, -1.0, 1.0))))


def rms(v):
    a = np.asarray(v, float)
    check(a.size and np.isfinite(a).all(), "Cannot measure an empty or nonfinite sample")
    return float(np.sqrt(np.mean(a * a)))


def summary(values):
    v = np.asarray(values, float)
    return dict(
        n=len(v),
        rms=rms(v),
        median=float(np.median(v)),
        p95=float(np.percentile(v, 95)),
        maximum=float(np.max(v)),
        worst=int(np.argmax(v)),
    )


def result(issues):
    if any(i["severity"] == "FAIL" for i in issues):
        return "FAIL"
    if issues:
        return "REVIEW"
    return "PASS"


def flag(issues, code, where, fix, severity="FAIL", **evidence):
    check(severity in ("FAIL", "REVIEW"), "Unknown severity")
    issues.append(dict(code=code, where=where, action=fix, severity=severity, **evidence))


def projection(cam):
    w, h = cam["width"], cam["height"]
    f = cam["f_px"]
    u, v = cam.get("principal", [w / 2, h / 2])
    m = array(cam["matrix_world"], (4, 4), "matrix_world")
    check(
        np.allclose(m[3], [0, 0, 0, 1])
        and np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-5)
        and abs(np.linalg.det(m[:3, :3]) - 1) < 1e-5,
        "Camera pose must be right-handed and rigid",
    )
    k = np.array([[f, 0, u], [0, f, v], [0, 0, 1.0]])
    return k @ np.diag([1.0, -1.0, -1.0]) @ np.linalg.inv(m)[:3]


def project(P, xyz):
    p = np.asarray(xyz, float)
    q = p @ P[:, :3].T + P[:, 3]
    check(np.all(q[..., 2] > 1e-7), "Point behind or too close to camera")
    return q[..., :2] / q[..., 2:]


def intersect(views, pixels, noise_px=1.0):
    """Geometric pinhole/affine fit with local depth uncertainty for fixed cameras."""
    check(len(pixels) >= 2, "At least two different observations required")
    planes, rays = [], []
    for name, raw in pixels.items():
        uv = array(raw, (2,), name)
        P = views[name]
        ab = P[:2] - uv[:, None] * P[2]
        planes.extend(ab / np.maximum(np.linalg.norm(ab[:, :3], axis=1, keepdims=True), 1e-14))
        n = np.cross(*ab[:, :3])
        check(np.linalg.norm(n) > 1e-10, f"Invalid projection axes in {name}")
        rays.append(n / np.linalg.norm(n))
    A = np.array(planes)
    parallax = max(math.degrees(math.acos(float(np.clip(abs(u @ v), 0, 1)))) for u in rays for v in rays)
    check(
        np.linalg.matrix_rank(A[:, :3]) == 3 and parallax > 0.01,
        "Unobservable depth: parallel or repeated views",
    )
    xyz = np.linalg.lstsq(A[:, :3], -A[:, 3], rcond=None)[0]

    def linearize(point):
        jac, errors = [], []
        for name, uv in pixels.items():
            P = views[name]
            y = project(P, point)
            depth = P[2, :3] @ point + P[2, 3]
            jac.extend((P[:2, :3] - y[:, None] * P[2, :3]) / depth)
            errors.extend(y - uv)
        return np.array(jac), np.array(errors)

    for _ in range(8):
        jac, err = linearize(xyz)
        delta = np.linalg.lstsq(jac, -err, rcond=None)[0]
        xyz += delta
        if np.linalg.norm(delta) < 1e-9:
            break
    jac, err = linearize(xyz)
    s = np.linalg.svd(jac, compute_uv=False)
    check(s[-1] > 1e-9, "Depth cannot be resolved")
    return xyz, dict(
        angle_deg=parallax,
        sigma_mm=1000.0 * noise_px / s[-1],
        errors_px=dict(zip(pixels, np.linalg.norm(err.reshape(-1, 2), axis=1).tolist())),
    )


def squareness(P, Q):
    """Smallest corner of each square: 1 for a right angle, 0 for a flat one, less than 0 when it is folded"""
    x, y, z = (P[:, c][Q] for c in range(3))
    ex, ey, ez = (np.concatenate([k[:, 1:], k[:, :1]], 1) - k for k in (x, y, z))
    l = np.sqrt(ex * ex + ey * ey + ez * ez) + 1e-9
    ex, ey, ez = ex / l, ey / l, ez / l
    ax, ay, az, bx, by, bz = x[:, 2] - x[:, 0], y[:, 2] - y[:, 0], z[:, 2] - z[:, 0], x[:, 3] - x[:, 1], y[:, 3] - y[:, 1], z[:, 3] - z[:, 1]
    nx, ny, nz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
    k = 1 / (np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12)
    px, py, pz = (np.concatenate([k_[:, 3:], k_[:, :3]], 1) for k_ in (ex, ey, ez))  # the edge before
    s = (py * ez - pz * ey) * (nx * k)[:, None] + (pz * ex - px * ez) * (ny * k)[:, None] + (px * ey - py * ex) * (nz * k)[:, None]
    return s.min(1)
