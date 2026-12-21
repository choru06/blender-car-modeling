"""Joint camera refinement. No observations tagged check, rail or probe enter the solve."""

import numpy as np
from scipy.optimize import least_squares
import lens
from photo_data import base, flip, fold
from quality import intersect, check


def bundle(views, initial, tracks, noise_px, *, camera_error=lens.error, max_iterations=160):
    layout = {}
    vec = []
    lo = []
    hi = []
    for name, v in views.items():
        vals = lens.free(initial[name], v)
        layout[name] = slice(len(vec), len(vec) + len(vals))
        vec.extend(vals)
        a, b = lens.bounds(v)
        lo.extend(a)
        hi.extend(b)
    seed = fold({k: lens.matrix(q, views[k]) for k, q in initial.items()})
    observations = {k: [] for k in views}
    used = []
    for tag, t in tracks.items():
        if t["role"] != "tie":
            continue
        obs = t["observations"]
        check(len(set(map(base, obs))) >= 2, tag + ": ties require distinct cameras")
        xyz, stats = intersect(seed, obs, noise_px)
        check(stats["angle_deg"] >= 3.0, tag + ": baseline too small to use a tie")
        for vid, xy in obs.items():
            observations[base(vid)].append((len(vec), flip(vid), xy))
        vec.extend(xyz)
        lo.extend([-np.inf] * 3)
        hi.extend([np.inf] * 3)
        used.append(tag)
    blocks = {}
    for name, rows in observations.items():
        if rows:
            order = np.array([row[0] for row in rows])[:, None] + np.arange(3)
            sign = np.array([[1, row[1], 1] for row in rows])
            xy = np.array([row[2] for row in rows])
            blocks[name] = (order, sign, xy)

    def pose(x, name):
        return lens.full(x[layout[name]], views[name])

    def residual(x):
        parts = []
        for name, v in views.items():
            q = pose(x, name)
            parts.append(camera_error(q, v))
            if name in blocks:
                index, sign, uv = blocks[name]
                pred = lens.pixel(lens.matrix(q, v), x[index] * sign)
                parts.append((pred - uv).ravel())
        return np.concatenate(parts)

    # Exploit independent camera blocks and sparse three-coordinate ties.
    from scipy.sparse import lil_matrix

    pattern = lil_matrix((len(residual(np.array(vec))), len(vec)), dtype="int8")
    offset = 0
    for name, v in views.items():
        n = len(camera_error(initial[name], v))
        end = offset + n + 2 * len(observations[name])
        pattern[offset:end, layout[name]] = 1
        for i, (start, _, _) in enumerate(observations[name]):
            idx = offset + n + 2 * i
            pattern[idx : idx + 2, start : start + 3] = 1
        offset = end
    kwargs = {}
    if len(vec) > 90:
        kwargs["jac_sparsity"] = pattern.tocsr()
    sol = least_squares(
        residual,
        np.array(vec),
        bounds=(lo, hi),
        x_scale="jac",
        loss="soft_l1",
        f_scale=2.0 * noise_px,
        max_nfev=max_iterations,
        **kwargs,
    )
    jac = sol.jac.toarray() if hasattr(sol.jac, "toarray") else sol.jac
    _, s, vt = np.linalg.svd(jac, full_matrices=False)
    check(
        jac.shape[0] >= jac.shape[1] and s[-1] > s[0] * 1e-10,
        "Underdetermined camera system. Add baseline or lock calibrated focal lengths.",
    )
    # Linearized one-sigma sensitivity to the declared pixel error floor.
    scale = max(noise_px, float(np.median(abs(sol.fun)) / 0.67449))
    std = np.linalg.norm(vt.T / s, axis=1) * scale
    poses = {key: pose(sol.x, key) for key in views}
    spread = {}
    for key, v in views.items():
        sl = layout[key]
        spread[key] = dict(
            focal_fraction=float(std[sl][-1]) if "fixed_f" not in v else 0.0,
            rotation_parameter_sigma=float(np.linalg.norm(std[sl][:3])),
            translation_sigma_mm=float(1000 * np.linalg.norm(std[sl][3:6])),
        )
    return poses, dict(
        converged=sol.success,
        iterations=sol.nfev,
        tied_ids=used,
        uncertainty=spread,
        pixel_noise_floor=scale,
        condition=float(s[0] / s[-1]),
    )
