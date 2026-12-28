"""Turn two reviewed observations of the same open physical edge into sparse cage stations."""

import numpy as np

from photo_strokes import _verify
from quality import check


def _control_rows(xyz, u, count, sigma):
    # Estimate the actual piecewise linear spans that the agent will use for a cage.
    x = u * (count - 1)
    j = np.minimum(x.astype(int), count - 2)
    a = np.zeros((len(u), count))
    i = np.arange(len(u))
    a[i, j] = 1 - (x - j)
    a[i, j + 1] = x - j
    v, _, rank, _ = np.linalg.lstsq(a / sigma[:, None], xyz / sigma[:, None], rcond=1.e-6)
    return (v, a @ v) if rank == count else (None, None)


def _witness(uv, trace):
    # Measure from the third stroke to finite projected segments. An infinite
    # fitted line would hide failures at a return or an unsupported endpoint.
    v = np.diff(uv, axis=0)
    d = trace[:, None] - uv[:-1]
    t = (d * v).sum(-1) / np.maximum(np.sum(v*v, axis=1), 1.e-12)
    dist = np.linalg.norm(d - np.clip(t, 0., 1.)[:, :, None] * v, axis=2)
    err = dist.min(axis=1)
    return dict(max_px=float(err.max()), p95_px=float(np.percentile(err, 95)), worst=int(err.argmax()))


def rail(study, first, second, witnesses, count, noise_px, max_sigma_mm):
    observations = first, second, *witnesses
    cams = _verify(study, observations)
    check(not any(cam.kind for cam in cams), "Use perspective working photos for physical rails")
    check(first.kind != "outline" and all(t.kind == first.kind for t in observations),
          "Trace the same physical feature. Never triangulate silhouettes")
    check(type(count) is int and 2 <= count <= 128, "Choose 2..128 editable stations")
    check(all(type(u) in (int, float) and 0 < u < 1.e5 for u in (noise_px, max_sigma_mm)),
          "Use positive source pixel noise and a local uncertainty limit in mm")
    note = dict(views=[first.view, second.view], samples=len(first.points))

    def reject(why, **fields):
        return None, dict(note, status="UNRESOLVED", reason=why, **fields)

    for row in observations:
        if not row.ok.all():
            return reject("Select a supported span. Do not bridge missing samples",
                          view=row.view, runs=row.runs()[:5])
    if len(first.points) < count:
        return reject("Use fewer stations or reduce sample spacing")
    guides = study.guides()
    a, b = first.view, second.view
    rows = guides.follow(a, first.points, b, second.points, noise_px=noise_px)
    for i, (xyz, item) in enumerate(rows):
        if xyz is None:
            return reject(item["warning"], index=i)
        if item["sigma_mm"] > max_sigma_mm:
            return reject("Depth uncertainty exceeds limit", index=i, sigma_mm=item["sigma_mm"])
    sigma = np.array([m["sigma_mm"] for _, m in rows])
    xyz = np.array([p for p, _ in rows])
    uv = np.array([m["match_px"] for _, m in rows])
    # Crossing a single edge twice in opposite directions can still fit the same two projections.
    cumulative = np.r_[0., np.cumsum(np.linalg.norm(np.diff(second.points, axis=0), axis=1))]
    idx = np.array([m["segment"] for _, m in rows])
    along = np.diff(cumulative[idx] + np.linalg.norm(uv - second.points[idx], axis=1))
    if not (np.all(along > 1.e-5) or np.all(along < -1.e-5)):
        return reject("Trace order reverses. Split at the physical corner")
    chord = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
    if np.any(np.diff(chord) < 1.e-5):
        return reject("Repeated 3D samples")
    net, fitted = _control_rows(xyz, chord / chord[-1], count, sigma)
    if net is None:
        return reject("Insufficient coverage of control spans")
    length = np.linalg.norm(np.diff(net, axis=0), axis=1)
    if length.min() <= 2 * sigma.max():
        return reject("Control spacing below twice the depth uncertainty", sigma_mm=float(sigma.max()))
    for key in (row.view for row in observations):
        z = guides.P[key][2]
        if np.min(net @ z[:3] / 1000 + z[3]) <= .001:
            return reject("A control leaves the camera half space")
    peaks = {key: float(np.linalg.norm(guides.pixel(key, fitted) - target, axis=1).max())
             for key, target in ((a, first.points), (b, uv))}
    note.update(sigma_mm=float(sigma.max()), peak_px=peaks, count=count)
    if max(peaks.values()) > 3 * noise_px:
        return reject("The sparse cage misses the observations. Check correspondence or split the span")
    if witnesses:
        note["witnesses"] = {row.view: _witness(guides.pixel(row.view, net), row.points) for row in witnesses}
        if any(item["max_px"] > 3 * noise_px for item in note["witnesses"].values()):
            return reject("A witness disagrees. Check camera registration, occlusion and line identity")
    # Triangulation is always in axle mm. Return points in the Study input frame for grid/add.
    net[:, 0] -= study._shift
    return net, dict(note, status="REVIEW")
