"""Optional reflection consistency test for a registered, unbroken glossy panel.

The unchanged surround supplies examples of reflected ray direction versus colour.
The test compares the *same* image pixels against a smooth master and +/- trials.
This is a local, distant-light approximation. It cannot establish metric depth.
"""

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from PIL import Image
from quality import check, read, file_id
from car_tools import Shots
from relief_form import frame, envelope
from relief import unknown, SIGNS

LEVELS = (0.0, -0.5, -1.0, 0.5, 1.0)
N = 64
STEP = 2 / N


def _photo(path, cam, xy, mask):
    """Sample registered RGB. A mask must include both the feature and trusted support."""
    with Image.open(path) as im:
        W, H = im.size
        check(
            (W, H) == (cam["width"], cam["height"]) and W * H <= 100_000_000,
            "Use the registered frame at its original size",
        )
        check(im.getexif().get(274, 1) in (0, 1), "Bake EXIF orientation before registration")
        rgb = np.asarray(im.convert("RGB"))
    ok = np.all((xy >= 2) & (xy < [W - 2, H - 2]), axis=1)

    def sample(a):
        return map_coordinates(a, xy[:, ::-1].T - 0.5, order=1, cval=0, output=np.float32)

    if mask is not None:
        with Image.open(mask) as im:
            check(im.size == (W, H) and im.mode == "L", "Match an 8-bit grey mask to the source")
            ok &= sample(np.asarray(im)) > 250
    color = np.stack([sample(c) for c in rgb.transpose(2, 0, 1)], axis=1)
    ok &= (color.max(1) < 253) & (color.max(1) > 4)
    return color, ok


def _vectors(n, eye):
    cosine = np.sum(eye * n, axis=1, keepdims=True)
    ray = 2 * n * cosine - eye
    return np.c_[ray, 0.15 * n, 0.10 * cosine], cosine[:, 0]


def _grid(d, base, sources):
    from relief_check import _depth

    probe = d["probe"]
    check(
        isinstance(probe, dict)
        and {"center", "radii", "trial_mm"} <= set(probe) <= {"center", "radii", "trial_mm", "angle_deg"},
        "Give probe center, radii and trial_mm in drawing coordinates",
    )
    centre, D, axes, side = frame(d["view"], **probe)
    x = np.arange(-N, N + 1) * STEP
    q = np.stack(np.meshgrid(x, x), axis=2).reshape(-1, 2)
    uv = q @ D.T + centre
    z = _depth(base, d, "master", uv, sources)
    xyz = np.c_[uv, z * side][:, np.argsort(axes)]
    weight = envelope(q) * probe["trial_mm"]
    values = []
    for level in LEVELS:
        h = (z + level * weight).reshape(len(x), len(x))
        v, u = np.gradient(h, STEP)
        g = np.stack([u, v], axis=-1) @ np.linalg.inv(D)
        values.append((h, g[:, :, 0], g[:, :, 1]))
    return q, xyz, axes, side, D, values


def _predict(grid, eye, idx):
    # Intersect each candidate with the rays through the original master pixels.
    # This keeps the observed samples and their weights identical for both signs.
    q, xyz, axes, side, D, values = grid
    direction = eye[:, axes] * [1, 1, side]
    ray = direction[idx]
    u0 = q[idx]
    delta = ray[:, :2] @ np.linalg.inv(D).T
    z = xyz[idx, axes[2]] * side
    all_fields = []
    valid = np.ones(len(z), bool)
    for level, data in zip(LEVELS, values):
        t = np.zeros_like(z)
        for _ in range(1 if not level else 6):
            ij = (u0 + delta * t[:, None])[:, ::-1].T / STEP + N
            a, b, c = [map_coordinates(field, ij, order=1, cval=np.nan) for field in data]
            n = np.stack([-b, -c, np.ones_like(z)], axis=1)
            f = np.sum(n * ray, axis=1)
            err = a - z - ray[:, 2] * t
            valid &= np.isfinite(err) & (f > 0.18)
            t += np.where(valid, err / np.maximum(f, 0.18), 0.0)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        feat, cosine = _vectors(n, ray)
        valid &= (abs(err) < 0.03) & (cosine > 0.22) & (n[:, 2] > 0.60)
        all_fields.append(feat)
    return all_fields, valid


def _score(trials, colors, cells, *, local=False):
    errors = np.mean(np.abs(np.stack(trials) - colors[None, :, :]), axis=2)
    means = errors.mean(1)
    inward = 1 + int(np.argmin(means[1:3]))
    outward = 3 + int(np.argmin(means[3:5]))
    best, other = sorted((inward, outward), key=means.__getitem__)
    sign = "recessed" if best == inward else "raised"
    chunks = np.unique(cells)
    diffs = np.array([(errors[other, cells == j] - errors[best, cells == j]).mean() for j in chunks])
    wins = np.mean(diffs > 0)
    better = np.mean([np.mean(errors[best, cells == j]) < np.mean(errors[0, cells == j]) for j in chunks])
    evidence = dict(
        mean_rgb_error=dict(unchanged=means[0], recessed=means[inward], raised=means[outward]),
        scores=means.round(5).tolist(),
        blocks=len(chunks),
        block_fraction=float(wins),
        compared_to_base=float(better),
    )
    if len(chunks) < 10 or wins < 0.56:
        return unknown("insufficient spatial agreement", **evidence)
    # Local interpolation produces smaller absolute errors. Demand spatial
    # improvement over the unchanged master as well as the opposite sign.
    if local and better < 0.56:
        return unknown("no consistent gain over master", **evidence)
    if means[0] - means[best] < (max(0.065, 0.10 * means[0]) if local else max(0.65, 0.08 * means[0])):
        return unknown("unchanged support fits as well", **evidence)
    if means[other] - means[best] < (
        max(0.20, 0.15 * means[other]) if local else max(1.2, 0.12 * means[other])
    ):
        return unknown("similar image errors", **evidence)
    return dict(sign=sign, **evidence)


def _held_blocks(q, rgb, pixels, idx, feature, samples, queries):
    """Withhold whole tiles and predict colours from other tiles and the surround.
    Nothing inside the held tile, including a nearly coincident pixel, votes for itself.
    """
    x, y = np.floor(q.T * 4 + 0.5).astype(int)
    group = (x + 3 * y) % 4
    test = np.zeros(len(q), dtype=bool)
    test[idx] = True
    folds = []
    for j in range(4):
        take = group[idx] == j
        if not take.any():
            continue
        known = (samples | test) & (group != j)
        # A sample can straddle four pixels. No pixel used by a held tile
        # should also be used to predict it from an adjacent tile.
        distance = cKDTree(pixels[idx[take]]).query(pixels[known], p=np.inf, distance_upper_bound=2.0)[0]
        known[known] = distance >= 2
        if known.sum() < 30:
            return unknown("insufficient neighbours")
        folds.append((take, known))
    predictions = []
    supported = np.ones(len(idx), bool)
    for query in queries:
        f = feature.copy()
        f[idx] = query
        pred = np.zeros((len(idx), 3))
        for take, known in folds:
            dist, ids = cKDTree(f[known]).query(query[take], k=12)
            pred[take] = rgb[known][ids].mean(1)
            supported[take] &= dist[:, -1] < 0.14
        predictions.append(pred)
    if supported.mean() < 0.70:
        return unknown("weak tile coverage")
    used = idx[supported]
    if np.ptp(np.percentile(rgb[used].mean(1), [10, 90])) < 4:
        return unknown("little tonal variation")
    cells = x[used] * 100 + y[used]
    result = _score([p[supported] for p in predictions], rgb[used], cells, local=True)
    return dict(result, samples=len(used))


def _view(grid, rig, key, path, mask):
    q, xyz, axes, side, D, values = grid
    camera = rig.cameras[key]
    origin = np.asarray(camera["matrix_world"])[:3, 3] * 1000
    eye = origin - xyz
    eye /= np.maximum(1e-10, np.linalg.norm(eye, axis=1, keepdims=True))
    direction = eye[:, axes] * [1, 1, side]
    g = values[0]
    n = np.stack([-g[1], -g[2], np.ones_like(g[0])], axis=2).reshape(-1, 3)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    feature, cosine = _vectors(n, direction)
    possible = np.isfinite(feature).all(1) & (cosine > 0.22) & (n[:, 2] > 0.6) & (direction[:, 2] > 0.08)
    if not possible.any():
        return unknown("unsupported side or angle")
    pixels = rig.pixel(key, np.where(possible[:, None], xyz, xyz[possible][0]))
    rgb, visible = _photo(path, camera, pixels, mask)
    valid = possible & visible
    radii = np.linalg.norm(q, axis=1)
    train = valid & (radii > 1.10)
    central = radii < 0.88
    idx = np.flatnonzero(valid & central)
    if train.sum() < 400 or len(idx) < central.sum() * 0.55:
        return unknown("need clean support and a visible centre")
    if min(np.ptp(pixels[idx], axis=0)) < 26:
        return unknown("small footprint in this photo")
    # One local appearance model per exposure. Do not transfer colours between views.
    tree = cKDTree(feature[train])
    queries, safe = _predict(grid, eye, idx)
    if safe.sum() < central.sum() * 0.5:
        return unknown("too few stable intersections")
    held = _held_blocks(q, rgb, pixels, idx[safe], feature, train, [v[safe] for v in queries])
    estimates = []
    distances = []
    for query in queries:
        dist, match = tree.query(np.where(safe[:, None], query, 0.0), k=12)
        estimates.append(np.mean(rgb[train][match], axis=1))
        distances.append(dist[:, -1])
    safe &= np.max(distances, axis=0) < 0.14
    coverage = float(safe.sum() / central.sum())
    colors = rgb[idx[safe]]
    contrast = np.ptp(np.percentile(colors.mean(1), [10, 90])) if len(colors) else 0
    tiles = np.floor((q[idx[safe]] + 1) * 4).astype(int) @ [8, 1]
    if coverage < 0.30:
        outside = unknown("poor reflected-direction coverage")
    elif contrast < 8:
        outside = unknown("little tonal variation")
    else:
        outside = _score([v[safe] for v in estimates], colors, tiles)
    # Two diagnostics of a single photo count as at most one vote.
    result = {k: v for k, v in outside.items() if k in ("sign", "reason")}
    if held["sign"] in SIGNS:
        if outside["sign"] in SIGNS and outside["sign"] != held["sign"]:
            result.update(unknown("appearance checks disagree"))
        elif outside["sign"] == "unknown":
            result.pop("reason", None)
            result.update(sign=held["sign"])
    return dict(
        result,
        held_blocks=held,
        surround=outside,
        samples=int(safe.sum()),
        coverage=coverage,
        contrast=float(contrast),
        ray=np.mean(eye[idx], axis=0).tolist(),
    )


def _consensus(items):
    useful = [item for item in items if item["sign"] in SIGNS]
    if len({item["sign"] for item in useful}) > 1:
        return "unknown", "reflections favour opposing trials"
    if len(useful) < 2:
        return "unknown", "need two informative angles"
    r = np.asarray([x["ray"] for x in useful])
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    if np.min(r @ r.T) > np.cos(np.radians(8)):
        return "unknown", "views are too similar"
    return useful[0]["sign"], None


def probe(d, base, sources):
    root = base / d["rig"]
    raw = read(root)
    rig = Shots(raw)
    sources["rig"] = file_id(root)
    images = raw.get("images", {})
    selected = d.get("select", list(images))
    masks = d.get("masks", {})
    check(
        isinstance(selected, list)
        and 1 <= len(selected) <= 12
        and len(set(selected)) == len(selected)
        and all(k in images and k in rig.cameras for k in selected),
        "Choose 1..12 distinct registered frames",
    )
    check(isinstance(masks, dict) and set(masks) <= set(selected), "Use masks for selected photos only")
    grid = _grid(d, base, sources)
    items = []
    sources["photos"] = {}
    sources["masks"] = {}
    for key in selected:
        path = root.parent / images[key]
        identity = file_id(path)
        check(identity not in sources["photos"].values(), "Repeated source image")
        sources["photos"][key] = identity
        mask = base / masks[key] if key in masks else None
        if mask is not None:
            sources["masks"][key] = file_id(mask)
        items.append(dict(view=key, **_view(grid, rig, key, path, mask)))
    return items, _consensus(items)
