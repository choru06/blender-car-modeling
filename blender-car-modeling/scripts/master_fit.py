"""Keep a new shut line from changing the continuous exterior underneath it."""

from fnmatch import fnmatchcase
import numpy as np
from scipy.sparse import csr_matrix, identity
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

import fairing
from infer import Master
from quality import check, file_id
from weave import squareness


def p95(x):
    return float(np.percentile(np.abs(x), 95))


def track_cuts(master, curves, cuts, cap, ties=()):
    """Recheck the named cut after fairing. Preserve the two endpoints and
    interior junctions. Group movement stays bounded like the control solve."""
    axis = master.axes[2]
    rows = {}
    for name in cuts:
        x = curves[name]
        if len(x) < 3:
            continue
        wanted = master.project(x[:, master.axes[:2]], partial=True)[:, axis]
        diff = wanted - x[:, axis]
        ok = np.ones(len(x), bool)
        ok[[0, -1]] = False
        if ties:
            length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
            for child, end, parent, share in ties:
                if parent == name:
                    i = int(np.searchsorted(length, length[-1] * share))
                    ok[max(0, i - 1):i + 1] = False
                    if child in curves:
                        j = int(np.argmin(np.linalg.norm(x - curves[child][end], axis=1)))
                        ok[max(0, j - 1):j + 2] = False
        missing = int((ok & ~np.isfinite(diff)).sum())
        peak = float(np.max(np.abs(diff[ok & np.isfinite(diff)]), initial=0.))
        take = bool(ok.any() and not missing and peak <= cap)
        if take:
            x[ok, axis] = wanted[ok]
        rows[name] = dict(applied=take, eligible=int(ok.sum()), missed=missing, drift_mm=round(peak, 5))
    return rows


def retain(config, base, m, reference, curves=None, ties=()):
    """Bounded inverse Catmull-Clark fit. A separate set of samples must improve.

    Only the view depth of controls inside the nominated panels can change.
    Lock every other panel, measured guide, crease, pin and centre point.
    """
    rule = config["retain"]
    check(
        isinstance(rule, dict) and not set(rule) - {"panels", "cap_mm", "view", "material"},
        "retain needs panels, cap_mm, view and optionally material",
    )
    pats = rule.get("panels")
    cap = float(rule["cap_mm"])
    check(
        isinstance(pats, list) and pats and 0 < cap <= 30,
        "retain needs panel patterns and a movement cap in (0, 30] mm",
    )
    view, material = rule["view"], rule.get("material", "paint")
    check(view in ("front", "rear", "right", "top"), "Use right for a mirrored flank or front, rear, top")
    check(
        all(item["view"] == view and item["material"] == material for item in reference["cuts"].values()),
        "Retain one view and one material per solve",
    )
    path = base / config["master"] / "skin.npz"
    check(file_id(path) == reference["uncut_sha256"], "The uncut master changed during the solve")
    with np.load(path) as skin:
        master = Master(skin, view, material)
    V, Q = m["control"], np.asarray(m["quads"], int)
    names = [str(o).split("~")[0].split(".")[0] for o in m["owner"]]
    for pattern in pats:
        check(any(fnmatchcase(o, pattern) for o in names), f"retain: no panel matches {pattern}")
    selected = np.array([any(fnmatchcase(o, k) for k in pats) for o in names])
    n = len(V)
    free = np.zeros(n, bool)
    free[Q[selected]] = True
    free[Q[~selected]] = False
    free[np.asarray(m["sharp"], int).ravel()] = False
    free[np.asarray(list(m["pins"]), int)] = False
    free[np.abs(V[:, 1]) < 0.5] = False
    for edge, labels in m["on_line"].items():
        if any(k not in config["cuts"] and not k.startswith(("F_", "C_")) for k in labels):
            free[list(edge)] = False
    # Pair the two sides explicitly. An ambiguous pairing stays fixed.
    distance, mate = cKDTree(V).query(V * [1, -1, 1])
    free &= (distance < 0.001) & (mate[mate] == np.arange(n)) & free[mate]
    indices = np.flatnonzero(free)
    check(len(indices) > 0, "No free mirrored controls in the retained panels")
    axis = master.axes[2]
    signed = np.sign(V[indices, 1]) if axis == 1 else np.ones(len(indices))
    _, ids = np.unique(np.minimum(indices, mate[indices]), return_inverse=True)
    pairs = csr_matrix((signed, (indices, ids)), shape=(n, int(ids.max()) + 1))
    sharp = {tuple(sorted(map(int, e))): float(w) ** 2 * 10 for e, w in zip(m["sharp"], m["strength"])}
    sharp.update({(v,): w for v, w in m["pins"].items()})
    S, faces, active = identity(n, format="csr"), Q, selected
    for _ in range(2):
        step, faces, sharp, *_ = fairing.subdivide(faces, S.shape[0], sharp)
        S = step @ S
        active = np.repeat(active, 4)
    X = S @ V
    pick = np.unique(faces[active])
    pick = pick[X[pick, 1] > 0.5]
    target = master.project(X[pick][:, master.axes[:2]], partial=True)[:, axis]
    good = np.isfinite(target)
    residual = target[good] - X[pick[good], axis]
    check(good.mean() >= 0.85, "Master does not cover these panels. Split at the occlusion.")
    # Catmull-Clark emits old points, edge points, then face centres.
    # Exclude every second-level face centre from the fit.
    valid = pick[good] >= S.shape[0] - len(faces) // 4
    check(valid.sum() >= 4 and (~valid).sum() >= 4, "Too few separate master samples")
    A = (S[pick[good]] @ pairs).tocsr()
    train = A[~valid]
    H = train.T @ train + 0.004 * identity(pairs.shape[1])
    dx = spsolve(H.tocsc(), train.T @ residual[~valid])
    delta = pairs @ dx
    delta *= min(1.0, cap / max(float(np.abs(delta).max()), 1e-12))
    before = p95(residual[valid])
    before_square = squareness(V, Q)
    note = dict(
        fit_samples=int((~valid).sum()),
        withheld_samples=int(valid.sum()),
        missed=int((~good).sum()),
        before_p95_mm=round(before, 5),
        after_p95_mm=round(before, 5),
        applied=False,
        max_move_mm=0,
        cap_mm=cap,
        axis="XYZ"[axis],
        panels=pats,
    )
    for fraction in (1.0, 0.5, 0.25, 0.125):
        trial = V.copy()
        trial[:, axis] += fraction * delta
        miss = residual - fraction * (S[pick[good]] @ delta)
        sq = squareness(trial, Q)
        if (
            (sq < np.minimum(before_square, 0.30) - 1e-7).any()
            or p95(miss[valid]) >= before - 1e-6
            or np.abs(miss[valid]).max() > np.abs(residual[valid]).max() + 1e-6
        ):
            continue
        m["control"] = trial
        m["points"] = m["target"] = S[:n] @ trial
        if curves is not None:
            note["final_rails"] = track_cuts(master, curves, config["cuts"], cap, ties)
        note.update(
            applied=True,
            max_move_mm=round(float(np.abs(fraction * delta).max()), 5),
            after_p95_mm=round(p95(miss[valid]), 5),
        )
        break
    return note
