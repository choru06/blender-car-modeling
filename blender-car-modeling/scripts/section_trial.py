"""A reversible local trial on an authored assembly, using working guides only."""

from itertools import combinations

import numpy as np

from body_sketch import select, vec
from contour_review import jumps
from contour_owner import owners
from quality import check
from shape_bounds import within_body
from shape_warp import weight


def _support(study, point, radii, axes, lock):
    """Apply the same bilateral field to abutting trim and sheet vertices."""
    from scipy.spatial import cKDTree

    model = study._packed()
    points = model["points"]
    protected = select(model, ["role:wheel"])
    for pattern in lock:
        matched = select(model, pattern)
        check(matched.any(), "Lock matched no parts: " + pattern)
        protected |= matched
    # Treat a mirrored pair as one authored patch even for a literal '~' match.
    fixed = {n.removesuffix("~") for n, yes in zip(model["names"], protected) if yes}
    spans = {}
    anchor, free = [], []
    pos = 0
    for name, part in study._parts.items():
        stop = pos + len(part.points)
        if not name.endswith("~"):
            if name in fixed:
                anchor.append(points[pos:stop])
            else:
                spans[name] = slice(pos, stop)
                free.append(name)
        pos = stop
    influence = np.zeros_like(points, dtype=float)
    for k in axes:
        influence[:, k] = weight(points, point, radii, study._dimensions, k, True)
    if anchor:
        locked = np.vstack(anchor).copy()
        locked[:, 1] = abs(locked[:, 1])
        active = np.flatnonzero(influence.any(1))
        if len(active):
            compare = points[active].copy()
            compare[:, 1] = abs(compare[:, 1])
            distance, _ = cKDTree(locked).query(compare, distance_upper_bound=.001)
            influence[active[np.isfinite(distance)]] = 0
    return {name: influence[spans[name]] for name in free if influence[spans[name]].any()}


def _matches(study, row, index, radii):
    """Nearest working mark in the same local region of the same authored patch."""
    rows = study._measured_rows()
    names = list(study._parts)
    ends = np.cumsum([len(p.points) for p in study._parts.values()])

    def part(r, i):
        return names[ends.searchsorted(r["ends"][i, 0], "right")]

    def ray(r, mirror):
        cam = r["cam"]
        origin = cam.axes[2].copy() if cam.kind else cam.centre.copy()
        if mirror:
            origin[1] *= -1
        direction = origin if cam.kind else origin - point
        return direction / max(np.linalg.norm(direction), 1.e-9)

    k = int(row["ok"][:index].sum())
    point = row["xyz"][k]
    source = part(row, k)
    view = row["info"]["view"]
    axis = ray(row, False)
    candidates = {}
    seen = set(row["cam"].sources)
    for r in rows:
        key = r["info"]["view"]
        if key == view or row["info"]["feature"] != r["info"]["feature"]:
            continue
        # Reflection cannot turn a second crop or a pan from one location into a baseline.
        if abs(axis @ ray(r, False)) >= np.cos(np.radians(8)):
            continue
        if seen & r["cam"].sources:
            continue
        # A reflection represents the same control only for an authored mirror.
        distance = (r["xyz"] - point) / radii
        for j, i in enumerate(np.flatnonzero(r["ok"])):
            if not _visible(r, i):
                continue
            other = part(r, j)
            if other.removesuffix("~") != source.removesuffix("~"):
                continue
            if other != source:
                distance[j, 1] = (-r["xyz"][j, 1] - point[1]) / radii[1]
            d = np.linalg.norm(distance[j])
            if d > .5 or (key in candidates and d >= candidates[key][0]):
                continue
            cosine = abs(axis @ ray(r, other != source))
            angle = np.degrees(np.arccos(np.clip(cosine, 0, 1)))
            if angle > 8:
                candidates[key] = (d, int(i), round(float(angle), 2))
        if key in candidates:
            seen.update(r["cam"].sources)
    return source, candidates


def _visible(row, i):
    return row["ok"][i] and 0 <= row["hit"][i, row["j"]] < row["cam"].size[row["j"]]


def _stable(old, new, i, proposed, peak):
    """Follow the same material point, allowing local slide along an incident edge."""
    def support(row):
        k = int(row["ok"][:i].sum())
        t = row["fraction"][k]
        w = np.array([1 - t, t])
        edge = row["ends"][k]
        return set(edge[w > 1.e-8]), w @ proposed[edge]

    if not _visible(new, i):
        return False
    a, p = support(old)
    b, q = support(new)
    distance = np.linalg.norm(p - q)
    return distance <= .001 or (not a.isdisjoint(b) and distance <= max(1., 2 * peak))


def _limits(probe, initial, harm):
    weights, caps, views, frames, budgets = [], [], {}, [], []
    for row in probe._before:
        key = row["info"]["view"], row["info"]["feature"]
        sl = probe.marks[key]
        budget = row["tol"] * 1000 / row["cam"].size[0]
        views.setdefault(key[0], []).append(sl)
        j = row["j"]
        frames.extend((np.array([0, row["cam"].size[j]]) - row["marks"][:, j, None])
                      * (1000 / row["cam"].size[0]))
        budgets.extend([budget] * len(row["ok"]))
        # Keep a reportable regression or a new budget violation out of the line search.
        allowed = abs(initial[sl]) + min(harm, max(1., .25 * budget))
        if budget:
            allowed = np.minimum(allowed, np.maximum(abs(initial[sl]), budget))
        weights.extend([row["weight"] / len(row["ok"])] * len(row["ok"]))
        caps.extend(allowed)
    return np.asarray(weights), np.asarray(caps), views, np.asarray(frames).T, np.asarray(budgets)


def _directions(e, jac, w, ceiling, target, max_mm):
    """Trust-region fit in at most three artist-approved axes. Return only measurable steps."""
    from scipy.optimize import minimize

    active = np.isfinite(e) & (np.linalg.norm(jac, axis=1) > 1.e-6)
    if not active[target]:
        return
    y, J, wt, limits = e[active], jac[active], w[active], ceiling[active]
    # Rank local axes using data alone, before adding a small minimum-motion prior.
    columns = np.flatnonzero(np.linalg.norm(J[wt > 0], axis=0) > 1e-6)
    wt = wt / max(wt.sum(), 1e-9)
    wt[int(active[:target].sum())] += .35
    for count in range(len(columns), 0, -1):
        for ids in combinations(columns, count):
            A = J[:, ids]
            sigma = np.linalg.svd(A[wt > 0], compute_uv=False)
            if len(sigma) < count or sigma[-1] < max(.01, sigma[0] / 25):
                continue
            H = A.T @ (wt[:, None] * A) + np.eye(count) * (.3 / max_mm) ** 2
            b = A.T @ (wt * y)
            # Only constrain marks within reach of a bound.
            live = limits - abs(y) < np.linalg.norm(A, axis=1) * max_mm
            M = np.vstack((A[live], -A[live]))
            rhs = np.r_[limits[live] - y[live], limits[live] + y[live]]
            x = np.linalg.solve(H, -b)
            if np.linalg.norm(x) > max_mm or np.any(M @ x > rhs):
                result = minimize(lambda q: .5 * q @ H @ q + b @ q, np.zeros(count), jac=lambda q: H @ q + b,
                                  method="SLSQP", options={"maxiter": 35, "ftol": 1.e-9},
                                  constraints=[dict(type="ineq", fun=lambda q: rhs - M @ q, jac=lambda q: -M),
                                               dict(type="ineq", fun=lambda q: max_mm**2 - q @ q,
                                                    jac=lambda q: -2 * q)])
                if not result.success:
                    continue
                x = result.x
            if np.linalg.norm(x) > .001:
                step = np.zeros(3)
                step[list(ids)] = x
                yield step * min(1., max_mm / np.linalg.norm(x))


def _strain(probe, xyz, shift):
    peak = 0.
    for name, sl in probe.slices.items():
        q = probe._source._parts[name].quads
        edge = np.roll(q, -1, axis=1)
        original = xyz[sl][q] - xyz[sl][edge]
        delta = shift[sl][q] - shift[sl][edge]
        length = np.linalg.norm(original, axis=2)
        if np.any(length < 1e-8):
            return float("inf")
        peak = max(peak, float(np.max(abs(np.linalg.norm(original + delta, axis=2) / length - 1))))
    return peak


def trial(study, view, feature, *, axes, radius, max_mm, index=None, lock=(), harm=1., strain=.12):
    """Try an ellipsoidal motion around a measured extremum. Never mutate the study."""
    check(isinstance(axes, str) and axes and len(set(axes)) == len(axes) and set(axes) <= set("XYZ"),
          "Choose the allowed axes, e.g. XZ")
    check(type(max_mm) in (float, int) and 0 < max_mm <= 100 and type(harm) in (int, float)
          and 0 <= harm <= 10 and type(strain) in (float, int) and 0 < strain <= .5,
          "Check max_mm (0..100), harm (0..10 per 1000) and relative edge strain (0..0.5)")
    check(isinstance(lock, (list, tuple)) and all(isinstance(p, str) and p for p in lock),
          "Use a list of part locks")
    radii = vec(radius)
    check((radii > 0).all(), "Use positive support radii in mm")
    rows = study._measured_rows()
    row = next((r for r in rows if (r["info"]["view"], r["info"]["feature"]) == (view, feature)), None)
    check(row is not None, "Choose a marked guide feature")
    note = dict(view=view, feature=feature, proposed=False)

    def hold(reason):
        return study, dict(note, reason=reason)

    if index is not None:
        check(type(index) is int and 0 <= index < len(row["ok"]), "Bad mark index")
    if not row["ok"].any() or (index is not None and not row["ok"][index]):
        return hold("Missing scan. Locate the part and recover coverage first.")
    if index is None:
        index = int(np.flatnonzero(row["ok"])[np.argmax(abs(row["err"]))])
    note["index"] = index
    if not _visible(row, index):
        return hold("The target is outside its image. Recover coverage first.")
    data = study._packed()
    if any(index in (x["index"], x["neighbor"]) for x in jumps(data, [row], len(row["ok"]))):
        return hold("Abrupt change of contour support. Inspect the panel end first.")
    point = row["xyz"][int(row["ok"][:index].sum())].copy()
    note["near_mm"] = point.round(3).tolist()
    note["before"] = round(float((row["hit"][index, row["j"]] - row["marks"][index, row["j"]])
                                 * 1000 / row["cam"].size[0]), 4)
    source, matches = _matches(study, row, index, radii)
    note["part"] = source
    note["nearby"] = {k: dict(index=i, angle_deg=angle) for k, (_, i, angle) in matches.items()}
    for r in rows:
        key = r["info"]["view"]
        if r["info"]["feature"] != feature or (key != view and key not in matches):
            continue
        i = index if key == view else matches[key][1]
        # Keep a projected silhouette and a possible inner lip from voting for each other.
        observation = study.evidence(key, feature, i)
        if "hidden_by" in observation:
            note.setdefault("inspect", {})[key] = dict(index=i, hidden_by=observation["hidden_by"],
                                                       ahead_mm=observation["ahead_mm"])
            if key == view:
                return hold("The selected contour is behind other geometry. Inspect visibility first.")
            del matches[key]
        elif observation["state"] == "CHECK_BOUNDARY":
            note.setdefault("inspect", {})[key] = dict(index=i, pair_px=observation["pair_px"])
            if key == view:
                return hold("Check boundary identity at the two image transitions before moving the panel.")
            del matches[key]
    if not matches:
        return hold("No independent guide hits the same local feature and part. Check another working angle.")
    centre = point.copy()
    centre[1] = abs(centre[1])
    weights = _support(study, centre, radii, ["XYZ".index(k) for k in axes], lock)
    if source.removesuffix("~") not in weights:
        return hold("No unlocked vertices within reach.")
    probe = study.probe(*weights)
    xyz, W = probe.points, np.vstack(list(weights.values()))
    e = probe.residuals(xyz)
    target = probe.marks[view, feature].start + index
    check(np.isfinite(e[target]), "Target changed since the probe was created")
    paired = {k: probe.marks[k, feature].start + i for k, (_, i, _) in matches.items()}
    J = np.zeros((len(e), 3))
    delta = min(.25, max_mm / 4)
    for k in range(3):
        if not W[:, k].any():
            continue
        step = W * (np.eye(3)[k] * delta)
        try:
            j = (probe.residuals(xyz + step) - probe.residuals(xyz - step)) / (2 * delta)
        except ValueError:
            continue
        if np.isfinite(j[np.isfinite(e)]).all():
            J[:, k] = np.nan_to_num(j)
    weight_, caps, views, (lower, upper), budgets = _limits(probe, e, harm)
    known = np.isfinite(e)
    visible = known & (e >= lower) & (e < upper)
    # Only explicitly inspected local observations drive this step. Other
    # evidence stays in the regression checks, including other marks of a peer.
    votes = np.zeros(len(e), bool)
    votes[[target, *paired.values()]] = True
    votes &= visible
    for k, position in {view: target, **paired}.items():
        note.setdefault("response_per_mm", {})[k] = dict(
            error=round(float(e[position]), 4), derivative=J[position].round(4).tolist())
    sections = {v: np.concatenate([np.arange(s.start, s.stop) for s in spans]) for v, spans in views.items()}
    best = None
    reason = "No stable direction from the marked guides."
    for move in _directions(e, J, weight_ * votes, caps, target, max_mm):
        for scale in (1., .9, .7, .5, .25):
            shift = W * (move * scale)
            try:
                err = probe.residuals(xyz + shift)
            except ValueError:
                continue
            benefit = abs(e[target]) - abs(err[target])
            if (not np.isfinite(err[known]).all() or benefit < .01
                    or np.any(abs(err[known]) > caps[known] + 1.e-6)):
                continue
            gained = np.isfinite(err) & ~known
            if np.any((visible | gained) & ((err < lower) | (err >= upper))):
                reason = "A guide hit would fall outside the image."
                continue
            if np.any(gained & (budgets > 0) & (abs(err) > budgets + 1.e-7)):
                reason = "Newly covered mark outside its budget. Recover coverage first."
                continue
            difference = np.where(known, weight_ * (e**2 - err**2), 0.)
            # Improvements to unvetted marks cannot pay for damage elsewhere.
            credit = np.where(votes, difference, np.minimum(0., difference))
            savings = {k: float(credit[ids].sum()) for k, ids in sections.items()}
            if credit.sum() <= 0:
                continue
            supporting = [k for k, i in paired.items() if savings[k] > 1e-5
                          and abs(e[i]) - abs(err[i]) > .01]
            if savings[view] <= 1e-5 or not supporting:
                reason = "No corroborating local improvement. Inspect opposing marks and boundary identity."
                continue
            pair = [view, max(supporting, key=lambda k: savings[k])]
            gain = float(credit.sum() + .35 * (e[target]**2 - err[target]**2))
            if best is not None and gain <= best[0]:
                continue
            peak = _strain(probe, xyz, shift)
            if peak > strain:
                reason = "Edge stretch exceeds the permitted change."
                continue
            actual = {k: float(difference[ids].sum()) for k, ids in sections.items()}
            best = gain, shift, move * scale, err, peak, pair, actual
    if best is None:
        return hold(reason)
    _, shift, move, err, peak, pair, savings = best
    candidate, change = probe.review(xyz + shift)
    if change["folds"] or change["regressions"]:
        return hold("A fold or local regression appeared on full review.")
    compared = {a["info"]["view"]: (a, b) for a, b in zip(probe._before, candidate._measured_rows())
                if a["info"]["feature"] == feature}
    for key, i in {view: index, **{k: m[1] for k, m in matches.items()}}.items():
        if not _stable(*compared[key], i, candidate._packed()["points"], change["max_motion_mm"]):
            return hold("The physical contour support changed. Inspect the old and new edges.")
        if "hidden_by" in owners(candidate._packed(), compared[key][1], i):
            return hold("The proposed contour is behind other geometry. Check the assembly.")
    changed = compared[view][1]
    after_source, after_matches = _matches(candidate, changed, index, radii)
    if after_source != source or any(k not in after_matches or after_matches[k][1] != m[1]
                                     for k, m in matches.items()):
        return hold("The supporting part or nearest paired mark changed. Inspect both contours.")
    if not within_body(data, study._dimensions, candidate._packed()["points"]):
        return hold("Would enlarge a violation of the vehicle envelope.")
    gained = np.isfinite(err) & ~known
    if gained.any():
        note["gained"] = [dict(view=k, feature=f, index=int(i), error=round(float(err[sl][i]), 4),
                               budget=float(budgets[sl][i]) or None)
                          for (k, f), sl in probe.marks.items() for i in np.flatnonzero(gained[sl])]
    note.update(proposed=True, after=round(float(err[target]), 4), pair=pair, shift_mm=move.tolist(),
                max_edge_change=round(peak, 5), parts=list(weights),
                opposing=[k for k, y in savings.items() if y < -1e-5],
                motion_mm=change["max_motion_mm"], response=change["response"])
    return candidate, note
