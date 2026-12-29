"""Check an on-skin design line together with the silhouette, before cuts and trim."""

import numpy as np

from quality import array, check


def _normal(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    check((length > 1.0e-8).all(), "Use nonzero directions and distinct controls")
    return x / length


def _section(study, stations, out):
    """The three controls must be a chain across the same parent skin."""
    check(isinstance(stations, (list, tuple)) and 2 <= len(stations) <= 1024, "Supply at least two cross sections")
    patches, rows = {}, []
    for item in stations:
        check(isinstance(item, (tuple, list)) and len(item) == 4, "Each section is [part, before, on, after]")
        part, a, b, c = item
        if part not in patches:
            p, q = study.net(part)
            edges = np.column_stack((q.ravel(), np.roll(q, -1, axis=1).ravel()))
            patches[part] = p, {(min(i, j), max(i, j)) for i, j in edges}
        p, edges = patches[part]
        check(
            all(type(i) is int and 0 <= i < len(p) for i in (a, b, c)) and len({a, b, c}) == 3,
            "Name three different vertex IDs",
        )
        check(
            (min(a, b), max(a, b)) in edges and (min(b, c), max(b, c)) in edges,
            "Use connected controls across the skin",
        )
        rows.append(p[[a, b, c]])
    a, b, c = np.array(rows).transpose(1, 0, 2)
    normal = _normal(array(out, (3,), "out"))
    check((np.linalg.norm(np.diff(b, axis=0), axis=1) > 1e-6).all(), "Repeated station")
    chord = _normal(c - a)
    u = ((b - a) * chord).sum(axis=1)
    check(
        ((u > 0) & (u < np.linalg.norm(c - a, axis=1))).all(), "Bracket each middle control on its local section"
    )
    n = _normal(normal - chord * (chord @ normal)[:, None])
    rise = ((b - a) * n).sum(axis=1)
    angle = np.degrees(np.arccos(np.clip((_normal(b - a) * _normal(c - b)).sum(axis=1), -1.0, 1.0)))
    return b + [study._shift, 0, 0], rise, angle


def _evidence(study, observations, p):
    check(isinstance(observations, dict) and len(observations) <= 64, "Supply working observations keyed by view")
    result = {}
    origins = set()
    lighting = set()
    covered = [set() for _ in p]
    seen = set()
    cases = {v: (c, path) for v, c, path, _, _ in study._guides(set(observations))}
    for key, d in observations.items():
        check(key in cases, "Use only working views")
        cam, path = cases[key]
        check(
            isinstance(d, dict) and d.get("cue") in ("turn", "drawing", "highlight", "uncertain"),
            "Label the cue as turn, drawing, highlight or uncertain",
        )
        if not path or d["cue"] in ("uncertain", "highlight") or d.get("fits") is not True:
            result[key] = dict(used=False, reason="No independent target shape cue")
            continue
        check(d["cue"] != "drawing" or cam.kind, "Use a registered orthographic design view for drawings")
        check(not seen & cam.sources, "A repeated file cannot corroborate a line")
        seen.update(cam.sources)
        origin, light = d.get("origin"), d.get("lighting")
        check(all(isinstance(a, str) and a.strip() for a in (origin, light)), "Name the shoot and lighting setup")
        origin, light = (x.strip().casefold() for x in (origin, light))
        if any(x in ("unknown", "unsure", "n/a", "?") for x in (origin, light)):
            result[key] = dict(used=False, reason="Unresolved source or light")
            continue
        tol = d.get("tolerance_px")
        check(
            type(tol) in (float, int) and np.isfinite(tol) and tol > 0,
            "Give a native-pixel tolerance including registration error",
        )
        marks = d.get("pixels")
        check(
            isinstance(marks, (list, tuple)) and len(marks) == len(p),
            "Match station order. Use null for hidden stations",
        )
        ids = np.array([i for i, x in enumerate(marks) if x is not None], int)
        check(len(ids) > 0, "No visible stations")
        xy = array([marks[i] for i in ids], (len(ids), 2), "native coordinates")
        check((xy >= 0).all() and (xy < cam.size).all(), "Keep marks within the native view")
        projected, _ = cam.project(p[ids])
        err = np.linalg.norm(projected - xy, axis=1)
        k = int(np.argmax(err))
        result[key] = dict(used=True, max_px=float(err[k]), station=int(ids[k]), outside=int((err > tol).sum()))
        origins.add(origin)
        lighting.add(light)
        for i in ids:
            covered[i].add((origin, light))
    absent = [
        i for i, pairs in enumerate(covered) if len({v[0] for v in pairs}) < 2 or len({v[1] for v in pairs}) < 2
    ]
    return dict(views=result, unconfirmed=absent, origins=len(origins), light_setups=len(lighting))


def first_form(study, *, lines, outline_limit):
    """Check the largest outline residual and every primary station. No edits."""
    check(
        type(outline_limit) in (float, int) and np.isfinite(outline_limit) and outline_limit > 0,
        "Declare the silhouette error budget per 1000 px",
    )
    check(
        isinstance(lines, dict) and lines,
        "Name the primary surface turns, including a soft roll where appropriate",
    )
    contours = []
    for r in study._measured_rows():
        info = r["info"]
        peak = float(np.max(np.abs(r["err"])) * 1000 / r["cam"].size[0]) if len(r["err"]) else None
        contours.append(dict(view=info["view"], feature=info["feature"], peak=peak, missing=info["missed"]))
    blocked = not contours or any(c["missing"] or c["peak"] is None or c["peak"] > outline_limit for c in contours)
    features = {}
    for name, d in lines.items():
        p, rise, angle = _section(study, d["stations"], d["out"])
        note = _evidence(study, d["observations"], p)
        note.update(chord_mm=rise.tolist(), turn_deg=angle.tolist())
        blocked |= bool(note["unconfirmed"]) or any(v.get("outside", 0) for v in note["views"].values())
        features[name] = note
    return dict(status="HOLD" if blocked else "REVIEW", lines=features, outline=contours)
