"""Transfer a measured section or project a trim/opening on the evaluated uncut master.

Every output is a proposal. No reference, input curve, panel or .blend file is modified.
"""

import numpy as np
from fnmatch import fnmatchcase
from scipy.interpolate import PchipInterpolator
from skin_cast import VIEWS as VIEWS, Skin as Master, bands

from quality import array, check, file_id, flag, read, write
import mesh_quality

SECTIONS = {"shoulder", "bone", "undercut", "light_catcher", "glass"}
TRIMS = {"gap", "opening", "graphic"}


def stations(X, x, name):
    X = array(X, (None, 3), name)
    X = X[::-1] if X[0, 0] > X[-1, 0] else X
    check(len(X) >= 2 and (np.diff(X[:, 0]) > 0).all(), f"{name}: use one longitudinal run with increasing x")
    check(X[0, 0] <= min(x) and max(x) <= X[-1, 0], f"{name}: both rails must span all sections")
    return PchipInterpolator(X[:, 0], X[:, 1:], extrapolate=False)(x)


def section(lines, request, name):
    """Interpolate height fraction and signed relief between two observed longitudinal rails.
    For glass transfer the local inward lean (dy/dz) instead of a fixed relief in mm.
    """
    lower, upper = request["rails"]
    anchors = array(lines[name], (None, 3), name)
    check(
        len(anchors) >= 3 and np.all(np.diff(anchors[:, 0]) > 0),
        f"{name}: give at least three ordered XYZ anchors",
    )
    x = anchors[:, 0]
    sample = array(request["at_x_mm"], (None,), "at_x_mm")
    check(
        len(sample) and np.all((sample > x[0]) & (sample < x[-1])),
        f"{name}: no extrapolation beyond observed anchors",
    )
    check(
        not np.intersect1d(sample, x).size and len(np.unique(sample)) == len(sample),
        f"{name}: request new stations only",
    )
    glass = request["kind"] == "glass"

    def frame(where):
        lo, hi = [stations(lines[k], where, k) for k in (lower, upper)]
        h = hi[:, 1] - lo[:, 1]
        check((h > 5).all(), f"{name}: rails must be ordered from lower to upper")
        return lo, hi - lo, h

    a, d, height = frame(x)
    frac = (anchors[:, 2] - a[:, 1]) / height
    check(((frac >= 0) & (frac <= 1)).all(), f"{name}: anchors must lie vertically between the rails")
    if glass:
        check((frac * height > 5).all(), f"{name}: glass needs height above the belt")
        relief = (anchors[:, 1] - a[:, 0]) / (frac * height)
    else:
        relief = anchors[:, 1] - a[:, 0] - frac * d[:, 0]
    shape = np.c_[frac, relief]

    def fit(target, use):
        lo, delta, height = frame(target)
        r, t = PchipInterpolator(x[use], shape[use], extrapolate=False)(target).T
        y = lo[:, 0] + (t * height * r if glass else delta[:, 0] * r + t)
        return np.c_[target, y, lo[:, 1] + r * height]

    X = fit(sample, slice(None))
    # A real excluded station, never the residual of the interpolant at a knot.
    errors = [
        float(np.linalg.norm(fit(x[i : i + 1], np.arange(len(x)) != i)[0] - anchors[i]))
        for i in range(1, len(x) - 1)
    ]
    row = dict(
        method="inward lean" if glass else "relative height and relief",
        kind=request["kind"],
        estimated_mm=X.tolist(),
        anchors=len(x),
        rails=[lower, upper],
        withheld_stations=len(errors),
        withheld_max_mm=round(max(errors), 3),
        anchor_gaps_mm=[round(float(x[i] - x[i - 1]), 2) for i in np.searchsorted(x, sample)],
    )
    if glass:
        row["tumblehome_deg"] = np.degrees(np.arctan(-relief * np.sign(a[:, 0]))).round(2).tolist()
    else:
        row["anchor_relief_mm"] = relief.round(3).tolist()
    combined = np.vstack([anchors, X])
    return combined[np.argsort(combined[:, 0])], row


def project_gaps(config, base, curves, spec):
    """Restore the uncut depth *before* welding. Never infer depth from a parting line."""
    check(
        set(config) <= {"master", "cuts", "retain"} and config.get("master") and config.get("cuts"),
        "project_gaps takes master, cuts and optional retain",
    )
    path = base / config["master"] / "skin.npz"
    with np.load(path) as data:
        skin = {k: data[k] for k in data.files}
    masters, rows = {}, {}
    for name, options in config["cuts"].items():
        check(
            name in curves and any(fnmatchcase(name, k) for k in spec.get("gaps", ())),
            f"{name}: supply a drawn gap",
        )
        check(
            not any(fnmatchcase(name, k) for k in spec.get("folds", ())),
            f"{name}: a projected gap cannot serve as a fold",
        )
        check(
            not any(fnmatchcase(name, k) for k in (spec.get("surface") or {}).get("fixed", ())),
            f"{name}: projected and fixed conflict",
        )
        if isinstance(options, str):
            options = {"view": options}
        check(
            set(options) <= {"view", "material"} and "view" in options,
            f"{name}: give view and optional material",
        )
        key = options["view"], options.get("material", "paint")
        if key not in masters:
            masters[key] = Master(skin, *key)
        master = masters[key]
        X = curves[name]
        projected = master.project(X[:, master.axes[:2]])
        check(projected[:, 1].min() >= -1, f"{name}: use the +Y half of the live car")
        rows[name] = dict(
            view=key[0],
            material=key[1],
            stations=len(X),
            replaced_depth_mm=round(float(np.abs(projected - X).max()), 3),
        )
        curves[name] = projected
    return dict(uncut_sha256=file_id(path), cuts=rows)


def run(src, dst, background=None):
    d, base = read(src), src.parent
    check(
        not set(d) - {"lines", "body", "requests", "blend"} and d.get("requests"),
        "infer needs requests and lines or body",
    )
    check(isinstance(d.get("blend", False), bool), "blend must be true or false")
    given = read(base / d["lines"]) if d.get("lines") else {}
    skin, source = None, None
    if d.get("body"):
        path = base / d["body"] / "skin.npz"
        source = file_id(path)
        with np.load(path) as data:
            skin = {k: data[k] for k in data.files}
    masters, proposals, report, issues = {}, {}, {}, []
    for name, r in d["requests"].items():
        kind = r["kind"]
        try:
            if kind in SECTIONS:
                check(
                    set(r) == {"kind", "rails", "at_x_mm"} and len(r["rails"]) == 2,
                    "Give two rails and at_x_mm",
                )
                check(all(k in given for k in [name, *r["rails"]]), f"{name}: missing anchors or rails")
                X, item = section(given, r, name)
                new = {name: X}
            else:
                check(kind in TRIMS and skin is not None, "gap, opening and graphic require an uncut body")
                check(
                    not set(r) - {"kind", "view", "material", "uv_mm", "rows_mm"},
                    "Use view, material, uv_mm and optional rows_mm",
                )
                key = (r["view"], r.get("material", "paint"))
                if key not in masters:
                    masters[key] = Master(skin, *key)
                uv = array(r["uv_mm"], (None, 2), "uv_mm")
                check(len(uv) >= 2, "Give at least two stations")
                new, net = bands(uv, r.get("rows_mm", []), masters[key], name)
                item = dict(
                    kind=kind, method="outermost material hit", view=key[0], material=key[1], stations=len(uv)
                )
                if net is not None:
                    P, Q = net
                    item["topology"] = mesh_quality.analyse(P, Q, [name] * len(Q))
                    item["file"] = f"strip-{len(report) + 1}.npz"
                    np.savez(
                        dst / item["file"],
                        control=P,
                        quads=Q,
                        owner=np.array([name] * len(Q)),
                        sharp=np.empty((0, 2), int),
                    )
                    issues.extend(item["topology"]["issues"])
            check(not (set(new) & set(proposals)), "Conflicting generated names")
            report[name] = item
            proposals.update(new)
        except ValueError as exc:
            flag(issues, "UNRESOLVED_SPAN", name, str(exc), "REVIEW")
    write(dst / "proposals.json", proposals)
    result = dict(
        status="FAIL" if any(i["severity"] == "FAIL" for i in issues) else "REVIEW",
        scope="Geometry proposals only. Verify against independent photos.",
        master_sha256=source,
        inferred=report,
        issues=issues,
        brief=dict(
            finished=False,
            proposals=len(proposals),
            first=[r["action"] for r in issues[:3]],
            next="Check proposals.json in a separate view. Preserve the observed anchors.",
        ),
    )
    save = bool(proposals and d.get("blend"))
    if save:
        check(background is not None, "Use car.py for a Blender copy")
        result["brief"]["look_at"] = "Proposals.blend"
    write(dst / "report.json", result)
    if save:
        scene = base / d["body"] / "Live.blend" if d.get("body") else None
        background("infer_build.py", [dst], scene)
        check((dst / "Proposals.blend").is_file(), "Blender produced no proposal copy")
    return result
