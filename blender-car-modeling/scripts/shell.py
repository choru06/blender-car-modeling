"""Plan one continuous body from approved curves, then let Blender build and judge it."""

import numpy as np
from quality import check, read, write
import shell_net as net

FIELDS = {
    "line_approval", "object", "root", "patches", "mirror", "snap_mm", "quad_mm", "fit", "check",
    "creases", "corner_deg", "guide_mm", "base_p95_mm", "check_mm", "max_aspect", "level", "grid",
    "relax_mm", "settle_mm", "settle_deg", "grade", "fold_radius_mm",
}  # fmt: skip


def unlisted(curves, bindings, result, checks):
    """Approved boundaries that should lie on the skin but were not mentioned by the plan."""
    mentioned = set(result["used"]) | set(result["fitted"]) | set(checks)
    roles = ("shut", "hard_edge", "soft_roll", "section", "glass", "assembly")
    out = []
    for name, b in bindings.items():
        if name in mentioned or name not in curves or b.get("role") not in roles:
            continue
        pts = curves[name].at(np.linspace(0, 1, 41))
        d = net.project(pts, result["target"], result["quads"])["distance"]
        out.append(dict(curve=name, median_mm=float(np.median(d)), max_mm=float(d.max())))
    return sorted(out, key=lambda r: -r["median_mm"])


def run(src, dst, blend, background, trial):
    spec = read(src)
    check(not set(spec) - FIELDS, "Unexpected field: " + ", ".join(sorted(set(spec) - FIELDS)))
    check(
        spec.get("object") and bool(spec.get("patches")) != bool(spec.get("grid")),
        "Supply object and either grid or patches",
    )
    receipt = read(src.parent / spec["line_approval"])
    bindings = read(receipt["report"])["bindings"]
    background("line_export.py", [dst / "native.json"], blend)
    saved = read(dst / "native.json")["curves"]
    curves = {
        n: net.Path(n, saved[n]["points_mm"], saved[n]["cyclic"])
        for n in bindings
        if n in saved
    }  # fmt: skip
    laid, found = None, []
    if spec.get("grid"):
        from shell_plan import expand

        approved = curves
        laid = expand(spec["grid"], curves, bindings, float(spec.get("snap_mm", 5)))
        curves, found = laid["curves"], laid["issues"]
        spec = {**{k: v for k, v in spec.items() if k != "grid"}, "patches": laid["patches"]}
        write(dst / "patches.json", dict(patches=laid["patches"], layout=laid["notes"]))
        for key in ("fit", "check"):
            for want in spec.get(key, []):
                check(net.pick(approved, [want]), f"{key}: no approved curve matches {want}")
    checks = net.pick(curves, spec.get("check", []))
    fitted = net.pick(curves, spec.get("fit", []))
    check(not set(checks) & set(fitted), "A curve cannot both shape and verify the body")
    budgets = spec.get("quad_mm", [190, 140, 100, 75])
    check(
        isinstance(budgets, list) and 1 <= len(budgets) <= 6 and all(25 <= b <= 600 for b in budgets),
        "Use one to six quad sizes in mm, from coarse to fine",
    )
    names, notes = [], []
    for i, size in enumerate(budgets):
        r = net.build(spec, curves, float(size))
        check(len(r["quads"]) <= 40000, "Too many quads. Use a larger quad_mm.")
        h = net.health(r["target"], r["quads"])
        border = r["topo"].border
        pattern = [(a, b) for a, b in border]
        file = dst / f"plan-{i}.npz"
        np.savez(
            file,
            control=r["control"],
            target=r["target"],
            quads=r["quads"],
            sharp=np.array(r["sharp"], int).reshape(-1, 2),
            corners=np.array(r["corners"], int),
            border=np.array(pattern, int).reshape(-1, 2),
            owner=np.array(r["owner"]),
            fold=h["fold"],
            aspect=h["aspect"],
        )
        names.append(file.name)
        rim = [sorted({n for v in ring for n in r["tags"].get(int(v), ())}) for ring in net.loops(r["topo"])]
        notes.append(
            dict(quad_mm=size, quads=len(r["quads"]), pieces=int(net.pieces(r["quads"], len(r["target"]))),
                 snap_mm=r["snap_mm"], center_shift_mm=r["center_shift_mm"], bridges=r["bridges"],
                 openings=rim, creases=r["crease"],
                 unlisted=unlisted(curves, bindings, r, checks)[:8])
        )  # fmt: skip
    # Only the parts of a curve that a patch uses can be judged as surface boundary.
    guide = []
    for patch in net.resolve(net.arches(spec["patches"], curves), curves):
        for side in patch["sides"]:
            for p in side:
                real = getattr(p["path"], "real", None)
                if not p["free"]:
                    t = np.linspace(p["a"], p["b"], max(9, int(abs(p["b"] - p["a"]) * p["path"].length / 20)))
                    t = t[[real(x) for x in t]] if real else t
                    if len(t):
                        guide.append((p["path"].name, p["path"].at(t)))
    flat = {f"guide/{i}/{n}": q for i, (n, q) in enumerate(guide)}
    flat.update({f"check/{n}": curves[n].at(np.linspace(0, 1, 121)) for n in checks})
    np.savez(dst / "samples.npz", **flat)
    write(dst / "plan.json", dict(spec=read(src), layout=found, files=names, notes=notes, checks=checks, fitted=fitted))
    args = [src, dst / "report.json", dst / "plan.json"]
    if trial:
        args += ["--trial", dst / "Trial.blend"]
    background("shell_build.py", args, blend)
    return read(dst / "report.json")
