"""Between-rail metrology. Source ribs and held-out witness sections stay distinct."""

import numpy as np
from quality import array, check, flag
from stations import cubic
from curve_math import interp


def on_grid(g, u, v):
    p = np.array([interp(line, [u])[0] for line in g])
    return interp(p, [v])[0]


def reference(guides, ts, u, v):
    p = np.array([interp(line, [u])[0] for line in guides])
    return cubic(ts, p, np.asarray(v))


def station(rib, physical, plan):
    if "landmark" in rib:
        x = plan["physical_parameters"][rib["landmark"]]
    else:
        x = float(rib["u"])
    check(0 <= x <= 1, "Section u outside 0..1")
    return x, float(np.interp(x, physical, np.linspace(0.0, 1.0, len(physical))))


def read_samples(rib, ts):
    pts = rib["samples"]
    vs = np.array([e["v"] for e in pts], float)
    check(
        len(pts) > 0 and min(vs) > 0 and max(vs) < 1 and np.all(np.diff(vs) > 0),
        "Rib stations must be distinct, interior and in increasing v order",
    )
    check(
        all(min(abs(ts - v)) > 1e-5 for v in vs),
        "Check the space between the rails, not a fitted rail",
    )
    return vs, array([e["xyz_mm"] for e in pts], (len(pts), 3), "rib landmarks")


def add_profiles(seed, guides, ts, spec, physical, plan):
    """Interpolate measured 3D residuals across a strip. Keep guide rows hard on the target surface."""
    sections = []
    for s in spec.get("ribs", []):
        if s["role"] != "fit":
            continue
        x, u = station(s, physical, plan)
        v, p = read_samples(s, ts)
        D = p - reference(guides, ts, u, v)
        # Residual at every original guide is exactly zero, even if the rib is sparse.
        positions = np.r_[ts, v]
        ids = np.argsort(positions)
        vals = np.vstack([np.zeros((len(ts), 3)), D])[ids]
        sections.append((x, cubic(positions[ids], vals, np.linspace(0, 1, len(seed)))))
    if not sections:
        return seed
    for end in (0.0, 1.0):
        if not any(abs(end - x) < 1e-9 for x, _ in sections):
            sections.append((end, np.zeros_like(sections[0][1])))
    sections.sort(key=lambda pair: pair[0])
    t, values = zip(*sections)
    u = np.interp(np.linspace(0, 1, seed.shape[1]), np.linspace(0, 1, len(physical)), physical)
    return seed + cubic(t, np.array(values), u).transpose(1, 0, 2)


def test_profiles(spec, grid, raw, ts, physical, plan, guides, issues):
    ribs = spec.get("ribs", [])
    cfg = spec.get("profile_limits", {})
    if not ribs:
        flag(
            issues,
            "NO_CROSS_SECTIONS",
            spec["object"],
            "Unverified inter-rail shape. Acquire signed cross sections.",
            "REVIEW",
        )
        return {}
    seen = set()
    fitted = set()
    for rib in ribs:
        check(rib["role"] in ("fit", "check"), "Rib role must be fit or check")
        x, _ = station(rib, physical, plan)
        if rib["role"] == "fit":
            fitted.add(round(x, 6))
    coverage = [set() for _ in range(len(ts) - 1)]
    records = []
    for rib in ribs:
        tag = rib["id"]
        check(tag not in seen, "Repeated section ID")
        seen.add(tag)
        x, u = station(rib, physical, plan)
        v, marks = read_samples(rib, ts)
        check(
            rib["role"] != "check" or round(x, 6) not in fitted,
            "Fit and check rib at same station",
        )
        normal = array(rib["out"], (3,), "out")
        check(np.linalg.norm(normal) > 0.1, "Use a nonzero section normal")
        normal = normal / np.linalg.norm(normal)
        sigma = float(rib["sigma_mm"])
        check(np.isfinite(sigma) and sigma > 0, "Declare measurement uncertainty")
        tol = float(cfg.get("sag_mm", 0.65))
        check(tol > 0, "Positive sag tolerance required")
        if sigma * 2 > tol or rib.get("basis") not in (
            "measured",
            "calibrated",
            "fixture",
        ):
            flag(
                issues,
                "RIB_UNRESOLVED",
                tag,
                "Resolution is insufficient to distinguish a shallow crown from a flat strip.",
                "REVIEW",
                sigma_mm=sigma,
                tolerance_mm=tol,
            )

        def sag(surface, t, interval, u=u, normal=normal):
            a, b = ts[interval : interval + 2]
            ratio = (t - a) / (b - a)
            p = on_grid(surface, u, t)
            straight = on_grid(surface, u, a) * (1 - ratio) + on_grid(surface, u, b) * ratio
            return p, float((p - straight) @ normal)

        for vj, point in zip(v, marks):
            j = int(np.searchsorted(ts, vj) - 1)
            f = (vj - ts[j]) / (ts[j + 1] - ts[j])
            if rib["role"] == "check" and 0.2 <= f <= 0.8:
                coverage[j].add(x)
            g0, g1 = [interp(line, [u])[0] for line in guides[j : j + 2]]
            expected = float((point - ((1 - f) * g0 + f * g1)) @ normal)
            p, y = sag(grid, vj, j)
            q, z = sag(raw, vj, j)
            item = dict(
                id=tag,
                role=rib["role"],
                u=x,
                v=vj,
                band=j,
                expected_mm=expected,
                smooth_mm=y,
                base_mm=z,
                error_mm=np.linalg.norm(p - point),
                base_error_mm=np.linalg.norm(q - point),
            )
            records.append(item)
            missing = abs(expected) > max(2 * sigma, tol) and abs(y) <= max(2 * sigma, tol) * 0.5
            wrong_sign = abs(expected) > max(2 * sigma, tol) and expected * y < 0 and not missing
            if (
                wrong_sign
                or abs(y - expected) > tol
                or item["error_mm"] > cfg.get("position_mm", spec["smooth_mm"])
            ):
                flag(
                    issues,
                    "CURVATURE_SIGN" if wrong_sign else "CROWN_LOST" if missing else "RIB_DRIFT",
                    tag,
                    "Inspect the cross section. Add a measured intermediate rail, not an arbitrary crease.",
                    sample=item,
                    xyz_m=p / 1000,
                )
            if (
                (abs(expected) > max(tol, 2 * sigma) and z * expected <= 0)
                or abs(z - expected) > cfg.get("base_sag_mm", spec["base_mm"])
                or item["base_error_mm"] > spec["base_mm"]
            ):
                flag(
                    issues,
                    "BASE_RIB_DRIFT",
                    tag,
                    "Refine the cage to retain this shape without subdivision.",
                    sample=item,
                    xyz_m=q / 1000,
                )
    for j, covered in enumerate(coverage):
        longest = max(np.diff(sorted({0.0, 1.0, *covered})))
        if not covered or longest > cfg.get("max_blind_fraction", 0.36):
            flag(
                issues,
                "RIB_BLIND_BAND",
                spec["object"],
                "Add independent samples between these two rails.",
                "REVIEW",
                band=j,
                held_stations=sorted(covered),
                max_blind_fraction=longest,
            )
    return dict(
        heldout_count=sum(r["role"] == "check" for r in records),
        bands=len(coverage),
        samples=records,
    )
