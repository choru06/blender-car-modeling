"""Suggest 3D correspondence and opposite-side pixel positions, never create another observation."""

import sys
from pathlib import Path
import numpy as np
import cv2 as cv
from quality import read, write, flag, check, result, projection, project, file_id
from photo_data import fold, base, lens_correction
from network import sides
from calibration import quality_point


def point_hints(case, report, request):
    check(
        report.get("pose", {}).get("status") == "PASS",
        "Resolve camera checks before asking for a depth hint",
    )
    cams = report["pose"]["cameras"]
    cfg = report["pose"]["limits"]
    P = fold({name: projection(c) for name, c in cams.items()})
    corrected = {}
    inverse = {}
    for k, v in cams.items():
        raw = case["photos"][k]
        h, w = v["height"], v["width"]
        d = raw.get("distortion")
        if raw.get("lens_model") == "fit_k1":
            d = [v["estimate"]["k1"], 0, 0, 0, 0]
        u, y = v["principal"]
        f = v["f_px"]
        K = np.array([[f, 0, u], [0, f, y], [0, 0, 1.0]])
        if d is not None:
            _, corrected[k] = lens_correction(
                dict(principal=v["principal"], f_px=f, distortion=d), None, w, h
            )

            def raw_pixel(p, k=K, dist=d):
                x = np.linalg.inv(k) @ np.r_[p, 1.0]
                return cv.projectPoints(
                    x.reshape(1, 3), np.zeros(3), np.zeros(3), k, np.array(dist, float)
                )[0].reshape(2)

            inverse[k] = raw_pixel
        else:
            corrected[k] = lambda p: p
            inverse[k] = lambda p: p
    r = {}
    issues = []
    for name, mark in request["points"].items():
        obs = {}
        start = len(issues)
        for oid, uv in mark["observations"].items():
            v = cams[base(oid)]
            check(
                np.asarray(uv).shape == (2,) and 0 <= uv[0] < v["width"] and 0 <= uv[1] < v["height"],
                "Outside image: " + name,
            )
            obs[oid] = corrected[base(oid)](uv)
        check(
            not any(k.endswith("~") for k in obs) or mark.get("mirror"),
            "Declare mirror for paired observations",
        )
        info = quality_point(name, obs, P, cfg, issues)
        if info is None:
            continue
        p = info["xyz"]
        if mark.get("mirror"):
            info["independent_sides"] = sides(name, obs, p, P, cfg, issues, True)
        guesses = {}
        for k, cam in cams.items():
            for suffix in ["", "~"] if mark.get("mirror") else [""]:
                oid = k + suffix
                try:
                    xy = inverse[k](project(P[oid], p))
                except ValueError:
                    continue
                guesses[oid] = dict(
                    raw_px=xy,
                    observed=oid in obs,
                    inside=bool(0 <= xy[0] < cam["width"] and 0 <= xy[1] < cam["height"]),
                )
        if not info["heldout_px"]:
            flag(
                issues,
                "PREDICTION_ONLY",
                name,
                "Verify against a third camera before using this coordinate.",
                "REVIEW",
            )
        r[name] = dict(
            status=result(issues[start:]),
            suggested_mm=p * 1000,
            positions=guesses,
            quality=info,
        )
    check(request["points"], "No point requests")
    return dict(
        status=result(issues),
        issues=issues,
        points=r,
        scope="Search hints only. Never use predicted pixels as measurements.",
    )


def profile_hints(case, report, request):
    """Convert observed 3D section marks into rib constraints only if their resolution is adequate."""
    base_points = point_hints(case, report, request)
    issues = base_points["issues"]
    names = set()
    ribs = []
    for item in request.get("sections", []):
        check(item["role"] in ("fit", "check"), "Use fit or check sections")
        rows = []
        uncertainty = []
        for mark in item["samples"]:
            key = mark["point"]
            check(key not in names, "Do not reuse a sample as fit and check")
            names.add(key)
            obs = request["points"][key]
            check(
                obs.get("evidence") in ("physical", "fiducial", "measured"),
                "No stable physical reference. Do not triangulate highlights or silhouette tangencies.",
            )
            entry = base_points["points"].get(key)
            if not entry:
                continue
            stats = entry["quality"]
            # A lower bound, not a confidence interval. Also include the leave-view-out and opposite-side drift.
            sigma = max(
                stats["sigma_mm"],
                stats.get("max_shift_mm") or 0.0,
                0.5 * stats.get("independent_sides", {}).get("difference_mm", 0.0),
            )
            uncertainty.append(sigma)
            rows.append(dict(v=mark["v"], xyz_mm=entry["suggested_mm"]))
            if sigma * 2 > request["sag_mm"]:
                flag(
                    issues,
                    "RIB_UNRESOLVED",
                    item["id"] + "/" + key,
                    "Measure this station from a closer, more oblique independent view or a physical section.",
                    "REVIEW",
                    noise_floor_mm=sigma,
                    requested_sag_mm=request["sag_mm"],
                )
        if rows:
            rib = dict(
                id=item["id"],
                role=item["role"],
                out=item["out"],
                samples=rows,
                sigma_mm=max(uncertainty),
                basis="fixture" if report.get("synthetic") else "calibrated",
            )
            if "landmark" in item:
                rib["landmark"] = item["landmark"]
            else:
                rib["u"] = item["u"]
            ribs.append(rib)
    check(request.get("sections"), "No cross sections provided")
    if not any(r["role"] == "check" for r in ribs):
        flag(
            issues,
            "NO_RIB_HOLDOUT",
            "profiles",
            "Reserve independent cross-sections for testing.",
            "REVIEW",
        )
    return dict(
        status=result(issues),
        issues=issues,
        points=base_points["points"],
        ribs=[] if issues else ribs,
        scope="3D physical section samples. Never convert unverified depth into a fitted rib.",
    )


if __name__ == "__main__":
    src, proof, request, out = map(Path, sys.argv[1:])
    case = read(src)
    report = read(proof)
    check(
        file_id(src) == report["project_sha256"],
        "Camera registration is stale. Recalibrate.",
    )
    for k, digest in report["source_hashes"].items():
        check(
            file_id(src.parent / case["photos"][k]["image"]) == digest,
            "Source changed: " + k,
        )
    check(out.suffix == ".json", "Choose a fresh JSON file")
    settings = read(request)
    data = (profile_hints if "sections" in settings else point_hints)(case, report, settings)
    write(out, data)
    print(data["status"])
