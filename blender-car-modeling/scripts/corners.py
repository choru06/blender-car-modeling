"""Diagnose corner shape before smoothing. Emit local editable proposals for review only."""

from collections import Counter
import cv2 as cv
import numpy as np
from corner_profile import infer
from corner_pixels import registered, probe
from curve_math import fit, basis, closest
from quality import read, write, check, valid_name, flag, result, file_id
from vehicle_plan import KINDS


def proposal(row, test):
    """Use separate angular spans or one tangent-constrained curved transition."""
    label = row["id"]
    check(len(label) <= 30, "Shorten a proposal ID to 30 characters")
    role = row["basis"] if row["kind"] == "path" else "section"
    check(role in KINDS and row.get("family"), "Bind proposals to a feature family and physical type")
    pivot = np.array(test["vertex_mm"])
    samples = np.array(test["transition_mm"])
    start = pivot + test["flank_a"] * ((np.array(row["a_mm"][-1]) - pivot) @ test["flank_a"])
    end = pivot + test["flank_b"] * ((np.array(row["b_mm"][-1]) - pivot) @ test["flank_b"])
    pieces = [("A", np.array([start, samples[0]]))]
    kind = test["classification"]
    if kind == "rounded":
        tol = max(0.02, min(0.25, test["sigma_mm"]))
        center = pivot + test["y_axis"] * (test["radius_mm"] / np.cos(test["half_angle"]))
        # Resample the inferred circle in angle so variable spacing at the two
        # shoulders cannot hide a limit bulge. These are targets, never evidence.
        theta = np.linspace(-test["half_angle"], test["half_angle"], 49)[:, None]
        target = center + test["radius_mm"] * (
            np.sin(theta) * test["x_axis"] - np.cos(theta) * test["y_axis"]
        )
        controls, _ = fit(
            target * 0.001,
            tol * 0.0008,
            maxcv=36,
            directions={"start": -test["flank_a"], "end": test["flank_b"]},
        )
        cage = controls * 1000
        # Check the interpolated limit on and between measured knots, including both tangencies.
        trace = basis(len(cage), np.linspace(0, 1, 321)) @ cage
        err = max(
            max(abs(np.linalg.norm(trace - center, axis=1) - test["radius_mm"])),
            max(closest(trace, samples)[0]),
        )
        check(err <= tol, "Radius needs more or better distributed controls")
        test["proposal_limit_error_mm"] = err
        test["proposal_base_error_mm"] = max(
            abs(np.linalg.norm(cage - center, axis=1) - test["radius_mm"])
        )
        check(test["proposal_base_error_mm"] <= max(0.25, 4 * tol), "Excessive base cage offset")
        pieces.append(("Roll", cage))
    if kind == "chamfer":
        pieces.append(("Flat", samples))
    pieces.append(("B", np.array([samples[-1], end])))
    output = []
    for suffix, cage in pieces:
        output.append(
            dict(
                id=label + "." + suffix,
                type=role,
                source=row["source"],
                family=row["family"],
                mirror=bool(row.get("mirror")),
                cage_mm=cage,
            )
        )
    joins = []
    for suffix in (".direct", ".opposite") if row.get("mirror") else ("",):
        for a, b in zip(output, output[1:]):
            joins.append(
                dict(
                    a=a["id"] + suffix + ":end",
                    b=b["id"] + suffix + ":start",
                    type="tangent" if kind == "rounded" else "corner",
                    gap_mm=0.1,
                    deg=2.0,
                )
            )
    return output, joins


def run(src, dest, proof):
    spec = read(src)
    resolve = registered(spec, src.parent, proof) if proof else None
    issues = []
    reports = {}
    candidates = dict(paths=[], joins=[], approved=False)
    for index, row in enumerate(spec["profiles"]):
        name = "profile" + str(index)
        try:
            name = valid_name(row["id"])
            check(name not in reports, "Use unique profile IDs")
            check(row["kind"] in ("path", "section"), "Distinguish a path turn from a transverse section")
            check(
                row.get("source")
                and row.get("evidence")
                in ("physical_measurement", "registered_section", "drawing_section", "registered_gap"),
                "Use independently measured physical geometry, never an appearance line or the proposed model itself",
            )
            check(
                (row["evidence"] == "registered_gap") == bool(row.get("scan")),
                "Only registered_gap uses a local image scan",
            )
            if row.get("scan"):
                check(
                    resolve, "Supply --registration with an accepted photos audit and the original case"
                )
                test = probe(row, resolve)
            else:
                test = infer(row)
            reports[name] = dict(test, kind=row["kind"], source=row["source"], evidence=row["evidence"])
            kind = test["classification"]
            if kind == "unresolved":
                flag(issues, "CORNER_UNRESOLVED", name, test["reason"], "REVIEW")
            elif row.get("expected") and row["expected"] != kind:
                flag(
                    issues,
                    "CORNER_MISMATCH",
                    name,
                    "Recheck the physical feature before using the proposed shape.",
                    observed=kind,
                )
            elif row.get("family"):
                paths, joins = proposal(row, reports[name])
                candidates["paths"].extend(paths)
                candidates["joins"].extend(joins)
        except (
            KeyError,
            IndexError,
            TypeError,
            ValueError,
            OSError,
            cv.error,
            np.linalg.LinAlgError,
        ) as e:
            reports.setdefault(name, dict(classification="unresolved", reason=str(e)))
            flag(issues, "CORNER_INPUT", name, str(e), "REVIEW")
    check(reports, "Provide at least one local corner profile")
    counts = Counter(r["classification"] for r in reports.values())
    flag(
        issues,
        "CORNERS_ONLY",
        "vehicle",
        "Inspect local guides with adjacent measurements. A section does not authorize a surface or a cut.",
        "REVIEW",
    )
    write(dest / "proposals.json", candidates)
    out = dict(
        status=result(issues),
        scope="Profile diagnostics in mm. Angular means unresolved below the stated scale.",
        spec_sha256=file_id(src),
        profiles=reports,
        issues=issues,
        approval_state="BLOCKED",
        ready_for_panel_trial=False,
        brief=dict(
            groups=dict(counts),
            proposed_spans=len(candidates["paths"]),
            inspect=[i["where"] for i in issues[:-1]][:4],
        ),
    )
    write(dest / "report.json", out)
    return out
