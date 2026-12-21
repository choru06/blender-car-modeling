"""Local summary tables for selecting a named 3D guide from a diagnostic."""

import csv
import numpy as np


def table(path, header, rows):
    def cell(x):
        if isinstance(x, str) and x.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + x
        if isinstance(x, (np.floating, float)):
            return round(float(x), 6)
        return x

    with path.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(header.split())
        for row in rows:
            writer.writerow([cell(x) for x in row])


def guides(dest, shapes, joins, bindings, geo):
    table(
        dest / "guide-index.csv",
        "object family instance kind side measured_views closed length_mm peak_turn_deg subd_peak_mm",
        (
            [
                k,
                b.get("family"),
                b.get("instance"),
                b.get("role"),
                s["side"],
                " ".join(b.get("views", [])),
                geo["curves"][k]["cyclic"],
                s["length_mm"],
                s.get("peak_turn_deg"),
                geo.get("subdivision", {}).get("curves", {}).get(k, {}).get("peak_mm"),
            ]
            for k, s in shapes.items()
            for b in [bindings.get(k, {})]
        ),
    )
    table(
        dest / "junctions.csv",
        "pair type gap_mm limit_mm station tangent_error_deg needs_review inferred_pair",
        (
            [
                j["pair"],
                j["type"],
                j["gap_mm"],
                j["limit_mm"],
                j.get("station"),
                j.get("tangent_error_deg"),
                j["needs_review"],
                j.get("inferred_pair", False),
            ]
            for j in joins
        ),
    )


def photos(dest, report):
    samples = report["samples"]
    diff = (report.get("comparison") or {}).get("frozen", {})
    table(
        dest / "photo-checks.csv",
        "id view object side basis station x_mm y_mm z_mm raw_u raw_v rectified_u rectified_v projected_u projected_v error_px frozen_old_px frozen_now_px frozen_change_px reason",
        (
            [
                k,
                r["view"],
                r["curve"],
                r["side"],
                r["basis"],
                r["station"],
                *r["xyz_mm"],
                *r["pixel"],
                *r["observed_px"],
                *r["projection_px"],
                r["error_px"],
                d.get("old_px"),
                d.get("current_px"),
                d.get("delta_px"),
                r.get("revision_reason"),
            ]
            for k, r in sorted(samples.items(), key=lambda item: -item[1]["error_px"])
            for d in [diff.get(k, {})]
        ),
    )
