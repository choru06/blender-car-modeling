"""Offline-only photo review. The coordinates are projections of calibrated 3D geometry."""

from pathlib import Path
import base64
import json
import cv2 as cv

from photo_data import base
from quality import project
import lens


def encode(im):
    ok, buf = cv.imencode(".jpg", im, [cv.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValueError("Could not encode preview")
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode("ascii")


def present(case, report, views, images, matrices, paths, tracks, dest):
    shots = {}
    pose = report["pose"]
    solved = pose["validation_points"].copy()
    solved.update(report.get("network", {}).get("tracks", {}))
    for k, v in views.items():
        if k not in matrices or k not in pose["cameras"]:
            continue
        P = matrices[k]
        info = pose["cameras"][k]
        shot = dict(
            width=v["width"],
            height=v["height"],
            conditions=case["photos"][k].get("conditions", {}),
            credit=case["photos"][k].get("credit", ""),
            lens=info.get("estimate", {}),
            source=encode(images[k]) if k in images else "",
            hfov=info["hfov_deg"],
            validation=info.get("validation", {}),
            scale=info.get("scale_check", {}),
            change=(report.get("progress") or {}).get("views", {}).get(k),
            rim=[e["rim"]["rms"] for e in info["wheel_metrics"].values() if "rim" in e],
            box=project(P, v["corners"]).tolist() if "corners" in v else [],
            wheels=[],
            rails=[],
            points=[],
        )
        for wheel in v["wheels"]:
            rec = dict(id=wheel["id"])
            for a in ["rim", "tyre"]:
                rec[a] = project(P, lens.ring(wheel, a)).round(2).tolist()
                rec[a + "_marks"] = wheel[a + "_px"].tolist()
            shot["wheels"].append(rec)
        for label, data in [("check", v["checks"]), ("anchor", v["anchors"])]:
            for i, row in enumerate(data):
                shot["points"].append(
                    dict(
                        id=label + str(i),
                        tag=label,
                        observed=row[3:].tolist(),
                        guess=project(P, row[:3]).tolist(),
                    )
                )
        for key, tr in solved.items():
            if tr is None:
                continue
            for oid, xy in tracks[key]["observations"].items():
                if base(oid) != k:
                    continue
                shot["points"].append(
                    dict(
                        id=key,
                        tag=tracks[key]["role"],
                        observed=xy,
                        guess=project(matrices[oid], tr["xyz"]).tolist(),
                        held=tr.get("heldout_px", {}).get(oid),
                    )
                )
        for rail in case.get("rails", []):
            name = rail["id"]
            if name not in paths:
                continue
            for suffix in ["", "~"] if rail.get("mirror") else [""]:
                oid = k + suffix
                candidate = report["network"]["rails"][name]["edges"].get("views", {}).get(oid, {})
                xy = project(matrices[oid], paths[name])
                shot["rails"].append(
                    dict(
                        id=name,
                        kind=rail["kind"],
                        opposite=bool(suffix),
                        status=candidate.get("status", "unverified"),
                        support=candidate.get("matched_fraction"),
                        xy=xy.round(2).tolist(),
                    )
                )
        shots[k] = shot
    # Report has already been serialized with the strict NumPy-aware writer.
    raw = json.loads((dest.parent / "audit.json").read_text(encoding="utf-8"))
    data = {
        "shots": shots,
        "issues": raw["issues"],
        "status": report["status"],
        "stage": report["stage"],
        "mode": report["mode"],
        "synthetic": bool(report["synthetic"]),
        "ready": bool(report["ready_for_panel_trial"]),
        "counts": {
            "tracks": len(tracks),
            "rails": len(paths),
            "datums": sum(len(v["anchors"]) + len(v["checks"]) for v in views.values()),
        },
    }
    template = (Path(__file__).resolve().parents[1] / "assets" / "review.html").read_text(encoding="utf8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    with dest.open("x", encoding="utf8") as f:
        f.write(template.replace("/*PAYLOAD*/", payload))
