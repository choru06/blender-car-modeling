"""Offline view of 3D guide projections. The image coordinates are inspection data only."""

from pathlib import Path
import base64, json
import cv2 as cv
import numpy as np
from quality import project
from curve_math import basis
from photo_data import base


def export(report, matrices, photos, dest, note=""):
    images = {}
    for key, im in photos.items():
        ok, data = cv.imencode(".png", im, [cv.IMWRITE_PNG_COMPRESSION, 4])
        if not ok:
            raise ValueError("Image encoding failed")
        images[key] = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
    rows = []
    for d in report["paths"]:
        controls = np.array(d["before_mm"])
        B = basis(len(controls), np.array([s["t"] for s in d["stations"]]), d["closed"])
        originals = B @ controls * 0.001
        proposal = B @ np.asarray(d["proposed_mm"]) * 0.001
        views = []
        for group in ("hold", "fit"):
            for key, rec in d[group + "_after"].items():
                views.append(
                    dict(
                        id=key,
                        file=base(key),
                        role=group,
                        stats=rec,
                        prior=d[group + "_before"].get(key),
                        before=project(matrices[key], originals).round(3).tolist(),
                        after=project(matrices[key], proposal).round(3).tolist(),
                    )
                )
        if not views:
            continue
        rows.append(
            dict(
                id=d["id"],
                views=views,
                closed=d["closed"],
                votes=[s["state"] for s in d["stations"]],
                fraction=d["support_fraction"],
                maximum=d["max_limit_shift_mm"],
            )
        )
    template = (Path(__file__).resolve().parents[1] / "assets" / "seam-review.html").read_text(
        encoding="utf8"
    )
    payload = json.dumps(
        dict(paths=rows, images=images, note=note, synthetic=report.get("synthetic", False)),
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    with dest.open("x", encoding="utf8") as f:
        f.write(template.replace("/*DATA*/null", payload))
