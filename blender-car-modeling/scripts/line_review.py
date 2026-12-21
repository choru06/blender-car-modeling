"""Offline 3D line review and feedback. All trajectories come from spatial Blender curves."""

from pathlib import Path
import json
import cv2 as cv
import numpy as np
from photo_data import lens_correction
from quality import read
from report import encode


def render(plan, root, geometry, controls, checkpoint, dest):
    trajectories = []
    focus = checkpoint.get("bindings", {})
    for name, raw in geometry.get("curves", {}).items():
        info = focus.get(name, {})
        points = np.asarray(raw["points_mm"], float)
        if not len(points):
            continue
        if len(points) > 1400:
            points = points[np.linspace(0, len(points) - 1, 1400).round().astype(int)]
        trajectories.append(
            dict(
                name=name,
                points=points.round(4).tolist(),
                role=info.get("role", raw.get("role", "unclassified")),
                family=info.get("family", ""),
                instance=info.get("instance", ""),
                observed=info.get("views", []),
            )
        )
    reg = plan.get("registration") or {}
    case = read(root / reg["case"]) if reg.get("case") and (root / reg["case"]).is_file() else {}
    pictures = []
    cameras = geometry.get("projection", {})
    for key, raw in plan.get("sources", {}).items():
        if raw.get("decision") == "exclude":
            continue
        src = root / raw["image"]
        if not src.is_file():
            continue
        im = cv.imdecode(np.fromfile(src, dtype=np.uint8), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
        if im is None:
            continue
        h, w = im.shape[:2]
        meta = case.get("photos", {}).get(key, {})
        if meta.get("distortion") is not None:
            im, _ = lens_correction(meta, im, w, h)
        P = None
        if key in cameras:
            P = np.asarray(cameras[key], float).tolist()
        pictures.append(dict(id=key, w=w, h=h, frame=encode(im), P=P))
    segments = []
    for k, records in checkpoint.get("fold_tests", {}).items():
        for row in records:
            x = np.array(row["xyz_mm"])
            for bank in ("bank_a", "bank_b"):
                info = row[bank]
                a = np.array(info["tangent"]) * info["span_mm"] * 0.55
                pts = x + np.array(info["center"]) + np.array([-a, a])
                segments.append(
                    dict(name=k, points=pts.round(3).tolist(), turn=round(row["turn_deg"], 1))
                )
    payload = dict(
        vehicle=plan.get("vehicle") or "Vehicle",
        variant=plan.get("variant") or "",
        review=checkpoint["review_id"],
        approval=checkpoint["approval_state"],
        traces=trajectories,
        banks=segments,
        photos=pictures,
        groups=checkpoint.get("groups", {}),
        notes=plan.get("review_note", ""),
        issues=[dict(code=d["code"], where=d["where"], action=d["action"]) for d in checkpoint["issues"]],
    )
    body = (Path(__file__).resolve().parents[1] / "assets" / "line-review.html").read_text(
        encoding="utf8"
    )
    insert = json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    with dest.open("x", encoding="utf8") as out:
        out.write(body.replace("/*DATA*/null", insert))
