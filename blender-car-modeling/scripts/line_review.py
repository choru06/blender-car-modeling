"""Offline 3D line review and feedback. All trajectories come from spatial Blender curves."""

from pathlib import Path
import json
import cv2 as cv
import numpy as np
from photo_data import lens_correction
from quality import read
from report import encode
from spatial_checks import physical_side


def nominal(car):
    if not car:
        return []
    from lens import validate_car, wheel_frame

    try:
        validate_car(car)
    except (KeyError, ValueError, TypeError):
        return []
    angle = np.linspace(0, np.pi * 2, 85)
    out = []
    for axle in ("front", "rear"):
        for side in (-1, 1):
            frame = wheel_frame(car, dict(axle=axle), side)
            for kind in ("rim", "tyre"):
                center, r = frame[kind]
                xyz = center + (np.stack([np.cos(angle), np.sin(angle)], axis=1) @ frame["axes"].T) * r
                out.append(
                    dict(
                        kind=kind,
                        side="negative" if side < 0 else "positive",
                        points=(1000 * xyz).round(4).tolist(),
                    )
                )
    return out


def envelope(car):
    from lens import corners

    if not car or not all(car.get(k) for k in ("length", "width", "height")):
        return []
    pts = corners(car) * 1000
    return [[a.tolist(), b.tolist()] for i, a in enumerate(pts) for b in pts[i + 1 :] if sum(a != b) == 1]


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
                side=physical_side(points),
                paired=info.get("side") == "paired"
                or name.endswith((".direct", ".opposite", ".Yp", ".Yn")),
                visible=info.get("visible", {}),
            )
        )
    reg = plan.get("registration") or {}
    case = read(root / reg["case"]) if reg.get("case") and (root / reg["case"]).is_file() else {}
    pictures = []
    cameras = geometry.get("projection", {})
    for key, raw in plan.get("sources", {}).items():
        if raw.get("decision") == "exclude":
            continue
        if not raw.get("image"):
            continue
        src = root / raw["image"]
        if not src.is_file():
            continue
        im = cv.imdecode(np.fromfile(src, dtype=np.uint8), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
        if im is None:
            continue
        h, w = im.shape[:2]
        meta = case.get("photos", {}).get(key, raw)
        if meta.get("distortion") is not None:
            im, _ = lens_correction(meta, im, w, h)
        P = None
        if key in cameras:
            P = np.asarray(cameras[key], float).tolist()
        side = "both"
        if P is not None and abs(np.linalg.det(np.asarray(P)[:, :3])) > 1.0e-10:
            eye = -np.linalg.solve(np.asarray(P)[:, :3], np.asarray(P)[:, 3])
            if abs(eye[1]) > 0.18 * np.linalg.norm(eye):
                side = "negative" if eye[1] < 0 else "positive"
        pictures.append(dict(id=key, w=w, h=h, frame=encode(im), P=P, side=side))
    segments = []
    for k, records in checkpoint.get("fold_tests", {}).items():
        for row in records:
            x = np.array(row["xyz_mm"])
            if row.get("through_mm") is not None:
                segments.append(
                    dict(
                        name=k,
                        points=np.asarray(row["through_mm"]).round(3).tolist(),
                        turn=round(row["turn_deg"], 1),
                        through=True,
                    )
                )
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
        wheels=nominal(plan.get("car") or case.get("car")),
        envelope=envelope(plan.get("car") or case.get("car")),
        focus=checkpoint.get("focus", []),
        measured_only=bool(checkpoint.get("spotcheck")),
        landmarks={
            k: dict(xyz_mm=np.asarray(v["xyz_mm"]).round(4).tolist(), weak=bool(v["weak"]))
            for k, v in geometry.get("landmarks", {}).items()
        },
        banks=segments,
        photos=pictures,
        groups=checkpoint.get("groups", {}),
        notes=plan.get("review_note", ""),
        disclosed=checkpoint.get("disclosed", []),
        issues=[dict(code=d["code"], where=d["where"], action=d["action"]) for d in checkpoint["issues"]],
    )
    body = (Path(__file__).resolve().parents[1] / "assets" / "line-review.html").read_text(
        encoding="utf8"
    )
    insert = json.dumps(
        payload, ensure_ascii=True, allow_nan=False, separators=(",", ":"), default=lambda v: v.tolist()
    ).replace("<", "\\u003c")
    with dest.open("x", encoding="utf8") as out:
        out.write(body.replace("/*DATA*/null", insert))
