"""Load undistorted observations in their exact measured pixel coordinate frame."""

import copy

import cv2 as cv
import numpy as np

import lens
from quality import array, check, flag, valid_name, file_id

MIRROR = np.diag([1.0, -1.0, 1.0, 1.0])


def base(obs_id):
    return obs_id.removesuffix("~")


def flip(obs_id):
    return -1 if obs_id.endswith("~") else 1


def fold(matrices):
    return {**matrices, **{k + "~": v @ MIRROR for k, v in matrices.items()}}


def load_image(raw, root):
    im = None
    if raw.get("image"):
        data = np.fromfile(root / raw["image"], dtype="uint8")
        im = cv.imdecode(data, cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
        check(im is not None, "Cannot load " + raw["image"])
        h, w = im.shape[:2]
        check(
            raw.get("size") == [w, h],
            f"Image size mismatch. Measured {w} x {h}. Check EXIF orientation or crop.",
        )
    else:
        w, h = raw["size"]
    check(
        all(isinstance(i, int) and 64 <= i <= 65536 for i in (w, h)),
        "Invalid image size",
    )
    return im, w, h


def lens_correction(raw, im, w, h):
    d = raw.get("distortion")
    K = None
    if d is not None:
        check(
            "f_px" in raw and "principal" in raw and len(d) in (4, 5, 8),
            "Distortion correction needs known f_px, principal and 4/5/8 OpenCV coefficients",
        )
        d = array(d, (None,), "distortion")
        f = raw["f_px"]
        u, v = raw["principal"]
        K = np.array([[f, 0, u], [0, f, v], [0, 0, 1.0]], float)
        if im is not None:
            im = cv.undistort(im, K, d)

    def correct(points):
        a = np.array(points, dtype=float)
        check(a.shape[-1] == 2 and np.isfinite(a).all(), "Bad pixel")
        check(
            np.all((a >= 0) & (a < [w, h])),
            "Observations outside frame: check scale, crop and rotation",
        )
        if K is None:
            return a.tolist()
        result = cv.undistortPoints(a.reshape(-1, 1, 2), K, d, P=K).reshape(a.shape)
        check(np.isfinite(result).all(), "Nonfinite corrected point")
        return result.tolist()

    return im, correct


def prepare(project, root, issues):
    car = lens.validate_car(project["car"])
    views, images, fix = {}, {}, {}
    tags = set()
    thumbnails = {}
    check(project["photos"], "No photographs")
    for key, item in project["photos"].items():
        valid_name(key)
        raw = copy.deepcopy(item)
        im, w, h = load_image(raw, root)
        if "rim_review" in raw:
            tag = raw["rim_review"]
            if im is None or file_id(root / raw["image"]) != tag.get("source_sha256"):
                flag(
                    issues,
                    "RIM_SOURCE_CHANGED",
                    key,
                    "Remeasure the unchanged original before using a rim proposal.",
                )
            if tag.get("status") != "verified":
                flag(
                    issues,
                    "RIM_UNVERIFIED",
                    key,
                    "Check the actual rim edge and cap in this photo and correct draft measurements before registration.",
                    "REVIEW",
                )
        im, correct = lens_correction(raw, im, w, h)
        fix[key] = correct
        if im is not None:

            def fingerprint(frame):
                a = cv.resize(
                    cv.cvtColor(frame, cv.COLOR_BGR2GRAY),
                    (160, 120),
                    interpolation=cv.INTER_AREA,
                ).astype(float)
                return (a - a.mean()) / max(a.std(), 0.001)

            thumb = fingerprint(im)
            for old, earlier in thumbnails.items():
                if (
                    min(
                        np.mean((thumb - earlier) ** 2),
                        np.mean((thumb[:, ::-1] - earlier) ** 2),
                    )
                    < 0.002
                ):
                    flag(
                        issues,
                        "DUPLICATE_PHOTO",
                        key,
                        "Use another exposure with a different viewpoint.",
                        other=old,
                    )
            thumbnails[key] = thumb
            images[key] = im
        elif not project.get("synthetic"):
            flag(
                issues,
                "PIXELS_UNAVAILABLE",
                key,
                "Attach the exact source used for the controls.",
                "REVIEW",
            )
        if str(raw.get("variant") or "").lower().strip() in ("", "unknown", "unconfirmed", "unsure"):
            flag(
                issues,
                "VARIANT_UNKNOWN",
                key,
                "Record model, roof, body kit and suspension state.",
                "REVIEW",
            )
        else:
            tags.add(raw["variant"])
        if "conditions" in raw:
            check(
                isinstance(raw["conditions"], dict),
                key + ": conditions must be a record",
            )
            check(
                all(isinstance(k, str) and isinstance(val, str) for k, val in raw["conditions"].items()),
                key + ": conditions are descriptive text, not evidence IDs",
            )
        if raw.get("frame") not in ("full", "calibrated") or (
            raw.get("frame") == "calibrated" and "principal" not in raw
        ):
            flag(
                issues,
                "CROP_UNKNOWN",
                key,
                "Use an uncropped source or supply the adjusted principal point.",
                "REVIEW",
            )
        if raw.get("mirrored", False):
            flag(
                issues,
                "MIRRORED_INPUT",
                key,
                "Restore the original image orientation and mark physical sides again.",
            )
        path = raw.get("registration", "wheels")
        check(path in ("wheels", "landmarks"), key + ": invalid registration method")
        if path == "landmarks":
            check(not raw.get("wheels"), key + ": separate wheel and landmark observations")
            raw["wheels"] = []
        if path == "wheels" and raw.get("steering") not in ("straight", "measured"):
            flag(
                issues,
                "STEERING_UNKNOWN",
                key,
                "Verify steering or supply the measured front wheel angle.",
                "REVIEW",
            )
        if path == "wheels" and raw.get("steering") == "measured" and "steer_deg" not in raw["wheels"][0]:
            flag(issues, "STEERING_MISSING", key, "Add steer_deg on each steered wheel.")
        for e in raw["wheels"]:
            for tag in ("hub", "rim", "tyre"):
                if e.get(tag):
                    e[tag] = correct(e[tag])
        for tag in ("anchors", "checks"):
            for row in raw.get(tag, []):
                row[3:] = correct(row[3:])
        if raw.get("body_xyxy"):
            raw["body_xyxy"] = np.array(correct(np.reshape(raw["body_xyxy"], (2, 2)))).ravel().tolist()
        if path == "landmarks":
            check(raw.get("side", 0) in (-1, 0, 1), key + ": use side 0 for axial views")
            check(
                raw.get("lens_model", "pinhole") == "pinhole",
                "Supplementary views require rectilinear or calibrated lenses",
            )
            v = dict(
                width=w,
                height=h,
                wheels=[],
                registration=path,
                corners=lens.corners(car),
                side=raw.get("side", 0),
                principal=array(raw.get("principal", [w / 2, h / 2]), (2,), "principal").tolist(),
            )
            for group in ("anchors", "checks"):
                v[group] = array(raw[group], (None, 5), group) if raw.get(group) else np.empty((0, 5))
            if "body_xyxy" in raw:
                box = array(raw["body_xyxy"], (4,), "body_xyxy")
                check(np.all(box[2:] > box[:2]), "Reversed body bounding box")
                v["box"] = box
        else:
            v = lens.setup(car, raw, w, h)
        views[key] = v
        for a in v["checks"]:
            if any(
                np.linalg.norm(a[:3] - b[:3]) < 0.001 or np.linalg.norm(a[3:] - b[3:]) < 1
                for b in v["anchors"]
            ):
                flag(
                    issues,
                    "REUSED_BODY_CHECK",
                    key,
                    "Keep known control points separate from validation points.",
                )
    if len(tags) > 1:
        flag(
            issues,
            "VARIANT_CONFLICT",
            "project",
            "Separate photos of different body or roof variants.",
            variants=sorted(tags),
        )
    tracks = copy.deepcopy(project.get("tracks", {}))
    observed = {}
    for tag, t in tracks.items():
        valid_name(tag)
        check(
            t["role"] in ("tie", "check", "rail", "probe", "junction"),
            tag + " invalid role",
        )
        check(t["observations"], tag + " is empty")
        for oid, raw in t["observations"].items():
            check(base(oid) in fix, "Unknown photo " + oid)
            check(
                base(oid) not in t.get("exclude", []),
                tag + ": explicitly excluded view in observations",
            )
            xy = fix[base(oid)](array(raw, (2,), tag + "." + oid))
            t["observations"][oid] = xy
            for name, role, other in observed.setdefault(base(oid), []):
                if (
                    name != tag
                    and np.linalg.norm(np.subtract(xy, other)) < 0.5
                    and (role in ("check", "probe") or t["role"] in ("check", "probe"))
                ):
                    flag(
                        issues,
                        "REUSED_OBSERVATION",
                        tag,
                        "Do not count a control as an independent check.",
                        other=name,
                        view=oid,
                    )
            observed[base(oid)].append((tag, t["role"], xy))
            if t["role"] in ("check", "probe"):
                if any(np.linalg.norm(a[3:] - xy) < 1 for a in views[base(oid)]["anchors"]):
                    flag(
                        issues,
                        "REUSED_OBSERVATION",
                        tag,
                        "Move this control out of the validation set.",
                        view=oid,
                    )
    for r in project.get("rails", []):
        for pair in r.get("lips", []):
            for side in ("a", "b"):
                for oid, uv in pair[side].items():
                    check(base(oid) in fix, "Unknown photo " + oid)
                    pair[side][oid] = fix[base(oid)](uv)
    return views, tracks, images
