"""Candidate wheel observations and sensitivity to cap clicks and coherent rim edge shifts."""

import copy
from pathlib import Path
from vehicle_plan import fingerprint
import cv2 as cv
import numpy as np

import lens
from calibration import policy
from photo_data import load_image, lens_correction
from quality import check, file_id, flag, read, result, valid_name, write
from rim_samples import measure


def trials(car, v, q, hub_step=2.0, lip_step=0.5):
    # Use whole-rim bias to represent a lip thickness or edge-location mistake.
    P = lens.matrix(q, v)
    baseline = lens.pixel(P, v["corners"])
    probes = []

    def run_test(case, alt):
        entry = dict(case=case)
        try:
            u, opts = lens.solve(car, alt, False, q)
            if not opts["converged"]:
                raise ValueError("solve did not converge")
            d = lens.pixel(lens.matrix(u, alt), v["corners"]) - baseline
            entry.update(
                corner_max_px=float(np.max(np.linalg.norm(d, axis=1))),
                focal_fraction=abs(np.exp(u[6] - q[6]) - 1),
            )
        except (ValueError, np.linalg.LinAlgError) as exc:
            entry["error"] = str(exc)
        probes.append(entry)

    for idx, wheel in enumerate(v["wheels"]):
        for sign in (-1, 1):
            for axis in (0, 1):
                alt = copy.deepcopy(v)
                alt["wheels"][idx]["hub_px"][axis] += sign * hub_step
                run_test(f"{wheel['id']} cap {'uv'[axis]} {sign * hub_step:+} px", alt)
            alt = copy.deepcopy(v)
            arc = alt["wheels"][idx]["rim_px"]
            c, r = wheel["rim"]
            # Unit conic normal at measured pixels, preserving the original fitting noise.
            grad = []
            for dim in np.eye(2):
                grad.append(
                    lens.conic_distance(P, wheel["axes"], c, r, arc + 0.05 * dim)
                    - lens.conic_distance(P, wheel["axes"], c, r, arc - 0.05 * dim)
                )
            grad = np.array(grad).T
            arc += grad / np.maximum(np.linalg.norm(grad, axis=1, keepdims=True), 1e-9) * sign * lip_step
            run_test(f"{wheel['id']} lip {sign * lip_step:+} px", alt)
    ok = [p for p in probes if "error" not in p]
    return dict(
        tests=probes,
        failures=len(probes) - len(ok),
        corner_max_px=max((p["corner_max_px"] for p in ok), default=None),
        focal_max_fraction=max((p["focal_fraction"] for p in ok), default=None),
    )


def overlay(im, measurements, v=None, q=None):
    canvas = im.copy()

    def px(uv):
        return tuple(np.rint(np.array(uv) - 0.5).astype(int))

    if q is not None:
        P = lens.matrix(q, v)
        for w in v["wheels"]:
            arc = lens.pixel(P, lens.ring(w, "rim"))
            if np.all(np.abs(arc) < 1e6):
                cv.polylines(
                    canvas, [np.rint(arc - 0.5).astype(np.int32)], True, (255, 200, 40), 1, cv.LINE_AA
                )
            cap = lens.pixel(P, w["hub"])
            if np.max(abs(cap)) < 1e6:
                cv.circle(canvas, px(cap), 8, (255, 200, 40), 1, cv.LINE_AA)
    for m in measurements:
        cv.drawMarker(
            canvas, px(m["seed"][:2]), (255, 20, 255), cv.MARKER_TILTED_CROSS, 11, 1, cv.LINE_AA
        )
        for uv in m["rim"]:
            cv.circle(canvas, px(uv), 2, (0, 255, 255), -1, cv.LINE_AA)
        if m["cap"]:
            for uv in m["cap"]["samples"]:
                cv.circle(canvas, px(uv), 1, (195, 225, 65), -1, cv.LINE_AA)
        color = (35, 55, 255) if m["alerts"] else (0, 255, 140)
        cv.drawMarker(canvas, px(m["hub"]), color, cv.MARKER_CROSS, 17, 1, cv.LINE_AA)
        h, w = canvas.shape[:2]
        title = (
            int(np.clip(m["seed"][0] - 80, 5, max(5, w - 300))),
            int(np.clip(m["seed"][1] + m["seed"][2] * 1.5, 25, h - 12)),
        )
        text = m["axle"] + " " + (" ".join(m["alerts"]) if m["alerts"] else "inspect")
        cv.putText(canvas, text, title, cv.FONT_HERSHEY_SIMPLEX, 0.51, (0, 0, 0), 3, cv.LINE_AA)
        cv.putText(canvas, text, title, cv.FONT_HERSHEY_SIMPLEX, 0.51, color, 1, cv.LINE_AA)
    return canvas


def _distort(raw):
    if "distortion" not in raw:
        return lambda uv: uv
    f = raw["f_px"]
    u, v = raw["principal"]
    K = np.array([[f, 0, u], [0, f, v], [0, 0, 1.0]], float)

    def original(uv):
        data = np.array(uv, float)
        if data.size == 0:
            return []
        xy = (data.reshape(-1, 2) - [u, v]) / f
        pts = np.column_stack([xy, np.ones(len(xy))])
        px = cv.projectPoints(pts, np.zeros(3), np.zeros(3), K, np.array(raw["distortion"], float))[0]
        return px.reshape(data.shape).tolist()

    return original


def run(src, dst, previous=None):
    spec = read(src)
    car = lens.validate_car(spec["car"])
    limits = policy(spec.get("limits", {}))
    check(spec.get("photos"), "Provide the original photos and two wheel seeds per view")
    issues = []
    for axle in ("front", "rear"):
        if car[axle].get("basis") not in ("measured", "calibrated") or "hub_offset" not in car[axle]:
            flag(
                issues,
                "APPROXIMATE_WHEEL",
                axle,
                "Confirm the loaded radius and the separate cap and outer lip planes before body alignment.",
                "REVIEW",
            )
    views = {}
    old = read(previous).get("views", {}) if previous else {}
    stamp = [
        file_id(Path(__file__).with_name(k + ".py"))
        for k in ("lens", "rimhint", "rim_samples", "photo_data", "calibration")
    ]
    reused = []
    for_comparison = {}
    draft = copy.deepcopy(spec)
    for name, raw in spec["photos"].items():
        valid_name(name)
        frame, w, h = load_image(raw, src.parent)
        check(frame is not None, "Missing source file " + name)
        im, correct = lens_correction(raw, frame, w, h)
        redistort = _distort(raw)
        check(raw.get("side") in (-1, 1), "Specify physical side on " + name)
        check(not raw.get("wheels"), "Do not replace manual wheel measurements. Supply wheel_seeds only.")
        seeds = raw["wheel_seeds"]
        check(
            len(seeds) == 2 and set(seeds) == {"front", "rear"}, "Provide front and rear near wheel seeds"
        )
        generated = draft["photos"][name]
        path = (src.parent / raw["image"]).resolve(strict=True)
        generated["image"] = str(path)
        generated.pop("wheel_seeds")
        generated["rim_review"] = dict(status="pending", source_sha256=file_id(path))
        generated["wheels"] = []
        local = []
        items = []
        for axle in ("front", "rear"):
            seed = seeds[axle]
            hint = seed["hint"]
            check(len(hint) == 3, "Use [x,y,apparent outer metal radius] for wheel seed")
            corrected = [*correct(hint[:2]), hint[2]]
            m = measure(im, corrected, seed.get("polarity", 1), seed.get("cap_mode", "assist"))
            m.update(axle=axle, seed=corrected)
            items.append(m)
            row = {k: seed[k] for k in ("steer_deg", "camber_deg") if k in seed}
            row.update(axle=axle, hub=m["hub"], rim=m["rim"])
            local.append(row)
            generated["wheels"].append(dict(row, hub=redistort(row["hub"]), rim=redistort(row["rim"])))
            for code in m["alerts"]:
                flag(
                    issues,
                    code,
                    name + "/" + axle,
                    "Inspect original metal edge, disk, lugs and occlusion. Remeasure ambiguous samples.",
                    "FAIL" if code == "NO_COHERENT_LIP" else "REVIEW",
                )
        data = dict(
            wheels=items, frame=raw.get("frame"), source_sha256=generated["rim_review"]["source_sha256"]
        )
        key = fingerprint([stamp, car, limits, raw, local, data["source_sha256"]])
        saved = old.get(name, {}).get("reuse", {})
        v = q = None
        if raw.get("mirrored"):
            flag(issues, "MIRRORED_INPUT", name, "Restore physical left and right before estimation.")
        if raw.get("frame") not in ("full", "calibrated") or (
            raw.get("frame") == "calibrated" and "principal" not in raw
        ):
            flag(
                issues,
                "CROP_UNKNOWN",
                name,
                "Confirm principal point and field of view before calibration.",
                "REVIEW",
            )
        if raw.get("steering") not in ("straight", "measured"):
            flag(issues, "STEERING_UNKNOWN", name, "Verify steering before camera use.", "REVIEW")
        if all(len(e["rim"]) >= 12 for e in local) and not raw.get("mirrored"):
            obs = {k: raw[k] for k in ("principal", "f_px", "side") if k in raw}
            v = lens.setup(car, dict(obs, wheels=local), w, h)
            try:
                if saved.get("key") == key and saved.get("digest") == fingerprint(
                    saved.get("values", {})
                ):
                    q = np.asarray(saved["values"]["q"], float)
                    fit = saved["values"]["fit"]
                    sense = saved["values"]["sensitivity"]
                    reused.append(name)
                else:
                    q, fit = lens.solve(car, v, False)
                    sense = trials(car, v, q)
                cache_values = dict(q=q, fit=fit, sensitivity=sense)
                data["reuse"] = dict(key=key, values=cache_values, digest=fingerprint(cache_values))
                cam = lens.inspect(name, v, q, issues, limits)
                data.update(provisional_camera=dict(cam, status="REVIEW"), fit=fit, sensitivity=sense)
                if (
                    (
                        raw.get("frame") == "full"
                        or (raw.get("frame") == "calibrated" and "principal" in raw)
                    )
                    and raw.get("variant")
                    and raw.get("steering") in ("straight", "measured")
                    and not any(m["alerts"] for m in items)
                    and fit["converged"]
                ):
                    for_comparison.setdefault(raw["variant"], {})[name] = (q, v)
                if (
                    not fit["converged"]
                    or fit["box_spread_px"] > limits["worst_px"]
                    or sense["failures"]
                    or sense["corner_max_px"] > limits["worst_px"]
                    or sense["focal_max_fraction"] > limits["max_focal_fraction"]
                ):
                    flag(
                        issues,
                        "WHEEL_SENSITIVE",
                        name,
                        "Add independent body ties or calibrated focal length. Inspect cap and metal thickness before trusting pose.",
                        "REVIEW",
                    )
            except (ValueError, np.linalg.LinAlgError) as exc:
                flag(
                    issues,
                    "WHEEL_SOLVE",
                    name,
                    "Verify axle order, physical side and rim sizes.",
                    reason=str(exc),
                )
        canvas = overlay(im, items, v, q)
        ok, payload = cv.imencode(".jpg", canvas, [cv.IMWRITE_JPEG_QUALITY, 96])
        check(ok, "Could not encode preview")
        with (dst / ("inspect_" + name + ".jpg")).open("xb") as f:
            f.write(payload.tobytes())
        views[name] = data
    flag(
        issues,
        "RIM_REVIEW",
        "draft.json",
        "Review the measured samples in each view. Independently verify or correct them on the originals before marking rim_review.status as verified. Then run photos with untouched body checks.",
        "REVIEW",
    )
    from rimdatum import compare

    datum = {tag: compare(car, group, issues) for tag, group in for_comparison.items()}
    out = dict(
        scope="Wheel observations only. Camera estimates cannot validate guides.",
        status=result(issues),
        datum=datum,
        reused_views=reused,
        source=file_id(src),
        issues=issues,
        views=views,
        preview="Corrected frame. Pink x seed, green or red plus disk, yellow real rim points, blue trial projection.",
    )
    write(dst / "draft.json", draft)
    write(dst / "report.json", out)
    return out
