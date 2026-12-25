"""Adverse checks for the early draft and comparable metrics. Synthetic data only."""

from pathlib import Path
from copy import deepcopy
import sys
import numpy as np
import cv2 as cv
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"))
from quality import read, file_id
from photo_frames import active_frame, descriptor, match
from photo_preflight import normalize
from view_progress import describe, compare, report_views
from first_pass import named_paths
from rig import make
import intake


def pixels(seed=16):
    # Nonperiodic planar illustration with asymmetric interior markers.
    rng = np.random.default_rng(seed)
    image = np.full((650, 1100, 3), 95, np.uint8)
    for x, y, r in rng.integers([0, 0, 3], [1100, 650, 24], size=(650, 3)):
        cv.circle(image, (x, y), int(r), rng.integers(10, 230, size=3).tolist(), -1, cv.LINE_AA)
    return image


def codes(items):
    return {i["code"] for i in items}


def test_original_raster_and_explicit_display_crop(tmp_path):
    from photo_preflight import expand_marks

    v = dict(
        A=dict(size=[1400, 1000], crops=dict(window=dict(xyxy=[100, 220, 900, 620], size=[400, 200])))
    )
    issues = []
    p = expand_marks(
        dict(A=dict(direct=dict(crop="window", xy=[25, 50]), opposite=[510, 510])), v, issues, "hood"
    )
    assert not issues and p == {"A": [150.0, 320.0], "A~": [510, 510]}
    expand_marks(dict(A=dict(crop="wrong", xy=[10, 20])), v, issues, "hood")
    assert codes(issues) == {"CROP_TRANSFORM"}
    cv.imencode(".png", pixels())[1].tofile(tmp_path / "test.png")
    v["A"].update(image="test.png", registration="landmarks")
    _, problems = normalize(dict(photos=v), tmp_path, "firstpass")
    assert "RASTER_SIZE" in codes(problems)


def test_cabin_cannot_be_accepted_by_exterior_preflight(tmp_path):
    _, issues = normalize(dict(mode="cabin"), tmp_path)
    assert codes(issues) == {"CABIN_PREFLIGHT"}


def test_cover_margin_wont_calibrate(tmp_path):
    src = pixels()
    page = np.full((1790, 1360, 3), 255, np.uint8)
    page[416:1698, 87:1274] = cv.resize(src, (1187, 1282))
    cv.putText(page, "CATALOG", (95, 118), 0, 1.3, (19, 20, 21), 2)
    assert active_frame(page)["xyxy"] == [87, 416, 1274, 1698]
    assert active_frame(page)["offset_px"] == [0.5, 162.0]
    a = tmp_path / "pictures"
    a.mkdir()
    cv.imwrite(str(a / "cover.png"), page)
    out = tmp_path / "start"
    out.mkdir()
    report = intake.run(a, out)
    assert "PAGE_INSET" in codes(report["issues"])
    camera = read(out / "cameras-draft.json")["photos"]["V001"]
    assert camera["frame"] == "unknown" and "principal" not in camera
    assert camera["source_sha256"] == file_id(a / "cover.png")
    assert active_frame(src) is None
    assert active_frame(np.full_like(page, 255)) is None


def test_repeated_coverage():
    # A logo pasted in two different images cannot establish a repeated exposure.
    a = pixels()
    b = pixels(45)
    b[40:110, 35:240] = a[40:110, 35:240]
    assert match(descriptor(a, None), descriptor(b, None), [1100, 650], [1100, 650]) is None


@pytest.mark.parametrize("flipped", [True, False])
def test_scaled_cropped_view(flipped):
    im = pixels()
    a = descriptor(im, None)
    b = cv.resize(im[50:610, 80:1020], (470, 280), interpolation=cv.INTER_AREA)
    if flipped:
        b = cv.flip(b, 1)
    m = match(a, descriptor(b, None), [1100, 650], [470, 280])
    assert m and m["mirrored"] is flipped
    assert abs(m["scale"] - 0.5) < 0.004 and m["inliers"] > 45
    assert (
        np.linalg.norm(np.array(m["from_reference"]) @ [140, 150, 1] - [440 if flipped else 30, 50]) < 1.5
    )


def test_refresh_ids_and_group(tmp_path):
    p = tmp_path / "images"
    p.mkdir()
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    a = pixels()
    cv.imwrite(str(p / "Z.png"), a)
    intake.run(p, first)
    cv.imwrite(str(p / "A.png"), cv.resize(a[50:610, 80:1020], (470, 280)))
    r = intake.run(p, second, first / "lineplan.json")
    rows = read(second / "cameras-draft.json")["photos"]
    assert rows["V001"]["image"].endswith("Z.png")
    assert rows["V002"]["detail_of"] == "V001" and r["brief"]["same_exposure"] == 1
    assert rows["V001"]["exposure_id"] == rows["V002"]["exposure_id"]
    assert "REPEATED_EXPOSURE" in codes(normalize(read(second / "cameras-draft.json"), second)[1])


def test_coordinate_errors_reported_together():
    case, _ = make()
    for k in ("t0", "t1", "c0", "c1"):
        case["tracks"][k]["observations"]["ForeP"] = [None, [210, 180]]
    case["tracks"]["c2"]["observations"]["ForeP"] = [10000, 53]
    case["photos"]["ForeP"]["wheels"][0]["rim"][2] = [12.0]
    _, issues = normalize(case, Path("."))
    paths = {i["where"] for i in issues}
    assert {"tracks." + k + ".observations.ForeP" for k in ("t0", "t1", "c0", "c1", "c2")} <= paths
    assert "photos.ForeP.wheels[0].rim[2]" in paths
    assert {"WHEEL_PIXELS", "PIXEL_SHAPE", "PIXEL_BOUNDS"} <= codes(issues)


def test_hidden_physical_side():
    case, _ = make()
    case["tracks"]["t0"]["observations"]["ForeP"] = {"opposite": [105.0, 221.0]}
    data, issues = normalize(case, Path("."))
    assert not issues and data["tracks"]["t0"]["observations"]["ForeP~"] == [105, 221]
    assert "ForeP" not in data["tracks"]["t0"]["observations"]
    case["tracks"]["t0"]["observations"]["ForeP"] = [None, [105.0, 221.0]]
    case["pair_order"] = "direct_opposite"
    other, issues = normalize(case, Path("."))
    assert not issues and other["tracks"] == data["tracks"]
    case["tracks"]["t0"]["observations"]["ForeP~"] = [14, 60]
    assert "DUPLICATE_SIDE" in codes(normalize(case, Path("."))[1])


def test_local_trim_conflict():
    case, _ = make()
    case["target_parts"] = {"arch": "narrow"}
    for view in case["photos"].values():
        view["parts"] = {"arch": "narrow"}
    case["photos"]["ForeP"]["parts"]["arch"] = "wide"
    case["tracks"]["t0"].update(part="arch")
    _, issues = normalize(case, Path("."))
    assert [(r["where"], r["code"]) for r in issues] == [
        ("tracks.t0.observations.ForeP", "PART_CONFLICT")
    ]
    case["photos"]["ForeP"]["parts"]["arch"] = "narrow"
    assert not normalize(case, Path("."))[1]


def test_never_reclassify_rim_review():
    case, _ = make()
    case["photos"]["ForeP"]["rim_review"] = dict(status="inspected")
    new, issues = normalize(case, Path("."))
    assert "RIM_UNVERIFIED" in codes(issues)
    assert new["photos"]["ForeP"]["rim_review"]["status"] == "inspected"


def test_skip_reserved_points_and_open_the_gap():
    case, _ = make()
    case["draft_paths"] = [
        dict(
            id="Belt",
            family="side_glass",
            type="glass",
            source="survey",
            points=["t0", "t1", "c1", "t2", "t3"],
        )
    ]
    issues = []
    rows = named_paths(case, case["tracks"], case["photos"], issues)
    assert len(rows) == 2 and all(len(r["marks"]) == 2 for r in rows)
    assert "DRAFT_BREAK" in codes(issues)
    assert all(case["tracks"]["c1"]["observations"] not in r["marks"] for r in rows)


def scaled(s=1.0, rms=4.8176):
    view = dict(
        exposure_id="native", body_xyxy=[34, 32, 34 + 1000 * s, 32 + 400 * s], registration="wheels"
    )
    if s != 1.0:
        view.update(registration_hint=dict(from_reference=[[s, 0, 14], [0, s, 17]]))
    camera = dict(
        check_samples=[
            dict(
                id="test" + str(i),
                xy=[(i + 1) * 150 * s + (14 if s != 1.0 else 0), 200 * s + (17 if s != 1.0 else 0)],
                error_px=rms * s,
            )
            for i in range(5)
        ]
    )
    return view, camera, "native" if s == 1.0 else "export"


def test_reference_pixels_across_resize():
    p, q = describe(*scaled()), describe(*scaled(0.4525))
    assert q["raw_rms_px"] == pytest.approx(2.18, abs=0.01)
    assert q["reference_rms_px"] == pytest.approx(p["reference_rms_px"])
    assert q["rms_per_1000"] == pytest.approx(p["rms_per_1000"])
    cmp = compare({"Old": p}, {"Small": q})
    assert cmp["views"]["Small"]["status"] == "STABLE" and not cmp["removed"]


@pytest.mark.parametrize("change", ["lost", "relabel", "reclick", "extra", "nonuniform", "ambiguous"])
def test_no_false_gain(change):
    a = describe(*scaled())
    data, cam, h = scaled(0.5, 1.0)
    if change == "lost":
        cam["check_samples"].pop()
    if change == "relabel":
        cam["check_samples"][0]["id"] = "moved"
    if change == "reclick":
        cam["check_samples"][0]["xy"][1] += 5.0
    if change == "extra":
        cam["check_samples"].append(dict(id="test9", xy=[100, 100], error_px=0.1))
    if change == "nonuniform":
        data["registration_hint"]["from_reference"][1][1] = 0.8
    if change == "ambiguous":
        del data["registration_hint"]
    d = compare({"old": a}, {"new": describe(data, cam, h)})
    assert d["views"]["new"]["status"] in {"CHECK_SET_CHANGED", "NO_COMMON_FRAME"}


def test_no_small_frame_pass():
    raw, cam, h = scaled(0.4525)
    pose = dict(cameras={"b": cam}, limits=dict(check_px=4, worst_px=8))
    issues = []
    report_views(dict(photos={"b": raw}), pose, {"b": h}, {}, issues)
    assert pose["status"] == "REVIEW" and "REFERENCE_SCALE_MISS" in codes(issues)


def test_no_invented_vehicle_span():
    raw, cam, h = scaled()
    raw.pop("body_xyxy")
    assert describe(raw, cam, h)["rms_per_1000"] is None
    raw.update(side=1, wheels=[dict(hub=[180, 200]), dict(hub=[690, 200])])
    assert describe(raw, cam, h)["span_basis"] == "near_hub_span"
    assert describe(raw, cam, h)["span_px"] == 510


def test_view_tradeoff():
    old = describe(*scaled())
    later = describe(*scaled(1, 2.0))
    second = deepcopy(old)
    second["exposure"] = "second"
    worse = describe(*scaled(1, 7.0))
    worse["exposure"] = "second"
    cmp = compare({"a": old, "b": second}, {"a": later, "b": worse})
    assert cmp["counts"] == {"BETTER": 1, "WORSE": 1}


def test_a_plain_picture_has_nothing_to_match():
    """Whichever way OpenCV says that it found nothing"""
    for shade in (0, 128, 255):
        plain = descriptor(np.full((400, 600, 3), shade, np.uint8), None)
        assert plain.shape == (0, 130) and match(plain, plain, [600, 400], [600, 400]) is None
