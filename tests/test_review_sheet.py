"""A search for the same physical defect on two registered versions of a panel."""
from pathlib import Path
import json
import subprocess
import sys

import cv2 as cv
import numpy as np
import pytest

scripts = Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"
sys.path.insert(0, str(scripts))
from mesh_study import Study
from quality import read, write
from review_sheet import turnaround
from shape_view import Camera
import shape


D = dict(length=4140, width=1700, height=1400, wheelbase=2400, front=830,
         diameter=620, section=220, track=[1400, 1440])
SIDE = dict(ortho="side", size=[320, 200], origin=[160, 160], px_per_m=100,
            use="guide", features={"bumper": dict(edge="right", mark=[[238, 90], [238, 94], [238, 98]])})


def face(lo, hi, foot, head):
    return np.array([[[lo, 100, foot], [hi, 100, foot]], [[lo, 100, head], [hi, 100, head]]], float)


def parts(tmp_path, *, new=False, views=None, name="source"):
    src = tmp_path / (name + ".json")
    if not src.exists():
        write(src, dict(dimensions=D, views=views or {"Guide": SIDE}))
    s = Study(src)
    s.grid(face(-40, 100, 500, 900), [0, -1, 0], "Arch")
    s.grid(face(540, 780 if new else 750, 520 if new else 650, 820), [0, -1, 0], "Valance")
    return s


def job(tmp_path, label, s, *, previous=None, config=True, views=None):
    src, dst = tmp_path / (label + ".json"), tmp_path / label
    dst.mkdir()
    data = label + ".npz"
    np.savez(tmp_path / data, **s._packed())
    write(src, dict(geometry=data, dimensions=D, views=views if views is not None else {"Guide": SIDE},
                    sheet=config, storage="report"))
    shape.run(src, dst, None, previous=previous)
    return read(dst / "report.json")


def test_sharp_jump_zoom_and_before_after_crops_are_locked(tmp_path):
    a, b = parts(tmp_path), parts(tmp_path, new=True)
    first, second = tmp_path / "first", tmp_path / "second"
    info = a.review_sheet(first, width=320)
    assert not info["paired"]
    assert info["focus"]["reason"] == "transfer"
    assert info["focus"]["part"] == "Arch" and info["focus"]["other_part"] == "Valance"
    assert sorted(x.name for x in first.iterdir()) == ["projections.npz", "sheet.jpg", "sheet.json"]
    before = {p.name: p.read_bytes() for p in first.iterdir()}
    result = b.review_sheet(second, first, width=320, cache=False)
    assert before == {p.name: p.read_bytes() for p in first.iterdir()}
    assert result["paired"] and result["transfers"] == []
    assert result["recheck"]["index"] == 2 and result["recheck"]["recheck"] == pytest.approx(0)
    assert result["recheck"]["crop_xywh"] == info["focus"]["crop_xywh"]
    changes = result["views"]["Guide"]["change"]
    assert changes["gained"] > 0 and changes["lost"] == 0 and changes["peak_mm"] == pytest.approx(0)
    assert not (second / "projections.npz").exists()
    assert cv.imread(str(second / "sheet.jpg")).shape[1] == 1584
    with pytest.raises(ValueError, match="cache"):
        b.review_sheet(tmp_path / "third", second, width=320)
    with pytest.raises(FileExistsError):
        a.review_sheet(first)


def test_report_compact_and_cli_share_a_single_sheet(tmp_path):
    a = parts(tmp_path)
    np.savez(tmp_path / "before.npz", **a._packed())
    spec = tmp_path / "spec.json"
    write(spec, dict(geometry="before.npz", dimensions=D, views={"Guide": SIDE}, storage="report"))
    dst = tmp_path / "out"
    proc = subprocess.run([sys.executable, "-B", str(scripts / "car.py"), "shape", str(spec), str(dst),
                           "--sheet", "--compact"], capture_output=True, text=True)
    assert proc.returncode == 2, proc.stderr
    short = json.loads(proc.stdout)
    assert short["see"] == "sheet.jpg" and "FORM_SUPPORT_JUMP" in short["codes"]
    assert "Valance -> Arch" in short["first"][0] and "Guide/bumper #2" in short["first"][0]
    assert list(dst.glob("*.jpg")) == [dst / "sheet.jpg"]
    assert not (dst / "geometry.npz").exists()
    report = read(dst / "report.json")
    assert report["sheet"]["focus"]["index"] == 2 and not report["brief"]["finished"]


@pytest.mark.parametrize("problem", ["dimensions", "mask", "resolution", "cache", "order", "marks"])
def test_rejects_changed_evidence_or_projection_cache(tmp_path, problem):
    views = {"Guide": SIDE, "Plan": dict(SIDE, ortho="top", features={})}
    s = parts(tmp_path, views=views)
    mask = dict(polygon=[[170, 66], [240, 66], [240, 100], [170, 100]])
    first = tmp_path / "first"
    settings = dict(width=320, masks={"Guide": mask})
    s.review_sheet(first, **settings)
    if problem == "mask":
        mask["polygon"][0][0] += 10
    elif problem == "resolution":
        settings["width"] = 440
    elif problem == "cache":
        p = first / "projections.npz"
        p.write_bytes(p.read_bytes()[:-4])
    elif problem == "order":
        settings["views"] = ["Plan", "Guide"]
    elif problem == "dimensions":
        s._dimensions = dict(s._dimensions, width=1900)
    else:
        s._views["Guide"]["features"]["bumper"]["mark"][0][0] -= 1
    with pytest.raises(ValueError, match="changed|cache"):
        s.review_sheet(tmp_path / "after", first, **settings)


def test_study_only_admits_the_guides_and_has_no_held_mark_side_effect(tmp_path):
    secret = dict(SIDE, ortho="right", use="check", features={"secret": {"malformed": True}})
    s = parts(tmp_path, views={"G": SIDE, "Hidden": secret})
    info = s.review_sheet(tmp_path / "ok")
    assert list(info["views"]) == ["G"] and "Hidden" not in json.dumps(info)
    with pytest.raises(ValueError, match="sheet.use"):
        s.review_sheet(tmp_path / "bad", views=["Hidden"])
    with pytest.raises(ValueError, match="selected"):
        s.review_sheet(tmp_path / "bad2", masks={"Hidden": "no.png"})


def test_explicit_verification_sheet_is_separate_from_guides(tmp_path):
    views = {"G": SIDE, "H": dict(SIDE, ortho="right", use="check")}
    model = parts(tmp_path)
    guide = job(tmp_path, "guides", model, views=views)
    held = job(tmp_path, "verify", model, config=dict(use="check"), views=views)
    assert guide["sheet"]["views"] == ["G"] and held["sheet"]["views"] == ["H"]
    assert held["scores"] == guide["scores"]
    with pytest.raises(ValueError, match="sheet.use"):
        job(tmp_path, "only", model, views=dict(H=views["H"]))


def test_synthetic_cameras_frame_the_fixed_vehicle_box(tmp_path):
    views = turnaround(D)
    assert list(views) == ["Front", "Three quarter", "Side", "Rear"]
    xyz = (np.indices((2, 2, 2)).reshape(3, -1).T - .5) * [D["length"], D["width"], D["height"]]
    xyz += [(D["length"] - D["wheelbase"]) / 2 - D["front"], 0, D["height"] / 2]
    for spec in views.values():
        cam = Camera(spec, D)
        uv, _ = cam.project(xyz)
        assert (uv > 0).all() and (uv < cam.size).all()
    result = job(tmp_path, "drawing", parts(tmp_path), views={})
    assert result["sheet"]["views"] == list(views)
    assert result["status"] == "REVIEW" and not result["brief"]["measured"]


def test_confirmed_mask_can_worsen_even_when_the_contour_mark_improves(tmp_path):
    a, b = parts(tmp_path), parts(tmp_path, new=True)
    frame = np.zeros((200, 320), "uint8")
    frame[78:96, 214:236] = 255
    frame[70:111, 156:171] = 255
    assert cv.imwrite(str(tmp_path / "mask.png"), frame)
    cfg = dict(width=320, masks=dict(Guide="mask.png"))
    first = job(tmp_path, "base", a, config=cfg)
    second = job(tmp_path, "edited", b, previous=tmp_path / "base", config=cfg)
    assert second["scores"]["guide"]["p95"] < first["scores"]["guide"]["p95"]
    assert "FORM_MASK_WORSE" in {i["code"] for i in second["issues"]}
    assert read(tmp_path / "edited/sheet.json")["mask_worse"] == ["Guide"]


def test_automatic_mask_never_overrules_measured_feature_or_becomes_a_verdict(tmp_path):
    image = np.full((200, 320, 3), 30, np.uint8)
    image[50:130, 44:118] = 205  # A clear but completely unrelated bright object.
    assert cv.imwrite(str(tmp_path / "scan.png"), image)
    views = {"Guide": dict(SIDE, image="scan.png")}
    options = dict(width=320, masks={"Guide": dict(box=[20, 25, 130, 150], keep=[[66, 80]])})
    job(tmp_path, "auto", parts(tmp_path), views=views, config=options)
    second = job(tmp_path, "auto2", parts(tmp_path, new=True), views=views, config=options,
                 previous=tmp_path / "auto")
    record = read(tmp_path / "auto2/sheet.json")
    assert record["unverified_masks"] == ["Guide"] and not record["mask_worse"]
    assert record["focus"]["reason"] == "mark"
    assert "FORM_MASK_UNCHECKED" in {i["code"] for i in second["issues"]}
    assert second["status"] != "PASS"


def test_previous_without_a_sheet_explains_which_input_is_needed(tmp_path):
    with pytest.raises(ValueError, match="--sheet"):
        parts(tmp_path).review_sheet(tmp_path / "dst", tmp_path / "ordinary")


def test_a_renamed_held_photo_cannot_be_a_guide_mask(tmp_path):
    photo = np.zeros((200, 320), np.uint8)
    photo[78:96, 214:236] = 255
    assert cv.imwrite(str(tmp_path / "check.png"), photo)
    (tmp_path / "renamed.png").write_bytes((tmp_path / "check.png").read_bytes())
    views = dict(Guide=SIDE, Hidden=dict(SIDE, use="check", ortho="right", image="check.png"))
    s = parts(tmp_path, views=views)
    masks = {"Guide": "renamed.png"}
    with pytest.raises(ValueError, match="mask.*opposite"):
        s.review_sheet(tmp_path / "study-mask", masks=masks)
    with pytest.raises(ValueError, match="mask.*opposite"):
        job(tmp_path, "cli-mask", s, views=views, config=dict(masks=masks))
    assert not list(tmp_path.rglob("sheet.jpg"))


def test_mask_and_raster_share_the_rounded_vertical_pixel_scale(tmp_path):
    plan = dict(ortho="top", origin=[0, 0], size=[1280, 720], px_per_m=1000, features={})
    write(tmp_path / "ref.json", dict(views={"P": plan}, dimensions=D))
    mask = np.zeros((720, 1280), np.uint8)
    mask[128:543, 128:1152] = 255
    assert cv.imwrite(str(tmp_path / "ref.png"), mask)
    s = Study(tmp_path / "ref.json")
    # The intended rectangle spans these pixel centres, with boundaries half a pixel outside.
    panel = np.array([[[127.5, -127.5, 0], [1151.5, -127.5, 0]],
                      [[127.5, -542.5, 0], [1151.5, -542.5, 0]]])
    s.grid(panel, [0, 0, 1], name="Skin")
    output = s.review_sheet(tmp_path / "compare", width=360, masks={"P": "ref.png"})
    assert output["views"]["P"]["size"] == [360, 202]
    assert output["views"]["P"]["mask"]["iou"] == 1


def test_recheck_annotation_names_the_new_error_after_a_miss(tmp_path, monkeypatch):
    import review_sheet
    saved = []
    original = review_sheet._text
    def record(image, message, *args, **kwargs):
        saved.append(message)
        return original(image, message, *args, **kwargs)
    monkeypatch.setattr(review_sheet, "_text", record)
    view = dict(SIDE, features={"extra": dict(edge="right", mark=[[238, 102]], parts="Valance")})
    base = parts(tmp_path, views={"Guide": view})
    base.review_sheet(tmp_path / "first", width=320)
    second = parts(tmp_path, new=True)
    report = second.review_sheet(tmp_path / "second", tmp_path / "first", width=320)
    assert report["recheck"]["recheck"] == pytest.approx(0)
    assert any("missing -> 0.00" in msg for msg in saved if "PRIOR CROP" in msg)


def test_sheet_priorities_and_short_scores_stay_with_displayed_views(tmp_path):
    # A real combined case used P1 and P3 on the sheet but recommended a P4 fix.
    # Include slashes to catch code that guesses which view a formatted location names.
    import car
    front = dict(SIDE, features={"tip": dict(edge="right", mark=[[235, 88]], mm=1)})
    other = dict(SIDE, features={"bad": dict(edge="right", mark=[[2, 88]])})
    hidden = dict(other, use="check", ortho="right", features={"tail": dict(edge="left", mark=[[85, 88]], mm=1)})
    views = {"guide": front, "guide/bad": other, "secret/held": hidden}
    model = parts(tmp_path)
    first = job(tmp_path, "mixed", model, views=views, config=dict(views=["guide"]))
    assert first["brief"]["first"][0].startswith("guide/tip ")
    assert first["brief"]["measured"] == 1
    assert list(first["brief"]["profile"]) == ["guide"]
    assert first["scores"]["guide"]["n"] == 2 and first["scores"]["check"]["n"] == 1
    second = job(tmp_path, "changed", parts(tmp_path, new=True), views=views,
                 config=dict(views=["guide"]), previous=tmp_path / "mixed")
    assert any(i["where"].startswith("secret/held/") and i["code"] == "FORM_REGRESSION" for i in second["issues"])
    short = car.compact(dict(tool="shape", brief=second["brief"], status=second["status"]))
    assert short["measured"] == 1 and short["profile"]["guide"]["n"] == 1
    assert short["sheet_scope"] == {"use": "guide", "shown": 1, "unshown": 2}
    assert "secret" not in json.dumps(short) and "guide/bad" not in json.dumps(short)
    assert all(item.startswith("guide/tip ") for item in short["first"])
    assert short["status"] == second["status"] == "FAIL"
    verify = job(tmp_path, "heldcheck", model, views=views, config=dict(use="check"))
    assert list(verify["brief"]["profile"]) == ["check"]
    assert verify["brief"]["first"][0].startswith("secret/held/tail ")


@pytest.mark.parametrize("config", [dict(width=2), dict(limit_mm=float("nan")), dict(cache="yes"),
                                    dict(views=["Guide", "Guide"]), dict(use="mixed"), dict(surprise=True)])
def test_invalid_options_do_not_create_a_board(tmp_path, config):
    import review_sheet

    model = parts(tmp_path)
    with pytest.raises(ValueError):
        review_sheet.options(config, model._guides({"Guide"}, features=True))
