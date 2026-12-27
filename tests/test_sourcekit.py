"""Synthetic references and photo marking. No downloads, weights or Blender required."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageFile
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import photo_trace
import sourcekit
from quality import file_id, read


def job(root, tag, spec, run=sourcekit.run, **options):
    src, dst = root / f"{tag}.json", root / tag
    src.write_text(json.dumps(spec), encoding="utf8")
    dst.mkdir()
    return run(src, dst, **options)


def photo(root, k, value, **fields):
    Image.new("RGB", (128, 64), (value, 30, 50)).save(root / (k + ".png"))
    return dict(path=k + ".png", **fields)


def test_offline_and_missing_check(tmp_path, monkeypatch):
    monkeypatch.setattr(sourcekit, "download", lambda *args: pytest.fail("attempted network"))
    photos = dict(A=photo(tmp_path, "a", 32), B=dict(commons="Example file.jpg", role="check"))
    spec = dict(model="test", photos=photos)
    info = job(tmp_path, "first", spec)
    assert info["status"] == "REVIEW"
    assert {i["code"] for i in info["issues"]} == {"REFERENCE_OFFLINE", "MISSING_CHECK"}
    assert not (tmp_path / "first/originals").exists()
    del photos["B"]
    assert job(tmp_path, "second", spec)["issues"][0]["code"] == "MISSING_CHECK"
    photos["B"] = dict(commons="../invalid.png")
    with pytest.raises(ValueError):
        job(tmp_path, "unsafe", spec)


def test_legacy_sibling_cache_offline(tmp_path, monkeypatch):
    monkeypatch.setattr(sourcekit, "download", lambda *args: pytest.fail("attempted network"))
    seed = tmp_path / "seed"
    (seed / "originals").mkdir(parents=True)
    photo(seed / "originals", "A", 40)
    asset = seed / "originals/A.png"
    entry = dict(path="originals/A.png", source=sourcekit.commons("Sample.png")[1], sha256=file_id(asset))
    (seed / "catalog.json").write_text(json.dumps(dict(photos={"A": entry})))
    spec = dict(model="test", photos=dict(A=dict(commons="Sample.png", role="detail")))
    for tag in ("a", "b"):
        job(tmp_path, tag, spec, previous=seed)
        seed = tmp_path / tag
        assert read(seed / "catalog.json")["photos"]["A"]["path"] == "../seed/originals/A.png"
        assert not (seed / "originals").exists()
    asset.write_bytes(b"damaged")
    info = job(tmp_path, "bad", spec, previous=seed)
    assert info["issues"][0]["code"] == "REFERENCE_OFFLINE" and not (tmp_path / "bad/sheet-01.jpg").exists()


def test_shape_only_and_no_held_pixels(tmp_path):
    photos = dict(A=photo(tmp_path, "a", 35, view="side"), B=photo(tmp_path, "b", 230, role="check"),
                  C=photo(tmp_path, "c", 60, view="open"), D=photo(tmp_path, "d", 70, series="other"),
                  E=dict(path="missing.jpg", role="skip"), F=dict(path="a.png"))
    spec = dict(model="test", series="series", photos=photos,
                maps=dict(backends=["v2"], weights={"v2": "absent.onnx"}))
    report = job(tmp_path, "run", spec)
    dst = tmp_path / "run"
    assert {i["code"] for i in report["issues"]} == {"DUPLICATE_REFERENCE", "DIFFERENT_SERIES", "MAP_WEIGHTS_MISSING"}
    assert read(dst / "inputs.json")["images"] == {"A": "../a.png"}
    assert read(dst / "checks.json")["images"] == {"B": "../b.png"}
    assert read(dst / "v2.json")["select"] == ["A"]
    assert list(read(dst / "v2.json")["images"]) == ["A"]
    assert {p.name for p in (dst / "gray").iterdir()} == {"A.png"}
    assert "open" not in report["missing"] and "side" not in report["missing"]
    with Image.open(dst / "sheet-01.jpg") as board:
        assert board.getpixel((507, 80))[0] == pytest.approx(60, abs=4)
    for name in ("B", "C", "D", "E", "F"):
        spec["maps"]["select"] = [name]
        with pytest.raises(ValueError, match="active shape"):
            job(tmp_path, "wrong" + name, spec)


@pytest.mark.parametrize("role", ["shape", "detail", "open", "check"])
def test_duplicate_check_rejected_even_if_recoded(tmp_path, role):
    photos = dict(A=photo(tmp_path, "a", 90, role="check"), B=dict(path="b.png", role=role))
    with Image.open(tmp_path / "a.png") as im:
        if role in ("detail", "open"):
            im.putpixel((17, 31), (20, 30, 40))
        im.save(tmp_path / "b.png", compress_level=1)
    assert file_id(tmp_path / "a.png") != file_id(tmp_path / "b.png")
    with pytest.raises(ValueError, match="check"):
        job(tmp_path, "dup", dict(model="test", photos=photos))


@pytest.mark.parametrize("bad", [
    dict(maps={"typo": True}), dict(maps={"width": 504}), dict(maps={"backends": ["v2"], "threads": True}),
    dict(maps={"backends": ["v2"], "weights": {"other": "a"}}), dict(maps={"backends": ["da3"], "select": ["gone"]}),
    dict(maps={"backends": ["da3"], "show": "gone"}), dict(want=[[]]), dict(want=["side", "side"]),
    dict(photos={"A": dict(path="x", sha256="")}), dict(photos={"A": dict(path="x", role=[])}),
])
def test_invalid_even_without_usable_photos(tmp_path, bad):
    with pytest.raises(ValueError):
        job(tmp_path, "reject", dict(model="test", **bad))


def test_warm_pages_and_cache_damage(tmp_path, monkeypatch):
    photos = {f"x{i}": photo(tmp_path, f"x{i}", i * 12, role="detail") for i in range(13)}
    photos["x0"]["role"] = "shape"
    photos["held"] = photo(tmp_path, "held", 255, role="check")
    spec = dict(model="test", photos=photos)
    job(tmp_path, "a", spec)
    a, b = tmp_path / "a", tmp_path / "b"
    opened = []
    original = ImageFile.ImageFile.load

    def watch(im, *args, **kwargs):
        if getattr(im, "filename", None) and im.tile and Path(im.filename).resolve().parent == tmp_path.resolve():
            opened.append(Path(im.filename).name)
        return original(im, *args, **kwargs)

    monkeypatch.setattr(ImageFile.ImageFile, "load", watch)
    job(tmp_path, "b", spec, previous=a)
    assert not opened and not (b / "gray").exists()
    assert file_id(a / "sheet-01.jpg") == file_id(b / "sheet-01.jpg")
    assert read(b / "catalog.json")["photos"]["x0"]["gray"] == "../a/gray/x0.png"
    # A bad page must be rebuilt independently. Never forward bytes from a damaged file.
    (b / "sheet-02.jpg").write_bytes(b"not a sheet")
    (a / "gray/x0.png").write_bytes(b"damaged")
    job(tmp_path, "c", spec, previous=b)
    c = tmp_path / "c"
    assert set(opened) == {"x0.png", "x12.png"}
    assert file_id(c / "sheet-02.jpg") == file_id(a / "sheet-02.jpg")
    assert (c / "gray/x0.png").is_file()
    photos["x12"]["role"] = "check"
    job(tmp_path, "d", spec, previous=c)
    assert not (tmp_path / "d/sheet-02.jpg").exists()
    assert read(tmp_path / "d/checks.json")["images"]["x12"] == "../x12.png"


def test_malformed_cache_and_source_change(tmp_path):
    photos = dict(A=photo(tmp_path, "a", 20), B=photo(tmp_path, "b", 225, role="check"))
    spec = dict(model="test", photos=photos)
    job(tmp_path, "a", spec)
    a = tmp_path / "a"
    for pointer in ("../../outside/gray/A.png", "../a/../a/gray/A.png", "/abs/gray/A.png", r"..\a\gray\A.png"):
        with pytest.raises(ValueError):
            sourcekit.cached_path(a, pointer, "gray", "A.png")
    (a / "catalog.json").write_text("bad JSON")
    job(tmp_path, "b", spec, previous=a)
    assert (tmp_path / "b/gray/A.png").is_file()
    photo(tmp_path, "a", 225)
    with pytest.raises(ValueError, match="check"):
        job(tmp_path, "c", spec, previous=tmp_path / "b")


def test_map_reuse_rejects_redirected_sheet(tmp_path, monkeypatch):
    import photo_cues

    class Synthetic:
        backend, device = "v2", "cpu"

        def __call__(self, views, poses):
            return [dict(disparity=np.indices(v.shape[:2])[1]) for v in views]

    real_run = photo_cues.run
    monkeypatch.setattr(photo_cues, "run", lambda src, dst: real_run(src, dst, Synthetic()))
    photos = dict(A=photo(tmp_path, "a", 30), B=photo(tmp_path, "b", 180, role="check"))
    (tmp_path / "mock").touch()
    spec = dict(model="test", photos=photos, maps=dict(backends=["v2"], width=252, weights={"v2": "mock"}))
    job(tmp_path, "first", spec)
    first = tmp_path / "first"
    spec["maps"]["weights"]["v2"] = "unavailable"
    assert job(tmp_path, "again", spec, previous=first)["brief"]["maps"] == {"v2": "reused"}
    path = first / "v2/report.json"
    report, catalog = read(path), read(first / "catalog.json")
    report["views"]["A"]["sheet"] = "../../b.png"
    path.write_text(json.dumps(report))
    catalog["maps"]["v2"]["files"]["report.json"] = file_id(path)
    (first / "catalog.json").write_text(json.dumps(catalog))
    info = job(tmp_path, "blocked", spec, previous=first)
    assert info["brief"]["maps"] == {} and info["issues"][0]["code"] == "MAP_WEIGHTS_MISSING"


def test_refine_contrast_ambiguity_and_manual():
    gray = np.full((52, 96), 25, np.uint8)
    gray[:, 40:44] = 220
    p = [[41.5, 25]]
    for edge, data, seed, axis in [("left", gray, p, 0), ("down", gray.T, [[25, 41.5]], 1)]:
        for contrast, expected in [("lighter", 39.5), ("darker", 43.5)]:
            out, why = photo_trace.refine(data, seed, edge, 12, contrast)
            assert why == ["candidate"] and out[0, axis] == pytest.approx(expected, abs=.3)
            assert out[0, 1-axis] == 25
        for radius, reason in [(12, "ambiguous"), (0, "manual")]:
            out, why = photo_trace.refine(data, seed, edge, radius)
            assert why == [reason] and np.array_equal(out, seed)
    assert photo_trace.refine(gray, [[12, 25]], "right", 8)[1] == ["weak"]


def marked(root):
    return dict(image=photo(root, "photo", 90)["path"], marked_size=[64, 32],
                features=dict(roof=dict(edge="up", mark=[[0, 0], [24, 15], [63, 31]], radius=0)))


def test_mark_uncropped_pixel_centres_and_manual(tmp_path):
    v = marked(tmp_path)
    check = dict(v, image=photo(tmp_path, "held", 150)["path"], use="check")
    report = job(tmp_path, "m", dict(views=dict(side=v, back=check)), photo_trace.run)
    assert report["brief"]["look_at"] == ["trace-01.jpg"] and not (tmp_path / "m/trace-02.jpg").exists()
    assert all(row["reason"] == "manual" for row in report["marks"])
    view = read(tmp_path / "m/proposed.json")["views"]["side"]
    assert view["size"] == [128, 64] and "marked_size" not in view
    assert view["features"]["roof"] == dict(edge="up", mark=[[.5, .5], [48.5, 30.5], [126.5, 62.5]])
    assert view["sha256"] == file_id(tmp_path / "photo.png")


def test_mark_hides_recoded_check_before_drawing(tmp_path):
    v = marked(tmp_path)
    with Image.open(tmp_path / "photo.png") as im:
        im.save(tmp_path / "other.png", compress_level=1)
    with pytest.raises(ValueError, match="check"):
        job(tmp_path, "m", dict(views=dict(side=v, hold=dict(v, image="other.png", use="check"))), photo_trace.run)
    assert not list((tmp_path / "m").glob("trace*"))


def test_no_drift_in_manual_or_uncertain_marks(tmp_path):
    v = marked(tmp_path)
    del v["marked_size"]
    point = [60.1234567, 28.5432123]
    v["features"] = {str(r): dict(edge="up", radius=r, mark=[point]) for r in (0, 8)}
    info = job(tmp_path, "m", dict(views=dict(side=v)), photo_trace.run)
    assert [m["reason"] for m in info["marks"]] == ["manual", "weak"]
    assert all(m["proposal"] == m["original"] == point for m in info["marks"])


@pytest.mark.parametrize("bad", [
    {"marked_size": [60, 25]}, {"marked_size": ["64", 32]}, {"size": [127, 64]}, {"use": "bad"},
    {"sha256": ""}, {"features": {}}, {"other": True}, {"features": {"x": {"edge": "up", "mark": [[1, 1]], "radiu": 1}}},
])
def test_bad_mark_view(tmp_path, bad):
    with pytest.raises(ValueError):
        job(tmp_path, "m", dict(views={"A": {**marked(tmp_path), **bad}}), photo_trace.run)


@pytest.mark.parametrize("bad", [
    dict(mark=[[-.1, 1]]), dict(mark=[[True, 1]]), dict(mark=[[64, 1]]), dict(contrast="bright"),
    dict(radius=True), dict(radius=129), dict(edge="diagonal"), dict(importance=0), dict(per_1000=-1),
])
def test_bad_mark_feature(tmp_path, bad):
    v = marked(tmp_path)
    v["features"]["roof"].update(bad)
    with pytest.raises(ValueError):
        job(tmp_path, "m", dict(views={"A": v}), photo_trace.run)
