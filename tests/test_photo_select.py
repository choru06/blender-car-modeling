"""Offline selection and handoff using only synthetic photographs."""

from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import photo_cues
import sourcekit
from quality import read, write


def picture():
    im = Image.new("RGB", (600, 400), (166, 178, 197))
    pen = ImageDraw.Draw(im)
    pen.polygon([(40, 270), (80, 190), (190, 160), (280, 80), (490, 80), (550, 270)], (35, 64, 98))
    for x in (130, 450):
        pen.ellipse((x - 40, 230, x + 40, 310), fill=(20, 20, 20))
    return im


def scan(home, spec, dest="index"):
    write(home / (dest + ".json"), spec)
    (home / dest).mkdir()
    return photo_cues.run(home / (dest + ".json"), home / dest)


def test_resize_recompression_local_change_and_map_handoff(tmp_path):
    im = picture()
    im.save(tmp_path / "orig.png")
    im.resize((330, 220)).save(tmp_path / "copy.jpg", quality=58)
    im.save(tmp_path / "same.png")
    ImageDraw.Draw(im).rectangle((235, 125, 297, 162), fill="white")
    im.save(tmp_path / "changed.png")
    r = scan(tmp_path, dict(scan=".", shortlist=8))
    assert r["views"]["copy"]["near_copy_of"] == "orig"
    assert r["views"]["same"]["duplicate"] == "orig"
    assert set(r["shortlist"]) == {"orig", "changed"}
    assert len(read(tmp_path / "index/catalog.json")["images"]) == 4

    class Model:
        backend, device = "v2", "cpu"

        def __call__(self, images, poses):
            return [dict(disparity=np.indices(i.shape[:2])[1]) for i in images]

    dst = tmp_path / "maps"
    dst.mkdir()
    result = photo_cues.run(tmp_path / "index/shortlist.json", dst, Model())
    assert result["order"] == r["shortlist"]


def test_working_pixels_only_and_default_pagination(tmp_path):
    for i in range(17):
        Image.new("RGB", (120, 88), (i * 13, 60, 90)).save(tmp_path / f"p{i}.png")
    for name in ["held.jpg", "alias.jpg"]:
        (tmp_path / name).write_bytes(b"must not decode")
    spec = dict(scan=".", hold=["held"])
    plain = scan(tmp_path, spec, "all")
    assert plain["brief"]["look_at"] == ["index-01.jpg", "index-02.jpg"]
    assert "shortlist" not in plain and not (tmp_path / "all/shortlist.json").exists()
    ranked = scan(tmp_path, dict(spec, shortlist=3))
    assert len(ranked["shortlist"]) == 3 and len(ranked["brief"]["look_at"]) == 1
    assert not {"held", "alias"}.intersection(ranked["views"])


def test_prefer_variety_and_warn_on_exposure_and_detail(tmp_path):
    im = picture()
    im.save(tmp_path / "first.png")
    im.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(tmp_path / "different.png")
    im.point(lambda v: v + 14).save(tmp_path / "similar.png")
    im.filter(ImageFilter.GaussianBlur(15)).save(tmp_path / "blur.png")
    Image.new("RGB", im.size, "black").save(tmp_path / "dark.png")
    Image.new("RGB", im.size, "white").save(tmp_path / "bright.png")
    r = scan(tmp_path, dict(scan=".", shortlist=2))
    assert set(r["shortlist"]) == {"first", "different"}
    for name, warning in [("dark", "dark"), ("bright", "bright"), ("blur", "soft")]:
        assert warning in r["views"][name]["thumb"]["advice"]
        assert "hint" not in r["views"][name]


def test_confirmed_angles_over_background_and_unique_reflective_side(tmp_path):
    im = picture()
    angles = dict(front=1, small=359, side=88, rear=180, quarter=45, nearby=47, back=135)
    hints = {k: dict(azimuth_deg=a) for k, a in angles.items()}
    hints["side"]["reflection"] = "high"
    hints["quarter"]["reflection"] = "low"
    hints["nearby"]["reflection"] = "high"
    for i, name in enumerate(angles):
        frame = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if name in ("small", "nearby") else im
        frame.point(lambda v: v + 8 * i - 10).save(tmp_path / f"{name}.png")
    r = scan(tmp_path, dict(scan=".", shortlist=5, view_hints=hints))
    core = set(r["shortlist"][:3])
    assert {"rear", "side"} <= core and len(core & {"front", "small"}) == 1
    assert set(r["shortlist"][3:]) == {"quarter", "back"}
    assert r["views"]["side"]["hint"] == hints["side"]
    assert read(tmp_path / "index/shortlist.json") == dict(catalog="catalog.json", select=r["shortlist"], backend="v2")


def test_elevated_view_and_clean_representative_despite_similar_thumbnails(tmp_path):
    hints = {
        "a": dict(azimuth_deg=-90, elevation_deg=3, reflection="high"),
        "b": dict(azimuth_deg=270, elevation_deg=4, reflection="low"),
        "c": dict(azimuth_deg=270, elevation_deg=40),
        "d": dict(azimuth_deg=-89, elevation_deg=5),
    }
    for i, name in enumerate(("a", "b", "c")):
        picture().point(lambda v: v + i).save(tmp_path / f"{name}.png")
    picture().transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(tmp_path / "d.png")
    r = scan(tmp_path, dict(scan=".", shortlist=2, view_hints=hints))
    assert r["views"]["a"]["near_copy_of"] == "b"
    assert set(r["shortlist"]) == {"b", "c"}


def test_studio_preference_and_nonmatching_trim(tmp_path):
    picture().save(tmp_path / "different.png")
    picture().point(lambda v: v+6).save(tmp_path / "hard.png")
    picture().save(tmp_path / "soft.png")
    hints = dict(different=dict(lighting="studio",fits=False), hard=dict(lighting="direct"),
                 soft=dict(lighting="studio",reflection="low"))
    report=scan(tmp_path,dict(scan=".",shortlist=1,view_hints=hints))
    assert report["shortlist"] == ["soft"]


def test_reflection_only_and_withheld_hints(tmp_path):
    picture().save(tmp_path / "a.png")
    picture().point(lambda v: v + 12).save(tmp_path / "b.png")
    for name in ("held", "copy"):
        (tmp_path / f"{name}.jpg").write_bytes(b"never decode")
    hints = dict(a=dict(reflection="high"), b=dict(reflection="low"), held=None, copy=None)
    r = scan(tmp_path, dict(scan=".", shortlist=1, hold=["held"], view_hints=hints))
    assert r["shortlist"] == ["b"]
    assert set(r["views"]) == {"a", "b"}
    assert r["views"]["b"]["hint"] == {"reflection": "low"}


@pytest.mark.parametrize("hints", [
    {"unknown": {"azimuth_deg": 0}}, {"p": {"azimuth_deg": True}}, {"p": {"azimuth_deg": 361}},
    {"p": {"azimuth_deg": 0, "elevation_deg": -91}}, {"p": {"elevation_deg": 12}},
    {"p": {"reflection": "bright"}}, {"p": {"angle": 0}}, {"p": None},
])
def test_reject_invalid_view_hints(tmp_path, hints):
    picture().save(tmp_path / "p.png")
    with pytest.raises(ValueError, match="view_hints|azimuth_deg|elevation_deg|reflection"):
        scan(tmp_path, dict(scan=".", shortlist=1, view_hints=hints))


def test_reference_roles_hash_and_missing_check_pixels(tmp_path):
    photos = {}
    for i, role in enumerate(("shape", "check", "detail", "open")):
        Image.new("RGB", (120, 90), (60 * i, 40, 150)).save(tmp_path / f"{i}.png")
        photos[role] = dict(path=f"{i}.png", role=role)
    write(tmp_path / "refs.json", dict(model="example", photos=photos))
    (tmp_path / "refs").mkdir()
    sourcekit.run(tmp_path / "refs.json", tmp_path / "refs")
    (tmp_path / "1.png").unlink()
    spec = dict(scan="refs/catalog.json", shortlist=4)
    r = scan(tmp_path, spec)
    assert r["shortlist"] == ["shape"] and list(r["views"]) == ["shape"]
    (tmp_path / "0.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        scan(tmp_path, spec, "again")


def test_reject_bad_limits_and_incompatible_frames(tmp_path):
    for i, limit in enumerate([0, 17, True, None, 1.5]):
        with pytest.raises(ValueError, match="shortlist"):
            scan(tmp_path, dict(scan=".", shortlist=limit), str(i))
    exif = Image.Exif()
    exif[274] = 6
    picture().save(tmp_path / "rotate.jpg", exif=exif)
    Image.new("RGB", (600, 50)).save(tmp_path / "wide.png")
    with pytest.raises(ValueError, match="upright"):
        scan(tmp_path, dict(scan=".", shortlist=4))
