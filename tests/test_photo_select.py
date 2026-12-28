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
