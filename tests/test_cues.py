"""No network, AI packages or trained weights required for these geometry and CLI tests."""

from pathlib import Path
import sys, json
import numpy as np
import pytest
from PIL import Image

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "blender-car-modeling/scripts"))
from cue_view import Cues, crop_pixels
from cue_geometry import normals
from cue_models import Depth, resized_K, decode
from photo_cues import run


def K(w, h):
    return np.array([[271.0, 0, w * 0.37], [0, 249.0, h * 0.57], [0, 0, 1]])


def plane(w=192, h=126):
    k = K(w, h)
    y, x = np.indices((h, w))
    u = (x + 0.5 - k[0, 2]) / k[0, 0]
    v = (y + 0.5 - k[1, 2]) / k[1, 1]
    actual = np.array([0.34, 0.22, 0.91])
    actual /= np.linalg.norm(actual)
    z = 2.3 / (actual[2] - u * actual[0] + v * actual[1])
    return z, k, actual


class Synthetic:
    device = "cpu"

    def __init__(self, kind="da3"):
        self.backend = kind
        self.calls = 0

    def __call__(self, views, poses):
        self.calls += 1
        result = []
        for v in views:
            z, k, _ = plane(v.shape[1], v.shape[0])
            if self.backend == "da3":
                result.append(dict(depth=z, depth_conf=np.full_like(z, 1.7), intrinsics=k))
            else:
                result.append(dict(disparity=1 / z))
        return result


def job(home, spec, tag="job", model=None):
    src = home / (tag + ".json")
    src.write_text(json.dumps(spec), encoding="utf8")
    dest = home / tag
    dest.mkdir()
    return run(src, dest, model)


def photos(path, kind="da3"):
    names = {"a": "a.png", "b": "b.png"}
    for i, s in enumerate(names.values()):
        rgb = np.full((360, 480, 3), [24 + i * 64, 88, 136], np.uint8)
        Image.fromarray(rgb).save(path / s)
    return dict(images=names, backend=kind, width=252)


def test_normal_perspective_and_scale():
    z, k, target = plane()
    for scale in (0.077, 1.0, 311):
        n, ok = normals(z * scale, k)
        assert ok.mean() > 0.8
        assert np.max(np.abs(n[ok] - target)) < 0.0001
        assert n[60, 54, 0] > 0 and n[60, 54, 1] > 0 and n[60, 54, 2] > 0
    n, ok = normals(np.ones_like(z), k)
    assert np.allclose(n[ok], [0, 0, 1])


def test_discontinuity_and_neighbour_mask():
    z, k, _ = plane()
    z[:, 88:] *= 2
    z[20:29, 20:29] = np.nan
    mask = np.ones_like(z, bool)
    mask[55, 42] = False
    n, ok = normals(z, k, mask)
    assert not ok[:, 85:91].any()
    assert not ok[18:31, 18:31].any()
    assert not ok[53:57, 40:44].any()
    assert ok[49, 145] and np.isfinite(n).all() and (n[~ok] == 0).all()
    with pytest.raises(ValueError):
        normals(z, k, mask[:-1])
    with pytest.raises(ValueError):
        normals(z, -k)


def test_rescaled_camera_and_click_limits():
    c = dict(width=1000, height=700, f_px=1800, principal=[385, 322])
    k = resized_K(c, (350, 250))
    assert np.allclose(k, [[450, 0, 96.25], [0, 900, 161], [0, 0, 1]])
    assert np.array_equal(crop_pixels([[0, 0], [999, 699]], (350, 250), (1000, 700)), [[0, 0], [249, 349]])
    for pt in [[1000, 3], [4, -1], [np.nan, 2]]:
        with pytest.raises(ValueError):
            crop_pixels(pt, (350, 250), (1000, 700))


def test_single_query_and_cached_check(tmp_path):
    spec = photos(tmp_path)
    e = Synthetic()
    query = dict(view="a", a=[110, 174], b=[370, 184])
    a = job(tmp_path, dict(spec, queries=[query], hold=["b"]), model=e)
    assert e.calls == 1 and a["status"] == "ESTIMATE" and list(a["views"]) == ["a"]
    assert a["answers"][0]["result"] == {"near": "a"}
    c = Cues(tmp_path / "job")
    assert c.point("a", [150, 180])["valid"]
    v = c.section("a", [80, 180], [390, 180])
    assert v["usable"] and np.max(np.abs(v["relative_bow"])) < 0.01
    assert c.compare("a", [120, 180], [121, 180])["near"] == "unknown"
    with pytest.raises(ValueError):
        c.section("a", [100, 75], [103, 75], count=100)
    r = job(tmp_path, dict(bundle="job", queries=[query, dict(view="a", a=[88, 125])]), "read")
    assert e.calls == 1 and r["answers"][0] == a["answers"][0]
    assert "normal" in r["answers"][1]["result"]
    f = tmp_path / "job/view-01.npz"
    f.write_bytes(f.read_bytes() + b"x")
    with pytest.raises(ValueError, match="changed"):
        Cues(tmp_path / "job").point("a", [50, 50])


def test_disparity_has_no_camera_normals_and_cannot_be_used_twice(tmp_path):
    spec = photos(tmp_path, "v2")
    job(tmp_path, spec, "one", Synthetic("v2"))
    job(tmp_path, dict(spec, backend="da3"), "two", Synthetic())
    x = Cues(tmp_path / "one")
    assert "normal" not in x.arrays("a")
    assert "disparity" in x.point("a", [200, 130])
    with pytest.raises(ValueError, match="corroboration"):
        x.compare("a", [100, 124], [380, 124], cross=x)
    ans = job(
        tmp_path,
        dict(bundle="one", cross="two", queries=[dict(view="a", a=[100, 124], b=[380, 124])]),
        "check",
    )
    assert ans["answers"][0]["result"] == dict(near="a", votes=["a", "a"])
    with pytest.raises(ValueError):
        job(tmp_path, dict(bundle="one", cross="two", queries=[dict(view="a", a=[100, 124])]), "bad")


def test_masks_and_no_bridging(tmp_path):
    spec = photos(tmp_path)
    mask = np.full((360, 480), 255, np.uint8)
    mask[:, 245:258] = 0
    Image.fromarray(mask).save(tmp_path / "mask.png")
    job(tmp_path, dict(spec, masks={"a": "mask.png"}), model=Synthetic())
    c = Cues(tmp_path / "job")
    assert not c.point("a", [251, 85])["valid"]
    assert c.compare("a", [249, 66], [333, 82])["near"] == "unknown"
    assert not c.section("a", [65, 125], [400, 125], count=3)["usable"]
    Image.fromarray(mask[:-1]).save(tmp_path / "bad.png")
    with pytest.raises(ValueError, match="mask"):
        job(tmp_path, dict(spec, masks={"b": "bad.png"}), "bad", Synthetic())


def test_holdouts_identical_files_and_catalog_change(tmp_path):
    spec = photos(tmp_path)
    with pytest.raises(ValueError, match="held"):
        job(tmp_path, dict(spec, select=["a"], hold=["a"]), "bad", Synthetic())
    (tmp_path / "a2.png").write_bytes((tmp_path / "a.png").read_bytes())
    with pytest.raises(ValueError, match="Duplicate"):
        job(tmp_path, dict(spec, images={"b": "a2.png", "a": "a.png"}, hold=["a"]), "dup", Synthetic())
    r = job(tmp_path, dict(scan=".", hold=["a"]), "index")
    assert list(r["views"]) == ["b"] and r["issues"][0]["code"] == "HELD_COPY"
    sub = dict(catalog="index/catalog.json", select=["b"], width=252)
    job(tmp_path, sub, "ok", Synthetic())
    (tmp_path / "b.png").write_bytes((tmp_path / "a.png").read_bytes())
    with pytest.raises(ValueError, match="changed"):
        job(tmp_path, sub, "changed", Synthetic())


def test_reject_changed_camera_and_untrusted_weights(tmp_path):
    spec = photos(tmp_path)
    cam = dict(width=480, height=360, f_px=570, matrix_world=np.eye(4).tolist())
    rig = dict(cameras={"a": cam, "b": cam}, images={"a": "b.png", "b": "a.png"})
    (tmp_path / "rig.json").write_text(json.dumps(rig))
    with pytest.raises(ValueError, match="registered frame"):
        job(tmp_path, dict(spec, rig="rig.json"), "swap", Synthetic())
    with pytest.raises(ValueError, match="Unknown weights"):
        Depth("v2", tmp_path / "a.png")
    with pytest.raises(ValueError):
        job(tmp_path, dict(spec, condition=True), "no-camera", Synthetic())


def test_rotated_source_is_explicit(tmp_path):
    im = Image.fromarray(np.full((150, 211, 3), 77, np.uint8))
    exif = Image.Exif()
    exif[274] = 6
    im.save(tmp_path / "test.jpg", exif=exif)
    with pytest.raises(ValueError, match="orientation"):
        decode(tmp_path / "test.jpg", 252)


def test_cross_model_conflict_is_not_an_average(tmp_path):
    class Reversed(Synthetic):
        def __call__(self, images, poses):
            result = super().__call__(images, poses)
            for frame in result:
                frame["disparity"] = 1 - frame["disparity"]
            return result

    spec = photos(tmp_path)
    job(tmp_path, spec, "main", Synthetic())
    job(tmp_path, dict(spec, backend="v2"), "other", Reversed("v2"))
    x, y = Cues(tmp_path / "main"), Cues(tmp_path / "other")
    r = x.compare("a", [100, 124], [380, 124], cross=y)
    assert r["near"] == "unknown" and r["votes"] == ["a", "b"]
    y.views["a"]["source_sha256"] = y.views["b"]["source_sha256"]
    with pytest.raises(ValueError, match="different source"):
        x.compare("a", [100, 124], [380, 124], cross=y)


def test_cue_files_reject_missing_or_distorted_sources(tmp_path):
    spec = photos(tmp_path)
    with pytest.raises(ValueError, match="multiple"):
        job(tmp_path, dict(spec, width=201), "odd", Synthetic())
    with pytest.raises(ValueError, match="offline kit"):
        job(tmp_path, dict(spec, weights="absent.safetensors"), "missing")
    Image.fromarray(np.zeros((160, 480, 3), np.uint8)).save(tmp_path / "b.png")
    with pytest.raises(ValueError, match="aspect"):
        job(tmp_path, spec, "mixed", Synthetic())
