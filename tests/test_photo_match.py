"""Sparse, in-memory guide matching on synthetic calibrated photos."""

from pathlib import Path
import sys

import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
from mesh_study import Study
from photo_match import match
from quality import write


DIMS = dict(length=4635, wheelbase=3000, front=845, height=1600, section=235,
            width=1890, track=[1590, 1590], diameter=715)
SPAN = [-1500, 850]
SEED = [179.5, 119.5]


def rig(folder, *, repeat=None, baseline=.804, offset=0, alias=False):
    views = {}
    for i, (key, eye) in enumerate(dict(A=0, B=baseline, C=-.648, H=1.2).items()):
        pose = np.eye(4)
        pose[:3, 3] = [eye, 0, 3.2]
        cam = dict(width=360, height=240, principal=SEED, f_px=400, matrix_world=pose.tolist())
        photo = np.full((240, 360), 30 + i * 5, np.uint8)
        photo[120:131, 180:191] = 220
        if key == repeat:
            photo[120:131, 207:218] = 220
        shift = -125 * eye + (offset if key == "C" else 0)
        image = cv.warpAffine(photo, np.float32([[1, 0, shift], [0, 1, 0]]), (360, 240))
        cv.imencode(".png", image)[1].tofile(folder / (key + ".png"))
        views[key] = dict(camera=cam, image=key + ".png")
    views["H"].update(use="check", features={"unread": None})
    if alias:
        views["H"]["image"] = "B.png"
    write(folder / "given.json", dict(views=views, dimensions=DIMS))
    return Study(folder / "given.json")


def test_subpixel_transfer_and_hidden_evidence(tmp_path, monkeypatch):
    s = rig(tmp_path)
    decode, calls = cv.imdecode, []

    def spy(data, mode):
        calls.append(len(data))
        return decode(data, mode)

    monkeypatch.setattr(cv, "imdecode", spy)
    rows = match(s, ["A", "B", "C"], [[89.5, 59.5], [50, 40]], z=SPAN, width=180, snap_px=0)
    assert len(calls) == 3
    xyz, info = rows[0]
    np.testing.assert_allclose(xyz, [0, 0, 0], atol=2)
    np.testing.assert_allclose(list(info["pixels"].values()), [SEED, [79, 119.5], [260.5, 119.5]], atol=.15)
    assert info["score"] > .95 and info["roundtrip_px"] < .3 and 0 < info["sigma_mm"] < 100
    assert rows[1][0] is None and "pixels" not in rows[1][1]
    with pytest.raises(ValueError, match="working"):
        match(s, ["A", "H"], [SEED], z=SPAN)
    assert len(calls) == 3


def test_snaps_near_click_and_rejects_unsupported_seeds(tmp_path):
    s = rig(tmp_path)
    good, blank, border = match(s, ["A", "B"], [[182, 121], [130, 85], [1, 1]], z=SPAN)
    assert good[0] is not None
    np.testing.assert_allclose(good[1]["pixels"]["A"], SEED, atol=.4)
    for xyz, info in (blank, border):
        assert xyz is None and info["warning"] and "pixels" not in info


@pytest.mark.parametrize("repeat", ["A", "B"])
def test_repeats_in_either_direction(tmp_path, repeat):
    s = rig(tmp_path, repeat=repeat)
    xyz, info = match(s, ["A", "B"], [SEED], z=SPAN, snap_px=0)[0]
    assert xyz is None and "repeated" in info["warning"] and "pixels" not in info


def test_inconsistent_third_photo_is_not_dropped(tmp_path):
    s = rig(tmp_path, offset=18)
    for other in ("B", "C"):
        assert match(s, ["A", other], [SEED], z=SPAN, snap_px=0)[0][0] is not None
    xyz, info = match(s, ["A", "B", "C"], [SEED], z=SPAN, snap_px=0)[0]
    assert xyz is None and "identity" in info["warning"] and "pixels" not in info


def test_weak_depth_grazing_and_wrong_range(tmp_path):
    s = rig(tmp_path, baseline=.02)
    for bounds, reason in [(dict(z=SPAN), "parallax"), (dict(x=SPAN), "Grazing"), (dict(z=[3500, 4000]), "behind")]:
        xyz, info = match(s, ["A", "B"], [SEED], snap_px=0, **bounds)[0]
        assert xyz is None and reason in info["warning"]
    with pytest.raises(ValueError, match="one"):
        match(s, ["A", "B"], [SEED], x=SPAN, z=SPAN)


def test_check_alias_blocked_before_matching(tmp_path):
    with pytest.raises(ValueError, match="guide and check|independent"):
        match(rig(tmp_path, alias=True), ["A", "B"], [SEED], z=SPAN)
