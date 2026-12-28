"""A coherent local proposal needs evidence from the same part in two views."""
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
from mesh_study import Study
from quality import write

D = dict(length=4300, width=1800, height=1510, wheelbase=2450, front=845,
         diameter=650, section=215, track=[1520, 1530])
Q = [[0, 1, 2, 3]]
P = np.array([[0, 200, 800], [110, 200, 780], [110, 310, 770], [0, 310, 780]], float)
Z = dict(axes="Z", max_mm=14, radius=[370, 370, 310])


def cam(ortho, x, y, feature="roof", **extras):
    spec = dict(ortho=ortho, origin=[500, 950], size=[1000, 1000], px_per_m=1000,
                features={feature: dict(edge="up", mark=[[x, y]], parts="Steel")})
    return dict(spec, **extras)


def setup(tmp_path, *, options=None, first=None, peer=None, reserve=None, mirror=True, **kwargs):
    views = {"side": first or cam("side", 500, 130), "peer": peer or cam("front", 300, 131)}
    if reserve is not None:
        views.update(reserve)
    path = tmp_path / "model.json"
    write(path, dict(dimensions=options or D, views=views))
    s = Study(path, **kwargs)
    return s.add("Steel", P, Q, mirror=mirror)


def trial(s, **kwargs):
    return s.try_section("side", "roof", **dict(Z, **kwargs))


def test_two_views_get_a_bounded_trial_with_returns_and_symmetry(tmp_path):
    s = setup(tmp_path)
    s.add("Lip", P * [-1, 1, 1], Q, mirror=True)
    s.add("Tyre", P + [0, -20, -50], Q, role="wheel")
    before = s.scores()
    candidate, info = trial(s, axes="XYZ")
    assert candidate is not s and info["proposed"], info
    assert info["pair"] == ["side", "peer"]
    assert info["before"] == 20
    assert info["after"] < 7
    assert 0 < info["motion_mm"] <= 14
    assert 0 < info["max_edge_change"] <= .12
    assert set(info["parts"]) == {"Steel", "Lip"}
    assert info["opposing"] == []
    a, b = candidate._parts["Steel"], candidate._parts["Lip"]
    np.testing.assert_array_equal(a.points[[0, 3]], b.points[[0, 3]])
    np.testing.assert_array_equal(a.points * [1, -1, 1], candidate._parts["Steel~"].points)
    np.testing.assert_array_equal(s._parts["Tyre"].points, candidate._parts["Tyre"].points)
    np.testing.assert_array_equal(s._parts["Steel"].points, P)
    assert before == s.scores()
    assert candidate.scores()["guide"]["p95"] < before["guide"]["p95"]
    write(tmp_path / "report.json", info)


@pytest.mark.parametrize("peer", [
    cam("front", 300, 131, "arch"),
    cam("side", 500, 131),
    cam("right", 500, 131),
    cam("front", 300, 131, use="check"),
    cam("front", 999, 131),
])
def test_single_angle_or_unrelated_feature_never_votes(tmp_path, peer):
    s = setup(tmp_path, peer=peer)
    c, info = trial(s)
    assert c is s and not info["proposed"] and "independent" in info["reason"]


def test_same_photo_on_different_poses_does_not_vote(tmp_path):
    photo = tmp_path / "roof.png"
    assert cv.imwrite(str(photo), np.full((1000, 1000), 55, np.uint8))
    (tmp_path / "copy.png").write_bytes(photo.read_bytes())
    s = setup(tmp_path, first=cam("side", 500, 130, image=photo.name),
              peer=cam("front", 300, 131, image="copy.png"))
    assert "independent" in trial(s)[1]["reason"]


@pytest.mark.parametrize("tag", ["target", "witness"])
def test_photo_boundary_confusion_suspends_trial(tmp_path, tag):
    image = np.full((1000, 1000), 184, np.uint8)
    image[130:150] = 61
    assert cv.imwrite(str(tmp_path / "strip.png"), image)
    a, b = cam("side", 500, 130), cam("front", 300, 131)
    (a if tag == "target" else b)["image"] = "strip.png"
    s = setup(tmp_path, first=a, peer=b)
    c, info = trial(s)
    assert c is s and not info["proposed"]
    key = "side" if tag == "target" else "peer"
    assert info["inspect"][key] == {"index": 0, "pair_px": [150, 130]}
    assert s.scores()["guide"]["worst"] == 20


def test_different_support_on_the_same_feature_never_votes(tmp_path):
    peer = cam("front", 300, 131)
    peer["features"]["roof"]["parts"] = "Cap"
    s = setup(tmp_path, peer=peer).add("Cap", P + [15, 0, 1], Q)
    assert "independent" in trial(s)[1]["reason"]


def test_mirrored_side_can_be_measured_and_locked(tmp_path):
    s = setup(tmp_path, peer=cam("front", 700, 131))
    c, info = trial(s)
    assert c is not s and info["nearby"]["peer"]["angle_deg"] == 90
    assert "unlocked" in trial(s, lock=["Steel~"])[1]["reason"]
    with pytest.raises(ValueError, match="Lock"):
        trial(s, lock=["nonexistent"])


def test_missing_scans_are_kept_in_place_with_original_index(tmp_path):
    first = cam("side", 500, 130)
    first["features"]["roof"]["mark"].insert(0, [90, 110])
    s = setup(tmp_path, first=first)
    assert "Missing" in trial(s, index=0)[1]["reason"]
    c, info = trial(s)
    assert c is not s and info["index"] == 1
    assert c.scores()["guide"]["missing"] == 1


def test_cannot_trade_a_certain_peer_for_a_different_improvement(tmp_path):
    s = setup(tmp_path, peer=cam("front", 300, 157))
    c, info = trial(s)
    assert c is s and not info["proposed"]
    assert info["response_per_mm"]["peer"]["error"] == -7


def test_camera_frame_shift_and_held_mark_sentinel(tmp_path):
    dx = (D["length"] - D["wheelbase"]) / 2 - D["front"]
    hold = dict(ortho="top", size=[128, 90], use="check", features={"not-a-feature": None})
    s = setup(tmp_path, first=cam("side", 500 + dx, 130),
              reserve={"unseen": hold}, geometry_frame="bounds")
    c, info = trial(s)
    assert c is not s and info["near_mm"][0] == dx
    assert set(info["response"]) == {"side", "peer"}


def test_locks_pin_contact_on_another_sheet(tmp_path):
    s = setup(tmp_path)
    s.add("Return", P * [-1, 1, 1], Q)
    c, info = trial(s, lock=["Return"])
    assert c is s and not info["proposed"]


def test_no_excessive_stretch(tmp_path):
    s = setup(tmp_path)
    c, info = trial(s, strain=.00001)
    assert c is s and "stretch" in info["reason"]


def test_no_envelope_growth(tmp_path):
    s = setup(tmp_path, options=dict(D, height=800))
    c, info = trial(s)
    assert c is s and "envelope" in info["reason"]


def test_no_new_local_budget_violation(tmp_path):
    other = cam("rear", 700, 149, "return")
    other["features"]["return"]["per_1000"] = 2
    s = setup(tmp_path, reserve={"back": other})
    c, info = trial(s)
    # The third mark begins one pixel below this point. Its new error
    # may reach -2, which permits a total move of 3 mm at this scale.
    assert c is not s and info["motion_mm"] <= 3
    assert c.scores()["guide"]["outside"] == 0
    assert info["opposing"] == ["back"]


@pytest.mark.parametrize("kwargs", [
    dict(axes=""), dict(axes="XQ"), dict(axes="XX"), dict(radius=[0, 90, 90]),
    dict(radius=[10, 20]), dict(max_mm=0), dict(max_mm=101), dict(lock="Steel"),
    dict(index=-1), dict(index=1), dict(strain=1.), dict(harm=-1.), dict(max_mm=True),
])
def test_bad_requests(tmp_path, kwargs):
    with pytest.raises(ValueError):
        trial(setup(tmp_path), **kwargs)
