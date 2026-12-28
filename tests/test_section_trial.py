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


def setup(tmp_path, *, options=None, first=None, peer=None, reserve=None, mirror=True, net=P, **kwargs):
    views = {"side": first or cam("side", 500, 130), "peer": peer or cam("front", 300, 131)}
    if reserve is not None:
        views.update(reserve)
    path = tmp_path / "model.json"
    write(path, dict(dimensions=options or D, views=views))
    s = Study(path, **kwargs)
    return s.add("Steel", net, Q, mirror=mirror)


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


def test_top_level_image_map_identifies_copies(tmp_path):
    path = tmp_path / "study.json"
    views = dict(side=cam("side", 500, 130), peer=cam("front", 300, 131))
    write(path, dict(dimensions=D, views=views, images={"side": "same.png", "peer": "./same.png"}))
    s = Study(path).add("Steel", P, Q)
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


def test_ambiguous_third_angle_can_veto_but_cannot_pull(tmp_path):
    image = np.full((1000, 1000), 200, np.uint8)
    image[120:150] = 20
    assert cv.imwrite(str(tmp_path / "two.png"), image)
    s = setup(tmp_path, first=cam("side", 500, 147), peer=cam("front", 300, 147), mirror=False,
              reserve={"other": cam("rear", 700, 120, image="two.png")})
    c, info = trial(s)
    assert info["inspect"]["other"]["pair_px"] == [150, 120]
    assert c is not s and 2.95 < info["motion_mm"] < 3.01


def test_opposite_mirror_supports_from_one_pinhole_are_not_independent(tmp_path):
    def lens(y, side):
        camera = dict(width=1000, height=1000, principal=[500, 500], f_px=1000,
                      matrix_world=[[1, 0, 0, 0], [0, 0, -1, -2], [0, 1, 0, .5], [0, 0, 0, 1]])
        return dict(camera=camera, features={"roof": dict(edge="up", parts="Steel",
                                                         side=side, mark=[[500, y]])})
    s = setup(tmp_path, first=lens(355, "right"), peer=lens(317, "left"))
    assert "independent" in trial(s)[1]["reason"]


def test_same_part_support_jump_across_a_quad(tmp_path):
    p = P.copy()
    p[3] = [0, 350, 799]
    p[2] = [110, 350, 780]
    s = setup(tmp_path, first=cam("side", 500, 170), peer=cam("front", 300, 170), net=p, mirror=False)
    c, info = trial(s)
    assert c is s and "support changed" in info["reason"]


def test_reflow_refuses_a_new_hit_outside_its_budget(tmp_path):
    y, x = np.indices((7, 9), dtype=float)
    sheet = np.stack((40*x - 160, 40*y + 60, 800. + 10*np.minimum(0, 4-x)), -1)
    sheet[3, 3] += [20, 17, 0]
    v = cam("side", 100, 149.9)
    v["features"]["roof"].update(edge="left", parts="Roof", per_1000=1)
    path = tmp_path / "tip.json"
    write(path, dict(dimensions=D, views={"side": v}))
    s = Study(path).grid(sheet, [0, 0, 1], name="Roof")
    c, r = s.reflow("Roof", max_move_mm=12)
    assert c is s and r["status"] == "REJECTED"
    assert r["guides"]["response"]["side"]["gained"] == 1
    assert "outside budget" in r["guides"]["first"][0]["reason"]


def test_off_frame_extremum_cannot_vote(tmp_path):
    s = setup(tmp_path, first=cam("side", 500, 170), peer=cam("front", 300, 3, origin=[500, 775]),
              mirror=False)
    assert "independent" in trial(s)[1]["reason"]
    assert "outside" in s.try_section("peer", "roof", **Z)[1]["reason"]


def test_foreground_patch_blocks_a_selected_guide_edge(tmp_path):
    s = setup(tmp_path, mirror=False)
    cover = [[-50, -600, 730], [50, -600, 730], [50, -600, 830], [-50, -600, 830]]
    s.add("Seal", cover, Q)
    r = s.evidence("side", "roof", 0)
    assert r["part"] == "Steel" and r["hidden_by"] == "Seal"
    assert r["ahead_mm"] == 800 and r["at_mark"] == "Seal"
    c, info = trial(s)
    assert s is c and info["inspect"]["side"]["hidden_by"] == "Seal"


def test_second_hidden_observation_in_a_peer_cannot_pull(tmp_path):
    third = cam("rear", 700, 120)
    third["features"]["roof"]["mark"].append([701, 120])
    s = setup(tmp_path, first=cam("side", 500, 147), peer=cam("front", 300, 147),
              reserve={"other": third}, mirror=False)
    s.add("Seal", [[210, 100, 730], [210, 400, 730], [210, 400, 830], [210, 100, 830]], Q)
    assert s.evidence("other", "roof", 1)["hidden_by"] == "Seal"
    c, info = trial(s, lock=["Seal"])
    assert c is not s and 2.95 < info["motion_mm"] < 3.01


def test_every_contributing_mark_needs_visible_support_after_motion(tmp_path):
    third = cam("rear", 700, 145)
    s = setup(tmp_path, first=cam("side", 500, 143), peer=cam("front", 300, 140),
              reserve={"third": third}, mirror=False)
    s.add("Seal", [[210, 100, 801], [210, 400, 801], [210, 400, 830], [210, 100, 830]], Q)
    assert "hidden_by" not in s.evidence("third", "roof", 0)
    c, info = trial(s, lock=["Seal"])
    assert c is s and "behind" in info["reason"]


def test_new_occlusion_after_a_trial_is_not_a_valid_improvement(tmp_path):
    s = setup(tmp_path, mirror=False)
    cover = [[-50, -600, 801], [50, -600, 801], [50, -600, 830], [-50, -600, 830]]
    s.add("Seal", cover, Q)
    r = s.evidence("side", "roof", 0)
    assert "hidden_by" not in r and r["at_mark"] == "Seal"
    c, info = trial(s, lock=["Seal"])
    assert c is s and "behind" in info["reason"]


def test_pinhole_depth_comparison_uses_perspective_correction(tmp_path):
    from contour_owner import _front
    from shape_view import Camera

    cam = Camera(dict(size=[1000, 1000], camera=dict(width=1000, height=1000,
                 f_px=1000, principal=[500, 500], matrix_world=np.eye(4))), {})
    # At the middle of a projected sloping edge, harmonic depth is 1.6 m.
    # Linear z interpolation would incorrectly put the 2 m patch ahead.
    points = np.array([[-100, 0, -1000], [400, 0, -4000], [0, 250, -2000],
                       [-200, 0, -2000], [200, 0, -2000], [0, 250, -2000]], float)
    data = dict(points=points, tri=np.arange(6).reshape(2, 3), part=np.array([0, 1]), names=["A", "B"])
    names, z = _front(data, cam, [[500, 500], [550, 501]])
    assert names == ["A", None] and z[0] == pytest.approx(-1600)


@pytest.mark.parametrize("x", [100, 500])
def test_newly_covered_mark_cannot_bypass_its_budget(tmp_path, x):
    a = cam("side", 500, 130)
    a["features"]["tip"] = dict(parts="Steel", mark=[[x, 145]], edge="left", per_1000=1)
    s = setup(tmp_path, first=a, mirror=False)
    c, info = trial(s)
    if x == 100:
        # Smaller steps leaving the original miss in place remain legal.
        assert c.scores()["guide"]["missing"] == 1 and c.scores()["guide"]["outside"] == 0
    else:
        assert c is not s and c.scores()["guide"]["missing"] == 0
        assert info["gained"][0]["feature"] == "tip"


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
