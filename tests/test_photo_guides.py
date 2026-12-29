"""Calibrated guide geometry. No Blender, photo assets or optional vision packages."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
from car_tools import Shots
from photo_guides import Guides


def camera(eye, roll=0.19):
    z = np.asarray(eye) - [0.15, -0.1, 0.85]
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c, s = np.cos(roll), np.sin(roll)
    m = np.eye(4)
    m[:3, :3] = np.column_stack([c * x + s * y, c * y - s * x, z])
    m[:3, 3] = eye
    return dict(width=1919, height=1261, principal=[790.2, 697.4], f_px=2163.1, matrix_world=m.tolist())


VIEWS = dict(A=camera([-4.3, -6.2, 2.1]), B=camera([5.8, -3.7, 1.3], -0.11))
POINT = np.array([-1350.0, -729.0, 985.0])
DIMS = dict(length=4635, wheelbase=3000, front=845)


def test_angular_pairs_are_local_and_preserve_unknown_or_withheld_views():
    more = dict(VIEWS, C=camera([-4.32, -6.22, 2.1]), D=camera([5.81, -3.72, 1.31]))
    g = Guides(dict(views=more))
    point = [150, -100, 850]
    assert g.pairs(["A","C"], point) == []
    assert g.pairs(["A","B"], point, out=[0,1,0]) == []
    assert g.pairs(["A","B"], [90000,100,500]) == []
    picks = g.pairs(list(more), point, reflection={"A":"low","B":"high","C":"high","D":"low"})
    assert picks[0]["views"] == ["A","D"]
    assert 65 < picks[0]["angle_deg"] < 115 and 0 < picks[0]["sigma_mm"] < 10
    assert g.pairs(["A","D"],point,noise_px=2)[0]["sigma_mm"] == pytest.approx(picks[0]["sigma_mm"]*2)
    with pytest.raises(ValueError):
        g.pairs(["A","A"],point)
    with pytest.raises(ValueError):
        g.pairs(["A","unseen"],point)


def test_grazing_antipodal_and_reserved_views_never_form_a_pair():
    c = {"A":VIEWS["A"], "B":camera([4.6,6.,-.4]), "C":VIEWS["A"]}
    g = Guides(dict(views=c))
    assert g.pairs(list(c), [150,-100,850]) == []


def test_named_click_columns_keep_hidden_and_inconsistent_observations():
    g = Guides(dict(views=VIEWS), width=960)
    a, b = (g.pixel(k, POINT) for k in ("A", "B"))
    results = g.anchors({"A": [a, a, None, a], "B": [b, None, b, b + [80, 180]]}, noise_px=1.2)
    xyz, stats = results[0]
    np.testing.assert_allclose(xyz, POINT, atol=1.e-7)
    assert set(stats["errors_px"]) == {"A", "B"} and 0 < stats["sigma_mm"] < 100
    assert all(p is None and info["warning"] for p, info in results[1:])
    assert "identity" in results[-1][1]["warning"]


def test_study_guides_before_first_panel_and_bounds_translation(tmp_path):
    from mesh_study import Study

    dimensions = dict(DIMS, height=1600, section=235, width=1890, track=[1590, 1590], diameter=715)
    shift = (DIMS["length"] - DIMS["wheelbase"]) / 2 - DIMS["front"]
    views = {k: dict(camera=v, camera_frame="bounds") for k, v in VIEWS.items()}
    views["reserve"] = dict(use="check", camera=camera([2., 7., 1.3]), features={"unread": None})
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(dict(dimensions=dimensions, views=views)))
    s = Study(path)
    g = s.guides(width=960)
    raw = Guides(VIEWS, width=960)
    pixels = {k: [raw.pixel(k, POINT)] for k in VIEWS}
    p, info = g.anchors(pixels)[0]
    np.testing.assert_allclose(p, POINT + [shift, 0, 0], atol=1.e-7)
    assert set(g.cameras) == set(VIEWS)
    with pytest.raises(ValueError, match="working"):
        g.anchors(dict(pixels, reserve=[None]))
    views["reserve"]["camera"] = VIEWS["A"]
    views["reserve"]["camera_frame"] = "bounds"
    path.write_text(json.dumps(dict(dimensions=dimensions, views=views)))
    with pytest.raises(ValueError, match="independent"):
        Study(path).guides()


def test_anchors_reject_aliased_inputs_and_bad_frames():
    clicks = dict(A=[[440, 365]], B=[[330, 224]])
    a, b = VIEWS.values()
    for v in (dict(A=a, B=a),
              dict(A=dict(camera=a, image="a.png"), B=dict(camera=b, image="./a.png")),
              dict(A=dict(camera=a, sha256="ab" * 32), B=dict(camera=b, sha256="AB" * 32)),
              dict(A=a, B=dict(camera=b, use="check"))):
        with pytest.raises(ValueError):
            Guides(dict(views=v)).anchors(clicks)
    for wrong in (None, [[-10, 0]], [[1919, 20]], [[4, 5], [20, 30]], 2):
        with pytest.raises(ValueError):
            Guides(VIEWS).anchors(dict(clicks, B=wrong))


def test_aim_mapping_and_reserved_photos_are_excluded(tmp_path):
    anchors = {k: [Guides(VIEWS).pixel(k, POINT)] for k in VIEWS}
    data = dict(cameras=VIEWS, images=dict(A="same.png", B="./same.png"))
    with pytest.raises(ValueError, match="Repeated"):
        Guides(data).anchors(anchors)
    folder = tmp_path / "nested"
    folder.mkdir()
    (folder / "aim.json").write_text(json.dumps(data))
    views = dict(A=dict(camera="nested/aim.json"), B=dict(camera=VIEWS["B"]))
    views["H"] = dict(use="check", camera=camera([1, -8, 3]), image="nested/same.png")
    cfg = tmp_path / "data.json"
    cfg.write_text(json.dumps(dict(views=views)))
    with pytest.raises(ValueError, match="working"):
        Guides(cfg).anchors(anchors)
    views["H"] = dict(use="check", camera=VIEWS["A"])
    with pytest.raises(ValueError, match="working"):
        Guides(dict(views=dict(A=VIEWS["A"], B=VIEWS["B"], H=views["H"]))).anchors(anchors)


def test_tie_and_anchors_agree_on_nested_check_status_and_aim_photo(tmp_path):
    a, b = VIEWS.values()
    clicks = {k: Guides(VIEWS).pixel(k, POINT) for k in VIEWS}
    bad = dict(cameras=dict(A=a, B=dict(b, use="check")))
    (tmp_path / "aim.json").write_text(json.dumps(bad))
    path = tmp_path / "given.json"
    dims = dict(DIMS, height=1600, section=235, width=1890, track=[1590, 1590], diameter=715)
    path.write_text(json.dumps(dict(dimensions=dims, views=dict(A=dict(camera="aim.json"), B=dict(camera="aim.json")))))
    from mesh_study import Study

    for g in (Guides(bad), Guides(dict(views=dict(A=a, B=dict(camera=bad["cameras"]["B"])))),
              Guides(path),
              Guides(dict(cameras=VIEWS, images=dict(A="one.jpg", B="./one.jpg")))):
        with pytest.raises(ValueError, match="working"):
            g.anchors({k: [v] for k, v in clicks.items()})
        with pytest.raises(ValueError, match="working"):
            g.tie(clicks)
    with pytest.raises(ValueError, match="working"):
        Study(path).guides()


def test_raw_view_ids_can_be_named_like_image_metadata():
    g = Guides(dict(image=VIEWS["A"], sha256=VIEWS["B"]))
    p, _ = g.tie({k: g.pixel(k, POINT) for k in ("image", "sha256")})
    np.testing.assert_allclose(p, POINT, atol=1.e-8)


def test_whole_aim_and_unselected_checks_are_reserved(tmp_path):
    clicks = {k: Guides(VIEWS).pixel(k, POINT) for k in VIEWS}
    with pytest.raises(ValueError, match="working"):
        Guides(dict(cameras=VIEWS, use="check")).tie(clicks)
    rig = dict(cameras=dict(VIEWS, hidden=dict(camera([1., 7., 3.]), use="check")),
               images=dict(A="a.png", hidden="./a.png"))
    (tmp_path / "aim.json").write_text(json.dumps(rig))
    ref = tmp_path / "spec.json"
    ref.write_text(json.dumps(dict(views={k: dict(camera="aim.json") for k in VIEWS})))
    with pytest.raises(ValueError, match="working"):
        Guides(ref).tie(clicks)


def test_aim_file_and_nested_views_in_display_pixels(tmp_path):
    aim = tmp_path / "request.json"
    aim.write_text(json.dumps({"cameras": VIEWS, "images": {"A": "unused.jpg"}}))
    spec = tmp_path / "given.json"
    spec.write_text(json.dumps({"views": {"a": {"camera": "request.json", "id": "A"},
                                          "B": {"camera": VIEWS["B"]}}}))
    native = Shots(VIEWS)
    scale = 817 / 1919
    pixels = {v: (native.pixel(v, POINT) + 0.5) * scale - 0.5 for v in VIEWS}
    for g, key in [(Guides(aim, width=817), "A"), (Guides(spec, width=817), "a")]:
        np.testing.assert_allclose(g.pixel(key, POINT), pixels["A"], atol=1e-10, rtol=0)
        np.testing.assert_allclose(g.on(key, pixels["A"], y=POINT[1]), POINT, atol=1e-8)
        xyz, info = g.tie({key: pixels["A"], "B": pixels["B"]}, noise_px=scale)
        np.testing.assert_allclose(xyz, POINT, atol=1e-8)
        original = {v: native.pixel(v, POINT) for v in VIEWS}
        assert info["sigma_mm"] == pytest.approx(native.tie(original)[1]["sigma_mm"])


def test_mixed_bounds_shift_once_and_input_unchanged():
    data = {"dimensions": DIMS, "views": {"A": {"camera": VIEWS["A"], "camera_frame": "bounds"},
                                          "B": {"camera": VIEWS["B"], "camera_frame": "axles"}}}
    before = json.dumps(data)
    raw = Shots(VIEWS)
    g = Guides(data, camera_frame="bounds")
    for cams in (g, Guides(g.cameras, dimensions=DIMS, camera_frame="bounds")):
        np.testing.assert_allclose(cams.pixel("A", POINT), raw.pixel("A", POINT + [27.5, 0, 0]))
        np.testing.assert_allclose(cams.pixel("B", POINT), raw.pixel("B", POINT))
    assert json.dumps(data) == before
    assert Guides(VIEWS, dimensions=DIMS, camera_frame="bounds").cameras["A"] == g.cameras["A"]
    with pytest.raises(ValueError, match="dimensions"):
        Guides(VIEWS, camera_frame="bounds")
    single = Guides(VIEWS["A"], dimensions=DIMS, camera_frame="bounds")
    np.testing.assert_allclose(single.pixel("camera", POINT), g.pixel("A", POINT))


def test_pair_first_side_noise_and_inconsistent_click():
    g = Guides(VIEWS, width=1237)
    a, b = g.pixel("A", [POINT, POINT * [1, -1, 1]])
    p, info = g.pair("A", a, b, noise_px=0.8)
    q, other = g.pair("A", b, a, noise_px=1.6)
    np.testing.assert_allclose(p, POINT, atol=1e-7)
    np.testing.assert_allclose(q, POINT * [1, -1, 1], atol=1e-7)
    assert 0 < info["sigma_mm"] < 25 and info["angle_deg"] > 20
    assert other["sigma_mm"] == pytest.approx(2 * info["sigma_mm"])
    assert max(info["errors_px"].values()) < 1e-8
    p, info = g.pair("A", a, b + [0, 35])
    assert p is None and "disagree" in info["warning"]
    assert g.pair("A", a, a + 0.1)[0] is None


@pytest.mark.parametrize("offset", [0, 1e-5, 0.02])
def test_pair_head_on_cannot_give_precise_depth(offset):
    g = Guides({"front": camera([-7, offset, 1.1])})
    a, b = g.pixel("front", [POINT, POINT * [1, -1, 1]])
    p, info = g.pair("front", a, b)
    assert p is None and "depth" in info["warning"].lower()
    assert info["sigma_mm"] is None or info["sigma_mm"] > 100


def test_follow_interior_and_shared_vertex_with_rotated_cameras():
    g = Guides(VIEWS, width=1250)
    knots = np.array([[-180, -870, 480], [-140, -920, 760], [-160, -865, 1120]])
    samples = np.vstack([0.6 * knots[0] + 0.4 * knots[1], knots[1], (knots[1] + knots[2]) / 2])
    rows = g.follow("A", g.pixel("A", samples), "B", g.pixel("B", knots))
    np.testing.assert_allclose([p for p, _ in rows], samples, atol=1e-7)
    np.testing.assert_allclose([r["match_px"] for _, r in rows], g.pixel("B", samples), atol=1e-8)
    assert [r["segment"] for _, r in rows] == [0, 0, 1]
    assert all(r["crossing_deg"] > 30 for _, r in rows)


def parallel(x=0, y=0, z=5):
    m = np.eye(4)
    m[:3, 3] = x, y, z
    return dict(width=1600, height=1200, f_px=1000, matrix_world=m.tolist())


def test_mirror_trace_uses_world_symmetry_and_preserves_camera():
    g = Guides(dict(A=parallel(.7, -1.5)), width=1200)
    outer = np.array([[-500, -600, 650], [0, -600, 700], [500, -600, 750]])
    source = .3 * outer[1:] + .7 * outer[:-1]
    copy = g.P["A"].copy()
    other = g.pixel("A", outer * [1, -1, 1])
    pairs = g.mirror_trace("A", g.pixel("A", source), other, noise_px=.5)
    np.testing.assert_allclose([p for p, _ in pairs], source, atol=1.e-7)
    np.testing.assert_array_equal(g.P["A"], copy)
    for p, info in pairs:
        assert info["assumption"] == "bilateral symmetry" and info["sigma_mm"] > 0
        np.testing.assert_allclose(g.pixel("A", p * [1, -1, 1]), info["match_px"], atol=1.e-8)


def test_mirror_trace_refuses_ambiguous_or_missing_observations():
    g = Guides(dict(A=parallel()))
    clicks = [[710, 600], [780, 600]]
    span = [[700, 400], [800, 400]]
    assert all(p is None for p, _ in g.mirror_trace("A", clicks, span))
    g = Guides(dict(A=parallel(y=-2)))
    assert all(p is None for p, _ in g.mirror_trace("A", clicks, [[300, 400], [400, 400]]))
    v, info = g.mirror_trace("A", [[710, 600]], [[650, 500], [760, 500], [680, 510]])[0]
    assert v is None and "Ambiguous" in info["warning"]
    with pytest.raises(ValueError, match="visible"):
        g.mirror_trace("A", [[-1, 600]], span)
    with pytest.raises(ValueError, match="working"):
        Guides({"views": {"A": dict(camera=parallel(y=-2), use="check")}}).mirror_trace("A", clicks, span)


def test_follow_uncertainty_matches_perturbing_click_and_line_normal():
    g = Guides(dict(A=parallel(), B=parallel(1)))
    click = np.array([800, 600])
    path = np.array([[530, 580], [670, 620]])
    normal = np.array([-40, 140]) / np.hypot(40, 140)
    weak, warning = g.follow("A", [click], "B", path)[0]
    assert weak is None and "Weak depth" in warning["warning"] and warning["sigma_mm"] > 100

    def solve(du, dv, dn):
        return g.follow("A", [click + [du, dv]], "B", path + dn * normal, 0.5)[0]

    xyz, info = solve(0, 0, 0)
    np.testing.assert_allclose(xyz, [0, 0, 0], atol=1e-8)
    h = 1e-4
    perturb = [(solve(*a)[0] - solve(*-a)[0]) / (2 * h) for a in h * np.eye(3)]
    assert info["sigma_mm"] == pytest.approx(0.5 * np.linalg.norm(perturb, ord=2), rel=1e-6)
    assert info["sigma_mm"] > 2 * g.tie({"A": click, "B": [600, 600]}, 0.5)[1]["sigma_mm"]
    assert warning["sigma_mm"] == pytest.approx(2 * info["sigma_mm"])


@pytest.mark.parametrize("path, reason", [
    ([[600, 620], [500, 660]], "No epipolar"),
    ([[600, 550], [620, 630], [590, 585]], "Ambiguous"),
    ([[500, 600], [700, 600]], "Tangent"),
    ([[500, 660], [600, 600], [700, 660]], "Tangent"),
    ([[500, 598], [700, 602]], "tangent"),
    ([[1000, 580], [1000, 620]], "behind"),
    ([[799, 580], [799, 620]], "Weak depth"),
])
def test_follow_abstains(path, reason):
    g = Guides(dict(A=parallel(), B=parallel(1)))
    xyz, info = g.follow("A", [[800, 600]], "B", path)[0]
    assert xyz is None and reason in info["warning"]


def test_follow_does_not_choose_between_branches_within_noise():
    g = Guides(dict(A=parallel(), B=parallel(1)))
    path = [[600, 550], [600, 650], [500, 602], [480, 630]]
    clicks = [[800, 600], [800, 580], [800, 610]]
    near, clear, multiple = g.follow("A", clicks, "B", path)
    assert near[0] is None and "noise" in near[1]["warning"]
    assert clear[0] is not None and clear[1]["match_px"] == pytest.approx([600, 580])
    assert multiple[0] is None and multiple[1]["matches"] == 3
    assert g.follow("A", clicks[:1], "B", path, noise_px=0.25)[0][0] is not None


def test_invalid_observations_and_unobservable_geometry():
    g = Guides(dict(A=parallel(), B=parallel(z=4), C=parallel(y=-1)))
    path = [[700, 500], [700, 700]]
    assert "centre" in g.follow("A", [[800, 600]], "A", path)[0][1]["warning"]
    assert "epipole" in g.follow("A", [[800, 600]], "B", path)[0][1]["warning"]
    assert "behind" in g.pair("C", [800, 850], [800, 750])[1]["warning"]
    for bad in (0, -1, True, np.inf, np.nan):
        with pytest.raises(ValueError):
            g.pair("C", *path, noise_px=bad)
        with pytest.raises(ValueError):
            Guides(VIEWS, width=bad)
    with pytest.raises(ValueError):
        g.follow("A", path, "B", [path[0], path[0]])
    with pytest.raises(ValueError):
        g.follow("A", [[800, np.nan]], "B", path)
