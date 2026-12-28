"""Synthetic pinholes and independent silhouette scans. No vehicle assets."""

from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
from section_rails import refine_rail


X = np.linspace(-800., 800., 17)
BASE = np.column_stack((X, X * 0, X * 0 + 1000))
BUMP = np.sin(np.linspace(0, np.pi, len(X))) ** 2


def camera(cx, cz=1.):
    # +Y looking at the side, 1 native px per mm on Y=0.
    return dict(width=2400, height=1600, f_px=2000,
                matrix_world=[[1, 0, 0, cx], [0, 0, -1, -2], [0, 1, 0, cz], [0, 0, 0, 1]])


def guide(cx, dz, x=X):
    marks = np.column_stack((1200 - 1000 * cx + x, 800 - np.broadcast_to(dz, len(x))))
    return dict(camera=camera(cx), use="guide", sha256=("ab" if cx < 0 else "cd") * 32,
                features={"belt": dict(edge="up", mark=marks.tolist())})


def pair(dz=5 * BUMP):
    return dict(views=dict(A=guide(-.25, dz), B=guide(.25, dz)))


def refused(data, reason, base=BASE, **kw):
    original = base.tolist()
    points, info = refine_rail(data, "belt", original, **kw)
    assert points is original and original == base.tolist()
    assert not info["accepted"] and reason in info["reason"]
    json.dumps(info, allow_nan=False)
    return info


def test_different_scans_anchored_spans_and_no_mutation():
    z = 3 * np.sin(np.linspace(0, 2 * np.pi, len(X))) ** 2 * np.sign(X)
    # Neither view marks the same physical stations. The second uses a denser trace.
    a = (X[1:] + X[:-1]) / 2
    b = np.linspace(-775, 775, 63)
    data = dict(views=dict(A=guide(-.25, np.interp(a, X, z), a), B=guide(.25, np.interp(b, X, z), b)))
    before = json.dumps(data)
    original = BASE.copy()
    p, info = refine_rail(data, "belt", original, anchors=[8])
    assert info["accepted"] and info["anchors"] == [0, 8, 16]
    assert max(info["cross_rms"].values()) < 1e-7
    np.testing.assert_allclose(p[:, 2], 1000 + z, atol=1e-8)
    np.testing.assert_array_equal(p[::8], BASE[::8])
    np.testing.assert_array_equal(p[:, :2], BASE[:, :2])
    np.testing.assert_array_equal(original, BASE)
    assert json.dumps(data) == before and not np.shares_memory(original, p)
    json.dumps(info, allow_nan=False)


def test_proposal_cannot_cross_an_anchored_return():
    points = np.vstack((BASE, [800, 0, 999], [-700, 0, 999]))
    refused(pair(-5 * BUMP), "intersect", base=points, anchors=[16, 17], modes=1)


def test_disjoint_nonintersecting_return_cannot_take_over_the_projected_edge():
    points = np.vstack((BASE, [800, 12, 999], [-700, 12, 999]))
    refused(pair(-5 * BUMP), "support changed", base=points, anchors=[16, 17], modes=1)


@pytest.mark.parametrize(("lateral", "reason"), [(0, "intersect"), (12, "support changed")])
def test_custom_displacement_checks_the_same_return(lateral, reason):
    from rail_residual import RailResidual

    points = np.vstack((BASE, [800, lateral, 999], [-700, lateral, 999]))
    mode = np.zeros_like(points)
    mode[:17, 2] = -5 * BUMP
    trial, info = RailResidual(pair(-5 * BUMP), "belt").propose(points, [mode])
    assert trial is points and not info["accepted"] and reason in info["reason"]


def test_aim_sources_protected_in_rail_and_custom_modes(tmp_path):
    from rail_residual import RailResidual

    data = pair()
    rig = dict(cameras={k: v["camera"] for k, v in data["views"].items()},
               images=dict(A="a.jpg", B="./a.jpg"))
    for v in data["views"].values():
        v["camera"] = "pose.json"
    src = tmp_path / "job.json"
    src.write_text(json.dumps(data))
    (tmp_path / "pose.json").write_text(json.dumps(rig))
    trial = np.zeros_like(BASE)
    trial[:, 2] = BUMP * 5
    for candidate, info in (RailResidual(src, "belt").propose(BASE, [trial]),
                            refine_rail(src, "belt", BASE)):
        assert candidate is BASE and not info["accepted"] and "independent" in info["reason"]
    rig["images"]["B"] = "b.jpg"
    (tmp_path / "pose.json").write_text(json.dumps(rig))
    data["views"]["C"] = dict(use="check", image="a.jpg")
    src.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="held"):
        RailResidual(src, "belt")
    with pytest.raises(ValueError, match="held"):
        refine_rail(src, "belt", BASE)


def test_guide_photo_keeps_its_filename_when_an_aim_view_supplies_only_a_path(tmp_path):
    data = pair()
    a, b = data["views"].values()
    (tmp_path / "physical.jpg").write_bytes(b"test digest only")
    a.update(image="physical.jpg")
    del a["sha256"]
    rig = dict(cameras={"B": b["camera"]}, images={"B": "./physical.jpg"})
    b.update(camera="aim.json")
    (tmp_path / "aim.json").write_text(json.dumps(rig))
    src = tmp_path / "job.json"
    src.write_text(json.dumps(data))
    _, info = refine_rail(src, "belt", BASE)
    assert not info["accepted"] and "independent" in info["reason"]


def test_inline_camera_image_belongs_to_the_reference_directory(tmp_path):
    from rail_residual import RailResidual

    data = pair()
    data["views"]["A"]["camera"]["image"] = "./protected.png"
    data["views"]["hold"] = dict(use="check", image="protected.png")
    src = tmp_path / "job.json"
    src.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="held"):
        RailResidual(src, "belt")
    with pytest.raises(ValueError, match="held"):
        refine_rail(src, "belt", BASE)


def test_true_depth_is_supported_by_opposite_pixel_shifts():
    data = pair()
    for v, cz in zip(data["views"].values(), [.50, 1.50]):
        v["camera"] = camera(0, cz)
        scale = 2000 / (2000 + 8 * BUMP)
        pixels = np.column_stack((1200 + X * scale, 800 - (1000 - 1000 * cz) * scale))
        v["features"]["belt"]["mark"] = pixels.tolist()
    p, info = refine_rail(data, "belt", BASE, axes="Y")
    assert info["accepted"]
    np.testing.assert_allclose(p[:, 1], 8 * BUMP, atol=.1)
    np.testing.assert_array_equal(p[:, [0, 2]], BASE[:, [0, 2]])


def test_joint_depth_and_height_share_one_cap_and_stay_inside_package():
    base = BASE.copy()
    base[:, 2] -= 500 * (X / 800) ** 2
    target = base + BUMP[:, None] * [0, 8, 8]
    data = pair()
    for cx, v in zip([-.25, .25], data["views"].values()):
        v["camera"] = camera(cx, 1.25)
        scale = 2000 / (2000 + target[:, 1])
        pixels = np.column_stack((1200 + scale * (X - 1000 * cx), 800 - scale * (target[:, 2] - 1250)))
        v["features"]["belt"]["mark"] = pixels.tolist()
    p, info = refine_rail(data, "belt", base, axes="YZ", modes=1)
    assert info["accepted"] and np.all(p[8, 1:] > base[8, 1:])
    assert 9.99 < np.linalg.norm(p - base, axis=1).max() <= 10
    refused(data | dict(dimensions=dict(width=12)), "hard dimensions", base, axes="YZ", modes=1)


@pytest.mark.parametrize("edge", ["up", "down", "left", "right"])
def test_turn_back_and_scan_aligned_edge_use_outer_support(edge):
    side = edge in ("left", "right")
    layer = 200 if edge in ("left", "down") else -200
    base = np.vstack([BASE, [800, 0, 1000 + layer], [-700, 0, 1000 + layer]])
    data = pair()
    if side:
        base[:, 0], base[:, 2] = base[:, 2] - 1000, 1000 - base[:, 0]
    for v in data["views"].values():
        entry = v["features"]["belt"]
        entry["edge"] = edge
        if side:
            x0 = 1200 - 1000 * v["camera"]["matrix_world"][0][3]
            entry["mark"] = np.column_stack((x0 + 5 * BUMP, 800 + X))[1:-1].tolist()
    p, info = refine_rail(data, "belt", base, anchors=[16, 17], axes="X" if side else "Z")
    assert info["accepted"]
    np.testing.assert_allclose((p - base)[:17, 0 if side else 2], 5 * BUMP, atol=1e-8)
    np.testing.assert_array_equal(p[16:], base[16:])


def test_uneven_spacing_physical_motion_and_curvature_limit():
    x = np.array([-800, -710, -690, -420, -50, 0, 12, 110, 360, 750, 800])
    base = np.column_stack((x, x * 0., x * 0. + 1000))
    profile = np.sin(np.pi * (x + 800) / 1600) ** 2
    data = dict(views={k: guide(cx, 20 * profile, x) for k, cx in zip("AB", [-.25, .25])})
    for smooth in [50., 500.]:
        p, info = refine_rail(data, "belt", base, modes=1, max_move_mm=6, smooth_mm=smooth)
        assert info["accepted"] and info["peak_mm"] <= 6
        spacing = np.diff(x)
        w = (spacing[1:] + spacing[:-1]) / 2
        k = np.sqrt(np.average((np.diff(np.diff(profile) / spacing) / w) ** 2, weights=w))
        np.testing.assert_allclose(p[:, 2] - 1000, profile * 6 / np.hypot(1, smooth ** 2 * k), atol=1e-9)


def test_miss_is_named_and_never_clamped_to_the_end():
    data = pair()
    data["views"]["B"]["features"]["belt"]["mark"][0][0] -= 1
    assert refused(data, "Missing scan")["missing"] == {"B": [0]}
    bad = BASE.copy()
    bad[8, 2] = 1801
    refused(pair(), "outside image", bad)
    bad[8, 1] = -3000
    refused(pair(), "behind", bad)


def test_envelope_contact_and_bounds_never_clamp_or_displace_a_datum():
    refused(pair() | dict(dimensions=dict(height=1002)), "outside hard dimensions")
    refused(pair() | dict(dimensions=dict(height=1000)), "locked")
    refused(pair() | dict(dimensions=dict(length=1550, wheelbase=1200, front=150)), "Initial")
    refused(pair(), "outside hard dimensions", bounds_mm=[[-800, -1, 980], [800, 1, 1002]])
    data = pair(40 * BUMP)
    x = X / 10
    for cx, v in zip([-.25, .25], data["views"].values()):
        v.update(guide(cx, 40 * BUMP, x))
    refused(data, "Abrupt", BASE * [.1, 1, 1], modes=1, max_move_mm=40, smooth_mm=5)


def test_per_mark_budget_local_regression_and_smaller_disclosed_setback():
    dz = 6 * BUMP
    dz[8] = 0
    data = pair(dz)
    refused(data, "local regression at mark 8", modes=1)
    data["views"]["A"]["features"]["belt"]["per_1000"] = .2
    refused(data, "per_1000", modes=1)
    dz[8] = 2
    _, info = refine_rail(pair(dz), "belt", BASE, modes=1)
    assert info["accepted"] and info["worse"]["A"][0]["mark"] == 8
    loss = info["worse"]["A"][0]
    assert 0 < abs(loss["after"]) - abs(loss["before"]) < 1


def test_pooled_fit_cannot_hide_disagreement_noise_or_duplicate_scans():
    for b in [-3, 7]:
        data = pair(3 * BUMP)
        data["views"]["B"] = guide(.25, b * BUMP)
        refused(data, "independently", modes=1)
    refused(pair(.5 * BUMP), "noise", modes=1)
    data = pair()
    for v in data["views"].values():
        entry = v["features"]["belt"]
        entry["mark"] = [entry["mark"][8]] * 6
    refused(data, "distinct moving scans", modes=1)


def test_populated_span_cannot_mask_single_scan_on_neighbour():
    dz = 3 * np.sin(np.linspace(0, 2 * np.pi, len(X))) ** 2
    use = [1, 2, 3, 5, 6, 7, 12]
    data = dict(views={k: guide(cx, dz[use], X[use]) for k, cx in zip("AB", [-.25, .25])})
    refused(data, "distinct moving scans", anchors=[8], modes=1)


def test_respect_feature_side_and_perspective_budgets():
    data = pair()
    a, b = [v["features"]["belt"] for v in data["views"].values()]
    a["side"] = "left"
    refused(data, "hard dimensions", BASE + [0, 5, 0])
    b["side"] = "right"
    with pytest.raises(ValueError, match="sides disagree"):
        refine_rail(data, "belt", BASE)
    b["mm"] = 1
    with pytest.raises(ValueError, match="per_1000"):
        refine_rail(data, "belt", BASE)


@pytest.mark.parametrize("alias", ["pose", "hash", "copy", "weak"])
def test_aliases_and_weak_depth_are_not_independent(monkeypatch, alias):
    data = pair()
    a, b = data["views"].values()
    if alias == "pose":
        b["camera"] = dict(a["camera"], f_px=2100)
        b["features"] = a["features"]
    if alias == "hash":
        b["sha256"] = a["sha256"].upper()
    if alias == "copy":
        monkeypatch.setattr(Path, "is_file", lambda p: p.suffix == ".jpg")
        monkeypatch.setattr(Path, "open", lambda *a: BytesIO(b"one image"))
        for k, v in data["views"].items():
            v.pop("sha256")
            v["image"] = k + ".jpg"
    if alias == "weak":
        a["camera"], b["camera"] = camera(0), camera(.0001)
        a["features"] = guide(0, 5 * BUMP)["features"]
        b["features"] = guide(.0001, 5 * BUMP)["features"]
    refused(data, "depth" if alias == "weak" else "independent")


def test_relative_aim_inputs_checks_and_unlabelled_views_are_never_opened(monkeypatch):
    data = pair()
    directory = Path.cwd() / "guides"
    poses = {k: v["camera"] for k, v in data["views"].items()}
    for v in data["views"].values():
        v["camera"] = "aim.json"
    data["views"].update(C=dict(use="check", camera="unused.json", image="unused.jpg", features=None),
                         D=dict(camera="unlabelled.json", features=None),
                         E=dict(use="held", camera=camera(.05), features=None))
    files = {directory / "marks.json": data, directory / "aim.json": {"cameras": poses}}
    monkeypatch.setattr(Path, "read_text", lambda p, **kw: json.dumps(files.pop(p)))
    _, info = refine_rail(directory / "marks.json", "belt", BASE)
    assert not files and info["accepted"] and info["views"] == ["A", "B"]
    refused(pair(), "independent", views="A")


def test_no_missing_identity_hash_mismatch_or_reserved_evidence(monkeypatch):
    data = pair()
    a = data["views"]["A"]
    del a["sha256"]
    with pytest.raises(ValueError, match="sha256"):
        refine_rail(data, "belt", BASE)
    a["sha256"] = "ab" * 32
    for alias in [dict(camera=a["camera"]), dict(sha256=a["sha256"])]:
        data["views"]["C"] = dict(use="check", features=None, **alias)
        with pytest.raises(ValueError, match="held"):
            refine_rail(data, "belt", BASE, views=["A", "B"])
    a["image"] = "a.jpg"
    data["views"]["C"] = dict(use="held", image="temp/../a.jpg")
    with pytest.raises(ValueError, match="held"):
        refine_rail(data, "belt", BASE)
    del data["views"]["C"]
    monkeypatch.setattr(Path, "is_file", lambda p: p.suffix == ".jpg")
    monkeypatch.setattr(Path, "open", lambda *a: BytesIO(b"changed"))
    with pytest.raises(ValueError, match="hash changed"):
        refine_rail(data, "belt", BASE)


def test_separate_held_camera_files_before_loading(monkeypatch):
    data = pair()
    data["views"]["C"] = dict(use="check", camera="camera.json")
    data["views"]["A"]["camera"] = "tmp/../camera.json"
    monkeypatch.setattr(Path, "read_text", lambda *a, **kw: pytest.fail("unexpected camera read"))
    with pytest.raises(ValueError, match="shared held camera"):
        refine_rail(data, "belt", BASE)


@pytest.mark.parametrize("kw", [
    dict(modes=4), dict(modes=True), dict(axes="ZZ"), dict(axes=""), dict(anchors=[3.2]),
    dict(anchors=[-1]), dict(max_move_mm=0), dict(smooth_mm=float("nan")), dict(views=["unused"]),
    dict(bounds_mm=[[0, 0, 0], [-1, 0, 0]]),
])
def test_invalid_controls(kw):
    with pytest.raises(ValueError):
        refine_rail(pair(), "belt", BASE, **kw)


def test_closed_and_degenerate_controls():
    for points in (BASE[:2], np.vstack((BASE, BASE[0])), BASE[[0, 2, 2, 4]]):
        with pytest.raises(ValueError, match="open rail"):
            refine_rail(pair(), "belt", points)
