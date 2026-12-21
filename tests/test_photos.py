"""End-to-end and adverse cases. Solver truth lives only in tests."""

from pathlib import Path
from copy import deepcopy
import numpy as np
import pytest
import cv2 as cv
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"))

from rig import make
from quality import project, projection, intersect
from photo_data import prepare
from calibration import calibrate, quality_point, policy
from network import assemble
from evidence import inspect_lips
from curve_math import detect_shape, fit, join_check
from measure import point_hints, profile_hints


@pytest.fixture(scope="module")
def rigdata(tmp_path_factory):
    root = tmp_path_factory.mktemp("capture")
    case, truth = make(root)
    issues = []
    views, tracks, im = prepare(deepcopy(case), root, issues)
    pr, P = calibrate(case, views, tracks, issues)
    assert not issues, issues
    return root, case, truth, views, tracks, im, pr, P


def codes(issues):
    return {v["code"] for v in issues}


def test_centers_and_lenses(rigdata):
    root, case, truth, views, tracks, im, pr, P = rigdata
    for tag, c in pr["cameras"].items():
        assert abs(c["f_px"] / truth[tag]["f"] - 1) < 0.012
        assert np.linalg.norm(np.array(c["matrix_world"])[:3, 3] - truth[tag]["eye"]) < 0.1
        assert np.linalg.norm(projection(c) - P[tag]) < 1.0e-5
        assert c["validation"]["maximum"] < 3.0
    for tag, rec in pr["validation_points"].items():
        assert np.linalg.norm(rec["xyz"] - truth[tag]) < 0.005


def test_independent_control_depth(rigdata):
    _, cfg, truth, views, tracks, im, pr, P = rigdata
    rec, spec, paths = assemble(cfg, tracks, P, im, pr["limits"])
    assert not rec["issues"], rec["issues"]
    assert len(spec["rails"]) == 3
    for k, p in rec["tracks"].items():
        assert np.linalg.norm(p["xyz"] - truth[k]) < 0.004
        assert p["photo_count"] == 4
    assert rec["rails"]["hood"]["edges"]["diversity"]["paint"] == ["black", "blue", "red", "silver"]


def test_non_identical_calibration_sides(rigdata):
    root, cfg, truth, views, tracks, im, pr, P = rigdata
    case = deepcopy(cfg)
    tags = deepcopy(tracks)
    for t in tags.values():
        if t["role"] in ("rail", "probe"):
            t["observations"] = {k: v for k, v in t["observations"].items() if not k.endswith("~")}
    rec, _, _ = assemble(case, tags, P, im, pr["limits"])
    assert {"OPPOSITE_UNVERIFIED", "NO_OPPOSITE_PROBE"} <= codes(rec["issues"])


@pytest.mark.parametrize(
    "bad,expected",
    [
        ("mirror", "MIRROR_TRANSFER"),
        ("swap", "RAY_MISMATCH"),
        ("bump", "PROBE_MISS"),
        ("drift", "HELD_VIEW_MISS"),
        ("split", "JUNCTION_GAP"),
        ("reuse", "ValueError"),
        ("probe", "NO_MIDSPAN_PROBE"),
        ("highlight", "UNCONFIRMED_FEATURE"),
        ("wrong_panel", "ValueError"),
    ],
)
def test_marks(rigdata, bad, expected):
    root, cfg, truth, views, tracks, im, pr, P = rigdata
    case = deepcopy(cfg)
    tags = deepcopy(tracks)
    other = np.array(truth["hood6"]) + [0.07, 0.055, -0.04]
    if bad == "mirror":
        for k in tags["hood6"]["observations"]:
            if k.endswith("~"):
                tags["hood6"]["observations"][k] = project(P[k], other).tolist()
    if bad == "swap":
        tags["hood6"]["observations"]["ForeN~"] = tags["hood8"]["observations"]["ForeN"]
    if bad == "bump":
        for k in tags["hood5"]["observations"]:
            tags["hood5"]["observations"][k] = project(P[k], other).tolist()
    if bad == "drift":
        tags["hood6"]["observations"]["ForeP"][0] += 17
    if bad == "split":
        case["joints"][0]["b"] = "cowl:end"
    if bad == "reuse":
        case["rails"][0]["probes"][0] = "hood2"
    if bad == "probe":
        case["rails"][0]["probes"] = []
    if bad == "highlight":
        case["rails"][0]["provenance"] = "highlight"
    if bad == "wrong_panel":
        case["photos"]["AftP"]["parts"] = {"hood": "facelift"}
        case["rails"][0].update(part="hood", part_version="early")
    if expected == "ValueError":
        with pytest.raises(ValueError):
            assemble(case, tags, P, im, pr["limits"])
    else:
        rec, _, _ = assemble(case, tags, P, im, pr["limits"])
        assert expected in codes(rec["issues"])


def test_parallel_and_same_images(rigdata):
    cfg = policy({})
    V = np.array([[160.0, 0, 0, 420], [0, 0, -160, 240], [0, 0, 0, 1]])
    with pytest.raises(ValueError, match="parallel"):
        intersect(dict(one=V, two=V), dict(one=[1, 2], two=[1, 2]))
    _, _, _, _, tags, _, _, P = rigdata
    issue = []
    o = {k: v for k, v in tags["hood2"]["observations"].items() if k.startswith("ForeN")}
    quality_point("test", o, P, cfg, issue)
    assert "ONE_PHYSICAL_VIEW" in codes(issue)


def test_fake_cloned_photo(rigdata):
    root, cfg, *_ = rigdata
    case = deepcopy(cfg)
    case["photos"]["ForeN"]["image"] = case["photos"]["AftN"]["image"]
    issues = []
    prepare(case, root, issues)
    assert "DUPLICATE_PHOTO" in codes(issues)


def test_bad_crop_or_variant(rigdata):
    root, cfg, *_ = rigdata
    case = deepcopy(cfg)
    case["photos"]["ForeP"]["size"] = [1440, 884]
    with pytest.raises(ValueError, match="size mismatch"):
        prepare(case, root, [])
    case = deepcopy(cfg)
    case["photos"]["ForeP"]["variant"] = "hardtop"
    case["photos"]["ForeN"]["frame"] = "unknown"
    issues = []
    prepare(case, root, issues)
    assert {"VARIANT_CONFLICT", "CROP_UNKNOWN"} <= codes(issues)


def test_hiding_decal_and_glare(rigdata):
    root, cfg, truth, views, tracks, images, pr, P = rigdata
    for mode in ("glare", "hidden", "flat", "clipped"):
        im = {k: np.full_like(v, 255 if mode == "clipped" else 64) for k, v in images.items()}
        if mode == "glare":
            for k, v in im.items():
                s = project(P[k], np.array([truth["hood" + str(i)] for i in range(13)]))
                cv.polylines(v, [s.astype("int32")], False, (245, 243, 237), 4)
        if mode == "hidden":
            im["ForeN"] = images["ForeN"]
        rec, _, _ = assemble(cfg, tracks, P, im, pr["limits"])
        assert "SEAM_HIDDEN" in codes(rec["issues"]), mode
    c = deepcopy(cfg)
    c["rails"].append(dict(id="sky", kind="reflection"))
    c["rails"].append(dict(id="spokes", kind="spoke"))
    rec, spec, paths = assemble(c, tracks, P, images, pr["limits"])
    assert sorted(rec["ignored"]) == ["sky", "spokes"] and not set(paths) & set(rec["ignored"])


def test_gap_metric(rigdata):
    _, case, _, _, _, _, pr, P = rigdata
    cfg = dict(pr["limits"], noise_px=0.04)
    for width, expect in [(0.004, False), (0.015, True)]:
        pair = {}
        for key, sign in zip("ab", [-1, 1]):
            pair[key] = {
                k: project(V, [0.2, 0.3, 0.7 + sign * width / 2])
                for k, V in P.items()
                if not k.endswith("~")
            }
        issues = []
        rail = dict(id="hood", gap_range_mm=[2, 6], lips=[pair])
        r = inspect_lips(
            rail, np.array([[0, 0.3, 0.7], [0.6, 0.3, 0.7]]), P, case["photos"], cfg, issues
        )
        assert ("GAP_OR_CENTER" in codes(issues)) == expect
        np.testing.assert_allclose(r[0]["width_mm"], width * 1000, atol=0.01)


def test_joint_and_shape():
    c = policy({})
    a = np.array([[0.0, 0, 0], [0.25, 0, 0], [0.5, 0, 0]])
    b = np.array([[0.5, 0, 0], [0.6, 0.1, 0]])
    issues = []
    join_check(dict(a="a:end", b="b:start", type="tangent"), dict(a=a, b=b), c, issues)
    assert "JUNCTION_TANGENT" in codes(issues)
    t = np.linspace(0, 1, 201)
    p = np.column_stack([t, np.zeros(201), 0.02 * np.sin(t * 20 * np.pi)])
    detect_shape("wiggle", p, a, False, c, issues)
    assert "CURVE_KINK" in codes(issues)
    with pytest.raises(ValueError):
        fit(np.zeros((4, 3)), 0.01)
    with pytest.raises(ValueError):
        fit(a, 0.004, maxcv=1)


@pytest.mark.parametrize("style", ["van", "compact"])
def test_new_vehicles(tmp_path, style):
    cfg, truth = make(tmp_path, noise=0.14, style=style)
    issues = []
    views, tracks, images = prepare(cfg, tmp_path, issues)
    pr, P = calibrate(cfg, views, tracks, issues)
    assert not issues, issues
    for k, r in pr["cameras"].items():
        assert abs(r["f_px"] / truth[k]["f"] - 1) < 0.012


def test_check_does_not_fit(rigdata):
    root, cfg, truth, views, tracks, images, pr, P = rigdata
    case = deepcopy(cfg)
    case["tracks"]["c0"]["observations"]["ForeP"][0] += 65.0
    issues = []
    v, t, im = prepare(case, root, issues)
    data, p = calibrate(case, v, t, issues)
    np.testing.assert_allclose(p["ForeP"], P["ForeP"], atol=0.00001)
    assert "VIEW_REJECTED" in codes(issues)


def test_extrapolated_terminal(rigdata):
    _, cfg, truth, views, tracks, images, pr, P = rigdata
    t = deepcopy(tracks)
    obs = t["belt12"]["observations"]
    # Geometrically consistent marks that float beyond every real edge.
    for key in obs:
        obs[key] = project(P[key], np.array(truth["belt12"]) + [0.158, 0.02, 0.012]).tolist()
    rec, _, _ = assemble(cfg, t, P, images, pr["limits"])
    assert "ENDPOINT_UNSUPPORTED" in codes(rec["issues"])


def test_depth_hint_and_ribs(rigdata):
    _, cfg, truth, views, tracks, images, pr, P = rigdata
    obs = tracks["hood6"]["observations"]
    case = dict(pose=pr, synthetic=True)
    req = {
        "points": {
            "new": dict(
                observations={k: obs[k] for k in ("ForeP", "ForeN")}, evidence="physical", mirror=True
            )
        }
    }
    r = point_hints(cfg, case, req)
    assert r["status"] == "REVIEW" and "PREDICTION_ONLY" in codes(r["issues"])
    pred = r["points"]["new"]["positions"]["AftN~"]
    assert not pred["observed"] and np.linalg.norm(pred["raw_px"] - obs["AftN~"]) < 3
    req["points"]["new"]["observations"] = obs
    req.update(
        sections=[
            dict(id="crown", role="check", out=[0, 0, 1], u=0.45, samples=[dict(point="new", v=0.5)])
        ],
        sag_mm=0.01,
    )
    r = profile_hints(cfg, case, req)
    assert not r["ribs"] and "RIB_UNRESOLVED" in codes(r["issues"])
    req["sag_mm"] = 25
    assert profile_hints(cfg, case, req)["ribs"]
    req["points"]["new"]["evidence"] = "reflection"
    with pytest.raises(ValueError, match="stable physical"):
        profile_hints(cfg, case, req)


def test_far_surface_gate(rigdata):
    _, cfg, truth, views, tracks, images, pr, P = rigdata
    t = deepcopy(tracks)
    obs = t["hood10"]["observations"]
    for k in list(obs):
        if k.endswith("~"):
            obs[k] = project(P[k], np.array(truth["hood10"]) + [0.0, 0.0, 0.03]).tolist()
    rec, _, _ = assemble(cfg, t, P, images, pr["limits"])
    assert "MIRROR_3D_MISS" in codes(rec["issues"])
