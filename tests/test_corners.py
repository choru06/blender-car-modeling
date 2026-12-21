"""Adverse physical profiles, synthetic photographs and proposed editable guide tests."""

from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"))
from corners import proposal
from feature_turn import audit
import numpy as np
from corner_profile import infer, curve_height


def sample(model, width=12, turn=90, sigma=0.06):
    a = np.deg2rad(turn / 2)
    v = np.array([np.cos(a), np.sin(a), 0])
    b = np.outer([20.0, 30.0, 50.0, 70.0], v)
    x = np.linspace(-width * 0.65, width * 0.65, 17)
    y = curve_height(x, width * 0.5, a, model)
    return dict(
        a_mm=(b * [-1, 1, 1]).tolist(),
        b_mm=b.tolist(),
        through_mm=np.c_[x, y, np.zeros_like(x)].tolist(),
        sigma_mm=sigma,
        resolve_width_mm=6,
    )


from corner_pixels import probe
from quality import projection, project
import cv2 as cv


def images(model, mode="", width=12):
    row = sample(model, width)
    x = np.linspace(-22, 22, 301)
    im = {}
    for name, t in zip("ABC", (-0.30, 0.18, 0.48)):
        cam = np.eye(4)
        c, s = np.cos(t), np.sin(t)
        cam[:3, :3] = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        cam[:3, 3] = cam[:3, 2] * 0.55
        P = projection(dict(matrix_world=cam, f_px=4700, width=1000, height=900))
        gray = np.full((900, 1000), 125 if mode == "high" else 215, np.uint8)
        y = curve_height(
            x, width * 0.5, np.pi / 4, "angular" if mode == "regress" and name == "C" else model
        )
        pts = project(P, np.c_[x, y, np.zeros_like(y)] * 0.001)
        cv.polylines(
            gray,
            [np.rint((pts - 0.5) * 16).astype("i")],
            False,
            250 if mode == "high" else 20,
            2,
            cv.LINE_AA,
            4,
        )
        im[name] = dict(P=P, gray=gray, exposure=name, digest=name)
    row.pop("through_mm")
    row.update(kind="path", basis="shut", physical_gap=True, fit=["A", "B"], hold=["C"], sigma_px=0.8)
    return row, im


@pytest.mark.parametrize("kind", ["angular", "rounded", "chamfer"])
@pytest.mark.parametrize("turn", [60.0, 90.0, 114.0])
def test_identical_flanks_different_center(kind, turn):
    row = sample(kind, turn=turn)
    # Rotate and translate the entire section to prevent implicit screen-axis assumptions.
    R = cv.Rodrigues(np.array([0.6, 0.9, -0.7]))[0]
    for k in ("a_mm", "b_mm", "through_mm"):
        row[k] = (row[k] @ R + [1002, 557, -417]).tolist()
    out = infer(row)
    assert out["classification"] == kind
    assert abs(out["turn_deg"] - turn) < 1.0e-6
    if kind == "rounded":
        assert out["radius_mm"] == pytest.approx(6 / np.sin(np.deg2rad(turn / 2)), abs=0.09)


@pytest.mark.parametrize("kind", ["angular", "rounded", "chamfer"])
def test_proposals_are_local_piecewise_and_editable(kind):
    row = dict(
        sample(kind),
        kind="path",
        basis="assembly",
        family="headlamp",
        source="synthetic aperture",
        id="Lamp",
        mirror=True,
    )
    test = infer(row)
    paths, joins = proposal(row, test)
    assert len(paths) == (2 if kind == "angular" else 3)
    assert all(j["type"] == ("tangent" if kind == "rounded" else "corner") for j in joins)
    assert len(joins) == (len(paths) - 1) * 2
    if kind == "rounded":
        assert test["proposal_limit_error_mm"] < 0.07 and test["proposal_base_error_mm"] < 0.25


def test_cannot_claim_small_radius_from_blunt_data():
    r = sample("angular", turn=30, sigma=0.5)
    assert infer(r)["classification"] == "unresolved"
    r = sample("rounded", width=1.1, sigma=0.45)
    assert infer(r)["classification"] == "unresolved"
    r = sample("angular")
    r["through_mm"][8][2] = 3
    with pytest.raises(ValueError):
        infer(r)
    r = sample("rounded")
    r["through_mm"] = r["through_mm"][::-1]
    with pytest.raises(ValueError):
        infer(r)


def test_no_inference_from_flank_or_joint_alone():
    p = np.array([[0.0, 0.0, -500], [0.0, 0.0, 500]])

    def section(t, kind):
        r = sample(kind)
        for k in ("a_mm", "b_mm", "through_mm"):
            r[k] = (np.array(r[k]) + [0, 0, 1000 * (t - 0.5)]).tolist()
        return dict(
            r,
            t=t,
            guide="A",
            role="check" if t == 0.5 else "fit",
            source="synthetic",
            views=["v1", "v2"],
            evidence="registered_section",
        )

    def assess(kind):
        item = dict(
            id="Arc",
            type="hard_edge",
            rails=["A"],
            views=["v1", "v2"],
            stations=[section(t, kind) for t in (0.1, 0.5, 0.9)],
        )
        if kind == "angular":
            item["stations"][1].pop("through_mm")
        issues = []
        audit(item, {"A": p}, {"v1", "v2"}, issues, require_profile=True)
        return {i["code"] for i in issues}

    assert assess("angular") == {"CORNER_SAMPLES"}
    assert assess("rounded") == {"PROFILE_MISMATCH"}
    assert assess("chamfer") == {"PROFILE_CHAMFER"}


@pytest.mark.parametrize("kind", ["angular", "rounded", "chamfer"])
def test_dark_gap_camera_scan_held_view(kind):
    row, im = images(kind)
    p = probe(row, lambda k, r: im[k])
    assert p["classification"] == kind
    assert p["optical"]["views"]["C"]["held_peak_px"] < 1.2
    if kind != "angular":
        assert abs(p["width_mm"] - 12) < 0.2


@pytest.mark.parametrize("mode", ["high", "regress"])
def test_highlight_or_disagreeing_unused_camera(mode):
    row, im = images("rounded", mode)
    p = probe(row, lambda k, r: im[k])
    assert p["classification"] == "unresolved"
    if mode == "high":
        assert p["optical"]["matched"] == 0
    else:
        assert "reserved" in p["reason"]


def test_repeated_exposure_false_claim_and_unconfirmed_bank():
    row, im = images("rounded")
    im["C"]["exposure"] = "A"
    with pytest.raises(ValueError, match="Repeated"):
        probe(row, lambda k, r: im[k])
    row["kind"] = "section"
    with pytest.raises(ValueError, match="confirmed"):
        probe(row, lambda k, r: im[k])
    row.update(kind="path", physical_gap=False)
    with pytest.raises(ValueError, match="confirmed"):
        probe(row, lambda k, r: im[k])
