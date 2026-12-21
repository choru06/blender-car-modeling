"""Controls for 3D guide refinement and false evidence."""

import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"))
from seam_fixture import experiment
from seamfit import refine
from curve_math import basis


def trial(mode):
    a, P, frames, gt = experiment(mode)
    if mode == "twin":
        a["cage_mm"] = gt.tolist()
        a["search_mm"] = 28
    issues = []
    report = refine(a, P, frames, dict(min_angle_deg=14), issues)
    return report, {d["code"] for d in issues}, gt


def test_subd_shape():
    item, errors, gt = trial("gap")
    assert not errors and item["support_fraction"] > 0.9
    B = basis(len(gt), np.linspace(0, 1, 801))
    before, after = [np.linalg.norm(B @ (item[k] - gt), axis=1) for k in ("before_mm", "proposed_mm")]
    assert before.max() > 15 and after.max() < 3.5
    assert np.array_equal(item["before_mm"][[0, -1]], item["proposed_mm"][[0, -1]])
    assert all(v["matched"] > 0.9 for v in item["hold_after"].values())


@pytest.mark.parametrize("mode", ["dark", "glare", "empty", "missing", "twin"])
def test_unsafe_samples(mode):
    item, errors, _ = trial(mode)
    assert "SEAM_NO_CONSENSUS" in errors
    assert "SEAM_FROZEN" in errors
    assert np.allclose(item["moves_mm"], 0)
    if mode == "twin":
        assert item["reasons"]["competing_lines"] > 50


def test_holdout_never_moved():
    item, _, _ = trial("gap")
    alt, errors, _ = trial("bad_hold")
    assert np.array_equal(alt["moves_mm"], item["moves_mm"])
    assert "SEAM_HOLDOUT" in errors


@pytest.mark.parametrize("what", ["wheel", "bright", "camera", "mirror", "negative"])
def test_invalid_inputs(what):
    rail, mat, im, gt = experiment("gap")
    if what == "wheel":
        rail["kind"] = "wheel"
    if what == "bright":
        rail["evidence"] = "reflection"
    if what == "camera":
        rail["hold"]["ForeP~"] = [0, 0.5]
    if what == "mirror":
        rail["mirror"] = False
    if what == "negative":
        rail["sigma_px"] = -1
    with pytest.raises(ValueError):
        refine(rail, mat, im, dict(min_angle_deg=14), [])
