"""Known, independent Blender camera with a shifted principal point. No photo files."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
from mesh_study import Study
from photo_pose import register
from quality import write
from shape_view import Camera


LENS = dict(size=[1600, 1080], f_px=2000.5, principal=[766.4, 493.2])
WORLD = [[.8, .168, -.576, -4.608], [-.6, .224, -.768, -6.144], [0, .96, .28, 2.84], [0, 0, 0, 1]]
XYZ = np.array([
    [-1300, -790, 0], [1300, -790, 0], [-1940, 540, 740], [-1900, -650, 700],
    [-780, -700, 1020], [-760, 700, 1010], [430, 570, 1450], [810, -620, 1330],
    [1830, -680, 950], [1930, 450, 890], [1300, 760, 320], [-1420, 740, 330],
], float)


def clicks(xyz=XYZ, world=WORLD, **lens):
    spec = dict(LENS, **lens)
    pose = dict(width=1600, height=1080, matrix_world=world, f_px=spec["f_px"], principal=spec["principal"])
    return Camera(dict(size=spec["size"], camera=pose), {}).project(xyz)[0]


def pairs(points, pixels):
    return {f"point {i}": (x, p) for i, (x, p) in enumerate(zip(points, pixels))}


def test_recovery_and_study_before_geometry(tmp_path):
    uv = clicks()
    camera, info = register(pairs(XYZ[:8], uv), **LENS)
    json.dumps([camera, info], allow_nan=False)
    assert info["rms_px"] < 1.e-6 and not info["rejected"] and not info["checks_px"]
    assert 0 < info["centre_sigma_mm"] < 25 and 0 < info["rotation_sigma_deg"] < .2
    np.testing.assert_allclose(camera["matrix_world"], WORLD, atol=1.e-7)
    view = dict(camera=camera, size=LENS["size"])
    np.testing.assert_allclose(Camera(view, {}).project(XYZ)[0], uv, atol=1.e-6)
    d = dict(length=4200, width=1800, height=1500, wheelbase=2600, front=740,
             diameter=640, section=220, track=[1580, 1520])
    file = tmp_path / "guide.json"
    write(file, dict(dimensions=d, views=dict(P=dict(camera=camera))))
    np.testing.assert_allclose(Study(file).guides().pixel("P", XYZ), uv, atol=1.e-6)


def test_outliers_refit_and_check_only_veto():
    uv = clicks()
    noisy = uv.round()
    noisy[[1, 6]] += [[125, -82], [-90, 127]]
    controls = pairs(XYZ[:10], noisy)
    camera, info = register(controls, **LENS)
    assert info["rejected"] == ["point 1", "point 6"]
    assert info["inliers"] == [k for k in controls if k not in info["rejected"]]
    reprojection = Camera(dict(size=LENS["size"], camera=camera), {}).project(XYZ)[0]
    assert np.linalg.norm(reprojection - uv, axis=1).max() < 1
    residuals = np.linalg.norm(reprojection[:10] - noisy[:10], axis=1)
    np.testing.assert_allclose([info["errors_px"][k] for k in controls], residuals)
    tested, more = register(controls, checks={"rim L": (XYZ[11], uv[11] + [1, 0])}, **LENS)
    assert tested == camera and list(more["checks_px"]) == ["rim L"]
    assert 0 < more["checks_px"]["rim L"] < 2
    with pytest.raises(ValueError, match="rim L"):
        register(controls, checks={"rim L": (XYZ[11], uv[11] + [7, 0])}, **LENS)


def test_checks_cannot_pad_support_or_repeat_a_control():
    uv = clicks()
    small = pairs(XYZ[:5], uv)
    with pytest.raises(ValueError, match="controls"):
        register(small, checks={"extra": (XYZ[5], uv[5])}, **LENS)
    for check in ({"point 0": (XYZ[9], uv[9])}, {"alias": (XYZ[0], uv[9])}, {"alias": (XYZ[9], uv[0])}):
        with pytest.raises(ValueError, match="separate|distinct"):
            register(pairs(XYZ[:8], uv), checks=check, **LENS)


def test_spread_in_3d_and_pixels_including_after_rejection():
    flat = XYZ.copy()
    flat[:, 2] = 750 + flat[:, 0] * .17 + flat[:, 1] * .2
    uv = clicks(flat)
    for height in (0, 1, 600):
        flat[-1, 2] += height
        with pytest.raises(ValueError, match="Planar"):
            register(pairs(flat, uv), **LENS)
    with pytest.raises(ValueError, match="clustered"):
        register(pairs(XYZ * .001, clicks()), **LENS)
    for pixels in (clicks() * .03, np.column_stack((clicks()[:, 0], clicks()[:, 0] * .6))):
        with pytest.raises(ValueError, match="image spread"):
            register(pairs(XYZ, pixels), **LENS)


def test_behind_even_if_rejected_or_held():
    rows = pairs(XYZ, clicks())
    wrong = {"behind": ([-5800, -8200, 3400], [600, 520])}
    with pytest.raises(ValueError, match="behind"):
        register(rows, checks=wrong, **LENS)
    with pytest.raises(ValueError, match="behind"):
        register({**rows, **wrong}, **LENS)


def test_gross_errors_and_weak_long_lens():
    uv = clicks()
    with pytest.raises(ValueError):
        register(pairs(XYZ, uv), **dict(LENS, f_px=1100))
    uv[::2] += [140, 100]
    with pytest.raises(ValueError):
        register(pairs(XYZ, uv), **LENS)
    world = np.array(WORLD)
    world[:3, 3] += 112 * world[:3, 2]
    lens = dict(LENS, f_px=30000)
    with pytest.raises(ValueError, match="Weak pose"):
        register(pairs(XYZ, clicks(world=world, **lens)), **lens)


@pytest.mark.parametrize("options", [
    dict(size=[1600, 1080.5]), dict(f_px=0), dict(f_px=np.inf), dict(principal=[0, np.nan]),
    dict(noise_px=0), dict(noise_px=100), dict(checks=[]),
])
def test_invalid_lens_and_options(options):
    with pytest.raises(ValueError):
        register(pairs(XYZ, clicks()), **dict(LENS, **options))


@pytest.mark.parametrize("bad", [None, ([1, 2], [10, 20]), ([0, np.nan, 2], [0, 0]),
                                 ([1, 2, 3], [1600, 5]), ([1, 2, 3], [-.01, 0])])
def test_malformed_or_off_frame_pair(bad):
    with pytest.raises(ValueError):
        register(dict(pairs(XYZ, clicks()), extra=bad), **LENS)
