import sys, json
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"))
from cabin import assess
from photos import audit


def interior(seed=28, wide_blank=False):
    rng = np.random.default_rng(seed)
    W, H = (1600, 1100) if wide_blank else (1000, 880)
    datums = {}
    coords = {}
    for i, (x, y, z) in enumerate(
        [
            (-1.1, 0.68, 0.56),
            (-0.83, 0.675, 1.0),
            (-0.53, 0.61, 1.36),
            (-0.48, 0.65, 0.7),
            (-0.78, 0.36, 0.29),
            (-0.42, 0.29, 0.25),
            (-0.65, 0.23, 1.42),
            (-0.97, 0.13, 0.97),
            (-1.08, 0.51, 0.47),
            (-0.64, 0.53, 1.19),
            (-0.72, 0.48, 0.73),
            (-0.8, 0.17, 0.28),
        ]
    ):
        for side in (-1, 1):
            key = f"fixed{i}" + ("P" if side > 0 else "N")
            coords[key] = np.array([x, y * side, z])
            datums[key] = dict(
                xyz_mm=(coords[key] * 1000).tolist(),
                role="anchor" if i < 8 else "check",
                source="measured",
                **{
                    "class": [
                        "pillar",
                        "opening",
                        "roof",
                        "sill",
                        "floor",
                        "rail_mount",
                        "roof",
                        "windscreen",
                    ][i % 8]
                },
            )
    cabin = dict(
        drive="LHD",
        variant="base",
        datums=datums,
        length_checks=[dict(a="fixed0P", b="fixed0N", mm=1360, tolerance_mm=2, source="measured")],
    )
    cfg = dict(
        mode="cabin",
        cabin=cabin,
        tracks={},
        photos={},
        synthetic=True,
        limits=dict(noise_px=0.35, check_px=2.0, worst_px=4.0),
    )
    features = {
        "top": [-0.26, -0.36, 1.062],
        "bottom": [-0.26, -0.36, 0.702],
        "seatA": [-0.29, 0.18, 0.425],
        "seatB": [-0.29, 0.62, 0.425],
    }
    for k in features:
        cfg["tracks"][k] = dict(
            role="check",
            moving_part="wheel" if k in ("top", "bottom") else "passenger_seat",
            observations={},
        )
    cabin["components"] = [
        dict(id="wheel diameter", a="top", b="bottom", mm=360, tolerance_mm=5, source="measured"),
        dict(id="seat width", a="seatA", b="seatB", mm=440, tolerance_mm=5, source="measured"),
    ]
    truth = {}
    for i, (name, eye, f, d) in enumerate(
        [
            ("driver", [0.49, -0.34, 1.08], 665, -0.12),
            ("passenger", [0.46, 0.31, 1.09], 660, -0.13),
            ("rear", [1.44, 0.02, 1.23], 1110, -0.06),
        ]
    ):
        eye = np.array(eye)
        z = np.array([-0.71, 0, 0.83]) - eye
        z /= np.linalg.norm(z)
        x = np.cross(z, [0.0, 0.0, 1.0])
        x /= np.linalg.norm(x)
        R = np.stack([x, np.cross(z, x), z])

        def project(p):
            X = R @ (np.array(p) - eye)
            uv = X[:2] / X[2]
            uv = uv * (1 + d * sum(uv**2)) * f + [W / 2, H / 2] + rng.normal(0, 0.1, 2)
            assert (uv >= 0).all() and (uv < [W, H]).all(), uv
            return uv.tolist()

        photo = dict(
            size=[W, H],
            variant="base",
            drive="LHD",
            position=name,
            frame="full",
            principal=[W / 2, H / 2],
            lens_model="fit_k1",
            state=dict(wheel="standard", passenger_seat="rail4"),
            datums={k: project(p) for k, p in coords.items()},
            axis_lines=[
                dict(axis="y", pixels=[project([-0.9, y, 0.5]) for y in np.linspace(-0.6, 0.6, 7)])
            ],
        )
        cfg["photos"][name] = photo
        for k, p in features.items():
            cfg["tracks"][k]["observations"][name] = project(p)
        truth[name] = dict(f=f, k1=d, eye=eye)
    return cfg, truth


def test_wide_angle(tmp_path):
    cfg, truth = interior()
    issues = []
    data, _, _, _, _ = assess(cfg, tmp_path, issues)
    assert not issues, issues
    for name, cam in data["cameras"].items():
        assert abs(cam["f_px"] / truth[name]["f"] - 1) < 0.01
        assert abs(cam["estimate"]["k1"] - truth[name]["k1"]) < 0.008
    assert abs(data["measurements"]["wheel diameter"]["mm"] - 360) < 2.0
    assert abs(data["measurements"]["seat width"]["mm"] - 440) < 2.0


@pytest.mark.parametrize(
    "fault,code",
    [
        ("wheel", "CABIN_PROPORTION"),
        ("seat", "CABIN_PROPORTION"),
        ("drive", "CABIN_VARIANT"),
        ("scale", "CABIN_SCALE"),
        ("crop", "CROP_UNKNOWN"),
        ("no_scale", "SCALE_NOT_OBSERVED"),
        ("seat_adjust", "ADJUSTMENT_CHANGED"),
        ("estimated", "COMPONENT_ESTIMATE"),
        ("no_distortion", "CABIN_PROJECTION"),
        ("point", "CABIN_PROJECTION"),
        ("orientation", "VANISHING_DIRECTION"),
    ],
)
def test_broken(fault, code, tmp_path):
    cfg, truth = interior()
    c = cfg["cabin"]
    p = cfg["photos"]["passenger"]
    if fault == "wheel":
        c["components"][0]["mm"] = 440
    if fault == "seat":
        c["components"][1]["mm"] = 385
    if fault == "drive":
        p["drive"] = "RHD"
    if fault == "scale":
        c["length_checks"][0]["mm"] = 1333
    if fault == "crop":
        p["frame"] = "crop"
    if fault == "no_scale":
        del c["length_checks"]
    if fault == "seat_adjust":
        p["state"]["passenger_seat"] = "rail6"
    if fault == "estimated":
        c["components"][0]["source"] = "estimated"
    if fault == "no_distortion":
        p["lens_model"] = "pinhole"
    if fault == "point":
        p["datums"]["fixed10N"][0] += 22
    if fault == "orientation":
        p["axis_lines"][0]["axis"] = "x"
    issues = []
    assess(cfg, tmp_path, issues)
    assert code in {i["code"] for i in issues}, issues


def test_seat_as_datum(tmp_path):
    cfg, _ = interior()
    cfg["cabin"]["datums"]["fixed0P"]["class"] = "seat"
    with pytest.raises(ValueError, match="moving"):
        assess(cfg, tmp_path, [])


def test_calibrated_only(tmp_path):
    cfg, truth = interior()
    for k, v in cfg["photos"].items():
        v.update(lens_model="opencv", f_px=truth[k]["f"], distortion=[truth[k]["k1"], 0.0, 0.0, 0.0])
    r = audit(cfg, tmp_path, tmp_path, analysis_only=True)
    assert r["status"] == "PASS" and not r["ready_for_panel_trial"]
    assert r["stage"] == "calibration_only"


def test_no_corner_support(tmp_path):
    cfg, _ = interior(wide_blank=True)
    issues = []
    assess(cfg, tmp_path, issues)
    assert "LENS_NO_CORNER_DATA" in {i["code"] for i in issues}


if __name__ == "__main__":
    cfg, truth = interior()
    Path(sys.argv[1]).write_text(json.dumps(cfg, indent=1))
