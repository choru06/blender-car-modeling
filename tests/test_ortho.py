"""Registration from private-style design sheets without an answer projection manifest."""

import sys
from pathlib import Path
import numpy as np
import pytest
import cv2 as cv

root = Path(__file__).resolve().parents[1] / "blender-car-modeling"
sys.path.insert(0, str(root / "scripts"))
from quality import read
from ortho_source import survey, wheel_candidates
from ortho_register import fit_view, datums
from ortho import registered, expand


def spec():
    return dict(
        dimensions_mm=dict(
            length=4700,
            width=1800,
            height=1520,
            wheelbase=2700,
            front_overhang=920,
            front_track=1520,
            rear_track=1530,
            front_loaded_radius=310,
            rear_loaded_radius=310,
        ),
        box_policy="Body without antenna or mirrors",
        source="Synthetic drawing",
    )


def side():
    return dict(
        orientation="side",
        anchors=dict(front_axle=456.5, rear_axle=970.0, ground=420),
        checks=dict(nose=282.0, tail=1175.0, roof=131.2, front_hub_z=361.1),
    )


def register(row):
    issues = []
    m, d = fit_view("V", row, (500, 1350), datums(spec()), issues)
    return m, d, {i["code"] for i in issues}


def test_wheelbase_and_independent_height():
    m, d, errors = register(side())
    assert d["ppm"] == pytest.approx(190.185185, abs=0.001)
    assert abs(m[0, 3] - 728.5) < 1 and not errors


def test_track_on_front_and_reversed_opposite():
    front = dict(
        orientation="front",
        anchors=dict(front_negative=728, front_positive=272, ground=488),
        checks=dict(body_positive=230, roof=32),
    )
    m, d, e = register(front)
    assert not e and m[0, 1] == pytest.approx(-300)
    opposite = side()
    opposite["orientation"] = "opposite"
    with pytest.raises(ValueError, match="direction"):
        register(opposite)
    opposite.update(axes=["+x", "-z"])
    assert not register(opposite)[2]


def test_crop_independent_axis_stretch_and_oblique():
    row = side()
    row["checks"]["roof"] += 35
    assert {"ORTHO_STRETCH", "ORTHO_DATUM"} <= register(row)[2]
    row["orientation"] = "perspective"
    with pytest.raises(ValueError, match="oblique"):
        register(row)


def test_no_pseudocheck():
    row = side()
    row["checks"].update(row["anchors"])
    with pytest.raises(ValueError, match="reuse"):
        register(row)
    row["checks"] = dict(tail=1175)
    assert "ORTHO_CHECKS" in register(row)[2]


def test_no_fake_depth(tmp_path):
    src = root / "references/ortho.json"
    data = read(src)
    data["views"] = {k: v for k, v in data["views"].items() if k in ("side", "opposite")}
    r, *_ = registered(src, data, tmp_path)
    assert r["status"] == "FAIL" and any(i["code"] == "ORTHO_NO_DEPTH" for i in r["issues"])


def test_unknown_projections_and_window_conversion(tmp_path):
    src = root / "references/ortho.json"
    data = read(src)
    r, P, _, _ = registered(src, data, tmp_path)
    assert r["status"] == "PASS" and len(P) == 4
    # Reveal reference transforms only after registration.
    truth = read(root / "assets/plates/plates.json")["views"]
    assert all(np.allclose(P[k], truth[k], atol=1.0e-8) for k in P)
    rail = data["rails"][0]
    rail["views"]["front"] = dict(window_mm=[700, 900])
    expanded = expand(rail, P)
    assert len(expanded["stations_mm"]) == 32 and len(expanded["checks_mm"]) == 31
    assert np.allclose(expanded["views"]["front"]["window"], [210, 295], atol=1)
    assert "window" not in rail["views"]["front"]


def line_sheet():
    a = np.full((1220, 1360), 255, np.uint8)
    for y in (135, 715):
        cv.polylines(
            a,
            [
                np.array(
                    [
                        [110, y + 261],
                        [110, y + 172],
                        [350, y + 135],
                        [530, y],
                        [830, y],
                        [1040, y + 133],
                        [1240, y + 168],
                        [1240, y + 261],
                    ],
                    np.int32,
                )
            ],
            True,
            22,
            3,
        )
        for x in (335, 1000):
            cv.circle(a, (x, y + 256), 86, 255, -1)
            for r in (82, 49, 29):
                cv.circle(a, (x, y + 256), r, 28, 2)
        cv.putText(a, "Fig.1", (50, y - 45), 0, 0.85, 0, 2)
    return a


def test_find_figures_and_axle_hints(tmp_path):
    a = line_sheet()
    cv.imencode(".png", a)[1].tofile(tmp_path / "plate.png")
    result = survey(tmp_path / "plate.png", tmp_path)
    assert result["brief"]["figures"] == 2 and result["brief"]["axle_hints"] == 2
    assert not wheel_candidates(np.full((540, 600), 255, np.uint8))
    assert abs(np.diff([i[0] for i in result["views"]["P001"]["hub_candidates"]])[0] - 665) < 1.0


def test_local_pdf(tmp_path):
    pytest.importorskip("pypdfium2")
    from PIL import Image

    Image.fromarray(line_sheet()).save(tmp_path / "demo.pdf", resolution=240)
    data = survey(tmp_path / "demo.pdf", tmp_path)
    assert data["brief"]["figures"] == 2
    assert (tmp_path / "sheet-01.jpg").exists()
