"""A perfect outline must not conceal an invented body line."""

from pathlib import Path
import sys, json
import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
from mesh_study import Study
from cage_spacing import simplify


def fixture(tmp_path):
    d = dict(
        length=4200,
        width=1800,
        height=1400,
        front=700,
        wheelbase=2600,
        diameter=640,
        section=210,
        track=[1500, 1500],
    )
    for n, gray in zip("AB", [125, 170]):
        Image.new("RGB", (800, 500), (gray, gray, gray)).save(tmp_path / (n + ".png"))
    a = dict(ortho="side", size=[800, 500], px_per_m=[200, 200], origin=[400, 400], image="A.png")
    cam = dict(
        width=800,
        height=500,
        f_px=820,
        principal=[400, 250],
        matrix_world=[[1, 0, 0, 0], [0, 0, -1, -5], [0, 1, 0, 0.8], [0, 0, 0, 1]],
    )
    b = dict(camera=cam, image="B.png")
    (tmp_path / "ref.json").write_text(json.dumps(dict(dimensions=d, views=dict(A=a, B=b))))
    s = Study(tmp_path / "ref.json")
    rows = np.array([[[x, y, z] for x in [-500, 0, 500]] for y, z in [(-880, 700), (-900, 800), (-880, 900)]])
    s.grid(rows, [0, -1, 0], "side")
    s.mark("A", "crown", "up", [[340, 220], [400, 220], [460, 220]], parts="side")
    evidence = {}
    for key, cam, _, _, _ in s._guides({"A", "B"}):
        evidence[key] = dict(
            cue="drawing" if key == "A" else "turn",
            fits=True,
            origin=key,
            lighting=key,
            tolerance_px=2,
            pixels=cam.project(rows[1])[0].tolist(),
        )
    return s, dict(out=[0, -1, 0], stations=[["side", i, i + 3, i + 6] for i in range(3)], observations=evidence)


def test_joint_read(tmp_path):
    s, d = fixture(tmp_path)
    r = s.first_form(lines={"shoulder": d}, outline_limit=1.0)
    assert r["status"] == "REVIEW"
    assert r["lines"]["shoulder"]["chord_mm"] == [20.0, 20.0, 20.0]
    assert not r["lines"]["shoulder"]["unconfirmed"]
    d["observations"]["B"]["pixels"][1][1] += 4
    r = s.first_form(lines={"shoulder": d}, outline_limit=1.0)
    assert r["status"] == "HOLD" and r["lines"]["shoulder"]["views"]["B"]["station"] == 1


@pytest.mark.parametrize(
    "change",
    [dict(cue="highlight"), dict(cue="uncertain"), dict(fits=False), dict(origin="A"), dict(lighting="A")],
)
def test_single_light_or_glint_cannot_promote_a_turn(tmp_path, change):
    s, d = fixture(tmp_path)
    d["observations"]["B"].update(change)
    assert s.first_form(lines={"shoulder": d}, outline_limit=2)["status"] == "HOLD"


def test_wrong_outline_unseen_station_and_disconnected_controls(tmp_path):
    s, d = fixture(tmp_path)
    d["observations"]["B"]["pixels"][2] = None
    result = s.first_form(lines={"shoulder": d}, outline_limit=1.0)
    assert result["lines"]["shoulder"]["unconfirmed"] == [2]
    s.mark("A", "bad", "up", [[340, 120], [400, 120], [460, 120]], parts="side")
    assert s.first_form(lines={"shoulder": d}, outline_limit=1.0)["status"] == "HOLD"
    d["stations"][0] = ["side", 0, 4, 6]
    with pytest.raises(ValueError):
        s.first_form(lines={"shoulder": d}, outline_limit=1.0)


def test_density_uses_worst_section_and_protects_landmarks():
    x = np.arange(129.0)
    sheet = np.stack(
        [np.array([x, x * 0 + 12 * i, h * np.exp(-(((x - 82) / 6) ** 2))]).T for i, h in enumerate((0.0, 7.0))]
    )
    out, stats = simplify(sheet, error_mm=0.3, max_span_mm=28, anchors=[16, 82], growth=2.2)
    ids = stats["columns"]
    assert {0, 16, 82, 128} <= set(ids)
    np.testing.assert_array_equal(out, sheet[:, ids])
    assert stats["peak_mm"] <= 0.3000001 and len(ids) < 50
    assert sum(74 <= i <= 90 for i in ids) > sum(10 <= i <= 26 for i in ids)
    with pytest.raises(ValueError):
        simplify(sheet, error_mm=0.1, max_span_mm=0.5)
    with pytest.raises(ValueError):
        simplify(sheet, error_mm=0.1, max_span_mm=30, anchors=[181])
