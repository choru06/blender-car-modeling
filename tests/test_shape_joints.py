"""Analytic border checks on small, in-memory body_sketch packs (mm)."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
from body_sketch import pack, surface
from shape_joints import inspect
from sketchbook import Sketch


D = dict(length=4000, width=1800, height=1500, wheelbase=2400, front=800,
         diameter=600, section=200, track=[1500, 1400])
PAIR = dict(a=["Roof", "top"], b=["Extension", "bottom"], tol_mm=0)


def panels(gap=0, rise=0, reverse=False, u=2):
    s = Sketch("Test", D, wheels=False)
    s.sheet("Roof", lambda x, y: [100*x, 100*y, 0], [0, 0, 1], u=2, v=3, knots=(2, 2))
    s.sheet("Extension", lambda x, y: [100*((1-x)**2 if reverse else x), 100+gap+100*y, rise*y],
            [0, 0, 1], u=u, v=2, knots=(3, 2), mode="line")
    return pack(surface(s.data)), s.data


def extension(data):
    start = data["quads"][data["quad_part"] == 2].min()
    return data["points"][start:start+9].reshape(3, 3, 3)


def test_reversed_uneven_stations_and_mirrored_winding_are_independent():
    data, sketch = panels(reverse=True, u=7)
    pairs = {"header": dict(PAIR, owners="same", max_normal_deg=0),
             "centre": dict(a=["Roof", "bottom"], b=["Roof~", "bottom"], tol_mm=0, max_normal_deg=0)}
    issues = []
    rows = inspect(data, sketch, pairs, issues)
    assert not issues and rows.keys() == pairs.keys()
    assert rows["header"]["reversed"] and not rows["centre"]["reversed"]
    assert rows["header"]["max_gap_mm"] < 1e-9
    assert rows["centre"]["peak_normal_deg"] == pytest.approx(0)
    json.dumps(rows, allow_nan=False)


def test_moves_and_owner_overrides_use_current_pack_without_editing_or_auto_pairing():
    data, sketch = panels(gap=3)
    data["owners"][2] = "gate"
    pair = dict(PAIR, gap_mm=3, tol_mm=.25, owners="different")
    issues = []
    row = inspect(data, sketch, {"shut": pair}, issues)["shut"]
    assert not issues and row["owners"] == ["body", "gate"]
    assert row["min_gap_mm"] == pytest.approx(3)
    extension(data)[0, 1, 1] += 2  # first row midpoint, only on +Y
    before = data["points"].copy()
    row = inspect(data, sketch, {"shut": dict(pair, owners="same")}, issues)["shut"]
    assert {i["code"] for i in issues} == {"FORM_JOINT_OWNER", "FORM_JOINT_GAP"}
    assert row["max_gap_mm"] == pytest.approx(5)
    assert row["max_error_mm"] == pytest.approx(2)
    assert row["worst"] == dict(actual_mm=5, s=.5, a_mm=[50, 100, 0], b_mm=[50, 105, 0])
    np.testing.assert_array_equal(data["points"], before)
    json.dumps([row, issues], allow_nan=False)


def test_clearance_can_disappear_between_valid_knots():
    data, sketch = panels()
    extension(data)[0, :, 2] = [-3, 3, -3]
    issues = []
    row = inspect(data, sketch, {"pinch": dict(PAIR, gap_mm=3, tol_mm=.1)}, issues)["pinch"]
    assert row["max_gap_mm"] == pytest.approx(3)
    assert row["min_gap_mm"] == pytest.approx(0)
    assert row["max_error_mm"] == pytest.approx(3)
    assert issues[0]["actual_mm"] == 0 and issues[0]["target_mm"] == 3
    assert issues[0]["a_mm"] == issues[0]["b_mm"] == [25, 100, 0]


def test_angle_is_opt_in_and_winding_sensitive():
    data, sketch = panels(rise=100, reverse=True, u=7)
    issues = []
    plain = inspect(data, sketch, {"crease": PAIR}, issues)["crease"]
    assert not issues and "peak_normal_deg" not in plain
    row = inspect(data, sketch, {"skin": dict(PAIR, max_normal_deg=2)}, issues)["skin"]
    assert row["peak_normal_deg"] == pytest.approx(45)
    assert [i["code"] for i in issues] == ["FORM_JOINT_NORMAL"]
    data["quads"][data["quad_part"] == 2] = data["quads"][data["quad_part"] == 2, ::-1]
    row = inspect(data, sketch, {"skin": dict(PAIR, max_normal_deg=2)}, [])["skin"]
    assert row["peak_normal_deg"] == pytest.approx(135)


def test_column_borders_and_unrequested_owner_check():
    data, sketch = panels()
    extension(data)[:] += [100, -100, 0]
    pair = dict(a=["Roof", "right"], b=["Extension", "left"], tol_mm=0)
    issues = []
    inspect(data, sketch, {"split": dict(pair, owners="different")}, issues)
    assert [i["code"] for i in issues] == ["FORM_JOINT_OWNER"]
    data["owners"][2] = "gate"
    issues = []
    assert inspect(data, sketch, {"trim": pair}, issues)["trim"]["max_gap_mm"] < 1e-9
    assert not issues
    inspect(data, sketch, {"trim": dict(pair, owners="same")}, issues)
    assert [i["code"] for i in issues] == ["FORM_JOINT_OWNER"]


@pytest.mark.parametrize("bad", [dict(tol_mm=-1), dict(gap_mm=float("nan")), dict(tol_mm=True),
                                 dict(a=["Tyre", "top"]), dict(a=["Roof", "up"]), dict(b=PAIR["a"]),
                                 dict(owners="either"), dict(max_normal_deg=2, gap_mm=3),
                                 dict(max_normal_deg=181), dict(tolerance=1)])
def test_invalid_contract(bad):
    with pytest.raises(ValueError):
        inspect(*panels(), {"test": dict(PAIR, **bad)}, [])


def test_no_scan_without_declarations_and_no_guessing_grid_layout():
    assert inspect(None, None, {}, []) == {}
    with pytest.raises(ValueError, match="body_sketch"):
        inspect({}, None, {"header": PAIR}, [])
    data, sketch = panels()
    data["quads"][[1, 2]] = data["quads"][[2, 1]]
    with pytest.raises(ValueError, match="grid order"):
        inspect(data, sketch, {"header": PAIR}, [])
