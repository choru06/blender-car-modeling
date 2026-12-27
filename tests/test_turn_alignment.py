"""Per-station evidence for a signed crease on a narrow strip of paint."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import bite
import live
import sheen
import strength
from quality import read, write
from test_parts import camera
from test_turn_bridge import body_files


def strip(monkeypatch, *, split=False, second=600, sign=1, reverse=False, mirror=False, piece=224):
    # A twelve-degree fold under linear side lighting. Only the visibility
    # and projection are synthetic. Read normals, image jumps and slopes as usual.
    x, y = np.mgrid[0:225:3, 70:131:3].reshape(2, -1)
    slope = sign * np.tan(np.radians(6))
    X = np.column_stack((x, y, -slope * abs(y - 100)))
    N = np.column_stack((0 * x, slope * np.sign(y - 100), np.ones(len(x))))
    N /= np.linalg.norm(N, axis=1)[:, None]
    line = np.array([[0., 100, 0], [224., 100, 0]])
    if reverse:
        line = line[::-1]
    co = np.zeros(sheen.light(N[:1], N[:1]).shape[-1])
    co[0], co[-5] = 128, 100  # ambient + 100 * normal.y
    levels = 128 + sign * 12 * np.tanh((np.arange(132) - 100) / 4)
    photo = np.broadcast_to(levels[:, None, None], (132, 225, 3)).astype(np.uint8)
    eyes = []
    for k, pos in zip("AB", (-300, second)):
        side = -1 if mirror and k == "B" else 1
        lamp = co.copy()
        lamp[-5] *= side
        eyes.append(SimpleNamespace(name=k, eye=np.array([pos, side * 100., 1000.]),
                                    lit=SimpleNamespace(co=lamp), photo=photo))

    def visible(e, points):
        ok = points[..., 1] * e.eye[1] > 0
        if split:
            ok &= (points[..., 0] < 112) == (e.name == "A")
        return abs(points[..., :2]), ok, None

    monkeypatch.setattr(bite, "visible", visible)
    row, = bite.measure(eyes, {"Edge": [line]}, X, N, np.full(len(X), "Door"), {"Door"},
                        ["Edge"], piece, {"Edge": 16.}, by_view=True)
    row["crowded"] = False
    return row


@pytest.mark.parametrize("kwargs", [dict(split=True), dict(second=-280), dict(second=-300, mirror=True)],
                         ids=["disjoint", "same-angle", "mirrored-angle"])
def test_two_photos_need_shared_stations_and_different_angles(monkeypatch, kwargs):
    row = strip(monkeypatch, **kwargs)
    assert set(row["pieces"][0]["views"]) == {"A", "B"}
    plan, issues = dict(folds={"E*": 8}), []
    strength.propose([row], plan, issues)
    assert plan == dict(folds={"E*": 8})
    assert row["held"] and issues[0]["code"] == "TURN_HELD"


@pytest.mark.parametrize("sign,kind", [(1, "ridge"), (-1, "hollow")])
def test_narrow_reach_preserves_outward_sign_in_either_order(monkeypatch, sign, kind):
    for reverse in (False, True):
        row = strip(monkeypatch, sign=sign, reverse=reverse, mirror=True)
        assert row["model_deg"] == pytest.approx(sign * 12, abs=.2)
        assert row["half_width_mm"] <= .35 * 16
        plan, issues = dict(folds={"E*": "firm"}), []
        strength.propose([row], plan, issues)
        assert not issues and np.all(np.sign(row["turn_deg"]) == sign)
        rule = plan["folds"]["Edge"]
        assert rule["turn_kind"] == kind and rule["radius_mm"] == 10
        np.testing.assert_allclose(rule["turn_deg"], np.abs(row["turn_deg"]))


def test_short_final_piece_stays_on_the_line(monkeypatch):
    row = strip(monkeypatch, piece=160)
    assert [p["at_mm"] for p in row["pieces"]] == [80, 192]


def test_another_section_cannot_authorize_a_local_reversal(monkeypatch):
    row = strip(monkeypatch, piece=112)
    start, end = row["pieces"]
    assert start["view_pairs"] == end["view_pairs"] == [["A", "B"]]
    # A correction through zero only has one useful angle at this end.
    end.update(model_deg=-3., lacks_deg=25., unsure_deg=1., view_pairs=[])
    end["views"] = {"A": dict(model_deg=-3., lacks_deg=25., unsure_deg=1.)}
    plan, issues = dict(folds={"E*": 7}), []
    strength.propose([row], plan, issues)
    assert plan["folds"] == {"E*": 7}
    assert issues[0]["code"] == "TURN_HELD"


def test_literal_line_name_cannot_rewrite_another_lines_direction(monkeypatch):
    row = strip(monkeypatch)
    row["line"] = "Edge[1]"
    other = dict(turn_kind="hollow", turn_deg=7, radius_mm=4)
    plan, issues = dict(folds={"Edge*": 8, "Edge1": other}), []
    strength.propose([row], plan, issues)
    rules = live.folded(plan["folds"], ["Edge[1]", "Edge1"])
    assert not issues and rules["Edge1"] == other
    assert rules["Edge[1]"]["turn_kind"] == "ridge" and rules["Edge[1]"]["radius_mm"] == 8


@pytest.mark.parametrize("gap,reach,held", [(15, 14, True), (25, 20, False)])
def test_unselected_neighbour_limits_reach_between_its_endpoints(tmp_path, monkeypatch, gap, reach, held):
    body_files(tmp_path, [])
    # The neighbour has no control points anywhere near the middle of Edge.
    edge = np.linspace([0, 100, 0], [224, 100, 0], 17)
    neighbour = [[-20, 100 + gap, 0], [244, 100 + gap, 0]]
    write(tmp_path / "body/laid.json", dict(Edge=edge, Ledge=neighbour))
    write(tmp_path / "plan.json", dict(folds={"E*": dict(radius_mm=7, turn_deg=4)}))
    cams = {v: camera([x, 300, 650], [40, 80, 0], 160, (80, 80)) for v, x in zip("AB", (-150, 150))}
    write(tmp_path / "cams.json", cams)
    images = {v: v + ".png" for v in cams}
    for i, name in enumerate(images.values()):
        assert strength.cv.imwrite(str(tmp_path / name), np.full((80, 80, 3), 100 + i, np.uint8))
    write(tmp_path / "request.json", dict(body="body", plan="plan.json", cameras="cams.json",
                                         images=images, paint=["Side"], lines=["Edge"]))
    row = strip(monkeypatch)

    def measure(eyes, runs, X, N, owners, paint, names, piece, reaches, *, by_view):
        assert by_view and names == ["Edge"] and set(runs) == {"Edge"}
        assert reaches == {"Edge": pytest.approx(reach)}
        return [row]

    monkeypatch.setattr(bite, "measure", measure)
    out = tmp_path / "out"
    report = strength.run(tmp_path / "request.json", out)
    result, = read(out / "turns.json")
    assert result["reach_mm"] == reach and result["crowded"] is held
    assert report["brief"]["proposed"] == int(not held)
    folds = read(out / "live.json")["folds"]
    assert folds["E*"] == dict(radius_mm=7, turn_deg=4)
    assert ("Edge" not in folds) is held
    if not held:
        assert folds["Edge"]["radius_mm"] == 7
