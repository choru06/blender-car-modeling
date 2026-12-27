"""v2.28 signed profiles, cached nets and assembly reports. No Blender process."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import cage
import iron
import parts
import strength
from quality import read, write
from test_finish import plan, sheet
from test_net import grid, outline, sound
from test_parts import camera, click


@pytest.mark.parametrize("goal, direction, wanted", [
    (-8, (), -8), (8, (), 8), (-8, (0,), -8), (8, (-1,), -8), (-8, (-1,), -8), (8, (1,), 8),
])
def test_press_uses_the_goal_once(goal, direction, wanted):
    """Neither the initial sheet nor the direction of travel determines the requested sign."""
    P, Q, i = sheet(nx=11, ny=9, step=15., z=lambda x, y: np.sign(wanted) * 0.1 * abs(y - 100))
    v = np.array([i(a, 4) for a in range(9, 0, -1)])
    cut = np.zeros(len(P), bool)
    cut[v] = True
    row = (v, v + 1, v - 1, goal, np.full(len(v), 15.), *direction)
    _, _, told = iron.press(P, Q, cut, turns=[row])
    assert np.median(told["before"]) * wanted < 0
    np.testing.assert_allclose(told["asked"][0], np.full(len(v), wanted))
    assert np.median(told["after"]) == pytest.approx(wanted, abs=.5)


@pytest.mark.parametrize("goal, sign, error", [(-8, 1, "ridge"), (8, 2, "turn_sign"), (np.nan, 0, "turn_deg")])
def test_press_rejects_conflicting_or_invalid_constraints(goal, sign, error):
    P, Q, i = sheet()
    v = np.array([i(4, 3)])
    with pytest.raises(ValueError, match=error):
        iron.press(P, Q, np.zeros(len(P), bool), turns=[(v, v - 1, v + 1, goal, np.ones(1), sign)])


def test_strength_keeps_signed_measurement_and_bevel_settings():
    views = {name: dict(lacks_deg=-80., unsure_deg=1.) for name in ("Left", "Rear")}
    piece = dict(at_mm=300, model_deg=-25., lacks_deg=-80., unsure_deg=1., views=views, photos=2)
    row = dict(line="Channel", crowded=False, mm=600, pieces=[piece])
    assert -39 <= strength.believed(piece) < -38  # v2.28 caps a single correction at 14 degrees
    old = dict(radius_mm=6, fade_mm=[10, 20], hold=.8)
    spec, issues = dict(folds={"Ch*": old}), []
    strength.propose([row], spec, issues)
    assert not issues and max(row["turn_deg"]) < 0
    rule = spec["folds"]["Channel"]
    assert rule["turn_kind"] == "hollow"
    np.testing.assert_allclose(np.abs(rule["turn_deg"]), np.abs(row["turn_deg"]))
    assert all(rule[key] == value for key, value in old.items())
    assert spec["folds"]["Ch*"] == old and "turn_kind" not in old


def test_a_disputed_section_cannot_be_hidden_by_a_signed_average():
    pieces = []
    for i in range(3):
        views = {n: dict(lacks_deg=20 if i == 1 and n == "B" else -20, unsure_deg=1.) for n in "AB"}
        pieces.append(dict(at_mm=100 + 200 * i, model_deg=-2., lacks_deg=-18., unsure_deg=1., views=views, photos=2))
    row = dict(line="Channel", mm=600, crowded=False, pieces=pieces)
    spec, issues = dict(folds={"Ch*": 6}), []
    strength.propose([row], spec, issues)
    assert max(row["turn_deg"]) < 0 and row["held"]
    assert spec == {"folds": {"Ch*": 6}}
    assert [(i["code"], i["severity"]) for i in issues] == [("TURN_HELD", "REVIEW")]


def test_cached_net_preserves_clean_faces_and_their_owner():
    P, Q, ids = grid(np.arange(0, 301, 60.), np.arange(0, 301, 60.))
    lines, curves = outline(ids, defaultdict(set), {}, P)
    seen = {}

    def lay(name):
        rows = [dict(users=[name], names=s, bridge=False) for s in lines.values()]
        return cage.weave_parts(P, Q, [name] * len(Q), list(lines), rows, {name: name},
                                dict(curves), 60., [], (), 3., {}, [150, 150], seen=seen)

    first = lay("Wing")
    first[4]["parts"][0]["left_out"].append("bad trial")
    again = lay("Wing")
    assert len(seen) == 1 and not again[4]["left_out"]
    other = lay("Door")
    assert len(seen) == 2
    for net, owner in ((again, "Wing"), (other, "Door")):
        assert net[2] == [owner] * len(Q)
        assert sound(net[1]) == set(lines)
        assert net[4]["after"]["square_mean"] == pytest.approx(1)


def body_files(tmp_path, issues):
    body = tmp_path / "body"
    body.mkdir()
    P, Q, _ = sheet(nx=3, ny=3)
    np.savez(body / "plan.npz", **plan(P, Q, ["Side"] * len(Q)))
    np.savez(body / "skin.npz", points=P, tri=np.vstack([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]))
    write(body / "report.json", dict(issues=issues))


def test_strength_run_respects_native_signs_and_unseen_lines(tmp_path, monkeypatch):
    body_files(tmp_path, [])
    names = ["Channel", "Ridge", "Inflection", "Missing"]
    write(tmp_path / "body/used.json", {n: [[0, 100 * i, 0], [300, 100 * i, 0]] for i, n in enumerate(names)})
    write(tmp_path / "plan.json", dict(folds={"Channel": dict(turn_deg=[0, -4, 0], radius_mm=8),
                                            "Ridge": dict(turn_deg=5), "Inflection": dict(turn_deg=[-5, 0, 3]),
                                            "Missing": "firm"}))
    cams = {v: camera([x, 300, 650], [40, 80, 0], 160, (80, 80)) for v, x in zip("AB", (-150, 150))}
    write(tmp_path / "cams.json", cams)
    images = {v: v + ".png" for v in cams}
    for i, name in enumerate(images.values()):
        assert strength.cv.imwrite(str(tmp_path / name), np.full((80, 80, 3), 100 + i, np.uint8))
    write(tmp_path / "strength.json", dict(body="body", plan="plan.json", cameras="cams.json",
                                          images=images, paint=["Side"], lines=names))

    def measured(eyes, *args, by_view):
        assert by_view and len(eyes) == 2
        views = {e.name: dict(lacks_deg=-7., unsure_deg=1.) for e in eyes}
        piece = dict(at_mm=150, model_deg=-2., lacks_deg=-7., unsure_deg=1., views=views, photos=2)
        return [dict(line=n, photos=2, mm=300, pieces=[piece]) for n in names[:-1]]

    monkeypatch.setattr(strength.bite, "measure", measured)
    out = tmp_path / "out"
    report = strength.run(tmp_path / "strength.json", out)
    assert report["status"] == "REVIEW" and report["brief"]["proposed"] == 1
    assert {(i["where"], i["code"]) for i in report["issues"]} == {
        ("Missing", "TURN_UNSEEN"), ("Ridge", "TURN_HELD"), ("Inflection", "TURN_HELD"),
    }
    assert all(max(row["turn_deg"]) < 0 for row in read(out / "turns.json"))
    folds = read(out / "live.json")["folds"]
    assert folds["Channel"]["turn_kind"] == "hollow" and folds["Channel"]["radius_mm"] == 8
    assert folds["Ridge"] == dict(turn_deg=5) and folds["Missing"] == "firm"
    assert folds["Inflection"] == dict(turn_deg=[-5, 0, 3])


def test_conflicting_issue_sources_and_structure_owners(tmp_path):
    shared = dict(code="TURN_UNCONFIRMED", where="Edge", severity="REVIEW", action="Inspect")
    body_files(tmp_path, [dict(shared, source="profile"), dict(shared, code="TURN_REVERSED", severity="FAIL")])
    inner = tmp_path / "inner"
    inner.mkdir()
    write(inner / "report.json", dict(issues=[dict(shared, source="hinge")]))
    quad = dict(material="paint", mirror=True, points=[[0, 10, 0], [0, 20, 0], [10, 20, 0], [10, 10, 0]],
                faces=[[0, 1, 2, 3]])
    write(inner / "inner.json", [dict(quad, name="Door panel", part="front_door"), dict(quad, name="Frame", part="")])
    src = tmp_path / "parts.json"
    write(src, dict(body="body", parts=[{"type": "structure", "name": "Inners", "from": "inner"}]))
    report = parts.run(src, tmp_path, lambda *args: None)
    assert report["status"] == "FAIL" and read(tmp_path / "report.json") == report
    assert [(i["source"], i["code"], i.get("upstream_source")) for i in report["issues"]] == [
        ("body", "TURN_UNCONFIRMED", "profile"), ("body", "TURN_REVERSED", None),
        ("structure", "TURN_UNCONFIRMED", "hinge"),
    ]
    meshes = read(tmp_path / "parts_built.json")["parts"]
    assert [(m["part"], m["owner"]) for m in meshes] == [("Inners", "front_door"), ("Inners", "fixed")]
    assert all(m["faces"] == quad["faces"] and m["mirror"] for m in meshes)


def test_hollow_draft_preserves_the_actual_failure(tmp_path):
    issue = dict(code="SHEET_HOLLOW", where="Roof", severity="FAIL", mm=3.2, action="Check crown")
    body_files(tmp_path, [issue])
    write(tmp_path / "parts.json", dict(body="body", parts=[]))
    with pytest.raises(ValueError, match="Roof 3.2 mm"):
        parts.run(tmp_path / "parts.json", tmp_path, None)
    write(tmp_path / "draft.json", dict(body="body", draft=True, parts=[]))
    report = parts.run(tmp_path / "draft.json", tmp_path, lambda *args: None)
    assert report["status"] == "FAIL" and report["issues"] == [dict(issue, source="body")]


def test_wheel_measurement_survives_a_missing_structure_report(tmp_path):
    body_files(tmp_path, [])
    (tmp_path / "inner").mkdir()
    write(tmp_path / "inner/inner.json", [])
    cam = camera([-1200, -6000, 900], [0, 0, 700])
    write(tmp_path / "cams.json", dict(A=cam))
    wheel = dict(type="wheel", name="Wheel", centre_mm=[-1290, 870 - 215 / 2 * .66 - 13, 330],
                 hub={"A": click(cam, [-1290, -870, 370])})
    structure = {"type": "structure", "name": "Inners", "from": "inner"}
    write(tmp_path / "parts.json", dict(body="body", cameras="cams.json", parts=[structure, wheel]))
    report = parts.run(tmp_path / "parts.json", tmp_path, lambda *args: None)
    assert report["status"] == "REVIEW" and report["issues"][0]["code"] == "STRUCTURE_UNCHECKED"
    assert report["brief"]["wheels"][0]["moved_mm"] == pytest.approx(40, abs=1)
    meshes = read(tmp_path / "parts_built.json")["parts"]
    assert meshes and all(m["owner"] == "Wheel" for m in meshes)
