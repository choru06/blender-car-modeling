"""Post-fit support changes on small, analytically projected meshes."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
from body_sketch import Part, pack
from contour_review import jumps
from shape_view import Camera, evaluate, prepare


def strip(start, stop, first, last):
    return [[300, start], [first, start], [last, stop], [300, stop]]


FRAME = strip(160, 260, 600, 600)
TAB = strip(150, 200, 700, 700)


def sample(marks, *, frame=FRAME, tab=TAB, together=False, scale=1, down=False):
    """Input coordinates are [extreme, scan] at a reference width of 1000."""
    size = [1000 * scale, 800 * scale]
    if down:
        view = dict(size=size, ortho="side", origin=[0, 0], px_per_m=1000 * scale)
    else:
        pose = dict(
            width=size[0], height=size[1], f_px=size[0], principal=[0, 0], matrix_world=np.eye(4).tolist()
        )
        view = dict(size=size, camera=pose)
    dimensions = {"length": 4000}
    cam = Camera(view, dimensions)

    def pixels(points):
        xy = np.asarray(points, float) * scale
        return xy[:, ::-1] if down else xy

    def panel(name, points):
        xyz = cam.lift(pixels(points), np.linspace(-1000, -1400, len(points)))
        return Part(name, "skin", "paint", "body", xyz, np.arange(len(points)).reshape(-1, 4))

    parts = [panel("Frame", frame + tab)] if together else [panel("Frame", frame), panel("Tab", tab)]
    model = pack(parts)
    view["features"] = {"lip": dict(edge="down" if down else "right", mark=pixels(marks))}
    cases = prepare(model, {"photo": view}, dimensions, Path("."))
    return model, evaluate(model["points"], cases)


@pytest.mark.parametrize("scale,down", [(1, False), (3, False), (2, True)])
def test_native_pixels_and_original_indices_across_signed_error_change(scale, down):
    # One earlier miss, unsorted input and errors of opposite signs (+4.5, -95.5).
    model, rows = sample(
        [[695.5, 205], [700, 50], [700, 175], [695.5, 195], [696, 245]], scale=scale, down=down
    )
    for value in [*model.values(), *rows[0].values()]:
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    info = rows[0]["info"].copy()
    result = jumps(model, rows)
    assert rows[0]["info"] == info
    json.dumps(result, allow_nan=False)
    (item,) = result
    assert (item["view"], item["feature"], item["index"], item["neighbor"]) == ("photo", "lip", 0, 3)
    assert (item["part"], item["other_part"]) == ("Frame", "Tab")
    assert item["jump_per_1000"] == pytest.approx(100)
    assert item["span_per_1000"] == pytest.approx(10)
    assert item["target"] == pytest.approx(np.array([205, 695.5] if down else [695.5, 205]) * scale)
    assert item["hit"] == pytest.approx(np.array([205, 600] if down else [600, 205]) * scale)


def test_disjoint_supports_in_one_part_and_larger_error_at_lower_scan_coordinate():
    model, rows = sample([[600, 195], [600, 205]], together=True)
    (item,) = jumps(model, rows)
    assert (item["index"], item["neighbor"]) == (0, 1)
    assert item["part"] == item["other_part"] == "Frame"


def test_tied_scans_keep_input_order_when_choosing_the_next_neighbor():
    model, rows = sample([[700, 205], [698, 195], [697, 195]])
    (item,) = jumps(model, rows)
    assert (item["index"], item["neighbor"]) == (0, 2)
    assert item["jump_per_1000"] == pytest.approx(103)


def test_missed_scan_breaks_adjacency_even_when_last_in_input():
    model, rows = sample([[700, 195], [700, 205], [700, 201]], frame=strip(203, 260, 600, 600))
    assert rows[0]["ok"].tolist() == [True, True, False]
    assert jumps(model, rows) == []
    assert jumps(model, []) == []


def test_shared_vertices_are_not_shared_edges_and_ambiguous_edges_are_skipped():
    model, rows = sample([[700, 195], [700, 205]])
    # Tab triangles can touch both Frame endpoints separately without owning the edge.
    model["tri"] = np.vstack([model["tri"], [1, 4, 7], [2, 4, 7]])
    model["part"] = np.r_[model["part"], 1, 1]
    assert jumps(model, rows)[0]["part"] == "Frame"
    model["tri"][-1] = [2, 1, 7]
    assert jumps(model, rows) == []


@pytest.mark.parametrize(
    "marks,frame,tab",
    [
        ([[700, 199], [700, 201]], strip(160, 260, 695, 695), TAB),  # small step
        ([[700, 175], [700, 210]], strip(160, 260, 670, 670), TAB),  # gradual change
        ([[700, 155], [700, 250]], strip(160, 260, 400, 400), TAB),  # distant marks
        ([[600, 195], [740, 205]], FRAME, TAB),  # the intended contour jumps too
        ([[600, 195], [700, 195]], FRAME, TAB),  # same scan
        ([[700, 195], [700, 205]], strip(200, 240, 700, 540), strip(160, 200, 860, 700)),  # smooth slope
        ([[700, 50], [700, 55]], FRAME, TAB),  # no intersections
    ],
)
def test_no_jump_for_weak_or_incoherent_evidence(marks, frame, tab):
    model, rows = sample(marks, frame=frame, tab=tab)
    assert jumps(model, rows) == []


def test_rank_before_limiting_and_preserve_tied_order():
    model, rows = sample([[700, 195], [700, 205]])
    for name, x in [("first", 705), ("second", 705), ("smallest", 696)]:
        _, extra = sample([[700, 195], [x, 205]])
        extra[0]["info"]["feature"] = name
        rows.extend(extra)
    assert [item["feature"] for item in jumps(model, rows)] == ["first", "second", "lip"]
    assert len(jumps(model, rows, limit=1)) == 1
    assert jumps(model, rows, limit=0) == []
