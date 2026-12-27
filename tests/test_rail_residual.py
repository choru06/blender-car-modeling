"""Analytic pinhole projections for open, authored rails."""

from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
from rail_residual import RailResidual


def camera(x=0):
    m = np.eye(4)
    m[:3, 3] = [x, 0, 1]
    return dict(width=2000, height=1200, f_px=1000, matrix_world=m.tolist())


def view(edge, marks, **options):
    return dict(use="guide", camera=camera(), features={"rail": dict(edge=edge, mark=marks)}) | options


def test_oblique_native_width_and_bounds_pose_from_relative_file(monkeypatch):
    # Camera looks at the origin from (3,0,4) metres in the axle frame.
    pose = dict(camera(), f_px=2160, principal=[984, 622],
                matrix_world=[[.8, 0, .6, 2.9], [0, 1, 0, 0], [-.6, 0, .8, 4], [0, 0, 0, 1]])
    rail = np.array([[-800, -90, 100], [400, 70, 450], [1100, -100, 580]], float)
    before = rail.copy()
    a, b, c = rail
    x, y, z = np.array([.35 * b + .65 * c, .8 * a + .2 * b, b, b]).T
    scale = 2160 / (5000 - .6 * x - .8 * z)
    marks = np.column_stack([984 + scale * (.8 * x - .6 * z), 622 - scale * y + [6, -4, 0, 2]])
    guide = view("up", marks.tolist(), camera="pose.json", id="A", camera_frame="bounds")
    data = dict(dimensions=dict(length=4500, wheelbase=2500, front=900), views={"P": guide})
    base = Path.cwd() / "reference"
    files = {base / "given.json": data, base / "pose.json": {"cameras": {"A": pose}}}
    monkeypatch.setattr(Path, "read_text", lambda path, **kw: json.dumps(files.pop(path)))
    fit = RailResidual(base / "given.json", "rail")
    for points in (rail, rail[::-1]):
        np.testing.assert_allclose(fit(points), [-3, 2, 0, -1], atol=1e-10)
    np.testing.assert_array_equal(rail, before)


@pytest.mark.parametrize("edge, expected", [
    ("up", [-100, -160, -50]), ("down", [25, -160, 12.5]),
    ("left", [-200, -75, -140]), ("right", [200, 75, 140]),
])
def test_arch_turns_back_and_never_closes(edge, expected):
    # Screen offsets from (1000,600) in a plane at 1 px/mm. The crown repeats.
    xy = [[-100, 50], [-200, 0], [-150, -100], [0, -160], [0, -160], [150, -100], [200, 0], [100, 50]]
    rail = np.array([[x, -y, 0] for x, y in xy])
    marks = ([[1000 + x, 600] for x in (-150, 0, 175)] if edge in ("up", "down")
             else [[1000, 600 + y] for y in (0, -130, 30)])
    fit = RailResidual({"views": {"P": view(edge, marks)}}, "rail")
    for points in (rail, rail[::-1]):
        np.testing.assert_allclose(fit(points), np.array(expected) / 2)


def test_scan_aligned_segment_misses_and_per_view_order():
    data = {"views": {
        "B": view("down", [[1000, 600], [950, 600]]),
        "A": view("up", [[750, 600]], camera=dict(camera(), width=1500)),
    }}
    rail = [[0, -40, 0], [0, 40, 0], [100, 40, 0]]
    fit = RailResidual(data, "rail", ["A", "B"])
    np.testing.assert_allclose(fit(rail), [20, np.nan, -40 / 1.5])
    assert list(fit.slices) == ["B", "A"]
    np.testing.assert_allclose(fit.by_view(rail)["B"], [20, np.nan])
    penalty = RailResidual(data, "rail", miss=35)
    np.testing.assert_allclose(penalty(rail), [20, 35, -40 / 1.5])
    np.testing.assert_allclose(penalty([[-100, 0, 0], [100, 0, 0]]), [0, 0, 0])


def test_roundoff_in_oblique_projection_keeps_both_scan_aligned_endpoints():
    pose = dict(width=2048, height=1536, principal=[1029.25, 778.75], f_px=2000,
                matrix_world=[[.8, 0, .6, 3], [0, 1, 0, 0], [-.6, 0, .8, 4], [0, 0, 0, 1]])
    data = {"views": {"A": view("up", [[1029.25, 778.75]], camera=pose)}}
    # Both satisfy .8 * X - .6 * Z == 0. Projected X may differ by one ULP.
    rail = [[787.5, 1050, 1050], [825, 1100, 1100]]
    expected = -2000 * 1100 / (5000 - .6 * 825 - .8 * 1100) * 1000 / 2048
    np.testing.assert_allclose(RailResidual(data, "rail")(rail), [expected])


def test_only_explicit_guides_even_when_held_requested():
    data = {"views": {
        "A": view("up", [[1000, 602]]),
        "B": dict(use="check", camera=camera(1), features=None),
        "C": dict(camera=camera(2), features=None),
        "D": dict(use="guide", features={}),
    }}
    fit = RailResidual(data, "rail", ["B", "C", "D", "A"])
    assert list(fit.slices) == ["A"]
    np.testing.assert_allclose(fit([[-100, 0, 0], [100, 0, 0]]), [-1])
    with pytest.raises(ValueError, match="guide"):
        RailResidual(data, "rail", ["B", "C"])


@pytest.mark.parametrize("alias", [
    dict(camera=dict(camera(), f_px=1800, principal=[400, 350])),
    dict(image="other/../same.jpg"), dict(sha256="AB" * 32),
])
def test_held_alias_rejected_even_outside_requested_views(alias):
    guide = view("up", [[1000, 600]], image="same.jpg", sha256="ab" * 32)
    held = dict(use="check", camera=camera(1), features=None) | alias
    with pytest.raises(ValueError, match="held"):
        RailResidual({"views": {"A": guide, "B": held}}, "rail", "A")


def test_renamed_copy_of_held_photo_without_declared_hash(monkeypatch):
    guide = view("up", [[1000, 600]], image="guide.jpg")
    held = dict(use="check", camera=camera(1), image="copy.jpg")
    monkeypatch.setattr(Path, "is_file", lambda path: path.suffix == ".jpg")
    monkeypatch.setattr(Path, "open", lambda path, mode: BytesIO(b"identical photo bytes"))
    with pytest.raises(ValueError, match="photo"):
        RailResidual({"views": {"A": guide, "B": held}}, "rail")
