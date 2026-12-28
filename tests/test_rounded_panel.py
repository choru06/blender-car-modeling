"""Rounded control cages, including the actual loop consumed by a return strip."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"))
from car_tools import _border, rounded_panel
from mesh_quality import analyse
from study_uv import charts
from surface_audit import check_uv


@pytest.mark.parametrize("size,spans,k", [
    ((30, 30, 10), (1, 1), 1),
    ((520, 110, 10), (20, 6), 2),
    ((85, 160, 20), (3, 8), 3),
    ((145, 75, 18), (9, 5), 4),
])
def test_fillet_stations_and_quad_flow(size, spans, k):
    w, h, r = size
    p, q, b = rounded_panel(w, h, r, spans=spans, corner_steps=k)
    assert p.shape[1] == 3 and not p[:, 2].any()
    assert q.shape[1] == 4 and q.dtype.kind in "iu" and b.dtype.kind in "iu"
    assert len(np.unique(b)) == len(b) == 2 * sum(spans) + 8 * k
    assert _border(q) == set(zip(b, np.roll(b, -1)))
    assert len(p) == len(q) + len(b) // 2 + 1
    edges = np.roll(p[q], -1, axis=1) - p[q]
    assert (np.cross(edges, np.roll(edges, -1, axis=1))[:, :, 2] > 0).all()

    half = np.array([w, h]) / 2
    loop = p[b, :2]
    for sign in (-1, 1):
        np.testing.assert_array_equal(np.isclose(loop, sign * half).sum(0), np.array(spans[::-1]) + 1)
    angle = np.linspace(0, np.pi / 2, 2 * k + 1)
    for sign in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        d = loop * sign - (half - r)
        arc = d[(d >= -1e-9).all(1)]
        np.testing.assert_allclose(arc[arc[:, 0].argsort()], r * np.c_[np.sin(angle), np.cos(angle)], atol=1e-10)

    # Check both grid reflections, including the nonuniform transition near each end.
    xy = p[:, :2].round(9)
    coords = set(map(tuple, xy))
    assert len(coords) == len(p)
    for sign in ((-1, 1), (1, -1)):
        assert set(map(tuple, xy * sign)) == coords
    faces = np.bincount(q.ravel(), minlength=len(p))
    assert (faces[b] == 2).all()
    inside = np.setdiff1d(np.arange(len(p)), b)
    poles = inside[faces[inside] != 4]
    assert (faces[poles] == 3).all()
    assert len(poles) == len(np.unique(np.sign(p[poles, :2]), axis=0)) == 4


@pytest.mark.parametrize("size", [(520, 110, 10), (540, 130, 16)])
def test_plate_quality_and_continuous_uv(size):
    p, q, b = rounded_panel(*size)
    audit = analyse(p, q, ["plate"] * len(q))
    assert not audit["issues"] and audit["minimum"] >= .866
    assert audit["poles"] == 4 and audit["boundary_edges"] == len(b)
    uv = charts(p, q)
    # Each vertex has a single UV, including the four poles.
    per_vertex = np.empty((len(p), 2), uv.dtype)
    per_vertex[q] = uv
    np.testing.assert_array_equal(per_vertex[q], uv)
    for diagonal in (0, 1):
        loops = np.roll(np.arange(q.size).reshape(q.shape), diagonal, axis=1)
        tri = loops[:, [[0, 1, 2], [2, 3, 0]]].reshape(-1, 3)
        report = check_uv(uv.reshape(-1, 2), tri, np.arange(len(tri)) // 2, "unique", True)
        assert report["flat"] == report["reversed"] == report["pairs"] == report["outside"] == 0


@pytest.mark.parametrize("size", [
    (0, 20, 2), (20, -1, 2), (40, 20, 0), (40, 20, -1), (40, 20, 10),
    (20, 40, 11), (np.inf, 40, 2), (40, np.nan, 2), (40, 20, True),
])
def test_invalid_dimensions(size):
    with pytest.raises(ValueError):
        rounded_panel(*size)


@pytest.mark.parametrize("spans,k", [
    ((0, 2), 1), ((3, -2), 2), ((2, 1.5), 2), ((True, 2), 1), ((3,), 2),
    (3, 2), ((1, 2, 3), 2), ((3, 2), 0), ((3, 2), 2.0), ((3, 2), True),
])
def test_invalid_station_counts(spans, k):
    with pytest.raises(ValueError, match="spans"):
        rounded_panel(100, 70, 6, spans=spans, corner_steps=k)
