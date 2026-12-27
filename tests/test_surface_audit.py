from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
from surface_audit import check_uv, overlap


def test_overlapping_island_reports_source_faces_and_keeps_shared_policy():
    uv = np.array([[0, 0], [1, 0], [0, 1], [0.23, 0.15], [0.3, 0.15], [0.25, 0.35]], float)
    t = np.array([[0, 1, 2], [5, 4, 3]])
    f = np.array([13, 21])
    info = check_uv(uv, t, f, "unique", True)
    assert info["pairs"] == 1 and set(info["overlap_faces"]) == {13, 21}
    assert info["reversed_face"] == 21 and info["outside"] == 0
    assert "pairs" not in check_uv(uv, t, f, "shared", True)


@pytest.mark.parametrize(
    "other", [[[1, 0], [1, 1], [0, 1]], [[1, 0], [2, 0], [1, 1]], [[0, -1], [1, -1], [0.5, 0]]]
)
def test_shared_edge_or_contact_does_not_count_as_overlap(other):
    t = np.asarray([[[0, 0], [1, 0], [0, 1]], other], float)
    assert overlap(t) == (0, None)


def test_crossing_strips_and_overlap_cap():
    t = np.array([[[0, 0], [2, 0], [1, 0.1]], [[1, -0.5], [1.1, 0.5], [0.9, 0.5]]], float)
    assert overlap(t)[0] == 1
    assert overlap(t, 0) == (None, None)


def test_overlaps_do_not_mask_flat_or_invalid_uv():
    uv = np.array([[0, 0], [1, 0], [2, 0]], float)
    t = np.array([[0, 1, 2]])
    face = np.array([17])
    assert check_uv(uv, t, face, "unique", True)["flat_face"] == 17
    assert check_uv(uv, t, face, "unique", True)["outside"] == 1
    uv[0, 0] = np.nan
    assert check_uv(uv, t, face, "unique", True) == {"invalid": True}
