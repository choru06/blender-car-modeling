"""Pressed sheet: radii, hard edges and usual gaps."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"))
from sheet import GAPS, hard_edges, least_radius, setback


def test_flat_folds_need_wider_rounds():
    assert np.allclose(least_radius([5, 10, 15, 20]), [20, 8, 7, 4])
    assert least_radius(2) == 20 and least_radius(60) == 4
    assert np.all(np.diff(least_radius(np.linspace(0, 40, 50))) <= 0)
    assert abs(setback(90, 8) - 8) < 1e-9


def strip(turns):
    """A band that turns by the given angles between flat faces."""
    x, a, p = np.zeros(2), 0.0, [np.zeros(2)]
    for t in [*turns, 0]:
        x = x + 5 * np.array([np.cos(a), np.sin(a)])
        p.append(x)
        a += np.radians(t)
    p = np.array(p)
    n = len(p)
    v = np.vstack([np.c_[p[:, 0], np.zeros(n), p[:, 1]], np.c_[p[:, 0], np.full(n, 5), p[:, 1]]])
    f = [t for i in range(n - 1) for t in ((i, i + 1, n + i), (i + 1, n + i + 1, n + i))]
    return v, np.array(f)


def test_a_right_angle_is_found_and_a_round_one_is_not():
    hit = hard_edges(*strip([90]))
    assert hit["count"] == 1 and abs(hit["turn_deg"][0] - 90) < 1e-6 and abs(hit["length_mm"] - 5) < 1e-9
    assert hard_edges(*strip([22.5] * 4))["count"] == 0


def test_openings_differ_by_part():
    assert GAPS["hood"] < GAPS["doors"] < GAPS["between_doors"]
    assert all(1.5 <= g <= 5 for g in GAPS.values())
