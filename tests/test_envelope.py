"""Contact pixels are measurements of tangency, independent of material identity."""

from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"))
from shell_geometry import connected, contact
from quality import project


@pytest.mark.parametrize(
    "faces,n,err",
    [
        ([[0, 1, 2], [2, 1, 3]], 1, 0),
        ([[0, 1, 2], [1, 2, 3]], 1, 1),
        ([[0, 1, 2], [2, 3, 4]], 2, 0),
        ([[1, 2, 3], [4, 5, 6], [3, 2, 4]], 2, 0),
        ([[0, 1, 2], [4, 5, 3], [2, 1, 5], [5, 4, 2]], 1, 0),
    ],
)
def test_edge_connection(faces, n, err):
    metrics = connected(np.array(faces, int))
    assert metrics["components"] == n
    assert metrics["inconsistent_orientation"] == err


def test_perspective_contact():
    vertices = np.array(
        [[-400, -500, 2000], [400, -500, 2000], [800, 600, 3000], [-800, 600, 3000]], float
    )
    P = np.array([[1000.0, 0, 500, 0], [0, 1000.0, 500, 0], [0, 0, 1, 0]])
    edge = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
    r = contact(vertices, edge, P, dict(pixel=[710, 500], out=[1, 0]))
    assert r["error_px"] == pytest.approx(200 + 250 / 450 * (800 / 3 - 200) - 210)
    assert np.allclose(project(P, r["contact_mm"] * 0.001), r["projection_px"])
    assert contact(vertices, edge, P, dict(pixel=[510, 720], out=[1, 0])) is None
    s = contact(vertices, edge, P, dict(pixel=[710, 500], out=[1, 0], mode="support"))
    assert s["error_px"] == pytest.approx(800 / 3 - 210)
    assert abs(s["projection_px"][1] - 500) > 100
