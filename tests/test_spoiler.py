"""What grows out of the end of the roof. No Blender, no real car"""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import parts


class Roof:
    """A flat roof that ends at x = 1450, and a pane that falls away from there at 45 degrees"""

    y = np.linspace(560, 0, 40)
    lines = dict(End=np.stack([0 * y + 1450, y, 0 * y + 1530], 1), Edge=np.stack([1450 + 150 * (1 - (y / 560) ** 4), y, 1528 - 2 * (y / 560)], 1))

    def line(self, n):
        return self.lines[n]

    def on(self, P):
        P = np.array(P, float)
        P[:, 2] = np.where(P[:, 0] <= 1450, 1530, 1530 - (P[:, 0] - 1450))
        return P

    def out(self, P):
        return np.where(P[:, :1] <= 1450, [[0, 0, 1.0]], [[0.7071, 0, 0.7071]])


def test_a_spoiler_goes_on_from_the_roof():
    (m,) = parts.spoiler(Roof(), dict(name="Wing", edge="Edge", root="End", thick_mm=26))
    P = np.vstack(m.v)
    ring = P.reshape(-1, 10, 3)
    assert not m.mirror and np.allclose(sorted(ring[:, 0, 1]), sorted(-ring[:, 0, 1]))  # both halves in one piece
    mid = ring[len(ring) // 2]
    assert abs(mid[0, 1]) < 1 and abs(mid[5, 0] - 1600) < 1 and abs(mid[5, 2] - 1528) < 1  # it ends where its edge was read
    assert np.abs(np.diff(mid[:6, 2])).max() < 2  # level like the roof before it
    assert 20 < mid[5, 2] - mid[6, 2] < 30 and mid[9, 0] < 1500 and mid[9, 2] < 1510  # thick at its edge, and its foot stands on the pane
    tips = ring[[0, -1]]
    assert np.ptp(tips[:, 5:7, 2], axis=1).max() < 6  # thin where it runs out into the side
    assert all(len(set(f)) == len(f) for f in m.f)
