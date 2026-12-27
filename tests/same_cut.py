"""The guard on the audited cut: another numbering is the same cut, any real change is not. Runs in Blender."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import numpy as np
from dress import moved

rng = np.random.default_rng(2)
n = 12
P = np.array([[x * 90.0, y * 70.0, 5 * np.sin(x) + 3 * y] for y in range(n) for x in range(n)])
F = [(y * n + x, y * n + x + 1, y * n + x + n + 1, y * n + x + n) for y in range(n - 1) for x in range(n - 1)]
P, F = np.vstack([P, P]), F + [tuple(v + n * n for v in f) for f in F]  # two sheets that touch share places, not points
body = lambda p, f: SimpleNamespace(p=p, faces=f)
new = rng.permutation(len(P))  # old number -> new number
Q = np.empty_like(P)
Q[new] = P
G = [tuple(int(new[v]) for v in np.roll(F[i], int(rng.integers(4)))) for i in rng.permutation(len(F))]
ok = lambda c: c["points"] == 0 and c["faces"] == 0 and c["far_mm"] < 1e-3
for kind in (list, np.array):  # faces come as tuples, or as one table when all have as many corners
    assert ok(moved(body(P, kind(F)), body(P, kind(F)))) and ok(moved(body(P, kind(F)), body(Q, kind(G)))), "the same cut with other numbers"
shifted = Q.copy()
shifted[7, 2] += 0.01
assert not ok(moved(body(P, F), body(shifted, G))), "one point 0.01 mm off"
assert not ok(moved(body(P, F), body(Q, G[1:]))), "a face is gone"
turned = [*G[1:], (*G[0][:3], G[5][0])]
assert not ok(moved(body(P, F), body(Q, turned))), "a face joins other points"
assert not ok(moved(body(P, F), body(np.vstack([Q, Q[:1]]), G))), "a point too many"
assert not ok(moved(body(P,F),body(Q,[G[0][::-1],*G[1:]]))), "reversed winding"
first,second=body(P,F),body(Q,G)
first.e,second.e=np.array([[0,1],[1,2]]),np.array([[new[2],new[1]]])
assert moved(first,second)["edges"]==1, "lost edge"
print("Same cut passed")
