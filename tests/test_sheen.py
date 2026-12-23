"""A crowned sheet stays crowned, corners stay corners, and a photo of paint gives back the depth of a groove."""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import fairing, live, sheen
import shell_net as net
from test_lines import camera
from test_fairing import refine
from tracer import pack
from wire import Body

BALL = 2500.0


def crowned(nx, nz, lean=0.0):
    """A piece of a ball, and a net on it that may run at an angle"""
    X, Z = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, nz))
    X = X + lean * (0.35 * Z * (1 - X) * X * 2 + 0.12 * np.sin(5 * Z) * X * (1 - X) * 4)
    X, Z = X * 1200 - 600, Z * 1000 - 500
    P = np.c_[X.ravel(), (np.sqrt(BALL**2 - X**2 - Z**2) - BALL + 850).ravel(), Z.ravel()]
    i = np.arange(nx * nz).reshape(nz, nx)
    rim = set(i[0]) | set(i[-1]) | set(i[:, 0]) | set(i[:, -1])
    return P, np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4), rim


def test_a_crowned_sheet_does_not_sink(monkeypatch):
    monkeypatch.setattr(fairing, "KEEP", 1000.0)  # only the rim holds it, so the energy alone gives the shape
    for lean in (0.0, 1.0):
        P, Q, rim = crowned(11, 9, lean)
        M, q = None, Q
        n, at = len(P), {}
        for _ in range(2):
            m, q, at, *_ = fairing.subdivide(q, n, at)
            M, n = m if M is None else m @ M, m.shape[0]
        V0 = np.linalg.solve(M[: len(P)].toarray(), P)
        for strength in (2.0, 200.0):
            V, _, _ = fairing.solve(P, V0, Q, ({}, set()), {}, set(), {v: np.eye(3) * 4 for v in rim}, strength)
            X = M @ V
            inside = (np.abs(X[:, 0]) < 540) & (np.abs(X[:, 2]) < 440)
            off = np.abs(np.linalg.norm(X - [0, 850 - BALL, 0], axis=1) - BALL)[inside]
            assert np.percentile(off, 95) < 5.0, (lean, strength, off.max())  # the crown is 120 mm high


def test_a_corner_in_a_fold_stays_a_corner():
    i = np.arange(49).reshape(7, 7)
    X, Z = np.meshgrid(np.arange(7) * 100.0, np.arange(7) * 100.0)
    P = np.c_[X.ravel(), np.zeros(49), Z.ravel()]
    Q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    chain = [*i[3, :4], *i[4:, 3]]
    sharp = {tuple(sorted(map(int, e))): 4.0 for e in zip(chain[:-1], chain[1:])}
    swept, _ = refine(P, Q, dict(sharp), 3)
    held, _ = refine(P, Q, {**sharp, (int(i[3, 3]),): 4.0}, 3)
    corner = P[i[3, 3]]
    assert np.linalg.norm(swept[i[3, 3]] - corner) > 10 and np.linalg.norm(held[i[3, 3]] - corner) < 1


def test_an_end_that_leaves_the_sheet_is_named():
    x = np.linspace(0, 1200, 60)
    calm = np.c_[x, 850 - (x - 600) ** 2 / 9000, 900 + 0.05 * x]
    N = np.tile([0.0, 1.0, 0.0], (60, 1))
    horn = calm.copy()
    horn[:, 1] += 18 * np.clip(1 - x / 140, 0, 1) ** 2
    assert live.hooks(calm, N) == []
    found = live.hooks(horn, N)
    assert [e for e, _ in found] == [0] and 10 < found[0][1] < 25


def test_photos_at_eye_level_leave_the_depth_of_a_level_line_open():
    P = np.array([[0.0, 850, 1000], [0.0, 850, 1000]])
    N = np.tile([0.0, 1.0, 0.0], (2, 1))
    cams = dict(A=camera((-1.5, 6, 1.0), (0, 0.85, 1.0)), B=camera((1.5, 6, 1.0), (0, 0.85, 1.0)))
    W = fairing.certainty(P, N, [0, 1], cams, ways={0: [np.array([1.0, 0, 0])], 1: [np.array([0, 0, 1.0])]})
    depth = [float(np.sqrt(np.linalg.inv(W[v])[1, 1])) for v in (0, 1)]
    height = float(np.sqrt(np.linalg.inv(W[0])[2, 2]))
    assert depth[0] > 10 and height < 0.25 * depth[0] and depth[1] < 0.6 * depth[0], (depth, height)


def door(groove, nx=17, nz=11):
    """Both sides of a car with level lines. The sheet may be sunk between the two that edge a groove."""
    X, Z = np.meshgrid(np.linspace(-1000, 1000, nx), np.linspace(400, 1000, nz))
    y = 880 - 50 * (X / 1000) ** 2 - 90 * ((Z - 700) / 400) ** 2
    y = y - groove * np.clip(1 - np.abs(Z - 700) / 120, 0, 1) * np.exp(-((X / 700) ** 4))
    i = np.arange(nx * nz).reshape(nz, nx)
    q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    P = np.c_[X.ravel(), y.ravel(), Z.ravel()]
    Q = np.vstack([q, q[:, ::-1] + len(P)])
    if np.cross(P[q[0, 2]] - P[q[0, 0]], P[q[0, 3]] - P[q[0, 1]])[1] < 0:
        Q = Q[:, ::-1]
    rows = {n: i[k].tolist() for n, k in (("Sill", 0), ("EdgeLow", 3), ("Mid", 5), ("EdgeUp", 7), ("Belt", 10))}
    ends = {n: i[:, k].tolist() for n, k in (("GapF", 0), ("GapR", nx - 1))}
    on = {**rows, **ends}
    on.update({n + "~": [v + len(P) for v in s] for n, s in list(on.items())})
    return np.vstack([P, P * [1, -1, 1]]), Q, on


def shoot_paint(P, Q, sharp, cams, size, rng=None):
    X, T = refine(P, Q, dict(sharp), 3)
    T = np.vstack([T[:, [0, 1, 2]], T[:, [0, 2, 3]]])
    body, out = Body(X, T), []
    N = net.normals(X, np.c_[T, T[:, :1]])
    for v, c in cams.items():
        k = pack(c)
        ids = body.seen(k, size, 1.0)
        t = np.maximum(ids, 0)
        n = N[T[t]].mean(2)
        n /= np.linalg.norm(n, axis=-1)[..., None] + 1e-9
        d = X[T[t]].mean(2) - sheen.eye_of(k)
        d /= np.linalg.norm(d, axis=-1)[..., None]
        up = sheen.mirrored(d, n)[..., 2]
        im = np.where(ids >= 0, 60 + 150 / (1 + np.exp(-up * 7)), 90)
        if rng is not None:  # a photo that has nothing to do with the car
            im = np.asarray(rng.uniform(40, 220, (size[1] // 50, size[0] // 50))).repeat(50, 0).repeat(50, 1)
        out.append((v, np.repeat(im[..., None], 3, 2).astype(np.uint8), k, size))
    return out


def setup(groove, rng=None):
    size = (1200, 800)
    cams = {n: camera((x, 6, z), (0, 0.8, 0.7), size=size) for n, x, z in (("A", -2.4, 1.0), ("B", 0.3, 1.5), ("C", 2.2, 1.1), ("D", -1.1, 2.0))}
    real, Q, on = door(groove)
    ours, _, _ = door(0.0)
    sharp = {tuple(sorted(e)): 3.0 for k in ("EdgeLow", "Mid", "EdgeUp") for m in (k, k + "~") for e in zip(on[m][:-1], on[m][1:])}
    photos = shoot_paint(real, Q, sharp, cams, size, rng)
    folds = (sharp, set(sharp))
    n = len(ours) // 2
    N = net.normals(ours, Q)
    W = {}
    for name, s in on.items():
        for v in s:  # the middle line is drawn at the right height, its depth is open
            W[v] = np.eye(3) if not name.startswith("Mid") else np.eye(3) - np.outer(N[v], N[v]) + np.outer(N[v], N[v]) / 12**2
    along = {}
    sheet = sheen.Sheet(ours, ours.copy(), Q, folds, on, set(), W, along, ["Door"] * len(Q), [["*", "paint"]])
    V0 = fairing.solve(ours, ours.copy(), Q, folds, on, set(), W, 2.0, along=along)[0]
    return sheet, photos, real, n, on, V0


def test_paint_tells_how_deep_a_drawn_groove_is():
    sheet, photos, real, n, on, _ = setup(14.0)
    V, X, note = sheen.refine(sheet, photos[:3], photos[3:], seconds=25)
    assert note["used"], note
    mid = [v for v in on["Mid"] if abs(real[v, 0]) < 500]
    before = np.abs(880 - 50 * (real[mid, 0] / 1000) ** 2 - real[mid, 1]).mean()
    assert np.abs(X[mid, 1] - real[mid, 1]).mean() < 0.4 * before, (before, X[mid, 1] - real[mid, 1])
    floor = sheet.score(real, photos[3:])["D"]["error"]  # what even the true shape leaves unexplained
    was, now = (note["proof"]["D"][k]["error"] - floor for k in ("before", "after"))
    assert now < 0.75 * was, (floor, note["proof"])
    assert np.abs(X[:n] * [1, -1, 1] - X[n:]).max() < 0.05  # both sides stay twins


def test_photos_that_tell_nothing_change_nothing():
    sheet, photos, _, _, _, V0 = setup(0.0, np.random.default_rng(4))
    V, X, note = sheen.refine(sheet, photos[:3], photos[3:], seconds=10)
    assert not note["used"] and np.abs(V - V0).max() < 1e-6, note
