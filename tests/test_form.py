"""One calm function per side of the car: it does not ripple, keeps creases, and the net set down on it is even"""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import fairing, form
import shell_net as net


def side(jitter=0.0, bend=0.0, seed=3, many=False):
    """A door skin as a net with four drawn lines. bend: slope that is added below the third line"""
    rng = np.random.default_rng(seed)
    x, z = np.linspace(-900, 900, 17), np.array([350, 390, 520, 600, 740, 800, 950, 1000, 1100.0])  # crowded and gaping rows
    X, Z = np.meshgrid(x, z)
    truth = lambda u, v: 850 - u**2 / 9000 - (v - 700) ** 2 / 6000 - bend * np.maximum(0, 740 - v)
    P = np.c_[X.ravel(), truth(X, Z).ravel(), Z.ravel()]
    i = np.arange(X.size).reshape(X.shape)
    q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    on = dict(Sill=i[0].tolist(), Low=i[2].tolist(), Mid=i[4].tolist(), High=i[6].tolist(), Belt=i[-1].tolist(), Front=i[:, 0].tolist(), Rear=i[:, -1].tolist())
    if many:
        on |= {f"More{k}": i[k].tolist() for k in (1, 3, 5, 7)}
    for n in ("Mid", "High", "Belt"):
        s = np.linspace(0, 1, 17)
        P[on[n], 1] += jitter * np.sin(2 * np.pi * (s * 2 + rng.random()))
    W = {v: np.diag([1.0, 1 / 6.0**2, 1.0]) for seq in on.values() for v in seq}
    return P, q, on, W, truth


def made(P, q, on, W, folds=None, **more):
    m = form.Mold(P, q, ["Door"] * len(q), on, W, dict(Side=dict(dict(over="side", panels=["Door"]), **more)), folds or {}, set())
    Q, held = m.fit().place()
    return m, Q, held


def lean(m, truth):
    u, v = np.meshgrid(np.linspace(-800, 800, 60), np.linspace(400, 1050, 30))
    p = np.c_[u.ravel(), truth(u, v).ravel(), v.ravel()]
    g = m.made["Side"].slope(p)
    real = np.c_[2 * u.ravel() / 9000, np.ones(u.size), 2 * (v.ravel() - 700) / 6000]
    return p, np.degrees(np.arccos(np.clip((g * real).sum(1) / np.linalg.norm(g, axis=1) / np.linalg.norm(real, axis=1), -1, 1)))


def test_lines_that_are_a_little_off_do_not_ripple_the_sheet():
    P, q, on, W, truth = side(jitter=4.0)
    m, Q, held = made(P, q, on, W)
    p, calm = lean(m, truth)
    _, tight = lean(made(P, q, on, {v: w * 100 for v, w in W.items()}, stiff=1e-4)[0], truth)  # a sheet that believes every line
    assert np.percentile(np.abs(m.made["Side"].off(p)), 95) < 6
    assert np.percentile(calm, 95) < 0.6 * np.percentile(tight, 95), (np.percentile(calm, 95), np.percentile(tight, 95))
    assert held == set(range(len(P)))


def test_a_crease_stays_a_crease_and_only_there():
    P, q, on, W, truth = side(bend=0.20, many=True)
    m, Q, held = made(P, q, on, W, dict(Mid=dict(radius_mm=8)), stiff=0.02, wide_mm=1200)
    f = m.made["Side"]
    assert [c.name for c in f.creases] == ["Mid"]
    at = lambda z: f.slope(np.array([[x, truth(x, z), z] for x in np.linspace(-500, 500, 9)]))
    turn = np.degrees(np.arctan((at(744) - at(736))[:, 2]))
    assert np.abs(np.abs(turn) - np.degrees(np.arctan(0.20))).max() < 2.5, turn
    assert np.abs(np.degrees(np.arctan((at(904) - at(896))[:, 2]))).max() < 0.6


def test_the_net_is_set_down_evenly_and_the_skin_lies_on_the_form():
    P, q, on, W, truth = side()
    m, Q, held = made(P, q, on, W)
    gap = lambda X: np.linalg.norm(X.reshape(9, 17, 3)[1:, 8] - X.reshape(9, 17, 3)[:-1, 8], axis=1)
    assert gap(Q)[:4].max() / gap(Q)[:4].min() < 0.6 * gap(P)[:4].max() / gap(P)[:4].min()  # rows between two lines share the room
    V = fairing.lay(Q, Q.copy(), q, ({}, set()), held, m.onto)
    S, at, n, Qf = None, {}, len(Q), q
    for _ in range(3):
        M, Qf, at, *_e = fairing.subdivide(Qf, n, at)
        S, n = M if S is None else M @ S, M.shape[0]
    X = np.asarray(S @ V)
    inner = (np.abs(X[:, 0]) < 850) & (X[:, 2] > 380) & (X[:, 2] < 1080)
    assert np.abs(m.made["Side"].off(X[inner])).max() < 0.6


def test_nose_corner_and_side_are_one_height_over_a_ring():
    t = np.linspace(-np.pi, np.pi, 400)
    P = np.c_[2000 * np.cos(t), 850 * np.sin(t), np.full(400, 700.0)]
    b = form.Belt(P[P[:, 1] >= -0.5])
    uv, h = b(P)
    k = P[:, 1] > 1
    assert (np.diff(uv[k, 0][np.argsort(P[k, 0])]) > 0).all()  # once around, no step
    for x in (-1200.0, 1200.0):  # the other half is the same half again, seen from the nose or from the tail
        left, right = b(np.array([[x, 700, 600]])), b(np.array([[x, -700, 600]]))
        assert np.allclose(right[0][0, 0], -left[0][0, 0] if x < 0 else 2 * b.s[-1] - left[0][0, 0]) and np.allclose(left[1], right[1])


def test_a_strip_round_the_corner_is_counted_from_the_ring():
    """The end of a bumper runs from the wheel to the middle of the tail. Over any plane its front end is a wall, and a height over a plane cannot be a wall"""
    import sheets

    t = np.linspace(0, 1, 40)[:, None]
    way = np.vstack([np.array([1600.0, 880, 0]) * (1 - t) + np.array([1850.0, 860, 0]) * t, np.array([1900.0, 780, 0]) * (1 - t) + np.array([2060.0, 0, 0]) * t])
    strip = np.vstack([way + [0, 0, 300], way + [0, 0, 520]])
    n = len(way)
    runs = np.array([(k * n + i, k * n + i + 1) for k in (0, 1) for i in range(n - 1)] + [(0, n)])
    car = np.array([[-2200.0, 0, 500], [-2000, 800, 500], [0, 900, 500], [2000, 800, 500], [2100, 0, 500]])
    tilted = form.Flat(P=strip, way=np.array([0.43, 0, -0.9]))  # what the faces between the lines had said
    assert sheets.steep_share(tilted, strip, runs) > 0.08
    assert sheets.steep_share(form.Belt(np.vstack([car, strip])), strip, runs) < 0.02
