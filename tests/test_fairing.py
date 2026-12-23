"""Folds roll with the radius asked for, waves go, volume stays, and light on paint tells a dent from none."""

from pathlib import Path
import json, sys
import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import fairing, gloss, live
from quality import projection
from test_lines import camera
from tracer import pack
from wire import Body


def sheet(nx, nz, f, x=(-1000, 1000), z=(300, 1100)):
    X, Z = np.meshgrid(np.linspace(*x, nx), np.linspace(*z, nz))
    P = np.c_[X.ravel(), f(X, Z).ravel(), Z.ravel()]
    i = np.arange(nx * nz).reshape(nz, nx)
    return P, np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)


def refine(P, quads, sharp, steps):
    for _ in range(steps):
        M, quads, sharp, *_ = fairing.subdivide(quads, len(P), sharp)
        P = M @ P
    return P, quads


def test_a_fold_gets_the_radius_that_was_asked_for():
    slope = np.tan(np.radians(15))
    P, Q = sheet(3, 9, lambda x, z: 900 - slope * np.abs(z - 700))
    line = [i for i in range(len(P)) if abs(P[i, 2] - 700) < 1]
    edges = list(zip(line[:-1], line[1:]))
    for want in (12.0, 40.0, 100.0):
        steps, turn = fairing.sharpness(Q, P, edges, [want] * len(edges))
        assert np.allclose(turn, 30, atol=0.5)
        X, _ = refine(P, Q, {tuple(sorted(e)): s for e, s in zip(edges, steps)}, 6)
        row = X[np.abs(X[:, 0]) < 1]
        row = row[np.argsort(row[:, 2])]
        k = int(np.argmin(np.abs(row[:, 2] - 700)))
        a, b, c = row[k - 1, 1:], row[k, 1:], row[k + 1, 1:]
        area = abs(np.cross(np.r_[b - a, 0], np.r_[c - a, 0])[2]) / 2
        r = np.linalg.norm(b - a) * np.linalg.norm(c - b) * np.linalg.norm(c - a) / (4 * area)
        assert 0.6 < r / want < 1.7, (want, r)


def test_words_and_numbers_set_the_edge_of_a_line():
    f = live.folded({"Fog_*": "crisp", "Belt": 30, "Shoulder": dict(radius_mm=40, hold=0.5, fade_mm=200)}, ["Fog_0", "Fog_1", "Belt", "Shoulder", "Roof"])
    assert f["Fog_1"]["radius_mm"] == 4 and f["Belt"]["radius_mm"] == 30 and f["Shoulder"]["hold"] == 0.5 and "Roof" not in f


def test_waves_go_and_the_shape_stays():
    rng = np.random.default_rng(2)
    true = lambda x, z: 850 - 40 * (x / 1000) ** 2 - 60 * ((z - 700) / 400) ** 2
    P, Q = sheet(21, 13, true)
    rough = P + np.c_[np.zeros(len(P)), rng.normal(0, 2.0, len(P)), np.zeros(len(P))]
    rim = {i for i in range(len(P)) if abs(P[i, 0]) > 999 or P[i, 2] in (300, 1100)}
    rough[sorted(rim)] = P[sorted(rim)]  # the lines around the sheet are right
    W = {i: np.eye(3) for i in rim}
    V, X, _ = fairing.solve(rough, rough, Q, ({}, set()), {}, set(), W, 2.0)
    inner = [i for i in range(len(P)) if i not in rim]
    left = np.abs(X[inner, 1] - P[inner, 1])
    assert np.sqrt((left**2).mean()) < 1.0 and np.abs(X[:, [0, 2]] - P[:, [0, 2]])[inner].max() < 3


def test_sharp_neighbours_do_not_blow_up_the_solution():
    P, Q = sheet(21, 13, lambda x, z: 850 - 40 * (x / 1000) ** 2)
    P[5 + 21 * 6] = P[6 + 21 * 6] + [0.05, 0, 0]  # an edge of a twentieth of a millimetre
    W = {i: np.eye(3) for i in range(len(P)) if abs(P[i, 0]) > 999}
    V, _, _ = fairing.solve(P, P, Q, ({}, set()), {}, set(), W, 5.0)
    assert np.linalg.norm(V - P, axis=1).max() < 30


def test_light_on_the_paint_finds_the_dent(tmp_path):
    """The photo is lit by a sky over a dark ground. Our first body lacks a dent of the real one."""
    dent = lambda x, z: -14 * np.exp(-(((x - 350) / 130) ** 2) - ((z - 700) / 110) ** 2)
    base = lambda x, z: 850 - 70 * (x / 1000) ** 2 - 90 * ((z - 650) / 450) ** 2
    cams = dict(A=camera((-1.5, 6, 1.2), (0, 0.8, 0.7)), B=camera((1.2, 6, 1.6), (0, 0.8, 0.7)))
    size = (1600, 1000)

    def body(f):
        P, Q = sheet(161, 81, f)
        return P, np.vstack([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])[np.argsort(np.r_[np.arange(len(Q)), np.arange(len(Q))], kind="stable")]

    P, T = body(lambda x, z: base(x, z) + dent(x, z))
    if (np.cross(P[T[0, 1]] - P[T[0, 0]], P[T[0, 2]] - P[T[0, 0]]))[1] < 0:
        T = T[:, ::-1]
    real, mirror = Body(P, T), None
    N = gloss.smooth_normals(real)
    for v, c in cams.items():
        k = pack(c)
        ids = real.seen(k, size, 1.0)
        eye = gloss.eye_of(k)
        t = np.maximum(ids, 0)
        X, n = real.p[T[t]].mean(2), N[T[t]].mean(2)
        d = X - eye
        d /= np.linalg.norm(d, axis=-1)[..., None]
        up = (d - 2 * (d * n).sum(-1)[..., None] * n)[..., 2]
        im = np.where(ids >= 0, 60 + 150 / (1 + np.exp(-up * 14)), 90)
        cv.imwrite(str(tmp_path / f"{v}.png"), cv.GaussianBlur(np.repeat(im[..., None], 3, 2).astype(np.uint8), (0, 0), 1))
    (tmp_path / "cams.json").write_text(json.dumps(dict(cameras=cams)))
    rows = {}
    for name, f in (("without", base), ("with", lambda x, z: base(x, z) + dent(x, z))):
        P, _ = body(f)
        np.savez(tmp_path / f"{name}.npz", points=P, tri=T, mat=np.zeros(len(T), int), names=np.array(["paint"]))
        cx = P[T].mean(1)
        owner = ["Front" if x < 0 else "Rear" for x in cx[::2, 0]]
        (tmp_path / "panels.json").write_text(json.dumps(owner))
        (tmp_path / f"{name}.json").write_text(json.dumps(dict(cameras="cams.json", images={v: v + ".png" for v in cams}, body=f"{name}.npz", panels="panels.json")))
        (tmp_path / name).mkdir()
        rows[name] = gloss.run(tmp_path / f"{name}.json", tmp_path / name)
    table = {k: {p["panel"]: p["difference"] for p in r["panels"]} for k, r in rows.items()}
    assert table["without"]["Rear"] > 2 * table["without"]["Front"], table
    assert table["with"]["Rear"] < 0.5 * table["without"]["Rear"], table
    assert rows["without"]["brief"]["worst"][0] == "Rear"
