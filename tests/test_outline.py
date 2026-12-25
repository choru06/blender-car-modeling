"""The outline of a body against its background, and what it says about cameras and metal. Shapes whose right answer is known, no Blender, no real car"""

from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import adjust, cage, doubt, live, outline, shell_net
from fit import from_world, shoot
from test_rules import camera


def egg(size=1.0, n=48):
    """A closed body the size of a car, both halves, from squares"""
    u, v = np.meshgrid(np.linspace(-0.995, 0.995, n) * np.pi / 2, np.linspace(0, 2 * np.pi, 2 * n + 1)[:-1], indexing="ij")
    P = np.stack([2100 * size * np.sin(u), 880 * size * np.cos(u) * np.cos(v), 760 + 700 * size * np.cos(u) * np.sin(v)], -1).reshape(-1, 3)
    at = lambda i, j: i * 2 * n + j % (2 * n)
    Q = np.array([[at(i, j), at(i, j + 1), at(i + 1, j + 1), at(i + 1, j)] for i in range(n - 1) for j in range(2 * n)])
    return P, Q


def seen(eye, lens=60):
    c = camera(eye, [0, 0, 0.75], f=lens / 36 * 1200)
    return c, from_world(c), (c["width"], c["height"])


def edge_of(P, Q, cam, size):
    """The true outline: [x, y, 1] all around"""
    m = outline.paint(P, np.vstack([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]), cam, size)
    X = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0].astype(float)
    return np.c_[X, np.ones(len(X))]


def test_a_photo_gives_the_outline_and_clicks_repair_it():
    P, Q = egg()
    c, cam, size = seen([-7.5, 5.0, 1.5])
    T = np.vstack([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
    m = outline.paint(P, T, cam, size)
    rng = np.random.default_rng(2)
    im = np.dstack([np.where(m > 0, a, b) for a, b in ((170, 60), (150, 90), (140, 70))]).astype(np.uint8)
    im = cv2.GaussianBlur(np.clip(im + rng.normal(0, 4, im.shape), 0, 255).astype(np.uint8), (0, 0), 0.8)
    rough = outline.paint(egg(0.985)[0], T, cam, size)
    O = outline.trace(im, rough)
    true = edge_of(P, Q, cam, size)
    off = np.linalg.norm(O[:, None, :2] - true[None, :, :2], axis=2).min(1)
    assert (O[:, 2] > 0.3).mean() > 0.95 and np.percentile(off, 95) < 1.3
    # a bite taken out by a shadow, and the clicks that say where the car really ends
    top = true[true[:, 1].argmin(), :2].astype(int)
    cv2.circle(im, tuple(map(int, top + [0, 6])), 40, (60, 90, 70), -1)
    bad = outline.trace(im, rough)
    near = true[np.abs(true[:, 0] - top[0]) < 70]
    near = near[near[:, 1] < top[1] + 60]
    line = near[np.argsort(near[:, 0])][:: max(1, len(near) // 8), :2]
    good = outline.trace(im, rough, clicks=[line.tolist()])
    worst = lambda O: np.linalg.norm(true[None, :, :2] - O[:, None, :2], axis=2).min(1).max()
    assert worst(bad) > 8 and worst(good) < 3.5
    gone = outline.trace(im, rough, skip=[[top[0] - 60, top[1] - 20, top[0] + 60, top[1] + 60]])
    inside = np.abs(gone[:, :2] - top).max(1) < 19
    assert not gone[inside, 2].any()


def test_metal_that_is_too_small_is_told_so():
    P, Q = egg()
    small, _ = egg(0.98)
    O, cams, sizes = {}, {}, {}
    for v, eye in dict(a=[-7.5, 5.0, 1.5], b=[0.5, 11.0, 1.2]).items():
        c, cam, size = seen(eye)
        O[v], cams[v], sizes[v] = edge_of(P, Q, cam, size), cam, size
    rows = outline.against(small, Q, ["Shell"] * len(Q), shell_net.normals(small, Q), O, cams, sizes)
    assert len(rows) > 60 and all(r["round"] for r in rows) and {r["photo"] for r in rows} == {"a", "b"}
    # every row lands on the true body, although the body as it stood knew nothing of it
    X = np.array([r["at"] + r["out"] * r["mm"] for r in rows])
    r = np.sqrt((X[:, 0] / 2100) ** 2 + (X[:, 1] / 880) ** 2 + ((X[:, 2] - 760) / 700) ** 2)
    assert np.abs(r - 1).max() < 0.012 and min(x["mm"] for x in rows) > 5
    assert not [r for r in outline.against(P, Q, ["Shell"] * len(Q), shell_net.normals(P, Q), O, cams, sizes) if abs(r["mm"]) > 4]


def test_the_outline_tells_how_far_away_a_camera_stood():
    """Lines on the tail alone fit from far away with a long lens as well as from near with a short one. The nose, far behind, does not"""
    rng = np.random.default_rng(4)
    y = np.linspace(-700, 700, 40)
    tail = {f"L{k}": np.c_[2050 - 60 * (y / 700) ** 2 - 0.15 * z, y, np.full(40, z)] for k, z in enumerate((420.0, 700.0, 980.0, 1300.0))}
    c, cam, size = seen([13.0, 1.6, 1.4], lens=135)
    P, Q = egg()
    N = shell_net.normals(P, Q)
    rows = outline.against(P, Q, ["Shell"] * len(Q), N, dict(t=edge_of(P, Q, cam, size)), dict(t=cam), dict(t=size))
    wrong = cam.copy()  # twice as far, twice the lens: the tail looks the same
    far = cam[3:6] - np.array([2.0, 0, 0.8])
    wrong[3:6], wrong[6] = cam[3:6] + 0.35 * far, cam[6] + np.log((np.linalg.norm(far) * 1.35) / np.linalg.norm(far))
    looks = []
    for n, X in tail.items():
        q = shoot(cam, X, size) + rng.normal(0, 0.15, (40, 2))
        t = np.gradient(q, axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None]
        looks.append(dict(line=n, side=1, photo="t", at=np.arange(40.0).clip(0, 38.9), uv=q, normal=np.stack([-t[:, 1], t[:, 0]], 1), alone=1.0, mm=1.0))
    rim = dict(t=dict(X=np.array([r["at"] * [1, r["half"], 1] for r in rows]), uv=np.array([r["uv"] for r in rows]), way=np.array([r["way"] for r in rows]), per_px=np.array([r["per_px"] for r in rows]), sd=np.array([5 / r["per_px"] for r in rows]), panel=["Shell"] * len(rows)))  # fmt: skip
    error = lambda C: float(np.median(np.linalg.norm(shoot(C["t"], rim["t"]["X"], size) - shoot(cam, rim["t"]["X"], size), axis=1)))
    start = error(dict(t=wrong))
    without, held = {"t": wrong.copy()}, {"t": wrong.copy()}
    for cams, r in ((without, None), (held, rim)):
        for _ in range(3):
            adjust.solve({n: adjust.Line(n, X) for n, X in tail.items()}, cams, dict(t=size), looks, [], stay=list(tail), start={v: x.copy() for v, x in cams.items()}, rim=r, far=8.0)
    assert start > 4 and error(held) < 0.25 * start and error(held) < 0.5 * error(without)


def test_two_edges_of_a_strip_move_together():
    x = np.linspace(0, 900, 60)
    lines = dict(A=adjust.Line("A", np.c_[x, 0 * x + 500, 0 * x + 800]), B=adjust.Line("B", np.c_[x, 0 * x + 500, 0 * x + 812]), Far=adjust.Line("Far", np.c_[x, 0 * x + 500, 0 * x + 900]))
    pairs = adjust.side_by_side(lines)
    assert pairs and {(p[0], p[2]) for p in pairs} == {("A", "B"), ("B", "A")}
    metal = [("A", [[float(a), 500, 800, 0, 0, 1, 25.0, 2.0] for a in x[::6]])]
    alone = {n: adjust.Line(n, l.X) for n, l in lines.items()}
    adjust.solve(alone, {}, {}, [], [], metal=metal)
    adjust.solve(lines, {}, {}, [], [], metal=metal, pairs=pairs)
    gap = lambda L: float(np.median(L["B"].now()[:, 2] - L["A"].now()[:, 2]))
    assert gap(alone) < -5 and gap(lines) > 7


@pytest.mark.parametrize("fade", (0, 150))
def test_a_moulding_ends_where_it_was_drawn(fade):
    x = np.linspace(0, 700, 120)
    C = dict(Low=np.c_[0 * x + 1500, x, 700 - 0.00006 * x**2], Up=np.c_[0 * x + 1500, x, 712 + 2 * np.sin(x / 60) - 0.00006 * x**2])
    ends = C["Up"][[0, -1], 1].copy()
    live.banded(C, dict(Up=dict(beside="Low", mm=12, fade_mm=fade)))
    assert np.abs(C["Up"][[0, -1], 1] - ends).max() < 1.0
    mid = slice(30, 90)
    assert np.ptp(C["Up"][mid, 2] - C["Low"][mid, 2]) < 0.4


def test_a_bend_beside_a_corner_is_that_corner():
    """Another panel has its corner on the bend. A second point a finger away would close the squares between them"""
    a = np.linspace(0, 1, 40)[:, None]
    X = np.vstack([np.array([[0, 0, 0]]) + a * [[200, 0, 0]], np.array([[200, 0, 0]]) + a[1:] * [[60, 0, -190]]])
    path = shell_net.Path("L", X)
    at = path.near(np.array([203.0, 0, -9.0]))[0]
    piece = lambda lo, hi: dict(path=path, a=lo, b=hi, bridge=False, free=False)
    patches = [dict(id="One", sides=[[piece(0.0, 1.0)]]), dict(id="Two", sides=[[piece(0.0, at)]]), dict(id="Three", sides=[[piece(at, 1.0)]])]
    cage.pin(patches)
    inner = [q["b"] for q in patches[0]["sides"][0][:-1]]
    assert inner == [at] and len(patches[1]["sides"][0]) == 1


def test_few_wrong_lines_do_not_bend_the_judge():
    x = np.linspace(-1, 1, 60)
    R = np.stack([np.ones(60), x, x**2, x**3, x**4, x**5], 1)
    y = 3 + 10 * x**2
    y[40:46] += 25
    r, w, _ = doubt.stiff_fit(R, y, np.full(60, 1.0), np.diag([1e-6] * 6))
    assert np.abs(r[:38]).max() < 1.0 and np.abs(r[41:45] - 25).max() < 2.0 and w[41:45].max() < 0.1
