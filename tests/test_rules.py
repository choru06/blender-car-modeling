"""Lines are rules, sheets hold on to them, every photo is looked at again. Nothing here needs Blender or a real car."""

from pathlib import Path
import sys
import numpy as np
import cv2 as cv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import critique, direct, edit, law, ledger, live, sheets, stroke

bend = lambda X: float(np.abs(np.diff(X, 3, axis=0)).max())


def camera(at, to, f=1400.0, size=(1200, 800)):
    """Blender camera that looks at a point. Places in metres"""
    at, to = np.array(at, float), np.array(to, float)
    z = (at - to) / np.linalg.norm(at - to)
    x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x)
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = np.c_[x, np.cross(z, x), z], at
    return dict(matrix_world=M.tolist(), f_px=f, width=size[0], height=size[1])


def corner_body(deep=0.0, wave=0.0):
    x = np.linspace(-900, 900, 19)
    rows = [(850 - 250 * k, 1000 + 45 * k) for k in (1, 0.66, 0.33)] + [(850, 1000)] + [(850 + 12 * k, 1000 - 180 * k) for k in (1, 2, 3)]
    P = np.array([[u, y - u * u / 30000, z] for y, z in rows for u in x])
    i = np.arange(len(P)).reshape(len(rows), 19)
    q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    owner = np.array(["Top"] * 54 + ["Side"] * 54, object)
    on = dict(Upper=i[0].tolist(), Edge=i[3].tolist(), Lower=i[-1].tolist(), Mid=i[5].tolist(), Front=i[:, 0].tolist(), Rear=i[:, -1].tolist())
    P0 = P.copy()
    P0[on["Edge"], 1] += deep
    P0[on["Mid"], 1] += wave * np.sin(np.arange(19) * 1.3)
    W = {v: np.diag([1 / 0.4**2, 1 / 12.0**2, 1 / 0.4**2]) for seq in on.values() for v in seq}
    return P, P0, q, owner, on, W


def test_law():
    """A shaky polyline becomes one straight run. A rounded corner stays a corner between two calm runs."""
    rng = np.random.default_rng(4)
    x = np.linspace(0, 900, 60)
    shaky = np.c_[x, 800 + rng.normal(0, 0.6, 60), 900 + 0.02 * x + rng.normal(0, 0.6, 60)]
    calm = law.even(law.law(shaky, 2.5)[0], 200)
    line = np.c_[calm[:, 0], np.full(200, 800.0), 900 + 0.02 * calm[:, 0]]
    assert np.linalg.norm(calm - line, axis=1).max() < 1.6
    assert law.turns(law.law(shaky, 2.5)[0]) <= 1
    a = np.linspace(0, np.pi / 2, 12)
    corner = np.vstack([np.c_[np.linspace(0, 400, 40), np.full(40, 800.0), np.full(40, 600.0)], np.c_[400 + 30 * np.sin(a), np.full(12, 800.0), 630 - 30 * np.cos(a)], np.c_[np.full(30, 430.0), np.full(30, 800.0), np.linspace(632, 900, 30)]])
    kept = law.even(law.law(corner + rng.normal(0, 0.3, corner.shape), 1.2)[0], 300)
    assert np.linalg.norm(kept - [430, 800, 600], axis=1).min() > 8, "the corner is not drawn out to a point"
    assert np.linalg.norm(law.even(corner, 600)[:, None] - kept[None], axis=2).min(1).max() < 5


def test_stroke():
    """One edge drawn in two photos without matching points is one line in space."""
    rng = np.random.default_rng(5)
    truth = np.c_[np.linspace(-600, 500, 80), 850 - (np.linspace(-1, 1, 80) ** 2) * 25, np.linspace(700, 820, 80)]
    cams = [camera((-3.5, 5.0, 1.4), (0, 0.8, 0.7)), camera((2.0, 4.0, 4.2), (0, 0.8, 0.7))]
    views = [stroke.View(c, 1) for c in cams]
    typed = [v.px(truth)[np.linspace(4, 76, k).astype(int)] + rng.normal(0, 0.15, (k, 2)) for v, k in zip(views, (7, 9))]
    P, left, unsure = stroke.solve(list(zip(views, typed)))
    near = np.linalg.norm(P[:, None] - law.even(truth, 800)[None], axis=2).min(1)
    assert np.median(near) < 6 and max(r["median_px"] for r in left) < 0.6, (np.median(near), left)


def test_joints():
    """Where three lines meet, all three are tied to the point. A shift along a line is calm and never jumps."""
    lines = dict(A=np.array([[0, 800, 0], [50, 800, 0], [100, 800, 0.0]]), B=np.array([[100, 800, 0], [100, 800, 80.0]]), C=np.array([[100, 800, 0], [170, 800, -60.0]]))
    net = dict(points=np.array([[0, 800, 0], [100, 800, 0], [100, 800, 80], [170, 800, -60.0]]), on_line={(0, 1): {"A"}, (1, 2): {"B"}, (1, 3): {"C"}})
    pairs, _ = live.bind(net, lines)
    assert {n for v, n, _ in pairs if v == 1} == {"A", "B", "C"}
    rng = np.random.default_rng(6)
    s = np.linspace(0, 1000, 201)
    want = np.zeros((201, 3))
    want[:, 1] = np.where(s > 500, 6.0, 0.0) + rng.normal(0, 0.5, 201)
    got = direct.even_shift(s, want, np.ones(201), wide=40)
    assert np.abs(np.diff(got[:, 1])).max() < 1.2 < np.abs(np.diff(want[:, 1])).max() and abs(got[-1, 1] - 6) < 0.6


def test_sheets():
    """Two sheets that cross in a drawn edge. The edge is drawn right in the photos and 10 mm wrong in depth: only the depth gives way."""
    P, P0, q, owner, on, W = corner_body(deep=10.0)
    m = sheets.Sheets(P0, q, owner, on, W, {"Edge": dict(radius_mm=8)}, set(), (), dict(sheets={"Top": ["Top"], "Side": ["Side"]}, step_mm=[700, 350], stiff=0.05)).fit()
    assert len(m.made) == 2
    went = np.array([m.d[v] for v in on["Edge"]])
    assert np.abs(went[:, [0, 2]]).max() < 0.6, "what the photos show stays"
    assert m.strain()["Edge"]["across_mm"] < 0.6
    C = {n: P0[seq].copy() for n, seq in on.items()}
    pairs = [(v, n, float(edit.measure(C[n])[k] / edit.measure(C[n])[-1])) for n, seq in on.items() for k, v in enumerate(seq)]
    Q, _ = direct.set_on_sheets(P0, q, m, pairs, np.ones(len(P0)), C, set(), set())
    for g, f in m.made.items():
        ids = [v for v, gs in m.of.items() if g in gs]
        assert np.abs(f.off(Q[ids])).max() < 1.0, "every point lies on its sheet"
    assert bend(law.even(C["Edge"], 60)) < 0.6, "the edge comes out calm"


def test_finer():
    """More numbers for a sheet that the lines contradict only teach it to wave. They are taken back."""
    _, P1, q, owner, on, W = corner_body(wave=9.0)
    for v in on["Mid"]:
        W[v] = np.diag([1 / 0.4**2, 1 / 1.2**2, 1 / 0.4**2])
    m = sheets.Sheets(P1, q, owner, on, W, {"Edge": dict(radius_mm=8)}, set(), (), dict(sheets={"Top": ["Top"], "Side": ["Side"]}, step_mm=[900, 500], stiff=2.0)).fit()
    n0 = {g: f.n0 for g, f in m.made.items()}
    rounds = 0
    while m.finer() and rounds < 6:
        m.fit()
        rounds += 1
    assert rounds < 6 and sum(f.n0 for f in m.made.values()) < 1.8 * sum(n0.values()), (rounds, n0, {g: f.n0 for g, f in m.made.items()})


def test_ledger():
    """An edge that nobody drew is found because two photos see it in the same place of the car. A reflection wanders and is not."""
    u, z = np.meshgrid(np.linspace(-1000, 1000, 41), np.linspace(300, 1300, 21))
    X = np.c_[u.ravel(), np.full(u.size, 850.0), z.ravel()]
    i = np.arange(u.size).reshape(u.shape)
    q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    owner = np.array(["Door"] * len(q), object)
    real, known = np.c_[np.linspace(-500, 500, 50), np.full(50, 850.0), np.linspace(700, 760, 50)], np.c_[np.linspace(-700, 700, 50), np.full(50, 850.0), np.full(50, 1050.0)]
    eyes = []
    for k, at in enumerate(((-2.6, 5.0, 1.3), (0.2, 5.6, 1.6), (2.8, 5.0, 1.2))):
        cam = camera(at, (0, 0.85, 0.8))
        v = stroke.View(cam, 1)
        im = np.full((800, 1200, 3), 150, np.uint8)
        ghost = np.c_[np.linspace(-300, 300, 50) + 260 * (k - 1), np.full(50, 850.0), np.linspace(450, 480, 50) + 45 * (k - 1)]
        for L in (real, known, ghost):
            cv.polylines(im, [np.round(v.px(L) * 8).astype(np.int32)], False, (40, 40, 40), 3, cv.LINE_AA, 3)
        e = critique.Eye(f"P{k}", cam, im, X, q, owner)
        e.mid = X[e.tri].mean(1)
        e.small = cv.resize(im, e.shape[::-1], interpolation=cv.INTER_AREA)
        eyes.append(e)
    kept, wandered = ledger.book(eyes, dict(Known=known), {"Door"})
    assert len(kept) == 1 and len(kept[0]["seen_in"]) == 3 and wandered >= 2, (len(kept), wandered)
    assert np.abs(kept[0]["points_mm"][:, 2] - (730 + kept[0]["points_mm"][:, 0] * 0.06)).max() < 12
    assert not ledger.book(eyes, dict(Known=known, Real=real), {"Door"})[0], "once it is drawn the ledger is closed"


def test_verdict():
    """A round is kept when it helps, and only then."""
    old = dict(outline_mm=12.0, sheets=22.0, lines_mm=5.0, wander_mm=1.5, missing_m=2.0, parts=None)
    assert critique.verdict(dict(old, outline_mm=10.0), old, critique.PASS)["say"] == "keep"
    assert critique.verdict(dict(old, sheets=23.0), old, critique.PASS)["say"] == "undo"
    assert critique.verdict(dict(old, outline_mm=8.0, wander_mm=1.8), old, critique.PASS)["worse"] == ["wander_mm"]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
    print("Rules passed")
