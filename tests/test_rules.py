"""Lines are rules, sheets hold on to them, every photo is looked at again. Nothing here needs Blender or a real car."""

from pathlib import Path
import sys
import numpy as np
import cv2 as cv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import bite, critique, direct, edit, fairing, form, joints, law, ledger, live, sheets, stroke
import shell_net as net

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


def test_swings():
    """A line that sways is seen from any side. A bow has no change, a drawn S has one, and a shaky hand has many."""
    x = np.linspace(-700, 700, 200)
    bow = np.c_[x, 850 - x * x / 9000, 900 + x * x / 12000]
    ess = np.c_[x, np.full(200, 850.0), 900 + 40 * np.tanh(x / 150)]
    shaky = bow + np.c_[x * 0, x * 0, 3.0 * np.sin(x / 60)]
    most = lambda X: max([sum(r["view"] == v for r in law.swings(X)) for v in ("side", "top", "front")])
    assert most(bow) == 0 and most(ess) == 1 and most(shaky) > 4
    assert set(live.sways({"Bow": bow, "Ess": ess, "Shaky": shaky, "F_help": shaky}, {})) == {"Shaky"}
    step = np.c_[np.full(120, 200.0), 860 + 22 * np.clip(1 - np.abs(np.linspace(400, 1000, 120) - 700) / 60, 0, 1), np.linspace(400, 1000, 120)]
    level = lambda z: np.c_[x, np.full(200, 870.0), np.full(200, z)]
    assert "Gap" in live.sways({"Gap": step}, {}) and "Gap" not in live.sways({"Gap": step, "A": level(640.0), "B": level(700.0), "C": level(760.0)}, {"A": 9, "B": 9, "C": 9}), "a gap shows the section where creases cross it"


def side_views():
    """Four photos of the right side: from in front, from behind, square on and from in front higher up"""
    return [stroke.View(camera(a, (0, 0.8, 0.8), 2600.0, (2000, 1200)), 1) for a in ((-7.5, 6.0, 0.9), (8.0, 5.5, 0.8), (0.2, 10.5, 0.9), (-8.5, 3.0, 1.4))]


def test_bow_from_shaky_clicks():
    """Shaky clicks do not make a shaky line: bends 0 gives a bow that turns one way only, close to the truth."""
    rng = np.random.default_rng(11)
    u = np.linspace(-1, 1, 120)
    truth = np.c_[850 * u, 870 - 40 * u**2, 520 + 40 * u + 60 * np.clip(u - 0.3, 0, 1) ** 2]
    drawn = [(v, v.px(truth[::8]) + rng.normal(0, 0.5, (15, 2))) for v in side_views()[:3]]
    off, X, numbers = stroke.as_rule(truth + [0, 25, 0], drawn, bends=0)
    assert not law.swings(X) and numbers <= 6
    gap = np.linalg.norm(law.even(truth, 500)[:, None] - X[None], axis=2).min(0)
    assert np.median(gap) < 4 and gap.max() < 12, (np.median(gap), gap.max())


def test_section():
    """A door gap in three photos gives the section of the side: hollow above, ridge below. A level line that only one photo shows well takes its depth from it."""
    rng = np.random.default_rng(12)
    z = np.linspace(380, 1080, 141)
    y = np.interp(z, [380, 470, 600, 900, 1080], [872, 890, 868, 862, 780])
    gap = np.c_[250 + 12 * ((z - 700) / 350) ** 2, y, z]
    views = side_views()
    drawn = [(v, v.px(gap[::6]) + rng.normal(0, 0.25, (24, 2))) for v in views]
    X, px = stroke.as_section(gap + [10, 20, 0], drawn, [470, 600, 900])
    found = np.interp(z, X[:, 2], X[:, 1])
    assert np.abs(found - y).max() < 4 and np.interp(470, X[:, 2], X[:, 1]) - np.interp(600, X[:, 2], X[:, 1]) > 17
    u = np.linspace(-700, 700, 80)
    level = np.c_[u, 890 - ((u - 250) / 700) ** 2 * 10, 470 + u * 0.02 - 5]
    clicks = [(v, v.px(level[::8]) + rng.normal(0, 0.4, (10, 2))) for v in views[1:3]]
    tied = stroke.as_rule(level + [0, 30, 0], clicks, bends=0, meets=[X])[1]
    assert np.linalg.norm(law.even(tied, 600)[:, None] - law.even(X, 600)[None], axis=2).min() < 1.5
    assert abs(np.interp(250, tied[:, 0], tied[:, 1]) - 890) < 3.5


def test_follow():
    """A line that was only divided anew has not moved and pulls nothing along. One that moved takes its points and the ends on it with it, and no end gets a hook."""
    x = np.linspace(-500, 500, 101)[:, None]
    belt = np.hstack([x, x * 0 + 800, x * 0 + 1000])
    z = np.linspace(1000, 1400, 41)[:, None]
    post = np.hstack([z * 0 + 100, 800 - (z - 1000) * 0.3, z])
    anew = np.hstack([500 * np.sign(x) * np.abs(x / 500) ** 1.3, belt[:, 1:]])
    for new, drop in ((anew, 0.0), (belt - [0, 0, 15], 15.0)):
        C = {"Belt": new.copy(), "Post": post.copy()}
        nodes = live.follow({"p": [100.0, 800.0, 1000.0]}, {"Belt": belt, "Post": post}, C, {"Belt"})
        assert np.linalg.norm(np.array(nodes["p"]) - [100, 800, 1000 - drop]) < 0.1
        assert abs(C["Post"][0, 2] - 1000 + drop) < 0.1 and np.linalg.norm(C["Post"][-1] - post[-1]) < 0.1
        assert np.abs(C["Belt"] - new).max() < 0.1
    C = {"Belt": belt - [0, 0, 15], "Post": post.copy()}
    live.carry(C, {"Belt": belt, "Post": post}, {"Belt"})
    assert np.linalg.norm(C["Post"][0] - [100, 804.5, 985]) < 6 and not law.swings(C["Post"]), "carried on in its own direction"


def test_banded():
    """The second line of a moulding keeps its width, whatever was drawn, and its ends stay where another part takes over."""
    x = np.linspace(-800, 800, 161)
    low = np.c_[x, 800 - x * x / 20000, 1000 + x * x / 9000]
    up = low + np.c_[x * 0, x * 0, 15 + 5 * np.sin(x / 90)]
    C = {"Low": low, "Up": up.copy()}
    live.banded(C, {"Up": {"beside": "Low", "mm": 16}})
    wide = np.linalg.norm(C["Up"][10:-10, None] - law.even(low, 1600)[None], axis=2).min(1)
    assert abs(wide - 16).max() < 0.4
    C["Up"] = up.copy()
    live.banded(C, {"Up": {"beside": "Low", "mm": 16, "fade_mm": 150}})
    assert np.abs(C["Up"][[0, -1]] - up[[0, -1]]).max() < 0.2


def test_blueprint():
    """A drawing without perspective is a camera, gives a line back to a part of a pixel and says how it lies on the car"""
    import cv2
    import blueprint

    line = np.stack([np.linspace(-600, 600, 80), np.full(80, 800.0), 700 + 60 * np.linspace(-1, 1, 80) ** 2], 1)
    cam = blueprint.camera((800, 500), "right", 2.0, (0, 0, 700), (400, 250))
    v = stroke.View(cam, 1)
    uv = v.px(line)
    assert np.abs(uv[:, 0] - (400 - line[:, 0] / 2)).max() < 0.1 and np.abs(uv[:, 1] - (250 - (line[:, 2] - 700) / 2)).max() < 0.1
    for view in blueprint.LOOK:  # real cameras, none of them a mirror
        assert abs(np.linalg.det(np.array(blueprint.camera((10, 10), view, 1.0)["matrix_world"])[:3, :3]) - 1) < 1e-9
    g = np.full((500, 800), 170, np.uint8)
    cv2.polylines(g, [np.round(uv * 16).astype(int).reshape(-1, 1, 2)], False, 60, 1, cv2.LINE_AA, 4)
    q, ok = blueprint.snap(g, uv + [0, 4], 8, "gap")
    off = np.abs(np.interp(q[:, 0][::-1], uv[:, 0][::-1], uv[:, 1][::-1])[::-1] - q[:, 1])
    assert ok.mean() > 0.9 and np.median(off[ok]) < 0.4, (ok.mean(), np.median(off))
    p, _ = blueprint.lay_on(g, [np.stack([-line[:, 0], -line[:, 2]], 1)], (2.03, 404, 598))
    assert abs(p[0] - 2.0) < 0.02 and abs(p[1] - 400) < 1.5 and abs(p[2] - 600) < 5, p


def test_lamp():
    """The lamp of a shaded drawing is found from the way the surface faces"""
    import sheen

    rng = np.random.default_rng(2)
    n = np.c_[rng.uniform(-0.5, 0.5, (3000, 2)), np.ones(3000)]
    n /= np.linalg.norm(n, axis=1)[:, None]
    R = np.diag([1.0, -1.0, -1.0])
    g = sheen.shaded(n, R, (0.0, 0.09, 4.5)) @ [85, 74, 21, 0, 0] + rng.normal(0, 1, 3000)
    t = sheen.lamp_of(g, n, R)
    assert abs(t[0]) < 0.01 and abs(t[1] - 0.09) < 0.01, t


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
    m = sheets.Sheets(P0, q, owner, on, W, {"Edge": dict(radius_mm=8)}, set(), (), dict(sheets={"Top": ["Top"], "Side": ["Side"]}, step_mm=[700, 350])).fit()
    while m.finer():  # as live does it: very calm first, then as free as the lines ask for
        m.fit()
    assert len(m.made) == 2
    went = np.array([m.d[v] for v in on["Edge"]])
    assert np.abs(went[:, [0, 2]]).max() < 0.6, "what the photos show stays"
    assert m.strain()["Edge"]["across_mm"] < 0.6
    C = {n: P0[seq].copy() for n, seq in on.items()}
    pairs = [(v, n, float(edit.measure(C[n])[k] / edit.measure(C[n])[-1])) for n, seq in on.items() for k, v in enumerate(seq)]
    Q, _ = direct.set_on_sheets(P0, q, m, pairs, np.ones(len(P0)), C, set(), set())
    for g, f in m.made.items():
        ids = [v for v, gs in m.of.items() if g in gs]
        off, true = np.abs(f.off(Q[ids])), np.linalg.norm(Q[ids] - P[ids], axis=1)
        assert np.sort(off)[-3] < 1.0 and min(off.max(), true[off.argmax()]) < 1.0, "every point lies on its sheet, and where a free end of the sheet runs off, the point stands true"
    assert bend(law.even(C["Edge"], 60)) < 0.6, "the edge comes out calm"


def test_outline_that_photos_share():
    """The lines are right and the sheet between them is 14 mm too flat. One reading so far off is doubted, readings that several photos share are followed"""
    P, _, q, owner, on, W = corner_body()
    for v in on["Mid"] + on["Lower"] + on["Edge"]:
        W[v] = np.diag([1 / 0.4**2, 1 / 1.2**2, 1 / 0.4**2])
    c, side = P[q].mean(1), np.array([str(o) == "Side" for o in owner])
    at = c[side & (np.abs(c[:, 0]) < 400) & (np.abs(c[:, 2] - np.median(c[side, 2])) < 120)][:40]
    went = {}
    for agreed in (False, True):
        rim = [dict(at=p.tolist(), out=[0.0, 1.0, 0.0], mm=14.0, sure=1.0, panel="Side", photo="P1", round=True, agreed=agreed) for p in at]
        m = sheets.Sheets(P, q, owner, on, W, {"Edge": dict(radius_mm=8)}, set(), (), dict(sheets={"Top": ["Top"], "Side": ["Side"]}, step_mm=[700, 350], rim=rim)).fit()
        while m.finer():
            m.fit()
        f = m.made["Side"]
        went[agreed] = 14 - float(np.median(np.abs(f.off(at + [0, 14.0, 0]))))
    assert went[True] > 8 and went[True] > went[False] + 2, went


def test_finer():
    """A sheet that the lines contradict only learns to wave when it is let loose. It is made calm again."""
    _, P1, q, owner, on, W = corner_body(wave=9.0)
    for v in on["Mid"]:
        W[v] = np.diag([1 / 0.4**2, 1 / 1.2**2, 1 / 0.4**2])
    m = sheets.Sheets(P1, q, owner, on, W, {"Edge": dict(radius_mm=8)}, set(), (), dict(sheets={"Top": ["Top"], "Side": ["Side"]}, step_mm=[900, 500])).fit()
    rounds = 0
    while m.finer() and rounds < 12:
        m.fit()
        rounds += 1
    x = np.linspace(-850, 850, 200)
    f = m.made["Side"]
    across = f.height(np.c_[f.chart(np.c_[x, np.full(200, 860.0), np.full(200, 700.0)])[0]])
    calm = np.polyval(np.polyfit(x, across, 4), x)
    assert rounds < 12 and np.abs(across - calm).max() < 2.0, (rounds, np.abs(across - calm).max(), m.soft)


def test_one_metal():
    """Which panels are one sheet is seen from whether one calm sheet explains them, not from whether they touch"""
    P, _, q, owner, on, W = corner_body()
    told = {}
    r = sheets.groups(q, np.array(owner), on, {}, P, say=told)  # nobody named the crease
    assert r["Top"] != r["Side"] and told["turns"] and told["turns"][0]["line"] == "Edge" and told["turns"][0]["deg"] > 30, told
    flat = P.copy()
    flat[:, 2] = 1000 - (850 - flat[:, 1]) * 0.2  # the same net on one calm surface
    r = sheets.groups(q, np.array(owner), on, {}, flat, say=told)
    assert len(set(r.values())) == 1, told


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


def test_middle():
    """A sheet that is mirrored at the middle of the car has no step where the mirror stops being asked."""
    y, z = np.meshgrid(np.linspace(-700, 700, 57), np.linspace(700, 1100, 17))
    P = np.c_[1900 - 0.0002 * y.ravel() ** 2, y.ravel(), z.ravel()]
    rng = np.random.default_rng(2)
    for chart in (form.Flat(P=P), form.Belt(np.array([[-2000, 0, 0], [2000, 0, 0], [0, 900, 0.0]]))):
        uv, _ = chart(P)
        f = form.Form(chart, uv, [], (300.0, 200.0))
        f.c = rng.normal(0, 20, f.n0)
        k = f.even
        for end in f.ends:
            u = np.linspace(-690, 690, 6901) if chart.__class__ is form.Flat else end + np.linspace(-600, 600, 6001)
            q = np.zeros((len(u), 2))
            q[:, k], q[:, 1 - k] = u, uv[:, 1 - k].mean()
            q = f.fold(q)
            q = q[(q[:, k] > f.t[k][3]) & (q[:, k] < f.t[k][-4])]
            if len(q) < 1000:
                continue  # the sheet does not reach this end of the car
            h = f.rows(q) @ f.c
            assert np.abs(np.diff(h, 2)).max() < 0.02, "the metal has a step or a kink"


def test_corners_first():
    """Level edges seen from eye height say nothing about their depth. The corners they end in do, and one pressed face stays one."""
    A, B, C, D = (np.array(p, float) for p in ((1800, 700, 700), (1950, 450, 700), (1800, 700, 450), (1950, 450, 450)))
    cams = dict(P1=camera((5.5, 3.2, 1.0), (1.8, 0.4, 0.6), 2400.0), P2=camera((4.2, 5.0, 1.1), (1.8, 0.4, 0.6), 2400.0), P3=camera((6.5, 0.6, 1.1), (1.8, 0.4, 0.6), 2400.0))
    rng = np.random.default_rng(8)
    px = lambda v, p: (stroke.View(cams[v], 1).px(np.atleast_2d(p)) + rng.normal(0, 0.3, (len(np.atleast_2d(p)), 2))).tolist()
    run = lambda a, b: np.linspace(a, b, 7)[1:-1]
    points = {n: {v + " right": px(v, p)[0] for v in cams} for n, p in dict(A=A, B=B, C=C, D=D).items()}
    ends = dict(Top=("A", "B", A, B), Low=("C", "D", C, D), Front=("A", "C", A, C), Rear=("B", "D", B, D))
    spec = dict(points=points, lines={n: {"from": a, "to": b, "numbers": 1, "photos": {v + " right": px(v, run(p, q)) for v in cams}} for n, (a, b, p, q) in ends.items()}, faces=dict(Face=dict(lines=list(ends), off_mm=1.5)))
    lattice = joints.Net(spec, cams)
    x = lattice.solve()
    for n, p in dict(A=A, B=B, C=C, D=D).items():
        assert np.linalg.norm(x[3 * lattice.at[n] : 3 * lattice.at[n] + 3] - p) < 6, n
    for n, (_, _, p, q) in ends.items():
        X = lattice.curve(x, lattice.lines[n])
        t = (X - p) @ (q - p) / ((q - p) @ (q - p))
        assert (np.diff(t) > 0).all(), "a line never turns back into a hook at its end"
        assert np.linalg.norm(X - (p + t[:, None] * (q - p)), axis=1).max() < 5


def test_turned():
    """A line gets the turn it was asked for, the line itself does not move, and a hand's breadth further on the sheet is itself again."""
    P, _, q, owner, on, W = corner_body()
    folds = {"Edge": dict(radius_mm=8), "Mid": dict(radius_mm=6, turn_deg=16)}
    m = sheets.Sheets(P, q, owner, on, W, folds, set(), (), dict(sheets={"Top": ["Top"], "Side": ["Side"]}, step_mm=[900, 500])).fit()
    C = {n: P[seq].copy() for n, seq in on.items()}
    pairs = [(v, n, float(edit.measure(C[n])[k] / edit.measure(C[n])[-1])) for n, seq in on.items() for k, v in enumerate(seq)]
    side = np.ones(len(P))
    Q, _ = direct.set_on_sheets(P, q, m, pairs, side, C, set(), set())
    t = direct.Turned(Q, q, pairs, side, folds, m, set())
    assert t.report["Mid"]["asked_deg"] == [16.0] and np.allclose(t.corners(Q)[on["Mid"]], Q[on["Mid"]])
    line = Q[on["Mid"]]
    face = np.arange(len(q))
    sag = lambda d: float(np.median(t.depth(line[5:14] + [0, 0, d], np.full(9, face[len(q) - 25]))))
    assert abs(np.degrees(sag(6.0) / 6.0) * 2 - (16 - t.report["Mid"]["sheets_deg"])) < 3, "both sides fall away by half of it each"
    assert t.depth(line[5:14] + [0, 0, 160.0], np.full(9, face[len(q) - 25])).max() < 0.01


def test_step():
    """A pressed step that runs into a shut line keeps its two edges to the end. Nothing is left open, nothing but squares."""
    n = 12
    x, z = np.meshgrid(np.linspace(0, 1100, n), np.linspace(0, 600, 7))
    P = np.c_[x.ravel(), 800 - z.ravel() ** 2 / 9000, z.ravel()]
    i = np.arange(7 * n).reshape(7, n)
    q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    owner = np.repeat(np.array(["Low", "Low", "Low", "High", "High", "High"], object), n - 1)
    seq = i[3, 4:]  # starts on a shut line in the middle of the sheet, ends at the border
    gap = i[:, 4]
    on = {tuple(sorted(map(int, e))): {"Ridge"} for e in zip(seq[:-1], seq[1:])} | {tuple(sorted(map(int, e))): {"Gap"} for e in zip(gap[:-1], gap[1:])}
    owner[[k for k, f in enumerate(q) if P[f, 0].mean() < P[gap[0], 0]]] = "Before"
    none = np.zeros((0, 2), int)
    m = dict(points=P.copy(), control=P.copy(), target=P.copy(), quads=q.copy(), owner=owner, on_line=dict(on), rim=live.rims(q), shut={e for e, f in on.items() if "Gap" in f}, sharp=none, strength=np.zeros(0), steps=np.zeros(0), roll=(none, np.zeros(0), np.zeros(0), []), cut=set())
    live.press(m, {"Ridge": dict(radius_mm=5, step_mm=6, step_side="High", step_wide_mm=24, fade_mm=[200, 200])}, dict(Ridge=P[seq]))
    count = {}
    for f in m["quads"].tolist():
        assert len(set(f)) == 4
        for k in range(4):
            e = tuple(sorted((f[k - 1], f[k])))
            count[e] = count.get(e, 0) + 1
    assert max(count.values()) == 2
    rim = {tuple(sorted(map(int, e))) for e in m["rim"]}
    assert {e for e, k in count.items() if k == 1} <= rim, "every open edge is known as a border"
    down = m["points"][n * 7 :]
    assert len(down) == len(seq) and 5.5 < np.linalg.norm(down[4] - P[seq[4]] - [0, 0, 24], axis=0) < 12


def test_bite():
    """What a line lacks in degrees is found from several photos, and a photo in which nothing would change has no say."""
    rng = np.random.default_rng(3)
    K = np.r_[rng.normal(2.0, 0.4, 40), rng.normal(-1.5, 0.3, 40), rng.normal(0, 0.05, 40)]
    D = 9.0 * K + rng.normal(0, 1.5, 120)
    D[::11] += 40  # sun flecks
    more, unsure = bite.settle(K, D, np.full(120, 3.0))
    assert abs(more - 9) < 1.2 and unsure < 2
    off = np.arange(-46.0, 47, 3)
    h, left = bite.jump(np.stack([30 + 0.2 * off + 12 * np.tanh(off / 4) / 2, 30 + 0.2 * off]), off, 4.0)
    assert abs(h[0] - 12) < 0.3 and abs(h[1]) < 0.1 and left.max() < 0.2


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


def test_a_perfect_line_does_not_wander():
    """Whatever its length. Measured to points of the rule instead of the rule, 1.8 m of straight line were 1.1 mm off"""
    t = np.linspace(0, 1, 200)
    for long in (600, 1800, 3000, 4300):
        straight, bow = np.c_[t * long, 0 * t, 0 * t], np.c_[t * long, 0 * t, 160 * t * (1 - t)]
        assert law.wobble(straight, 0.3)[0] < 0.01 and law.wobble(bow, 0.3)[0] < 0.3, long
        assert law.law(straight, 0.3)[1]["runs"] == [1], "a straight line is one straight run"
    shaky = bow + np.c_[0 * t, 0 * t, 3 * np.sin(t * 25)]
    assert law.wobble(shaky, 0.3)[0] > 1, "a wavy one is still found"


def test_zones_of_unknown_names():
    """A roof called Top is a roof, not a side"""
    P, _, q, owner, _, _ = corner_body()
    owner = np.where(owner == "Side", "Flank", owner)
    table = critique.named(critique.ZONES, P, net.normals(P, q), q, owner)
    assert critique.zone_of("Top", table) == "roof" and critique.zone_of("Flank", table) == "side" and critique.zone_of("Hood1", table) == "bonnet"
    assert critique.mean([dict(a=None, mm=3)], lambda r: r["a"], "mm") is None
