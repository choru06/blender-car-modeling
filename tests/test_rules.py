"""Lines are rules, sheets hold on to them, every photo is looked at again. Nothing here needs Blender or a real car."""

from pathlib import Path
import sys
import tempfile
import numpy as np
import cv2 as cv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import bite, converge, critique, direct, edit, fairing, form, joints, law, ledger, live, pull, rules, sheets, stroke
import shell_net as net

bend = lambda X: float(np.abs(np.diff(X, 3, axis=0)).max())


def test_the_same_plan_gives_the_same_car():
    """Sets are shuffled anew in every process, and sums change their last digits with it. Every tool runs with one seed, whoever starts it, and what it says comes through"""
    import os
    import subprocess

    tool = Path(live.__file__).with_name("car.py")
    bare = {k: v for k, v in os.environ.items() if k != "PYTHONHASHSEED"}
    probe = "import os, sys; sys.path.insert(0, sys.argv[1]); import car; car.__file__ = sys.argv[2]; sys.argv = ['car.py']; print(car.steady())"
    with tempfile.TemporaryDirectory() as t:
        said = Path(t) / "said.py"
        said.write_text("import os, sys\nprint(os.environ['PYTHONHASHSEED'], [x for x in {'Hood', 'Roof', 'Door', 'Gate', 'Lamp', 'Sill'}])\nsys.exit(7)\n", encoding="utf8")
        runs = [subprocess.run([sys.executable, "-B", "-c", probe, str(tool.parent), str(said)], env=bare, capture_output=True, text=True).stdout.splitlines() for _ in range(3)]
    assert runs[0] == runs[1] == runs[2] and runs[0][0].startswith("0 [") and runs[0][1] == "7", runs
    wrong = [subprocess.run([sys.executable, "-B", str(tool), "no-such-tool"], env=e, capture_output=True, text=True).returncode for e in (bare, {**bare, "PYTHONHASHSEED": "0"})]
    assert wrong[0] == wrong[1] != 0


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


def test_a_crease_keeps_its_turn_over_a_gap():
    """The panel behind a door gap was pressed to carry the crease on. Asked for 39 degrees on one side and 9 on the other, one of the two was measured beside its crease"""
    x = np.linspace(0, 600, 60)[:, None]
    door, quarter = np.hstack([x, 0 * x + 830, 0 * x + 1100]), np.hstack([x[::-1] + 604, 0 * x + 830, 0 * x + 1101])  # the second was drawn from the back to the front
    down = np.hstack([0 * x + 602, 0 * x + 830, 1100 - x])
    C = {"Door": door, "Quarter": quarter, "Down": down}
    told = law.turn_breaks(C, {"Door": {"turn_deg": [20, 39]}, "Quarter": {"turn_deg": [30, 9]}, "Down": {"turn_deg": -40}})
    assert [(r["lines"], r["deg"]) for r in told] == [(["Door", "Quarter"], [39.0, 9.0])]
    assert not law.turn_breaks(C, {"Door": {"turn_deg": [20, 39]}, "Quarter": {"turn_deg": [30, 36]}, "Down": 5})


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


def test_a_roof_is_one_bowl():
    """Two photos took a rail for the roof and say it stands 12 mm higher a hand's breadth beside the middle, 4 mm lower in the middle itself. A sheet follows both and gets two humps. A roof does not"""
    x, y = np.linspace(-600, 600, 25), np.linspace(-500, 500, 21)
    X, Y = np.meshgrid(x, y)
    P = np.stack([X.ravel(), Y.ravel(), (1600 - Y**2 / 6000 - X**2 / 20000).ravel()], 1)
    i = np.arange(len(P)).reshape(X.shape)
    q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    on = {"Edge": i[-1].tolist(), "Edge~": i[0].tolist(), "Front": i[10:, 0].tolist(), "Rear": i[10:, -1].tolist()}
    W = {v: np.eye(3) / 0.5**2 for seq in on.values() for v in seq}
    middle = set(i[10].tolist())
    rim = [dict(at=P[i[a, b]].tolist(), out=[0.0, 0.0, 1.0], mm=mm, sure=0.25, panel="RoofC", photo="P1", round=True, agreed=True) for a, mm in ((10, -4.0), (15, 12.0)) for b in range(8, 17)]
    sag = {}
    owner = ["RoofC" if c < 420 else "RoofF" for c in np.abs(P[q].mean(1)[:, 1])]  # the sheet runs on into a panel nobody asked about
    for crown in ([], ["RoofC"], ["RoofC", "RoofF"]):
        m = sheets.Sheets(P, q, owner, on, W, {}, middle, (), dict(rim=rim, crown=crown, sheets={"Roof": ["Roof*"]})).fit()
        while m.finer():
            m.fit()
        f = next(iter(m.made.values()))
        t = np.c_[np.zeros(41), np.linspace(0, 400, 41), np.full(41, 1600.0)]
        z = t[:, 2] - f.off(t) * (1 if f.chart.R[2][2] > 0 else -1)
        sag[len(crown)] = float(z.max() - z[0]) if abs(z.max() - z[0]) < 100 else 99.0
    assert sag[0] > 3 and sag[1] < 0.5 and sag[2] < 0.5, sag


def test_whole_sheets_take_the_turn():
    """A line is given 14 degrees more and 30 less than its sheets have by themselves. They turn as asked as a whole, the drawn lines stay, and no trench is left beside the edge"""
    P, _, q, owner, on, W = corner_body()
    for v in on["Edge"]:
        W[v] = np.eye(3) / 0.4**2
    how = lambda t: {"Edge": dict(radius_mm=8, **({} if t is None else {"turn_deg": t}))}
    build = lambda t: sheets.Sheets(P, q, owner, on, W, how(t), set(), (), dict(sheets={"Top": ["Top"], "Side": ["Side"]}, step_mm=[700, 350])).fit()
    plain = build(0)
    asked, plain.bend = plain.bend, {}
    assert len(asked) > 10
    plain.fit()
    plain.bend = asked
    own = float(np.median(list(plain.turns().values())))
    for more in (14.0, -14.0):
        m = build(own + more)
        assert abs(np.median(list(m.turns().values())) - own - more) < 2.5, "the turn that was asked for"
        assert max(np.abs(m.made[g].off(np.array([P[v] for v in on["Edge"]]))).max() for g in m.made) < 3.0, "and the edge where it was"


def test_a_turn_with_the_wrong_sign():
    """An edge that stands out by 60 degrees and more is asked for as a hollow. That is a slip of the pen, not a wish. A flat line may still be asked for either way"""
    P, _, q, owner, on, W = corner_body()
    q = np.asarray(q)[:, ::-1]  # seen from outside
    spec = dict(sheets={"Top": ["Top"], "Side": ["Side"]}, step_mm=[700, 350])
    folds = {"Edge": dict(radius_mm=8, turn_deg=[-30, -34, -30])}
    m = sheets.Sheets(P, q, owner, on, W, folds, set(), (), spec)
    asked, m.bend = m.bend, {}
    m.fit()
    m.bend = asked
    assert m.right_way(folds)["Edge"] > 40 and folds["Edge"]["turn_deg"] == [30, 34, 30]
    assert min(x[5] for x in m.bend.values()) > 25
    folds = {"Edge": dict(radius_mm=8, turn_deg=30)}
    m = sheets.Sheets(P, q, owner, on, W, folds, set(), (), spec)
    m.fit()
    assert m.right_way(folds) == {} and folds["Edge"]["turn_deg"] == 30
    assert m.unlike == {}, "asked like that the sheets took it"
    m.bend = {}
    m.fit()
    m.bend = m.asked({"Edge": on["Edge"]}, folds, np.cross(P[q[:, 2]] - P[q[:, 0]], P[q[:, 3]] - P[q[:, 1]]) / np.linalg.norm(np.cross(P[q[:, 2]] - P[q[:, 0]], P[q[:, 3]] - P[q[:, 1]]), axis=1)[:, None])
    assert m.right_way(folds) == {} and m.unlike["Edge"][0] == 30 and m.unlike["Edge"][1] > 48, "but the lines say something else"


def test_slow_light():
    """The sky is lighter at one end of a car than at the other. Every sheet may drift by itself, slowly, and never in a pattern as fine as a dent"""
    u, v = np.meshgrid(np.linspace(0, 1500, 40), np.linspace(0, 400, 14))
    B = sheets.drift(np.c_[u.ravel(), v.ravel()])
    left = lambda t: float(np.std(t - B @ np.linalg.lstsq(B, t, rcond=None)[0]) / np.std(t))
    assert left((u / 1500 + 0.4 * v / 400).ravel()) < 0.02 and left(((u / 1500) ** 2).ravel()) < 0.02
    assert left(np.sin(u.ravel() / 1500 * 6 * np.pi)) > 0.9


def test_strips_are_not_pinched():
    """A step in a bumper that runs from 40 to 14 mm and was drawn 4 mm wide in between. One that tapers all the way is left alone, and so are two lines that meet in a tip"""
    x = np.linspace(0, 700, 80)
    lead = np.c_[x, np.zeros(80), np.zeros(80)]
    wide = np.interp(x, [0, 450, 700], [40, 14, 14.0])
    panels = {"Step": ["Up: a > b", "b > c", "Low: c > d", "d > a"]}
    C = dict(Up=lead.copy(), Low=np.c_[x, np.zeros(80), -(wide - 10 * np.exp(-(((x - 540) / 60) ** 2)))][::-1].copy())
    r = rules.waists(C, panels)
    now = C["Up"][:, 2] - C["Low"][::-1][:, 2]
    assert len(r) == 1 and r[0]["narrow_mm"] < 5 and np.abs(now - wide)[8:-8].max() < 2.0, r
    even = dict(Up=lead.copy(), Low=np.c_[x, np.zeros(80), -wide])
    assert rules.waists(even, panels) == []
    tip = dict(Up=lead.copy(), Low=np.c_[x, np.zeros(80), -np.linspace(40, 1, 80)])
    assert rules.waists(tip, panels) == []


def test_ends_go_along():
    """The strip below the windows gets its one width, and the frame of a window that ends on it comes along although it was given a width of its own"""
    x = np.linspace(0, 1000, 120)
    old = dict(Belt=np.c_[x, np.full(120, 760.0), np.full(120, 1150.0)], Frame=np.array([[400.0 + 2 * k, 746 - 4 * k, 1174 + 10 * k] for k in range(30)]))
    C = {n: X.copy() for n, X in old.items()}
    old["Belt"] = old["Belt"] + [0, -14, 24]
    C["Belt"] = old["Belt"] + [0, 5, -4]
    live.carry(C, old, {"Belt", "Frame"})
    assert edit.near(C["Belt"], C["Frame"][0])[1] < 0.1 and np.allclose(C["Frame"][-1], old["Frame"][-1])


def test_a_pulled_plan_closes():
    """After a pull a corner lies 6 mm beside the line that runs through it, and another line ends 9 mm short of the corner"""
    x = np.linspace(0, 1000, 200)
    C = dict(Through=np.c_[x, np.full(200, 800.0), np.full(200, 900.0)], Ends=np.array([[500.0, 800, 909 + 5 * k] for k in range(60)]))
    nodes, out = pull.snug(C, {"a": [500.0, 800, 906], "b": "Through@0.9"}, {"P": ["Through: a > b", "Ends: a > c"]})
    assert np.allclose(nodes["a"], [500, 800, 900]) and np.allclose(C["Ends"][0], nodes["a"]) and nodes["b"] == "Through@0.9" and len(out) == 2
    assert np.abs(np.diff(C["Ends"][:, 2], 2)).max() < 0.6, "the last bit is spread over the line"


def test_a_small_part_moves_as_a_whole():
    """The lip of a spoiler: the body laid its upper edge 6 mm beside the drawing and the photos moved it by 2 more. Nobody reads the lower edge 14 mm beside it, nor their corners. All go the same way"""
    x = np.linspace(0, 300, 61)
    drawn = dict(Up=np.c_[x, np.full(61, 500.0), np.full(61, 1500.0)], Low=np.c_[x, np.full(61, 500.0), np.full(61, 1486.0)], Far=np.c_[x, np.full(61, 500.0), np.full(61, 1200.0)])
    go = np.array([5.0, 0, 6.0])
    new = dict(Up=drawn["Up"] + go, Low=drawn["Low"] + [0, 1.0, 0], Far=drawn["Far"] + [0, 1.0, 0])
    planned = dict(a=[0.0, 500, 1500], b=[0.0, 500, 1486], c=[0.0, 500, 1200])
    out, nodes = pull.together(new, drawn, ["Up"], {k: np.array(X) + [9.0, 0, 0] for k, X in planned.items()}, planned)
    assert np.allclose(out["Up"], new["Up"])
    assert np.abs(out["Low"] - drawn["Low"] - go).max() < 1.0, "the unread edge goes along"
    assert np.allclose(out["Far"], new["Far"], atol=1e-6) and np.allclose(nodes["c"], [0, 501, 1200]), "what lies far away does not"
    assert np.linalg.norm((nodes["a"] - nodes["b"]) - [0, 0, 14]) < 1.0
    drawn.update(One=drawn["Far"] + [0, 200.0, 0], Two=drawn["Far"] + [0, 200.0, 12.0])
    new.update(One=drawn["One"] + [0, 0, 5.0], Two=drawn["Two"])
    out, _ = pull.together(new, drawn, ["Up"])
    assert abs(np.mean(out["One"][:, 2]) - np.mean(out["Two"][:, 2]) + 12) < 0.8, "two edges that nobody reads stay together as well"


def test_a_pull_leaves_no_wriggle():
    """A long calm line was read 5 mm higher all along, but the finished metal had bent it 4 mm where two nets meet and at the corner. The line goes up and stays calm, a real
    slow bow stays, a rounded corner keeps its shape, and the line that ends on it still does"""
    x = np.linspace(0, 1200, 241)
    a = np.radians(np.linspace(0, 80, 40))
    turn = np.concatenate([np.c_[np.linspace(0, 400, 60), np.full(60, 0.0)], np.c_[400 + 60 * np.sin(a[1:]), 60 - 60 * np.cos(a[1:])]])
    drawn = dict(Long=np.c_[x, np.full(241, 700.0), 900 + 20 * (x / 1200) ** 2], Stub=np.c_[np.full(41, 600.0), np.full(41, 700.0), np.linspace(905, 1105, 41)],
                 Round=np.c_[turn[:, 0], np.full(len(turn), 700.0), 400 + turn[:, 1]])  # fmt: skip
    bow = 3 * np.sin(np.pi * x / 1200)
    dent = 4 * np.exp(-(((x - 300) / 15) ** 2)) + 4 * np.exp(-(x / 15) ** 2)
    new = dict(Long=drawn["Long"] + np.c_[np.zeros(241), dent, 5 + bow], Stub=drawn["Stub"] + [0, 0, 5.0], Round=drawn["Round"] + [0, 0, 5.0])
    planned = dict(l=[0.0, 700, 900], r=[1200.0, 700, 920], m=[600.0, 700, 905], t=[600.0, 700, 1105], p=[0.0, 700, 400], q=drawn["Round"][-1].tolist())
    panels = dict(A=["Long: l > m", "Long: m > r", "Stub: m > t"], B=["Round: p > q"])
    out, nodes, calmed = pull.steady(new, drawn, {k: np.array(X) + [0, 0, 5.0] for k, X in planned.items()}, planned, panels)
    go = out["Long"] - drawn["Long"]
    assert pull.bends(drawn["Long"], go)[1].max() < 0.8 and pull.bends(drawn["Long"], new["Long"] - drawn["Long"])[1].max() > 8, "no kink is drawn into the line"
    assert np.abs(go[:, 2] - 5 - bow).max() < 0.7 and np.abs(go[:, 1]).max() < 2.0, "what was read stays, of a dent less than half"
    assert np.abs(out["Round"] - new["Round"])[:, [1]].max() < 0.1 and np.linalg.norm(out["Round"] - new["Round"], axis=1).max() < 0.5
    assert edit.near(out["Long"], out["Stub"][0])[1] < 0.2 and np.linalg.norm(out["Stub"][0] - nodes["m"]) < 0.2 and calmed[0]["line"] == "Long"


def test_the_metal_carries_a_line_away_every_time():
    """The photos want a line at 900. The metal lays every line 3 mm above its drawing. Drawn from the finished line it would come out 3 mm too high for ever"""
    x = np.linspace(0, 800, 161)
    line = lambda z: np.c_[x, np.full(161, 700.0), np.full(161, float(z))]
    build = lambda P: P + [0, 0, 3.0]
    drawn = line(905)
    for _ in range(2):
        laid = build(drawn)
        drawn = laid + pull.owed(drawn, laid) + [0, 0, 900 - laid[:, 2].mean()]
    assert np.abs(build(drawn)[:, 2] - 900).max() < 0.01
    held = line(930)
    assert np.allclose(np.linalg.norm(pull.owed(held, line(900)), axis=1), 8.0), "a line that is held 30 mm away is not driven off without end"
    assert np.abs(pull.owed(drawn + [6.0, 0, 0], drawn)).max() < 1e-9, "along itself nothing is owed"


def test_only_a_better_body_stays():
    """Nearer lines are not bought with a wobbly sheet, a door that is stuck or a broken rule"""
    old = dict(joints_mm=2.0, joints_far_mm=6.0, outline_mm=3.0, outline_far_mm=8.0, crease_deg=5.0, bad_faces=2, fails=0, opens=True)
    assert converge.judge({**old, "joints_mm": 1.0, "outline_mm": 2.0}, old)[0]
    assert not converge.judge({**old, "joints_mm": 1.98}, old)[0], "too little to call it a gain"
    for bad in (dict(bad_faces=4), dict(fails=1), dict(opens=False)):
        assert not converge.judge({**old, "joints_mm": 0.5, "outline_mm": 1.0, **bad}, old)[0], bad
    assert not converge.judge({**old, "joints_mm": 1.5, "outline_mm": 5.0}, old)[0], "one gets better, another worse by more"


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
    share = {tuple(sorted(map(int, e))): float(w) for e, w in zip(*m["roll"][:2])}
    along = [share[tuple(sorted(map(int, e)))] for e in zip(seq[:-1], seq[1:])]
    assert along[0] < 0.6 and along[-1] < 0.6 and max(along) == 1, "its edges go with its height, or two edges without a step lie in a heap at the border"


def test_step_in_a_pointed_corner():
    """The panel beside the step closes to a point. The ramp gets narrower with it and never stands over the edge on the other side, and its slope stays"""
    n = 13
    s, w = np.linspace(0, 600, n), np.linspace(0, 1, 5)
    high = np.array([[[x, 0, 0.3 * (600 - x) * h] for x in s] for h in w[1:]])
    P = np.vstack([np.array([[[x, 0, -60.0 * k] for x in s] for k in (2, 1, 0)]).reshape(-1, 3), high.reshape(-1, 3)])
    P[:, 1] = 700
    i = np.arange(7 * n).reshape(7, n)
    i[3:, -1] = i[2, -1]
    q = np.array([f for r in range(6) for f in np.stack([i[r, :-1], i[r, 1:], i[r + 1, 1:], i[r + 1, :-1]], -1).tolist() if len(set(f)) == 4])
    owner = np.array(["High" if P[f, 2].mean() > 0 else "Low" for f in q], object)
    on = {**{tuple(sorted(map(int, e))): {"Ridge"} for e in zip(i[2, :-1], i[2, 1:])}, **{tuple(sorted(map(int, e))): {"Edge"} for e in zip(i[6, :-1], i[6, 1:])}}
    none = np.zeros((0, 2), int)
    m = dict(points=P.copy(), control=P.copy(), target=P.copy(), quads=q, owner=owner, on_line=on, rim=live.rims(q), shut=set(), sharp=none, strength=np.zeros(0), steps=np.zeros(0), roll=(none, np.zeros(0), np.zeros(0), []), cut=set())
    live.press(m, {"Ridge": dict(radius_mm=5, step_mm=6, step_side="High", step_wide_mm=24, fade_mm=[0, 5])}, dict(Ridge=P[i[2]]))
    D = m["points"][7 * n :]
    inside = D[(D[:, 0] > 60) & (D[:, 0] < 590)]
    assert len(inside) >= 8 and (inside[:, 2] < 0.62 * 0.3 * (600 - inside[:, 0])).all(), "half of the panel at the most"
    deep = lambda x: abs(float(np.interp(x, inside[np.argsort(inside[:, 0]), 0], inside[np.argsort(inside[:, 0]), 1])) - 700)
    assert deep(200) > 5 and deep(550) < 0.55 * deep(200)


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
    two = lambda u: 30 + 12 * np.tanh(u / 3) / 2 - 20 * np.tanh((u - 27) / 3) / 2  # a bevel: the next line runs 27 mm beside this one and turns the other way
    near = np.linspace(-20, 20, 15)
    far, close = bite.jump(two(off)[None], off, 3.0)[0][0], bite.jump(two(near)[None], near, 3.0, 20.0)[0][0]
    assert abs(far - 12) > 6 and abs(close - 12) < 1.5, (far, close)  # looked at too widely, one line gets the light of the other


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


def test_lines_that_met_meet_again():
    """Four lines end at one corner, each on the next, and the sheets have carried every one of them somewhere else. All joints close, not only the last one"""
    t = np.linspace(0, 1, 60)[:, None]
    ends = dict(A=[-300, 0, 0], B=[0, 0, 300], C=[280, 40, -60], D=[-60, 200, -240])
    C = {n: np.array(v, float) * (1 - t) for n, v in ends.items()}
    for n, by in dict(A=[3, 2, 0], B=[-4, 0, 3], C=[0, -5, 2], D=[2, 3, -4]).items():
        C[n] = C[n] + np.array(by, float) * t
    ring = [("A", -1, "B", 1.0), ("B", -1, "C", 1.0), ("C", -1, "D", 1.0), ("D", -1, "A", 1.0)]
    live.tie(C, ring)
    assert max(edit.near(C[k], C[n][e])[1] for n, e, k, _ in ring) <= 0.71
    assert np.linalg.norm(C["A"][-1] - [0.25, 0, 0.25]) < 1.5, "halfway for all: they do not chase each other away"
    assert all(np.abs(np.diff(X, 2, axis=0)).max() < 0.6 for X in C.values()), "and none of them bends sharply for it"
    through = np.c_[np.linspace(-200, 200, 80), np.full(80, 1.5), np.full(80, -2.0)]
    C["Long"], C["A"][-1], C["B"][-1] = through, [3, 0, 1], [-2, 1, 4]
    live.tie(C, [*ring, ("C", -1, "Long", 0.5)])
    assert max(edit.near(through, C[n][-1])[1] for n in "ABCD") <= 0.71, "a line that runs on through the corner stays, the ends come to it"
