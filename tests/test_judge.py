"""The judge sees waves, not crowns or folds, and names the place. The loop keeps what helps and refuses a bargain."""

from pathlib import Path
import json, sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import fairing, judge, polish
import shell_net as net
from test_fairing import sheet


def lean(f, fold=()):
    P, Q = sheet(81, 41, f)
    w, ok = judge.waves(P, Q, set(fold))
    a, _ = judge.areas(P, Q)
    return P, w, float((w * a)[ok].sum() / a[ok].sum()), ok


def test_a_crown_a_roll_and_a_fold_are_no_waves():
    crown = lean(lambda x, z: 850 - 60 * (x / 1000) ** 2 - 90 * ((z - 700) / 400) ** 2)[2]
    roll = lean(lambda x, z: 850 - 0.35 * 40 * np.log1p(np.exp((z - 750) / 40)))[2]  # a shoulder: the sheet turns once, then runs on
    assert crown < 0.03 and roll < 0.03, (crown, roll)
    f = lambda x, z: 850 - 0.4 * np.maximum(z - 700, 0)
    P, Q = sheet(81, 41, f)
    line = [i for i in range(len(P)) if abs(P[i, 2] - 700) < 1]
    folded = lean(f, {tuple(sorted(e)) for e in zip(line[:-1], line[1:])})[2]
    assert folded < 0.03, folded


def test_waves_grow_with_their_height_and_are_found_where_they_are():
    base = lambda x, z: 850 - 60 * (x / 1000) ** 2 - 90 * ((z - 700) / 400) ** 2
    dent = lambda h: lambda x, z: base(x, z) - h * np.exp(-(((x - 350) / 90) ** 2) - ((z - 650) / 90) ** 2)
    rows = [lean(dent(h)) for h in (0.5, 1.0, 2.0)]
    assert rows[0][2] < rows[1][2] < rows[2][2]
    P, w, _, ok = rows[2]
    a, _ = judge.areas(P, sheet(81, 41, base)[1])
    hot = judge.spots(P, w, a, ok, np.array(["Door"] * len(P)), count=1)[0]
    assert np.hypot(hot["at_mm"][0] - 350, hot["at_mm"][2] - 650) < 130 and 0.35 < hot["value"] < 0.75, hot  # a dent of 2 mm. The target lies just above it


def test_a_worm_is_told_from_a_drawn_bend():
    x = np.linspace(0, 1000, 60)
    N = np.tile([0.0, 1.0, 0.0], (60, 1))
    calm = np.c_[x, np.full(60, 850.0), 700 + 80 * (x / 1000) ** 2]
    worm = calm + np.c_[np.zeros(60), np.zeros(60), 2.0 * np.sin(x / 1000 * 2 * np.pi * 5)]
    normal = lambda E: np.tile([0.0, 1.0, 0.0], (len(E), 1))
    none = np.zeros(60, bool)
    assert judge.crooked_line(calm, N, calm, normal, none)[0] < 0.1
    assert judge.crooked_line(worm, N, calm, normal, none)[0] > 1.0
    angle = np.c_[x, np.full(60, 850.0), 700 + 0.8 * np.maximum(x - 500, 0)]
    corner = none.copy()
    corner[29:31] = True
    assert judge.crooked_line(angle, N, angle, normal, corner)[0] < 0.1


def result(**more):
    base = dict(score=100.0, value=dict(light=15.0, off_px=1.0), turns=dict(Main=30.0, Soft=8.0), flat=[], broken=[])
    return {**base, **more}


def test_a_better_score_is_not_bought_with_an_ironed_line_or_a_wrong_light():
    start = result()
    assert polish.allowed(result(score=90.0), start, start) is None
    assert polish.allowed(result(turns=dict(Main=24.0, Soft=8.0)), start, start) is None  # still a clear edge
    assert "Main" in polish.allowed(result(turns=dict(Main=15.0, Soft=8.0)), start, start)
    assert "Soft" in polish.allowed(result(turns=dict(Main=30.0, Soft=3.0)), start, start)
    assert "light" in polish.allowed(result(value=dict(light=15.9, off_px=1.0)), start, start)
    assert "off_px" in polish.allowed(result(value=dict(light=15.0, off_px=2.6)), start, start)
    assert "flat" in polish.allowed(result(flat=["Main"]), start, start)


def test_patches_stack_and_paths_follow_the_file(tmp_path):
    spec = dict(lines="a/lines.json", details=["b.json"], folds=dict(Main=dict(radius_mm=9)), paint=dict(images=dict(P="p.jpg"), known=dict(Main=2.0)))
    one = polish.patched(spec, dict(times=[(["calm", "Door"], 4)], plus=[(["paint", "known", "Main"], -3)], add=dict(strips=["Lip"])))
    two = polish.patched(one, dict(times=[(["calm", "Door"], 0.5)], set=[(["folds", "Main", "radius_mm"], 7)], add=dict(strips=["Lip"])))
    assert two["calm"]["Door"] == 2 and two["paint"]["known"]["Main"] == -1 and two["strips"] == ["Lip"] and two["folds"]["Main"]["radius_mm"] == 7
    assert "calm" not in spec and spec["paint"]["known"]["Main"] == 2.0
    new = tmp_path / "x/y"
    moved = polish.rebase(spec, tmp_path, new)
    assert (new / moved["lines"]).resolve() == (tmp_path / "a/lines.json").resolve() and (new / moved["paint"]["images"]["P"]).resolve() == (tmp_path / "p.jpg").resolve()
    json.dumps(moved)


def test_a_long_wave_along_the_doors_is_seen():
    long = lean(lambda x, z: 850 - 60 * (x / 1000) ** 2 + 4 * np.sin(x / 600 * 2 * np.pi))
    assert long[2] > 0.25, long[2]


def test_the_aim_keeps_the_crown_and_drops_the_ringing():
    h = np.full(40, 20.0)
    s = np.linspace(0, 1, 40)
    crown = np.full(40, -4e-4)
    aim, lean = fairing.one_hump(crown, h)
    assert np.allclose(aim, crown) and lean.max() < 1e-9  # a round sheet is no flat one, however even it is
    ring = crown + 6e-4 * np.sin(s * 6 * np.pi)
    aim, lean = fairing.one_hump(ring, h)
    assert np.degrees(lean.max()) > 0.5
    assert abs((aim * h).sum() - (ring * h).sum()) < 1e-9  # it turns as far as before, only calmer
    assert (np.diff(np.sign(np.diff(aim)[np.abs(np.diff(aim)) > 1e-9])) != 0).sum() <= 1


def test_the_whole_car_picture_shows_calm_and_dented_sheets(tmp_path):
    import worst

    x, z = np.meshgrid(np.linspace(-800, 800, 61), np.linspace(200, 1000, 31))
    i = np.arange(x.size).reshape(x.shape)
    q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    for dent in (0, 6.0):
        y = 800 - (x / 1500) ** 2 * 60 + dent * np.exp(-((x / 90) ** 2) - ((z - 600) / 90) ** 2)
        X = np.c_[x.ravel(), y.ravel(), z.ravel()]
        N = worst.net.normals(X, q)
        N = N * np.sign((N @ [0, 1, 0]).mean())
        w, _ = worst.waves(X, q, set())
        im = worst.whole(X, q, N, w, np.ones(len(q), bool))
        red = ((im[..., 2] > 150) & (im[..., 0] < 90)).sum()
        assert im.shape[1] == 1720 and (red > 300) == bool(dent), (dent, red)


def test_lines_settle_where_they_were_drawn_and_the_sheet_stays():
    x, z = np.meshgrid(np.linspace(-600, 600, 13), np.linspace(200, 1000, 9))
    i = np.arange(x.size).reshape(x.shape)
    q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    P = np.c_[x.ravel(), (850 - x.ravel() ** 2 / 6000), z.ravel()]
    V = P.copy()
    line = i[:, 6].tolist()
    V[line[1:-1], 0] += np.array([6, -7, 5, -6, 7, -5, 6.0])  # a shut line pulled to and fro along the metal
    W, X, slid = fairing.settle(P, V, q, ({}, set()), [line], set())
    assert np.abs(X[line[1:-1], 0]).max() < 0.4
    assert np.abs(X[line[1:-1], 1] - 850).max() < 3


def test_the_rims_of_a_strip_belong_together():
    s = np.linspace(0, 1000, 60)
    lines = dict(Low=np.c_[s, s * 0 + 800, s * 0 + 900], Up=np.c_[s, s * 0 + 798, s * 0 + 912], Far=np.c_[s, s * 0 + 800, s * 0 + 400])
    assert polish.beside(lines) == dict(Low=["Up"], Up=["Low"], Far=[])
