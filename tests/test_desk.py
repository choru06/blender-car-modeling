"""One order at the desk against everything done anew. No Blender, no real car"""

from pathlib import Path
import json
import subprocess
import sys

import cv2
import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"
sys.path.insert(0, str(SCRIPTS))
import board, closeup, desk, edit, form, kept, together
from test_draw import clicks, draft  # noqa: F401
from test_seed import other_car


def test_a_picture_is_what_every_pixel_sees():
    """Against one triangle after the other, slowly"""
    rng = np.random.default_rng(3)
    X = np.c_[rng.uniform(-5, 65, 60), rng.uniform(-5, 45, 60), rng.uniform(0, 100, 60)]
    T = np.array([t for t in rng.integers(0, 60, (80, 3)) if len(set(t)) == 3])
    a, b, c = (X[T[:, i]] for i in range(3))
    size = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    T[size > 0] = T[size > 0][:, ::-1]
    N = rng.normal(size=(len(T), 3, 3)).astype(np.float32)
    ids, near, lean = closeup.cover(X, T, N, 60, 40)
    y, x = np.divmod(np.arange(2400), 60)
    best, who = np.full(2400, -np.inf), np.full(2400, -1)
    for i, t in enumerate(T):
        M = np.vstack([X[t, :2].T, np.ones(3)])
        w = np.linalg.solve(M, np.vstack([x, y, np.ones(2400)]))
        z = np.where((w > 1e-9).all(0), X[t, 2] @ w, -np.inf)
        best, who = np.maximum(best, z), np.where(z > best, i, who)
    assert (ids == who).mean() > 0.995 and np.allclose(near[ids == who], best[ids == who])
    assert np.allclose(np.linalg.norm(lean[ids >= 0], axis=1), 1, atol=1e-5)


def test_part_of_a_system_with_the_rest_held():
    rng = np.random.default_rng(1)
    at, free = {"a": slice(0, 6), "b": slice(6, 11)}, np.r_[np.zeros(6, bool), np.ones(5, bool), np.ones(6, bool)]
    J = rng.normal(size=(40, 17))
    A, b, now = J.T @ J, rng.normal(size=17), rng.normal(size=17)

    def told(free=None):
        s = together.System(at, 17, free)
        s.start()
        s.now = now
        s.sheets("a", "a", A[:6, :6]), s.sheets("b", "b", A[6:11, 6:11]), s.sheets("b", "a", A[6:11, :6])
        k = np.arange(11, 17)
        s.E["a"], s.E["b"] = (k, A[:6, 11:].copy()), (k, A[6:11, 11:].copy())
        s.points(np.repeat(k, 6), np.tile(k, 6), A[11:, 11:])
        s.b += b
        return s

    s = told()
    assert np.allclose(s.solve(s.close()), np.linalg.solve(A, b))
    s = told(free)
    x = s.solve(s.close())
    assert np.allclose(x[:6], now[:6]) and np.allclose(A[6:] @ x, b[6:])
    slow = s.solve(s.close(), 1e6)
    assert np.abs(slow - now).max() < 1e-2  # held back it hardly goes


def test_how_a_sheet_leans_and_rolls():
    """What the sheet says of its own slope, against a step to either side"""
    a = np.linspace(0, np.pi, 90)
    P = np.array([[-2100 * np.cos(t), 880 * np.sin(t) ** 0.5, z] for t in a for z in np.linspace(250, 850, 7)])
    for chart in (form.Belt(P), form.Flat((0, 1, 2))):
        X = P if isinstance(chart, form.Belt) else P[P[:, 0] > 900]
        uv, h = chart(X)
        f = form.Form(chart, uv, [], (600, 300))
        R = f.rows(uv)
        f.c = np.linalg.solve(R.T @ R + f.energy() * 1e-3 + np.eye(f.n0) * 1e-6, R.T @ h)
        Y = X[::11] + np.random.default_rng(0).normal(size=X[::11].shape) * 6
        off, lean = f.stands(Y)
        assert np.allclose(off, f.off(Y))
        assert np.percentile(np.abs(np.stack([(f.off(Y + d) - f.off(Y - d)) / 0.2 for d in np.eye(3) * 0.1], 1) - lean), 97) < 2e-3
        uv, _, up, du, dv = chart.steep(Y)
        roll = f.rolls(f.speak(uv, 2), up, du, dv)
        step = np.stack([(f.stands(Y + d)[1] - f.stands(Y - d)[1]) / 1.0 for d in np.eye(3) * 0.5], 2)
        assert np.median(np.abs(roll - step)) < 1e-4


def test_answers_that_are_kept():
    asked = []

    @kept.kept
    def twice(X, k=1):
        asked.append(k)
        return X * 2 * k

    X = np.arange(4.0)
    twice(X), twice(X)
    assert len(asked) == 2  # nobody asked for it to be kept
    kept.on()
    try:
        a = twice(X)
        a += 100  # whoever gets an answer may do with it what he likes
        assert np.allclose(twice(X), X * 2) and len(asked) == 3
        X[0] = 5
        assert np.allclose(twice(X), X * 2) and len(asked) == 4
    finally:
        kept.on(False)


@pytest.fixture(scope="module")
def table(draft):  # noqa: F811
    _, L, _ = other_car()
    lines = {n: dict(side=clicks(L[n], "side"), corner=clicks(L[n], "corner", seed_=4), kind="crease" if n == "Shoulder" else "edge", **(dict(turn_deg=14) if n == "Shoulder" else {})) for n in ("Belt", "Shoulder", "ScreenSide")}
    (draft / "desk.json").write_text(json.dumps(dict(plan="s/live.json", cameras="request.json", images="request.json", lines=lines)))
    (draft / "desk1").mkdir()
    yield board.Board(draft / "desk.json", draft / "desk1")
    kept.on(False)


def places(b, n):
    return b.metal_line(n)


def apart(X, Y):
    return max(edit.near(Y, p)[1] for p in X)


def test_one_click_and_the_metal_follows(table):
    was = {n: places(table, n) for n in table.C if places(table, n) is not None}
    r = table.take("nudge Shoulder side 3 0 -8; nudge Shoulder side 2 0 -8")
    assert r["status"] == "OK", r
    assert r["went_mm"]["Shoulder"] > 15
    X = places(table, "Shoulder")
    s = edit.measure(X)
    mid = X[(s > 0.3 * s[-1]) & (s < 0.6 * s[-1])]
    assert np.median([p[2] - edit.near(was["Shoulder"], p)[0][2] for p in mid]) > 12  # up in the picture is up on the car
    assert apart(places(table, "ScreenSide"), was["ScreenSide"]) < 8  # the other end of the car hardly hears of it
    im = cv2.imread(r["picture"])
    assert im.shape[1] == 3 * board.WIDE and im[:, board.WIDE :].std() > 15
    while not table.settle():
        pass
    quick = {n: places(table, n) for n in was}
    assert json.loads((table.folder / "draw.json").read_text())["lines"] == table.spec["lines"]
    r = table.take("whole")
    assert r["status"] == "OK" and Path(r["plan"]).is_file()
    far = [apart(quick[n], places(table, n)) for n in was if not n.startswith("F_")]
    assert np.median(far) < 1.0 and np.percentile(far, 90) < 6, sorted(far)[-5:]
    assert np.median([edit.near(places(table, "Shoulder"), p)[1] for p in quick["Shoulder"]]) < 5  # of forty


def test_a_turn_and_back(table):
    before = table.take("tell Shoulder")["lines"]["Shoulder"]["turn_deg"]["has"][1]
    r = table.take("turn Shoulder 26")
    assert r["status"] == "OK" and r["lines"]["Shoulder"]["turn_deg"]["has"][1] > before + 5, r
    assert table.spec["lines"]["Shoulder"]["turn_deg"] == 26
    assert table.take("undo")["status"] == "OK"
    after = table.take("tell Shoulder")["lines"]["Shoulder"]
    assert abs(after["turn_deg"]["has"][1] - before) < 0.3 and table.spec["lines"]["Shoulder"]["turn_deg"] == 14


def test_orders_that_make_no_sense_change_nothing(table):
    was = json.dumps(table.spec)
    for bad, word in (("nudge Sholder side 1 0 2", "Shoulder"), ("move Shoulder side 40 1 1", "numbered"), ("bend Shoulder 3", "orders are"), ("nudge Shoulder side 1 0", "CLICK")):
        r = table.take(bad)
        assert r["status"] == "ERROR" and word in r["reason"], r
    assert json.dumps(table.spec) == was and json.loads((table.folder / "draw.json").read_text()) == table.spec


def test_what_is_clicked_on_one_corner_goes_together(table):
    L = table.spec["lines"]
    keep = json.dumps(table.spec)
    L["Shoulder"]["side"][0] = list(L["Belt"]["side"][0])
    names = table.shift("Belt", "side", 0, np.array(L["Belt"]["side"][0]) + [3, 4])
    assert names == {"Belt", "Shoulder"} and L["Shoulder"]["side"][0] == L["Belt"]["side"][0]
    table.spec = json.loads(keep)


def test_the_process_behind_it(draft, table, tmp_path):  # noqa: F811
    """open, an order, a wrong key, close, as whoever sits at a shell has it"""
    at = tmp_path / "there"
    call = lambda *a: subprocess.run([sys.executable, "-B", str(SCRIPTS / "car.py"), "desk", *map(str, a)], capture_output=True, text=True, timeout=600)
    r = call("open", draft / "desk.json", at)
    assert r.returncode == 0, r.stdout + r.stderr
    try:
        r = json.loads(call(at, "tell Belt").stdout)
        assert r["status"] == "OK" and len(r["lines"]["Belt"]["clicks"]) == 2
        book = json.loads((at / "desk.lock").read_text())
        (tmp_path / "false").mkdir()
        (tmp_path / "false/desk.lock").write_text(json.dumps({**book, "key": "0" * 32}))
        with pytest.raises((ConnectionError, OSError)):
            desk.ask(tmp_path / "false", "tell Belt", 10)
        assert desk.alive(at)
    finally:
        call(at, "close")
    assert not desk.alive(at)
