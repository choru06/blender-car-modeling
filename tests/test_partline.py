"""Lines of a part from its drawings, and the part put on the car. Drawn by the test itself, so the right answer is known."""

from pathlib import Path
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import form, law, partline, stroke
from test_rules import camera

T = np.linspace(0, 1, 200)
EDGE = np.stack([-40 - 90 * T**2, 60 + 420 * T, -120 - 160 * T + 60 * T**2], 1)  # one fold in units of the part
VIEWS = {"front": [40.0, 0.0], "right": [0.0, 0.0]}


def sheet(tmp, view, soft=12):
    """A grey drawing whose tone turns along the fold, and paper around it"""
    F = partline.flat(view, 1.0, VIEWS[view])
    q = F.px(EDGE)
    size = np.ceil(q.max(0) + 90).astype(int)
    g = np.full((size[1], size[0]), 255, np.uint8)
    lo, hi = np.floor(q.min(0) - 60).astype(int).clip(3), size - 25
    g[lo[1] : hi[1], lo[0] : hi[0]] = 150
    a = q if q[0, 0] < q[-1, 0] else q[::-1]
    a = np.vstack([[lo[0], a[0, 1]], a, [hi[0], a[-1, 1]]])
    under = np.vstack([a, [hi[0], hi[1]], [lo[0], hi[1]]])
    cv2.fillPoly(g, [np.round(under * 16).astype(int)], 150 + soft, cv2.LINE_AA, 4)
    cv2.imwrite(str(tmp / f"{view}.png"), g)
    return q


def marks(tmp, off=0.0):
    views, line = {}, {}
    for v, zero in VIEWS.items():
        q = sheet(tmp, v)
        views[v] = dict(image=f"{v}.png", zero=zero)
        line[v] = (q[[5, 60, 120, 195]] + [0, 2.0 + (off if v == "front" else 0)]).round(1).tolist()
    return dict(views=views, lines={"Fold": line})


def test_reads_a_fold(tmp_path):
    """Four clicks two pixels off in every view give the line in space, to a pixel of the drawing, and nothing to look at again"""
    m = tmp_path / "marks.json"
    m.write_text(json.dumps(marks(tmp_path)))
    r = partline.run(m, tmp_path / "out")
    X = np.array(json.loads((tmp_path / "out/lines.json").read_text())["Fold"])
    miss = np.linalg.norm(X[:, None] - EDGE[None], axis=2).min(1)
    assert np.median(miss) < 1.2 and miss.max() < 2.5, (np.median(miss), miss.max())
    assert r["status"] == "PASS" and not r["brief"]["look_again"], r["issues"]
    assert (tmp_path / "out/marks.png").stat().st_size > 1000


def test_click_beside_the_edge(tmp_path):
    """Twenty pixels beside the fold the clean metal still gives a line. The tool has to doubt it"""
    m = tmp_path / "marks.json"
    m.write_text(json.dumps(marks(tmp_path, 20.0)))
    r = partline.run(m, tmp_path / "out")
    assert "Fold@front" in r["brief"]["look_again"], r
    assert [i for i in r["issues"] if i["code"] == "MARK_BESIDE_EDGE"][0]["px"] > 10


def test_seat():
    """Two photos and a first guess a hand off tell where the part sits"""
    true = [0.85, -1650.0, 820.0, 0.0]
    side = np.stack([-40 + 300 * T, np.full(200, 480.0), -220 - 50 * T], 1)
    part = {"Fold": EDGE, "Side": side}
    cams = {"a": camera((-6, 2.5, 1.4), (-1.6, 0.3, 0.7)), "b": camera((-4.5, 4.5, 1.2), (-1.5, 0.4, 0.7))}
    seen = {v: [(f"nose/{n}", 1, stroke.View(c, 1).px(partline.put(X, true))) for n, X in part.items()] for v, c in cams.items()}
    got, _, _ = partline.seat({}, {"nose": part}, {"nose": [0.88, -1630.0, 800.0, 0.0]}, seen, cams, say=lambda *a: None, held=["a", "b"])
    q = got["nose"]
    for X in part.values():
        assert np.linalg.norm(partline.put(X, q) - partline.put(X, true), axis=1).max() < 3, q


def test_turns_back():
    x = np.linspace(0, 300, 60)
    calm = np.stack([x, 20 * np.sin(x / 200), 0 * x], 1)
    assert not law.turns_back(calm)
    back = np.vstack([calm[:50], calm[30:50][::-1] + [0, 1, 0], calm[32:]])
    assert law.turns_back(back)
    round_corner = np.vstack([calm, calm[-1] + np.stack([0 * x[1:40], x[1:40], 0 * x[1:40]], 1)])
    assert not law.turns_back(round_corner)


def test_height_is_rows():
    """The quick way to the height of a sheet is the long way"""
    rng = np.random.default_rng(1)
    p = np.c_[rng.uniform(-800, 800, 400), rng.uniform(-600, 600, 400), rng.uniform(0, 40, 400)]
    f = form.Form(form.Flat((0, 1, 2)), p[:, :2], [])
    f.c = rng.normal(0, 5, f.n0)
    uv, h = f.chart(p)
    assert np.abs(h - f.rows(uv) @ f.c - f.off(p)).max() < 1e-9
