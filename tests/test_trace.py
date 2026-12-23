"""Lines and cameras solved together, rounded corners read from photos, and a sheet that only bends between lines."""

from pathlib import Path
import json, sys
import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import live, tracer
from quality import project, projection
from test_lines import camera, spread

SIZE = (1600, 1000)
CORNERS = [[-300, 860, 420], [420, 890, 440], [380, 870, 820], [-260, 850, 780]]
TRIM = 45.0


def opening():
    """A four sided opening with rounded corners in the side of a car"""
    P, out = np.array(CORNERS, float), []
    for i in range(4):
        A, B = tracer.sampled(P[[i - 1, i]]), tracer.sampled(P[[i, (i + 1) % 4]])
        out.append(tracer.blend(*A, *B, TRIM, TRIM, 40))
    return np.vstack([*out, out[0][:1]])


@pytest.fixture
def studio(tmp_path):
    truth = opening()
    bar = np.c_[np.linspace(-900, 900, 80), np.full(80, 840), np.full(80, 1000)]
    post = np.c_[np.full(60, -620), np.full(60, 850), np.linspace(300, 1000, 60)]
    cams = dict(A=camera((-4, 5, 1.4), (0, 0.8, 0.7)), B=camera((0.3, 6, 1.0), (0, 0.8, 0.7)), C=camera((4, 4.5, 1.7), (0, 0.8, 0.7)), D=camera((1, 5, 3.2), (0, 0.8, 0.7)))
    rng = np.random.default_rng(3)
    for n, c in cams.items():
        # Drawn four times larger: the outline of a small anti-aliased polygon is half a pixel too wide.
        im, P = np.full((SIZE[1] * 4, SIZE[0] * 4), 150, np.uint8), projection(c)
        big = lambda X: [np.round(((project(P, X / 1000) + 0.5) * 4 - 0.5) * 16).astype(int).reshape(-1, 1, 2)]
        cv.fillPoly(im, big(truth), 40, cv.LINE_8, 4)
        for X in (bar, post):
            cv.polylines(im, big(X), False, 40, 20, cv.LINE_8, 4)
        im = cv.resize(im, SIZE, interpolation=cv.INTER_AREA)
        im = np.clip(cv.GaussianBlur(im, (0, 0), 0.8) + rng.normal(0, 3, im.shape), 0, 255).astype(np.uint8)
        cv.imwrite(str(tmp_path / f"{n}.png"), im)
    return tmp_path, truth, bar, post, cams


def story(cams, shake, rng):
    """Rough clicks on straight parts only and cameras that are a little wrong"""
    clicks, start = {}, {}
    P = np.array(CORNERS, float)
    for n, c in cams.items():
        M = projection(c)
        see = lambda X: (project(M, np.asarray(X) / 1000) + rng.normal(0, 1.2, (len(X), 2))).tolist()
        clicks[n] = {f"Opening.{i}": see(P[i] + (P[(i + 1) % 4] - P[i]) * np.array([[0.2], [0.5], [0.8]])) for i in range(4)}
        clicks[n]["Bar.0"] = see([[-900, 840, 1000], [0, 840, 1000], [900, 840, 1000]])
        clicks[n]["Post.0"] = see([[-620, 850, 300], [-620, 850, 1000]])
        bad = json.loads(json.dumps(c))
        bad["f_px"] *= 1 + shake * float(rng.uniform(0.5, 1))
        m = np.array(bad["matrix_world"])
        m[:3, 3] += rng.normal(0, shake * 1.2, 3)
        bad["matrix_world"] = m.tolist()
        start[n] = bad
    return clicks, start


def test_cameras_and_lines_help_each_other(studio):
    root, truth, bar, post, cams = studio
    rng = np.random.default_rng(8)
    clicks, start = story(cams, 0.02, rng)
    clicks["D"]["Opening.1"] = (np.array(clicks["D"]["Opening.1"]) + [60, 0]).tolist()  # one misread run
    marks = {f"m{i}": q for i, q in enumerate([[-900, 840, 1000], [900, 840, 1000], [-620, 850, 300], [420, 890, 440], [-300, 860, 420], [380, 870, 820]])}
    points = {k: dict(start_mm=(np.array(q) + 20).tolist(), known={a: [q["xyz".index(a)], 1] for a in "xyz"},
                      clicks={n: project(projection(c), np.array([q]) / 1000)[0].tolist() for n, c in cams.items()}) for k, q in marks.items()}  # fmt: skip
    spec = dict(images={n: n + ".png" for n in cams}, cameras=start, clicks=clicks, points=points,
                lines=dict(Opening=dict(runs=[2, 2, 2, 2], closed=True), Bar=dict(runs=[3], edge="gap"), Post=dict(runs=[2], edge="gap")), joins=[["Post@end", "Bar.0", 3]])  # fmt: skip
    (root / "trace.json").write_text(json.dumps(spec))
    (root / "out").mkdir()
    r = tracer.run(root / "trace.json", root / "out")
    made = json.loads((root / "out/lines.json").read_text())
    loop = np.vstack([made[f"Opening_{i}"] for i in range(4)])
    ends = np.array(json.loads((root / "out/control.json").read_text())["control"]["Opening"])
    assert np.linalg.norm(ends - CORNERS, axis=1).max() < 3.5, "Crossing points of the straight runs"
    assert np.percentile(spread(loop, truth), 95) < 6, "The rounded corner has to lie on the photographed one"
    assert np.median(spread(made["Bar"], bar)) < 7 and np.median(spread(made["Post"], post)) < 3
    assert all(20 < t < 80 for row in r["corners"]["Opening"] for t in row["trim_mm"]) and r["brief"]["corners_measured"] == 4
    assert [(m["line"], m["view"]) for m in r["misread"]] == [("Opening.1", "D")], "A misread run is dropped, not averaged in"
    solved = json.loads((root / "out/request.json").read_text())["cameras"]
    off = lambda c: np.median([np.linalg.norm(project(projection(c[n]), truth / 1000) - project(projection(cams[n]), truth / 1000), axis=1).mean() for n in cams])
    assert off(solved) < 0.6 < off(start)


def test_one_photo_cannot_say_how_deep(studio):
    root, _, _, _, cams = studio
    clicks, _ = story(cams, 0, np.random.default_rng(1))
    clicks = {n: {k: v for k, v in rows.items() if k != "Bar.0" or n == "A"} for n, rows in clicks.items()}
    spec = dict(images={n: n + ".png" for n in cams}, cameras=cams, clicks=clicks, hold_cameras=True,
                lines=dict(Opening=dict(runs=[2, 2, 2, 2], closed=True), Bar=dict(runs=[3], edge="gap"), Post=dict(runs=[2], edge="gap")))  # fmt: skip
    (root / "t.json").write_text(json.dumps(spec))
    (root / "o").mkdir()
    r = tracer.run(root / "t.json", root / "o")
    assert [i["where"] for i in r["issues"] if i["code"] == "ONE_PHOTO_ONLY"] == ["Bar"]
    assert "Bar" in [i["where"] for i in r["issues"] if i["code"] == "DEPTH_UNSURE"]
    spec["clicks"]["A"]["Opening.7"] = [[0, 0], [1, 1]]
    (root / "t.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="Line.0"):
        tracer.run(root / "t.json", root / "o")


def test_sides_of_a_photo_from_straight_behind(studio):
    root, _, _, _, cams = studio
    clicks, _ = story(cams, 0, np.random.default_rng(1))
    lines = dict(Opening=dict(runs=[2, 2, 2, 2], closed=True), Bar=dict(runs=[3], edge="gap"), Post=dict(runs=[2], edge="gap"))
    spec = dict(images={n: n + ".png" for n in cams}, cameras=cams, clicks=clicks, lines=lines)
    assert tracer.Net(dict(spec, clicks={n: {k + " right": v for k, v in q.items()} for n, q in clicks.items()}), root).obs[0]["s"] == [1]
    behind = camera((9, 0.3, 1.2), (0, 0, 0.7))
    with pytest.raises(ValueError, match="left or right"):
        tracer.Net(dict(spec, cameras=dict(cams, A=behind)), root)


def test_ends_close_and_the_sheet_stays_calm():
    C = dict(A=np.c_[np.linspace(0, 900, 40), 0 * np.arange(40.0), 0 * np.arange(40.0)], B=np.c_[np.full(30, 900.0), np.linspace(5, 600, 30), np.zeros(30)], C=np.c_[np.full(30, 400.0), np.linspace(4, 300, 30), np.zeros(30)])
    assert live.close_ends(C, 8) == 2
    assert np.allclose(C["A"][-1], C["B"][0]) and live.near(C["A"], C["C"][0])[1] < 1e-6
    x, y = np.meshgrid(np.linspace(0, 900, 13), np.linspace(0, 600, 9))
    P = np.c_[x.ravel(), y.ravel(), 60 * np.sin(np.pi * x.ravel() / 900)]
    quads = np.array([[j * 13 + i, j * 13 + i + 1, (j + 1) * 13 + i + 1, (j + 1) * 13 + i] for j in range(8) for i in range(12)])
    rim = {i for i, q in enumerate(P) if q[0] in (0, 900) or q[1] in (0, 600)}
    rng = np.random.default_rng(0)
    rough = P + [[0, 0, 0 if i in rim else rng.normal(0, 9)] for i in range(len(P))]
    X = live.calm(rough, quads, rim, [])
    shaky = lambda Q: np.abs(np.diff(Q[:, 2].reshape(9, 13)[1:-1], 2, axis=1)).max()
    assert np.allclose(X[sorted(rim)], P[sorted(rim)]), "Points on lines never move"
    assert shaky(X) < 1.6 * shaky(P) < 0.4 * shaky(rough) and np.abs(X[:, 2] - P[:, 2]).max() < 15
