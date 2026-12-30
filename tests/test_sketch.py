"""The sheets between the lines, seen without a net. No Blender, no real car"""

from pathlib import Path
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import closeup, fit, sheets, sketch
from test_draw import clicks, draft, drawn, shot  # noqa: F401
from test_seed import other_car


def test_folded_squares_face_as_the_metal_around_them():
    x, z = np.meshgrid(np.arange(9) * 40.0, np.arange(7) * 40.0, indexing="ij")
    P = np.stack([x.ravel(), np.full(63, 800.0), z.ravel()], 1)
    i, j = np.meshgrid(np.arange(8), np.arange(6), indexing="ij")
    Q = np.stack([i * 7 + j, (i + 1) * 7 + j, (i + 1) * 7 + j + 1, i * 7 + j + 1], -1).reshape(-1, 4)
    Q[[9, 20]] = Q[[9, 20]][:, ::-1]
    N = sheets.outward(P, Q, np.array(["A"] * len(Q), object))
    assert np.allclose(np.abs(N[:, 1]), 1) and len(set(np.sign(N[:, 1]))) == 1


def test_a_ball_through_a_camera():
    """The picture shows a thing where the camera has it, and its near side"""
    cam, size = fit.from_world(shot("side")), (1600, 900)
    a, b = np.meshgrid(np.linspace(0, np.pi, 40), np.linspace(0, 2 * np.pi, 80), indexing="ij")
    n = np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)], -1).reshape(-1, 3)
    at = np.array([200.0, 300.0, 800.0])
    i, j = np.meshgrid(np.arange(39), np.arange(79), indexing="ij")
    q = np.stack([i * 80 + j, (i + 1) * 80 + j, (i + 1) * 80 + j + 1, i * 80 + j + 1], -1).reshape(-1, 4)
    tri = np.vstack([q[:, :3], q[:, [0, 2, 3]]])
    s = dict(points=at + 400 * n, tri=tri, mat=np.zeros(len(tri), int), normal=n[tri].astype(np.float32), names=["paint"])
    im = sketch.picture(s, cam, size, [0, 0, 1600, 900], 800)
    seen = np.argwhere(np.abs(im.astype(int) - 60).max(2) > 3)[:, ::-1] * 2.0
    mid = fit.shoot(cam, at[None], size)[0]
    assert np.linalg.norm(seen.mean(0) - mid) < 6
    assert abs(np.ptp(seen[:, 0]) / 2 - 400 * 2100 / 10700) < 6
    top, low = im[int(mid[1] / 2) - 30, int(mid[0] / 2)].mean(), im[int(mid[1] / 2) + 30, int(mid[0] / 2)].mean()
    assert top > low + 10  # the sky is above


def test_run(draft):
    """A plan, one look, and what the sheets think of the lines"""
    _, L, _ = other_car()
    drawn(draft, "look", {n: dict(side=clicks(L[n], "side"), corner=clicks(L[n], "corner", seed_=4), kind="crease" if n == "Shoulder" else "edge", **(dict(turn_deg=14) if n == "Shoulder" else {})) for n in ("Belt", "Shoulder")})
    plan = json.loads((draft / "look/live.json").read_text())
    plan["cameras"] = "../request.json"
    (draft / "look/live.json").write_text(json.dumps(plan))
    (draft / "sketch.json").write_text(json.dumps(dict(plan="look/live.json", views=["side", "corner"], width=500)))
    r = sketch.run(draft / "sketch.json", draft / "sketched")
    a, b = (cv2.imread(str(draft / "sketched" / f)) for f in ("sketch.jpg", "bands.jpg"))
    assert a.shape[1] == 1000 and b.shape[1] == 500 and a[:, 500:].std() > 15
    turn = {l["line"]: l["turns_deg"] for l in r["lines"]}
    assert 9 < turn["Shoulder"] < 19, turn["Shoulder"]  # it turns as asked
    with np.load(draft / "sketched/skin.npz", allow_pickle=False) as z:
        P = z["points"][z["tri"]].mean(1)
    side = P[(np.abs(P[:, 0]) < 600) & (P[:, 1] > 0) & (np.abs(P[:, 2] - 700) < 80)]
    assert 780 < np.median(side[:, 1]) < 930  # the doors stand where doors stand
