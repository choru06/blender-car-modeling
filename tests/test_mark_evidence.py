"""Native pixel observations on synthetic guide photos only."""

import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
from mark_evidence import evidence
from mesh_study import Study
from quality import write


D = dict(length=4200, width=1800, height=1500, wheelbase=2400, front=800,
         diameter=600, section=200, track=[1500, 1500])


def study(folder, photo, *, edge="up", mark=(120.5, 98), top=60, extra=False):
    cfg = dict(size=[320, 200], origin=[0, 200], ortho="side", px_per_m=1000)
    feature = dict(mark=[[7, 7], mark], edge=edge, parts="skin")
    views = {}
    if extra:
        for name, level in [("other", 20), ("held", 70)]:
            assert cv.imwrite(str(folder / (name + ".png")), np.full((200, 320), level, np.uint8))
        views["other"] = dict(cfg, image="other.png", features={"trim": feature})
        views["held"] = dict(cfg, image="held.png", use="check", ortho="front", features={"secret": None})
    views["shot"] = dict(cfg, features={"trim": feature})
    if photo is not None:
        cv.imencode(".png", photo)[1].tofile(folder / "guide.png")
        views["shot"]["image"] = "guide.png"
    write(folder / "ref.json", dict(dimensions=D, views=views))
    points = np.array([[80, 0, 200 - top], [190, 0, 200 - top], [190, 0, 54], [80, 0, 54]])
    q = [[0, 1, 2, 3]]
    return Study(folder / "ref.json").add("other", points + [0, 10, 5], q).add("skin", points, q)


@pytest.mark.parametrize("edge,axis,support,mark", [
    ("up", "y", 60, 98), ("down", "y", 146, 108),
    ("left", "x", 80, 118), ("right", "x", 190, 152),
])
def test_both_axes_either_shift_original_indices_and_signed_contrast(tmp_path, edge, axis, support, mark):
    lo, hi = sorted([support, mark])
    y, x = np.indices((200, 320))
    t = x if axis == "x" else y
    photo = np.where((t >= lo) & (t < hi), 35, 230).astype(np.uint8)
    point = (mark, 120.5) if axis == "x" else (120.5, mark)
    s = study(tmp_path, photo, edge=edge, mark=point)
    before = s.diagnose(samples=True)
    miss = evidence(s, "shot", "trim", 0, tmp_path / "missing.png")
    assert miss["state"] == "UNRESOLVED" and "projection_px" not in miss and "part" not in miss
    assert not (tmp_path / "missing.png").exists()
    r = evidence(s, "shot", "trim", 1)
    assert json.loads(json.dumps(r, allow_nan=False)) == r
    assert r["state"] == "CHECK_BOUNDARY" and r["index"] == 1 and r["edge"] == edge
    assert (r["axis"], r["station_px"], r["part"]) == (axis, 120.5, "skin")
    assert [r["projection_px"], r["mark_px"]] == r["pair_px"] == [support, mark]
    assert r["shift_px"] == mark - support
    assert [c["delta_gray"] for c in r["candidates"]] == [-195, 195]
    assert all(c["lines"] == 13 for c in r["candidates"])
    assert s.diagnose(samples=True) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["guide.png", "ref.json"]


def test_sloped_tracks_only_requested_guide_unmodified_crop_and_fresh_png(tmp_path, monkeypatch):
    y, x = np.indices((200, 320))
    q = y + np.rint(1.5 * (x - 120))
    photo = np.zeros((200, 320, 3), np.uint8)
    photo[:] = [45, 210, 240]
    photo[q >= 72] = [28, 38, 151]
    photo[q >= 102] = [0, 0, 18]
    s = study(tmp_path, photo, extra=True)
    calls = []
    original = cv.imdecode

    def decode(data, flags):
        calls.append(1)
        assert data.tobytes() == (tmp_path / "guide.png").read_bytes()
        return original(data, flags)

    monkeypatch.setattr(cv, "imdecode", decode)
    with pytest.raises(ValueError, match="guide"):
        evidence(s, "held", "secret", 0)
    with pytest.raises(ValueError, match="guide"):
        evidence(s, "shot", "unknown", 0)
    for index in (True, -1, 2, 1.0):
        with pytest.raises(ValueError, match="index"):
            evidence(s, "shot", "trim", index)
    assert not calls
    path = tmp_path / "inspect.png"
    r = evidence(s, "shot", "trim", 1, path)
    assert len(calls) == 1 and r["pair_px"] == [72, 102]
    assert all(p["slope"] == -1.5 for p in r["candidates"])
    assert r == evidence(s, "shot", "trim", 1)
    board = original(np.fromfile(path, np.uint8), cv.IMREAD_COLOR)
    np.testing.assert_array_equal(board[64:264, 16:336], photo)
    assert np.any(board[64:264, 392:712] != photo)
    saved = path.read_bytes()
    with pytest.raises(FileExistsError):
        evidence(s, "shot", "trim", 1, path)
    assert path.read_bytes() == saved
    with pytest.raises(ValueError, match="PNG"):
        evidence(s, "shot", "trim", 1, tmp_path / "wrong.jpg")


@pytest.mark.parametrize("kind", ["single", "weak", "glint", "paired", "offset", "isolated", "noise",
                                  "stripes", "repeated", "ramp"])
def test_incomplete_or_cluttered_evidence_stays_unresolved(tmp_path, kind):
    g = np.full((200, 320), 70, np.uint8)
    if kind == "single":
        g[60:] = 230
    elif kind == "weak":
        g[60:98] = 89
    elif kind == "glint":
        g[60:63] = 240
    elif kind == "paired":
        g[60:63] = g[98:101] = 240
    elif kind == "offset":
        g[76:98] = 240
    elif kind == "isolated":
        g[60:98, 117:124] = 240
    elif kind == "noise":
        g[:] = np.random.default_rng(7).integers(256, size=g.shape, dtype=np.uint8)
    elif kind == "stripes":
        g[np.arange(200) % 6 < 3] = 245
    elif kind == "repeated":
        g[(np.arange(200) - 60) % 38 < 19] = 245
    else:
        g[:] = np.arange(200)[:, None]
    r = evidence(study(tmp_path, g), "shot", "trim", 1)
    assert r["state"] == "UNRESOLVED" and r["reason"] and "pair_px" not in r
    assert len(r["candidates"]) <= 6


def test_fractional_diagonal_and_new_photo_at_same_path(tmp_path):
    y, x = np.indices((200, 320))
    t = y - .2 * (x - 120) - .9
    g = np.where((t >= 60) & (t < 98), 40, 185).astype(np.uint8)
    s = study(tmp_path, g)
    assert evidence(s, "shot", "trim", 1)["pair_px"] == [61, 99]
    cv.imencode(".png", np.zeros_like(g))[1].tofile(tmp_path / "guide.png")
    assert evidence(s, "shot", "trim", 1)["state"] == "UNRESOLVED"


def test_clipped_station_cannot_borrow_lines_from_opposite_border(tmp_path):
    g = np.zeros((200, 320), np.uint8)
    g[:, 80:118] = 195
    s = study(tmp_path, g, edge="left", top=0, mark=(118, 2))
    r = evidence(s, "shot", "trim", 1, tmp_path / "edge.png")
    assert r["state"] == "UNRESOLVED" and "border" in r["reason"]


@pytest.mark.parametrize("top,mark,has_photo,reason", [
    (60, (120, 98), False, "no photograph"), (-1, (120, 98), True, "outside"),
    (60, (120, 63), True, "separation"), (60, (120, 199.5), True, "border"),
    (0, (120, 199.5), True, "exceeds"),
])
def test_missing_off_frame_small_gap_and_border(tmp_path, top, mark, has_photo, reason):
    photo = np.zeros((200, 320), np.uint8) if has_photo else None
    s = study(tmp_path, photo, top=top, mark=mark)
    r = evidence(s, "shot", "trim", 1)
    assert r["state"] == "UNRESOLVED" and reason in r["reason"]
    assert r["projection_px"] == top and r["part"] == "skin"
    out = tmp_path / "result.png"
    assert r == evidence(s, "shot", "trim", 1, out)
    assert out.exists() == (reason in ("separation", "border"))
