from pathlib import Path
import sys
import numpy as np
import pytest
from copy import deepcopy

base = Path(__file__).resolve().parents[1] / "blender-car-modeling"
sys.path.insert(0, str(base / "scripts"))
from drawings import reconstruct, read_crossing
from quality import read

folder = base / "references"


@pytest.fixture()
def cfg():
    return deepcopy(read(folder / "drawings.json"))


def test_reconstruction(cfg):
    r, s = reconstruct(cfg, folder)
    assert r["status"] == "PASS"
    assert len(s["rails"]) == 2
    assert all(len(x["marks"]) == 32 and len(x["probes"]) == 31 for x in s["rails"])
    assert all(y["mirror_mm"] < 0.001 for x in r["rails"].values() for y in x["stations"])


def test_stale_drawing(cfg):
    cfg["images"]["front"] = cfg["images"]["top"]
    with pytest.raises(ValueError, match="Stale"):
        reconstruct(cfg, folder)


def test_ambiguous(cfg):
    cfg["rails"][0]["views"]["top"]["window"] = [40, 620]
    r, _ = reconstruct(cfg, folder)
    assert r["status"] == "REVIEW" and any(q["code"] == "DRAWING_AMBIGUOUS" for q in r["issues"])


def test_reserved(cfg):
    cfg["rails"][0]["holdout"] = {}
    r, _ = reconstruct(cfg, folder)
    assert r["status"] == "REVIEW" and r["issues"][0]["code"] == "DRAWING_NO_HOLDOUT"


def test_wrong_origin(cfg):
    cfg.update(datum_mm=[0, 12, 0], datum_source="intentional wrong datum")
    r, _ = reconstruct(cfg, folder)
    assert r["status"] == "FAIL" and "DRAWING_ASYMMETRY" in {q["code"] for q in r["issues"]}


def test_repeated_probe(cfg):
    cfg["rails"][0]["checks_mm"][0] = -20.01
    r, _ = reconstruct(cfg, folder)
    assert r["status"] == "REVIEW" and "DRAWING_REPEAT" in {q["code"] for q in r["issues"]}


def test_missing_probe(cfg):
    del cfg["rails"][0]["checks_mm"][3]
    with pytest.raises(ValueError, match="intervening"):
        reconstruct(cfg, folder)


def test_not_a_wheel(cfg):
    cfg["rails"][1]["kind"] = "wheel"
    with pytest.raises(ValueError, match="wheels"):
        reconstruct(cfg, folder)


def test_inside_vs_center():
    P = np.array([[400, 0, 0, 3], [0, 0, -400, 12], [0, 0, 0, 1]])
    a = np.full((11, 7), 255, np.uint8)
    a[3:] = 230
    a[3:5] = 8
    opts = dict(window=[1, 9], pick="border")
    assert read_crossing(a, P, 0, 0, opts) == [3, 2.5]
    assert read_crossing(a, P, 0, 0, dict(opts, pick="center")) == [3, 3.5]
    a[5:] = 255
    with pytest.raises(LookupError):
        read_crossing(a, P, 0, 0, opts)


@pytest.mark.parametrize("axis", ["x", "z"])
def test_far_side_same_drawing(monkeypatch, cfg, axis):
    # Same top or front plate contains both banks. Each exterior side has its own elevation.
    import drawings

    u, v, w = np.eye(3)
    if axis == "z":
        u, w = w, u

    def plate(a, b):
        p = np.zeros((3, 4))
        p[:2, :3] = np.stack([a, -b]) * 400
        p[:, 3] = [200, 200, 1]
        return p

    orig = {k: np.full((400, 400), 255, np.uint8) for k in ("paired", "near", "far", "end")}
    orig["paired"][[100, 300], :] = 0
    orig["near"][160, :] = 0
    orig["far"][160, :] = 0
    orig["end"][135:180, 60:335] = 238
    P = {"paired": plate(u, v), "near": plate(u, w), "far": plate(u, w), "end": plate(v, w)}
    monkeypatch.setattr(drawings, "load_plates", lambda *_: (P, orig, {}, {}, np.zeros(3)))
    one = cfg["rails"][0]
    cfg["rails"] = [one]
    one.update(
        axis=axis,
        stations_mm=[-250, 0, 250],
        checks_mm=[-125, 125],
        views=dict(paired=dict(window=[250, 350]), near=dict(window=[120, 190])),
        mirror_views=dict(paired=dict(window=[70, 130]), far=dict(window=[120, 190])),
        holdout=dict(end={}),
    )
    q, s = reconstruct(cfg, folder)
    assert q["status"] == "PASS" and s["rails"][0]["physical_y"] == -1
    orig["far"][160, 200] = 255
    orig["far"][167, 200] = 0
    q, s = reconstruct(cfg, folder)
    assert q["status"] == "FAIL" and any(r["code"] == "DRAWING_ASYMMETRY" for r in q["issues"])
    one["mirror_views"] = one["views"]
    q, s = reconstruct(cfg, folder)
    assert any(r["code"] == "DRAWING_PAIR_REUSED" for r in q["issues"])


def test_outer_edge_requires_closed_hole():
    from drawings import external_ink

    plate = np.full((40, 80), 255, np.uint8)
    plate[8:30, 10:70] = 0
    plate[9:29, 11:69] = 238
    plate[13:24, 20:30] = 0
    plate[14:23, 21:29] = 255
    outer = external_ink(plate)
    assert np.flatnonzero(outer[:, 24] < 35).tolist() == [8, 29]
    plate[0, 0] = 0
    with pytest.raises(ValueError):
        external_ink(plate)


def test_plate_with_enclosed_hole():
    from drawings import external_ink

    m = np.full((20, 40), 255, np.uint8)
    m[3:-3, 4:-4] = 0
    m[4:-4, 5:-5] = 238
    m[7:-7, 16:30] = 0
    m[8:-8, 17:29] = 255
    assert np.count_nonzero(external_ink(m)[:, 20] < 35) == 2
    m[3:12, 18] = 255
    assert np.count_nonzero(external_ink(m)[:, 20] < 35) == 4


def test_independent_opposite(cfg):
    r = cfg["rails"][0]
    r["fit_both"] = True
    with pytest.raises(ValueError, match="symmetry"):
        reconstruct(cfg, folder)
    r["symmetry_basis"] = "Analytic fixture"
    report, s = reconstruct(cfg, folder)
    assert report["status"] == "PASS"
    assert s["rails"][0]["fit_both"]
    assert len(s["rails"][0]["opposite_probes"]) == 31
    rows = report["rails"]["Cowl"]["stations"]
    assert all(("observed_primary" in q) == (q["role"] == "fit") for q in rows)
    cfg.update(datum_mm=[0, 12, 0], datum_source="wrong")
    report, _ = reconstruct(cfg, folder)
    assert any(e["code"] == "DRAWING_ASYMMETRY" for e in report["issues"])


@pytest.mark.parametrize("a,b", [("end", "start"), ("start", "end"), ("start", "start"), ("end", "end")])
def test_reversed_joint(a, b):
    from drawings import shared_direction
    from curve_math import fit

    def rail(k, ts):
        return dict(id=k, marks=[dict(xyz=[x, x * x, 0.8]) for x in ts])

    x = np.linspace(0, 0.16, 12)
    lo = rail("L", -x[::-1] if a == "end" else -x)
    hi = rail("H", x if b == "start" else x[::-1])
    spec = dict(rails=[lo, hi])
    issues = []
    shared_direction(spec, dict(type="tangent", a="L:" + a, b="H:" + b), issues)
    assert not issues
    tangents = []
    for r, side in [(lo, a), (hi, b)]:
        c, _ = fit([q["xyz"] for q in r["marks"]], 0.001, directions=r["directions"])
        if side == "end":
            c = c[::-1]
        t = c[1] - c[0]
        tangents.append(t / np.linalg.norm(t))
    assert np.linalg.norm(tangents[0] + tangents[1]) < 1.0e-9
    lo["marks"][0 if a == "start" else -1]["xyz"][2] += 0.002
    lo.pop("directions")
    hi.pop("directions")
    shared_direction(spec, dict(type="tangent", a="L:" + a, b="H:" + b), issues)
    assert issues[0]["code"] == "NO_SHARED_STATION"
