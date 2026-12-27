"""Signed relief, local support and false positive checks. No network or weights."""

from pathlib import Path
import sys
import json
import numpy as np
import pytest
from PIL import Image

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "blender-car-modeling/scripts"))
from car_tools import Skin, Shots, Cues, relief_profile
from quality import read, write, file_id
from relief_form import envelope, frame
from relief_check import run
from relief_reflection import _consensus, _score

T = np.linspace(-1, 1, 121)
BASE = 1016 + 37 * T - 49 * T * T
FORM = np.maximum(0, 1 - (T / 0.55) ** 2) ** 2


def job(path, request, tag="output"):
    source = path / (tag + ".json")
    write(source, request)
    dest = path / tag
    dest.mkdir()
    run(source, dest)
    return read(dest / "report.json")


@pytest.mark.parametrize("amount,expected", [(16, "raised"), (-16, "recessed")])
def test_crown_is_not_relief(amount, expected):
    z = BASE + amount * FORM
    for master in (None, BASE):
        s = relief_profile(z, reference=master, trace=True)
        assert s["chord"] > 0 and s["center"] == pytest.approx(amount)
        assert s["sign"] == expected
        assert relief_profile(z[::-1])["sign"] == expected
        assert relief_profile(z + 15000)["sign"] == expected
    assert relief_profile(BASE, reference=BASE)["sign"] == "flat"
    assert relief_profile(BASE)["sign"] == "unknown"


def test_conflicts_and_return_checks():
    z = BASE + FORM * 11
    assert relief_profile(z + 1, reference=BASE)["sign"] == "unknown"
    z[7] += 70
    assert relief_profile(z)["sign"] == "unknown"
    z[6] = np.nan
    assert relief_profile(z)["sign"] == "unknown"
    a = BASE.copy()
    a[60] += 15
    assert relief_profile(a)["sign"] == "unknown"
    assert relief_profile(a, reference=BASE)["sign"] == "unknown"
    assert relief_profile(BASE + FORM * T * 18)["sign"] == "mixed"
    assert relief_profile(BASE + np.sign(T) * 5)["sign"] == "mixed"
    assert relief_profile(BASE + (T >= 0) * 10)["sign"] == "unknown"
    with pytest.raises(ValueError):
        relief_profile(z, span=(0.9, 0.8))
    with pytest.raises(ValueError):
        relief_profile(z, minimum=-1)
    with pytest.raises(ValueError):
        relief_profile(z, stations=np.zeros(121))


def test_noisy_tilt_and_asymmetric_span():
    rng = np.random.default_rng(321)
    center = np.maximum(0, 1 - ((T - 0.18) / 0.35) ** 2) ** 3
    z = BASE + 0.10 * rng.normal(size=len(T)) - 6 * center
    assert relief_profile(z, span=(0.39, 0.79))["sign"] == "recessed"
    assert relief_profile(BASE + 0.025 * FORM)["sign"] == "unknown"
    assert relief_profile(BASE + FORM, span=(0.005, 0.9))["sign"] == "unknown"


def sheet(view="right", amount=-10):
    p = np.array([[100 * x, v, 1000 + amount * delta] for v in (150, 190) for x, delta in zip(T, FORM)])
    q = np.arange(120)
    f = np.vstack([np.c_[q, q + 1, q + 121], np.c_[q + 121, q + 1, q + 122]])
    if view != "top":
        from skin_cast import VIEWS

        i, j, k, s = VIEWS[view]
        p = p[:, np.argsort([i, j, k])]
        p[:, k] *= s
    return dict(points=p, tri=f)


@pytest.mark.parametrize("view", ["top", "left", "right", "front", "rear"])
def test_outward(view):
    a, b = [-100, 170], [100, 170]
    s = Skin(sheet(view), view)
    m = Skin(sheet(view, 0), view)
    assert s.relief(a, b, master=m)["center"] == pytest.approx(-10)
    assert s.relief(b, a)["sign"] == "recessed"
    assert s.relief(a, [180, 170])["sign"] == "unknown"
    with pytest.raises(ValueError):
        s.relief(
            a, b, master=Skin(sheet("left" if view != "left" else "top"), "left" if view != "left" else "top")
        )


def capture(path, amt):
    p = sheet("top", amt)
    np.savez(path, objects=json.dumps([{"name": "trial"}]), **{"0_" + k: v for k, v in p.items()})


def test_expected_never_changes_the_answer(tmp_path):
    capture(tmp_path / "nom.npz", 0)
    capture(tmp_path / "new.npz", 9)
    cut = dict(a=[-100, 165], b=[100, 165])
    spec = dict(
        body="new.npz", view="top", cuts=[cut, dict(a=[-100, 175], b=[100, 175])], expected="recessed"
    )
    r = job(tmp_path, spec)
    assert r["status"] == "REVIEW" and r["sign"] == "raised"
    spec["master"] = "nom.npz"
    r = job(tmp_path, spec, "ref")
    assert r["status"] == "FAIL" and r["issues"][0]["code"] == "REVERSED_RELIEF"
    assert r["brief"]["center_mm"] == pytest.approx(9)
    assert (tmp_path / "ref/section.svg").is_file()
    r = job(tmp_path, dict(spec, expected="raised"), "ok")
    assert r["status"] == "PASS"
    r = job(tmp_path, dict(spec, body="nom.npz"), "unchanged")
    assert r["status"] == "REVIEW" and r["sign"] == "flat"
    with pytest.raises(ValueError):
        job(tmp_path, dict(spec, centers=True), "invalid")


def camera(x):
    p = np.eye(4)
    p[:3, 3] = [x, 0.17, 2.0]
    return dict(width=1200, height=800, f_px=1290.0, matrix_world=p.tolist())


def ties(path, baseline=0.24, count=31):
    cams = {"a": camera(-baseline), "b": camera(baseline), "c": camera(0.12 * baseline)}
    write(path / "cameras.json", dict(cameras=cams))
    rig = Shots(cams)
    xyz = np.c_[T * 100, np.full_like(T, 170), 1000 - 10 * FORM]
    ids = np.linspace(0, len(T) - 1, count).astype(int) if count > 5 else [0, 10, 60, 110, 120]
    pts = [{k: rig.pixel(k, p).tolist() for k in cams} for p in xyz[ids]]
    return dict(rig="cameras.json", view="top", noise_px=0.12, ties=pts)


def test_registered_ties(tmp_path):
    spec = ties(tmp_path)
    res = job(tmp_path, spec)
    assert res["status"] == "ESTIMATE" and res["sign"] == "recessed"
    assert res["brief"]["center_mm"] == pytest.approx(-10)
    spec["ties"][12]["a"][1] += 23
    assert job(tmp_path, spec, "shifted")["sign"] == "unknown"


def test_sparse_ties_need_support(tmp_path):
    spec = ties(tmp_path, count=5)
    assert job(tmp_path, spec)["sign"] == "unknown"
    capture(tmp_path / "master.npz", 0.0)
    spec["master"] = "master.npz"
    assert job(tmp_path, spec, "known")["sign"] == "recessed"
    spec["noise_px"] = 3.0
    assert job(tmp_path, spec, "noisy")["sign"] == "unknown"


@pytest.mark.parametrize("b", [0.005, 0.0])
def test_weak_parallax(tmp_path, b):
    assert job(tmp_path, ties(tmp_path, b))["sign"] == "unknown"


def bundle(path, backend, depth, mask=False):
    path.mkdir()
    views = {}
    for i, amount in enumerate(depth):
        t = np.linspace(-1, 1, 201)
        inv = 1.3 + 0.10 * t - 0.12 * t * t + amount * np.maximum(0, 1 - (t / 0.55) ** 2) ** 2
        a = np.broadcast_to(inv, (27, len(t))).copy()
        ok = np.ones_like(a, dtype=bool)
        if mask:
            ok[:, 59] = False
        v = dict(relative_z=1 / a) if backend == "da3" else dict(disparity=10 + a)
        # Deliberately non-informative normals. Never count them as additional images.
        f = path / f"{i}.npz"
        np.savez(f, support=ok, normal=np.zeros((*a.shape, 3)), **v)
        views[str(i)] = dict(
            file=f.name,
            source_sha256="photo" + str(i),
            sha256=file_id(f),
            size_px=[201, 27],
            range=[0.5, 1.6] if backend == "da3" else [10.5, 11.6],
        )
    write(path / "report.json", dict(schema="photo-cues/1", backend=backend, views=views))


def test_photo_votes_and_disagreement(tmp_path):
    bundle(tmp_path / "a", "da3", [-0.075, -0.1, 0.092])
    bundle(tmp_path / "b", "v2", [-0.08, -0.08, 0.1])
    bundle(tmp_path / "c", "v2", [0.06, 0.07, 0.1])
    cuts = [dict(view=str(i), a=[0, 11], b=[200, 11]) for i in range(3)]
    request = dict(bundle="a", cross="b", cuts=cuts[:2])
    info = job(tmp_path, request)
    assert info["status"] == "ESTIMATE" and info["sign"] == "recessed"
    assert "center_mm" not in info["brief"] and info["unit"] == "view-range"
    for i, change in enumerate([dict(cuts=cuts[:1]), dict(cross="c"), dict(cuts=cuts)]):
        assert job(tmp_path, dict(request, **change), str(i))["sign"] == "unknown"
    with pytest.raises(ValueError):
        job(tmp_path, dict(request, cuts=[cuts[0]] * 2), "dup")
    with pytest.raises(ValueError):
        job(tmp_path, dict(request, cross="a"), "copy")
    assert Cues(tmp_path / "a").relief("0", [0, 12], [200, 12])["sign"] == "recessed"


def test_masked_or_short_image_section(tmp_path):
    bundle(tmp_path / "a", "da3", [0.08], mask=True)
    c = Cues(tmp_path / "a")
    assert c.relief("0", [0, 12], [200, 12])["sign"] == "unknown"
    assert c.relief("0", [80, 12], [92, 12])["sign"] == "unknown"


def test_footprint_and_reflection_scores():
    q = np.array([[0, 0], [0, 0.5], [1, 0], [0, 1.2]])
    w = envelope(q)
    assert w[0] == 1 and w[1] > 0.40 and not w[2:].any()
    with pytest.raises(ValueError):
        frame("right", [0, 2], [30, 40], 21)
    obs = np.arange(64.0)[:, None].repeat(3, 1)
    cells = np.arange(64)
    predict = lambda values: [obs + v for v in values]
    assert _score(predict([7, 1, 2, 8, 9]), obs, cells)["sign"] == "recessed"
    assert _score(predict([7, 9, 9, 3, 1]), obs, cells)["sign"] == "raised"
    assert _score(predict([1, 2, 3, 7, 9]), obs, cells)["sign"] == "unknown"
    a = dict(sign="raised", ray=[0.3, 0, 1])
    b = dict(sign="raised", ray=[-0.3, 0, 1])
    assert _consensus([a, b])[0] == "raised"
    assert _consensus([a, a])[0] == "unknown"
    assert _consensus([a, b, dict(sign="recessed")])[0] == "unknown"


def test_reflection_without_contrast_or_clean_support(tmp_path):
    capture(tmp_path / "master.npz", 0)
    cams = {"cam1": camera(-0.21), "cam2": camera(0.23)}
    # Tighter field of view gives enough image area across a flat 40 mm strip.
    for cam in cams.values():
        cam["f_px"] = 1920
    write(tmp_path / "rig.json", dict(cameras=cams, images={k: k + ".png" for k in cams}))
    for k, c in zip(cams, (83, 123)):
        Image.new("RGB", (1200, 800), (c, c, c)).save(tmp_path / (k + ".png"))
    request = dict(
        view="top",
        master="master.npz",
        rig="rig.json",
        probe=dict(center=[0, 170], radii=[36, 16], trial_mm=1.0),
    )
    r = job(tmp_path, request)
    assert r["status"] == "REVIEW" and r["sign"] == "unknown"
    assert all(row["reason"] == "little tonal variation" for row in r["sections"])
    Image.new("L", (1200, 800), 0).save(tmp_path / "mask.png")
    r = job(tmp_path, dict(request, masks={"cam1": "mask.png"}), "masked")
    assert "clean support" in r["sections"][0]["reason"]
    with pytest.raises(ValueError):
        job(tmp_path, dict(request, select=["cam2"] * 2), "repeat")
