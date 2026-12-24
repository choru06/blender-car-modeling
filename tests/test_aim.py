"""Cameras from a few named places, without any camera to start from. Nothing here needs Blender or a real photo."""

from pathlib import Path
import json, sys
import cv2 as cv
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import aim, tracer
from quality import project, projection

CAR = dict(length=4350, width=1800, height=1550, wheelbase=2650, front_overhang=850, tyre="215/50R18")
# view: from, height, lens (share of the width), distance in m, shift of the optical centre
STANDS = dict(Nose=(4, 6, 1.9, 8.5, 0), Left=(318, 5, 1.2, 6.5, 0), Side=(91, 3, 2.6, 13, 0), Tail=(222, 14, 1.5, 7.5, 0), Cut=(140, 6, 1.6, 8.0, 0.09))
FRONT = ("lamp_front_outer", "lamp_front_inner", "badge_front", "plate_front", "bumper_front_low", "screen_low", "screen_top")
REAR = ("lamp_rear_outer", "lamp_rear_inner", "badge_rear", "plate_rear", "bumper_rear_low", "rear_glass_low", "rear_glass_top")


def studio(folder, seed=3, shake=1.5):
    """A car that differs from the usual one, and clicks of an unsteady hand"""
    rng, car = np.random.default_rng(seed), aim.Car(CAR)
    P = {}
    for n in (*aim.EXACT, *aim.PLACES):
        m, s = car.place(n)
        P[n] = m + 0.8 * rng.normal(0, 1, 3) * s * [n not in aim.EXACT, m[1] > 0, not n.startswith("ground")]
    cams, clicks = {}, {}
    for v, (az, el, f, far, cut) in STANDS.items():
        R = aim.aimed(az, el, rng.normal(0, 1))
        t = np.r_[-(R @ [0, 0, 0.7])[:2], far]
        cams[v] = tracer.unpack(np.r_[Rotation.from_matrix(R).as_rotvec(), t, np.log(f), cut, -cut / 2], (1500, 1000))
        eye, clicks[v] = -R.T @ t * 1000, {}
        for n, X in P.items():
            for s in (1, -1) if X[1] > 1 else (0,):
                Y = X * [1, s or 1, 1]
                look = (Y - eye) / np.linalg.norm(Y - eye)
                face = np.array([-1, 0.2 * s, 0]) if n in FRONT else np.array([1, 0.2 * s, 0]) if n in REAR else np.array([0, s, 0])
                uv = project(projection(cams[v]), Y[None] / 1000)[0]
                if look @ face < -0.2 and (uv > 5).all() and (uv < [1495, 995]).all():
                    clicks[v][f"{n} " + {1: "right", -1: "left", 0: "middle"}[s]] = (uv + rng.normal(0, shake, 2)).tolist()
        cv.imwrite(str(folder / f"{v}.png"), np.full((1000, 1500, 3), 128, np.uint8))
    return cams, clicks


def off(a, b):
    X = np.array([[x, y, z] for x in np.linspace(-1.9, 1.9, 6) for y in (-0.8, 0, 0.8) for z in (0.2, 0.8, 1.4)])
    return float(np.median(np.linalg.norm(project(projection(a), X) - project(projection(b), X), axis=1)) / 1.5)


def go(folder, clicks, **more):
    (folder / "aim.json").write_text(json.dumps(dict(images={v: v + ".png" for v in clicks}, car=CAR, clicks=clicks, **more)))
    out = folder / "out"
    out.mkdir()
    r = aim.run(folder / "aim.json", out)
    return r, json.loads((out / "request.json").read_text())["cameras"]


def test_all_cameras_from_nothing(tmp_path):
    cams, clicks = studio(tmp_path)
    assert not any(k.startswith(("hub", "ground")) for k in clicks["Nose"]), "the nose shows no wheel at all"
    r, got = go(tmp_path, clicks, views=dict(Cut=dict(cropped=True)))
    e = {v: off(got[v], cams[v]) for v in cams}
    assert max(e.values()) < 8 and np.median(list(e.values())) < 6, e
    assert not [i for i in r["issues"] if i["severity"] == "FAIL"] and not r["misread"], r["issues"]
    assert abs(r["views"]["Side"]["seen_from_deg"] - 91) < 5
    assert all((tmp_path / f"out/aim-{v}.jpg").stat().st_size > 5000 for v in cams)
    # what trace gets can be read by trace
    start = json.loads((tmp_path / "out/trace-start.json").read_text())
    net = tracer.Net(start, tmp_path / "out")
    assert len(net.marks) > 25 and len(net.facts) >= 8
    miss = [np.linalg.norm(net.seen(dict(v=k), (net.pts[i] * [1, s or 1, 1])[None], net.c[k], net.near[k])[0] - uv) for i, k, s, uv in net.marks]
    assert np.median(miss) < 4, "sides mean the same in both tools"


def test_mixed_up_sides_are_found_before_clicks_are_thrown_out(tmp_path):
    cams, clicks = studio(tmp_path)
    other = dict(left="right", right="left", middle="middle")
    clicks["Tail"] = {k.split()[0] + " " + other[k.split()[1]]: uv for k, uv in clicks["Tail"].items()}
    r, got = go(tmp_path, clicks)
    assert [i["where"] for i in r["issues"] if i["code"] == "SIDES_SWAPPED"] == ["Tail"], r["issues"]
    assert off(got["Tail"], cams["Tail"]) < 8 and len(r["misread"]) == 0


def test_one_misread_click_is_named(tmp_path):
    cams, clicks = studio(tmp_path)
    clicks["Left"]["mirror left"][0] += 110
    r, got = go(tmp_path, clicks)
    assert [(m["view"], m["point"]) for m in r["misread"]] == [("Left", "mirror left")]
    assert off(got["Left"], cams["Left"]) < 8


def test_says_what_is_missing(tmp_path):
    cams, clicks = studio(tmp_path)
    few = dict(clicks, Tail=dict(list(clicks["Tail"].items())[:2]))
    r, got = go(tmp_path, few)
    assert "Tail" not in got and [i["where"] for i in r["issues"] if i["code"] == "TOO_FEW_POINTS"] == ["Tail"] and r["status"] == "FAIL"
    for bad, word in (({"P": {"mirror": [1, 2]}}, "not in images"), ({"Nose": {"mirror": [1, 2]}}, "which side")):
        (tmp_path / "bad.json").write_text(json.dumps(dict(images=dict(Nose="Nose.png"), car=CAR, clicks=bad)))
        with pytest.raises(ValueError, match=word):
            aim.run(tmp_path / "bad.json", tmp_path)
