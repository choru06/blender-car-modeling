"""Name the wrong click, not the innocent curve. Refuse to guess when three photos cannot tell."""

from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
from click_votes import odd_view, tracks, triage
from photo_data import fold
from quality import project, projection


def camera(eye):
    eye = np.array(eye, float)
    back = eye / np.linalg.norm(eye)
    right = np.cross([0, 0, 1], back)
    right /= np.linalg.norm(right)
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = np.column_stack([right, np.cross(back, right), back]), eye
    return projection(dict(width=1600, height=1000, f_px=1900.0, matrix_world=M.tolist()))


EYES = dict(A=(-7, -5, 2), B=(-3, -8, 1.5), C=(6, -6, 2), D=(-8, -2, 2.5), E=(1, -9, 3))
P = fold({k: camera(v) for k, v in EYES.items()})
X = np.array([-0.8, -0.85, 0.7])


def marks(views, seed=0):
    rng = np.random.default_rng(seed)
    return {k: project(P[k], X) + rng.normal(0, 0.7, 2) for k in views}


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("wrong", "ABCDE")
def test_names_the_odd_photo(wrong, seed):
    obs = marks("ABCDE", seed)
    assert odd_view(P, obs, 5) is None
    obs[wrong] = obs[wrong] + np.array([31, -24]) * (1 if seed % 2 else -1)
    status, view, px = odd_view(P, obs, 5)
    assert (status, view) == ("click", wrong) and px > 20


def test_three_photos_are_not_enough():
    obs = marks("ABC")
    obs["B"] = obs["B"] + [40, 25]
    assert odd_view(P, obs, 5)[0] == "unclear"
    assert odd_view(P, marks("AB"), 5) is None
    issues = []
    tracks(P, dict(corner=dict(observations=obs), good=dict(observations=marks("ABCD"))), issues)
    assert [(i["code"], i["where"]) for i in issues] == [("TRACK_DISAGREES", "corner")]


def rows(errors, curve="Door", view="K"):
    base = {f"{view}/n{i}": dict(view=view, curve="Other", error_px=1.5) for i in range(12)}
    return {**base, **{f"{view}/{i}": dict(view=view, curve=curve, error_px=e) for i, e in enumerate(errors)}}


def test_click_or_curve():
    issues = []
    assert triage(rows([1, 2, 1.2, 40]), issues) == {"K/3": "click"}
    assert issues[0]["code"] == "CLICK_SUSPECT"
    issues = []
    assert set(triage(rows([30, 38, 41, 2]), issues).values()) == {"curve"}
    assert {i["code"] for i in issues} == {"CURVE_SUSPECT"}
    assert set(triage(rows([40]), []).values()) == {"unknown"}
    assert triage(rows([1, 2, 1.1, 3.5]), []) == {}
