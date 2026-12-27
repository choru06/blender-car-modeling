"""Exercise the held-view decision with controlled readings and the real two-pass fit."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import pull


def run_pull(tmp_path, monkeypatch, *, dark=1.0, step=1.0, stay=("Gap",), photos=4, unseen=3, observed=4, disputed=False):
    x = np.arange(-40.0, 41, 4)
    lines = {name: np.c_[x, x * 0 + 800, x * 0 + z] for name, z in (("Gap", 500), ("Ledge", 650))}
    nodes = dict(zip("abcd", [p for line in lines.values() for p in line[[0, -1]]]))
    panels = {"Lower": ["Gap: a > b"], "Upper": ["Ledge: c > d"]}
    pull.write(tmp_path / "lines.json", lines)
    pull.write(tmp_path / "nodes.json", nodes)
    pull.write(tmp_path / "live.json", dict(lines="lines.json", nodes=nodes, panels=panels))
    cameras = {f"P{j}": {} for j in range(photos)}
    pull.write(tmp_path / "cams.json", cameras)
    asked = dict(body=tmp_path, cameras=tmp_path / "cams.json", images={v: v for v in cameras})
    pull.write(tmp_path / "report.json", dict(asked=asked, lines=[]))
    spec = dict(plan="live.json", witness=".", kinds=dict(Gap="dark", Ledge="step"), stay=stay,
                cameras_stay=True, outline=False, unseen=unseen)
    pull.write(tmp_path / "pull.json", spec)

    points = np.vstack(list(lines.values()))
    # Give both witness readers the same +Y faces, centred on the observations.
    tile = np.array([[-2, 0, -2], [-2, 0, 2], [2, 0, 2], [2, 0, -2]])
    np.savez(tmp_path / "finished.npz", points=(points[:, None] + tile).reshape(-1, 3),
             quads=np.arange(len(points) * 4).reshape(-1, 4), kind=np.zeros(len(points), np.int8),
             panel=np.repeat(list(panels), len(x)))
    monkeypatch.setattr(pull.cv, "imread", lambda _: None)
    monkeypatch.setattr(pull.witness, "Look", lambda *args: SimpleNamespace(e=SimpleNamespace(c=np.zeros(9), size=(64, 64))))
    row = dict(k=np.arange(len(x)), Jb=np.ones_like(x), Jn=np.zeros_like(x), cam=np.zeros((len(x), 7)),
               px=np.full_like(x, 2.), w=np.full_like(x, 0.3))
    obs = [dict(row, photo=j, line=n, much=np.full_like(x, strength))
           for n, strength in (("Gap", dark), ("Ledge", step)) if strength is not None
           for j in range(min(photos, observed))]
    if disputed:  # The strongest joint photo sees the gap on the opposite side.
        obs[0].update(px=-row["px"], w=1.1 * row["w"])
    def gather(eyes, lines, kinds, centres, normals, reach, *, gaps, own, twins):
        np.testing.assert_allclose(centres, points)
        np.testing.assert_array_equal(own, np.repeat(list(panels), len(x)))
        return obs

    monkeypatch.setattr(pull, "gather", gather)
    dst = tmp_path / "out"
    dst.mkdir()
    pull.run(tmp_path / "pull.json", dst)
    return pull.read(dst / "report.json")


@pytest.mark.parametrize("dark", [1.0, None])
def test_edges_can_improve_with_stalled_or_unreadable_joints(tmp_path, monkeypatch, dark):
    r = run_pull(tmp_path, monkeypatch, dark=dark)
    brief = r["brief"]
    assert r["status"] == "PASS" and brief["held_views"] == 3
    assert brief["layout_checked"] is None
    for view in brief["unseen"]:
        before, after = view["edges"]
        assert after["mm"] < 0.95 * before["mm"]
        if dark is None:
            assert view["before"] is view["after"] is None
            assert brief["not_used"] == {"Gap": None}
        else:
            assert view["after"]["mm"] > 0.95 * view["before"]["mm"]


@pytest.mark.parametrize("options", [dict(stay=["*"]), dict(step=0.08)])
def test_neither_measured_kind_improves(tmp_path, monkeypatch, options):
    r = run_pull(tmp_path, monkeypatch, **options)
    assert r["brief"]["held_views"] == 3
    assert r["status"] == "FAIL" and [i["code"] for i in r["issues"]] == ["NOT_BETTER_UNSEEN"]


def test_disputed_joint_is_reported_and_edges_refit(tmp_path, monkeypatch):
    r = run_pull(tmp_path, monkeypatch, disputed=True, unseen=1, stay=[])
    assert r["status"] == "PASS" and r["brief"]["held_views"] == 1
    lost, = r["brief"]["astray"]
    assert lost["line"] == "Gap" and lost["after_mm"] > lost["before_mm"]
    assert r["lines"]["Gap"]["kind"] is None and r["lines"]["Gap"]["photos_disagree_mm"] is not None
    assert r["lines"]["Ledge"]["kind"] == "step"


def test_only_photos_with_readings_are_held(tmp_path, monkeypatch):
    r = run_pull(tmp_path, monkeypatch, observed=2, unseen=4)
    assert r["status"] == "PASS" and r["brief"]["held_views"] == 2
    assert {u["photo"] for u in r["brief"]["unseen"]} == {"P0", "P1"}


@pytest.mark.parametrize("options", [dict(photos=3), dict(dark=0.15, step=0.08), dict(observed=0), dict(observed=1)])
def test_no_comparison_is_review(tmp_path, monkeypatch, options):
    r = run_pull(tmp_path, monkeypatch, **options)
    assert r["brief"]["held_views"] == 0
    assert r["status"] == "REVIEW" and [i["code"] for i in r["issues"]] == ["NO_HELD_VIEW"]


def test_disabled_check_for_outline_fallback(tmp_path, monkeypatch):
    r = run_pull(tmp_path, monkeypatch, unseen=0, stay=["*"])
    assert r["status"] == "PASS" and not r["issues"]
    assert r["brief"]["held_views"] == 0 and not r["brief"]["unseen"]
