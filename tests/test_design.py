"""The written reading of a car, depth conflicts between lines, hollow panels and small blemishes."""

from pathlib import Path
import json, sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import blemish, cage, design
import shell_net as net


def reading(**kw):
    return dict(
        dict(vehicle="Bench", body="two box", theme="A calm box with one strong ridge",
             volumes=dict(body="tub", glass="sits inside", wheels="round"),
             lines={"Ridge": dict(kind="bone", rank=1, why="the gesture", starts="lamp", ends="fades")},
             forms={"*": dict(form="convex", why="stretched skin")}), **kw)  # fmt: skip


def test_reading_must_be_complete(tmp_path):
    p = tmp_path / "design.json"
    p.write_text(json.dumps(reading()), encoding="utf8")
    assert design.load(p)["vehicle"] == "Bench"
    for bad in (
        reading(theme="nice car"),
        reading(volumes=dict(body="tub")),
        reading(lines={"Ridge": dict(kind="bone", rank=1, why="the gesture")}),
        reading(lines={"Ridge": dict(kind="line", rank=1, why="x")}),
        reading(forms={"Door": dict(form="round", why="x")}),
    ):
        p.write_text(json.dumps(bad), encoding="utf8")
        with pytest.raises(ValueError):
            design.load(p)


def line(a, b, n=40):
    return net.Path("x", np.linspace(a, b, n))


def test_lines_that_miss_in_depth():
    c = dict(A=line([0, 850, 900], [1000, 850, 1000]), B=line([0, 822, 1000], [1000, 822, 900]))
    found = design.crossings(c, dict(A="soft_roll", B="soft_roll"))
    assert found[0]["curves"] == ["A", "B"] and abs(found[0]["gap_mm"] - 28) < 0.5 and found[0]["view"] == "y"
    c["B"] = line([0, 848, 1000], [1000, 848, 900])
    assert not design.crossings(c, dict(A="soft_roll", B="soft_roll"))


def test_proportions():
    c = dict(belt=line([-800, 780, 1000], [1200, 780, 1100]), rail=line([-300, 600, 1500], [1100, 600, 1500]),
             sill=line([-900, 830, 300], [900, 830, 300]), glass=line([-1000, 0, 1100], [-400, 0, 1500]))  # fmt: skip
    m = design.proportions(dict(front_hub=[-1300, 330], rear_hub=[1300, 330], wheel_mm=650,
                                lines=dict(belt="belt", roof_rail="rail", sill="sill", screen="glass")), c)  # fmt: skip
    assert m["wheelbase_in_wheels"] == pytest.approx(4) and m["dash_to_axle"] == pytest.approx(300 / 2600)
    assert 20 < m["tumblehome_deg"] < 24 and 0.3 < m["glass_share"] < 0.42 and 33 < m["screen_rake_deg"] < 34.5


def plate(bulge):
    n = 5
    x, z = np.meshgrid(np.linspace(0, 1000, n), np.linspace(0, 600, n))
    u, v = x / 1000, z / 600
    y = 800 + bulge * 16 * u * (1 - u) * v * (1 - v)
    return np.stack([x, y, z], -1).reshape(-1, 3), np.arange(n * n).reshape(n, n)


def test_hollow_panel_is_named():
    out = np.tile([0, 1.0, 0], (25, 1))
    forms = {"Door*": dict(form="convex", why="x")}
    p, g = plate(-12)
    r = design.dents(forms, None, {"DoorLower": (4, 4, g)}, p, out)
    assert r[0]["panel"] == "DoorLower" and r[0]["against_mm"] > 8
    p, g = plate(12)
    assert not design.dents(forms, None, {"DoorLower": (4, 4, g)}, p, out)


def test_wavy_line_and_pinched_quad():
    x = np.arange(9) * 80.0
    calm = np.stack([x, np.full(9, 800.0), 20 * np.sin(x / 300)], 1)
    shaky = np.stack([x, np.full(9, 800.0), 9.0 * (np.arange(9) % 2)], 1)
    pairs = [(i, i + 1) for i in range(8)]
    assert not blemish.waves(dict(Belt=pairs), calm) and blemish.waves(dict(Belt=pairs), shaky)
    pts = np.array([[0, 0, 0], [100, 0, 0], [130, 0, 8], [100, 0, 16.0]])
    assert blemish.bad_quads(pts, np.array([[0, 1, 2, 3]]), np.array(["Corner"]))[0]["kind"] == "pinched quad"


def test_points_gather_where_the_line_bends():
    t = np.linspace(0, np.pi / 2, 60)
    p = np.vstack([np.c_[np.linspace(-900, 0, 60), np.zeros(60), np.full(60, 100.0)],
                   np.c_[100 * np.sin(t), np.zeros(60), 100 * np.cos(t)][1:]])  # fmt: skip
    c = net.Path("L", p)
    need, at, load = cage.rhythm(c, 0, 1, 3, 420)
    assert 3 < need < 9
    assert np.interp(0.5, load, at) > 0.75


def test_hidden_corner_is_reported():
    def side(*q):
        return [dict(path=net.Path("s", np.array([a, b], float)), a=0.0, b=1.0) for a, b in zip(q[:-1], q[1:])]

    good = dict(id="ok", sides=[side([0, 0, 0], [100, 0, 0]), side([100, 0, 0], [100, 0, 100]),
                                side([100, 0, 100], [0, 0, 100]), side([0, 0, 100], [0, 0, 0])])  # fmt: skip
    tip = dict(id="tip", sides=[side([0, 0, 0], [50, 0, 60], [100, 0, 0]), *good["sides"][1:]])
    assert not cage.corner_faults([good])
    assert [r[0] for r in cage.corner_faults([tip])] == ["tip"]
