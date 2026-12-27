"""Pointwise evidence, disappearing scans and independent package bounds on tiny real panels."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import body_sketch as body
import shape
import shape_warp as warp
from car_tools import grid
from quality import read, write

D = dict(length=4000, width=1800, height=1500, wheelbase=2400, front=800,
         diameter=600, section=200, track=[1500, 1400])


def sheet(name, x, h, low=200):
    p, q = grid([[[a, 400, low] for a in x], [[a, 400, z] for a, z in zip(x, h)]], [0, 1, 0])
    return body.Part(name, "flank", "paint", name + " assembly", p, q)


def job(tmp, name, panels, views, previous=None, **opts):
    source = tmp / (name + ".json")
    dst = tmp / name
    dst.mkdir()
    np.savez(dst / "source.npz", **body.pack(panels))
    write(source, dict(geometry=name + "/source.npz", preview=False, **views, **opts))
    return shape.run(source, dst, None, previous=tmp / previous if previous else None)


def view(x, y, role="guide", tol=15):
    return dict(ortho="side", size=[1000, 450], origin=[500, 400], px_per_m=200, use=role,
                features={"rim": dict(edge="up", mark=[[500 + a / 5, z] for a, z in zip(x, y)], per_1000=tol)})


def test_lost_and_newly_measured_cannot_cancel(tmp_path):
    v = dict(dimensions=D, views=dict(side=view([-300, 0, 300], [200]*3)))
    job(tmp_path, "one", [sheet("Hood", [-400, 100], [1000]*2)], v)
    r = job(tmp_path, "two", [sheet("Hood", [-100, 400], [1000]*2)], v, "one")
    change, = r["changes"]
    assert change["new_misses"] == 0 and change["paired"] == 1
    assert change["lost"] == [0] and change["gained"] == [2]
    assert change["lost_target"] == [440, 200]
    issue, = [a for a in r["issues"] if a["code"] == "FORM_REGRESSION"]
    assert "support_part" not in issue and issue["index"] == 0
    assert r["features"][0]["errors_per_1000"] == [None, 0, 0]


def test_lone_regression_behind_a_better_p95_and_worse_part_is_not_peak(tmp_path):
    x = np.arange(-300, 301, 20)
    target = np.full(len(x), 200.0)
    start = np.full(len(x), 970.0)
    new = np.full(len(x), 1000.0)
    start[-1] = new[-1] = 935
    start[5] = 1000
    new[5] = 950
    v = dict(dimensions=D, views=dict(side=view(x.tolist(), target.tolist(), role="check")))
    def run(label, heights, previous=None):
        return job(tmp_path, label, [sheet("Arch", x[:14], heights[:14]),
                                    sheet("Cowl", x[13:], heights[13:])], v, previous)
    run("old", start)
    proposal = run("new", new, "old")
    assert proposal["changes"][0]["p95_change"] < 0
    assert proposal["features"][0]["support_part"] == "Cowl"
    bad, = [i for i in proposal["issues"] if i["code"] == "FORM_REGRESSION"]
    assert bad["index"] == 5 and bad["sense"] == "up"
    assert bad["support_part"] == "Arch" and bad["support_owner"] == "Arch assembly"
    assert bad["increase"] == 10
    assert bad["near_mm"] == [-200, 400, 950]
    assert any("@ Arch" in line for line in proposal["brief"]["first"])


def test_legacy_report_has_no_invented_pairing(tmp_path):
    v = dict(dimensions=D, views=dict(side=view([0], [200])))
    before = job(tmp_path, "old", [sheet("Roof", [-400, 400], [1000]*2)], v)
    del before["features"][0]["errors_per_1000"]
    (tmp_path / "legacy").mkdir()
    write(tmp_path / "legacy/report.json", before)
    new = job(tmp_path, "new", [sheet("Roof", [-400, 400], [900]*2)], v, "legacy")
    assert new["changes"][0]["paired"] is None
    assert "FORM_REGRESSION" in {i["code"] for i in new["issues"]}


def test_local_bound_holds_only_the_offending_z_control_on_same_axis(tmp_path):
    # The roof is already above nominal. The other independent Z request must still work.
    write(tmp_path / "ref.json", dict(dimensions=D, views=dict(side=view([-500, 500], [92, 190]))))
    panels = [sheet("Roof", [-550, -500, -450], [1510]*3),
              sheet("Hood", [450, 500, 550], [1000]*3)]
    moves = [dict(name=n, at=[x, 400, z], axis="Z", max_mm=70, radius=[400]*3)
             for n, x, z in (("A", -500, 1510), ("B", 500, 1000))]
    job_data = dict(reference="ref.json")
    r = job(tmp_path, "trial", panels, job_data, moves=moves, envelope=dict(tol_mm=2))
    assert r["status"] == "FAIL" and "FORM_ENVELOPE" in {i["code"] for i in r["issues"]}
    assert r["envelope"]["blocked_controls"] == {"roof": ["A"]}
    assert r["envelope"]["extents_mm"]["roof"] == 1510
    field = read(tmp_path / "trial/moves.json")
    assert field["controls"][0]["applied_mm"] == 0 and field["controls"][1]["applied_mm"] > 45
    with np.load(tmp_path / "trial/geometry.npz") as z:
        np.testing.assert_allclose(z["points"], warp.apply(body.pack(panels)["points"], field))
    with pytest.raises(ValueError, match="inconsistent"):
        job(tmp_path, "changed", panels, job_data, dimensions=dict(D, height=1560))
