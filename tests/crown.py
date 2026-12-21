"""Two exact boundary rails are consistent with many different interiors."""

from pathlib import Path
import sys, bpy, copy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"))
from quality import write, read
from loft import run
from stations import boundary_plan

out = Path(sys.argv[-1])
assert not bpy.data.filepath and bpy.app.background
out.mkdir()


def shape(u, v, sign=1):
    return [1000 * u, 400 * v, 710 + 2.8 * sign * np.sin(np.pi * u) * 4 * v * (1 - v)]


def section(u, role, sign=1):
    return dict(
        id=role + str(u),
        role=role,
        u=u,
        basis="fixture",
        sigma_mm=0.05,
        out=[0, 0, 1],
        samples=[dict(v=v, xyz_mm=shape(u, v, sign)) for v in (0.25, 0.5, 0.75)],
    )


cfg = dict(
    object="Shallow Crown",
    smooth_mm=0.55,
    base_mm=0.74,
    separation_mm=0.8,
    level=2,
    profile_limits=dict(sag_mm=0.27, base_sag_mm=0.54, max_blind_fraction=0.28),
    budgets=[[3, 5], [5, 7], [7, 11], [9, 15], [13, 21], [17, 33]],
    landmark_order=["handle"],
    guides=[
        dict(
            v=0,
            points_mm=[shape(x, 0) for x in [0, 0.05, 0.2, 0.5, 0.56, 0.8, 1]],
            landmarks={"handle": {"index": 3}},
        ),
        dict(
            v=1,
            points_mm=[
                shape(x, 1)
                for x in [1, 0.94, 0.88, 0.85, 0.8, 0.73, 0.67, 0.6, 0.5, 0.4, 0.28, 0.15, 0.10, 0]
            ],
            landmarks={"handle": {"index": 8}},
            reverse=True,
        ),
    ],
    ribs=[section(x, "fit") for x in (0.25, 0.50, 0.75)]
    + [section(x, "check") for x in (0.125, 0.375, 0.625, 0.875)],
)
write(out / "crown.json", cfg)


def run_test(name, s, expected):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    run(s, out / (name + ".json"), out / (name + ".blend"))
    data = read(out / (name + ".json"))
    codes = set(i["code"] for i in data["issues"])
    r = data["attempts"][-1]
    print(name, data["status"], codes, r["station_plan"]["source_counts"])
    assert not (out / (name + ".blend")).exists() if expected else data["status"] == "PASS"
    if expected:
        assert expected in codes, (expected, codes)
    return data


good = run_test("positive", cfg, None)
fit = good["attempts"][-1]
assert fit["station_plan"]["source_counts"] == [7, 14]
assert len(fit["ribs"]["samples"]) == 21
run_test("no_crown", dict(cfg, ribs=cfg["ribs"][3:]), "CROWN_LOST")
bad = copy.deepcopy(cfg)
bad["ribs"][:3] = [section(x, "fit", -1) for x in (0.25, 0.5, 0.75)]
run_test("opposite", bad, "CURVATURE_SIGN")
bad = copy.deepcopy(cfg)
for r in bad["ribs"]:
    r["sigma_mm"] = 2
run_test("too_noisy", bad, "RIB_UNRESOLVED")
run_test("blind", dict(cfg, ribs=cfg["ribs"][:4]), "RIB_BLIND_BAND")
bad = copy.deepcopy(cfg)
del bad["guides"][0]["landmarks"]
try:
    run_test("missing_mark", bad, None)
except ValueError as e:
    assert "landmarks" in str(e)
else:
    raise AssertionError("Missing semantic station accepted")
p = boundary_plan(
    dict(
        landmark_order=["door"],
        boundaries=[
            dict(vertices=list(range(7)), landmarks=dict(door=3)),
            dict(vertices=list(range(14)), landmarks=dict(door=5)),
        ],
    )
)
assert p["target_edges"].tolist() == [5, 8] and p["required_splits"].tolist() == [[2, 5], [0, 0]]
write(out / "plan.json", p)
print("All inter-rail tests passed")
