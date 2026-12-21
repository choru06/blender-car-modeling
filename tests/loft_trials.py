import numpy as np
from pathlib import Path
import sys, bpy, copy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"))
from quality import write, read
from loft import run

out = Path(sys.argv[-1])
assert bpy.app.background and not bpy.data.filepath
out.mkdir()


def target(u, v):
    return [
        1360 * (u - 0.5),
        800 * (v - 0.5),
        850 - 150 * (u - 0.5) ** 2 - 110 * (v - 0.5) ** 2 + 10 * (u - 0.5) * (v - 0.5),
    ]


cfg = dict(
    object="Test Crown",
    smooth_mm=1.8,
    base_mm=3.2,
    separation_mm=3.5,
    probe_mm=3.0,
    budgets=[[3, 4], [5, 8], [9, 13], [13, 21], [21, 33]],
    guides=[
        dict(v=v, points_mm=[target(u, v) for u in np.linspace(0, 1, 29)]) for v in np.linspace(0, 1, 7)
    ],
    checks_mm=[target(u, v) for u in [0.05, 0.4, 0.74, 0.95] for v in [0.07, 0.44, 0.75, 0.93]],
)
cfg["ribs"] = [
    dict(
        id="section" + str(i),
        role="check",
        basis="fixture",
        sigma_mm=0.05,
        out=[0, 0, 1],
        u=u,
        samples=[dict(v=v, xyz_mm=target(u, v)) for v in np.linspace(1 / 12, 11 / 12, 6)],
    )
    for i, u in enumerate((0.18, 0.5, 0.82))
]
cfg["profile_limits"] = dict(sag_mm=1.0, base_sag_mm=2.0, position_mm=2.0)


def run_one(name, spec):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    run(spec, out / (name + ".json"), out / (name + ".blend"))
    r = read(out / (name + ".json"))
    print(
        name,
        [
            (s["shape"], s["status"], [i["code"] for i in s["issues"]], s["base"]["mm"]["maximum"])
            for s in r["attempts"]
        ],
    )
    return r


write(out / "example.json", cfg)
r = run_one("good", cfg)
assert r["status"] == "PASS" and len(r["attempts"]) > 1
assert (out / "good.blend").exists()
assert run_one("badCage", dict(cfg, base_mm=0.01))["status"] == "FAIL"
assert run_one("missing", dict(cfg, checks_mm=[], ribs=[]))["status"] == "REVIEW"
assert run_one("missed", dict(cfg, checks_mm=[[100, 0, 815]]))["status"] == "FAIL"
q = copy.deepcopy(cfg)
q["guides"][3]["reverse"] = True
try:
    run_one("twist", q)
except ValueError as err:
    assert "reversed" in str(err)
else:
    raise AssertionError("Reversed guide not caught")
print("Loft tests pass")
