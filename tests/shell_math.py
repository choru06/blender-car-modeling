"""Exercise numerical fields on a fixed analytic ellipsoid only, with no approval artifacts."""

from pathlib import Path
import sys, bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"))
import numpy as np
from bodyfit import solve
from quality import read, write

source, out, optic = map(Path, sys.argv[sys.argv.index("--") + 1 :])
obj = bpy.context.scene.objects["Check skin"]
assert bpy.app.background and obj.get("test_ellipsoid") and len(bpy.context.scene.objects) == 1
assert len(obj.data.vertices) == 1736 and len(obj.data.polygons) == 1734
case = read(source / "check.json")
healthy = source.name == "Damaged"
assert healthy or source.name == "Dimple"
out.mkdir(parents=True, exist_ok=False)
before = np.array([v.co[:] for v in obj.data.vertices])


def check_trial(label, spec, where):
    report = solve(obj, spec, where)
    write(out / (label + ".json"), report)
    assert np.array_equal(np.array([v.co[:] for v in obj.data.vertices]), before)
    return report


study = read(optic / "optical.json")
optical = check_trial("optical_only", study, optic)
assert "BODY_NO_DEPTH" in {a["code"] for a in optical["issues"]}
both = check_trial(
    "independent_depth", dict(study, probes=[p for p in case["probes"] if p["role"] == "check"]), optic
)
assert both["coefficients_mm"] == optical["coefficients_mm"]
if healthy:
    assert both["status"] == "PASS", both["issues"]
    original = check_trial("spatial", case, source)
    assert original["status"] == "PASS" and np.max(abs(original["normalized_hold_after"])) < 0.1
    limited = check_trial("limited", dict(case, max_move_mm=8.0), source)
    assert "BODY_MOVE_LIMIT" in {a["code"] for a in limited["issues"]}
    case["probes"][6]["target_mm"][2] += 12
    shifted = check_trial("shifted", case, source)
    assert shifted["coefficients_mm"] == original["coefficients_mm"]
    assert "BODY_CHECK_REGRESSION" in {a["code"] for a in shifted["issues"]}
else:
    assert np.max(abs(optical["normalized_hold_after"])) < 0.3
    assert "PROFILE_ERROR" in {a["code"] for a in both["issues"]}
print("Analytic body tests passed", source.name)
