"""Combine checked drawing guides while preserving their measured local origins and observations."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
import numpy as np
from quality import array, check, file_id, read, write, flag, result, valid_name, summary
from qa_native import verify, label, coords
import rails


def inspect_source(item, root, issues):
    folder = (root / item["directory"]).resolve()
    src = folder / "controls.json"
    design = folder / "Guides.blend"
    spec = read(src)
    report = read(folder / "report.json")
    batch = item["id"]
    if report.get("stage") != "drawing_subdivision" or report.get("status") != "PASS":
        flag(
            issues, "SOURCE_REJECTED", batch, "Resolve measurement and native checks on this drawing set."
        )
        return None
    if item.get("score"):
        score = read(root / item["score"])
        if (
            score.get("status") != "PASS"
            or score.get("controls") != file_id(src)
            or score.get("trial") != file_id(design)
        ):
            flag(
                issues,
                "SCORE_STALE",
                batch,
                "Recheck the original reference against this exact saved file and controls.",
            )
            return None
    check(
        spec["source_hashes"] == report["source_hashes"] and spec["datum"] == report["datum"],
        "Stale plate registration",
    )
    offsets = array(item["expected_offset_mm"], (3,), "expected_offset_mm")
    if not np.allclose(offsets, spec["datum"]["offset_mm"], rtol=0, atol=0.0001):
        flag(
            issues,
            "ASSEMBLY_DATUM",
            batch,
            "Restore the measured local datum exactly once.",
            declared_mm=offsets,
            measured_mm=spec["datum"]["offset_mm"],
        )
        return None
    bpy.ops.wm.open_mainfile(filepath=str(design), load_ui=False, use_scripts=False)
    native = verify(spec)
    if native["status"] != "PASS":
        flag(
            issues,
            "SOURCE_CHANGED",
            batch,
            "Repair the saved drawing source before combining.",
            findings=native["issues"],
        )
        return None
    return spec


def assemble(cfg, root, dst):
    check(
        cfg["frame_source"] and 1 <= len(cfg["groups"]) <= 64,
        "Identify the shared frame and a finite set of groups",
    )
    issues = []
    world = dict(
        root=cfg.get("root", "Vehicle"),
        rails=[],
        views={},
        joints=[],
        synthetic=False,
        frame_source=cfg["frame_source"],
        registered_mirrors=[],
    )
    report = dict(
        scope="Checked drawing registration and assembly only",
        ready_for_panel_trial=False,
        issues=issues,
        sources={},
    )
    expected = {}
    budgets = []
    for group in cfg["groups"]:
        prefix = valid_name(group["id"])
        check(len(prefix) <= 18 and prefix not in report["sources"], "Use unique short group IDs")
        spec = inspect_source(group, root, issues)
        if spec is None:
            continue
        delta = array(spec["datum"]["offset_mm"], (3,), "source offset") / 1000
        shift = np.eye(4)
        shift[:3, 3] = -delta
        for k, P in spec["views"].items():
            world["views"][valid_name(prefix + "." + k)] = np.array(P) @ shift
        budgets.append([spec["tol_mm"], spec["max_px"], spec["limits"]["max_probe_mm"]])
        world["synthetic"] |= spec.get("synthetic", False)
        pairs = {}
        report["sources"][prefix] = dict(
            datum=spec["datum"], score_checked=bool(group.get("score")), rails=[]
        )
        for r in spec["rails"]:
            check(
                r.get("evidence") == "drawing",
                "Mixed camera and plate sources require independent alignment",
            )
            pairs[r["id"]] = {}
            for sign in [1, -1] if r["mirror"] else [1]:
                origin = label(r, sign)
                key = valid_name(prefix + "." + origin)
                check(key not in expected, "Duplicate guide name")
                pairs[r["id"]][sign] = key
                poles, closed = coords(bpy.context.scene.objects[origin])
                check(not closed, "Use open measured spans")
                expected[key] = np.stack(poles) + delta
                mirror = np.array([1, sign, 1])
                guide = dict(
                    r,
                    id=key,
                    mirror=False,
                    physical_y=0,
                    marks=[dict(xyz=np.array(p["xyz"]) * mirror + delta) for p in r["marks"]],
                    probes=np.array(r["probes"]) * mirror + delta,
                    group=prefix,
                )
                if "directions" in r:
                    guide["directions"] = {k: np.array(v) * mirror for k, v in r["directions"].items()}
                if sign < 0 and r.get("opposite_probes"):
                    guide["probes"] = np.array(r["opposite_probes"]) + delta
                guide.pop("opposite_probes", None)
                for who in ("observations", "probe_obs"):
                    guide[who] = [
                        {
                            prefix + "." + cam.removesuffix("~"): uv
                            for cam, uv in obs.items()
                            if cam.endswith("~") == (sign < 0)
                        }
                        for obs in r[who]
                    ]
                    check(
                        all(len(obs) >= 2 for obs in guide[who]),
                        "Incomplete independent drawings for " + key,
                    )
                world["rails"].append(guide)
                report["sources"][prefix]["rails"].append(key)
        for banks in pairs.values():
            if -1 in banks:
                world["registered_mirrors"].append(
                    dict(a=banks[1], b=banks[-1], mid_y_mm=delta[1] * 1000)
                )
        for j in spec.get("joints", []):
            for sign in (1, -1):
                row = dict(j)
                for end in ("a", "b"):
                    name, location = j[end].rsplit(":", 1)
                    if sign not in pairs[name]:
                        break
                    row[end] = pairs[name][sign] + ":" + location
                else:
                    world["joints"].append(row)
    if issues:
        report["status"] = result(issues)
        return report
    tol, px, probe = np.min(budgets, axis=0)
    world.update(tol_mm=tol, max_px=px, limits=dict(max_probe_mm=probe))
    # Mirror observations were independently re-evaluated in each local source.
    # Each bank becomes an explicit measured world-space guide in the assembly.
    write(dst / "controls.json", world)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    path = dst / "Guides.blend"
    rails.build(world, path, render=False)
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
    measured = verify(world)
    issues.extend(measured["issues"])
    issues.extend(read(path.with_suffix(".quality.json"))["organization"]["issues"])
    drift = {}
    for key, target in expected.items():
        poles, closed = coords(bpy.context.scene.objects[key])
        actual = np.stack(poles)
        if closed or target.shape != actual.shape:
            flag(issues, "ASSEMBLY_TOPOLOGY", key, "Preserve source control density and open endpoints.")
            continue
        error = np.linalg.norm(actual - target, axis=2) * 1000
        drift[key] = float(error.max())
        if drift[key] > 0.01:
            flag(
                issues,
                "ASSEMBLY_DRIFT",
                key,
                "Restoring the datum must leave all control points and handles unchanged.",
                mm=drift[key],
            )
    if drift:
        report["registration_error_mm"] = summary(list(drift.values()))
    report["rail_count"] = len(measured["rails"])
    report["status"] = result(issues)
    return report


if __name__ == "__main__":
    src, dst = map(Path, sys.argv[sys.argv.index("--") + 1 :])
    check(
        bpy.app.background and not bpy.data.filepath and not dst.exists(),
        "New background process required",
    )
    write(dst, assemble(read(src), src.parent, dst.parent))
