"""Evidence-first photo-guided 3D rail build. Exit 2 = held back, 1 = malformed or failed run."""

from pathlib import Path
import argparse
import sys
import subprocess
import shutil
import traceback
import copy


from quality import read, write, flag, check, result, file_id
from photo_data import prepare
from calibration import calibrate
from network import assemble

HERE = Path(__file__).resolve().parent


def run_blender(spec, out, exe):
    path = shutil.which(exe)
    check(path, "Blender executable unavailable: " + exe)
    cmd = [
        path,
        "-b",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "1",
        "-P",
        str(HERE / "rails.py"),
        "--",
        str(spec.resolve()),
        str(out.resolve()),
        "--no-render",
    ]
    with out.with_suffix(".log").open("x", encoding="utf8") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
    check(
        proc.returncode == 0 and out.exists(),
        f"Blender failed. See {out.with_suffix('.log')}",
    )
    from preview import picture

    missing = picture(path, out)
    if missing:
        (out.with_suffix(".preview.txt")).write_text(missing + "\n", encoding="utf8")
    return read(out.with_suffix(".json"))


def audit(case, root, dst, blender="blender", analysis_only=False, project_sha256=None, previous=None):
    from report import present

    cfg = copy.deepcopy(case)
    issues = []
    interior = cfg.get("mode") == "cabin"
    if not interior:
        from photo_preflight import normalize, brief

        cfg, findings = normalize(case, root, "photos")
        preflight = dict(
            status=result(findings),
            scope="Observation preflight",
            issues=findings,
            brief=brief(findings),
            ready_for_panel_trial=False,
        )
        write(dst / "preflight.json", preflight)
        if preflight["status"] == "FAIL":
            report = dict(preflight, stage="preflight", project_sha256=project_sha256, mode="body")
            write(dst / "audit.json", report)
            return report
        issues.extend(f for f in findings if f["code"] == "PAGE_UNRESOLVED")
    report = dict(
        schema=2,
        project_sha256=project_sha256,
        synthetic=bool(cfg.get("synthetic")),
        issues=issues,
        stage="camera",
        source_hashes={k: file_id(root / v["image"]) for k, v in case["photos"].items() if "image" in v},
    )
    if interior:
        from cabin import assess

        pose, P, views, tracks, images = assess(cfg, root, issues)
    else:
        views, tracks, images = prepare(cfg, root, issues)
        prior = read(previous) if previous else {}
        if previous:
            check(
                prior.get("mode") == "body" and prior.get("pose"),
                "Use the prior photos/audit.json as --previous",
            )
        for key, v in views.items():
            v["_digest"] = report["source_hashes"].get(key)
            v["_wheel_seed"] = prior.get("pose", {}).get("wheel_seeds", {}).get(key, {})
        from photo_frames import match_project

        for a, b, hit in match_project(cfg["photos"], images):
            flag(
                issues,
                "DUPLICATE_PHOTO",
                b,
                "Check repeated crops. Use only one copy for geometric evidence.",
                other=a,
                match=hit,
            )
        if any(f["code"] == "DUPLICATE_PHOTO" for f in issues):
            report.update(
                stage="preflight",
                mode="body",
                status="FAIL",
                ready_for_panel_trial=False,
                brief=brief(issues),
            )
            write(dst / "audit.json", report)
            return report
        pose, P = calibrate(cfg, views, tracks, issues)
        from view_progress import report_views, compact

        report["view_quality"], report["progress"] = report_views(
            cfg, pose, report["source_hashes"], prior, issues
        )
        write(dst / "views.json", dict(quality=report["view_quality"], progress=report["progress"]))
    report["mode"] = "cabin" if interior else "body"
    report["pose"] = pose
    paths = {}
    spec = None
    if pose["status"] == "PASS" and cfg.get("rails"):
        report["stage"] = "rails"
        network, spec, paths = assemble(cfg, tracks, P, images, pose["limits"])
        issues.extend(network.pop("issues"))
        report["network"] = network
        spec.update(
            cameras={k: dict(v, passed=True) for k, v in pose["cameras"].items()},
            synthetic=report["synthetic"],
        )
        if result(issues) == "PASS":
            for r in spec["rails"]:
                info = next(rec for rec in cfg["rails"] if rec["id"] == r["id"])
                r["probes"] = [network["tracks"][p]["xyz"] for p in info.get("probes", [])]
                r["max_probe_mm"] = pose["limits"]["max_probe_mm"]
                r["observations"] = [tracks[p]["observations"] for p in info["points"]]
                r["probe_obs"] = [tracks[p]["observations"] for p in info.get("probes", [])]
                r["evidence"] = "synthetic" if report["synthetic"] else "photo"
            spec["limits"] = pose["limits"]
            write(dst / "controls.json", spec)
            if analysis_only:
                flag(
                    issues,
                    "NATIVE_PENDING",
                    "Blender",
                    "Run without --analysis-only for subdivision and editable-curve verification.",
                    "REVIEW",
                )
            else:
                report["stage"] = "subdivision"
                qa = run_blender(dst / "controls.json", dst / "Guides.blend", blender)
                report["native"] = qa
                if not qa:
                    flag(issues, "EMPTY_SUBD", "Blender", "No guide curves measured.")
                for k, v in qa.items():
                    if not v["passed"]:
                        flag(
                            issues,
                            "SUBD_LIMIT",
                            k,
                            "Review the evaluated boundary and edit the controls.",
                            metrics=v,
                        )
                more = dst / "Guides.quality.json"
                if more.exists():
                    report["recheck"] = read(more)
                    issues.extend(report["recheck"]["issues"])
                else:
                    flag(
                        issues,
                        "MISSING_NATIVE_REPORT",
                        "Blender",
                        "The evaluated guide inspection did not run.",
                    )
    if pose["status"] == "PASS" and not cfg.get("rails"):
        report["stage"] = "calibration_only"
    report["status"] = result(issues)
    report["ready_for_panel_trial"] = False
    report["next_stage"] = "Whole-vehicle line survey and explicit user confirmation"
    if (dst / "controls.json").exists():
        report["controls_sha256"] = file_id(dst / "controls.json")
    if not interior:
        report["brief"] = compact(report)
    write(dst / "audit.json", report)
    present(cfg, report, views, images, P, paths, tracks, dst / "review.html")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--analysis-only", action="store_true")
    p.add_argument("--blender", default="blender")
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a fresh output directory.")
    a.out.mkdir(parents=True)
    try:
        r = audit(
            read(a.project),
            a.project.resolve().parent,
            a.out,
            a.blender,
            a.analysis_only,
            file_id(a.project),
        )
    except Exception as err:
        if not (a.out / "error.json").exists():
            write(
                a.out / "error.json",
                dict(
                    status="ERROR",
                    ready_for_panel_trial=False,
                    error=type(err).__name__,
                    reason=str(err),
                ),
            )
        traceback.print_exc()
        return 1
    print(r["status"], r["stage"], len(r["issues"]), "open issues;", a.out / "review.html")
    for issue in r["issues"][:12]:
        print(issue["severity"], issue["code"], issue["where"])
    return 0 if r["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
