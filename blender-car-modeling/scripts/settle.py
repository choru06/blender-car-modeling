"""Lines, cameras and metal correct each other until they agree. One round: calm metal is laid through the lines and held against the outline of the car in
every photo (suspect). What it says about cameras, depths and wrong lines goes back into all photos at once (adjust). Then the metal is laid again.

settle.json: {"adjust": "adjust.json", "outline": "outline3", "rounds": 3}
adjust: as for the tool of that name, with plan (a whole live file). outline: folder of the tool outline, its pictures looked at.
Leaves round1, round2 ... and live.json, the plan with the best lines, cameras and corners. metal: what the last round still does not believe"""

import json
from pathlib import Path
import shutil

import numpy as np

import adjust
import doubt
from adjust import _from, rebased
from quality import check, flag, read, result, write


def state_of(report):
    """How far lines lie off their edges (mm) and the metal off the outline (photo pixels)"""
    b = report["brief"]
    rim = b.get("outline_px")
    return dict(lines_mm=b["after"]["mm"], over_3mm=b["after"]["over_3mm"], outline_px=round(float(np.median(list(rim[-1].values()))), 2) if rim else None, by_photo=rim[-1] if rim else {})


def run(src, dst):
    src, dst = Path(src).resolve(), Path(dst)
    spec, base = read(src), src.parent
    check(set(spec) <= {"adjust", "outline", "rounds"} and spec.get("adjust") and spec.get("outline"), "settle: use adjust, outline and rounds")
    rounds = int(spec.get("rounds", 3))
    check(1 <= rounds <= 8, "Use rounds 1..8")
    first = (base / spec["adjust"]).resolve(strict=True)
    job = read(first)
    check(job.get("plan"), "The adjust file needs plan: the live file, so metal can be laid and corners go along")
    out = (base / spec["outline"]).resolve(strict=True)
    dst.mkdir(parents=True, exist_ok=True)
    here = lambda f: _from(first, f, dst)
    for k in ("lines", "plan", "body", "cameras", "metal"):
        if isinstance(job.get(k), str):
            job[k] = here(job[k])
    if isinstance(job.get("images"), str):
        job["images"] = here(job["images"])
    elif isinstance(job.get("images"), dict):
        job["images"] = {v: here(f) for v, f in job["images"].items()}
    if isinstance(job.get("clicks"), str):
        job["clicks"] = here(job["clicks"])
    plan, told, issues = dst / job["plan"], [], []
    for i in range(1, rounds + 1):
        d = read(plan)
        d["surface"] = {**(d.get("surface") or {}), "outline": _from(src, spec["outline"], plan.parent)}
        judge = plan.parent / f".judge{i}.json"
        write(judge, d)
        try:
            seen = doubt.run(judge.resolve(), dst / f"metal{i}")
        finally:
            judge.unlink()
        job["metal"] = f"metal{i}"
        write(dst / f"adjust{i}.json", job)
        done = adjust.run(dst / f"adjust{i}.json", dst / f"round{i}")
        told.append(dict(round=i, doubted=seen["brief"]["places"], **state_of(done)))
        lost = [x for x in done["issues"] if x["code"] == "PHOTO_LOST" and x["lost"] > 0.3 * x["of"]]  # a few lines change their edge for the right one in every round
        if lost:
            issues += lost
            break
        job["cameras"], plan = f"round{i}/request.json", dst / f"round{i}" / "live.json"
        if i > 1 and told[-1]["lines_mm"] + told[-1]["outline_px"] > 0.97 * (told[-2]["lines_mm"] + told[-2]["outline_px"]):
            break
    good = [t for t in told if not issues or t is not told[-1]]
    check(good, "The first round already lost a photo. Look at round1/report.json and at the outline pictures")
    best = min(good, key=lambda t: t["lines_mm"] + t["outline_px"])
    n = best["round"]
    d = read(dst / f"round{n}" / "live.json")
    d = rebased(d, dst / f"round{n}", dst)
    if isinstance(d.get("surface"), dict):  # the body itself is laid the usual way, each material for itself, but it knows the outline
        for k in ("certain", "outline"):
            d["surface"].pop(k, None)
        d["surface"]["rim"] = f"metal{n}/rim.json"
    write(dst / "live.json", d)
    shutil.copy(dst / f"metal{n}" / "zoom.json", dst / "zoom.json")
    worst = sorted(best["by_photo"].items(), key=lambda x: -x[1])
    for v, px in worst:
        if px > 6:
            flag(issues, "PHOTO_OFF_OUTLINE", v, "The car stands elsewhere against the background than this camera says. Look at its outline picture first, then at lines near the edge of the car, also on its far side.", "REVIEW", px=px)
    report = dict(status=result(issues), scope="Lines, cameras and metal that agree with each other and with all photos. Look at the places in zoom.json", rounds=told, issues=issues,
                  brief=dict(best=n, first={k: told[0][k] for k in ("lines_mm", "outline_px", "doubted")}, now={k: best[k] for k in ("lines_mm", "outline_px", "doubted")}, worst_photos=dict(worst[:3]), next="zoom zoom.json, click again what is wrong, settle once more, then live live.json"))  # fmt: skip
    write(dst / "report.json", report)
    return report


if __name__ == "__main__":
    import sys

    print(json.dumps(run(Path(sys.argv[1]), Path(sys.argv[2]))["brief"]))
