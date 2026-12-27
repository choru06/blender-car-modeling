"""Bundled synthetic panel study. No network, private photos or user scene required."""

import shutil
from time import perf_counter

import asset
import delta
import flow
import infer
import live
from quality import check, flag, result, write


def run(src, dst, background):
    for file in src.glob("*.json"):
        shutil.copyfile(file, dst / file.name)
    elapsed = {}

    def job(module, request, out, blender=True):
        start = perf_counter()
        folder = dst / out
        folder.mkdir()
        report = module.run(dst / (request + ".json"), folder, *([background] if blender else []))
        elapsed[out] = round(perf_counter() - start, 3)
        return report

    master = job(live, "master", "master")
    original = job(live, "before", "before")
    final = job(live, "retain", "retain")
    strips = job(infer, "propose", "guides")
    cage = job(flow, "flow", "inspection", False)
    comparison = job(delta, "delta", "comparison", False)
    exchange = job(asset, "export", "delivery")
    check(comparison["measured"] == 4860, "Study did not cover the fixed grid")
    issues = [issue for r in (master, final, strips, cage, comparison, exchange) for issue in r["issues"]]
    door = next((r for r in final["gap_widths"] if r["line"] == "DoorGap"), None)
    if not door or abs(door["mm"] - 4) > 0.1 or door["even_percent"] < 95:
        flag(issues, "GAP_OUTSIDE_STUDY", "DoorGap", "Inspect the actual gap widths.")
    if not cage["pair_counts"]["compared"] or cage["pair_counts"]["unmatched"]:
        flag(issues, "GAP_ROWS", "DoorGap", "Inspect both rows in inspection/flow-2.png.")
    if "Arch" not in strips["inferred"] or "Highlight" not in strips["inferred"]:
        flag(issues, "PROPOSAL_MISSING", "guides", "Inspect the arch and the hidden section.")
    scores = comparison["scores"]
    report = dict(
        status=result(issues),
        scope="Synthetic quarter panel workflow only. No real vehicle validated.",
        issues=issues,
        seconds=elapsed,
        control=original["issues"],
        depth=scores,
        gap=door,
        topology=cage["topology"],
        pairs=cage["pair_counts"],
        retention=final["projection"]["retention"],
        brief=dict(
            finished=False,
            p95_mm=scores["body"]["p95_mm"],
            max_mm=scores["body"]["max_mm"],
            verified_files=exchange["brief"]["verified_files"],
            topology=cage["brief"]["topology"],
            look_at=[
                "comparison/compare.html",
                "inspection/flow-2.png",
                "retain/Live.blend",
                "guides/Proposals.blend",
            ],
        ),
    )
    write(dst / "report.json", report)
    return report
