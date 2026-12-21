"""Small reproducible test of a mixed good/weak batch, independent of the vehicle."""

from pathlib import Path
import json, sys, os

source, work, images = map(Path, sys.argv[1:])
d = json.loads((source / "controls.json").read_text(encoding="utf-8"))
plan = json.loads((work / "lineplan.json").read_text(encoding="utf8"))
plan["sources"] = {
    k: {"image": os.path.relpath(images / (k + ".png"), work), "decision": "use"} for k in d["cameras"]
}
rows = []
for r in d["rails"]:
    rows.append(
        dict(
            family=dict(hood="hood", cowl="windscreen", belt="side_glass").get(r["id"], "side_glass"),
            id=r["id"],
            type="shut" if r["id"] == "hood" else "glass",
            mirror=r.get("mirror"),
            marks=r["observations"],
            source="Analytic fixture",
        )
    )
rows.append(
    dict(id="Unknown", family="front_lip", type="trim", marks=[{"A": [0, 0]}], source="single viewpoint")
)
(work / "demo.json").write_text(json.dumps(plan), encoding="utf8")
(work / "batch.json").write_text(json.dumps(dict(cameras=d["cameras"], paths=rows)), encoding="utf8")
