"""Exact reuse for live --cage-only. A preview never becomes Blender or photo evidence."""

import hashlib
import json
import platform
import shutil
from pathlib import Path

from quality import file_id, read, write

SCRIPT = Path(__file__).resolve().parent
FILES = ("plan.npz", "look.json", "details.json", "sweeps.json", "used.json", "report.json")


def key(src):
    import numpy
    import scipy

    d, base = read(src), src.parent
    if d.get("paint"):
        return None  # evaluation uses nested image requests, always recompute
    paths = [src, base / d["lines"]]
    if isinstance(d.get("surface"), dict):
        for k in ("certain", "metal", "rim"):
            if isinstance(d["surface"].get(k), str):
                paths.append(base / d["surface"][k])
    if d.get("project_gaps"):
        paths.append(base / d["project_gaps"]["master"] / "skin.npz")
    for k in ("cameras", "design"):
        if d.get(k):
            paths.append(base / d[k])
    if d.get("layout"):
        f = base / d["layout"]
        if not f.is_file():
            f = SCRIPT.parent / "references/layouts" / (d["layout"].removesuffix(".json") + ".json")
        paths.append(f)
        if f.is_file() and any(k in read(f) for k in ("surface", "project_gaps", "design", "cameras", "details", "paint")):
            return None  # layouts may introduce additional file references at merge time
    details = d.get("details", [])
    for name in [details] if isinstance(details, str) else details:
        path = (base / name).resolve(strict=True)
        paths.append(path)
        if (path.parent / "report.json").is_file():
            paths.append(path.parent / "report.json")
    inputs = [(str(p.resolve()), file_id(p)) for p in paths]
    code = [(p.name, file_id(p)) for p in sorted(SCRIPT.glob("*.py"))]
    bits = (inputs, code, platform.python_version(), numpy.__version__, scipy.__version__)
    return hashlib.sha256(json.dumps(bits).encode("utf8")).hexdigest()


def reuse(previous, here, stamp):
    if not previous or not stamp:
        return None
    p = previous if previous.is_dir() else previous.parent
    try:
        info = read(p / "preview.json")
        if info["key"] != stamp or any(file_id(p / f) != info["files"][f] for f in FILES):
            return None
        report = read(p / "report.json")
        if report["brief"]["finished"] is not False or not report["brief"]["cage_only"]:
            return None
    except (OSError, KeyError, ValueError, TypeError):
        return None
    for f in FILES:
        if f != "report.json":
            shutil.copyfile(p / f, here / f)
    report["brief"]["reused"] = True
    write(here / "report.json", report)
    return report


def preview(src, dst, previous):
    stamp = key(src)
    report = reuse(previous, dst, stamp)
    if report is None:
        from live import run

        report = run(src, dst, None, cage_only=True)
    if stamp:
        write(dst / "preview.json", dict(key=stamp, files={f: file_id(dst / f) for f in FILES}))
    return report
