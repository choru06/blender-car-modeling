"""Publish an editable copy only after an independent, evaluated Blender readback."""

from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from body_sketch import select
from quality import check, read, write
from shape_fit import controls
from shape_warp import apply


TOLERANCE_MM = 0.001  # Blender stores key coordinates in float32.


def measure(path, points, counts, field, report):
    """Compare against the host's original capture, including every vertex of locked objects."""
    locked, edited = set(report["locked"]), set(report["edited"])
    start, squared, peak, motion, fixed, unchanged, worst = 0, 0.0, 0.0, 0.0, 0.0, 0.0, None
    with path.open("rb") as src:
        for name, n in counts.items():
            base = points[start : start + n]
            actual = np.fromfile(src, dtype=np.float64, count=3 * n).reshape(-1, 3)
            check(
                len(base) == len(actual) == n and np.isfinite(actual).all(),
                "Invalid evaluated coordinates on " + name,
            )
            expected = base if name in locked else apply(base, field)
            error = np.linalg.norm(actual - expected, axis=1)
            moved = float(np.linalg.norm(actual - base, axis=1).max())
            if name in locked:
                fixed = max(fixed, moved)
            if name not in edited:
                unchanged = max(unchanged, moved)
            motion = max(motion, moved)
            squared += float(error @ error)
            if error.max() > peak:
                peak, worst = float(error.max()), dict(name=name, vertex=int(error.argmax()))
            start += n
        check(start == len(points) and not src.read(1), "Unexpected proposal vertex count")
    report.update(
        max_error_mm=peak,
        rms_error_mm=(squared / start) ** 0.5,
        worst=worst,
        max_motion_mm=motion,
        locked_max_mm=fixed,
        unchanged_max_mm=unchanged,
    )


def propose(blend, dst, background, selection, data, field):
    """Use the classified, pre-fit capture. REVIEW/FAIL never publish a partial edit."""
    blend = Path(blend).resolve(strict=True)
    dst = Path(dst).resolve(strict=True)
    out = dst / "Proposed.blend"
    check(not out.exists() and not out.is_symlink(), "Expected a fresh Proposed.blend")
    cap = field["max_motion_mm"]
    check(0 < cap <= 300 and isinstance(field["lock"], list), "Check motion limit and locks")
    moves = field["controls"]
    controls([{k: v for k, v in m.items() if k != "applied_mm"} for m in moves])
    check(all(abs(m["applied_mm"]) <= m["max_mm"] for m in moves), "Control outside its fitted bound")
    names = data["names"].tolist()
    check(len(names) == len(set(names)), "Ambiguous mesh names in capture")
    points = np.ascontiguousarray(data["points"], dtype=np.float64)
    locked = data["names"][select(data, ["role:wheel", *field["lock"]])].tolist()
    report = dict(
        status="REVIEW",
        file=None,
        key=None,
        edited=[],
        locked=locked,
        skipped=[],
        reopened=False,
        restored=False,
        points=len(points),
        tolerance_mm=TOLERANCE_MM,
        max_error_mm=None,
        rms_error_mm=None,
        max_motion_mm=None,
        locked_max_mm=None,
    )
    if len(locked) == len(names) or not any(m["applied_mm"] for m in moves):
        return dict(report, reason="No unlocked movement")

    with TemporaryDirectory(dir=dst) as tmp:
        stage = Path(tmp)
        # Save beside the final file so Blender's remapped // paths survive publication.
        candidate = dst / (stage.name + ".blend")
        check(not candidate.exists() and not candidate.is_symlink(), "Expected a fresh staging path")
        digest = sha256(points).hexdigest()
        write(
            stage / "edit.json",
            dict(
                selection=selection,
                names=names,
                locked=locked,
                field=field,
                digest=digest,
                result=stage / "keys.json",
            ),
        )
        try:
            background("shape_scene.py", ["propose", stage / "edit.json", candidate], blend)
            info = read(stage / "keys.json")
            if info["skipped"]:
                return dict(report, skipped=info["skipped"], reason="Unsupported meshes in the fitted region")
            if not info["edited"]:
                return dict(report, reason="No unlocked movement")
            check(candidate.is_file() and not candidate.is_symlink(), "Missing saved proposal")
            check(
                list(info["counts"]) == names and not set(locked).intersection(info["edited"]),
                "Invalid proposal selection",
            )
            write(
                stage / "verify.json",
                dict(info, selection=selection, digest=digest, result=stage / "check.json"),
            )
            actual = stage / "actual.bin"
            background("shape_scene.py", ["verify", stage / "verify.json", actual], candidate)
            report.update(
                reopened=True,
                restored=read(stage / "check.json")["restored"],
                key=info["key"],
                edited=info["edited"],
            )
            measure(actual, points, info["counts"], field, report)
            if (
                not report["restored"]
                or report["unchanged_max_mm"] != 0
                or report["max_error_mm"] > TOLERANCE_MM
                or report["max_motion_mm"] > cap + TOLERANCE_MM
            ):
                return dict(
                    report,
                    status="FAIL",
                    reason="Reopened geometry disagrees with the fitted edit or original",
                )
            if not report["max_motion_mm"]:
                return dict(report, reason="No measurable native motion")
            # Atomic, no overwrite and no second copy of a potentially large scene.
            if os.name == "nt":
                candidate.rename(out)  # Windows rename never replaces another file.
            else:
                out.hardlink_to(candidate)
            return dict(report, status="PASS", file=out.name)
        finally:
            candidate.unlink(missing_ok=True)
