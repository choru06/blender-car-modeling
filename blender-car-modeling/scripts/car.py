"""One command surface for Blender automobile studies. Results are always written to fresh folders."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback


HERE = Path(__file__).resolve().parent
TOOLS = {
    "audit": ("surface_audit.py", True),
    "bodycheck": ("bodycheck.py", True),
    "bodyfit": ("bodyfit.py", True),
    "assemble": ("assembly.py", False),
    "catalog": ("catalog.py", True),
    "edgecheck": ("edgecheck.py", True),
    "wheel": ("wheel_proxy.py", False),
    "library": ("panel_library.py", False),
    "organize": ("hierarchy.py", True),
    "rails": ("rails.py", False),
    "recheck": ("qa_native.py", True),
    "panel": ("panel_audit.py", True),
    "occupant": ("interior_check.py", True),
    "place": ("place.py", True),
    "loft": ("loft.py", False),
    "align": ("align_edges.py", True),
    "cut": ("late_cut.py", True),
    "dress": ("dress.py", True),
    "cutcheck": ("late_cut.py", True),
    "sections": ("sections.py", True),
    "seams": ("seams.py", True),
}


def put(path, payload):
    with path.open("x", encoding="utf8") as dst:
        json.dump(payload, dst, ensure_ascii=False, indent=2, allow_nan=False)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def execute(cmd, log):
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        OPENCV_OPENCL_RUNTIME="disabled",
    )
    # Avoid changing add-ons or preferences; keep Blender in a separate factory-startup process.
    with log.open("x", encoding="utf8") as f:
        code = subprocess.run(
            [str(s) for s in cmd],
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode
    if code:
        raise RuntimeError(f"Exit {code}: " + log.read_text(encoding="utf8", errors="replace")[-1500:])


def doctor(exe):
    import importlib

    subjects = {}
    for name in ("numpy", "scipy", "cv2"):
        try:
            subjects[name] = importlib.import_module(name).__version__
        except (ImportError, OSError) as err:
            subjects[name] = str(err)
    path = shutil.which(exe)
    version = None
    if path:
        version = (
            subprocess.check_output([path, "--version"], timeout=45)
            .decode("utf8", errors="replace")
            .splitlines()[0]
        )
    good = bool(
        version and sys.version_info >= (3, 11) and all(v[:1].isdigit() for v in subjects.values())
    )
    print(
        json.dumps(
            dict(
                status="PASS" if good else "ERROR",
                python=sys.version.split()[0],
                host=subjects,
                blender=version,
                executable=path,
                skill=str(HERE.parent),
            ),
            ensure_ascii=False,
        )
    )
    return 0 if good else 1


def ready(blender):
    """Said now and not after the first ten minutes of work"""
    if not shutil.which(blender):
        raise ValueError("Missing Blender. Use --blender with an executable path.")
    return blender


def another(blender):
    """Runs one more command of this skill in a process of its own, so that what one needs in memory is gone before the next begins"""

    def tool(action, spec, folder):
        folder = Path(folder)
        if isinstance(spec, dict):
            folder.parent.mkdir(parents=True, exist_ok=True)
            put(folder.parent / (folder.name + ".json"), spec)
            spec = folder.parent / (folder.name + ".json")
        cmd = [sys.executable, "-B", HERE / "car.py", action, spec, folder, "--blender", blender]
        for again in (True, False):
            done = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf8", errors="replace", check=False)
            if done.returncode >= 0 or (folder / "report.json").exists():
                break
            if again:  # the system stopped it, mostly because something else took the memory. That says nothing about the car
                shutil.rmtree(folder, ignore_errors=True)
        if not (folder / "report.json").exists():
            raise RuntimeError(f"{action}: " + ("the system stopped it twice, most likely for lack of memory. Run nothing else beside it" if done.returncode < 0 else done.stdout[-600:]))
        report = load(folder / "report.json")
        if report.get("status") == "ERROR":
            raise RuntimeError(f"{action}: {report.get('reason') or done.stdout[-600:]}")
        return report

    return tool


def job(a, folder):
    src = a.spec.resolve(strict=True)
    outcome = folder / "report.json"
    log = folder / "blender.log"
    tool = a.action
    if a.blend and tool in (
        "photos",
        "drawings",
        "measure",
        "rimhint",
        "seamfit",
        "start",
        "confirm",
        "preflight",
        "firstpass",
        "corners",
    ):
        raise ValueError("This operation does not edit an existing blend file")
    if a.controls and (tool not in ("loft", "edgecheck", "lines") or not a.blend):
        raise ValueError("--controls requires lines, loft or edgecheck with a saved guide file")
    if a.analysis_only and tool != "photos":
        raise ValueError("--analysis-only applies to photos")
    if tool == "relief":
        if any((a.previous, a.blend, a.registration, a.request, a.trial, a.hints)):
            raise ValueError("relief takes one section JSON and a fresh output folder")
        from relief_check import run

        return run(src, folder)
    if tool == "mark":
        if any((a.blend, a.registration, a.request, a.trial, a.hints, a.previous, a.controls)):
            raise ValueError("mark takes one photo marking JSON and a fresh output folder")
        from photo_trace import run

        return run(src, folder)
    if tool == "references":
        if any((a.blend, a.registration, a.request, a.trial, a.hints)):
            raise ValueError("references takes one source list and an optional --previous catalog folder")
        from sourcekit import run

        return run(src, folder, a.previous, a.fetch)
    if tool == "cues":
        if any((a.previous, a.blend, a.registration, a.request, a.trial, a.hints)):
            raise ValueError("cues takes a photo or query JSON and a fresh output folder")
        from photo_cues import run

        return run(src, folder)
    if tool == "clicks":
        if any((a.previous, a.blend, a.registration, a.request, a.trial, a.hints)):
            raise ValueError("clicks takes one case or spotcheck JSON and a fresh output folder")
        from clicks import run

        return run(src, folder)
    if tool == "handoff":
        if any((a.previous, a.blend, a.registration, a.request, a.trial, a.hints)):
            raise ValueError("handoff needs only an iterate revision and a fresh output folder")
        from handoff import run

        return run(src, folder)
    if tool == "corners":
        if a.request or a.previous or a.trial or a.hints:
            raise ValueError("corners takes a profile specification and optional --registration")
        from corners import run

        return run(src, folder, a.registration)
    if (a.registration or a.request) and tool not in ("measure", "seamfit", "draft", "firstpass"):
        raise ValueError("--registration and --request apply to measure, draft, firstpass or seamfit")
    if a.previous and not (tool == "live" and a.cage_only) and tool not in (
        "shape",
        "lines",
        "draft",
        "rimhint",
        "firstpass",
        "start",
        "photos",
        "spotcheck",
        "iterate",
        "ortho",
        "estimate",
    ):
        raise ValueError(
            "--previous requires references, shape, live --cage-only, start, photos, firstpass, draft, lines, spotcheck, iterate, ortho, estimate or rimhint"
        )
    if tool in ("preflight", "rimhint"):
        from photo_preflight import run as validate

        _, out = validate(src, folder, "auto" if tool == "preflight" else tool)
        if tool == "preflight" or out["status"] == "FAIL":
            return out
    if a.trial and tool not in ("place", "align", "loft", "shell", "cage", "seams", "cut", "dress", "organize", "bodyfit"):
        raise ValueError("--trial applies to place, align, loft, shell, cage, cut, bodyfit or organize")
    if a.hints and tool not in (
        "place",
        "panel",
        "occupant",
        "sections",
        "recheck",
        "seamfit",
        "bodyfit",
    ):
        raise ValueError(
            "--hints applies to place, panel, recheck, sections, occupant, bodyfit or seamfit"
        )
    background_steps = 0
    def background(script, values, scene):
        nonlocal background_steps
        background_steps += 1
        exe = shutil.which(a.blender)
        if not exe:
            raise ValueError("Missing Blender")
        execute(
            [
                exe,
                "-b",
                "--factory-startup",
                "--disable-autoexec",
                *([scene.resolve(strict=True)] if scene else []),
                "--python-exit-code",
                "1",
                "-P",
                HERE / script,
                "--",
                *values,
            ],
            folder / ((f"{background_steps:02d}-" if tool in ("study","shape") else "") + script + ".log"),
        )

    if tool in ("draft", "firstpass", "spotcheck", "iterate", "ortho", "estimate"):
        if tool == "draft" and not a.request:
            raise ValueError(
                "Supply --request with the whole draft, or bindings for the current line file"
            )

        if tool == "estimate":
            if a.blend:
                raise ValueError("Name the blend file inside the estimate JSON")
            from estimate import run

            return run(src, folder, a.previous, background)
        if tool == "spotcheck":
            from spotcheck import run

            return run(src, folder, a.blend, a.previous, background)
        if tool == "iterate":
            from iterate import run

            return run(src, folder, a.previous, background, shutil.which(a.blender))
        if tool == "ortho":
            if a.blend:
                raise ValueError("Use ortho with sheets or their registration job")
            from ortho import run

            return run(src, folder, a.previous, background, shutil.which(a.blender))
        if tool == "firstpass":
            from first_pass import run
        else:
            from draft import run
        return run(
            src,
            a.request,
            folder,
            a.blend,
            a.registration,
            a.previous,
            background,
            shutil.which(a.blender),
        )
    if tool == "lines":
        from line_gate import run

        if a.blend:
            exe = shutil.which(a.blender)
            if not exe:
                raise ValueError("Missing Blender")
            execute(
                [
                    exe,
                    "-b",
                    "--factory-startup",
                    "--disable-autoexec",
                    a.blend.resolve(strict=True),
                    "--python-exit-code",
                    "1",
                    "-P",
                    HERE / "line_export.py",
                    "--",
                    folder / "native.json",
                    *([a.controls.resolve(strict=True)] if a.controls else []),
                ],
                log,
            )
        return run(src, folder, a.blend, a.controls, a.previous)
    if tool == "confirm":
        from vehicle_approval import confirm

        return confirm(src, folder)
    if tool in ("loft", "shell", "cage", "seams", "align", "place", "cut", "dress", "bodyfit"):
        from vehicle_approval import blocked

        stopped = blocked(src, tool, a.blend, a.controls)
        if stopped:
            put(outcome, stopped)
            return stopped
    if tool == "network":
        if not a.blend:
            raise ValueError("network needs --blend with the current line file")
        from shell_plan import run

        return run(src, folder, a.blend, background)
    if tool == "shell":
        if not a.blend:
            raise ValueError("shell needs --blend with the approved line file")
        from shell import run

        return run(src, folder, a.blend, background, a.trial)
    if tool == "focus":
        if any((a.trial, a.registration, a.request, a.controls, a.previous)):
            raise ValueError("focus takes a view JSON and either --blend or a saved capture")
        from focus import run
        return run(src, folder, a.blend, background)
    if tool == "shape":
        if any((a.trial,a.registration,a.request,a.controls,a.hints)):
            raise ValueError("shape takes a design JSON, optional --blend and --previous")
        from shape import run
        return run(src, folder, background, a.blend, a.previous, sheet_mode=getattr(a, "sheet", False))
    if tool in ("study", "infer"):
        if any((a.blend, a.trial, a.registration, a.request, a.controls, a.previous)):
            raise ValueError(tool + " uses a fresh output directory")
        from importlib import import_module
        return import_module(tool).run(src, folder, background)
    if tool in ("aim", "frames", "gather", "snap", "hunt", "wire", "stroke", "joints", "peek", "flow", "zoom", "gloss", "partline", "seed", "fit", "adjust", "outline", "suspect", "settle", "strength", "structure", "witness", "pull", "loops", "mirror", "plumb", "delta", "fill", "draw", "sketch"):
        if any((a.blend, a.trial, a.registration, a.request, a.controls)):
            raise ValueError(tool + " takes one JSON and a fresh output folder")
        from importlib import import_module

        return import_module({"suspect": "doubt"}.get(tool, tool)).run(src, folder)
    if tool == "trace":
        if any((a.blend, a.trial, a.registration, a.request, a.controls)):
            raise ValueError("trace takes one JSON and a fresh output folder")
        from tracer import run

        return run(src, folder)
    if tool == "live":
        if any((a.blend, a.trial, a.registration, a.request, a.controls)):
            raise ValueError("live takes one JSON and a fresh output folder")
        if a.cage_only:
            from preview_cache import preview

            return preview(src, folder, a.previous)
        from live import run

        ready(a.blender)
        return run(src, folder, background)
    if tool == "parts":
        if any((a.blend, a.trial, a.registration, a.request, a.controls)):
            raise ValueError("parts takes one JSON and a fresh output folder")
        from parts import run

        ready(a.blender)
        return run(src, folder, background)
    if tool == "asset":
        if any((a.blend, a.trial, a.registration, a.request, a.controls)):
            raise ValueError("asset takes one JSON and a fresh output folder")
        from asset import run

        ready(a.blender)
        return run(src, folder, background)
    if tool == "shots":
        if any((a.blend, a.trial, a.registration, a.request, a.controls)):
            raise ValueError("shots takes one JSON and a fresh output folder")
        from shots import run

        ready(a.blender)
        return run(src, folder, background)
    if tool == "bench":
        if any((a.blend, a.trial, a.registration, a.request, a.controls)):
            raise ValueError("bench takes one JSON and a fresh output folder")
        from bench import run

        return run(src, folder, another(ready(a.blender)))
    if tool == "converge":
        if any((a.blend, a.trial, a.registration, a.request, a.controls)):
            raise ValueError("converge takes one JSON and a fresh output folder")
        from converge import run

        return run(src, folder, another(ready(a.blender)))
    if tool == "critique":
        if any((a.blend, a.trial, a.registration, a.request, a.controls)):
            raise ValueError("critique takes one JSON and a fresh output folder")
        from critique import run

        return run(src, folder, background)
    if tool == "polish":
        if any((a.blend, a.trial, a.registration, a.request, a.controls)):
            raise ValueError("polish takes a live JSON, a fresh output folder, --minutes and --tries")
        from polish import run

        return run(src, folder, background, a.minutes, a.tries.resolve(strict=True) if a.tries else None, a.jobs)
    if tool == "design":
        from design import run

        return run(src, folder, a.blend, background)
    if tool == "cage":
        if not a.blend:
            raise ValueError("cage needs --blend with the approved line file")
        from cage import run

        return run(src, folder, a.blend, background, a.trial)
    if tool == "seamfit":
        from seamfit import run

        if not a.registration or not a.request:
            raise ValueError("seamfit needs --registration audit.json and --request paths.json")
        data = run(src, a.registration, a.request, folder)
        if a.hints:
            exe = shutil.which(a.blender)
            if not exe:
                raise ValueError("Missing Blender")
            execute(
                [
                    exe,
                    "-b",
                    "--factory-startup",
                    "--disable-autoexec",
                    "--python-exit-code",
                    "1",
                    "-P",
                    HERE / "seam_preview.py",
                    "--",
                    outcome,
                    folder / "Inspection.blend",
                ],
                log,
            )
        return data
    if tool == "start":
        from intake import run

        return run(src, folder, a.previous)
    if tool == "rimhint":
        from rimhint import run

        return run(src, folder, a.previous)
    if tool == "drawings":
        from drawings import run

        return run(src, folder, a.blender)
    if tool == "photos":
        from photos import audit
        from quality import file_id, read

        return audit(read(src), src.parent, folder, a.blender, a.analysis_only, file_id(src), a.previous)
    if tool == "measure":
        if not a.registration or not a.request:
            raise ValueError("measure needs --registration audit.json and --request points.json")
        execute(
            [
                sys.executable,
                "-B",
                HERE / "measure.py",
                src,
                a.registration,
                a.request,
                outcome,
            ],
            folder / "measure.log",
        )
        return load(outcome)
    script, needs = TOOLS[tool]
    exe = shutil.which(a.blender)
    if not exe:
        raise ValueError("Missing Blender. Use --blender with an executable path.")
    cmd = [
        exe,
        "-b",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "1",
    ]
    if needs and not a.blend:
        raise ValueError(tool + " needs --blend input.blend")
    if a.blend:
        if tool in ("wheel", "rails", "library", "assemble"):
            raise ValueError(tool + " needs a fresh process")
        path = a.blend.resolve(strict=True)
        if path.suffix.lower() != ".blend":
            raise ValueError("Expected a saved .blend")
        cmd.append(path)
    args = [src, outcome]
    if tool == "edgecheck" and a.controls:
        args.append(a.controls.resolve(strict=True))
    if tool == "loft" and a.blend and a.controls:
        args += ["--controls", a.controls.resolve(strict=True)]
    if tool == "rails":
        args = [src, folder / "Guides.blend", "--no-render"]
    if tool == "wheel":
        args = [src, folder / "Wheels.blend"]
    if tool == "library":
        args = [folder / "VehicleNodes.blend"]
    if tool == "sections":
        args = ["--spec", src, "--report", outcome]
    if tool == "cutcheck":
        args.append("--recheck")
    if a.trial:
        args += ["--trial", folder / "Trial.blend"]
    if a.hints:
        if tool in ("place", "bodyfit"):
            args.append("--hints")
        if tool in ("occupant", "sections"):
            args.append("--preview")
        args.append(folder / "Inspection.blend")
    execute([*cmd, "-P", HERE / script, "--", *args], log)
    if tool == "rails":
        from preview import picture

        missing = picture(exe, folder / "Guides.blend")
        if missing:
            (folder / "Guides.preview.txt").write_text(missing + "\n", encoding="utf8")
        return load(folder / "Guides.quality.json")
    if tool == "library":
        return dict(status="INFO", scope="Six procedural geometry node assets")
    if tool == "wheel":
        if not (folder / "Wheels.blend").exists():
            raise RuntimeError("No wheel output")
        return dict(status="INFO", scope="Dimensional proxy only")
    return load(outcome)


def compact(gate):
    """Small console reply. All measurements stay in the job directory."""
    short = {k: gate[k] for k in ("tool", "status", "approval_state", "review_id", "error", "reason") if k in gate}
    b = gate.get("brief", {})
    unread = b.get("never_read")
    if unread:
        short["unread"] = len(unread)
        short["never_read"] = [
            {k: r[k] for k in ("line", "photos", "off_mm", "why") if k in r} for r in unread[:2]
        ]
    if gate.get("tool") == "converge" and isinstance(b.get("best"), dict):
        kept = [r for r in b.get("rounds", []) if r["kept"]]
        short["kept"] = kept[-1]["round"] if kept else None
        short["best"] = {k: n for k, n in b["best"].items() if n is not None}
        short["first"] = (b.get("left") or [])[:2]
    for k in ("finished", "stage", "cage_only", "reused", "topology", "photos", "without_camera",
              "held", "held_worst_px_per_1000", "weak_depth", "verified_files", "proposals", "measured", "p95_mm", "max_mm", "size_mm",
              "meshes", "instances", "triangles", "relief", "basis", "center_mm", "why", "paint_crossings", "proposed", "layout_checked", "held_views",
              "active", "maps", "missing_views", "profile", "sheet_scope", "reused_mib", "ambiguous"):
        if k in b:
            short[k] = b[k]
    if b.get("verdict"):
        short["verdict"] = b["verdict"]["say"]
    if gate.get("codes"):
        blocking = ("SHEET_CROSS", "TURN_REVERSED", "SHEET_HOLLOW", "CANNOT_OPEN", "OPEN_INTERSECTION",
                    "PULL_LAYOUT", "FOLDED_QUAD", "SHEET_CRUMPLED", "SHEET_NICKED", "SHEET_BLOTCHED", "SHEET_WAVY", "LINE_WOBBLES",
                    "LINE_LOST", "CREASE_ELSEWHERE", "TURN_BREAKS", "FORM_SUPPORT_JUMP", "FORM_MASK_WORSE",
                    "FORM_CHECK_WORSE", "FORM_REGRESSION")
        codes = gate["codes"]
        short["codes"] = ([k for k in blocking if k in codes] + [k for k in codes if k not in blocking])[:3]
    focus = short["first"] if "first" in short else (b.get("first") or b.get("missing"))
    if focus:
        short["first"] = focus[:2] if isinstance(focus, list) else focus
    elif b.get("next") and "topology" not in short and gate.get("tool") != "converge":
        short["next"] = b["next"]
    if b.get("look_at"):
        pic = b["look_at"]
        short["see"] = pic[0] if isinstance(pic, list) else pic
    return short


def main():
    if sys.argv[1:2] == ["atlas"]:
        from atlas import main as lookup
        return lookup(sys.argv[2:])
    if sys.argv[1:2] == ["desk"]:
        from desk import main as desk
        return desk(sys.argv[2:])
    if sys.argv[1:2] == ["next"]:
        from route import main as ahead
        return ahead([a for a in sys.argv[2:] if a not in ("--compact", "--full")])
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="car.py next JOB looks at a job folder and says which of these comes next. "
        "The road: gather, seed, fit, live, converge, loops, bench, parts, structure, asset. All others are listed in references/tools.md.",
    )
    parser.add_argument(
        "action",
        metavar="ACTION",
        choices=[
            "doctor",
            "atlas",
            "start",
            "preflight",
            "firstpass",
            "iterate",
            "handoff",
            "ortho",
            "spotcheck",
            "clicks",
            "corners",
            "draft",
            "lines",
            "estimate",
            "network",
            "shell",
            "cage",
            "design",
            "frames",
            "gather",
            "snap",
            "aim",
            "infer",
            "delta",
            "study",
            "references",
            "mark",
            "shape",
            "cues",
            "relief",
            "focus",
            "trace",
            "wire",
            "gloss",
            "live",
            "polish",
            "critique",
            "asset",
            "stroke",
            "zoom",
            "joints",
            "peek",
            "flow",
            "parts",
            "partline",
            "seed",
            "fit",
            "fill",
            "draw",
            "sketch",
            "adjust",
            "outline",
            "suspect",
            "settle",
            "strength",
            "structure",
            "witness",
            "pull",
            "loops",
            "mirror",
            "plumb",
            "shots",
            "converge",
            "bench",
            "hunt",
            "confirm",
            "photos",
            "drawings",
            "measure",
            "rimhint",
            "seamfit",
            *TOOLS,
        ],
    )
    parser.add_argument("spec", type=Path, nargs="?")
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--blend", type=Path)
    parser.add_argument("--registration", type=Path)
    parser.add_argument("--request", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--sheet", action="store_true", help="shape: one registered OpenCV comparison and a projection cache")
    parser.add_argument("--fetch", action="store_true", help="references only. Download explicitly named public Commons photos")
    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument("--full", action="store_true", help="Print the complete result summary")
    verbosity.add_argument("--compact", action="store_true", help="Top problems only on stdout, keep full reports on disk")
    parser.add_argument("--cage-only", action="store_true", help="live: same cage solve, omit Blender and skins. --previous reuses identical previews")
    parser.add_argument("--controls", type=Path)
    parser.add_argument("--blender", default=os.environ.get("BLENDER_EXE", "blender"))
    parser.add_argument("--minutes", type=float, default=30.0, help="polish: how long it may go on")
    parser.add_argument("--tries", type=Path, help="polish: JSON with ideas of the agent")
    parser.add_argument("--jobs", type=int, help="polish: trials side by side")
    parser.add_argument("--trial", action="store_true")
    parser.add_argument("--hints", action="store_true")
    parser.add_argument("--analysis-only", action="store_true")
    parser.add_argument("--extra-solve", metavar="REASON", help="Record why another camera solve is needed")
    a = parser.parse_args()
    if a.fetch and a.action != "references":
        parser.error("--fetch applies only to references")
    if a.cage_only and a.action != "live":
        parser.error("--cage-only applies only to live")
    if a.sheet and a.action != "shape":
        parser.error("--sheet applies only to shape")
    if a.action == "doctor":
        return doctor(a.blender)
    if a.action == "study":
        if a.folder is not None or not a.spec:
            parser.error("study takes a new output folder")
        a.folder, a.spec = a.spec, HERE.parent / "references" / "quarter"
    if a.action == "library" and a.folder is None:
        a.folder = a.spec
        a.spec = HERE / "panel_library.py"
    if not a.spec or not a.folder or (a.folder.exists() and a.action != "iterate"):
        parser.error("Provide input JSON and a fresh output folder")
    folder = a.folder.resolve()
    if a.action == "iterate":
        from iterate import revision, record

        try:
            folder, stamp, cached = revision(a)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            parser.error(str(exc))
        if cached:
            result = (
                cached
                if a.full
                else dict(
                    tool=a.action, status=cached["status"], run=folder.name, next=cached["brief"]["next"]
                )
            )
            print(json.dumps(dict(result, unchanged=True), ensure_ascii=True, separators=(",", ":")))
            return 2
    folder.mkdir(parents=True)
    try:
        import budget

        info = budget.allow(folder.parent, a.action, a.extra_solve) or job(a, folder)
        # iterate nests its numbered folders one level deeper than the other commands.
        pace = budget.note(folder.parents[1] if a.action == "iterate" else folder.parent, a.action, info)
        status = info.get("status", "INFO")
        records = info.get("issues", [])
        gate = dict(
            status=status,
            tool=a.action,
            folder=str(folder),
            issues=len(records),
            codes=sorted({r["code"] for r in records}),
            artifacts=sorted(f.name for f in folder.iterdir()),
            scope=info.get("scope", info.get("stage", a.action)),
        )
        if "ready_for_panel_trial" in info:
            gate["ready_for_panel_trial"] = info["ready_for_panel_trial"]
        gate["pace"] = pace
        if (folder / "Guides.preview.txt").is_file():
            gate["preview"] = (folder / "Guides.preview.txt").read_text(encoding="utf8").strip()
        for key in ("basis", "disclosed_id", "question"):
            if info.get(key):
                gate[key] = info[key]
        if tool_id := info.get("review_id"):
            gate.update(review_id=tool_id, approval_state=info.get("approval_state"))
        if info.get("brief"):
            gate["brief"] = info["brief"]
        if "reused_views" in info:
            gate["reused_views"] = len(info["reused_views"])
        if "controls" in info and a.action in ("place", "bodyfit"):
            gate["top_moves"] = info["controls"][:5]
        if a.action == "loft" and "attempts" in info:
            gate["selected_grid"] = (
                info["attempts"][-1]["shape"] if status in ("PASS", "ESTIMATE") else None
            )
        code = 0 if status in ("PASS", "INFO", "ESTIMATE") else 2
    except Exception as e:
        gate = dict(
            status="ERROR",
            tool=a.action,
            error=type(e).__name__,
            reason=str(e),
            folder=str(folder),
        )
        own = [f for f in traceback.extract_tb(e.__traceback__) if Path(f.filename).parent == Path(__file__).resolve().parent]
        if own:  # a broken rule names itself; anything else is found faster by its place in the code
            gate["at"] = [f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in own[-3:]]
        code = 1
    put(folder / "result.json", gate)
    if a.action == "iterate" and code != 1:
        record(folder, a.spec, stamp)
    short = {
        k: v
        for k, v in gate.items()
        if k
        in (
            "status",
            "tool",
            "issues",
            "error",
            "reason",
            "review_id",
            "approval_state",
            "reused_views",
            "brief",
            "basis",
            "disclosed_id",
            "preview",
        )
    }
    if gate.get("pace", {}).get("warning"):
        short["pace"] = gate["pace"]
    if gate.get("codes") and "brief" not in gate:
        short["codes"] = gate["codes"][:6]
    print(json.dumps(gate if a.full else compact(gate) if a.compact else short, ensure_ascii=True, separators=(",", ":")))
    return code


def steady():
    """Python shuffles its sets anew in every process. Where sheets are solved the order of a sum decides on the last digits, and where two shapes fit equally well the last digits decide
    on the shape: the same plan gave a roof that was calm once and wavy the next time. One seed for all, and the same plan gives the same car"""
    if os.environ.get("PYTHONHASHSEED") == "0":
        return None
    flags = ["-B"] if sys.dont_write_bytecode else []
    return subprocess.run([sys.executable, *flags, str(Path(__file__).resolve()), *sys.argv[1:]], env={**os.environ, "PYTHONHASHSEED": "0"}, check=False).returncode


if __name__ == "__main__":
    done = steady()
    sys.exit(main() if done is None else done)
