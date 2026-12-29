"""Reproduce all test runs in a caller supplied, new output directory. No network."""

import argparse
import copy
import json
import os
from contextlib import nullcontext
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import traceback
from zipfile import ZipFile

root = Path(__file__).resolve().parent
skill = root / "blender-car-modeling"
tests = root / "tests"
python = [sys.executable, "-B"]
blender = [
    shutil.which(os.environ.get("BLENDER_EXE", "blender")),
    "-b",
    "--factory-startup",
    "--disable-autoexec",
]
car = [*python, skill / "scripts/car.py"]


def tail(path, limit=16 * 1024):
    with path.open("rb") as f:
        f.seek(max(0, f.seek(0, os.SEEK_END) - limit))
        return f.read(limit)


class Suite:
    def __init__(self, output, scratch):
        self.output = output
        self.scratch = scratch
        self.stats = []

    def phase(self, steps, *args):
        # Independent routes need not keep each other's scenes and maps on disk.
        work = TemporaryDirectory(dir=self.scratch) if self.scratch else nullcontext(self.output)
        with work as folder:
            self.dst = Path(folder)
            try:
                steps(self, *args)
            except BaseException:
                if self.scratch:
                    try:
                        self.diagnose()
                    except OSError as exc:
                        print("Could not save failure details:", exc, file=sys.stderr)
                raise

    def diagnose(self):
        # A Python assertion can fail even when every command exited as expected.
        if not self.stats:
            (self.output / "run.json").write_text("[]")
        label = self.stats[-1]["label"] if self.stats else "setup"
        with (self.output / "failure.log").open("x", encoding="utf8") as log:
            print("Last step:", label, file=log)
            if self.stats and not self.stats[-1]["passed"]:
                last = self.stats[-1]
                print("Expected exit:", last["expected"], "observed:", last["observed"], file=log)
            print(traceback.format_exc()[-8192:], file=log)
            for name in ("result.json", "blender.log"):
                path = self.dst / label / name
                if path.is_file() and not path.is_symlink():
                    print(name, tail(path).decode("utf8", "replace"), sep="\n", file=log)

    def call(self, label, cmd, code=0):
        print(label, flush=True)
        start = time.monotonic()
        env = dict(
            os.environ,
            PYTHONDONTWRITEBYTECODE="1",
            OPENBLAS_NUM_THREADS="1",
            OPENCV_OPENCL_RUNTIME="disabled",
        )
        if self.scratch:
            # Include pytest tmp_path, nested commands and Blender's temporary files.
            env.update(TMPDIR=str(self.dst), TMP=str(self.dst), TEMP=str(self.dst))
        path = self.dst / (label + ".log")
        observed = None
        try:
            with path.open("wb") as log:
                observed = subprocess.run(
                    [str(x) for x in cmd],
                    cwd=root,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                ).returncode
        finally:
            self.stats.append(
                dict(
                    label=label,
                    seconds=round(time.monotonic() - start, 2),
                    observed=observed,
                    expected=code,
                    passed=observed == code,
                )
            )
            (self.output / "run.json").write_text(json.dumps(self.stats, indent=2))
            if self.scratch and path.is_file():
                target = self.output / (label + ".log")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(tail(path))
        if observed != code:
            print(tail(path, 6400).decode("utf8", "replace")[-1600:])
            raise RuntimeError(label)

    def run(self, label, test, *args, scene=None):
        self.call(
            label,
            [
                *blender,
                *([scene] if scene else []),
                "--python-exit-code",
                1,
                "-P",
                tests / (test + ".py"),
                "--",
                *args,
            ],
        )

    def tool(self, label, action, js=None, scene=None, extra=(), code=0):
        self.call(
            label,
            [
                *car,
                action,
                *([js] if js else []),
                self.dst / label,
                *(["--blend", scene] if scene else []),
                *extra,
            ],
            code,
        )
        return json.loads((self.dst / label / "result.json").read_text(encoding="utf8"))

    def spec(self, name, obj):
        p = self.dst / (name + ".json")
        p.write_text(json.dumps(obj, indent=2))
        return p


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def host(suite):
    suite.call("doctor", [*car, "doctor"])
    tmp = ["--basetemp", suite.dst / "pytest"] if suite.scratch else []
    suite.call("host", [*python, "-m", "pytest", "-q", "-p", "no:cacheprovider", *tmp, tests, "--tb=short"])


def workflow(suite):
    dst, call, run, tool, spec = suite.dst, suite.call, suite.run, suite.tool, suite.spec
    fixture = skill / "assets/fixture/case.json"
    ref = skill / "references"
    case = json.loads(fixture.read_text(encoding="utf8"))
    r = tool("photos", "photos", fixture)
    require(
        not r["ready_for_panel_trial"] and r["status"] == "PASS",
        "Synthetic production guard",
    )
    guides = dst / "photos/Guides.blend"
    controls = dst / "photos/controls.json"

    batch_input = copy.deepcopy(case)
    for data in batch_input["photos"].values():
        data["image"] = str(fixture.parent / data["image"])
    for rrow, fam in zip(batch_input["rails"], ("hood", "windscreen", "side_glass")):
        rrow["family"] = fam
    first_path = spec("first-seeds", batch_input)
    tool("preflight", "preflight", first_path)
    initial = tool("initial_3d", "firstpass", first_path, code=2)
    require(
        initial["approval_state"] == "BLOCKED"
        and initial["brief"]["curves"] == 6
        and initial["brief"]["poses"] == 4,
        "Partial 3D draft missing or falsely approved",
    )
    rows = json.loads((dst / "initial_3d/rough-poses.json").read_text())
    require(
        len(rows["landmarks"]) >= 20
        and not any(batch_input["tracks"][name]["role"] in ("check", "probe") for name in rows["landmarks"]),
        "Reserved marks influenced the initial pass",
    )
    require(
        (dst / "initial_3d/Draft.blend").is_file() and (dst / "initial_3d/review.html").is_file(),
        "No saved first pass",
    )
    require(
        initial["brief"]["subd"]["curves"] == 6 and initial["brief"]["subd"]["peak_mm"] < 0.01,
        "Transient Catmull-Clark failed",
    )
    require(
        initial["brief"]["joins"]["count"] == 4 and not initial["brief"]["joins"]["review"],
        "Shared endpoints not matched",
    )
    layout = json.loads((dst / "initial_3d/Draft.json").read_text(encoding="utf8"))["guide_layers"]
    require(layout["Y+ opposite"]["hidden"] and not layout["Y- near"]["hidden"], "Far-side display")
    run("render_layers", "render_draft", dst / "initial_3d", scene=dst / "initial_3d/Draft.blend")
    v = batch_input["photos"]["ForeP"]
    marks = [
        dict(
            id=t,
            curve="hood.direct",
            side="positive",
            basis="shut",
            pixel=batch_input["tracks"][t]["observations"]["ForeP"],
        )
        for t in ["hood1", "hood3", "hood5", "hood7", "hood9", "hood11"]
    ]
    hold = dict(
        photos=dict(
            ForeP=dict(
                size=v["size"], image=v["image"], camera=rows["per_view"]["ForeP"]["camera"], samples=marks
            )
        )
    )
    scene = dst / "initial_3d/Draft.blend"
    test = tool("held_lines", "spotcheck", spec("frozen-clicks", hold), scene=scene, code=2)
    require(
        test["brief"]["count"] == 6
        and test["status"] == "REVIEW"
        and "outliers.jpg" in test["artifacts"]
        and "review.html" in test["artifacts"],
        "Spotcheck output",
    )
    marks[0]["pixel"][1] += 80
    repeat = tool(
        "held_edit",
        "spotcheck",
        spec("relabel", hold),
        scene=scene,
        extra=["--previous", dst / "held_lines/report.json"],
        code=2,
    )
    require(
        repeat["brief"]["reused_blender"]
        and not repeat["brief"]["same_test"]
        and repeat["brief"]["frozen"] == 6
        and repeat["status"] == "FAIL",
        "Reclick changed frozen comparison",
    )
    profile = tool("profiles", "corners", ref / "corners.json", code=2)
    require(
        profile["brief"]["proposed_spans"] == 8
        and profile["brief"]["groups"] == {"angular": 1, "rounded": 1, "chamfer": 1},
        "Corner profiles unresolved",
    )
    ortho = tool("registered_sheets", "ortho", ref / "ortho.json", code=2)
    require(
        ortho["brief"]["curves"] == 4
        and ortho["brief"]["registration"] == "PASS"
        and "ORTHO_NATIVE" not in ortho["codes"],
        "Orthographic alignment failed",
    )
    verified = tool("registered_drawing_check", "drawings", dst / "registered_sheets/drawings.json")
    require(
        verified["status"] == "PASS" and not verified["ready_for_panel_trial"],
        "Raw sheets should reach native checks only",
    )
    project = spec(
        "iteration",
        dict(
            case=str(first_path), holdout=str(dst / "frozen-clicks.json"), profiles=str(ref / "corners.json")
        ),
    )
    call("iteration_build", [*car, "iterate", project, dst / "runs"], code=2)
    one = dst / "runs/r00001"
    require(
        all((one / f).is_file() for f in ("guide-index.csv", "junctions.csv", "held/photo-checks.csv")),
        "Missing local review tables",
    )
    queue = json.loads((one / "queue.json").read_text(encoding="utf8"))
    require(
        queue["brief"]["held"] == 6
        and queue["brief"]["lines"] == 6
        and (one / "held/outliers.jpg").is_file()
        and not (one / "line_export.py.log").exists(),
        "Repeated Blender in the same inspection",
    )
    call("iteration_no_op", [*car, "iterate", project, dst / "runs"], code=2)
    require(
        not (dst / "runs/r00002").exists()
        and '"unchanged":true' in (dst / "iteration_no_op.log").read_text(),
        "No-op should reuse the complete revision",
    )
    spec(
        "iteration",
        dict(case=str(first_path), holdout=str(dst / "relabel.json"), profiles=str(ref / "corners.json")),
    )
    call("iteration_edit", [*car, "iterate", project, dst / "runs"], code=2)
    second_run = dst / "runs/r00002"
    delivery = tool("local_delivery", "handoff", second_run, code=2)
    require(
        "Line-review.zip" in delivery["artifacts"]
        and delivery["status"] == "FAIL"
        and delivery["approval_state"] == "BLOCKED",
        "Packaging must not relabel conflicting measurements",
    )

    with ZipFile(dst / "local_delivery/Line-review.zip") as review_files:
        require(
            review_files.testzip() is None
            and "held/photo-checks.csv" in review_files.namelist()
            and "native.json" not in review_files.namelist(),
            "Check local archive contents",
        )
    tampered = dst / "changed_after_review"
    shutil.copytree(second_run, tampered)
    (tampered / "review.html").write_text("changed")
    denied = tool("stale_local", "handoff", tampered, code=1)
    require(
        denied["status"] == "ERROR" and not (dst / "stale_local/Line-review.zip").exists(),
        "Refuse stale or edited review artifacts",
    )
    delta = json.loads((second_run / "result.json").read_text(encoding="utf8"))
    require(
        delta["status"] == "FAIL"
        and delta["brief"]["cached"]
        and not (second_run / "draft_scene.py.log").exists(),
        "Re-click reran Blender or hid a failure",
    )
    require(
        "SPOT_TRAINING_VIEW" in delta["codes"]
        and "SPOT_SET_CHANGED" in delta["codes"]
        and (second_run / "review.html").is_file(),
        "Re-click comparison or exposure guard missing",
    )
    reused = tool(
        "initial_reuse",
        "firstpass",
        first_path,
        extra=["--previous", dst / "initial_3d/overview.json"],
        code=2,
    )
    require(reused["brief"]["reused_blender"], "Identical rough pose needs no new Blender process")
    broken = copy.deepcopy(batch_input)
    for tag in ("c0", "t1", "t3"):
        broken["tracks"][tag]["observations"]["ForeP"] = [None, [100, 99]]
    bad = tool("input_errors", "photos", spec("bad-camera-case", broken), code=2)
    require(
        bad["brief"]["errors"] == 3
        and "PIXEL_SHAPE" in bad["codes"]
        and "Guides.blend" not in bad["artifacts"],
        "Did not identify all malformed clicks before the solve",
    )
    saved = tool("repeated_photos", "photos", fixture, extra=["--previous", dst / "photos/audit.json"])
    require(
        saved["brief"]["reused_wheels"] == 4 and saved["brief"]["changes"] == {"STABLE": 4},
        "Reference pixel comparison on an unchanged scene",
    )
    faulty = copy.deepcopy(batch_input)
    faulty["photos"]["ForeP"]["wheels"][0]["hub"][1] += 0.2
    faulty["tracks"]["c1"]["observations"]["ForeP"][0] += 24.0
    bad = tool(
        "changed_holdout",
        "photos",
        spec("edit-one", faulty),
        extra=["--previous", dst / "photos/audit.json"],
        code=2,
    )
    require(
        bad["brief"]["reused_wheels"] == 3
        and bad["brief"]["changes"].get("CHECK_SET_CHANGED", 0) > 0
        and bad["status"] == "FAIL",
        "Stale camera result or lost check incorrectly reused",
    )
    markers = copy.deepcopy(batch_input)
    markers["rails"] = []
    markers["tracks"] = {k: v for k, v in markers["tracks"].items() if v["role"] == "tie"}
    points = tool("point_review", "firstpass", spec("just_points", markers), code=2)
    require(
        points["brief"]["landmarks"] == 6
        and not points["brief"]["curves"]
        and (dst / "point_review/Draft.blend").exists(),
        "No point-first review",
    )
    refine = tool(
        "refined_draft",
        "firstpass",
        fixture,
        extra=[
            "--registration",
            dst / "photos/audit.json",
            "--request",
            spec("paths", dict(paths=batch_input["rails"])),
        ],
        code=2,
    )
    require(
        refine["brief"]["curves"] == 6 and not refine["ready_for_panel_trial"],
        "Refined registration must remain a draft",
    )
    draft_block = tool(
        "draft_block",
        "lines",
        spec("draft-missing-inventory", dict(sources={}, features={})),
        scene=dst / "initial_3d/Draft.blend",
        code=2,
    )
    require(draft_block["approval_state"] == "BLOCKED", "Draft reached final approval state")
    run("edits", "native_edit", controls, dst / "edits.json", scene=guides)
    tool("reopen", "recheck", controls, guides)
    request = spec(
        "hint",
        dict(points=dict(probe=dict(mirror=True, observations=case["tracks"]["hood6"]["observations"]))),
    )
    tool(
        "measure",
        "measure",
        fixture,
        extra=["--registration", dst / "photos/audit.json", "--request", request],
    )
    tool("interior", "photos", ref / "interior.json")
    tool("wheel", "wheel", ref / "458.json")
    mapped = dst / "wheel.npz"
    call(
        "project",
        [
            *blender,
            dst / "wheel/Wheels.blend",
            "--python-exit-code",
            1,
            "-P",
            skill / "scripts/project.py",
            "--",
            "--out",
            mapped,
            "--ppm",
            64,
            "--frame",
            6,
            3,
            2.2,
            "--tilt",
            37,
            "--yaw",
            48,
            "--bank",
            50,
        ],
    )
    call(
        "drawing",
        [*python, skill / "scripts/drawing.py", "--maps", mapped, "--out", dst / "drawing"],
    )
    call("self_score", [*python, skill / "scripts/score.py", mapped, mapped, dst / "scores"])
    scores = json.loads((dst / "scores/score.json").read_text())
    registered = json.loads((dst / "drawing/plates.json").read_text())
    require(
        {"tilt_fore", "tilt_aft", "bank_p", "bank_n", "yaw_p", "yaw_n"} <= registered["plates"].keys(),
        "Additional inspection plates",
    )
    require(
        all(
            scores[name]["iou"] == 1.0 and scores[name]["p90_depth_mm"] == 0
            for name in ("side", "opposite", "top", "front", "rear")
        ),
        "Projection round trip",
    )
    tool("library", "library")
    trace = tool("traced", "drawings", ref / "drawings.json")
    require(trace["ready_for_panel_trial"] is False, "Drawing validation is guide-only")
    scene = dst / "traced/Guides.blend"
    settings = ["--controls", dst / "traced/controls.json"]
    tool("reference_edges", "edgecheck", ref / "edgecheck.json", scene, settings)
    report = json.loads((dst / "reference_edges/report.json").read_text(encoding="utf8"))
    require(
        len(report["edges"]) == 4
        and all(
            x["unique"] == x["samples"] and x["error_mm"]["maximum"] < 2.0 for x in report["edges"].values()
        ),
        "Synthetic boundary recovery",
    )
    config = json.loads((ref / "edgecheck.json").read_text(encoding="utf8"))
    config["reference"] = str(skill / "assets/validation/Reference.glb")
    config["edges"][0]["span_mm"][0] -= 155
    config["edges"][1]["limit_mm"] = 0.15
    config["edges"][1]["endpoint_mm"] = 0.1
    config["edges"][2]["bounds_mm"] = [[-1300, -700, 750], [-120, 700, 1300]]
    fault = tool("defective_edges", "edgecheck", spec("edge_bad", config), scene, settings, 2)
    require(
        set(["EDGE_COVERAGE", "EDGE_REFERENCE_MISS", "EDGE_NOT_UNIQUE"]) <= set(fault["codes"]),
        "Edge error checks",
    )
    run("crown", "crown", dst / "crown")
    group = dict(
        id="Glass", directory="traced", expected_offset_mm=[0, 0, 0], score="reference_edges/report.json"
    )
    assembly = dict(groups=[group], frame_source="Synthetic study")
    tool("gather", "assemble", spec("groups", assembly))
    tool("assembled", "recheck", dst / "gather/controls.json", dst / "gather/Guides.blend")
    group["expected_offset_mm"][1] = 7
    bad_frame = tool("wrong_frame", "assemble", spec("bad_frame", assembly), code=2)
    require(
        "ASSEMBLY_DATUM" in bad_frame["codes"] and not (dst / "wrong_frame/Guides.blend").exists(),
        "Wrong frame not blocked",
    )
    group["expected_offset_mm"][1] = 0
    group["score"] = "defective_edges/report.json"
    bad_score = tool("bad_source", "assemble", spec("bad_source", assembly), code=2)
    require(
        "SCORE_STALE" in bad_score["codes"] and not (dst / "bad_source/Guides.blend").exists(),
        "Failed reference not blocked",
    )
    run("loft", "loft_trials", dst / "loft")
    run("matched", "strips", dst / "strips")
    run("panels", "panels", dst / "panels")
    run("moves", "moves", dst / "moves", scene=dst / "panels/base.blend")
    run("cabin", "occupant", dst / "occupant")
    run("live", "cut_trials", dst / "open", scene=dst / "crown/positive.blend")
    run("closed", "closed", dst / "closed", scene=dst / "open/uncut.blend")
    run("skin", "skin_trials", dst / "skin", scene=dst / "closed/shell.blend")
    run("compound", "compound", dst / "compound", scene=dst / "closed/shell.blend")
    run(
        "library_transfer",
        "library_transfer",
        dst / "library/VehicleNodes.blend",
        dst / "transfer",
        scene=dst / "closed/shell.blend",
    )
    trial = ["--trial"]
    hints = ["--hints"]
    tool("patch", "loft", ref / "loft.json", extra=trial)
    tool("edit", "place", ref / "place.json", dst / "panels/base.blend", trial + hints)
    tool("splits", "align", ref / "align.json", dst / "strips/open.blend", trial)
    tool("check", "panel", ref / "panel.json", dst / "panels/base.blend")
    tool("rider", "occupant", ref / "occupant.json", dst / "occupant/cabin.blend", hints)
    tool("cut", "cut", ref / "cut.json", dst / "closed/shell.blend", trial)
    tool("final_cut", "cutcheck", ref / "cut.json", dst / "cut/Trial.blend")
    tool("flow", "panel", ref / "shading.json", dst / "cut/Trial.blend", hints)
    catalog = spec("locate", dict(object="Lower", near_mm=[0, -2, 800], limit=5))
    tool("near", "catalog", catalog, dst / "panels/base.blend")
    require(
        json.loads((dst / "near/report.json").read_text())["controls"][0]["vertex"] == 40,
        "Catalog wrong vertex",
    )
    layout = spec(
        "layout",
        dict(root="Study", roles=dict(master=["Lower", "Upper"], panels=["MirrorCase"])),
    )
    tool("layout_check", "organize", layout, dst / "panels/base.blend", trial)
    tool("layout_repeat", "organize", layout, dst / "layout_check/Trial.blend", trial)
    section = spec(
        "comb",
        dict(
            sections=[
                dict(
                    name="lip",
                    left="Lower",
                    right="Upper",
                    center_mm=[0, 0, 800],
                    along=[0, 1, 0],
                    out=[0, 0, 1],
                    span_mm=80,
                    skip_mm=4,
                    limits=dict(height_mm=0.20, angle_deg=1),
                )
            ]
        ),
    )
    tool("section", "sections", section, dst / "panels/base.blend", hints)
    bad = spec("unfit", dict(json.loads((ref / "place.json").read_text()), max_move_mm=0.1))
    tool("refuse_move", "place", bad, dst / "panels/base.blend", trial, 2)
    require(not (dst / "refuse_move/Trial.blend").exists(), "Unsafe move")
    tool("legacy", "rails", ref / "rails.json", code=2)
    run("master_examples", "master_fixture", dst / "master_examples")
    for label in ("Regular", "Detached"):
        folder = dst / "master_examples" / label
        rec = tool(
            "body_" + label,
            "bodycheck",
            folder / "check.json",
            folder / "Body.blend",
            code=0 if label == "Regular" else 2,
        )
        if label == "Detached":
            require("SEPARATE_SKINS" in rec["codes"], "A disconnected sheet passed")
    demo = dst / "seams"
    call("generate_gap", [*python, tests / "seam_fixture.py", demo])
    tool("seam_pose", "photos", demo / "case.json")
    res = tool(
        "gap",
        "seamfit",
        demo / "case.json",
        extra=["--registration", dst / "seam_pose/audit.json", "--request", demo / "request.json", "--hints"],
        code=2,
    )
    require(
        res["codes"] == ["SEAM_REVIEW"] and (dst / "gap/Inspection.blend").is_file(),
        "Missing independent seam proposal",
    )
    report = json.loads((dst / "gap/Inspection.json").read_text())
    require(
        report["Proposal Door direct"]["bezier_to_native_mm"]["maximum"] < 0.05,
        "3D proposal diverges from SubD",
    )
    src = dst / "master_examples/Damaged"
    op = dst / "optical"
    call("contacts", [*python, tests / "optical_body.py", src / "check.json", op])
    tool("optical/registration", "photos", op / "case.json")
    for name in ("Damaged", "Dimple"):
        panel = dst / "master_examples" / name
        run("field_" + name, "shell_math", panel, dst / ("check_" + name), op, scene=panel / "Body.blend")
    gate = tool("without_consent", "bodyfit", src / "check.json", src / "Body.blend", trial, 2)
    require(
        "LINES_OR_APPROVAL_REQUIRED" in gate["codes"] and not (dst / "without_consent/Trial.blend").exists(),
        "Missing consent passed",
    )
    tool("intake", "start", skill / "assets/fixture", code=2)
    require(
        (dst / "intake/project.json").exists() and (dst / "intake/survey.json").exists(),
        "Missing compact survey",
    )
    blocked = tool("survey", "lines", dst / "intake/lineplan.json", guides, ["--controls", controls], 2)
    require(blocked["approval_state"] == "BLOCKED", "A few spatial lines are not full coverage")
    survey = dst / "intake"
    call("draft_input", [*python, tests / "first_pass.py", dst / "photos", survey, skill / "assets/fixture"])
    corners = tool(
        "local_proposals",
        "draft",
        survey / "demo.json",
        extra=["--request", dst / "profiles/proposals.json"],
        code=2,
    )
    require(
        corners["brief"]["subd"]["curves"] == 8
        and corners["brief"]["joins"]["count"] == 5
        and not corners["brief"]["joins"]["review"],
        "Lost corner span or tangency",
    )
    batch = ["--request", survey / "batch.json"]
    rough = tool("draft_first", "draft", survey / "demo.json", extra=batch, code=2)
    require(
        rough["brief"]["curves"] == 6 and "DRAFT_SPAN" in rough["codes"],
        "The whole draft stopped at an unresolved span",
    )
    second = tool(
        "draft_reuse",
        "draft",
        survey / "demo.json",
        extra=batch + ["--previous", dst / "draft_first/overview.json"],
        code=2,
    )
    require(
        second["brief"]["reused_blender"] and not any(second["brief"]["changes"].values()),
        "Unchanged 3D preview not reused",
    )
    modified = json.loads((survey / "batch.json").read_text())
    modified["paths"][0]["marks"][0]["ForeP"][0] += 2.0
    changed = tool(
        "draft_changed",
        "draft",
        survey / "demo.json",
        extra=["--request", spec("changed_guide", modified), "--previous", dst / "draft_first/overview.json"],
        code=2,
    )
    require(
        not changed["brief"]["reused_blender"] and changed["brief"]["changes"]["edited"] == 2,
        "Stale guide cache",
    )
    for action in ("loft", "place", "cut", "align"):
        no = tool(
            "refuse_" + action,
            action,
            spec("unconfirmed_" + action, dict(vehicle="hypothesis", shape_review="approved")),
            src / "Body.blend",
            trial,
            2,
        )
        require(
            "LINES_OR_APPROVAL_REQUIRED" in no["codes"] and "Trial.blend" not in no["artifacts"],
            "Premature surface",
        )


def artist(suite):
    dst, run, tool, spec = suite.dst, suite.run, suite.tool, suite.spec
    suite.call("parts_owner", [*python, tests / "parts_owner_smoke.py"])
    run("artist_capture", "artist_route", dst / "author")
    tool("artist_check", "focus", spec("selected", dict(snapshot="author/focus.npz", views=[{"from":[230,7]}])))
    clean = tool("native_clean", "audit", spec("native-good", dict(objects=["Lid"], subdivision="render")), dst / "author/Audit.blend")
    require(clean["status"]=="PASS" and clean["brief"]["meshes"]==1, "Clean lid rejected")
    bad = tool("native_faults", "audit", spec("native-bad", dict(objects=["Deliberate"], uv="unique")), dst / "author/Audit.blend", code=2)
    require({"UV_OVERLAP","COINCIDENT_CONTROLS","TINY_TRIANGLE"}<=set(bad["codes"]),"Native audit missed planted faults")
    study = tool("studio", "study")
    require(not study["brief"]["finished"] and study["brief"]["max_mm"] < 0.5, "Master changed")
    require(study["brief"]["verified_files"] == 7 and (dst / "studio/guides/Proposals.blend").is_file(),
            "Missing editable guides or an unchecked delivery file")


def route(suite, script, folder):
    suite.call(folder + "_route", [*python, tests / (script + "_route.py"), suite.dst / folder])


def phases(suite):
    suite.phase(host)
    suite.phase(workflow)
    suite.phase(route, "estimate", "estimated")
    suite.phase(Suite.run, "same_cut", "same_cut")
    for name in ("body", "live", "critique", "structure", "converge", "road"):
        suite.phase(route, name, name)
    suite.phase(artist)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("output", type=Path, help="new directory for results")
    parser.add_argument(
        "--lean",
        action="store_true",
        help="use temporary workspaces and keep run.json, up to 16 KiB per step log and failure diagnostics",
    )
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    scratch = TemporaryDirectory(prefix="car-suite-") if args.lean else nullcontext(None)
    with scratch as workspace:
        suite = Suite(args.output.resolve(), workspace)
        phases(suite)
    print("ALL STEPS PASSED", len(suite.stats), flush=True)


if __name__ == "__main__":
    main()
