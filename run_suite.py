"""Reproduce all test runs in a caller supplied, new output directory. No network."""

from pathlib import Path
import os, sys, subprocess, json, shutil, time

root = Path(__file__).resolve().parent
dst = Path(sys.argv[1]).resolve()
dst.mkdir(parents=True, exist_ok=False)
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
stats = []


def call(label, cmd, code=0):
    print(label, flush=True)
    start = time.monotonic()
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        OPENCV_OPENCL_RUNTIME="disabled",
    )
    with (dst / (label + ".log")).open("w") as log:
        proc = subprocess.run(
            [str(x) for x in cmd],
            cwd=root,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    stats.append(
        dict(
            label=label,
            seconds=round(time.monotonic() - start, 2),
            observed=proc.returncode,
            expected=code,
            passed=proc.returncode == code,
        )
    )
    (dst / "run.json").write_text(json.dumps(stats, indent=2))
    if proc.returncode != code:
        print((dst / (label + ".log")).read_text(encoding="utf-8", errors="replace")[-1600:])
        raise RuntimeError(label)


def run(label, test, *args, scene=None):
    call(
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


def tool(label, action, js=None, scene=None, extra=(), code=0):
    call(
        label,
        [
            *car,
            action,
            *([js] if js else []),
            dst / label,
            *(["--blend", scene] if scene else []),
            *extra,
        ],
        code,
    )
    return json.loads((dst / label / "result.json").read_text(encoding="utf8"))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def spec(name, obj):
    p = dst / (name + ".json")
    p.write_text(json.dumps(obj, indent=2))
    return p


call("doctor", [*car, "doctor"])
call(
    "host",
    [
        *python,
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        tests / "test_photos.py",
        tests / "test_wheels.py",
        tests / "test_seamfit.py",
        tests / "test_envelope.py",
        tests / "test_workflow.py",
        tests / "test_cabin.py",
        tests / "test_drawings.py",
        "--tb=short",
    ],
)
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
blocked = tool("survey", "lines", dst / "intake/lineplan.json", guides, ["--controls", controls], 2)
require(blocked["approval_state"] == "BLOCKED", "A few spatial lines are not full coverage")
survey = dst / "intake"
call("draft_input", [*python, tests / "first_pass.py", dst / "photos", survey, skill / "assets/fixture"])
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
print("ALL STEPS PASSED", len(stats), flush=True)
