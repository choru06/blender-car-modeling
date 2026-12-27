"""Small native proposal regressions. Only the integration cases need Blender."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"
sys.path.insert(0, str(SCRIPTS))
from quality import file_id, read, write
from shape import classify
from shape_fit import correct
from shape_native import propose
from shape_view import evaluate, prepare
from shape_warp import apply


def sample(tmp_path):
    src = tmp_path / "original.blend"
    src.touch()
    data = dict(
        points=np.zeros((6, 3)),
        names=np.array(["Body", "Hub"]),
        roles=np.array(["skin", "wheel"]),
        owners=np.array(["a", "b"]),
        materials=np.array(["paint", "rubber"]),
    )
    move = dict(name="lift", axis="Z", at=[0] * 3, radius=[10] * 3, mirror=True, max_mm=5, applied_mm=4)
    field = dict(controls=[move], dimensions={"width": 1800}, lock=[], max_motion_mm=5)
    return src, data, field


@pytest.mark.parametrize("fault", ["prediction", "wheel", "restore"])
def test_reject_bad_readback_even_below_tolerance_for_wheels(tmp_path, fault):
    src, data, field = sample(tmp_path)

    def background(script, args, blend):
        op, spec, output = args
        job = read(spec)
        if op == "propose":
            assert job["locked"] == ["Hub"]
            output.touch()
            write(job["result"], dict(edited=["Body"], key="test", skipped=[], counts=dict(Body=3, Hub=3)))
        else:
            assert op == "verify" and blend.is_file()
            points = apply(data["points"], field, np.arange(6) >= 3)
            if fault == "prediction":
                points[1, 2] += 0.125
            if fault == "wheel":
                points[3, 2] += 0.0001
            points.tofile(output)
            write(job["result"], dict(restored=fault != "restore"))

    report = propose(src, tmp_path, background, {}, data, field)
    assert report["status"] == "FAIL" and report["file"] is None and report["reopened"]
    assert list(tmp_path.iterdir()) == [src]
    if fault == "prediction":
        assert report["max_error_mm"] == 0.125 and report["worst"] == dict(name="Body", vertex=1)
    elif fault == "wheel":
        assert report["locked_max_mm"] == 0.0001
    else:
        assert not report["restored"]


def test_limits_and_empty_fit_do_not_launch_blender(tmp_path):
    src, data, field = sample(tmp_path)
    field["controls"][0]["applied_mm"] = 6
    with pytest.raises(ValueError, match="bound"):
        propose(src, tmp_path, None, {}, data, field)
    field["controls"][0]["applied_mm"] = 0
    report = propose(src, tmp_path, None, {}, data, field)
    assert report["status"] == "REVIEW" and report["file"] is None and list(tmp_path.iterdir()) == [src]


SCENE = """
import bpy, sys
from pathlib import Path
assert bpy.app.background
dest, mode = sys.argv[sys.argv.index("--")+1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
s.unit_settings.system = 'METRIC'
s.unit_settings.scale_length = .01

def panel(name, mesh=None):
    if mesh is None:
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(0,0,0),(20,0,0),(20,0,20),(0,0,20),(5,0,5)], [], [(0,1,2,3)])
        mesh.update()
    ob = bpy.data.objects.new(name, mesh)
    s.collection.objects.link(ob)
    return ob

parent = bpy.data.objects.new("Parent", None)
s.collection.objects.link(parent)
parent.location = (10,-20,30)
parent.scale = (-1.25,.7,1.3)
parent.rotation_euler = (.1,.2,.45)
shell = panel("Shell")
shell.parent = parent
shell.rotation_euler = (.2,.1,-.3)
shell.scale = (1.2,1.4,.75)
shell["marker"] = 123
panel("Hub")
panel("Seal")["owner"] = "front"
panel("Far").location.x = 500
panel("Excluded")
panel("Hidden").hide_render = True
trim = panel("Trim")
trim.shape_key_add(name="Original")
old = trim.shape_key_add(name="Shape proposal", from_mix=False)
for v in old.data:
    v.co.z += 2
old.value = .5
if mode in ("mirror", "unsafe"):
    mirrored=panel("Mirrored")
    for v in mirrored.data.vertices:
        v.co.y=v.co.x*.75
    mirrored.location.x=2
    mod=mirrored.modifiers.new("Vehicle symmetry","MIRROR")
    mod.use_axis=(False,True,False)
    mod.use_clip=True
    if mode=="unsafe":
        mirrored.location.y=1
    else:
        second=trim.modifiers.new("Repeated mix","MIRROR")
        second.use_axis=(False,True,False)
        second.use_mirror_merge=False
if mode == "unsafe":
    panel("Subdiv").modifiers.new("Smooth", "SUBSURF")
    panel("Shared", panel("Twin").data)
    panel("Singular").scale.y = 0
    old.keyframe_insert(data_path="value", frame=1)
    absolute = panel("Absolute")
    absolute.shape_key_add(name="Basis")
    absolute.data.shape_keys.use_relative = False
    source = panel("Library")
    lib = str(Path(dest).with_name("library.blend"))
    bpy.data.libraries.write(lib, {source.data})
    with bpy.data.libraries.load(lib, link=True) as (_, data):
        data.meshes = ["Library"]
    panel("Linked", data.meshes[0])
bpy.ops.wm.save_as_mainfile(filepath=dest, compress=True)
"""

INSPECT = """
import bpy, sys
assert bpy.app.background
objects = bpy.context.scene.objects
for name in ("Hub", "Seal", "Excluded", "Hidden", "Far"):
    assert objects[name].data.shape_keys is None, name
shell = objects["Shell"]
assert shell["marker"] == 123 and shell.parent.name == "Parent"
assert tuple(shell.data.vertices[2].co) == (20,0,20)
name = sys.argv[-1]
keys = shell.data.shape_keys.key_blocks
assert len(keys) == 2 and keys[name].value == 1
delta = shell.matrix_world.to_3x3() @ (keys[name].data[0].co - keys[0].data[0].co)
assert max(abs(delta.x),abs(delta.y)) < .00001 and .1 < delta.z < 1.1, delta
keys = objects["Trim"].data.shape_keys.key_blocks
assert len(keys) == 3 and keys["Shape proposal"].value == .5 and keys[name].value == 1
assert keys["Shape proposal"].data[0].co.z == 2
"""


def fixture(tmp_path, mode):
    exe = shutil.which(os.environ.get("BLENDER_EXE", "blender"))
    if not exe:
        pytest.skip("Set BLENDER_EXE for native proposal integration")

    def background(script, args, blend):
        cmd = [
            exe,
            "-b",
            "--factory-startup",
            "--disable-autoexec",
            *([blend] if blend else []),
            "--python-exit-code",
            "1",
            "-P",
            SCRIPTS / script,
            "--",
            *args,
        ]
        proc = subprocess.run(
            list(map(str, cmd)),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1"),
            timeout=60,
        )
        assert not proc.returncode, proc.stdout.decode("utf8", errors="replace")[-2000:]

    src, dst = tmp_path / "original.blend", tmp_path / "out"
    dst.mkdir()
    make = tmp_path / "create.py"
    make.write_text(SCENE, encoding="utf8")
    background(make, [src, mode], None)
    options = dict(exclude=["Excluded"])
    write(tmp_path / "options.json", options)
    background("shape_scene.py", ["capture", tmp_path / "options.json", tmp_path / "mesh.npz"], src)
    with np.load(tmp_path / "mesh.npz", allow_pickle=False) as z:
        data = dict(z)
    classify(data, [dict(match=["Hub"], role="wheel")])
    dimensions = dict(length=4000, width=1800)
    view = dict(
        ortho="side",
        size=[320, 200],
        origin=[160, 160],
        px_per_m=100,
        features=dict(top=dict(parts="Trim", edge="up", mark=[[170, 138]], mm=1)),
    )
    cases = prepare(data, {"side": view}, dimensions, tmp_path)
    rows = evaluate(data["points"], cases)
    assert rows[0]["info"]["seen"] == [170, 139]  # 21 scene units == 210 mm
    move = dict(name="raise", axis="Z", at=[100, 0, 210], radius=[2000] * 3, max_mm=20)
    _, _, field = correct(data, cases, rows, [move], dict(lock=["owner:front"]), [], dimensions)
    assert 9 < field["max_motion_observed_mm"] < 11
    return src, dst, background, options, data, field


def test_edit_reopen_and_restore_transformed_mesh(tmp_path):
    args = fixture(tmp_path, "normal")
    src, dst, background, _, _, field = args
    before = file_id(src)
    report = propose(*args)
    assert report["status"] == "PASS" and report["reopened"] and report["restored"], report
    assert report["edited"] == ["Shell", "Trim"] and report["locked"] == ["Hub", "Seal"]
    assert report["max_error_mm"] < 0.001 and report["locked_max_mm"] == 0
    assert report["max_motion_mm"] == pytest.approx(field["max_motion_observed_mm"], abs=0.001)
    out = dst / "Proposed.blend"
    assert list(dst.iterdir()) == [out] and file_id(src) == before
    inspect = tmp_path / "inspect_saved.py"
    inspect.write_text(INSPECT, encoding="utf8")
    background(inspect, [report["key"]], out)
    saved = file_id(out)
    with pytest.raises(ValueError, match="fresh"):
        propose(*args)
    assert file_id(out) == saved


def test_unsupported_meshes_refuse_partial_save(tmp_path):
    args = fixture(tmp_path, "unsafe")
    report = propose(*args)
    assert report["status"] == "REVIEW" and not report["file"] and not list(args[1].iterdir())
    skipped = {item["name"]: item["reason"] for item in report["skipped"]}
    assert "world Y=0" in skipped["Mirrored"]
    for part, reason in [
        ("Subdiv", "SUBSURF"),
        ("Shared", "shared"),
        ("Singular", "singular"),
        ("Trim", "animation"),
        ("Absolute", "absolute"),
        ("Linked", "linked"),
    ]:
        assert reason in skipped[part], skipped


def test_mirror_verify_cage_and_both_halves(tmp_path):
    args = fixture(tmp_path, "mirror")
    report = propose(*args)
    assert report["status"] == "PASS" and report["restored"] and "Mirrored" in report["edited"], report
    assert report["max_error_mm"] < 0.001 and report["locked_max_mm"] == 0
    probe = tmp_path / "mirror_verify.py"
    probe.write_text(
        """
import bpy
o=bpy.context.scene.objects['Mirrored']
assert len(o.modifiers)==1 and o.modifiers[0].type=='MIRROR'
assert len(o.data.vertices)==5
assert len(o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices)>5
assert len(bpy.context.scene.objects['Trim'].data.shape_keys.key_blocks)==3
""",
        encoding="utf8",
    )
    args[2](probe, [], args[1] / "Proposed.blend")


def test_mirror_refuses_asymmetric_edit(tmp_path):
    args = fixture(tmp_path, "mirror")
    args[-1]["controls"][0]["mirror"] = False
    report = propose(*args)
    assert report["status"] == "REVIEW" and not report["file"]
    assert any("symmetric moves" in row["reason"] for row in report["skipped"])
