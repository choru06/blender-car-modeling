"""Exercise evaluated geometry in a single disposable Blender process, without a saved scene."""

import os
from pathlib import Path
import shutil
import subprocess
import sys


def test_evaluated_audit(tmp_path):
    import pytest

    exe = shutil.which(os.environ.get("BLENDER_EXE", "blender"))
    if not exe:
        pytest.skip("Set BLENDER_EXE to run the evaluated mesh audit")
    cmd = [exe, "-b", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1"]
    proc = subprocess.run(
        [*cmd, "-P", str(Path(__file__).resolve())],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1"),
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout.decode(errors="replace")[-2000:]
    assert b"Evaluated audit OK" in proc.stdout


if __name__ == "__main__":
    import bpy

    if not bpy.app.background or bpy.data.filepath:
        raise RuntimeError("Use a fresh background Blender session without an input file")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
    import surface_audit as audit

    scene = bpy.context.scene
    mesh = bpy.data.meshes.new("Panel")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    uv = mesh.uv_layers.new(name="Paint")
    for loop, point in zip(uv.data, mesh.vertices):
        loop.uv = point.co.xy
    panel = bpy.data.objects.new("Panel", mesh)
    scene.collection.objects.link(panel)
    shell = bpy.data.objects.new("Shell", mesh)
    scene.collection.objects.link(shell)
    bpy.context.view_layer.update()
    spec = dict(objects=["Panel", "Shell"], uv="shared")
    on = dict(spec, evaluated=True)
    assert audit.run(on)["status"] == "PASS"

    # Solidify duplicates the border UVs on its new side walls. Only one instance changes.
    mod = shell.modifiers.new("Thickness", "SOLIDIFY")
    mod.thickness = 0.1
    legacy = audit.run(spec)
    assert legacy == audit.run(dict(spec, evaluated=False))
    assert legacy["status"] == "PASS" and "topology" not in legacy["brief"]
    assert "evaluated" not in legacy["instances"]["Shell"]
    audit.BATCH = 3  # first collapsed triangles fall outside the first batch
    result = audit.run(on)
    assert result["status"] == "FAIL"
    assert len(result["meshes"]) == 1 and result["meshes"]["Panel"]["uv"]["flat"] == 0
    assert result["instances"]["Panel"]["evaluated"]["collapsed_uv"] == 0
    data = result["instances"]["Shell"]["evaluated"]
    assert data["collapsed_uv"] == 8 and data["first_collapsed_uv_face"] == 2, data
    totals = result["brief"]["topology"]
    assert (totals["quads"], totals["invalid_quads"]) == (7, 0)
    assert (totals["uv_triangles"], totals["collapsed_uv"]) == (14, 8)
    (issue,) = result["issues"]
    assert (issue["code"], issue["where"], issue["face"], issue["count"]) == ("EVAL_COLLAPSED_UV", "Shell", 2, 8)

    mod.show_viewport = False
    assert audit.run(dict(on, subdivision="viewport"))["brief"]["topology"]["collapsed_uv"] == 0
    assert audit.run(dict(on, uv="skip"))["brief"]["topology"]["collapsed_uv"] == 8
    assert not mod.show_viewport
    sub = panel.modifiers.new("Detail", "SUBSURF")
    sub.levels, sub.render_levels = 0, 1
    assert audit.run(dict(on, objects=["Panel"]))["brief"]["topology"]["quads"] == 4
    assert sub.levels == 0
    panel.modifiers.remove(sub)

    # The material's default UV layer may differ from the cage's active editing layer.
    render = mesh.uv_layers.new(name="Render", do_init=False)
    render.active_render = True
    mesh.uv_layers.active_index = 0
    result = audit.run(dict(on, objects=["Panel"]))
    assert result["meshes"]["Panel"]["uv"]["flat"] == 0
    assert result["instances"]["Panel"]["evaluated"]["uv_layer"] == "Render"
    assert result["brief"]["topology"]["collapsed_uv"] == 2
    mesh.uv_layers.remove(render)
    mesh.uv_layers.remove(mesh.uv_layers.active)
    mesh.update()
    result = audit.run(dict(objects=["Panel"], evaluated=True))
    assert result["status"] == "REVIEW", result["issues"]

    mixed = bpy.data.meshes.new("Mixed")
    mixed.from_pydata(
        [(0, 0, 0), (1, 0, 0), (0, 1, 0), (2, 0, 0), (3, 0, 0), (2.2, 0.2, 0), (2, 1, 0)],
        [], [(0, 1, 2), (3, 4, 5, 6)],
    )
    scene.collection.objects.link(bpy.data.objects.new("Mixed", mixed))
    bpy.context.view_layer.update()
    result = audit.run(dict(objects=["Mixed"], evaluated=True))
    data = result["instances"]["Mixed"]["evaluated"]
    assert data["invalid_quads"] == 1 and data["first_invalid_quad_face"] == 1
    assert {i["code"] for i in result["issues"]} == {"EVAL_MISSING_UV", "EVAL_INVALID_QUAD"}
    assert result["brief"]["topology"]["missing_uv"] == 1

    # The first triangle is mirrored and small, above the evaluated cutoff but below the cage cutoff.
    layer = mixed.uv_layers.new(name="Test", do_init=False)
    layer.data[1].uv = (1, 0)
    layer.data[2].uv = (0, -2e-13)
    mixed.update()
    spec = dict(objects=["Mixed"], evaluated=True, uv="shared")
    result = audit.run(spec)
    assert result["meshes"]["Mixed"]["uv"]["flat"] == 3
    assert result["instances"]["Mixed"]["evaluated"]["first_collapsed_uv_face"] == 1
    assert result["brief"]["topology"]["collapsed_uv"] == 2
    layer.data[2].uv = (0, 0.5e-13)
    mixed.update()
    assert audit.run(spec)["brief"]["topology"]["collapsed_uv"] == 3
    layer.data[2].uv = (0, float("nan"))
    mixed.update()
    result = audit.run(spec)
    assert result["brief"]["topology"]["nonfinite_uv"] == 1
    assert result["brief"]["topology"]["collapsed_uv"] == 2
    assert next(i for i in result["issues"] if i["code"] == "EVAL_NONFINITE_UV")["face"] == 0

    # A zero corner score must also fail. Keep processing when another mesh has no faces.
    mixed.vertices[5].co = (2.5, 0.5, 0)
    mixed.update()
    scene.collection.objects.link(bpy.data.objects.new("EmptyMesh", bpy.data.meshes.new("EmptyMesh")))
    bpy.context.view_layer.update()
    result = audit.run(dict(objects=["EmptyMesh", "Mixed"], evaluated=True))
    assert result["brief"]["topology"]["invalid_meshes"] == 1
    assert result["brief"]["topology"]["invalid_quads"] == 1
    assert any(i["code"] == "INVALID_EVALUATION" and i["where"] == "EmptyMesh" for i in result["issues"])
    print("Evaluated audit OK")
