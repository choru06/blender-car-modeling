"""Blender-side, in-process integration of the agent tools. Run from run_suite."""

import sys
import warnings
from pathlib import Path
import numpy as np
import bpy
from mathutils import Matrix, Vector
from bpy_extras.object_utils import world_to_camera_view

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "blender-car-modeling/scripts"))
from car_tools import Shots, Skin, patch, panel, revolve, mesh, three_sided, arch_rows, relief_key
from focus_capture import capture

dst = Path(sys.argv[sys.argv.index("--") + 1])
# A small curved panel and a separate return with matched knots.
u = np.linspace(-750, 750, 11)
w = np.linspace(0, 1, 6)
lower = np.c_[u, 815 - 21 * (u / 750) ** 2, 350 + u * 0.02]
upper = np.c_[u, 840 - 20 * (u / 750) ** 2, 950 + u * 0.04]
ends = [
    lower[i] + w[:, None] * (upper[i] - lower[i]) + np.c_[w * 0, 28 * w * (1 - w), w * 0] for i in (0, -1)
]
rows = patch(lower, upper, *ends)
obj = panel("Quarter", rows, [0, 1, 0], mirror=True)
assert len(obj.data.polygons) == 50 and all(p.normal.y > 0 for p in obj.data.polygons)
assert [m.type for m in obj.modifiers] == ["MIRROR", "SUBSURF"]
obj.matrix_world = Matrix.Translation((0.05, 0, 0))
bpy.context.view_layer.update()
current = bpy.context.view_layer.objects.active
before = len(bpy.data.objects)
found = capture({"objects": ["Quarter"]}, dst)
assert len(found) == 1 and found[0]["quads"] == 50
assert len(bpy.data.objects) == before and bpy.context.view_layer.objects.active == current
with np.load(dst / "focus.npz") as d:
    assert np.isclose(d["0_base"][:, 0].min(), -700)
    assert len(d["0_reflections"]) == 1 and len(d["0_tri"]) == 3200
    assert d["0_points"][:, 1].min() < -750 and d["0_points"][:, 1].max() > 750
paint = bpy.data.materials.new("test finish")
obj.data.materials.append(paint)
front = Skin(obj, "right", paint.name)
back = Skin([obj], "left")
uv = [[-340, 450], [-260, 635], [-125, 690], [50, 700], [220, 633], [285, 442]]
bands = front.rows(uv, [22, 45, 68])
assert bands.shape == (4, 6, 3)
assert np.allclose(bands[:, :, 1], -back.rows(uv, [22, 45, 68])[:, :, 1], atol=1e-4)
strip = front.strip("Arch", uv, [22, 45, 68], lift_mm=[0, 2, 1, 0])
assert len(strip.data.polygons) == 15 and all(p.normal.y > 0 for p in strip.data.polygons)
assert not strip.modifiers and len(obj.data.polygons) == 50
assert np.allclose(np.array(strip.data.vertices[6].co) * 1000, bands[1, 0] + [0, 2, 0], atol=1e-4)
pocket = back.strip("Door handle", [[-135, 616], [125, 616], [125, 680], [-135, 680], [-135, 616]], [4, 12])
assert len(pocket.data.vertices) == 12 and all(p.normal.y < 0 for p in pocket.data.polygons)
wheel = revolve("Bead", [[216, -80], [244, -80], [244, 80], [216, 80]], [-900, 820, 355], segments=24)
assert len(wheel.data.polygons) == 96 and np.allclose(wheel.location, [-0.9, 0.82, 0.355])
scene = bpy.context.scene
initial = scene.camera
pose = Matrix.Translation((0.2, -1.7, 4.32)) @ Matrix.Rotation(0.36, 4, "X")
ref = dict(width=1330, height=870, f_px=1340, principal=[650, 455], matrix_world=np.array(pose).tolist())
shots = Shots({"P1": ref})
cam = shots.camera("P1")
assert scene.camera == initial and list(cam["reference_size_px"]) == [1330, 870]
for w, h, scale in [(1330, 870, 1.0), (870, 1330, 0.01)]:
    scene.unit_settings.scale_length = scale
    shots = Shots({"Side": dict(ref, width=w, height=h, principal=[w * 0.48, h * 0.52])})
    cam = shots.camera("Side", activate=True)
    bpy.context.view_layer.update()
    assert scene.camera == cam and scene.render.resolution_y == h
    for xyz in ([510, -860, 540], [-212, 832, 475], [45, 88, 1020]):
        point = Vector(xyz) / (scene.unit_settings.scale_length * 1000)
        native = world_to_camera_view(scene, cam, point)
        assert np.max(np.abs(shots.pixel("Side", xyz) - [native.x * w, (1 - native.y) * h])) < 0.002
A, B, C = [[-300, 800, 930], [-200, 810, 930], [-254, 788, 1020]]
edges = [np.linspace(a, b, 7) for a, b in [(A, B), (B, C), (C, A)]]
net = three_sided(*edges, [0, 1, 0])
lid = mesh("Lid", *net, level=2)
assert len(lid.data.polygons) == 27 and not lid.data.validate()
# Folds can be easy to miss beneath a smooth limit surface. Default to a
# warning. A chosen lower bound must reject before allocating a datablock.
base = len(bpy.data.objects), len(bpy.data.meshes)
fold = [[[-1, 800, 0], [2, 800, 0]], [[-1, 800, 3], [0, 800, 1]]]
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", RuntimeWarning)
    trial = panel("Sketch", fold, [0, 1, 0], level=0)
    assert any("Sketch" in str(w.message) and "Face 0" in str(w.message) for w in caught)
    data = trial.data
    bpy.data.objects.remove(trial, do_unlink=True)
    bpy.data.meshes.remove(data)
for options in [dict(min_corner=0), dict(min_corner=0.3), dict(level=(1, 8)), dict(level=-2)]:
    try:
        panel("Sketch", fold, [0, 1, 0], **options)
        raise AssertionError("Invalid panel accepted")
    except ValueError:
        assert base == (len(bpy.data.objects), len(bpy.data.meshes))
opening = [[-315, 155], [-315, 326], [-224, 547], [0, 641], [224, 547], [315, 326], [315, 155]]
band = arch_rows(opening, [[-420, 740], [0, 770], [420, 740]])
part = panel("Wing", np.insert(band, 1, 843, axis=2), [0, 1, 0], level=(1, 2), min_corner=0.3)
mod = part.modifiers[0]
assert mod.levels == 1 and mod.render_levels == 2 and len(part.data.polygons) == 18
assert all(p.normal.y > 0 for p in part.data.polygons)
data = part.data
bpy.data.objects.remove(part, do_unlink=True)
bpy.data.meshes.remove(data)
# Two nominally adjacent sheets with split controls, stacked UVs and one collapsed evaluated triangle.
test_mesh = bpy.data.meshes.new("Known faults")
test_mesh.from_pydata(
    [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 1, 0), (1, 0, 0), (1, 1, 0), (2, 0, 0)],
    [],
    [(0, 1, 2), (3, 4, 5), (0, 1, 6)],
)
test_mesh.update()
layer = test_mesh.uv_layers.new(name="Test")
layer.data.foreach_set(
    "uv",
    np.array(
        [[0.1, 0.1, 0.4, 0.1, 0.1, 0.4], [0.1, 0.1, 0.4, 0.1, 0.1, 0.4], [0.6, 0.6, 0.9, 0.6, 0.6, 0.9]],
        np.float32,
    ).ravel(),
)
test_ob = bpy.data.objects.new("Deliberate", test_mesh)
bpy.context.collection.objects.link(test_ob)
bpy.ops.wm.save_as_mainfile(filepath=str((dst / "Audit.blend").resolve()), copy=True)
print("Authoring helpers and in-process capture passed")
# Reversible signs on the mirrored, translated quarter. Run after saving the audit fixture.
scene.unit_settings.scale_length = 1.0
v0 = np.array([v.co[:] for v in obj.data.vertices])
n0 = len(obj.data.polygons)
key = relief_key(obj, "right", [50,650], [330,250], 12)
assert key.value == 0 and key.slider_min == -1 and key.slider_max == 1
for val, expected in [(-1,"recessed"), (1,"raised"), (0,"flat")]:
    key.value = val
    bpy.context.view_layer.update()
    for side, original in [("right",front),("left",back)]:
        trial = Skin(obj,side).relief([-580,650], [680,650],master=original)
        assert trial["sign"] == expected, (side,val,trial)
assert n0 == len(obj.data.polygons)
assert np.array_equal(v0, np.array([v.co[:] for v in obj.data.vertices]))
print("Both mirrored relief directions and return to basis passed")
