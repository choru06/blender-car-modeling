"""Parametric independent seam fixture for evaluated Blender panels."""

from pathlib import Path
import sys, copy
import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"))
from panel_audit import inspect, markers
from quality import write

out = Path(sys.argv[-1])
assert bpy.app.background and not bpy.data.filepath
out.mkdir()
bpy.ops.wm.read_factory_settings(use_empty=True)


def make(name, side):
    v = []
    faces = []
    for i in range(21):
        for j in range(4):
            k = len(v)
            v.append((i * 0.05 - 0.5, side * (0.002 + 0.1 * j), 0.8 + 0.06 * (i / 20 - 0.5) ** 2))
            if i and j:
                f = [k - 5, k - 1, k, k - 4]
                faces.append(f if side > 0 else f[::-1])
    m = bpy.data.meshes.new(name)
    m.from_pydata(v, [], faces)
    m.update()
    obj = bpy.data.objects.new(name, m)
    bpy.context.collection.objects.link(obj)
    mod = obj.modifiers.new("SubD", "SUBSURF")
    mod.levels = mod.render_levels = 2
    mod.boundary_smooth = "PRESERVE_CORNERS"
    return obj


a = make("Lower", -1)
b = make("Upper", 1)
bpy.ops.mesh.primitive_cube_add(size=0.03, location=(0, 0.375, 0.92))
bpy.context.object.name = "MirrorCase"
dim = lambda mm: dict(target_mm=mm, tolerance_mm=0.2, basis="Exclude mirror", exclude=["MirrorCase"])
cfg = dict(
    panels=[dict(object="Lower", symmetry_mm=0.2, mirror_peer="Upper"), dict(object="Upper")],
    envelope=dict(include=["*"], length=dim(1000), width=dim(604), height=dict(dim(815), ground_mm=0)),
    stations=[
        dict(
            objects=["Lower", "Upper"],
            x_mm=0,
            targets=dict(width_mm=604, z_max_mm=800),
            tolerance_mm=0.2,
        )
    ],
    seams=[
        dict(
            id="center",
            a="Lower",
            b="Upper",
            out=[0, 0, 1],
            points_mm=[[-430, 0, 805], [430, 0, 805]],
            samples=35,
            gap_range_mm=[3.7, 4.3],
            max_flush_mm=0.25,
            max_offset_mm=0.25,
            max_variation_mm=0.25,
        )
    ],
)
write(out / "spec.json", cfg)
bpy.ops.wm.save_as_mainfile(filepath=str((out / "base.blend").resolve()))
cases = {}


def run(name, needed, cfg=cfg):
    r = inspect(cfg)
    codes = set(i["code"] for i in r["issues"])
    print(name, r["status"], codes)
    assert set(needed) <= codes, (name, codes, needed)
    if not needed:
        assert not codes, r["issues"]
    write(out / (name + ".json"), r)
    cases[name] = sorted(codes)
    return r


r = run("clear", [])
assert abs(r["seams"][0]["width_range_mm"][1] - 4) < 0.001
assert r["envelope"]["width"]["all_parts"]["span_mm"] > 690
assert r["status"] == "PASS"
density = r["panels"]["Lower"]["density"]
assert 1.95 < density["edge_ratio_p95"] < 2.05
assert density["stack"][0]["type"] == "SUBSURF"
assert density["stack"][0]["render_levels"] == 2
cfg2 = copy.deepcopy(cfg)
cfg2["panels"][0]["max_edge_ratio"] = 1.8
run("spacing", ["CAGE_SPACING"], cfg2)
for attr in ("bevel_weight_edge", "crease_edge"):
    a.data.attributes.new(attr, "FLOAT", "EDGE").data[0].value = .45
mod = a.modifiers.new("Local bevel", "BEVEL")
mod.limit_method = "WEIGHT"
mod.width = .0005
mod.segments = 3
from cage_inspect import inspect as inspect_cage
measured = inspect_cage(a, {}, [], 1000)
assert measured["overlap_edge_ids"] == [0] and measured["stack"][-1]["segments"] == 3
mod.offset_type = "PERCENT"
assert "percent" in inspect_cage(a, {}, [], 1000)["stack"][-1]
a.modifiers.remove(mod)
for attr in ("bevel_weight_edge", "crease_edge"):
    a.data.attributes.remove(a.data.attributes[attr])

# An off-centre strip whose cage sits below the lips. Only the modifier rises above them.
lip_z = r["stations"][0]["values"]["z_max_mm"] / 1000
mesh = bpy.data.meshes.new("Strip")
mesh.from_pydata(
    [(-0.01, -0.0002, 0), (0.01, -0.0002, 0), (0.01, 0.0002, 0), (-0.01, 0.0002, 0)],
    [],
    [(0, 1, 2, 3)],
)
strip = bpy.data.objects.new("Strip", mesh)
bpy.context.collection.objects.link(strip)
strip.display_type = "WIRE"
strip.location = (0, 0.001, lip_z - 0.001)
mod = strip.modifiers.new("Raised", "SOLIDIFY")
mod.offset = 1
mod.thickness = 0.002
try:
    r = run("raised_wire", ["SEAM_OBSTRUCTED"])
    assert r["status"] == "FAIL" and len(r["issues"]) == 1
    hit = r["issues"][0]
    assert hit["object"] == strip.name and hit["station"] == 17 and hit["affected"] == 1
    assert abs(hit["depth_mm"] + 1) < 0.001, hit
    assert r["seams"][0]["samples"][17]["obstruction"]["object"] == strip.name
    strip.hide_render = True
    run("hidden_wire", [])
    strip.hide_render = False
    strip.modifiers.remove(mod)
    strip.scale = (46, 15, 1)
    strip.location.y = 0
    run("backing", [])
    strip.location.z = lip_z
    r = run("level_cover", ["SEAM_OBSTRUCTED"])
    assert r["status"] == "FAIL" and abs(r["issues"][0]["depth_mm"]) < 0.001
    # One bank now covers the entire search bracket. The third object cannot replace its edge.
    b.location.y = -0.016
    r = run("missing_with_cover", ["SEAM_UNMEASURED"], dict(seams=cfg["seams"]))
    assert r["status"] == "REVIEW" and r["seams"][0]["coverage"] == 0
    assert cases["missing_with_cover"] == ["SEAM_UNMEASURED"]
finally:
    b.location.y = 0
    bpy.data.objects.remove(strip, do_unlink=True)
    bpy.data.meshes.remove(mesh)

# A bevelled curve and non-default scene scale must use the same physical depth convention.
scene = bpy.context.scene
scale = scene.unit_settings.scale_length
col = bpy.data.collections.new("Tube helpers")
scene.collection.children.link(col)
curve = bpy.data.curves.new("Tube", "CURVE")
curve.dimensions = "3D"
curve.bevel_depth = 0.001
line = curve.splines.new("POLY")
line.points.add(1)
for p, x in zip(line.points, (-0.01, 0.01)):
    p.co = (x, 0, lip_z, 1)
tube = bpy.data.objects.new("Tube", curve)
col.objects.link(tube)
try:
    scene.unit_settings.scale_length = 0.5
    scaled = dict(
        cfg["seams"][0],
        gap_range_mm=[1.8, 2.2],
        points_mm=[[-215, 0, 402.5], [215, 0, 402.5]],
    )
    test = dict(seams=[scaled])
    r = run("scaled_tube", ["SEAM_OBSTRUCTED"], test)
    hit = r["issues"][0]
    assert hit["object"] == tube.name and abs(hit["depth_mm"] + 0.5) < 0.001, hit
    col.hide_render = True
    run("hidden_collection", [], test)
finally:
    scene.unit_settings.scale_length = scale
    bpy.data.objects.remove(tube, do_unlink=True)
    bpy.data.curves.remove(curve)
    bpy.data.collections.remove(col)
run("restored", [])
b.location.y = 0.003
b.location.z = 0.001
r = run(
    "shift",
    [
        "SEAM_WIDTH",
        "SEAM_FLUSH",
        "SEAM_WANDER",
        "PANEL_ASYMMETRY",
        "STATION_DRIFT",
        "BOUNDING_DIMENSION",
    ],
)
markers(r, out / "marked.blend")
b.location.y = -0.005
b.location.z = 0
run("crossed", ["PANEL_OVERLAP"])
b.location.y = 0
b.data.vertices[40].co.y += 0.003
b.data.update()
run("local", ["SEAM_TAPER", "SEAM_WIDTH"])
b.data.vertices[40].co.y -= 0.003
b.data.update()
cfg2 = copy.deepcopy(cfg)
cfg2["seams"][0]["orientation"] = -1
run("reverse", ["SEAM_UNMEASURED"], cfg2)
cfg2 = copy.deepcopy(cfg)
cfg2["envelope"]["width"]["exclude"] = []
run("accessory", ["BOUNDING_DIMENSION"], cfg2)
b.modifiers[0].levels = 1
run("preview", ["PREVIEW_MISMATCH"])
b.modifiers[0].levels = 2
run("reset", [])
write(out / "tests.json", cases)
