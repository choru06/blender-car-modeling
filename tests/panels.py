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
