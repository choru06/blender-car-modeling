"""Character lines are plain edges in the net and rolls in the modifiers: a radius for each line, changed at any time, and nothing of it in the mesh"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
CODE = next(p for p in (HERE / "scripts", HERE / "blender-car-modeling" / "scripts") if p.exists())
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import finish  # noqa: E402
import thrift  # noqa: E402
from test_finish import plan, sheet  # noqa: E402

LOOK = [["*", "paint"]]


def body(folder, radius=12.0):
    """A sheet folded by 40 degrees along x = 160 and cut by a gap along x = 320. The fold runs out over the rim and down its lip"""
    fold = lambda x, y: -np.tan(np.radians(20)) * np.abs(x - 160)
    P, Q, i = sheet(nx=9, ny=7, z=fold)
    crease = [(i(4, b), i(4, b + 1)) for b in range(6)]
    cut = [(i(a, 3), i(a + 1, 3)) for a in range(8)]
    line = lambda ids: np.stack([np.interp(np.linspace(0, len(ids) - 1, 160), range(len(ids)), c) for c in P[ids].T], 1)
    lines = {"Ridge": (crease, line([i(4, b) for b in range(7)])), "Shut": (cut, line([i(a, 3) for a in range(9)]))}
    d = plan(P, Q, ["Low" if y < i(0, 3) else "High" for y in (Q % 7).min(1)], part=cut, roll=crease, lines=lines, radius=radius)
    r = finish.skin(d, {n: x for n, (_, x) in lines.items()}, LOOK, 3)
    finish.save(folder / "finished.npz", r, LOOK, plain=folder / "plain.npz")
    return r


def test_the_net_has_one_edge_where_the_roll_will_be(tmp_path):
    r = body(tmp_path)
    p, f = r["plain"], r["plain"]["fillets"]
    assert f["names"] == ["Ridge"] and f["radius"] == [12.0] and len(p["quads"]) == len(r["quads"])
    X = p["points"][f["edge"]]
    top = X[np.abs(X[:, :, 2]).max(1) < 0.3]
    assert len(top) > 40 and np.abs(top[:, :, 0] - 160).max() < 0.3, "the edge itself is there, not cut off"
    assert (X[:, :, 2].min(1) < -3).any(), "and it goes on down the lip of the gap"
    assert abs(np.median(f["reach"]) - np.tan(np.radians(20))) < 0.03, "mm of metal that a mm of radius takes, on both sides"
    near = p["points"][(np.abs(p["points"][:, 0] - 160) > 0.5) & (np.abs(p["points"][:, 0] - 160) < 12 * np.tan(np.radians(20)) * np.cos(np.radians(20))) & (p["kind"][0] == 0)]
    assert len(near) == 0, "no row lies where the roll goes"
    N = p["corner_normal"]
    at = np.isin(p["quads"], np.unique(f["edge"])) & (p["kind"] == 0)[:, None]
    left = p["points"][p["quads"]].mean(1)[:, 0] < 160
    for side, sign in ((left, -1), (~left, 1)):
        n = N[at & side[:, None]]
        assert np.degrees(np.arccos(np.clip(n @ [sign * np.sin(np.radians(20)), 0, np.cos(np.radians(20))], -1, 1))).max() < 3.5, "each side keeps its own way up to the edge"


def test_few_squares_keep_the_edge_and_its_line(tmp_path):
    body(tmp_path)
    said = thrift.write(tmp_path)
    with np.load(tmp_path / "light.npz") as z:
        few = {k: z[k] for k in z.files}
    assert said["light"] < 0.2 * said["finished"], said  # two plain sheets: only their lips need more than one square
    E = few["points"][few["fold_edge"]]
    long = np.linalg.norm(E[:, 0] - E[:, 1], axis=1)
    top = E[:, :, 2].min(1) > -1
    assert abs(long[top].sum() - 2 * 236) < 8, long[top].sum()  # both halves of the car, less the gap
    assert few["corner_normal"].shape == (len(few["quads"]), 4, 3)


@pytest.mark.skipif(not shutil.which(os.environ.get("BLENDER_EXE", "blender")), reason="needs Blender")
def test_the_radius_is_a_number_in_the_file(tmp_path):
    """Blender rolls the edge. Another number, another roll, and the mesh behind it is the same"""
    r = body(tmp_path)
    thrift.write(tmp_path)
    (tmp_path / "try.py").write_text(f"""
import sys, json
import numpy as np
sys.path.insert(0, {str(CODE)!r})
import bpy, live_build
bpy.ops.wm.read_factory_settings(use_empty=True)
for n in ("paint", "seal"):
    bpy.data.materials.new(n)
cage = bpy.data.objects.new("Cage", bpy.data.meshes.new("Cage"))
bpy.context.scene.collection.objects.link(cage)
ob = live_build.finished({str(tmp_path / "light.npz")!r}, cage)
told = live_build.rolls(ob)
def seen(radius):
    live_build.radius(ob, "Ridge", radius)
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    me = ob.evaluated_get(dg).to_mesh()
    P = np.array([v.co for v in me.vertices]) * 1000
    N = np.array([c.vector for c in me.corner_normals])
    v = np.array([l.vertex_index for l in me.loops])
    k = (np.abs(P[:, 0] - 160) < 0.05) & (np.abs(P[:, 1]) > 60) & (np.abs(P[:, 1]) < 115) & (P[:, 2] > -8)
    return dict(faces=len(me.polygons), top=float(P[k, 2].max()), up=float(N[np.isin(v, np.flatnonzero(k))][:, 2].min()), materials=sorted({{p.material_index for p in me.polygons}}))
shown = dict(sharp=seen(0), usual=seen(12), wide=seen(24))
live_build.radius(ob, "Ridge", 12)
usual = np.array([x.value for x in ob.data.attributes["fillet_reach"].data])
answers = [[dict(at_mm=[160, 90, 0], mm2=30.0)], [dict(at_mm=[160, 90, 0], mm2=9.0)], []]
true, live_build.rolls = live_build.rolls, lambda ob: dict(torn=answers.pop(0))
gave = live_build.eased(ob)
live_build.rolls = true
P = np.array([v.co for v in ob.data.vertices]) * 1000
share = [[float(P[list(e.vertices), 1].mean()), float(x.value / u)] for e, x, u in zip(ob.data.edges, ob.data.attributes["fillet_reach"].data, usual) if u > 0]
print("SAID", json.dumps(dict(gave=gave, share=share, told=told, base=len(ob.data.polygons), **shown, names=[m.name for m in ob.modifiers])))
""", encoding="utf8")
    p = subprocess.run([os.environ.get("BLENDER_EXE", "blender"), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(tmp_path / "try.py")], capture_output=True, text=True)
    line = next((x for x in p.stdout.splitlines() if x.startswith("SAID ")), None)
    assert line, p.stdout[-1500:] + p.stderr[-1500:]
    said = json.loads(line[5:])
    sink = lambda R: -R * (1 / np.cos(np.radians(20)) - 1)  # how far a round edge lies below the sharp one
    top = said["sharp"]["top"]
    assert abs(top) < 0.3 and said["sharp"]["faces"] == said["base"], said
    assert abs(said["usual"]["top"] - top - sink(12)) < 0.12 and abs(said["wide"]["top"] - top - sink(24)) < 0.25, said
    assert said["usual"]["up"] > 0.99, "light runs over the roll"
    assert said["usual"]["materials"] == said["sharp"]["materials"], "the roll is made of what lies beside it"
    assert said["told"]["torn"] == [] and said["told"]["rolled"] > 20 and said["told"]["quads_percent"] > 97, said["told"]
    here = [x for y, x in said["share"] if abs(y - 90) < 12]
    assert here and max(here) < 0.35 and all(abs(x - 1) < 1e-5 for y, x in said["share"] if y < 15), "a roll wider than the metal beside it gives way there, and nowhere else"
    assert len(said["gave"]) == 1 and abs(said["gave"][0]["radius_left"] - 0.3) < 0.05, said["gave"]
    assert len(r["quads"]) > 5 * said["usual"]["faces"]
