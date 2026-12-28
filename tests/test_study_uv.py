"""Connected, metric charts on arbitrary quad cages and disposable Blender copies."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"
sys.path.insert(0, str(SCRIPTS))
from car_tools import grid, three_sided
from mesh_study import Study
from study_uv import charts
from surface_audit import check_uv


def pillar():
    a, b, c = [[0, 0, 0], [130, 12, 10], [17, 65, -6]]
    return three_sided(np.linspace(a, b, 6), np.linspace(b, c, 5), np.linspace(c, a, 4), [0, 0, -1])


def box():
    p = np.array([[x, y, z] for z in (0, 3) for x, y in ((0, 0), (17, 0), (17, 29), (0, 29))])
    q = np.array([[3, 2, 1, 0], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
    return p, q


def verify(p, q, *, metric=True):
    uv = charts(p, q)
    assert uv.dtype == np.float32 and uv.shape == (*q.shape, 2)
    assert (uv > 0).all() and (uv < 1).all()
    np.testing.assert_array_equal(uv, charts(p, q))
    for diagonal in (0, 1):
        tri = np.roll(np.arange(q.size).reshape(q.shape), diagonal, axis=1)
        tri = tri[:, [[0, 1, 2], [2, 3, 0]]].reshape(-1, 3)
        report = check_uv(uv.reshape(-1, 2), tri, np.arange(len(tri)) // 2, "unique", True)
        assert report["reversed"] == report["flat"] == report["pairs"] == 0
    if metric:
        def lengths(x):
            return np.linalg.norm(np.roll(x, -1, axis=1) - x, axis=2)

        ratio = lengths(uv) / lengths(p[q])
        np.testing.assert_allclose(ratio, ratio.mean(), rtol=1e-5)
    # Count exactly welded loop edges, independent of island construction.
    edges = set()
    welded = 0
    for face, corners in zip(q, uv):
        row = list(zip(face, map(tuple, corners)))
        for a, b in zip(row, row[1:] + row[:1]):
            welded += int((b, a) in edges)
            edges.add((a, b))
    return welded


def test_irregular_pole_and_shuffled_controls():
    p, q = pillar()
    p = np.vstack([p, [3, 4, 5]])  # keep an unused handle
    order = np.random.default_rng(1).permutation(len(p))
    for faces in (q, q[::-1, ::-1]):
        assert verify(p[order], np.argsort(order)[faces]) == 16


def test_joined_boxes_and_open_plinth():
    p, q = box()
    # Separate shells of different physical sizes share one UV tile and scale.
    walls = np.vstack([q, q[:5] + 8, q + 16])
    points = np.vstack([p, p * 3 + 100, p * 0.25 - 60])
    assert verify(points, walls) == 5 + 4 + 5


def test_nonuniform_closed_band():
    phi = np.arange(16) * (2 * np.pi / 16)
    p = np.array([[[30 * np.cos(a), 30 * np.sin(a), z] for a in phi] for z in (0, 5, 12, 40)])
    a = np.arange(48).reshape(3, 16)
    b = np.roll(a, -1, axis=1)
    q = np.stack([a, b, b + 16, a + 16], axis=-1).reshape(-1, 4)
    assert verify(p.reshape(-1, 3), q[::-1, ::-1]) == 3 * 15 + 2 * 16


def test_doubly_closed_ring():
    a, b = np.meshgrid(np.arange(32) * np.pi / 16, np.arange(12) * np.pi / 6)
    r = 24 + 7 * np.cos(b)
    p = np.stack([r * np.cos(a), r * np.sin(a), 7 * np.sin(b)], axis=-1)
    i = np.arange(a.size).reshape(a.shape)
    j = np.roll(i, -1, axis=1)
    q = np.stack([i, j, np.roll(j, -1, axis=0), np.roll(i, -1, axis=0)], axis=-1).reshape(-1, 4)
    # Keep most edges welded even though every row turns through the same angle.
    assert verify(p.reshape(-1, 3), q, metric=False) > 1.5 * len(q)


def test_tapered_skin_and_self_overlapping_projection():
    phi = np.linspace(-1.15, 1.15, 17)
    sheet = [[[r * np.cos(a), r * np.sin(a), z] for a in phi] for r, z in [(28, 0), (34, 12), (40, 24)]]
    p, q = grid(sheet, [1, 0, 0])
    assert verify(p, q, metric=False) >= len(q) - 1
    # One extra quarter turn would lay the last five quads over the first five.
    phi = np.linspace(0, 2.5 * np.pi, 26)
    p, q = grid([[[r * np.cos(a), r * np.sin(a), 0] for a in phi] for r in (20, 22)], [0, 0, 1])
    assert verify(p, q, metric=False) >= len(q) - 2


def test_reject_bad_geometry_and_uncertified_layout():
    p, q = box()
    for bad, message in [
        (np.array([[0, 1, 1, 3]]), "distinct"),
        (np.array([[0, 2, 1, 3]]), "folded"),
        (np.vstack([q, q[0]]), "Duplicate"),
        (np.vstack([q, [0, 1, 6, 7]]), "Non-manifold"),
        (np.vstack([q[0], q[2, ::-1]]), "winding"),
    ]:
        with pytest.raises(ValueError, match=message):
            charts(p, bad)
    with pytest.raises(ValueError, match="finite"):
        charts(p * np.nan, q)
    with pytest.raises(ValueError, match="packing"):
        charts(np.vstack([p[:4], p[:4] * 1e-8]), q[:2])
    with patch("study_uv.overlap", return_value=(None, None)), pytest.raises(ValueError):
        charts(p, q)


def study(tmp_path):
    source = tmp_path / "ref.json"
    dims = dict(length=4200, width=1800, height=1400, front=700, wheelbase=2600,
                diameter=640, section=210, track=[1500, 1500])
    source.write_text(json.dumps(dict(dimensions=dims, views={})), encoding="utf8")
    return Study(source).add("Post", *pillar(), mirror=True).add("Lamp", *box(), material="lamp")


def test_archive_and_mode(tmp_path):
    s = study(tmp_path)
    target = tmp_path / "asset.blend"
    for invalid in ("auto", "CHARTS", None, 1, []):
        with pytest.raises(ValueError, match="uv"):
            s.save_blend(target, uv=invalid, blender="unreachable")

    def handoff(cmd, **kwargs):
        with np.load(cmd[-2], allow_pickle=False) as archive:
            metadata = json.loads(str(archive["study"]))
            assert metadata["uv"] == "charts"
            assert [part["name"] for part in metadata["parts"]] == ["Post", "Lamp"]
            assert metadata["parts"][0]["mirror"]
        Path(cmd[-1]).write_bytes(b"test")
        return subprocess.CompletedProcess(cmd, 0, stdout="")

    with patch("study_export.subprocess.run", side_effect=handoff):
        assert s.save_blend(target, uv="charts") == target


@pytest.mark.skipif(not shutil.which("blender"), reason="Blender CLI required")
def test_native(tmp_path):
    s = study(tmp_path)
    src = s.save_blend(tmp_path / "new.blend", uv="charts")
    before = src.read_bytes()
    result = subprocess.run(
        ["blender", "--background", "--factory-startup", "--disable-autoexec", "--offline-mode",
         str(src), "--python-exit-code", "1", "--python-expr", READBACK, "--", str(SCRIPTS)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    assert result.returncode == 0 and "CHARTS OK" in result.stdout, result.stdout
    assert src.read_bytes() == before


READBACK = """
import sys, bpy, numpy as np
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[-1])
from study_uv import chart_copy, values
from surface_audit import check_uv
src = Path(bpy.data.filepath)
dest = src.with_name('copy.blend')
scene = bpy.context.scene
post = scene.objects['Post']
lamp = scene.objects['Lamp']
assert len(post.modifiers) == 1 and post.modifiers[0].type == 'MIRROR'
assert post.data.uv_layers.active.name == lamp.data.uv_layers.active.name == 'Charts'
lamp.data.uv_layers.remove(lamp.data.uv_layers.active)
lamp.scale = (1, 2, 3)
lamp.location = (3, 0, -1)
lamp.data.materials.append(post.active_material)
lamp.data.polygons[1].material_index = 1
bpy.context.view_layer.update()
indices = values(lamp.data.loops, 'vertex_index', 1, np.int32)
try:
    chart_copy(src)
except ValueError:
    pass
else:
    raise AssertionError('Existing source accepted')
assert chart_copy(dest) == ['Lamp']
bpy.ops.wm.open_mainfile(filepath=str(dest), load_ui=False, use_scripts=False)
scene = bpy.context.scene
lamp = scene.objects['Lamp']
assert tuple(lamp.scale) == (1, 2, 3) and tuple(lamp.location) == (3, 0, -1)
assert len(lamp.material_slots) == 2 and lamp.data.polygons[1].material_index == 1
assert np.array_equal(indices, values(lamp.data.loops, 'vertex_index', 1, np.int32))
assert scene.objects['Post'].modifiers[0].type == 'MIRROR'
for name in ('Post', 'Lamp'):
    me = scene.objects[name].data
    assert me.uv_layers.active.name == 'Charts' and me.uv_layers.active.active_render
    me.calc_loop_triangles()
    uv = values(me.uv_layers.active.uv, 'vector', 2, np.float32)
    tri = values(me.loop_triangles, 'loops', 3, np.int32)
    face = values(me.loop_triangles, 'polygon_index', 1, np.int32)
    out = check_uv(uv, tri, face, 'unique', True)
    assert out['reversed'] == out['flat'] == out['outside'] == out['pairs'] == 0, out
def lengths(x):
    return np.linalg.norm(np.roll(x, -1, axis=1) - x, axis=2)
p = values(lamp.data.vertices, 'co', 3, np.float32) * [1, 2, 3]
scale = lengths(uv.reshape(-1, 4, 2)) / lengths(p[indices.reshape(-1, 4)])
np.testing.assert_allclose(scale, scale.mean(), rtol=1e-5)
print('CHARTS OK')
"""
