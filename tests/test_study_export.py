"""Small, disposable Study -> Blender -> evaluated mesh round trip."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import unittest
from unittest.mock import patch

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "blender-car-modeling" / "scripts"
sys.path.insert(0, str(SCRIPTS))
from mesh_study import Study


class StudyExport(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ref = self.root / "ref.json"
        self.dest = self.root / "test car.blend"
        self.dims = dict(length=4200, width=1800, height=1400, front=700, wheelbase=2600,
                         diameter=640, section=210, track=[1500, 1500])
        self.sheet = np.array([[[x, y, 900] for x in (-800, 0, 500)] for y in (0, 600)])

    def study(self, **views):
        self.ref.write_text(json.dumps(dict(dimensions=self.dims, views=views)), encoding="utf8")
        return Study(self.ref, geometry_frame="bounds")

    def test_reject(self):
        s = self.study().grid(self.sheet, [0, 0, 1], mirror=True)
        for bad in ({"paint": {"rgb": [1, 1]}}, {"paint": {"roughness": np.nan}},
                    {"paint": {"metallic": 2}}, {"paint": {"typo": 0.5}}):
            with self.assertRaises(ValueError):
                s.save_blend(self.dest, palette=bad, blender="unreachable")
        for bad in (dict(name="../part"), dict(role="bad\x00role"), dict(owner="a\\b")):
            with self.assertRaises(ValueError):
                self.study().grid(self.sheet, [0, 0, 1], **bad).save_blend(self.dest, blender="unreachable")
        self.dest.write_bytes(b"prior")
        for path in (self.dest, self.dest.with_suffix(".txt")):
            with self.assertRaises((ValueError, FileExistsError)):
                s.save_blend(path, blender="unreachable")
        self.assertEqual(self.dest.read_bytes(), b"prior")
        self.assertEqual(set(self.root.iterdir()), {self.dest, self.ref})

    def test_racing_writer(self):
        def competing_save(cmd, **kwargs):
            Path(cmd[-1]).write_bytes(b"staged")
            self.dest.write_bytes(b"first")
            return subprocess.CompletedProcess(cmd, 0, stdout="")

        s = self.study().grid(self.sheet, [0, 0, 1])
        with patch("study_export.subprocess.run", side_effect=competing_save):
            with self.assertRaises(FileExistsError):
                s.save_blend(self.dest)
        self.assertEqual(self.dest.read_bytes(), b"first")
        self.assertEqual(set(self.root.iterdir()), {self.dest, self.ref})

    def test_contact_sheet(self):
        s = self.study().grid(self.sheet, [0, 0, 1], mirror=True)
        for wire in (False, True):
            tiles = s.contact_sheet(tile=96, wire=wire)
            self.assertEqual(tiles.shape, (126, 192, 3))
            np.testing.assert_array_equal(tiles[:63, :96], s.render(width=96, wire=wire))
        self.assertEqual(list(self.root.iterdir()), [self.ref])

    @unittest.skipUnless(shutil.which("blender"), "Blender CLI required")
    def test_native(self):
        pose = np.eye(4)
        pose[2, 3] = 6
        cam = dict(width=800, height=500, f_px=900, principal=[376, 214], matrix_world=pose.tolist())
        s = self.study(P1=dict(camera=cam, camera_frame="bounds"),
                       L=dict(ortho="side", origin=[306, 330], size=[640, 400], px_per_m=[200, 160]),
                       held=dict(ortho="rear", size=[400, 300], use="check"))
        s.grid(self.sheet, [0, 0, -1], "roof", mirror=True, owner="shell", material="ice")
        # Asymmetric, deliberately unparameterised. Keep even its unused control.
        s.add("trim", [[0, -301, 0], [111, -301, 0], [123, 425, 0], [1, 425, 0], [4, 4, 4]],
              [[0, 1, 2, 3]], role="detail", owner="Studio", material="trim", smooth=False)
        # Closed strip very close to Y=0, with no exact centreline match.
        ring = [[[x*r, 50.002 + y*r, 0] for x, y in ((1,0),(0,1),(-1,0),(0,-1))] for r in (25, 50)]
        s.grid(ring, [0, 0, -1], "ring", closed=True, mirror=True)
        before = s._packed()["points"].copy()
        palette = {"ice": dict(rgb=[0.1, 0.3, 0.6], metallic=0.72, roughness=0.24, emission=0.5)}
        started = perf_counter()
        self.assertEqual(s.save_blend(self.dest, palette=palette), self.dest)
        print(f"Study.save_blend {perf_counter() - started:.2f}s, {self.dest.stat().st_size} bytes")
        np.testing.assert_array_equal(before, s._packed()["points"])
        self.assertEqual(set(self.root.iterdir()), {self.dest, self.ref})
        result = subprocess.run(
            ["blender", "--background", "--factory-startup", "--disable-autoexec", "--offline-mode",
             str(self.dest), "--python-exit-code", "1", "--python-expr", READBACK, "--", str(SCRIPTS)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("ROUNDTRIP OK", result.stdout)


READBACK = """
import bpy, sys
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[-1])
import shape_scene as native
scene = bpy.context.scene
roof, trim = scene.objects['roof'], scene.objects['trim']
assert {o.name for o in scene.objects if o.type == 'MESH'} == {'roof', 'trim', 'ring'}
assert scene.camera.name == 'Proportions' and len(bpy.data.lights) == 4
assert roof['owner'] == roof.users_collection[0].name == 'shell' and roof['surface'] == 'ice'
assert trim['role'] == 'detail' and not trim.hide_get() and not trim.modifiers
assert len(trim.data.vertices) == 5 and not trim.data.uv_layers and not trim.data.polygons[0].use_smooth
assert len(roof.data.vertices) == 6 and len(roof.data.polygons) == 2 and roof.data.polygons[0].use_smooth
assert tuple(roof.data.polygons[0].vertices) == (3,4,1,0)
assert len(roof.modifiers) == 1 and tuple(roof.modifiers[0].use_axis) == (False,True,False)
assert not native.unsupported(roof, np.eye(3), 9, {'controls': []})
uv = np.array([p.vector[:] for p in roof.data.uv_layers.active.uv]).reshape(-1,4,2)
assert (np.abs(np.linalg.det(uv[:,1:3] - uv[:,:1])) > 0.49).all()
bsdf = roof.active_material.node_tree.nodes['Principled BSDF'].inputs
np.testing.assert_allclose(bsdf['Base Color'].default_value[:], [0.1,0.3,0.6,1])
np.testing.assert_allclose([bsdf[k].default_value for k in ('Metallic','Roughness','Emission Strength')],
                           [0.72,0.24,0.5])
mesh = {o.name:(p,t) for o,p,_,t in native.meshes({}, triangles=True)}
assert mesh['ring'][0].shape == (16,3) and mesh['ring'][1].shape == (16,3)
uv = np.array([p.vector[:] for p in scene.objects['ring'].data.uv_layers.active.uv]).reshape(-1,4,2)
np.testing.assert_allclose(np.ptp(uv, axis=1), [[0.25,1]] * 4)
p, t = mesh['roof']
assert p.shape == (9,3) and t.shape == (8,3) and (p[:,1] == 0).sum() == 3
np.testing.assert_allclose(np.sort(p[:,0]), np.repeat([-700,100,600],3), atol=0.001)
np.testing.assert_allclose(mesh['trim'][0][:,1], [-301,-301,425,425,4], atol=0.001)
guides = {o['guide']:o for o in scene.objects if 'guide' in o}
assert set(guides) == {'P1', 'L'} and len(bpy.data.cameras) == 3
for name, expected in [('P1',(376,214)), ('L',(326,186))]:
    o = guides[name]
    w,h = o['reference_size_px']
    scene.render.resolution_x, scene.render.resolution_y = w,h
    scene.render.pixel_aspect_x, scene.render.pixel_aspect_y = o['reference_pixel_aspect']
    v = world_to_camera_view(scene,o,Vector((0.1,0,0.9)))
    np.testing.assert_allclose([v.x*w,(1-v.y)*h], expected, atol=0.001)

# Apply and reopen a symmetric native proposal. Disabling its key must restore every captured point.
from hashlib import sha256
from pathlib import Path
import json
root = Path(bpy.data.filepath).parent
native.capture({}, root/'capture.npz')
with np.load(root/'capture.npz') as cap:
    job = dict(selection={}, locked=['ring','trim'], names=cap['names'].tolist(),
               digest=sha256(cap['points']).hexdigest(), result=root/'edit.json')
job['field'] = dict(max_motion_mm=3, dimensions={'width':1800}, controls=[
    dict(at=[100,0,900], radius=[1200,1200,1200], axis='Z', mirror=True, applied_mm=2)])
native.propose(job, root/'proposal.blend')
job.update(json.loads((root/'edit.json').read_text()))
assert job['edited'] == ['roof'] and not job['skipped']
bpy.ops.wm.open_mainfile(filepath=str(root/'proposal.blend'), load_ui=False, use_scripts=False)
job['result'] = root/'verified.json'
native.verify(job, root/'actual.bin')
assert json.loads((root/'verified.json').read_text())['restored']
print('ROUNDTRIP OK')
"""


if __name__ == "__main__":
    unittest.main()
