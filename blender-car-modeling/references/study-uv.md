# UV charts for authored quad cages

Use `uv="charts"` for a textured Study export. The default `"grid"` still assigns
index-based UVs only to recognised grid nets. Put `scripts` on the Python path.

~~~python
import numpy as np
from car_tools import three_sided
from mesh_study import Study
from study_uv import charts

a, b, c = [0, 0, 0], [130, 12, 10], [17, 65, -6]
p, q = three_sided(np.linspace(a, b, 6), np.linspace(b, c, 5),
                   np.linspace(c, a, 4), [0, 0, -1])
uv = charts(p, q)  # optional NumPy preview, float32 [face, corner, 2]
s = Study("given.json")
s.add("Post", p, q, mirror=True)
s.save_blend("Body.blend", uv="charts")
~~~

Use any finite XYZ controls and ordered, consistently wound convex quads.
Keep shared vertex indices at joined borders. Each original mesh gets one
`Charts` map in 0–1. Panels project together when possible. Bent strips
use physical station lengths or unfolded edges. Boxes can open at corners.
Charts pack at a common scale within the object. Separate objects can reuse
the tile. A Mirror modifier shares the original UVs and reverses winding on
its reflected side.

## Existing Blender file

Run a disposable process with a saved source and a fresh output path. For
example, place this script in `chart_model.py` and adjust the scripts path.

~~~python
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/path/to/blender-car-modeling/scripts")
from study_uv import chart_copy

print(chart_copy("Body-UV.blend"))
~~~

~~~sh
blender --background --factory-startup --disable-autoexec --offline-mode Body.blend --python-exit-code 1 --python chart_model.py
~~~

By default this processes only meshes without UVs in the current scene.
Use `chart_copy("Selected.blend", names=["Post", "Lamp"])` to choose objects
explicitly. Existing maps stay in place. The new map becomes active for
editing and rendering. A pre-existing `Charts` attribute blocks the operation.
Use local, single-user meshes in Object Mode. The helper measures the base
cage under the current world transform and leaves the modifier stack intact.
It edits the loaded session in memory, then saves a new copy. Discard the
process on failure. For a fresh object in a build script use `add_charts(ob)`
after updating the view layer.

## Checks and limits

Export checks both diagonals for positive UV area and bounds linear stretch
to 0.72–1.35 times the object's packing scale in every triangle direction.
The stored float32 layout must pass a triangle overlap test per original
mesh. Invalid faces, inconsistent winding, non-manifold edges, excessive
fragmentation, precision loss or an exhausted overlap budget can stop the
export. Inspect the named part and split complex returns at a natural seam.

Check the reopened cage with `audit` using `"uv":"unique"` and
`"unit_tile":true`. For evaluated mirrors use `"uv":"shared"` and inspect
the reflected side. Verify texture direction, pixel gutters at the intended
resolution and modifier effects separately. A unique vehicle-wide bake
needs a separate atlas and distinct UVs for reflected geometry.
