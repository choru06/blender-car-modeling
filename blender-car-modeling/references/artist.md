# Direct Blender work

Already drawing arrays in host Python? Reuse [calibrated photo guides](photo-guides.md) and [in-memory overlays and wire](mesh-study.md). Keep glass, black B-pillar inserts and opening trim consistently grouped when measuring the complete daylight opening. A missing insert can move a projected extremum across the full window.

Use the functions you need in a normal Python build. Keep a panel's controls, curve roles, camera evidence and decisions with the project. The agent chooses corners, intervals, how to group panels and where to spend loops.

## Route a wheel opening

When the shoulders sit close to a wheel opening, connecting every lip station upwards can fold the lower corners. Turn the first and last spokes into the flanks. For an example in mm with a temporary side section

~~~python
import numpy as np
from car_tools import arch_rows, panel
lip = [[-315,155],[-315,326],[-224,547],[0,641],[224,547],[315,326],[315,155]]
plan = arch_rows(lip, [[-420,740],[0,770],[420,740]])
x,z = plan.transpose(2,0,1)
y = 880 - .00022*(z-510)**2 - .00005*x*x
wing = panel("Wing", np.stack([x,y,z],-1), [0,1,0], level=(1,2), min_corner=.30)
~~~

- Draw both paths front to rear in XZ. The returned first row is the exact lip, the last runs up, across and down. Set `steps=[0,.18,.52,1]` to bias rows towards the edge. Use a measured side section for Y, or `skin.project(plan.reshape(-1,2)).reshape(*plan.shape[:2],3)` on an existing uncut side. Make the inner return separately from the same lip.
- The default legs are vertical. Pass `legs=(front,rear)` with both paths running from sill to shoulder. The default searches a small set of splits by alignment and corner angles, sampling the three outer paths by arc length. To mate an exact adjoining panel, set `corners=(a,b)` to interior lip indices. For N lip intervals, use a, b−a and N−b intervals on the front, shoulder and rear. Paths with matching counts then keep their stations exactly. Others are resampled. Verify the actual outer row.
- Planar folds and boundary crossings are rejected. Move the split, widen the frame, or split the wing at an intentional line. Check depth, clearance, projected silhouette, highlight sweep and the subdivided return afterwards. The short example is a layout exercise.

## Share only intended boundaries

~~~python
from car_tools import grid, stitch, mesh
left  = grid(rows[:,:4], [0,1,0])
right = grid(rows[:,3:], [0,1,0])
i = np.arange(len(left[0])).reshape(len(rows),-1)
j = np.arange(len(right[0])).reshape(len(rows),-1)
P,Q = stitch([left,right], [(0,i[:,-1],1,j[:,0])])
panel_object = mesh("Continuous panel", P,Q, level=(1,2))
~~~

Here `rows` is any open right-side XYZ grid with five or more columns, for instance the door example below. Each entry lists a patch number and local vertex chain for each side. Walk both chains in the same physical direction. The faces must wind oppositely at the join. Only declared chains share indices. The earliest patch wins within `tolerance_mm` (default 0.001). Recheck the joined surface under subdivision. Keep actual shut lines separate.

In `panel` and `mesh` a single console warning names a folded face and its vertices per affected object. Set `min_corner=0` to reject folds before object creation or `min_corner=.30` for a stricter minimum signed corner sine. Check `car_tools.squareness(P,Q)` for per-face values on NumPy arrays. A high value cannot rule out an entire strip turning backwards, remote intersections or a poor highlight. Use `focus` for the wider inspection. `level=2` sets viewport and render levels together. `level=(1,2)` keeps a lighter viewport with the same render setting. Check the full render surface before sign-off.

## Put a loop on an existing panel

Add the skill's scripts directory to sys.path. In a Blender script use

~~~python
from car_tools import Skin
skin = Skin(fender_object, "right")  # or Skin("master/skin.npz","right","paint")
arch = skin.strip("Arch", xz_mm, [8,24,55])
~~~

Choose a mesh object, a list of meshes or a live skin.npz. The optional third argument selects a material by exact name. Keep only the intended sheets. A snapshot respects viewport modifiers and world transforms. Rebuild after changing the source.

- `skin.project(xz_mm)` returns XYZ in mm on the outermost triangle of the selected half. Right and left use XZ, front and rear YZ, top XY. Positive row widths go left along the path on that drawing. Use cumulative distances from the lip. Repeat the first station to close a loop. Each corner uses a miter. Split a sharp turn and check for distant overlaps.
- `skin.rows(xz_mm,[8,24,55])` returns four rows including the lip. Add `lift_mm=[-2,0,1,0]` for signed relief along the view axis. Feed the rows to your own build or use `strip` as above. This makes a separate mesh, leaving the original intact. Subdivision defaults to zero. Inspect the clearance again if adding thickness or smoothing.
- `skin.pick(cam,"A",pixels)` returns XYZ on the camera-facing hit for each pixel pair. A hit is conditional on that camera and surface. Reproject into another shot. For project and pick, misses raise or become NaN with `partial=True`. Do not bridge a hidden span automatically.
- For proposals from host Python use [infer](infer.md). To leave a design line on the master during an actual split, use [project_gaps and retain](infer.md#keep-an-existing-sheet-under-a-new-gap).

## Check the sign of a feature

Use [relief](relief.md) to compare the exterior to its curved support. In Blender, keep a snapshot with `before = Skin(obj, "top")`, add a reversible `relief_key` on a copy and compare `Skin(obj, "top").relief(a, b, master=before)` at a fixed subdivision level.

## A camera in three lines

`car_tools` works inside Blender and host Python. Cameras use pixels in the exact registered frame. XYZ values here use mm.

~~~python
from car_tools import Shots
cam = Shots("aimed/request.json")
X, error = cam.tie({"A":[820,430], "B":[493,524]}, noise_px=1.5)
guess = cam.on("A", [[820,430],[865,441]], y=-905)
pixels = cam.pixel("B", guess)
camera = cam.camera("B", activate=True)  # Blender only, in the working copy
~~~

`tie` returns a position and the crossing angle, conditional depth uncertainty and per-shot reprojection errors. Confirm identical physical features. `on` assumes a plane, using exactly one of x, y or z. Try two plausible planes and compare their projections in a view that distinguishes them. Reject weak parallax or a moving contour. The numbers above illustrate the API.

`camera("B")` adds a pinhole camera with the registered pose, focal length and lens shifts. Activate only to also change the scene camera and set its original full-frame pixel dimensions, square pixels and no render border. Distorted or cropped files need the corresponding registered frame. Render at reduced percentage if needed, retaining its aspect ratio.

## A patch with deliberate edge flow

~~~python
import numpy as np
from car_tools import sample, patch, grid, panel
sill = sample([[-800,800,320],[0,825,340],[900,805,355]], 13)
belt = sample([[-800,830,910],[0,860,933],[900,850,966]], 13)
ends = [sample([sill[i],[sill[i,0],867,670],belt[i]],7) for i in (0,-1)]
rows = patch(sill,belt,*ends)
door = panel("Door",rows,[0,1,0],mirror=True,level=2)
~~~

In Blender, `panel` makes one editable object in world coordinates. Pass optional material or collection. `grid(rows,outward)` returns only points and indices. `patch` interpolates four matching boundaries and returns the rows. Feed your own intermediate sections directly to grid or panel when known. Use closed=True for a loop without a duplicated last vertex. Split at changing directions if outward is ambiguous. A Coons patch alone says nothing about the correct crown between rails.

## Three curved sides and a controlled pole

Keep three distinct corners on a charge lid, a quarter window or a tapered insert. Draw the sides in order around one visible panel, A to B, B to C, C to A. Include both ends of each side. For a straight-sided example in mm

~~~python
from car_tools import three_sided, mesh, sample
A, B, C = [-300,800,930], [-200,810,930], [-254,788,1020]
rails = [sample([a,b],7) for a,b in [(A,B),(B,C),(C,A)]]
P, Q = three_sided(*rails, outward=[0,1,0])
lid = mesh("Lid", P, Q)
~~~

The method shares the internal seams by index. For side span counts a, b and c, the perimeter must be even and every side shorter in spans than the other two combined. The three split indices in their own rails are x, y and z, equal to half the perimeter minus c, a and b, respectively. The first a+b+c points of P are the ordered perimeter, followed by the valence-three pole. Preserve the perimeter when joining a return.

Use the optional `centre` to move the pole away from a long glint. For more control, pass three `spokes` instead. Each starts at its split, runs to the same pole and has y, z or x spans respectively. For an existing panel, reproject the inner points to [Skin](#put-a-loop-on-an-existing-panel) and test the SubD result. A folded corner is a reason to change the split or the pole. A real needle tip may need a short end face or a separate insert.

## Repeated circular sections

Use a closed section of (radius, signed distance along axis) in mm. Keep its points away from the axis. The last point connects back to the first. Place support stations at actual changes in curvature. Angular count should match details that join the ring.

~~~python
from car_tools import revolve
profile = [[220,-75],[239,-75],[244,-72],[244,72],[239,75],[220,75]]
barrel = revolve("Barrel", profile, [-1472.5,820,360], axis=(0,1,0), segments=60)
~~~

This makes an editable annular control mesh with its pivot at the hub. In host Python, `ring(profile,60)` returns local XYZ and quads. Inspect the cross-section for intersections. The sample is schematic. Measure the actual wheel, dish, openings, loaded contact, tyre shoulders and handedness separately. For an early stance check, [wheel](tools.md) or the following Blender snippet makes four unloaded proxies. Replace the example dimensions.

~~~python
from wheel_proxy import build
axle = {"tyre":[235,55,19], "track":1634}
wheels = build({"root":"Stance", "length":4635, "wheelbase":3000, "front_overhang":845,
                "front":axle, "rear":dict(axle, track=1644)})
~~~

## One look at the decision

~~~json
{"objects":["Door*","Wing*"],"views":[{"from":[245,10],"at_mm":[-700,-850,760],"half_mm":320}],"width":520,"angle":25}
~~~

`python -B $T focus view.json check --blend car.blend --compact` writes one JPEG per view. Left to right it shows the original mesh, the viewport-evaluated shape and diagnostic stripes. Use the exact object and face IDs in the report to examine a problem. An open border, long lip quad or a fan touching triangles can be intentional. A strip display alone never certifies a surface.

- Angles are degrees about +Z from +X, then elevation. Front 180, driver's left 270, right 90. Fit automatically by omitting at_mm and half_mm. Add `"half":"left"` or `"half":"right"` to a view to hide the far door on mirrored parts. This filters by triangle centre and can cut through the roof or hood. `exclude` skips studio floors or helpers. Name patterns are case-sensitive.
- For a photo set `"rig":"aimed/request.json","views":[{"photo":"A","box_px":[350,180,970,720]}]`. The photo with the evaluated outline appears first. The local JPEG contains the photo. Leave box_px out for a full view.
- While generating geometry in Blender, call `from focus_capture import capture` then `capture({"objects":["Door*"]}, "fresh-cache")`. From the host, give `focus` a JSON with `"snapshot":"fresh-cache/focus.npz"` and views. Omit --blend and object filters. Vary angles freely from that capture. Capture again after a geometry change. With `"topology":false` only the images are checked by eye.

Focus reads render-enabled objects in the active view layer, using viewport modifier settings. The source cage shows the first ordinary Mirror modifier for orientation. Bisect, other modifier effects and curves are represented by the evaluated columns. Pixel-centre depth tests and interpolated normals ignore transparency and material response. Use a native render for precise shading and subpixel detail. No source is saved or modified.
