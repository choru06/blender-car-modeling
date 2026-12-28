# Sparse points from calibrated photos

For a first section estimate, compare the same area on [one assumed plane](photo-plane.md). Use the clicks below for identifiable physical matches.

`photo_guides.Guides(request, *, width=None, camera_frame="axles", dimensions=None)` extends [Shots](artist.md#a-camera-in-three-lines). Supply a JSON path or dict with `views[id].camera`, an aim `request.json` with `cameras`, a map of view IDs to poses, or one pose (ID `"camera"`). A view can point to a relative aim file and select a camera by `id`. Only NumPy is required. No photo decoding or pose fitting.

- Work in axle-centred mm. For bounds-centred aim poses set `camera_frame="bounds"` and supply `dimensions` with `length`, `wheelbase`, `front` in mm if absent from the file. A per-view declaration wins. The X shift is applied once.
- Keep native pixels or give the actual uncropped display width. Uniform zoom uses `(pixel + 0.5) * width / native_width - 0.5` on both axes. Use this frame for all clicks, traces, `noise_px` and inherited `on`, `pixel`, `tie`.

## Example with P1 and P3

Native clicks on the left front/rear door gap below the belt crease. Trace the **same physical gap** in P3, spanning beyond the P1 samples. Split at turns and occlusions. Never follow an apparent silhouette, reflection or the opposite side.

~~~python
from photo_guides import Guides

g = Guides("given.json")
door_gap = [[976,1425], [970,1475], [968,1525], [969,1575], [972,1625]]
clicks = [[2566,1500], [2564,1550], [2561,1600]]
for xyz, info in g.follow("P1", clicks, "P3", door_gap, noise_px=2):
    if xyz is None:
        print(info["warning"])
        continue
    print(xyz.round(), info["match_px"], round(info["sigma_mm"], 1))
~~~

The middle sample suggests about `[208, -895, 779]` mm at P3 `[968, 1534]`. Its 2.6 mm local uncertainty assumes fixed cameras. Check another photo before changing the body.

- `g.follow(view, points, other_view, polyline, noise_px=1.0)` returns one `(xyz_mm, info)` per click in order. Inspect `match_px`, zero-based `segment` and `crossing_deg`. An epipolar intersection fits by construction. Only the normal to the traced segment constrains depth.
- `g.pair(view, point, mate, noise_px=1.0)` returns one such tuple for **point**. Click known bilateral mates in one image. The second is assumed reflected across world Y=0. Avoid asymmetric hardware. For example, `g.pair("P1", [1645,1331], [1019,1308], 2)` rejects two apparent windscreen corners. Their `errors_px` of 6.6 and 7.9 exceed the joint 3σ residual limit. Recheck the clicks and pose.
- `sigma_mm` estimates the largest local one-sigma axis from independent pixel noise, excluding camera error and mistaken identity. `angle_deg` measures ray separation. A missing XYZ comes with `warning`. Skip ambiguous, behind-camera or grazing matches, ray angles below 1°, crossings below 5° and uncertainty above 100 mm. Use tighter limits for detailed work.

## Place graphics or hardware on a curved skin

Use `g.pick(view, pixels, sheet, *, noise_px=1.0)` for a badge footprint, sensor centre or stripe samples on an **existing** panel. Choose the visible patch yourself. Supply N×2 displayed clicks and an open H×W×3 grid of XYZ in axle mm, with at least two rows and columns. Each cell is bilinear in 3D, with either winding. Sample the evaluated shape if subdivision changes the mounting surface.

~~~python
# bumper_rows is the authored grid. clicks_p2 contains displayed P2 pixels.
for xyz, info in g.pick("P2", clicks_p2, bumper_rows, noise_px=1.5):
    if xyz is None:
        print(info["warning"])
        continue
    print(info["uv"], xyz, info["sigma_mm"], g.pixel("P1", [xyz])[0])
~~~

- Each click keeps its place in the list. `uv` is [fractional column / (W−1), fractional row / (H−1)] in [0, 1]. Uneven station spacing changes the physical distance per UV step.
- `incidence` is the absolute cosine between the ray and surface normal (1 face-on). `sigma_mm` is the largest first-order one-sigma displacement from independent pixel noise with camera and sheet fixed. Shared edges and vertices count once, using the lowest incidence and largest uncertainty among adjacent tangents.
- A miss, behind-camera hit, projected fold, degeneracy, multiple intersections, incidence below 0.1 or uncertainty above 100 mm returns `(None, info)` with `warning`. Unavailable fields are `None`. Split a trace at gaps. The helper never snaps to a rim or chooses a nearer layer.

Check the P1 projection against a second visible mark. The selected sheet supplies all depth. Other objects, camera error, panel fit and hardware stand-off are outside this calculation.

### A bumper line that crosses two panels

On the IONIQ 5 NE study, the inboard end of the horizontal front flutes missed the painted cover from **both** front cameras. The first contact on the lower inlet was at grid positions (0.485, 0.881) and (0.492, 0.974). The two inferred points were about 25 mm apart. Extending the painted patch to catch that click would have moved the colour break and the sensor together.

1. Check both clicks at the same display width, with the original crop. Cast on the parent skins separately. Use the opposite sign of Y for the left-hand side.
2. If two skins accept the click, compare depth order, material break and local structure. Keep a rear layer in the opening. If neither accepts, check the camera and part boundary. Leave the click unresolved.
3. Keep both estimated positions and their distance. Reproject to another view. A small local `sigma_mm` excludes errors in registration, panel shape and matching. Do not average contradictory estimates into a precise dimension.
4. Draw the feature through the accepted stations and check where it changes ownership. Keep each section of a shoulder crease with the door, quarter or charging cover it belongs to. Sweep the moving part again after adding the crease, trim or backing.
