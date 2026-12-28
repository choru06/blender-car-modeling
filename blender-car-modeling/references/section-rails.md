# Refine a window outline

Put `scripts` on the Python path. Start with one named, open N×3 polyline in axle-centred mm on the photographed side (left is −Y). Use at least three stations. Split at gaps. Only NumPy is required.

~~~python
from section_rails import refine_rail

trial, info = refine_rail("given.json", "window canopy", canopy_mm, axes="YZ")
if info["accepted"]:
    print(info["rms"], info["cross_rms"], info["peak_mm"], info["worse"])
else:
    print(info["reason"], info.get("missing"))

# A measured pillar junction at station 3 stays fixed. Allow only height changes.
belt, report = refine_rail("given.json", "window lower", belt_mm,
                           anchors=[3], modes=1, max_move_mm=6)
~~~

An accepted result is a separate array for inspection. A refusal returns the original input object unchanged. Malformed inputs, no explicit guides and aliases of reserved evidence raise `ValueError`. No Blender edits, camera changes or file writes.

## Inputs and limits

- Use a [frozen reference](shape.md#freeze-the-drawing) path or dictionary. Only explicit `"use":"guide"` pinhole views with this feature contribute. Optional `views=["P1","P3"]` narrows the set. Paths resolve beside the reference or from the working directory for a dictionary.
- Each guide needs a readable photo or its frozen `sha256`. Available photo bytes must match any declared hash. Keep external camera files separate from check cameras. Reserved paths, declared hashes and inline poses guard against reuse without opening check files. Undeclared copies, recrops and correlated registrations still need human review.
- Endpoints and zero-based `anchors` stay fixed. The default `axes="Z"` preserves the plan. Choose distinct letters from XYZ. The reference's axle-based length, width, height and feature side constrain both rails. Optional `bounds_mm=[min_xyz, max_xyz]` tightens the box. Stations touching a limit along an enabled axis stay fixed.
- Each span uses `modes=2` (1–3) smooth offsets per axis, in arc length. A sine window brings each harmonic to zero at the anchors. For a unit-peak offset with RMS second derivative κ, its travel budget is `max_move_mm / hypot(1, smooth_mm**2 * κ)`. Increasing `smooth_mm` (250) limits sharp changes to the existing shape. Combined travel stays within `max_move_mm` (10) per station. Changes in segment vectors above 15% of original length veto the proposal.

## Read the evidence

An edit is also refused if non-adjacent 3D segments intersect or if a folded-back rail transfers projected support to a distant segment. Check the station order and the return in a second view. Keep the spans separate when the overlap is intentional.

[RailResidual](rail-residual.md) intersects the projected segments independently at each scan. A turnback uses the outer hit for the specified edge. No station correspondence is required. A miss blocks the proposal. Initial misses list zero-based mark indices in `missing`.

At least two independent photos and poses must support the step. Each guide predicts a correction tested on all the others. Inspect `rms` (before, after) and `cross_rms` (worst prediction from another guide), in pixels per 1000 of image width. Each must improve by at least 0.01 over an initial RMS above 0.25. P95 and peak cannot increase. Per guide, each active mode must shift two distinct scans by at least 0.01. The combined step must shift at least twice as many scans as active modes.

Marks inside a positive `per_1000` budget must stay inside. Absolute error increases above the larger of 1 and a quarter of that budget veto the result. Inspect `worse` for remaining setbacks, largest first per view, with signed errors. Verify the actual glass, occluders, joins and any resampled spline separately. Freeze the choice before checking independent photos.
