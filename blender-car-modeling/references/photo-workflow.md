# Design from photographs with OpenCV

Use host Python with `scripts` on the import path. Keep only working images in the design input if possible. Reserve different photographs for evaluation. Reusing a shot for edits makes it a guide. Every trace, correspondence or section here is a proposal for the agent to inspect.

## Start with the cheapest evidence

| Available evidence | First operation | What to take into the model |
|---|---|---|
| Unsorted local photos | [Shortlist](cues.md) with `{"scan":"photos","shortlist":4}` via `car.py cues` | Inspect different angles and heights. Fix trim and stance. Hold some views back. |
| Known 3D hardpoints and lens | [Register](photo-pose.md) with `photo_pose.register` | Camera dict in the axle frame. Check rejected IDs and unused landmarks. Otherwise use [aim](aim.md). |
| Distinct physical corner | [Transfer](photo-match.md) with `photo_match.match` | Possible XYZ and round-trip error. Use [manual ties](photo-guides.md) for repeated details. |
| Reviewed silhouettes | [Sections](photo-sections.md) with `photo_sections.sections` | Upper bounds on width and crown at chosen X stations. Do not loft the hull as a finished car. |
| Same seam in two angles | [Physical rail](#make-a-physical-rail) | A few editable XYZ controls. Keep sharp corners and hidden stretches separate. |
| Apparent roof or fender edge | [Contour](#adjust-a-body-in-progress) | One scan per accepted site, independent of the mesh. Try a reversible adjustment. |
| Existing live plan and matching renders | [Fit loops, then bench](bench.md) | Use many views to adjust connected lines. Build just the affected panels before requesting a full body. |
| Indentation or bead | [Signed relief](relief.md) against an uncut sheet | A dark line or a specular streak is not a depth measurement. Use [optional maps](cues.md) only if helpful. |

## Choose a pair for one point

First use [gather](gather.md) for different views of the whole vehicle. A side view and the opposite side may both be excellent for proportions yet both fail to locate one physical point in depth. For detail, first identify cameras in which the same corner is visible. Use its approximate location only to rank candidates.

~~~python
g = s.guides()
pairs = g.pairs(["G5","G8","G9","G11"], [-2245,565,675],
                out=[-1,.4,0], reflection={"G5":"high","G9":"low"})
~~~

The optional outward vector rejects cameras on the back side of the local plane. The two sight rays must span at least `min_angle_deg=12` away from both parallel and antiparallel. Set the limit for the available lenses and task. The point needs to be inside both frames. This cannot detect actual occlusion or decide whether the feature is visible. An empty list means seek another angle or use another constraint.

The ranking combines estimated worst-axis uncertainty from the local projection Jacobians with a preference for less reflection. `sigma_mm` assumes fixed cameras and `noise_px=1` in the displayed frame. It excludes calibration and misidentification errors. Check the chosen crops before measuring. Hold back another angle.

## Trace once per visible span

`p = s.photo("P1", width=1200)` decodes one working image. Reuse `p` for other features on that photo. Omit width for native pixels. With a width, use an uncropped full-frame resize with rounded height. `p.display(native_xy)` and `p.project(axle_mm)` return display pixels. Project only to plan where to inspect. A search seeded from a model is never independent validation.

`p.trace(clicks, radius=6, spacing=5, kind="outline", path="crop.png")` follows the local tangent between 2–128 rough clicks. Both distances use display pixels. Choose a radius of 1–128 native pixels after conversion, smaller than the distance to competing trim. Use 3–512 samples. Keep the search narrow and split at corners. Omit the path for zero files.

- `outline` tracks an apparent extremum and `edge` tracks an identifiable physical boundary, including colour transitions. Optional `polarity="lighter"` or `"darker"` describes the change along the image normal `[-dy, dx]`. Draw left to right for a positive normal pointing down. The default is `"either"`.
- `dark` and `bright` find the centres of narrow bands between two banks. These describe brightness, **not** concavity. `width_px` estimates their visible span, not panel clearance.
- Inspect the orange stroke, cyan measurements and red skips. `row.summary()` is compact. `row.points` and `row.seed` use **native** pixel centres. Rejected points stay NaN. `row.runs()` lists supported half-open intervals. Select one with `row.span(start, stop)`. No jump across a hidden seam.
- A continuous reflection can still fool the detector. Verify the edge identity on another angle. Reserve contours for apparent support, even when two images show similarly shaped roof lines.

## Make a physical rail

This example uses two native observations of the same door joint, in one IONIQ 5 photo set. Replace the view names and clicks for your own photographs. The second stroke extends past both ends of the first.

~~~python
from mesh_study import Study
s = Study("given.json")
a = s.photo("P1").trace([[2566,1500],[2564,1550],[2561,1600]], radius=7, kind="dark")
b = s.photo("P3").trace([[976,1425],[968,1525],[972,1625]], radius=8, kind="dark")
rail, info = s.photo_rail(a, b, count=4, noise_px=1, max_sigma_mm=10)
print(a.summary(), b.summary(), info)
~~~

The first stroke sets the direction. [Epipolar crossings](photo-guides.md) determine depth, allowing the second stroke to run backwards. The fit spaces controls along the observed arc, weighted by local depth uncertainty. `rail` is in the Study input frame, ready for `s.grid`. For a gap, design separate borders on both sides of the measured centre before making [rolled returns](panel-returns.md). Do not extrude the photo or treat pixel widths as millimetres.

On a failure the rail is `None`. A small two-view reprojection error can result from an incorrect pair of lines. `sigma_mm` assumes correct identification and fixed calibration. For a stronger test, pass one or more extra **working** strokes of the same kind, e.g. `s.photo_rail(a,b,c,d,count=4)`. Trace only the segment covered by the first stroke, with some margin inside each endpoint. These witnesses can reject the result but never pull it into place. Inspect `witnesses` for peak, P95 and worst sample index in each native image. More than three times `noise_px` blocks a proposal. Check lens, trim or visibility before changing the model.

## Adjust a body in progress

Trace each working photo separately. Reuse a feature name across different scan directions if needed. Use a fresh name so existing marks and thresholds stay locked.

~~~python
r1 = s.photo("P1", width=1200).trace(front_clicks, radius=4, path="a.png")
r2 = s.photo("P2", width=1200).trace(side_clicks, radius=5, path="b.png")
# After inspection, before or after adding the roof patches
work = s.with_contour("crown", "up", r1, r2, parts="Roof*")
# When both samples see the same physical region of the authored roof
print(work.diagnose(2))
trial, note = work.try_section("P1", "crown", axes="Z", radius=[550,400,240], max_mm=6)
print(note.get("pair"), note.get("reason"))
~~~

`with_contour` returns a separate Study. Use only reviewed `outline` samples with at least three supported positions, monotone in X for up/down and Y for left/right. It forwards [mark selectors](mesh-study.md#start-from-unmarked-photos) and `per_1000`. Never use an internal door gap as an outer mark. For a single-view contour consult `s.evidence` and collect another angle before moving a panel. On a [refused adjustment](section-trial.md), inspect the supporting part and competing edges. Use `s.look`, [small opening checks](image-review.md#find-daylight-through-the-body) and a second resolution at high-risk joins. Reopen the delivered model and measure new photographs separately.
