# Measure the exterior before detailing it

Read only the relevant section. Run commands from the project folder. Here `$T` points at the installed `scripts/car.py`. A new output folder is required. Keep using a preferred Blender script, native cage, or [live network](live.md).

## Fast start with a registered car

For an agent writing Python, use [Guides](photo-guides.md) to place real shared corners, transfer a visible line or test bilateral constraints. Use [Study](mesh-study.md) directly on the in-memory grids. This is usually the cheapest path to a first exterior. Call `shape` for fixed checks, bounded proposals and a durable report.

- **Existing file** · `python -B $T shape inspect.json pass1 --blend body.blend --compact`. Use `capture` to exclude scenery and `dimensions` below. No scene changes by default.
- **New body** · use [Sketch](#draw-a-new-body) for an agent-authored patch network. Draw primary lines from the actual vehicle. Use `blender:true` when you want an editable surface. An empty set of views shows a scale study only.
- **Repeat** · `python -B $T shape revised.json pass2 --previous pass1 --compact`. Keep the same reference. The console names two locations. Inspect one `view-01.jpg`, then the corresponding `features` row in `report.json`. Changing the photographs, camera, role, marks, part targets, scale or tolerances invalidates a comparison.

Use `support_part`, `support_owner` and `near_mm` to identify the mesh actually setting the worst contour. `support_edge` uses the packed vertex numbering for that run. A shared edge may instead list `shared_by`. Recheck the dressed model. A projecting lens, gasket or bracket can become the farthest point after the parent surface has already passed.

When the reference includes dimensions, a geometry or Blender job can omit them. Explicit dimensions must agree. A camera path can contain one pose (omit `id`) or a named camera map.

`--previous` compares each mark, including the case where the same number of marks disappeared and appeared elsewhere. Each feature stores `errors_per_1000` in original mark order, signed model minus target, with null for a miss. In `changes`, read `lost`, `gained` and `local` for the largest meaningful setback. A new miss, a crossed budget or an absolute error increase above the larger of 1 px per 1000 and one quarter of the feature budget warrants review. Older reports lack individual samples and keep only their aggregate comparison. `FORM_CHECK_WORSE` checks a fit against its starting geometry after the solve. `FORM_REGRESSION` compares against a supplied earlier run. Neither warning feeds held marks to the fitter.

The origin is halfway between axles. Front = −X, right = +Y, Z up. Axle X = ±wheelbase/2. Dimensions in mm, `front` is overhang, `track` is wheel-centre separation front then rear. Supply nominal tyre OD separately from optional loaded `hub_height`. The following numbers are one package only.

~~~json
{
  "dimensions":{"length":4635,"width":1890,"height":1605,"wheelbase":3000,"front":845,
    "diameter":741.1,"section":235,"track":[1638,1647]},
  "capture":{"include":["group:Exterior*","group:Glass*","group:Wheels*"],"exclude":["*Mirror*"],
    "classes":[{"match":["group:Wheels*"],"role":"wheel"},{"match":["SidePane*"],"role":"sideglass","material":"glass"}]},
  "reference":"frozen.json",
  "storage":"report"
}
~~~

`capture` matches object names, `group:`, `parent:` or `mat:` wildcards. Blender uses evaluated objects in the active view layer with render visibility filters. Realize instances in a copy first. Inspect the chosen objects and modifier settings. A viewport mesh can differ from a final render. Keep camera and geometry origins explicit. Set **`geometry_frame:"bounds"`** for a mesh centred on overall length. For **`aim/request.json`** specify **`camera_frame:"bounds"`** on each camera view. The shift is (length − wheelbase)/2 − front in mm. Do not shift an already axle-centred camera. Each input defaults to `axles`.

## Collect and select

Prefer factory dimensions, an unmodified side, high and low obliques showing plan shape, opposite corners and open views. Check market, year, lens crop, suspension, trim, wheels, mirrors and steering. Keep source and rights alongside each photo. Keep manual drawings separate from perspective shots. A side-looking brochure may still have perspective.

~~~json
{
  "model":"2021 IONIQ 5 NE", "series":"19in",
  "photos":{
    "fl":{"path":"photos/front-left.jpg","view":"front34","role":"shape"},
    "rl":{"path":"photos/rear-left.jpg","view":"rear34","role":"shape"},
    "gate":{"path":"photos/hatch.jpg","view":"open","role":"open"},
    "other":{"path":"photos/opposite.jpg","view":"front34","role":"check"}
  }
}
~~~

1. Start with `{"model":"year, generation, trim"}` if needed. `python -B $T references list.json scan --compact` writes missing angles and search prompts in `search.json`. Browse sources and choose the exact files. A local `path` takes a file relative to the list. A literal Commons filename in `commons` instead of `path` needs explicit `--fetch` or an intact prior download. No automatic web scraping. Supply `source`, `credit`, `note`, `sha256` where available. Keep other trims as `detail`. `skip` ignores a record.
2. Review `sheet-01.jpg` and `catalog.json`. Use `inputs.json` for selected guides. `checks.json` stays separate. Near-duplicates, flipped or re-cropped images can still leak information. Inspect by shoot and angle. Gray previews are limited to 1600 px. Use the original frame for measurements.
3. Optional `"maps":{"backends":["da3","v2"],"select":["fl","rl"],"show":"fl","width":504}` in the list invokes [local inference](cues.md) on active photos only. Use supported weights in the runtime or `maps.weights` keyed by backend. Try one backend first. Sizes must be divisible by 14. Choose only an informative subset. Keep a batch to the same car. DA3 may provide normals derived from its depth. A second rendering of the same depth does not independently confirm the sign.
4. `python -B $T references list.json scan2 --previous scan --compact` reuses verified assets. Read each backend's `path` and `first` in the catalog, relative to the output. Keep the sibling runs that own linked photos, gray images or maps. For a self-contained re-evaluation supply local originals and omit `--previous`.
5. For an ambiguous stamp, sample across it on the **original** images with [relief](relief.md). Use `bundle` and `cross` pointing at the map folders. Check the surrounding uncut sheet, reflections in other views and alternative signed sections. A chrome highlight is poor evidence. Keep unresolved edits reversible.

## Freeze the drawing

Register guide cameras with [aim](aim.md) using wheel centres or rims and stable cross-view points. Distinguish the outer lip radius from the tyre code. Inspect the original registrations. A shared displacement of glass, arches and bumper often calls for a pose or datum correction. Reserve a second shoot. Independent camera registration should use different features from those scored. Retained marks in a joint camera solution are correlated.

~~~json
{"views":{
  "fl":{"image":"photos/front-left.jpg","camera":"aim/request.json","camera_frame":"bounds",
    "use":"guide","features":{
      "roof":{"edge":"up","mark":[[640,211],[718,205]],"except":["role:mirror","role:antenna"],"per_1000":6,"radius":12},
      "belt":{"edge":"down","mark":[[678,371],[737,369]],"parts":"role:sideglass","side":"left","per_1000":6,"radius":9,"contrast":"lighter"}
    }},
  "other":{"image":"photos/opposite.jpg","camera":"other-camera.json","use":"check",
    "features":{"nose":{"edge":"left","mark":[[121,421],[125,452]],"per_1000":7}}}
}}
~~~

- Replace illustration coordinates. `python -B $T mark rough.json marks --compact` works from photos alone. Set `marked_size:[w,h]` for **uncropped** previews. It maps pixel centres to the native frame. `radius` is a search distance in native pixels (0 = manual). `contrast` is `lighter`, `darker` or `either` as x or y **increases**. Inspect proposed edges in `trace-01.jpg`. Ambiguous or weak marks stay manual. No held picture is included on a guide board. Copy the accepted `proposed.json` as a sibling in the same folder so paths keep working. Preserve hashes. Correct labels and accidental background picks before seeing candidates.
- A registered drawing can use `{"ortho":"side","size":[1200,550],"axles":[[251,416],[952,416]]}`. For `front`, `rear`, `top`, `side` or `right` supply the projection of world zero as `origin` and `px_per_m`. Use `mm` budgets only in calibrated orthographic drawings. Omit budgets for uncertain sources.
- `up/down` take the highest/lowest projected support at fixed x. `left/right` take the extremes at fixed y. Use exact part masks for glass, lamps and each arch. `parts` and `except` take name patterns, `role:`, `owner:` and `mat:`. `side` restricts the world half. An apparent contour has a different physical support in each view. Never triangulate silhouettes as the same corner. These extrema ignore occlusion by unrelated parts. Omit hidden edges. Use [witness](witness.md) for internal lines.
- Fix dimensions and camera pose per candidate. `per_1000` divides absolute screen error by **image width** and multiplies by 1000. A mark group is outside if even one measured sample exceeds its tolerance. Track missing marks alongside p50, p95 and worst. Read the actual limits from the registration quality and required shot.

## Draw a new body

For staggered tyres add `rear_diameter`, `rear_section` and if available `rear_hub_height` to dimensions. They override the front defaults. Side-view axle marks always give front first, rear second. A difference in loaded hub height is handled separately from camera roll.

To constrain an authored volume, set `"envelope":{"tol_mm":2,"reach":["left","right"]}` on the job. Extents are checked against the axle-centred package in all directions. A partial body can stop short. Use `reach` only for sides that must attain the stated limit. Defaults exclude the mirror and antenna roles. Override with `parts` and `except` if needed. The fitter discards steps that would move a measured extreme farther outside the allowed range than the input. If even the shortest step breaches a limit, it can retry twice while holding the controls pushing that support farther out of range. See `envelope.blocked_controls`, `extents_mm` and `rejected_steps`. Existing violations still fail inspection.

Use an existing modeling method or this host Python API with the skill's `scripts` on `PYTHONPATH`. A tiny roof example shows the construction order. Replace all stations with your own evidence. `Shots.tie` estimates the position of a shared corner. `Shots.on` intersects a ray with an assumed plane. Their coordinate frame is the original camera frame. Use [car_tools](artist.md) for Blender operations.

~~~python
from sketchbook import Sketch
s = Sketch("roof study", dimensions)
s.rail("header", [[-470,0,1490],[-456,420,1480],[-396,590,1451]])
s.rail("crown",  [[ 290,0,1580],[ 290,490,1566],[ 290,618,1527]])
s.rail("hinge",  [[1420,0,1490],[1398,470,1481],[1360,646,1449]])
s.loft("Roof", ["header","crown","hinge"], [0,0,1], role="roof", u=12, v=22)
s.save("skin.json")
~~~

`{"sketch":"skin.json","reference":"marks/frozen.json","blender":true}` is the complete shape job. The sketch owns the dimensions. Other inputs are `live` pointing to a live output folder, `geometry` pointing to a saved geometry.npz or `--blend` on the command line. Those need dimensions. For live panels map names to roles with top-level `classes`. Pick exactly one input.

- Build on +Y. Reflection reverses winding and appends `~`. Set `mirror=False` on an asymmetric panel. A loft interpolates across corresponding rails. Use `-name` to reverse traversal. Align homologous stations with explicit knots or `stationed=True` on rails. Modes are `pchip`, `spline` or `line`. Avoid a rail count driven by photo resolution.
- `s.border(name,bottom,top,left,right,out,...)` builds a four-sided patch with shared corners. `s.sheet(name,fn,out,role,material,owner,u=24,v=8,knots=(9,4))` samples your XYZ function of u,v in [0,1]. Split at real plane changes. Model the base sheet before its cuts. The sketch contains open surfaces. A positive quad test does not imply a fair surface.
- Set `role` (such as sideglass, front_arch, headlight), `material` (paint, glass, rubber, plastic, lamp, graphite, rim, red, chrome) and `owner` (such as body, rear_door or gate) deliberately. Use [joints](shape-joints.md) to measure mating boundaries. Ownership labels alone do not create a hinge. See [structure](structure.md).

## Make a bounded proposal

To avoid writing every control point, name visible features and their physically plausible axes. Example

~~~json
{"moves":{"from_guides":{"roof":"Z","hood":"Z","rear corner":"XY"},"max_mm":18,"limit":9},
 "fit":{"lock":["role:wheel"],"max_motion_mm":25}}
~~~

Use the feature names from the drawing. The tool proposes symmetric supports on observed guide surfaces, ranked by weighted screen-normal discrepancy. It spaces controls in mm, using nominal wheel diameter as a scale prior. Override `spacing_mm` and `radius` if needed. Inspect `moves.json` before adopting the result. Gradients on glass and the hidden side are particularly ambiguous. A shared camera error can generate many plausible but wrong controls. Keep the original.

Add only motions you are prepared to defend. Example in mm

~~~json
{"moves":[{"name":"Header height","axis":"Z","at":[-410,540,1435],"radius":[930,860,520],"max_mm":24}],
 "fit":{"rounds":3,"max_motion_mm":30,"lock":["owner:lamp_carrier"]}}
~~~

`max_mm` bounds each control. `max_motion_mm` bounds the combined displacement of each vertex from the original shape. The search shortens the move to the first vertex that reaches its limit. A lateral move can transfer a triangle from one side to the other. The final check rebuilds side-filtered contours, so a lost mark stays visible in the report.

A smooth field acts within each ellipsoid. Bilateral moves use the positive side with an opposite sign for Y. Use `mirror:false` for a local edit. Wheels and all `fit.lock` vertices are held. Set a wheel role on imported wheels. Only guide rows influence the fit, using a robust loss, optional `importance`, damping and a line search. The result is a proposal. Inspect the check view, joint, topology and motion again. If a check worsens, preserve the baseline and explain the conflict. Changes directed by that view invalidate its status as an unseen test.

For native `--blend`, `blender:true` and `moves`, supported mesh edits go into relative shape keys in **Proposed.blend**. The tool reopens a temporary copy, compares all selected evaluated coordinates with its prediction, disables keys to check restoration and publishes only a verified copy. Shared, linked, animated or modifier-dependent edits may be refused. Inspect `native.json` and the overall profile status separately. A verified edit can still be a bad design. A sketch instead writes **Shape.blend** if requested.

One Mirror modifier is supported for bilateral edits when its local Y plane coincides with world Y=0. Enable it in both the viewport and render, without bisect or an external mirror object. The half cage stays editable. Both evaluated halves are verified. More complex stacks remain available for read-only inspection.

Storage defaults to `lean`, retaining a compressed reusable mesh for sketches and non-native proposed edits. `report` keeps measurements and viewing sheets only, plus an explicitly requested Blender file. `full` retains geometry and a sketch snapshot where applicable. A saved geometry.npz is always in the axle frame. Use `--compact` and read only the worst feature and one image before opening the full report.

Use `"preview":["fl"]` to draw one view during iteration or `"preview":false` for measurements only. Both still evaluate every marked group. Finish by examining the full board. Setting `"preview":false,"storage":"report"` avoids saving image and geometry duplicates. The `image_views` field maps view names to output files.
