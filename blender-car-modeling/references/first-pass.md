# Short path from photographs to a spatial draft

Work locally. Use fresh output folders. Keep one untouched image set for later judgment. Spend the first pass on landmarks across the entire car. Avoid repeated precision solves while a whole end or a major opening is still missing.

~~~powershell
$S = "$HOME/.codex/skills/blender-car-modeling"
$T = "$S/scripts/car.py"
python -B $T start pictures intake
python -B $T iterate intake/project.json runs
~~~

## Fast default

Before the second command, edit the small survey.json produced by start. Keep the generated camera table intact. Fill car from the measured specification and use views to select cameras by ID. Review survey-*.jpg and axles-*.jpg once. The crosses and radius arcs are search hints. Check both wheel centers and which ring each arc follows. A wheel-shaped highlight, a far wheel or a background car can give a false match. Select using one-based pair and the front wheel's image position left or right. Always record physical side separately. An example view entry follows.

~~~json
{"V001":{"side":-1,"steering":"straight","axle_pick":{"pair":1,"front":"left","edge":{"front":"tyre","rear":"lip"},"facing":"front"}}}
~~~

Use edge tyre for the outer shoulder or lip for the metal ring. Optional facing front or rear specifies which end is closer. Use a measured wheel record instead for an unreliable candidate, steering or custom body kit. Axle hints are provisional. Neither photos nor rimhint will accept them as verified wheels. With six or more shared tie marks in two candidate views, firstpass tries bounded joint alignment. It never fits checks or probes. Read the estimated poses and weak depth flags in rough-poses.json.

Add a small set of tracks shared across the vehicle and paths referencing their IDs. Alternatively put inline marks on each survey path. For explicitly scaled image crops, declare crops on a view, e.g. `{"detail":{"xyxy":[100,220,900,620],"size":[400,200]}}`. Write a click as `{"crop":"detail","xy":[25,50]}` for a native pixel of [150,320]. Unlabelled pairs always mean original pixels. The physical side never follows screen order.

Repeat the identical iterate command after editing. It creates numbered r00001, r00002, … folders under runs, checks hashes, reuses unchanged wheel seeds and the Blender snapshot, and returns the prior run without rebuilding when all inputs and outputs match. Use --previous runs/r00001 to replay a frozen baseline. Edits to a generated file are preserved. Regeneration still reads the source measurements, so use draft with --blend to inspect a manually edited guide file. Check the short queue and the single review.html first.

A project contains case and optional request, registration, holdout and profiles, all relative to the project file. For existing spatial estimates use plan and request instead of case. [Example](iterate.json). Add a [held photo set and profiles](corner-review.md) once available. Profile proposals stay separate until visually verified. Never use a guessed point to fill an unobserved gap. Run standalone firstpass or preflight on a complete case directly when a survey overlay is unnecessary.

## Prepare the case yourself

- Read the contact sheets. Pick a few independent oblique exposures with wheel visibility, width and height coverage. Put unused shots aside. Keep only active cameras under photos for this run. Retain other files in the master inventory. Use `start pictures intake2 --previous intake/lineplan.json` for new files. Keep existing relative identities and review changed files.
- Use the [camera protocol](photos.md) for measured vehicle and wheel dimensions. Use the original stored raster with no display scaling or EXIF rotation. The page box and detected image transformations are hypotheses. Confirm the principal point, frame, crop and actual orientation. Reflected shots, resizes and crops supply no extra baseline. Keep the strongest version for geometry.
- Set target_parts by component revision, e.g. `{"rocker":"regional-A"}`. Tag each relevant source with its parts and affected tracks with part and part_version. Keep shared metal datums across variants only if physically identical. Matching paint proves nothing about the revision. A parts drawing may identify a component without resolving its joint.
- Fill size, side, steering and measured wheels or wheel_seeds per selected view. Use a few reliable cap centers and approximate metal radii to start. For an inconclusive lip, retain a manual wheel measurement or a supplemental pose with registration set to landmarks. Never trace a wheel as a body line. A visible edge radius, a loaded tire radius and nominal rim diameter are different measurements.
- Name physical points first. A track has role tie, rail, junction, check or probe and an observations map. Use `{"A":[220,100],"A~":[440,110]}` or `{"A":{"direct":[220,100],"opposite":[440,110]}}`. A tilde means the corresponding physical mirror point, regardless of its screen position. Omit unseen points. Only with explicit top-level pair_order set to direct_opposite can a two-slot array contain a null. A pair seen in one photo still needs another view.
- Run preflight when importing marks in bulk. Inspect the first error paths and correct the same cause across the batch. Use firstpass as soon as two distinct poses support spatial points. It also runs preflight. Check and probe points stay reserved. Without an ordered path it can still show individual spatial points.

## Supply several paths together

Use draft_paths in the case or a separate `--request paths.json` with paths. Each ordered points array references track IDs. The [synthetic example](firstpass.json) runs against `assets/fixture/case.json`. Example below is deliberately incomplete.

~~~powershell
python -B $T firstpass "$S/assets/fixture/case.json" example --request "$S/references/firstpass.json"
~~~

Keep unknown spans open. Use mirror true only on a single half of a paired feature. Give one full-width path side across and no mirror. Use unique, negative or positive for an asymmetric detail. A confirmed sharp junction uses separate spans sharing the same endpoint ID. A rounded corner needs the two shoulders and the interior. Each path needs type, family and source. For measured world points use marks_mm. It follows the points within 1.5 mm, clicked marks within 4 mm. Set tol_mm on a path to change this. For explicit 3D control cages use cage_mm. For a mapped lineplan use draft and the same paths format, with marks as arrays of camera observations instead of points IDs. Optionally supply visible as `{"A":[[0.1,0.5]],"B~":[[0.2,0.9]]}` in fractions of spatial arc. This clips the overlay only. It does not count as an observation.

Set draft_joins on the case or joins on the request. At an endpoint pair use `{"a":"Nose.direct:end","b":"Lip.direct:start","type":"tangent","gap_mm":1,"deg":3}`. Use corner at a physical break. For different control counts and T-junctions use `{"a":"A:end","b":"B","type":"branch","span":[0.3,0.5]}`. For a closed source use a value like `"A:station"` and a separate station fraction. The receiving span is on the actual 3D arc. Declare each physical side. No automatic snapping.

For paired .direct/.opposite or .Yp/.Yn endpoints, one primary join declaration checks both saved curves independently. Use single_side true only for a documented exception. For a paired branch on an unmirrored transverse receiving curve, give mirror_span for the second physical arc. Inspect guide-index.csv, junctions.csv and held/photo-checks.csv for exact Blender names, 3D locations and the original residuals.

For a local draft handoff run `python -B $T handoff runs/r00001 local`. It packages one unchanged revision, including the offline viewer and CSV tables. The ZIP includes private reference images. Preserve the reported REVIEW or FAIL state. This package cannot replace the final lines review.

## Review and limit the cost

Start with result.json and review.html. In Blender, inspect the near, opposite, all-guide and section View Layers when present. Only the initial layer renders by default. The file reopens before measurements. The transient level-4 inspection compares saved Beziers to their own cages and never enters the delivered file. This does not validate the source shape.

Inspect spatial.json, corner-candidates.json and the first few issue groups as needed. The corner selector jumps to actual 3D locations. [Compare profiles and held shots](corner-review.md) where the evidence can change the shape. Mark unknowns. Refit the top three groups together. Use --previous with overview.json for draft iterations. Reuse rimhint report.json or the same case's photos audit.json via --registration when available. A cached estimate never grants approval.

When the core parts are present and the held photos agree, go to [estimate](estimate.md) and ask the user. Run the full [workflow](workflow.md) when a measured result is realistic or requested. In photos, pass --previous with the original audit.json to reuse unchanged wheel seeds. Compare unchanged check IDs, original pixels and scale. Keep the prior readout whenever the observation set changes. Stop tuning without additional evidence. A listing of all feature categories, a small join gap, a plausible wheel package or a low global median alone cannot establish readiness.

## The roof needs its own lines

A roof drawn as one side line, two end lines and a centre line looks like a lid. Trace these as well, in every photo that shows them. The rack stands out against the sky, so it is one of the easiest lines to measure and it fixes roof height, taper and width at the same time.

| Line | What to follow |
| --- | --- |
| Rack, upper edge | Outline against the background, from foot to foot |
| Rack, lower outer edge | Where the rail or its shadow gap meets the roof |
| Rack, inner edge | Only from above or from the far side. Gives the width of the rail. |
| Rack feet | Front and rear end, their slope and whether the rail is flush or raised |
| Roof edge above the doors | The bend between roof and door frame. Not the door gap. |
| Ditch or moulding | Runs inside the rack or replaces it |
| Roof end and spoiler | Upper trailing edge, side end, lower edge against the glass. The roof sheet ends before the spoiler begins. |
| Sunroof or glass roof | Outer gap and the split between its panes. Optional equipment, check the trim. |
| Antenna | Foot position on the centre line |
| Crown | One section across the roof at the front, middle and rear |

Rack, spoiler, antenna and sunroof are separate parts. Keep them out of the uncut body and build them on top of it. roof_rail and roof_parts must be drawn or marked absent with the photos that show it.
