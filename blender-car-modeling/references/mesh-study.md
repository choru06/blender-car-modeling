# Review NumPy panels and save editable patches

Put the skill's `scripts` on the host Python path. Reuse your existing millimetre mesh arrays and a [shape reference](shape.md#freeze-the-drawing) with `dimensions` and `views`. For a views-only reference, pass `dimensions=d`.

~~~python
from mesh_study import Study

s = Study("given.json")
s.add("hood", points, quads)                  # e.g. points, quads = car_tools.grid(rows, out)
s.grid(roof_half, [0, 0, 1], name="roof", mirror=True)
study = s.look("P1", palette=materials, edges=True)  # calibrated colour beside photo edges
holes = s.openings("P1", width=960)          # enclosed background pixels and adjacent parts
photo = s.overlay("P1", width=720, wire=True)
clay = s.render(azimuth=225, elevation=14)
sheet = s.contact_sheet(tile=360)            # 2×2 BGR, no files or Blender
cage = s.render("cage-01.png", wire=True)    # optional new path
print(s.topology(), s.diagnose(2))
~~~

- `add` snapshots N×3 points and M×4 integer quads. Defaults are `role="body", material="paint", owner="body", mirror=False, smooth=True`. `grid(sheet, out, name=None, closed=False, **options)` converts rows × stations × 3 via `car_tools.grid`. Use a unique name for feature selection. Mirror a +Y half only.
- Nose −X, right +Y, Z up, X zero midway between axles. For length-centred **geometry**, pass `geometry_frame="bounds"` to `Study`. Set `camera_frame` independently on each perspective view. Keep marks in original pixels.
- Previews return uint8 BGR. `overlay` and `render` accept `path=` for a fresh PNG or JPEG. Omit it for zero writes. `overlay` outlines one guide. Use `alpha=0` for lines alone on a photo. `render` frames the mesh in an orthographic view from the requested angles in degrees. Use `wire=True` for visible quad boundaries.
- `contact_sheet` shares setup for front and rear three-quarter, side and top views. `tile` is each view's width. An edge-on flat panel can leave a tile blank.
- `topology(min_corner=0.3)` lists affected source parts and counts folded or flat quads (score ≤ 0) and poor quads (positive score below threshold). Inspect station pairing at the worst face using its zero-based indices and centroid in input mm. This checks corner shape only.
- `scores()` returns guide contour errors per 1000 px of native width and missing counts, or `{}` without guide marks. Selected contours can include edges hidden by other parts. Held camera and photo identities are checked for overlap. Held marks never enter scores and held views cannot be rendered.

`s.net(name)` returns fresh copies of XYZ and quad indices in the input frame. Repeat scores, diagnostics and probes on the same Study to share measured contours. The in-memory cache checks camera and image bytes and drops large edge pools over 32 MiB. Use the public methods to change geometry. Private arrays are internal snapshots.

### Start from unmarked photos

Use `s.photo` for [guided tracing, physical rails and contour trials](photo-workflow.md). It works before there is a mesh.

Use `s.guides(width=1100)` for [physical points](photo-guides.md) and `s.mark` for projected extrema. Place marks on the original full image or a full uncropped resize. Change the example view and pixels to match your shot.

~~~python
s.mark("P5", "window canopy", "up", [[787,305], [831,305], [871,314]],
       width=1100, parts="role:sideglass", side="left", per_1000=8)
~~~

This appends a new named feature to one working view in memory. It can run before adding any patches. Repeat the same feature name on a second view for comparison. Existing features and check views are protected. Omit `width` for native pixels. With a width, the height is rounded to the nearest pixel and pixel centres are mapped back independently on the two axes. Use `up/down` at a fixed X and `left/right` at a fixed Y. Optional `omit` takes part selectors. Omit the budget to measure without imposing a tolerance. The first photo mark records the image digest. Keep the authoring code or use [mark](shape.md#freeze-the-drawing) for a portable file.

Enlargements repeat the edge pixel. Clicks outside the displayed image are rejected.

### Replace the topology of one part

~~~python
print(s.patches(["owner:Door", "mat:chrome"]))
candidate = s.with_nets({"Badge": (new_points, new_quads)}, remove=["Old rim"])
candidate.grid(edge_rows, outward, name="New rim", owner="Door", mirror=True)
print(candidate.topology(), candidate.diagnose(2))
~~~

`patches()` lists original names and their `add` settings in order. Select by pattern, role, material or owner. A mirror match returns its source. `with_nets` replaces complete nets under the same names, metadata and mirror settings. Omit `remove` to retain all other parts. Removing a source also removes its mirror. This does not resolve old feature selectors or shared boundaries for you. Recheck the full assembly. [Rounded panels](rounded-panel.md) include an ordered rim for continuing the topology.

### Find the patch that sets the contour

`s.diagnose(limit=5, samples=False)` includes the same aggregate `scores` plus `first`, one worst point per feature. Missing groups come first, followed by peaks per 1000 pixels of image width. For full sampling pass `samples=True` and read `result["samples"][view][feature]` in mark order. A miss is `None`, never a zero residual. The report excludes held samples.

- `axis`, `move`, `shift_px` and `shift_per_1000` describe the desired screen move from the mesh toward the reference. Positive X is right and positive Y is down. A screen shift has no unique 3D solution. Look for the same cause from a second camera.
- `part`, `owner`, `vertices` and `weights` identify which local input vertices contributed. A tilde marks a reflected copy of the same vertex IDs. At an exact vertex only that vertex is returned. `near_mm` is the support point in the axle frame. Triangulation can select an internal diagonal. Change the design controls rather than moving each sampled vertex.
- An arch may be correct while a separate cover sets the outline. Recheck the selected parts and the visible silhouette. Use a [rail residual](rail-residual.md) to fit a small number of your own parameters before rebuilding the whole mesh. Keep wheel centres fixed, retain section smoothness and check for new folds.

Only the submitted geometry is measured. Review runs without Blender, fitting or subdivision.

With a single guide photo, test one well-constrained parameter at a time. Keep depth or width fixed if the ray cannot distinguish them. In a two-arch study, unconstrained manual fits on existing rails gave these P95 errors per 1000 pixels of image width. The one-view front fit improved its guide from 2.09 to 1.34 while a separate view worsened from 2.22 to 2.83. The two-view rear fit improved a separate view from 8.57 to 7.73. Both trials bypassed [`RailResidual.propose()`](rail-residual.md), which refuses single-guide input. Never promote a candidate on the guide score alone.

## Try one region repeatedly

~~~python
hood = s.probe("Hood", "Badge")   # original patch names, without ~
p = hood.points.copy()            # stacked XYZ, same input frame as add()
baseline = hood.residuals(p)      # signed model minus mark, per 1000 px
p[hood.slices["Hood"], 2] += 2    # example experiment, not a design rule
errors = hood.residuals(p)
roof = errors[hood.marks["P1", "roof"]]   # use your own guide and feature
candidate, report = hood.review(p)
print(report["max_motion_mm"], report["response"], report["folds"], report["first"])
~~~

Compare `max_motion_mm` with each guide in `response`. A 12 mm depth change can shift zero marks in a side elevation. When only one picture reacts, protect that depth and seek a new working angle or a measured section. Keep held views separate.

- `shifted` counts moved intersections present in both trials. `peak_per_1000` is their largest screen displacement per 1000 px of image width. `closer` and `farther` compare absolute errors. Moving past a mark to the same distance on the other side changes neither count.
- `lost` and `gained` count changes in coverage. These and `shifted` sum to `changed` across views. A camera response describes this edit only. It does not establish that a fold is correct or that two shots are independent.

Use the residual vector inside your own parameter loop. It follows guide, feature and mark order. Positive is right or down, the opposite sign from the corrective shift in `diagnose`. A miss is NaN. Never discard missed samples to improve a score. A fixed part may take over the visible contour after a move. Unchanged marks give no evidence about a hidden edit.

The probe snapshots the assembly and cameras. It reuses the projected extrema of stationary parts. Move every affected seam partner together. A mirror follows its source automatically. Keep centre vertices on the symmetry plane. If a side-filtered triangle crosses the centre, start a new study. Use `review` to re-evaluate the full guide assembly on a separate candidate, check the edited faces and name local losses. It never reads check marks or adopts the result. A changed external guide camera or image invalidates the comparison. Before saving, inspect the candidate overlay and test the whole body against independent views, joins and reflections.

### Check folds even when the guide is unchanged

`changed`, `regressions` and `first` describe guide samples only. Always inspect `report["folds"]` separately, even with `limit=0`. Moving the last row of a two-quad strip from Y = 10 to 1 mm across the middle row at 5 mm can leave the near outline and all eight right angles intact. For rows at Y = 0, 5, 1 mm, inspect face 1 against `neighbor` 0 along `edge` [2, 3].

Only `review()` runs the orientation checks. It reports one example per affected source `part`. `folded` counts distinct flagged faces. `face`, `neighbor` and the two vertex IDs in `edge` are zero-based and local to the input patch. Mirrors share the source warning.

- A flat or folded corner still flags the quad. A normal turning more than 150° from the probe snapshot also flags it if a side or diagonal changed length. This lets a rigidly rotated face pass.
- At an edge shared by two quads, the opening is 180° for a flat sheet and 0° when folded back onto itself. If it drops below 30° and below half its original value, the report points to the face that turned farther, its neighbor and the shared edge. This catches rigid flaps and tolerates small edits to sharp creases.

Treat these as local warnings. An intentional new tight return can trigger one. An isolated face that keeps all six lengths can look like a rigid turn. The checks do not detect every intersection, test nonmanifold hinges, compare separate patches across seams or assess the subdivided surface.

## Choose the next edit

| Observation | Action |
|---|---|
| Need a material and seam check | Use the same export palette in a [studio preview](study-look.md). |
| Many authored controls | Measure once with [probe.linearize](study-linearize.md). Verify the candidate by projection. |
| Two edges look plausible | Inspect [the photo at native size](mark-evidence.md) with `s.evidence(view, feature, index, "edge.png")`. |
| The upper glass line drifts | Check the [assumed depth](photo-plane.md), then [refine a rail](section-rails.md) with anchored endpoints. |
| An entire shoulder needs to move | Limit the axes and extent of [a local section trial](section-trial.md). |
| Highlights buckle inside a good border | Try [fixed-rim reflow](panel-flow.md) and compare the stripe pass. |
| A detail disappears into the panel | Check [signed separation](panel-standoff.md) across the entire shared footprint. |
| Two adjacent doors need a physical gap | Build [paired returns](panel-returns.md) under their respective owners. |

## Save once after review

~~~python
scene = s.save_blend("coupe-01.blend", palette={
    "paint": dict(rgb=[0.06, 0.22, 0.42], metallic=0.62, roughness=0.25),
    "red": dict(rgb=[0.42, 0.008, 0.003], emission=1.8),
})
~~~

- `save_blend(path, *, palette=None, blender="blender", uv="grid")` starts one offline factory Blender process and returns the absolute `Path`. Use a **new** .blend in an existing directory. Pass the executable path if needed. Only the compressed scene remains. No live session or source scene is touched.
- Keys match `material` exactly. Supply linear RGB alone or override any fields shown. RGB, metallic and roughness range from 0 to 1. Emission is a nonnegative strength using the same RGB. Use printable labels up to 255 UTF-8 bytes without slashes, backslashes or colons.
- Each patch keeps its cage, smooth flag, owner collection and `owner`, `role`, `surface` properties. Only explicit `mirror=True` halves get a live local Y Mirror. Exact centre vertices merge on evaluation. Avoid faces lying entirely in the mirror plane. Blender repairs or unexpected face counts abort the export.
- Default `grid` assigns index UVs only to exact row-major grids. Use [`uv="charts"`](study-uv.md) for measured UVs on mixed quad topology and inspect the named part on rejection. Mirrored halves still share UVs.
- The studio camera stays active. Available calibrated guides are hidden in the studio collection with locked transforms. For a guide render, select its camera and set the scene resolution and pixel aspect to its `reference_size_px` and `reference_pixel_aspect` at 100%. Held views, photos and marks are excluded.
