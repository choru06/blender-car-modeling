# Review NumPy panels and save editable patches

Put the skill's `scripts` on the host Python path. Reuse your existing millimetre mesh arrays and a [shape reference](shape.md#freeze-the-drawing) with `dimensions` and `views`. For a views-only reference, pass `dimensions=d`.

~~~python
from mesh_study import Study

s = Study("given.json")
s.add("hood", points, quads)                  # e.g. points, quads = car_tools.grid(rows, out)
s.grid(roof_half, [0, 0, 1], name="roof", mirror=True)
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

### Find the patch that sets the contour

`s.diagnose(limit=5, samples=False)` includes the same aggregate `scores` plus `first`, one worst point per feature. Missing groups come first, followed by peaks per 1000 pixels of image width. For full sampling pass `samples=True` and read `result["samples"][view][feature]` in mark order. A miss is `None`, never a zero residual. The report excludes held samples.

- `axis`, `move`, `shift_px` and `shift_per_1000` describe the desired screen move from the mesh toward the reference. Positive X is right and positive Y is down. A screen shift has no unique 3D solution. Look for the same cause from a second camera.
- `part`, `owner`, `vertices` and `weights` identify which local input vertices contributed. A tilde marks a reflected copy of the same vertex IDs. At an exact vertex only that vertex is returned. `near_mm` is the support point in the axle frame. Triangulation can select an internal diagonal. Change the design controls rather than moving each sampled vertex.
- An arch may be correct while a separate cover sets the outline. Recheck the selected parts and the visible silhouette. Use a [rail residual](rail-residual.md) to fit a small number of your own parameters before rebuilding the whole mesh. Keep wheel centres fixed, retain section smoothness and check for new folds.

Only the submitted geometry is measured. Review runs without Blender, fitting or subdivision.

With a single guide photo, test one well-constrained parameter at a time. Keep depth or width fixed if the ray cannot distinguish them. In a two-arch study the one-view front rail fit reduced its guide P95 from 2.09 to 1.34 but increased a separate view's P95 from 2.22 to 2.83. The two-view rear rail reduced separate P95 from 8.57 to 7.73. All values use a width of 1000 pixels. These are local trials on already drawn rails. Never promote a candidate on the guide score alone.

## Try one region repeatedly

~~~python
hood = s.probe("Hood", "Badge")   # original patch names, without ~
p = hood.points.copy()            # stacked XYZ, same input frame as add()
baseline = hood.residuals(p)      # signed model minus mark, per 1000 px
p[hood.slices["Hood"], 2] += 2    # example experiment, not a design rule
errors = hood.residuals(p)
roof = errors[hood.marks["P1", "roof"]]   # use your own guide and feature
candidate, report = hood.review(p)
print(report["changed"], report["folds"], report["first"])
~~~

Use the residual vector inside your own parameter loop. It follows guide, feature and mark order. Positive is right or down, the opposite sign from the corrective shift in `diagnose`. A miss is NaN. Never discard missed samples to improve a score. A fixed part may take over the visible contour after a move. Unchanged marks give no evidence about a hidden edit.

The probe snapshots the assembly and cameras. It reuses the projected extrema of stationary parts. Move every affected seam partner together. A mirror follows its source automatically. Keep centre vertices on the symmetry plane. If a side-filtered triangle crosses the centre, start a new study. Use `review` to re-evaluate the full guide assembly on a separate candidate, check the edited faces and name local losses. It never reads check marks or adopts the result. A changed external guide camera or image invalidates the comparison. Before saving, inspect the candidate overlay and test the whole body against independent views, joins and reflections.

## Save once after review

~~~python
scene = s.save_blend("coupe-01.blend", palette={
    "paint": dict(rgb=[0.06, 0.22, 0.42], metallic=0.62, roughness=0.25),
    "red": dict(rgb=[0.42, 0.008, 0.003], emission=1.8),
})
~~~

- `save_blend(path, *, palette=None, blender="blender")` starts one offline factory Blender process and returns the absolute `Path`. Use a **new** .blend in an existing directory. Pass the executable path if needed. Only the compressed scene remains. No live session or source scene is touched.
- Keys match `material` exactly. Supply linear RGB alone or override any fields shown. RGB, metallic and roughness range from 0 to 1. Emission is a nonnegative strength using the same RGB. Use printable labels up to 255 UTF-8 bytes without slashes, backslashes or colons.
- Each patch keeps its cage, smooth flag, owner collection and `owner`, `role`, `surface` properties. Only explicit `mirror=True` halves get a live local Y Mirror. Exact centre vertices merge on evaluation. Avoid faces lying entirely in the mirror plane. Blender repairs or unexpected face counts abort the export.
- Exact row-major `car_tools.grid` nets get per-patch `Grid` UVs with a seam on closed strips. Mirrored halves share UVs. Other connectivity gets no UV layer. These coordinates follow station indices and do not provide uniform texel density or a packed atlas.
- The studio camera stays active. Available calibrated guides are hidden in the studio collection with locked transforms. For a guide render, select its camera and set the scene resolution and pixel aspect to its `reference_size_px` and `reference_pixel_aspect` at 100%. Held views, photos and marks are excluded.
