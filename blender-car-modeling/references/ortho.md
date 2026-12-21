# Orthographic vehicle drawings

Use this route for local axis-aligned elevations, including a design publication downloaded from KIPRIS. A design sheet may mix perspectives, details and orthographic drawings. Confirm the projection and physical variant from the figure and its caption. Publication alone cannot establish metric accuracy.

~~~powershell
python -B $T ortho vehicle.pdf sheets
python -B $T ortho sheets/ortho.json measured
python -B $T drawings measured/drawings.json verified
~~~

- A PDF, raster or directory starts a survey. Install pypdfium2 in host Python for PDF input. The tool rasterizes locally, finds separated ink regions and records page, source hash, crop, contact sheets, approximate axle-center candidates and ortho.json. Check each crop against the source, including faint lines. If a drawing splits or two views touch, use an isolated raster with white margins. Never assign a view solely from aspect ratio. Only confirm the centers as physical datums. Build wheels from dimensions.
- The agent fills the survey. Exclude unrelated figures, enlarged details, obliques and perspective renderings with decision exclude. Keep a true front, side and plan or other independent axes. Opposing views on the same axis can confirm a mirror prediction without resolving missing depth. Do not send drawings or photos elsewhere.
- A JSON input runs registration. Use the [runnable synthetic case](ortho.json) to see the full format. Provide source and the calibration basis. Use original pixels of the selected crop. Set orientation for every included image. Axes are image-right and image-down. Defaults are side (+x,−z), opposite (−x,−z), front (−y,−z), rear (+y,−z), top (+x,−y) and bottom (+x,+y). For pre-flipped or rotated pages explicitly declare axes with signed ASCII strings. The car nose is −X and its left side is −Y. Correct arbitrary scan skew on a separate registered copy. Do not shear a drawing to force a fit.
- Enter known dimensions_mm or measured datums_mm. Use a single body datum across the sheets. Default X origin is the length midpoint. With wheelbase alone set origin to front_axle and keep this alternative datum through assembly. Record box_policy including mirrors, antennae, roof rails, tires, spoilers and trim. Never infer width from the ink box automatically.

Example side registration with native pixel columns and rows for scalar datums

~~~json
{
  "source": "Analytic elevation used for demonstration",
  "box_policy": "Body width excludes mirrors. Height excludes antenna.",
  "dimensions_mm": {
    "length":4700, "width":1800, "height":1520,
    "wheelbase":2700, "front_overhang":920, "front_track":1520, "rear_track":1530,
    "front_loaded_radius":310
  },
  "views": {
    "S": {
      "image":"side.png", "orientation":"side",
      "anchors":{"front_axle":456.5,"rear_axle":970,"ground":420},
      "checks":{"nose":282,"tail":1175,"roof":131.2,"front_hub_z":361.1}
    }
  }
}
~~~

Available scalar names include nose, tail, front_axle, rear_axle, center_x, center_y, ground, roof, body_negative, body_positive, front_negative, front_positive, rear_negative, rear_positive, front_hub_z and rear_hub_z. Track positions are tire center planes. Use loaded radii only if actually known. For named 3D datums give [X,Y,Z] in mm in datums_mm and [u,v] in anchors or checks. Save independent check positions covering both axes and both ends. Fit one scale and two offsets per plate. Inspect axes-*.png, registration.json and any nonuniform scale, sign or perspective conflicts. Passing a few checks cannot prove that a page is orthographic.

## From registered plates to 3D

Choose one or both entry points.

1. For a quick draft use paths with the same physical fields as [draft](first-pass.md) and marks such as `[{"S":[210,190],"T":[540,320]},{"S":[234,187],"T":[564,323]}]`. Each mark must identify the same physical landmark in nonparallel views. Name mirrored observations with a tilde as usual. Inspect draft/Draft.blend and draft/review.html. The drawing cameras preserve the per-plate scale and offsets. Use each camera's image_width and image_height when changing render aspect.
2. For station measurements provide limits and rails following [the registered drawing protocol](drawings.md). Supply range_mm as [first,last,count] to generate fit positions and separate midpoints. Give windows in native pixels or use window_mm for bounds on the second visible world axis. Use pick center for thin physical strokes. For hollow line art, hold out the same real stroke in another view and limit its search. Use filled containment only when there is a validated isolated mask. At multiple hits, text, dashed indications, hidden returns or movable silhouette contacts, split the span or leave it unresolved. Never select the nearest highlight or outermost stroke by default.

Automatic rail sampling requires a passed registration. The command writes a compatible drawings.json and an unapproved preview. Run drawings separately for the full check. Use registration.mode drawings, the generated case and its final report with the full inventory for lines. Projections, datums and original drawing versions must remain fixed. No drafting or measurement command authorizes a surface.
