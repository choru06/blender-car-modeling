# One inspection sheet for a change

Use one low-cost preview to choose the next correction and one paired sheet to check it. Hold the lens, camera transform, image dimensions, reference marks, mask and lighting fixed. Start from [registered views](shape.md#freeze-the-drawing). Use a folder dedicated to working photos. Reserve two or three other angles and a separate light setup for the final review.

~~~powershell
$T = './blender-car-modeling/scripts/car.py'
python -B $T shape given.json first --blend First.blend --sheet --compact
python -B $T shape given.json second --blend Body.blend --sheet --previous first --compact
~~~

`given.json` may contain just `dimensions` and `views`. Without views the tool shows four fixed package cameras, including a front three-quarter view. They can reveal a new dent but do not establish likeness. Existing [shape](shape.md) sources also work. Exit 2 means inspect the result.

For [Study](mesh-study.md) patches, use `s.review_sheet("first")`, then `candidate.review_sheet("second", previous="first", cache=False)`. Both use only working guides. Mask paths resolve relative to the study reference or, for the CLI, the job JSON. A fresh output folder is required.

## Read sheet.jpg

- Check the source overlay and the silhouette at the same angle. Amber indicates the current model or excess coverage. Cyan indicates the earlier outline or missing coverage. Green dots mark the reference. Only supplied masks provide full-image reference comparisons. With no mask, white is model coverage. The paired mask then shows changes between meshes.
- Inspect the clay and camera-space normals. The paired board uses its third column for the previous clay. The same cheap lighting is applied to both meshes. Actual materials, glass refraction and reflections need a separate render.
- The seam panel marks depth jumps between adjacent visible parts, yellow to red up to 30 mm. Cyan indicates narrow background runs between parts. An occlusion can look like a panel gap. Check [real joins](shape-joints.md) and `structure` before changing a seal or opening.
- In the change panel red comes toward the viewer, blue recedes. Amber and cyan have no common depth. Depth comes from the mesh along the camera axis. Switching visible parts can create a large value even after a tiny edit. Never infer physical panel travel from that value.
- The lower strip enlarges a suspect region. Both grayscale depth crops share the same window. A paired review rechecks the earlier mark even if the worst error moves elsewhere. On `FORM_SUPPORT_JUMP`, inspect the old panel end and the next visible part. If a bumper ends just above a scan, its next hit may be an arch hundreds of millimetres away. Do not extend that arch to satisfy the mark.

## Optional masks and budgets

Use `"sheet":true` instead of the CLI flag or set options in the job. This example assumes large source photographs. Omit unused views. Points are in native pixels.

~~~json
{
  "reference": "given.json",
  "storage": "report",
  "sheet": {
    "width": 720, "use": "guide", "views": ["P1", "P3", "Rear"],
    "limit_mm": 12, "cache": true,
    "masks": {
      "P1": "P1-mask.png",
      "P3": {"box":[80,120,1820,930], "keep":[[800,620]], "drop":[[450,910]]},
      "Rear": {"polygon":[[200,580],[320,370],[630,310],[830,480],[820,620],[240,620]],
               "ignore":[[[330,600],[630,600],[630,650],[330,650]]]}
    }
  }
}
~~~

1. Use a native single-channel PNG with white car (255), black background (0), gray unknown (127 or 128). Alternatively trace a polygon and ignore uncertain areas such as wheel shadows. Draw on the reference before looking at the model. Include the same physical surfaces in the [capture](shape.md#fast-start-with-a-registered-car). The review rejects byte-identical copies of images from the opposite group supplied as masks. It cannot recognize every retouched copy. Keep development and final sources in separate folders.
2. For a first guess, give GrabCut a box [left, top, right, bottom] excluding its right and bottom edges. Add foreground and background seeds. The segmentation runs independently of the mesh, at up to 900 px on the long edge. `AUTO?` can include the road, a shadow or another vehicle. It remains unverified and cannot direct a correction or establish improvement. Supply a corrected manual mask and restart the baseline.
3. `sheet.json` records intersection over union, excess and missing pixels at the inspection resolution, boundary P95 per 1000 px of width, and depth changes over common support. When an ignored pixel or a clipped silhouette at the frame could hide a closer boundary, that distance contributes to `boundary_unknown` instead of `boundary_used`. The disagreement on known pixels still counts. Check sample counts, prior crops and the largest remaining discrepancy in each view. A few changed pixels can be raster sampling noise. Inspect at higher resolution with a new baseline before reshaping a panel.
4. Select up to four views in order. The default uses the first four guides. Unshown views are listed in `omitted`. In a separate final CLI job choose `"use":"check"` for withheld cameras. Exposing a check for revisions makes it a working view. The sheet never changes fit controls. Refuse to call a change verified if the only support is a single reflection or automatic mask.
5. Keep `sheet.json`, `projections.npz` and the original report for comparisons. No original photographs go into the cache. The sheet itself can contain private images. Set `cache:false` for the last iteration. Use `width` from 240 to 1280 and positive `limit_mm` up to 1000 for display saturation. A different evidence set requires a new baseline.

For a sheet, the short profile, number of measured marks and suggested contour locations cover only the displayed views. `sheet_scope.unshown` counts other views. Exit status, issue codes and the full `report.json` still cover every input. Keep genuinely unseen checks in a separate input until verification.

## Find daylight through the body

A thin crack inside a wheel arch can add many boundary samples while changing almost no silhouette area. Check `sheet.json` under `views → <view> → openings`. This reuses the visibility pass, even without a photo mask. For a closer look on a working [Study](mesh-study.md), run

~~~python
report = s.openings("P1", "gaps.png", width=1280, limit=4)
print(report["pixels"], report["largest"][:1])
~~~

Only empty pixels with no eight-neighbour path to the frame count. Red marks the actual samples. Nearby misses are grouped after one pixel of dilation for reporting only. Each orange box has a pixel count, `box` as left, top, width and height, one empty pixel `xy`, the corresponding native pixel-centre coordinate `native_xy`, and up to six visible bordering `parts` ranked by contact. The sheet lists three clusters. The standalone call lists up to `limit` (1–10) and writes nothing when the path is omitted.

Check the named parts at a second resolution and angle. A designed grille, an open spoke or a grazing silhouette can also pass light. Inspect the real lip, liner and section before changing geometry. A cavity with a panel behind it has no empty ray. Neither transparency nor watertightness is tested. Scores and pass criteria are unchanged.

The inspection sequence adapts [Che0dan's OpenCV review notes](https://x.com/che0dan/status/2137065298943766818) and [the multi-panel example by 凡ジニア](https://x.com/gznnk_/status/2136648780338618635) to vehicle surfaces and fixed camera measurements.
