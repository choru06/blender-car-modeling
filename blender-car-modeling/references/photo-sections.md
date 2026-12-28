# Bound a shoulder before building panels

Choose an end or three-quarter shot for width and a side shot for crown height. Trace the whole car in each native frame. Use [reviewed masks](image-review.md#optional-masks-and-budgets) beside the study reference or polygons with `ignore`. Mark occluders, cropped trace ends and uncertain shadows unknown. Keep glass and hidden bodywork inside the silhouette. Never use a GrabCut guess.

~~~python
from mesh_study import Study
from photo_sections import sections

s = Study("given.json")
r = sections(s, {"End": "end.png", "Side": "side.png"},
             x=[-800, 0, 900], y=[-1200, 1200], z=[600, 1800], path="limits.png")
j = abs(r["z_mm"] - 950).argmin()
k = abs(r["y_mm"] - 450).argmin()
print(r["stations"], r["y_max_mm"][:, j], r["z_max_mm"][:, k])
~~~

Read the right shoulder at Z=950 and the roof at Y=450 across the three X stations. All coordinates use axle-centred mm. Compare `y_min_mm` on the left independently. Each array starts with X in supplied order. Y limits index increasing Z and the Z ceiling indexes increasing Y. Read only a few rows. Omit `path` for zero writes or choose one new PNG or JPEG.

OpenCV tests the projected pixel box of each YZ cell at native resolution, expanded by `margin_px=1` on every side. Increase it for registration or tracing uncertainty. Only fully known background rules out a cell. Blue and amber cells remain possible. Amber has fewer than two known views. Cyan marks outer cell edges. A limit needs a blocking view and another known view crossing by at least 5 degrees at the edge. A crop, an unknown island or the search boundary can leave a limit unavailable (`NaN`). Never bridge it. Widen the ranges or add a clear angle.

`stations` lists known fractions per view and `bounded`, `partial`, `underconstrained` or `empty`. Empty means no surviving cells. Check masks, pose and ranges. Even a bounded envelope can include mirrors, other stations and empty space. It cannot recover recesses, depth or physical point matches. Place your own controls inside and check [local planes](photo-plane.md) for taper.

Use 2–6 working guides up to 16 MP each, 1–24 X stations and increasing Y/Z ranges. `step_mm=10` is the maximum spacing. Start coarse, then narrow the crop around a pillar. Limits are 768 samples per axis and four million cells total.
