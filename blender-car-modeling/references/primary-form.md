# First body pass

Set the package, silhouette and main character lines together. A shoulder crossing three future parts belongs to the original body. Its controls must affect all three. Decide where the line is sharp, where it rolls over and where it fades **before** cutting any of them. Keep a very soft side soft if no sharp line is supported.

## Evidence before a hard edge

1. Retrieve a set of clean, widely separated studio views of the actual trim first. Inspect the source. Record a manufacturer rendering as a rendering when known. A blank background alone cannot establish the lens, lighting or origin. Use diffuse fields if needed. A similar year's car is a hypothesis until the relevant feature is verified.
2. Fit each camera to physical anchors off the design line, including both wheels where possible. Estimate registration error using landmarks left out of the fit. Keep native photo coordinates. Separate registered patent drawings from perspective photos. A long lens still has perspective.
3. Establish longitudinal stations at the axles, cowl, pillars and extremities. Read height and width together. Follow a broad roll between adjacent cross sections, turning the sections around the ends. Follow the actual feature across future seams. Record a vanishing line's endpoint and let curvature diminish there.
4. Compare the suspected turn against fixed features under different light. A bright stripe on a round surface can move without any change of shape. Treat a line following the sun, tree, window or light box as a reflection. Never promote brightness, a depth proxy, a normal generated from it or another frame from that shoot into independent evidence. Check the signed section even if a trace matches in two photographs.

## Test actual controls

`s.first_form` measures existing working contour marks and internal lines on the same Study. Use only the current master with large-form marks. Use the intended support, e.g. bumper panels for a lower intake edge, so a far tyre cannot become a target for moving a bumper.

~~~python
# s already has the parent skin and s.mark observations.
line = dict(stations=[["Side",0,3,6], ["Side",1,4,7], ["Side",2,5,8]],
            out=[0,-1,0], observations={
    "A":dict(cue="turn", fits=True, origin="press", lighting="large softbox",
             pixels=marks_a, tolerance_px=budget_a),
    "B":dict(cue="turn", fits=True, origin="second shoot", lighting="overcast",
             pixels=marks_b, tolerance_px=budget_b)})
read = s.first_form(lines={"shoulder":line}, outline_limit=budget_per_1000)
~~~

Each triple names adjoining controls before, on and after the line across the panel. For each station give an independently observed XY or `None` for occlusion. Label the cue `turn`, `drawing` (registered orthographic), `highlight` or `uncertain`. Declare the shoot and the lighting setup. The tool cannot verify human labels. It discounts missing images, unknown light, nonmatching variants and ambiguous marks. Every station needs two origins and two lighting setups. A common file cannot count twice.

`HOLD` means investigate the failed support, angle or station before committing downstream cuts. `REVIEW` means inspect the candidate in bare shaded and stripe views. Neither result certifies a car. The measured turn is a control polygon angle. The signed chord distance depends on the selected neighbouring controls. Check the **evaluated** surface separately. Resist the temptation to make a broad roll sharp to increase a number.

## Distribute polygons by error

~~~python
from cage_spacing import simplify
rows, detail = simplify(dense_rows, error_mm=allowed_sag, max_span_mm=span_limit,
                        anchors=[shoulder_column, sill_column], growth=2.)
~~~

Columns are common to all sections. A tight turn in any section retains stations across the strip. Flat stretches can lose them. Pin interfaces, poles, support rows and the primary line. The bound is for the sampled polyline, before subdivision. Reset anchors when changing sampling. Inspect edge lengths along and across the strips. Avoid forcing a uniform grid or extending narrow support spacing across an entire door.

- Use **bevel** on a real rolled or machined edge with room for the actual offset. Set scale and local edge weights. Test perpendicular sections. Width mode, neighbouring angle and clamping affect the result. A modifier width alone proves no radius.
- Use **crease** only on named Catmull–Clark edges that require a sharper limit curve. Fade a character line via its supporting sections. Avoid accidental crease and bevel overlap or sharpening a reflection.
- Use **subdivision** on a clean, economical cage. Check corner contraction, centreline weld, radius and gap *after* evaluation. A resolved dense patch may require no further subdivision. Repeat the same view and dimension checks after every change.
- `car.py panel` includes cage edge percentiles in world mm, quad longest-to-shortest edge ratios, crease/weighted-bevel counts, overlapping edge IDs and the actual modifier order. Optional `max_edge_ratio` flags a panel-specific limit. A wide ratio can be deliberate at a return. Inspect the flagged face in context.

## Regressions

Compare the baseline and candidate against unchanged cameras, datum definitions, optical conditions, mark selections and tolerance. Keep silhouette and character line errors separate. Do not average away a failing angle. A photo used to diagnose or tune is no longer an independent test. Distinguish documented target dimensions, measured model values, photo estimates, and unsupported construction choices. Never present a guessed radius, projection depth or trim identity as measured.

Useful sources include the [KAIST vehicle section approach](https://sketch.kaist.ac.kr/pdf/publications/2025_uist_car_exterior_design.pdf), [Car Design News on form](https://www.cardesignnews.com/cars/car-design-essentials-part-2-muscles/499812) and [Alias diagnostic shading](https://help.autodesk.com/cloudhelp/2022/ENU/Alias-Reference/files/Menus/Object-Display-menu/GUID-9827166C-1FEC-4C74-A41D-DA808D5EA511.html).
