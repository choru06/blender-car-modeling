# Read the car before drawing it

Start with a working hypothesis about the volume. Test it from a second angle before investing in trim. For direct modelling, take just the relevant row below. For a formal cage plan use

~~~powershell
python -B $T design design.json read --blend Draft.blend
~~~

Run without --blend to check the plan, then check the draft. The frozen `cage` path requires it. Use reading.txt to explain decisions on that path.

## Look in this order

1. **Proportion.** Measure wheelbase, overhangs, cowl position, roof peak and the share of glass in a rectified side view. Estimate tyre outer diameter as rim inches × 25.4 + 2 × section width × aspect ratio / 100. Keep loaded hub height, actual rim lip and nominal diameter distinct. Check the A-pillar foot separately from the centre of the cowl. Drive layout alone cannot locate either.
2. **Stance.** Where the wheels stand in the body, how far the glass leans in (tumblehome), whether the sides tuck under. Leaning glass looks sporty, upright glass looks roomy.
3. **Volumes.** Name the big masses: lower body, glasshouse, fenders, haunches, bumpers. Say which one sits on or grows out of which. Where two volumes meet there is a ledge, an undercut or a soft blend. That is where edge loops belong.
4. **Graphic.** The side window outline is the strongest graphic of the side. Next the lamps, the grille and what is painted black to disappear.
5. **Lines.** Rank them. A good side has one gesture, one or two supporting lines, and the rest are joints. If everything looks equally important, look again from farther away.
6. **Surface.** For each panel: convex, flat, hollow or S-shaped, and where it turns fastest.

## What each line does to the mesh

| Kind | On the car | In the cage |
| --- | --- | --- |
| gap | Joint of two parts. The skin runs straight across. | An edge chain, never a crease in the finished surface. It must lie on the skin, not shape it. |
| graphic | Outline of glass, lamp, grille | An edge chain. The part behind it is fitted later. |
| bone | Convex ridge under taut skin | An edge chain with a radius. The panels on both sides are convex and meet at an angle. |
| shoulder | Ledge below the glass | Two chains: the ridge and the root. One chain alone turns it into a dent. |
| undercut | Ridge with a hollow below | Ridge, hollow, return. Three chains close together. |
| light_catcher | Low surface turned to the sky | A ridge and a slightly concave panel above it |
| silhouette | Outer contour | Centre profile or section. It moves with the camera and is no edge on the car. |
| opening | Wheel opening, duct | A free border with its own ring of quads |

**Lines end.** Decide whether the ridge meets another line, wraps around a corner or fades. At a fade, reduce the included change of slope over several observed sections. Continue its rows through the calm region and check whether a narrow support row leaves a scar. Fit the length to the car.

**Lines hand over.** At a shoulder flowing into a rising haunch, compare the ridge height and the section's widest point separately. If two lines should meet, check depth at the joint. A projected crossing can also be an occlusion, a reflection, an overhang or a separate part. Examine that possibility before welding anything flagged by LINES_MISS_IN_DEPTH.

## What a panel wants

| Ambiguous feature | Plausible first pass | What would change it |
|---|---|---|
| Broad skin | Start with a low crown. Inspect transverse cuts ahead of, on and behind both axles and at the pillars. | A repeated hollow or reverse curve on independent sections warrants an inflection. Preserve it through the door cut. |
| Corner tuck | In plan, compare the width of the sill, shoulder, hood shut and lamp at matching X stations. Wrap each at its own rate. | A square van or a planar lamp insert can hold width longer. Test the far corner in a near-frontal view. |
| Glasshouse | Approximate the side glass with a common sweep. At each pillar estimate inward lean from the Y difference divided by the Z rise. Model aperture, frit and visible glass separately. | A black pillar can hide a split or a change of curvature. Check a high view and seal returns. Front and rear glass may curve in two directions. |
| Floating mass | Read the lower body's painted edge, rocker and shadow separately. Compare arch-to-tyre clearance at the crown, leading and trailing edges. | Trim can make the opening look larger. Ride height and steered wheels can differ between references. Use the loaded stance in the target view. |
| Fascia or stamped ridge | Extend the primary surfaces to their theoretical intersection. Control the radius afterwards. Check two moving stripe directions. | A reflection that walks across features between views needs lighting tests. A diagonal press can change slope over the entire door. |

For a hidden span, try two plausible sections on copies. With [Shots](artist.md) project both into the least similar unused view. Look where they differ most, such as the far lamp, the outside of the A-pillar or the shoulder above the rear arch. Keep the uncertainty if both agree within image noise. [infer](infer.md) can transfer a measured section between rails.

Example. For the early IONIQ 5 the [manufacturer's description](https://www.hyundai.com/content/hyundai/worldwide/en/newsroom/detail/hyundai-ioniq-5-redefines-electric-mobility-lifestyle-0000000551.html) and [brochure](https://www.hyundai.com/sg/static/fo-brand/assets/etc/IONIQ5_SG_Brochure_R3.pdf#page=3) help identify the long wheelbase, full-width hood and pixel lamps. A 3,000 mm wheelbase and provisional 235/55 R19 yield 4.05 tyre diameters. Preserve that spacing. Trace the hood return past the lamp and test both planes of the door stamping across the seam. Check the specific bumper, wheel and mirror option from the supplied images.

## design.json

~~~json
{
  "vehicle": "Make, model, generation",
  "body": "two box hatchback",
  "theme": "One sentence: what the shape tries to say",
  "volumes": {"lower body": "...", "glasshouse": "how it sits on the body", "haunch": "where it grows from and dies"},
  "lines": {
    "Haunch": {"kind": "bone", "rank": 1, "why": "gives weight to the rear wheel", "starts": "fades in inside the rear door", "ends": "tail lamp"},
    "Door*": {"kind": "gap", "rank": 3, "why": "joints"}
  },
  "forms": {"DoorLower": {"form": "convex", "why": "one calm surface between shoulder and crease"}, "Roof": {"form": "convex", "why": "low crown"}},
  "measure": {"front_hub": [-1300, 330], "rear_hub": [1300, 330], "wheel_mm": 670,
              "lines": {"screen": "Long.Screen", "backlight": "Long.Back", "belt": "Belt", "roof_rail": "RoofSide", "sill": "Sill", "roof": "Long.Roof", "nose": "Long.Face", "tail": "Long.Tail"}},
  "seen": {"wheelbase_in_wheels": 3.88, "glass_share": 0.32}
}
~~~

Names accept patterns. The longest match wins. forms uses the panel names of the cage. seen holds ratios you measured in a photo by hand, before looking at the 3D result. If they disagree with the lines, one of the two is wrong and the build stops.

| Finding | Meaning |
| --- | --- |
| LINES_MISS_IN_DEPTH | Two lines meet in one view but not in space. The most common cause of dents. |
| LINE_WITHOUT_REASON | Nobody said what this line is for. Read it or delete it. |
| PROPORTION_DISAGREES | Photo ratio and 3D lines differ by more than 4 percent or 3 degrees. |
| UNUSUAL_PROPORTION | Outside what road cars usually have. Check the reading, never force the car into the band. |
| NO_HIERARCHY | More than three shaping lines are called the most important one. |
| PANEL_AGAINST_FORM (cage) | A panel you called convex is hollow. Repair the lines around it. |

## Sources

[Volumes and proportions](https://www.hagerty.com/media/?p=191742), [wheelbase and overhangs](https://www.hagerty.com/media/?p=188075), [dash to axle](https://www.hagerty.com/media/?p=181035), [stance](https://www.cardesignnews.com/cars/car-design-essentials-part-1-bones/482965), [surface character](https://www.cardesignnews.com/cars/car-design-essentials-part-2-muscles/499812), [design glossary](https://www.cardesignnews.com/designers/a-is-fora-comprehensive-glossary-of-automotive-design-terms/506932), [theoretical intersections](https://help.autodesk.com/cloudhelp/2014/ENU/Alias/files/GUID-FDDA71B2-ABC0-4906-8832-A40FB9751E94.htm). Mesh decisions are working suggestions.
