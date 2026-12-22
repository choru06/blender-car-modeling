# Read the car before drawing it

A line is not a coordinate. It is there to hold a volume, to make a wheel look strong or to hide height. An agent that copies coordinates without reading them joins lines that belong to different surfaces, spreads polygons over flat panels and smooths away the one ridge that makes the car recognisable. Do this step after looking at the photos and before drawing lines. It takes a few minutes and saves the rebuild.

~~~powershell
python -B $T design design.json read --blend Draft.blend
~~~

Run it once without --blend to check the text, then again on every draft. `cage` refuses to build without it. Show the user reading.txt together with the lines. A wrong reading is easier to correct in one sentence than in a mesh.

## Look in this order

Never start with details. Each level must be right before the next one means anything.

1. **Proportion.** Wheels first. Measure the wheelbase, overhangs and height in wheel diameters in a clean side photo. Compact cars sit near 3 to 3.25 wheels, large sedans near 3.75, and cars with recent large wheels can differ. Then the distance from the front axle to the base of the windscreen: short on front-wheel drive, long on rear-wheel drive. Then how much of the body side is glass.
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

**Lines end.** Decide for each shaping line whether it runs into another line, wraps around a corner or fades. A fade needs length: the angle of the ridge shrinks to zero over 200 to 500 mm while the chain itself continues as an ordinary loop. A crease that simply stops leaves a pinch.

**Lines hand over.** When one ridge dies while the next one starts, as a shoulder does before a haunch, they are two surfaces overlapping for a short distance. They must not cross in the side view at different depths. LINES_MISS_IN_DEPTH finds this before it becomes a dent. Shorten the weaker line or move its depth. Do not let the mesh average them.

## What a panel wants

- Skin on a car is stretched. Large panels are slightly convex in both directions, even roofs and doors that look flat. A panel that caves in by accident looks like a repaired accident.
- A curve that turns evenly looks like a pipe. Real sections turn slowly over most of their length and faster near one end. Keep loops where the curvature changes, not at equal distances.
- Seen from above, both ends of the body narrow toward the bumpers. Lamps and bumper corners sit on that turn and are never in one flat plane.
- Glass bends mostly one way. Side glass leans in and belongs to one large barrel.
- Highlights show the truth. A stripe along the body side should run from lamp to lamp without a wobble, bend at declared ridges and nowhere else.
- Two surfaces first, then the radius between them. Extend both as if the edge were sharp, look at that intersection line, then round it. This is why lines are set sharp first in `cage`.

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

[Volumes and proportions](https://www.hagerty.com/media/?p=191742), [wheelbase and overhangs](https://www.hagerty.com/media/?p=188075), [dash to axle](https://www.hagerty.com/media/?p=181035), [stance](https://www.cardesignnews.com/cars/car-design-essentials-part-1-bones/482965), [surface character](https://www.cardesignnews.com/cars/car-design-essentials-part-2-muscles/499812), [design glossary](https://www.cardesignnews.com/designers/a-is-fora-comprehensive-glossary-of-automotive-design-terms/506932), [theoretical intersections](https://help.autodesk.com/cloudhelp/2014/ENU/Alias/files/GUID-FDDA71B2-ABC0-4906-8832-A40FB9751E94.htm). The fade lengths, the mesh column and the panel rules are working rules of this skill, not quotations.
