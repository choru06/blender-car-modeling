# How a real car is made, and what that means for the model

Every visible part comes out of a press, a mould or a furnace. Model what those can do. A measured value from photos, drawings or the car always beats a default below. Defaults appear in the report under assumed.

## No edge without a radius

| Where | Rule in the tools | Basis |
| --- | --- | --- |
| Feature line in a panel | fold_radius_mm in shell, never below 20, 8, 7 and 4 mm where the sheet turns 5, 10, 15 and 20 degrees | Smallest radii reached in pressing tests, Lee et al. 2021, doi 10.1007/s12239-021-0089-0 |
| Edge of a door, lid or hatch | bevel_mm 1.0 outside and inside, thickness_mm 2.2 | A hem is the outer skin folded around the inner one. The outer radius is the sheet thickness plus 0.2 to 1.0 mm (patent CA 2483768); 0.75 mm sheet is assumed |
| Free border: arches, sills | Rounded like a hem on both faces | Same |
| Wheel opening | Folded inward 15 mm with a 3 mm bend, flange_mm and flange_radius_mm | Assumed. Look under the arch in a photo |
| Corner of a panel in side view | corner_mm 8, or {"PillarL": 14, "default": 8} | Assumed. Read it from a photo |
| Lines that meet at a slant | Kept as drawn. The tool adapts. Below 30 degrees check the photo | A needle of sheet metal is not a part |

HARD_EDGE in shell or cut names any place that still turns more than 35 degrees in one step.

## Openings are not all alike

seams chooses gap_mm from the family of each line. Override with one number or {"Hood": 3.8}.

| Between | Default | Seen in service data |
| --- | --- | --- |
| Hood and fender | 3.5 | Mercedes 219: 3.5 +/- 0.5 |
| Front and rear door | 4.5 | BMW E39: 4.5 +/- 0.25 |
| Door outline | 4.0 | BMW E39: fender 4.25, rear fender 4.0 |
| Deck or hatch | 4.0 | Good moving panels run 3.5 to 4.5 |
| Roof ditch | 10 | About 20 on older cars, 10 on newer ones, none with laser brazing |
| Bumper to body | 2.0 | Assumed. Fixed parts sit closer than moving ones |
| Lamp | 2.0 to 2.5 | Assumed. A hood over a lamp needs about 4, Mercedes 219: 4.0 +/- 0.5 |

With [anatomy](structure.md) in the plan every joint of the body gets its width, step and edge from a table of the parts that meet there.

Left and right must match before the absolute value matters. Front and rear door gaps stay within 1 mm of each other (BMW X3 manual).

## Can it be pressed

seams checks every panel on the uncut skin and lists panels in its report.

- press_from and steepest_deg: the best direction out of the die and the steepest wall left. Beyond 90 degrees the die locks. PANEL_UNDERCUT stops the cut. Move the line or split the part.
- radius_mm: the usual crown, lengthwise and across. One published range for outer panels is 2 to 10 m by 0.4 to 4 m (US 12698040). A larger flat share is reported. Flat skin dents and looks hollow.
- blank_mm: size seen from the press.
- The rest of the body never leaves one die. Real cars join the roof to the sides in a ditch or a brazed seam, and bolt the front fenders on. Look for those joints in the photos and draw them.

## What the parts are

| Part | Made by | Model it as |
| --- | --- | --- |
| Hood, doors, deck, fenders, sides, roof | Pressed steel or aluminium | One crowned skin, hemmed edges, soft feature lines that fade out |
| Bumpers, sill and arch trim | Injection moulding, wall about 2.5 to 4 mm | Own part, at least 1 degree of draft, more with grain, small even radii |
| Windscreen | Two bent sheets with a film, about 5 to 6 mm | Smooth single bend, no feature line, slightly below the roof skin, black border over the glue. Made by [dress](dress.md) |
| Side glass that drops | Bent glass | Part of a barrel or a slight screw, so it can slide into the door |
| Lamps | Clear moulded cover over a housing | Lens flush with the skin, visible depth behind it. Made by [dress](dress.md) |

## Shape habits worth checking in photos

- Sides lean inward above the belt line, glass more than the door.
- A feature line rarely has one sharpness. It opens and fades before a panel edge.
- Shut lines run square to the skin and follow the wheel opening at an even distance.
- A door must swing out. Its front edge turns inward behind the fender.
- Highlights run across a shut line without a step.

The last group is guidance for the eye. The tools do not measure it.
