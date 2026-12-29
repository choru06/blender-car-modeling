# How a car is put together

Determine the load path, mount and movement for the specific vehicle. A steel unibody, a body on a separate frame, a composite tub and an integrated casting need different interfaces. Check repair sections, part diagrams and open views. Use the list below as a conventional example. The agent decides which joints actually exist.

~~~json
"anatomy": {"Band?": "rear_bumper", "Ledge*": "gate"},
"gaps": {"DoorF": null, "HoodSide_*": null, "RoofSide": null},
"pockets": {"Plate": {"deep_mm": 20, "walls": ["Recess", "Shelf"]}}
~~~

- anatomy gives a role to every panel. Most names already say it (DoorF2, Fender1, GlassR). Write down only those that do not. An empty `{}` switches it on.
- gaps then only says **which lines open**. null takes width, depth, step and both edges from the table below. Write a number only if you measured it in a close view.
- Where two different parts meet along a panel side that has no line, `live` draws it: Border_a_b, listed under borders in the report. Look at it in a photo.
- pockets pushes a floor in as it stands: the place for the number plate, the bowl behind a handle. Its walls lean over to it, its outline stays.

## Order of the parts, from the frame outwards

1. **Fixed structure.** Trace where the side ring, pillars, roof rail, sill and quarter meet. A welded assembly may contain many pressings. Check the actual part boundaries before interpreting SPLIT_IN_ONE_PRESSING.
2. **Hung on it**: doors, hood, tailgate, fuel door. An outer skin folded around an inner panel, so the edge is thin and round and steps back behind. They have to move.
3. **Removable panels.** Identify bolts, clips and overlap at the fender and bumper. Use the target joint to choose a reveal, a tight butt joint or a covered edge.
4. **Set in**: lamps, grille, meshes, skid plates. Mesh lies some mm deeper.
5. **Laid on**: wheel arch and sill cladding, belt mouldings. No gap: the panel runs on under them, they end on it with their own thickness.
6. **Glued or sliding**: glass, always lower than what holds it, side glass most of all.

On a real line panels are set from the fixed rear quarter forwards: rear door to quarter, front door to rear door, fender to front door, hood to both fenders. Judge gaps in that order.

## Joints

| Between | Gap mm | Step | Kind |
| --- | --- | --- | --- |
| Hood, fender | 3.5 (2 to 5) | hood 1 lower | opens |
| Fender, front door | 4 (3 to 5) | leading part 0.5 proud | opens |
| Front, rear door | 4.5 (3 to 5.5) | leading part 0.5 proud | opens |
| Rear door, quarter | 4 (3 to 5) | leading part 0.5 proud | opens |
| Window frame, roof or pillar | 4 to 5 (3 to 10) | even | opens, with a dark seal in it |
| Door, cladding below it | 5 (3 to 9) | even | opens |
| Tailgate, quarter | 3.5 (2 to 5) | gate 0.4 lower | opens |
| Tailgate or its spoiler, roof | 5 to 6 (3 to 9) | even | opens |
| Tailgate, bumper | 6 (4 to 10) | even | opens |
| Hood, bumper, lamp or grille | 5 to 5.5 (3 to 10) | even | opens |
| Hood, cowl | 6 (4 to 14) | hood 6 higher | opens |
| Bumper, fender or quarter | 1 (0.5 to 3) | even | fixed |
| Lamp, everything fixed | 2 (1 to 3.5) | even | fixed |
| Mesh, its frame | 1 | 3 deeper | fixed |
| Cladding on fender or quarter | none | 3.2 on top | laid |
| Bright strip on paint | none | 1.5 on top | laid |
| Belt moulding on a door | 3.5 (0.5 to 6) | 1 on top | its rubber lip, a dark line below the strip |
| Windscreen, roof or pillar | 4 (2 to 7) | glass 1 to 1.5 lower | seal |
| Side glass, its frame | 2.5 (1.5 to 4) | glass 4 lower | seal |

Radius of the outer edge: hem 1.1, plain pressing 1.8, moulded plastic 1.2, arch and sill mouldings 3, glass and lamps 1.5, bright trim 0.8 mm. Behind a hem the wall steps back 2 mm after 1.5 mm. Around a corner of more than 16 degrees nothing lies on anything: there both stand side by side.

**One line is one joint.** A belt moulding passes glass, black frame and pillar on its way, but its gap does not change there. What has to move decides, then the longest neighbour.

**A table is a first guess.** On a small SUV checked with `witness` against 11 photos nearly every opening was 1 to 1.5 mm wider than the table, over the doors and in front of the hood by 4 mm. Measure your car, write the widths into gaps.

### What single parts show

Photos of used parts, taken off the car, answer what no photo of the closed car can. Seen on one small SUV, typical for its kind:

- **Fender**: one pressing with a flange of about 30 mm all around the arch, holes for clips in it. The arch moulding is clipped on to it, so fender and door metal run on under the plastic, and the door carries its own piece of moulding.
- **Tailgate**: the glass is as wide as the gate, no painted frame beside it. Painted ears rise beside its lower corners, below them the edge runs around the tail lamp, and the lamp stays on the body. The spoiler is a part of its own in roof colour and comes off with the gate, a narrow painted strip of the gate lies in front of it. Two hinges near the upper edge, 0.6 of its width apart.
- **Rear door**: the skin is painted up to the belt only, the window frame above it is black. The bright strip runs over the whole door, thins out at its end, rubber above and below. Between glass and rear frame stands a black corner piece with a seam of its own. A round seal runs all along the inner edge.
- Over the doors runs one wide dark slot. It ends where the last door ends. What goes on behind it is a hairline between two fixed parts.

### What this rests on

- Service data: Tesla bulletins for hood to fender 2.75 (1.75 to 3.75) with the hood 1.0 lower (0.1 to 1.9), tailgate to quarter 3.1 (1.9 to 4.3) with the gate 0.3 to 0.6 lower, tailgate glass to roof glass 6.3 (4.55 to 8.05). Mercedes 219 and BMW E39 values in [making](making.md).
- Rivian body panel guide (I-CAR): work from the fixed rear quarter panel, the edge a part turns to the wind stands at least 0.5 mm proud of the one behind it, and at least 2 mm stay free between door and hood on the way open.
- Hem: outer radius about half the inner sheet plus the outer sheet, US 2007/0186608, 1.1 mm for 0.75 mm steel. Side glass 3 to 6 mm thick and about 4 mm below its frame, US 5174066. Arch moulding drawn tight on to the panel, US 4784430. Bumper skins with slots on a bracket at the fender, US 8029049. A spoiler needs room to the roof because it turns with the gate, US 7490891.
- Door hinge axis: 86.5 to 88 degrees in front view, so the door falls shut (door study, seen only as a summary).
- EU 1003/2010: a rear plate needs a flat place of 520 x 120 or 340 x 240 mm, within 5 degrees of square to the car.
- **Assumed**, not measured: cladding and strip thickness, lamp, mesh, skid and trim joints, radii of plastic, lamps and glass, depths of seals. A close photo beats every one of them.

## Does it open: `structure`

~~~json
{"body": "live7", "open": 0.85, "sections": [["Lid", "Strip"]]}
~~~

`car.py structure structure.json out` reads a finished body with an anatomy, changes nothing on its skin, and gives

- **sections.jpg**: a cut through every kind of joint, square to its line, on a 5 mm grid, with gap and step measured. Read it like a drawing office does: edges round, one behind the other, nothing crossing.
- **open.jpg**: the car with doors, hood and tailgate open. Whatever nobody drew shows here at once.
- **the hinges**. For every closure many axes are tried, only such as can be built, and the edge is turned all the way out against the flange of everything around it. The first degrees go in steps of an eighth, because an edge half a metre from the hinge passes a thin strip in one degree. least_room_mm is what stays free.
- **the inner side**: shut faces and inner panels of what opens, window frames, and on the body the pillars, sill and gate aperture with their seal, all running along the true outline. Between them lies 8 to 12 mm of air.
- **groups.json** for [asset](asset.md) with hinge point, axis and angle, and inner.json for [parts](parts.md): `{"type": "structure", "name": "Structure", "from": "structure7"}`.

| Issue | Means | Cure |
| --- | --- | --- |
| CANNOT_OPEN, under 1 mm, FAIL | One edge leans over the other, or is hit on the way | Look at the cut there. Mostly a trim strip or cowl drawn too steep |
| OPENS_TIGHT, under 2 mm | Too little room for a real car | Same place, same cure |
| OUTLINE_OPEN | The outline of a closure has a hole | A line is missing in gaps, or a role is wrong |

Why cars look the way they do at these places, and what to check when a door hits:

- Whatever lies in front of the hinge axis swings **inwards** while the rear goes out. So the front edge of a door stands only a few centimetres before its hinge, and the window above it leans back with the pillar. A front edge that runs straight up to the roof swings its glass into the roof.
- The axis lies 6 to 12 mm below the widest place of the front edge. Every mm deeper pushes the edge forward, into the fender. A front edge that bulges far out in the middle has no good axis.
- A tailgate turns about the rear edge of the roof, so a spoiler on it needs its gap to the roof along the whole width.
- Nothing may lean over the edge of something that opens, not by a millimetre: cowl strips, belt mouldings, lamp corners.

A hood that cannot open has nothing to do with hinges. The lines around it are wrong in depth. This is one more way in which the metal inspects the drawing.

## Issues of `live` with an anatomy

ROLE_UNKNOWN: name the role. PART_MISSING: a part every car has is not there. PARTS_GROWN_TOGETHER: two parts without a joint between them. SPLIT_IN_ONE_PRESSING: a shut line where no car has one. GAP_UNUSUAL: a width you gave that hardly any car has there. All of them are questions to the photo, not orders. A clamshell hood or a pickup answers some of them with "yes, really": then say so to the user and leave it.
