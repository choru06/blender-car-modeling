# Drawing lines

A line needs no matching points. Every photo only says where the edge runs, and two photos from different sides fix it in space.

Two ways. `joints` for everything with corners: bumpers, grille, lamps, number plate recess. `stroke` for long free lines. Start with the corners, long lines then end in points that are already true.

## Corners first: joints

A level edge seen from eye height looks the same at any depth. Drawn alone it may lie 20 to 50 mm wrong, and the bumper comes out crumpled. A corner is a point: two photos fix it in all three directions, three show whether you read the same corner.

~~~json
{"cameras": "traced/request.json",
 "points": {
   "A": {"P2 left": [828, 555], "P17 right": [902, 692], "P14 right": [226, 476]},
   "Mid": {"start": [-2124, 0, 727], "hold_mm": 10, "middle": true}},
 "lines": {
   "FogTop": {"from": "A", "to": "E", "numbers": 1, "photos": {"P2 left": [[700, 560], [760, 556]], "P17 right": [[1010, 698]]}},
   "FogSide": {"from": "A", "to": "B", "numbers": 0}},
 "faces": {"Frame": {"lines": ["FogTop", "FogSide"], "off_mm": 1.5}},
 "round": {"A": {"lines": ["FogTop", "FogSide"], "radius_mm": 22}}}
~~~

- Read the theoretical corner: where the two straight runs would meet. The radius goes into round. Leave readings inside the radius away.
- numbers: 0 straight, 1 one bow, 2 or 3 when the bow changes. through ties a line to further points.
- faces: which lines are one pressed face. This is design knowledge and worth more than another photo. The report says by how many mm the lines agree: under 2 mm the face is real, above 4 mm it is two.
- start with hold_mm for a point no photo fixes, mostly on the centre line. middle keeps it on the centre.
- PHOTOS_DISAGREE at one point: read that corner again in all photos at large scale with `zoom`, usually one reading sits on another edge. DEPTH_UNSURE: add a photo from another side or a face.
- joints.json holds lines and points. Take both into the layout, the points as nodes.

## Then the gaps that run up the side, then what crosses them

Order matters more than care. A door gap is seen from the front, from behind and square on, so photos fix it to 1 or 2 mm in all directions. A level line (belt, shoulder, sill, crease) knows its height only. So:

1. **Gaps first.** `section` with the heights where character lines cross it. From the side a gap is one calm curve, its depth may break at those heights. What comes out is the section of the body side: how far a ridge stands out, how deep a hollow lies. Without it the side is guessed and always too flat.
2. **Level lines take their depth from the gaps**: `meets`. Arches meet the gap that ends on them, the sill meets all of them.
3. **Lines that cross are the proof.** Solved apart, they pass each other within 2 or 3 mm. 10 mm means one of them follows another edge.

~~~json
{"cameras": "traced/request.json", "lines": {
  "DoorGap": {"section": [988, 600, 474], "P1 left": [[414, 190], [399, 350]], "P2 left": [[1650, 385]], "P17 right": [[388, 165]]},
  "Belt": {"meets": ["DoorGap"], "bends": 0, "P1 left": [[10, 211], [600, 192]], "P17 right": [[0, 237], [829, 247]]}}}
~~~

A photo square on to the side is worth the most: it gives the true shape of every side line in one look. Find one before you start.

## A car line does not sway

Clicks are shaky, the car is not. `bends` says how often a line may change the side it bends to: 0 for a bow, 1 for an S. With 0 the solver allows one way only, seen from the side, from above and from the front. More numbers may follow the clicks closer, but a rule that begins to sway is thrown away. Never raise bends to get closer to a click, read the clicks again.

- Clear edges have two sides. For a lamp or a glass take the edge of the paint, not the inner edge of its bright rim.
- A soft fold shows as a band of light that wanders with the photo. Take the middle of the band in three photos, the solver finds the ridge.
- Two ends that meet are joined by going on in their own direction. Pushing an end sideways leaves a hook.
- After every round `live` reports LINE_SWAYS. The list has to be empty.

## 1. Enlarge with rulers

~~~json
{"images": "traced/request.json", "cuts": [{"photo": "P2", "box": [560, 380, 900, 620], "scale": 4}]}
~~~

`{"at": [-830, 850, 960], "half": 65}` instead of photo and box cuts the same place on the car out of every photo that has a camera, side by side. `zoom zoom.json cuts` writes the cut-out with rulers in photo pixels. Read the edge off to about half a pixel. Six to ten points are enough for a long bow, more only around a corner.

`{"at": [1600, 250, 1530], "half_mm": 260, "photos": ["P3", "P5"], "lines": ["Spoiler*"], "dark": true}` puts the untouched photo beside the same cut with the drawn lines, one row per photo. dark pulls black places apart until the edges in them can be seen.

## 2. Type it, photo by photo

~~~json
{"cameras": "traced/request.json", "body": "body7", "lines": {
  "LampLow": {"P2 left": [[668, 511], [690, 525], [720, 527], [780, 521], [850, 511]], "P17 right": [[1071, 636], [1040, 652], [985, 649]]}}}
~~~

`stroke strokes.json drawn` returns one line in space per name. left and right name the side of the car the photo shows, everything is stored on one half. Rules:

- The same edge in every photo: the lower edge of a chrome strip is not the upper one, the gap is not the lip beside it.
- **Two photos always agree.** Two lines of sight meet somewhere, so two photos that fit to 0.2 mm prove nothing. The white band on a hood was solved from two photos to 0.2 mm and 12 mm too low: in one photo it was the step in the metal, in the other the mirror image of the chrome strip behind it. A third photo from another side, or the one you left out, is the proof. Draw the result into a photo that had no say before you use it.
- **Look at a corner by itself.** A joint can lie right along its whole length and still end 40 mm too early, because it only slid along itself, and no tool that looks across the line will see that. Cut out every corner where three lines meet, in four photos, and click the corner.
- A level line needs a photo from the front, from the back or from higher up. DEPTH_UNSURE says how far it could still move. A photo from the same height does not help.
- PHOTOS_DISAGREE: one drawing follows another edge, or a camera is off. Look, do not average.
- middle: "start" or "end" puts that end on the centre line of the car.

## 3. It becomes a rule

What comes out is the simplest rule that stays within the reading error: straight, one bow, or two with a rounded corner. rule: false keeps the free curve, for the rare line that really is one. Lines that meet share one point, and crossing lines are moved there by one calm sweep, never by a kink.

## 4. Check the drawing before the surface

~~~json
{"images": "traced/request.json", "cameras": "traced/request.json", "drawn": "lines.json", "body": "body7", "cuts": [{"photo": "P2", "box": [560, 380, 900, 620]}]}
~~~

Red is the drawing, green what was built. Red off the edge: read again. Red right and green off: the drawing is fine, do not touch it. The sheets push it away, see [sheets](sheets.md) and lines_against_sheets in the report of `live`.

Look for a ㄱ shaped line that is one run: it is two runs with a rounded corner. Look for ends that stop in the middle of nothing.
