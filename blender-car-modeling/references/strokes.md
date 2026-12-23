# Drawing lines

A line needs no matching points. Every photo only says where the edge runs, and two photos from different sides fix it in space.

## 1. Enlarge with rulers

~~~json
{"images": "traced/request.json", "cuts": [{"photo": "P2", "box": [560, 380, 900, 620], "scale": 4}]}
~~~

`zoom zoom.json cuts` writes the cut-out with rulers in photo pixels. Read the edge off to about half a pixel. Six to ten points are enough for a long bow, more only around a corner.

## 2. Type it, photo by photo

~~~json
{"cameras": "traced/request.json", "body": "body7", "lines": {
  "LampLow": {"P2 left": [[668, 511], [690, 525], [720, 527], [780, 521], [850, 511]], "P17 right": [[1071, 636], [1040, 652], [985, 649]]}}}
~~~

`stroke strokes.json drawn` returns one line in space per name. left and right name the side of the car the photo shows, everything is stored on one half. Rules:

- The same edge in every photo: the lower edge of a chrome strip is not the upper one, the gap is not the lip beside it.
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
