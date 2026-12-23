# Wire: a whole line from two to four clicks

`trace` finds the cameras and the main lines. From then on `wire` is the fast way to get every other line: click where it turns in **one** photo, the edge is followed by itself, the present body gives the depth and the other photos correct it.

~~~powershell
python -B $T wire wire.json more
~~~

~~~json
{"cameras": "traced/request.json", "images": {"P1": "photos/nose.jpg", "P2": "photos/tail.jpg"}, "body": "body/skin.npz", "lines": ["body/used.json", "body/details.json"],
 "wires": {
  "FuelDoor": {"photo": "P2", "clicks": [[1547, 692], [1570, 668], [1594, 692], [1570, 716]], "closed": true, "edge": "gap", "shape": "ellipse"},
  "LampStrip": {"photo": "P1", "clicks": [[469, 364], [664, 386], [667, 394], [470, 376]], "closed": true, "also": {"P2": [[585, 428], [424, 444], [420, 452], [585, 436]]}},
  "SkidCrease": {"photo": "P2", "clicks": [[588, 612], [830, 600], [1063, 587]], "side": "across"}},
 "find": {"views": 4, "min_mm": 120}}
~~~

## Click

1. Enlarge one detail with a pixel grid and read the clicks there. Take the photo that shows the part largest and most from the front.
2. Two clicks for a straight line. One more wherever it turns, and one in the middle of a long bow. The way between them stays near the straight connection, so a stronger neighbour does not steal the line. bow (0.05 of the length) says how far it may leave it.
3. The dark side of an edge stays the same along the line. Never click a line that changes sides. Split it there.
4. Read many lines first, then run them together. Fifty lines take less than half a minute.

| Field | Meaning |
| --- | --- |
| edge | step, gap (dark joint), ridge (bright line), none (join the clicks as they are, for thin blades between busy edges) |
| closed, shape | A loop. ellipse for sensors, fuel doors and other round parts |
| side | paired is mirrored to the other half, one exists once, across runs over the middle |
| also | The same part clicked in another photo. **Required inside lamps and grilles**, because their parts lie behind the lens. The depth below the skin is solved from both. |
| inset_mm | Fixed depth below the skin when only one photo shows the part |
| corner_deg, calm | Smallest turn that counts as a corner (26), most control points of a run (5) |

## Let the photos propose

find lists long edges that no line explains and that at least views photos show at the same place of the car. They are candidates. Reflections, the second lip of a door gap and shadows are among them. Look at every one, then give the real ones a name and proper clicks in wires. Never copy the list into the car unseen.

## Read the result

- Open wire-*.jpg and look along every line. Numbers do not replace this.
- agrees lists the other photos and the distance there. Photos in which edges are packed closely are left out, because some edge is always near.
- ONE_PHOTO_ONLY has the depth of the present body. DEPTH_NOT_CORRECTED means that other photos pulled the line far off the body, usually onto a neighbour. EDGE_FAINT needs one more click or edge none.
- Give lines.json to `live` as details. A line that bends the sheet, such as a fold or a panel border, belongs into its lines and panels instead.
