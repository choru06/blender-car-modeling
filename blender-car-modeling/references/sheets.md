# Sheets

The skin of a car is a few large, calm sheets that cross in the drawn edges. `live` makes them by itself:

1. Panels with no crease between them are one sheet, across door gaps too. Sheets that meet in a fold stay apart.
2. Each sheet is one stiff function with few numbers. Around the corners of the car it gets more of them, along the flank few.
3. All sheets and all lines are solved together. A line stays where the photos show it (photo_mm) and gives way in depth (depth_mm), as a whole and calmly.
4. The sheets hold on to the entire line, not only to the points of the net.
5. With paint, the light in the photos bends the sheets as well. It speaks of what is smaller than a sheet: a hollow, a crown between two lines. How light the sky is at one end of the car and at the other nobody knows, so every sheet may drift slowly in every picture. Where a sheet as a whole lies is said by its lines and by the outlines, never by the light.
6. Where two sheets meet in a line with turn_deg they take that turn as a whole.
7. A sheet too stiff for its lines gets more numbers. If that does not help it gets them taken away again, because then the lines contradict each other and more numbers would only make waves.
8. The net is set down on the result: points between lines on their sheet, points of an edge where two sheets cross.

9. A small face between drawn edges, up to 220 mm wide and fading out until 320, bends one way only, like paper (`plain`). A cushion bends both ways, and no press makes one between two edges. Its edges are not nailed down: they stay where the photos show them and give way in depth until the faces on both sides are calm.
10. Two small faces turn at their common edge by what all their edges say together with turn_deg. Beside a large sheet the small face stays as it is and the large one bends. turns_by_faces in the report shows what was asked and what came out.
11. A finished line keeps the form it was drawn with. What the metal moves it by is one calm move, no wave shorter than 320 mm.

Usually nothing has to be set. When something is wrong:

~~~json
"surface": {"sheets": {
   "Flank": ["Wing2", "DoorF2", "DoorR2", "Quarter3"],
   "Rear corner": {"panels": ["Side3", "Tail1"], "over": "belt", "step_mm": [450, 350], "light": 0.15}},
  "photo_mm": 0.4, "camera_mm": 1.5, "depth_mm": 7, "step_mm": [700, 350], "stiff": 0.05, "light": 0.5},
"even_mm": 60, "level": 2
~~~

| Field | Meaning |
| --- | --- |
| cuts | Lines that are cut into finished metal and never shape it: door shuts, glass in its seal, the fuel door. ["DoorF", "GlassF_*"]. What photos know of their depth goes to the sheet through `sure`. Named in `fixed` as well, a cut is still no anchor: the finished sheet is not pulled to it, or both doors dip into their gap |
| rim | rim.json of [settle](settle.md): where the photos show the metal against the background. The sheets come out, or go back, to it. [pull](witness.md) writes a newer one. Its readings that several photos share are marked agreed: they are followed even where they lie far from what lines and light alone would give With look, the way of sight there, the sheet touches it where it happens to: a nose more bowed than the draft touches it nearer to the middle |
| crown | Panels that are one bowl and never hollow. By itself all with the role roof, windscreen, rear or side glass in anatomy. [] turns it off, for a roof with pressed ribs name the smooth part |
| bowls | More panels, or patterns of them, that never hollow, on top of crown. pull adds each panel of which photos show that it bends one way only, see SHEET_BENDS_BACK in [witness](witness.md) |
| certain | certain.json of `adjust`: how well each line point is known, every way on its own. Used while lines are still being settled |
| sheets | Name the panels that are one surface, when `live` put them together wrongly. The names are free |
| over | What a sheet is a height over: side, top, flat, or belt, a ring around the car for sheets that turn a corner |
| mirror | Curves along which the paint mirrors a known height, found by `mirror`, see below |
| step_mm | Distance of its numbers, along and up. Smaller only for small, strongly curved parts |
| light | How much photos may bend it, 0 to 1. Low for small sheets: they mirror their neighbours |
| photo_mm | How firmly lines stay in the photos |
| camera_mm | How far the cameras may disagree about depth |
| depth_mm | How far a line may move in depth |
| sure | {line pattern: mm}. Lines solved from three or more photos, door gaps above all: here the sheet comes to the line, not the line to the sheet. 1.5 to 3 |
| plain | false for a plan or for one sheet whose small face is meant to be a bowl, such as a badge or a cup |
| stiff, steady | Calm of all sheets, and how evenly the section changes along the car |
| finer | Rounds of step 6, 0 to switch off |
| read_deg | How exactly a small face takes a turn, in degrees, 4 unless told. 1 where turn_deg was read by eye for lines whose depth is poorly known, see [draw](draw.md) |
| joints | {line: degrees}: how far two sheets may turn against each other at an edge that is no crease. 0.25 without it, and then a pane held to the plane of its pillar pushes the line between them aside. `draw` writes it |
| evidence | false: sheets do not work out their own stiffness from their lines. For lines clicked by hand, which err all along at once |
| take_turns | true: every crease keeps the turn the sheets could give it, and the finish does not ask for the rest |

"surface": false or forms go back to the older solver.

## Read the report

- lines_against_sheets: across_mm is how far a line had to leave its place in the photos. Above 5 mm, look with `zoom`. Usual causes: one sheet holds two surfaces, a crease is not in folds, a line has the wrong depth in one stretch.
- sheets: numbers, miss_mm (distance to its lines) and lines_moved_mm (mostly depth).
- A bump in a corner where three sheets meet: one of the lines there ends at the wrong place, or a crease runs on although the photo shows it fading out. Take it out of folds or give fade_mm.
- A wave along the flank with more than about 80 numbers: something drawn on it is a reflection.
- One pressed face, one sheet. Bumper bands around a fog lamp, the strip beside the grille guard and the frame above it are often one gentle face with an opening in it: name them together, with step_mm around 600.
- A wing with a wheel arch bulges over a short way and the door beside it does not. Give the wing its own sheet with step_mm around [260, 210], light 0.1. Across the gap both still turn the same way.
- Two surfaces that only look alike are two sheets: a ledge under a lamp and the wing in front of it, a chamfer and the block it runs around.
- Level lines alone pull a sheet to the wrong depth. Solve their corners first with [joints](strokes.md).
- Judge with held out photos. A setting that lowers their error is right, one that only looks calmer may have ironed out the design.

## The paint is a mirror: `mirror`

Lines say where a face ends, not how it bends in between. A bumper face drawn between four good lines came out bent on 570 mm where the car has 3,800. What it mirrors tells: the horizon in the paint shows where the metal faces level, and it runs along the whole car.

~~~json
{"body": "body7", "cameras": "cameras.json", "images": "request.json", "faces": {"front door": ["DoorF*"], "bumper": ["Block"]}, "views": ["P3", "P5"], "most": 8}
~~~

`mirror mirror.json seen` lays every face flat out of every photo, pulls its light apart and follows the edges in what it mirrors. Look at mirrors.jpg: the numbered curves have to run along a reflection, not along a crease or the image of the next car. may_be says whether a curve looks like the horizon, a tree top or the foot of something. Write the good ones to the plan:

~~~json
"surface": {"mirror": {"bumper horizon": {"photo": "P3", "panels": ["Block"], "px": [[812, 604], [840, 603], [871, 603]], "up_deg": 0, "sure_deg": 0.5},
                       "foot of the hedge": {"photo": "P5", "panels": ["DoorF*"], "px": [[410, 520], [470, 522], [533, 525]], "up_deg": null}}}
~~~

up_deg is the height over the horizon, 0 for the foot of far trees or the end of a flat road. null: nobody knows how high it is, only that it runs level. Then the height is worked out along with the metal. "side": "over" or "under" where only a bound is known. mirrors in report.json says how far each curve was from true before and after, in degrees. Compare the waves of both bodies: a mirror that makes a face worse was read wrongly.

`plain`, for surface as a whole or for one of its sheets, may also be a number: how loudly a small face insists on bending one way only. 1 is usual.
