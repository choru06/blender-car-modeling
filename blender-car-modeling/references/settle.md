# Lines, cameras and metal settle together

Lines read inside the car leave their depth open. A camera that saw only one face of the car leaves its distance open. Metal shows both, and so does the outline of the car against its background: there the line of sight just touches the skin. Three tools bring them together, a fourth runs them in turn.

~~~powershell
python -B $T outline outline.json rim1      # the car cut out of every photo. Look at every picture
python -B $T settle settle.json set1        # suspect, adjust, again
python -B $T zoom set1/zoom.json cuts       # what the metal still does not believe, large
python -B $T live set1/live.json body8
~~~

## outline

~~~json
{"images": "traced/request.json", "cameras": "traced/request.json", "body": "body7",
 "skip": {"P1": [[776, 525, 1012, 640]]},
 "clicks": {"P1": [[[1640, 581], [1652, 592], [1665, 604], [1680, 607]]]},
 "whose": {"Screen": "PillarA"}}
~~~

body is any rough body (a folder of `live`, or metal1 of `settle`). In each picture green is the outline that counts, grey is left out, red is the body as it stands. Then, once:

- skip: boxes around what the body does not have. Mirrors, roof rails, aerials, wiper, door handles seen from behind. Also glass that stands alone against the background: from the side a windscreen bulges past its pillar, but nobody sees it there, and in press pictures it was cut away.
- clicks: where green runs into a shadow, a dark lamp or a reflection, 5 to 20 points along the right edge. They replace that stretch.
- whose: the far pillar stands out in the photo, but on the model the screen in front of it does, because the pillar is still flat. The metal wanted there belongs to the pillar.

The lower edge, wheels and wheel openings are ignored by themselves.

Read the pictures before anything else. Red outside green all around the far end of the car, while the near end fits: the **camera** is wrong, usually too far away with too long a lens. Red outside green at the same panel in many photos: the **shape** is wrong. Red inside green in the middle of a lamp or a bumper corner: a **bulge** is missing.

## settle

~~~json
{"adjust": "adjust.json", "outline": "rim1", "rounds": 3}
~~~

~~~json
{"lines": "drawn/lines.json", "cameras": "traced/request.json", "images": "traced/request.json", "plan": "live.json", "body": "body7",
 "folds": ["Haunch*", "Shoulder"], "gaps": ["Door*"], "clicks": "clicks.json", "stay": [], "hold_out": ["P7"]}
~~~

One round takes about two minutes. It lays calm metal through all lines (`suspect`), holds it against the outlines, and hands what it finds to `adjust`, which moves all lines and cameras at once against all photos. now in the report gives lines_mm (how far lines lie from the edges of the photos) and outline_px (how far the metal stands off the outline). Under 1 mm and under 3 px is good. More rounds do not repair a line that was drawn on the wrong edge.

live.json of the result holds the new lines, cameras and corners, and surface.rim, so the finished sheets bulge out to the outline too.

`suspect live.json metal1` and `adjust adjust.json round1` also run alone. metal in adjust.json names a folder of `suspect`.

## clicks: a line read again

~~~json
{"P2": {"RoofSide": [[715, 141], [740, 142.5], [760, 143.5]], "right:ScreenSide": [[565, 392], [607, 356]], "Belt@end": [[901, 248]]}}
~~~

Points anywhere along the visible line, read from a large `zoom`. Only the stretch between the first and the last click is redrawn, the rest of the line keeps its hold. line@start and line@end hold the very end both ways.

- **The far side of the car is another photo, for nothing.** The same line on the other half is seen at a very different angle. Three-quarter views from the front show both edges of the screen, both lamps, both bonnet edges. left: and right: (as the driver sits) name the side. Nothing fixes a depth better. A line that fits on the near side and lies beside its edge on the far side has the wrong depth.
- Level lines (spoiler, bumper steps, cowl) say nothing about depth from eye height. Their corners do, a view from the side does, the outline does.

## Is it a line at all

Before you click a line that makes the metal bend strangely, ask what it is.

- **A mirror image is not an edge.** On glass, gloss black and paint the border between light and dark is often the image of a spoiler, a wall or the horizon. It lies elsewhere in every photo, and lines through it have an absurd depth: a rear window that is bowed by 200 mm, a crease that no light shows. The true joint lies deeper in the shade: `zoom` with "dark": true pulls dark places apart.
- **The border of a black band on glass is print**, not metal.
- **One edge, one line.** Two lines closer than 5 mm for a long stretch close the squares between them. Give the strip its true width or take one line out.

## When photos do not agree

- Lens and distance in the file of a photo (EXIF) give the least f_px it can have: focal length / sensor width * photo width. Cropping makes it longer, never shorter.
- PHOTO_OFF_OUTLINE: look at that outline picture. Most often the outline runs around something that is not body.
- A length or width from the data sheet settles what photos leave open. Two photos that contradict it are two wrong cameras.
