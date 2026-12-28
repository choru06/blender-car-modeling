# Lines with few numbers, and the bench

The usual way to work on a live plan, largest first:

1. `loops`: every opening, lamp and crease is read from all photos at once and comes back as a designer draws it, sides and radii instead of points.
2. `bench`: the panels you are at, built alone and laid beside the photos. About a minute. Change the plan, bench again.
3. `live`: the whole body, only when the bench shows nothing wrong. Its brief names the next place under bench, worst first.
4. [`witness`, `pull` and `converge`](loop.md) on the whole body.

A whole body for every small change wastes ten minutes and hides what the change did.

## loops

~~~powershell
python -B $T loops loops.json L1
~~~

~~~json
{"plan": "live.json", "body": "body8", "cameras": "request.json", "images": "request.json",
 "model": {"P1": "shots8/model-P1.png", "P2": "shots8/model-P2.png"},
 "stay": ["Belt"], "as": {"CladR": "moved"}}
~~~

model: pictures of the body through the same cameras, from [shots](loop.md) with `"whole": true`. body is the body in these pictures. Five minutes for a car with ninety lines, no Blender.

A lamp drawn point by point has hooks: where a corner is round both lines are pulled into the arc, and every edge that ends there sways. A median distance never shows it, light on the finished metal does. So each chain (X_0, X_1, ... or lines of any name that end in each other) has few numbers: where its sides would cross without any rounding, one bow for each side, one radius for each corner. The light across the line in the photo is laid beside the light across the same line in the picture of the body. The shift between both is what the line is off.

- **Three forms compete**: as drawn, moved (the old form shifted, leaned and bowed) and few numbers. Each is fitted to one half of the photos and judged by the other half. held_out_mm in the report shows all three, usual miss and worst tenth.
- **Lines keep meeting.** All chains are read once more with the wish to cross their neighbours where they met them. A line that no longer meets goes back to where it was drawn, unless it gained more along its length than the corner misses. not_taken says which corner.
- **Nothing is bent for a neighbour it never met.** A few mm beside a corner two lines are wished together. The farther apart the weaker, and beyond 16 mm not at all, and no wish makes a corner rounder than photos see it. CORNER_APART names such places: a tip that ends 15 mm before a crease needs a corner of its own and a short side from there to the crease, `"f0 > f0b"`, named in the panels on both sides of it.
- **The edges of a small face lie on one sheet.** Photos say little about depth. Four edges that border a small face say it all: a sheet that bends one way passes through them. edges_off_one_sheet_mm shows before and after. What stays above 3 mm has a line in the wrong place or is two faces.
- **LINE_UNSURE** names lines that photos without a say see more than 3 mm beside their place. Look with `zoom` and draw them anew, near the real edge: nothing farther than 14 mm is found.
- stay holds lines where they are. as chooses the form yourself, for instance moved for a side that is no straight line with a bow.
- **The point of a wedge.** Where a chain turns back on itself, as at the end of a ledge, the rounding is smaller than a cell of the net. Both lines run calmly into the point there, and the bevel rounds it.

Open loops.jpg: yellow is the old line, green the new one.

## bench

~~~json
{"plan": "L1/live.json", "only": ["Block", "Band*", "Shelf"], "cameras": "request.json", "images": "request.json",
 "views": ["P3", "P7"], "before": "b1"}
~~~

only names the panels. One ring of neighbours is built with them (around, 0 to 3), so that they do not end in the open. Lines that lose the panel on their other side stay where they were drawn. Without views the three photos are taken that show the panels largest. bench.jpg lays photo, before and now above each other in the same cut.

When the region is right, build the whole car with `"net": ["the last body"]` in the plan. Parts whose lines did not change keep their polygons, so mending the front does not divide the tail anew. Name every corner in all panels that touch it: a new corner on one side only gives "passes 9 mm from its end point".

A bench body has open ends. It is never the car, and a check that needs the whole car says nothing here.

## What to look for

| On the bench | Look at |
| --- | --- |
| A small face looks like a cushion | Its edges in edges_off_one_sheet_mm. Then its topology: does the panel really end where the photo shows the face end? A groove that also holds the corner of the bumper is two panels |
| A spot beside a corner | The line has a hook there. `loops`, or draw the corner as one side running on and the other ending on it |
| A strip cut askew at its end | The two corners a side ties together do not lie opposite each other |
| A crease that has gone soft | turns_by_faces in the report of the body: [asked, given]. Between two small faces the edges say how far they turn, together with the light. If the photo shows more, an edge has the wrong depth |

[Sheets](sheets.md) tells how faces are made of lines.
