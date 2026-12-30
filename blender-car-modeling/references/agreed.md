# Agreed for every car

These points were asked for by users again and again. They hold for every body without being asked. `live` checks what it can and lists the rest in missing. Never call a body finished, and never hand it over as finished, while missing holds anything. Read the list out in plain words instead.

| Point | How it is made | Checked by |
| --- | --- | --- |
| Shut lines are real gaps | gaps: the sheet is split by a node, both lips roll in, a flange goes down and a black seal closes the bottom. Never a texture, a dark line or a normal map | no shut line is cut, GAP_NOT_CUT |
| One gap, one width from end to end | both lips are measured from the drawn line, square to it | gap_widths, GAP_UNEVEN |
| Where material or colour changes there is a parting line too, also on small parts | joint_mm (3): rolled lips, flange and a dark bottom around lamps, glass, grille, trim and cladding | parts in the report, GAP_UNEVEN |
| No edge looks nibbled, nowhere | [finish](finish.md): points on their lines, both lips laid from one settled line, no pointed panels | LIP_NIBBLED, SHEET_NICKED, NEEDLE_CORNER, your own eyes at 1 mm per pixel |
| Metal has a thickness, above all where a parting line ends | lips roll in, flanges go down and are folded back at wheel arches and lower edges, the flange runs on around the corner | a close view from below and along the gap |
| The net is one a modeller would draw | [topology](topology.md): parts apart at every gap, the same squares on both sides where possible, rows end in flat places, lids set into the grid | `flow`: the cage before subdivision with all its gaps open, never a wire of the subdivided skin. net in the report, NET_FOLDED, GAP_POINTS_APART |
| Parts meet like on a real car: moving ones with a gap, fixed ones tight, cladding laid on, glass lower than its frame | [anatomy](structure.md): a role per panel, gaps without numbers | PARTS_GROWN_TOGETHER, SPLIT_IN_ONE_PRESSING, GAP_UNUSUAL, PART_MISSING, sections.jpg of `structure` |
| Doors, hood and tailgate really open, and there is an inner side behind them | [structure](structure.md) | CANNOT_OPEN, OPENS_TIGHT, open.jpg |
| Every character line has its own strength and a bevel | folds: radius_mm, turn_deg, step_mm, hold, fade_mm. A radius for each line in the modifier Fillets, as a fillet in a CAD program: laid on last, changed at any time, never faces in the mesh and never shading alone | LINE_IS_FLAT, LINE_WITHOUT_EDGE, creases of `critique`: degrees each line lacks |
| Bumpers are crisp and clean, front and rear | corners first with `joints`, one pressed face is one sheet, chamfers and shelves are bands of their own | `peek`: section and net, then a large picture beside the photo |
| Other material or colour, other mesh | look | parts in the report |
| Fuel door, tow cover, plates are cut too | inset, then gaps | still_only_drawn |
| Roof rails and other bars are parts | sweeps | still_only_drawn |
| The metal answers at once. Whoever waits minutes for each change tries too little | [desk](desk.md): one line moves, the sheets around it follow within a second or two, beside the photo | s in every answer of the desk |
| Lines first. Ugly metal is a sign that a line is wrong: its depth, its edge, or that it is a mirror image. The metal calms itself by moving that line in depth and says by how much, so that the drawing learns from it | [settle](settle.md): the metal names the line, the line is read again, the metal is laid again | suspect, zoom.json, faces_say |
| The car fills its outline in every photo | [outline](settle.md) | outline_px, stage outline of `critique` |
| A small part that crowds the edge of its panel does not bend the squares of that panel | it gets a net of its own and lies on the panel | parts in the report |
| Lines are straight or calm curves, connected, mirrored. None sways, none has a hook at its end | [stroke](strokes.md) with bends 0 or 1, gaps first, then what crosses them | LINE_SWAYS, loose_ends, END_STANDS_OUT, wander in `critique` |
| A moulding has one width from end to end, or changes it once and slowly | bands in [live](live.md) | gap between its two lines, measured along the whole length |
| No edge of the photos is missing | stroke, wire | the ledger: missing.jpg of `critique` |
| Proportions are true in all three directions | [registered designs](designs.md), length and width from the data sheet | two dimensions within 0.5 percent |
| Photos stay the ruler for sheets, parts and details too | `critique` after every change | verdict, stage |
| Big things first, and quickly | the stages of [the loop](loop.md), one place at a time on the [bench](bench.md) | stage in the report, bench in the brief of `live` |
| Usable elsewhere: doors open, wheels turn, clean names, unwrapped | [asset](asset.md) | report of `asset` |
| Big before small: the car against its background is right before any line inside it | outline in [draw](draw.md), side view first | outline_mm, 1 to 2 after |
| Form comes from how far the metal turns at each line, and it is looked at after every change of a line, long before a body is built | turn_deg for every crease in [draw](draw.md), one sheet over all gaps of one pressed side | `sketch`: sketch.jpg beside the photos, SHEETS_APART |
| Faces are filled by the tool, never by hand. A guide line is the most an agent may add, and it is kept apart from the lines of the car | [guides](topology.md#guide-lines) | guides in the report |
| Few squares, one size on the whole car, smaller only where a detail asks for it, and only there | even_mm 90, [house rules](topology.md) | polygons.cage and polygons.sizes_mm in the brief: front wing and rear wing alike |
| Rows run along the edges of their panel. Against them is the worst fault | [house rules](topology.md) | FLOW_ACROSS is a FAIL |
| Beside an edge or a crease: one width for the first row, no row that ends, no triangle. The width says how strong the crease is | [house rules](topology.md) | FRONT_ROW_UNEVEN, TRIANGLE_AT_EDGE |
| Pillars and window frames are square: rows cross them straight, none leans into the corner. Round corners stay round | [house rules](topology.md) | square_corners in the report, net.jpg |
| Density does not wander: rows one side needs do not crowd the other | [house rules](topology.md) | ROWS_CROWD |
| Judge the main lines on the smooth skin, not the wire of the subdivision | net.jpg | your own eyes |
| Parting lines run into each other or into an opening. None stops amid the metal | drawn on by itself up to 12 mm | SHUT_LINE_OPEN is a FAIL |
| A parting line parts: one side is laid again, the other keeps every square | net with anew in [live](live.md) | nets in the report |
| Parts that stand apart on the car stand apart in the model. A dark band in a photo is mostly a slot, not a face | [places that are drawn wrong](gather.md#places-that-are-drawn-wrong-without-a-picture-of-their-own): number plate, bumper under the tailgate, bonnet over the grille | PARTS_GROWN_TOGETHER, a close view from below |
| No wobbly face, ever | [finish](finish.md) irons, and draws the sheet again where light leaves its steady bend by more than 4 degrees or closes to a ring | SHEET_CRUMPLED: up, down and up by 2 degrees, a dent of 3, or 1.5 over half a hand is a FAIL, read off the very file that is handed over, bevels and all. SHEET_WAVY and SHEET_BLOTCHED over 1.5 degrees too. No parts but as a draft, no hand over |
| Every line is a straight one with a little bow in it. It bends more only where photos prove it, and it keeps that form on its way into the metal | sides, bows and radii of [loops](bench.md), taut in [live](live.md), straighten in [witness](witness.md) | LINE_WOBBLES, LINE_SWAYS |
| A small face between drawn edges is a flat or bent piece of sheet, never a cushion | plain in [sheets](sheets.md), the edges of one face in [loops](bench.md) | edges_off_one_sheet_mm, the bench |
| No sheet bends back where the real one does not | hollow in [witness](witness.md) compares the light on the way down, pull tells the sheet by surface.bowls | SHEET_BENDS_BACK |
| Roof and glass are one bowl, never with two humps | crown in [sheets](sheets.md) | SHEET_HOLLOW over 2 mm is a FAIL |
| Small corrections do not deal the polygons anew | net in [live](live.md) | nets in the report |
| Lines that go on into each other make no hook | [finish](finish.md) lays the stretch around the joint anew | JOINT_SWERVES |
| A crease goes on over a gap where it was, and turns as much | [witness](witness.md) reads round creases, pull moves them | CREASE_ELSEWHERE, TURN_BREAKS |
| Doors, fender and quarter are cut out of one pressed side. Light runs over the gap as if it were not there | [finish](finish.md) sews them up, irons, and cuts | GAP_FOLDS |
| A character line swells and dies | [strength](finish.md): degrees along each line, read from the photos | too_weak of `strength`, creases of `critique` |
| No sharp 90 degrees anywhere | radii from [making](making.md) | bevel radius of each line |
| Polygons and subdivision, never sculpting | the whole route | how_made |

Reach this list by rounds of [the loop](loop.md), not by one run.

Before showing a result, render the door, the rear, the nose and the roof large enough that a 4 mm gap is several pixels wide, and look at every line of the table. A view of the whole car hides all of it.
