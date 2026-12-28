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
| Every character line has its own strength and a bevel | folds: radius_mm, turn_deg, step_mm, hold, fade_mm. Real faces are cut along the line after subdivision. Never shading alone | LINE_IS_FLAT, LINE_WITHOUT_EDGE, creases of `critique`: degrees each line lacks |
| Bumpers are crisp and clean, front and rear | corners first with `joints`, one pressed face is one sheet, chamfers and shelves are bands of their own | `peek`: section and net, then a large picture beside the photo |
| Other material or colour, other mesh | look | parts in the report |
| Fuel door, tow cover, plates are cut too | inset, then gaps | still_only_drawn |
| Roof rails and other bars are parts | sweeps | still_only_drawn |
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
| Even net | even_mm, strips | views and PANEL_CORNER |
| No wobbly face, ever | [finish](finish.md) irons, and draws the sheet again where light leaves its steady bend by more than 4 degrees or closes to a ring | SHEET_CRUMPLED, SHEET_WAVY and SHEET_BLOTCHED over 1.5 degrees are a FAIL: no parts but as a draft, no hand over |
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
