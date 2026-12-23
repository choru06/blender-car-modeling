# Agreed for every car

These points were asked for by users again and again. They hold for every body without being asked. `live` checks what it can and lists the rest in missing. Never call a body finished, and never hand it over as finished, while missing holds anything. Read the list out in plain words instead.

| Point | How it is made | Checked by |
| --- | --- | --- |
| Shut lines are real gaps | gaps: the sheet is split by a node, both lips roll in, a flange goes down and a black seal closes the bottom. Never a texture, a dark line or a normal map | no shut line is cut, GAP_NOT_CUT |
| Every character line has its own strength and a bevel | folds: radius_mm, hold, fade_mm. Real faces are cut along the line after subdivision. Never shading alone | LINE_IS_FLAT, LINE_WITHOUT_EDGE |
| Other material or colour, other mesh | look | parts in the report |
| Fuel door, tow cover, plates are cut too | inset, then gaps | still_only_drawn |
| Roof rails and other bars are parts | sweeps | still_only_drawn |
| Lines are straight or calm curves, connected, mirrored | trace, stroke, wire, edits | loose_ends, END_STANDS_OUT, wander in `critique` |
| No edge of the photos is missing | stroke, wire | the ledger: missing.jpg of `critique` |
| Photos stay the ruler for sheets, parts and details too | `critique` after every change | verdict, stage |
| Big things first | the stages of [the loop](loop.md) | stage in the report |
| Usable elsewhere: doors open, wheels turn, clean names, unwrapped | [asset](asset.md) | report of `asset` |
| Even net, rows run through | even_mm, free rows, strips | views and PANEL_CORNER |
| No waves, nothing nibbled | paint with held out photos, gloss | proof, your own eyes on a large render |
| No sharp 90 degrees anywhere | radii from [making](making.md) | bevel radius of each line |
| Polygons and subdivision, never sculpting | the whole route | how_made |

Reach this list by rounds of [the loop](loop.md), not by one run.

Before showing a result, render the door, the rear, the nose and the roof large enough that a 4 mm gap is several pixels wide, and look at every line of the table. A view of the whole car hides all of it.
