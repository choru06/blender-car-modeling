# The last hand on the metal

`live` ends every run by finishing the body itself. No Blender modifier takes part, so no edge gets torn by a bevel and no gap runs in teeth. The order:

1. **Lines without kinks.** Solving sheets and lines together leaves nicks under a millimetre in the lines, and light breaks on them by 5 or 10 degrees. They are taken out, nothing moves by more than 0.8 mm, corners stay. What cannot be calmed that way is LINE_KINKED. **Two lines that go on into each other go on as one.** Each was read for itself and pulled to the common point, so near it both swerve, and that hook is what looks nibbled at a lamp corner or a door frame. The stretch around the joint is laid anew between the ways the two lines take a bit farther off, by 4 mm at most, by 9 where the point itself lies plainly wrong. What still swerves is JOINT_SWERVES.
2. **Points where they belong.** The cage is subdivided twice. Points of a drawn line lie on it to the hundredth, steps along a line are even. Where squares lie over each other or are pinched, mostly at a corner of a window or lamp that points into the sheet, they are laid anew within the sheet, all at once, so that none is turned over.
3. **An edge lies on its sheet.** A panel is pressed as one calm sheet and cut afterwards. A line that was read a millimetre or two too deep makes the metal curl up along it, and the curl goes on as a dent. So the metal from 12 to 48 mm off a gap says how deep the edge lies. More than 4 mm is a shape and stays, and so do narrow strips. trimmed_mm in the report.
4. **Ironing.** The sheet between two edges takes the form whose bend changes least. A sheet, a cylinder and a ball stay as they are, ripples go. Points move along their own way out only. A line is known to a pixel across and hardly at all in depth, so where its depth pulls a dent into the sheet the line gives way, in depth only and as one calm curve. A crease may bend, an edge at a gap may not kink. A narrow strip between two edges lies flat instead of curling like a gutter.
5. **Character lines turn as far as asked** (turn_deg): both sheets lean towards the line within some cm, further out they stay where the photos have them.
6. **No wobbly face goes out.** Light must not leave its steady bend by more than 4 degrees within 30 mm. Where it does, the sheet is drawn once more from where it lies, and what still wobbles then may leave the depth of its lines a little further, but never by more than 6 mm at a line and 16 mm in a sheet. Each place keeps the better of the two. **Nor does a blotch.** Where the way the metal faces has a top or a bottom of its own amid a sheet, every light closes to a ring there, and the eye sees a dent though no ripple can be measured. A crown, a hollow or a saddle never has one. From half a degree on, the sheet there is drawn again: closer to the form it came with, with an edge that may give way, or freer of that form, whichever comes out calmer. calmed and rings in the report count the wobbly and the blotched points before each round. What is left is SHEET_WAVY or SHEET_BLOTCHED. Over 4 degrees of wobble or 1.5 of blotch the status is FAIL: `parts` takes the body only as a draft and `asset` not at all.
   Nicks are looked for once the gaps are open: any edge of the net that turns where no crease runs, or far more than the crease beside it. Each place is laid anew with as few rows as will do, and kept only if it came out better. The narrow rows that carry the roll of a clean crease are not touched.
7. **Rolls.** Two rows of squares slide close to each character line and lie on its arc.
8. **Gaps.** Both lips measure from the one settled line at half the gap, so the width cannot vary. Panel corners are rounded, lips roll in four steps, a flange goes down, a black seal closes the bottom, a free edge is folded back.

The whole car takes about three minutes, most of it for the further looks at wobbly places.

| Key of live.json | What it does |
| --- | --- |
| finish | true. false gives the cage with live modifiers instead, for a first look only |
| finish_level | 3, squares per side of a cage square doubled so many times. 2 for quick rounds |
| flush | panel patterns that lie in one form with the glass, like black window frames: ["Win*"] |
| folds turn_deg | how hard a line breaks the light, + for a ridge, - for a hollow, one number or a list from its start to its end |

Live.blend holds the finished Body and, hidden, the Cage with its modifiers.

## Strong here, soft there: `strength`

A character line is alive because it changes: sharp over the rear wheel, gone in the door. `strength` reads that off the photos. It cuts every line into pieces of 110 mm, renders the finished body from the camera of each photo, compares how hard the light breaks there with how hard it breaks in the photo, and writes the degrees each piece needs.

~~~json
{"body": "body7", "plan": "live7.json", "cameras": "traced/request.json", "images": "traced/request.json"}
~~~

`strength strength.json round1` writes live.json, the same plan with a list of turn_deg per line. Run `live` on it, then `strength` once more. One round is mostly enough: a door crease that turned 7 to 13 degrees came out at 18 to 19, as in the photos.

- too_weak lists the lines that lack most.
- A bevel is two lines side by side, a ledge three. Each of them is judged on the metal that is its own, up to the next line and no further (reach_mm in turns.json). Looked at more widely, one line gets the light of the other: a tailgate fold that lacked 20 degrees seemed to lack 45, and the bend above it 50 when it lacked none. Name such lines in lines too. They decide whether a bumper looks pressed or kneaded.
- judge_by_eye lists lines closer than 18 mm to another one. No metal of their own lies between them whose light one could read, so compare a large picture yourself and set turn_deg by hand.
- turn_deg 0 at the end of a list lets a line melt into the sheet. Every line that fades in the photo needs it.

## When a place is still bad

| Report | It means | Do |
| --- | --- | --- |
| NEEDLE_CORNER | two edges of a panel meet under 17 degrees. No net fills that | end the narrow panel square: a short edge across it, on the line it runs into. A ledge that runs out goes on as a band of the same width to the next border while its folds fade |
| SHEET_WAVY | the lines around do not agree, or a panel is pointed or has a corner in the middle of a sheet | cure needles first. Then faces_say names the line whose depth was pushed the most: read it again |
| SHEET_BLOTCHED | a broad soft dent or lump amid a sheet | a line beside it stands too deep or too high, or turns harder than the sheet there allows. Lower its turn_deg or read its depth again. A lump the real car has gets a line of its own |
| SHEET_HOLLOW | a roof or a pane sinks below a straight edge laid on it. These are pressed or bent to one bowl. The wave is half a metre long, so no check that looks at 30 mm sees it, but every reflection of the sky does | the sheets keep roof and glass from hollowing by themselves (crown in [sheets](sheets.md)). What is left comes from a line at the rim, or from the middle line C_Roof: drawn too low, it holds the roof down while the outlines pull it up beside it. FAIL over 2 mm |
| SHEET_NICKED | the net folds over itself or kinks at one spot beside a crease or in a corner, and light catches there like on a nibbled edge | the tool has laid the place anew a few rows wide, then melted the creases into each other there as a press does where three rolls meet, and could not cure it. Two lines come closer together than the metal between them can follow: move one, end one earlier, or cut the corner square across. FAIL when it is wider than 12 mm and stands out by more than 1 mm |
| JOINT_SWERVES | two lines that go on into each other make a hook at the point they share | the point lies wrong or one line was read past its end. Move the point, or draw both in one go |
| TURN_BREAKS | one crease drawn as two lines, on both sides of a door gap for example, is asked for unlike angles where they meet | one of the two was measured beside its crease. See crease_mm of `witness`, put the line right, then give both ends one angle |
| faces_say | how far each line was moved by the metal | over 4 mm the drawing is wrong, not the metal |
| LINE_KINKED | the line breaks at one place | a piece of another line was put in, or a corner lacks its radius. Read the place in two photos |
| LIP_NIBBLED | a lip runs in teeth | another line crosses or ends too close to the gap, or a cage point is not on its line |
| GAP_UNEVEN | the gap changes width. Where most of a line is a parting line, all of it is | two lines were drawn where there is one, or a part lies on the panel and has no gap at all |

Side windows, their frames and the roof edge above them stand in one calm form on nearly every car. The edit `{"op": "form", "lines": ["GlassF_*", "GlassR_*", "RoofEdge"], "trust": ["Belt", "CPillar"]}` puts lines on that form: it bends evenly up and along the car, keeps the trusted lines, and moves the others across the car only. most_mm (40) is the limit. A rear window or a windscreen is one calm pane too: name its four sides, and give seen_along, the way [x, y, z] in which the photo that shows it best looks. Points move along that way, so they stay where the photo has them. One upper corner of a rear window that lay 16 mm too far in front made the tailgate below it wobble, half a metre away. **A tailgate or a bumper face** is known from behind only, so none of its lines has a depth of its own, and lines that disagree by 5 mm make dark blotches on it. Put them all on one form: `{"op": "form", "lines": ["GateFold", "Ledge_*", "GateLow_*"], "trust": ["GateBand"], "seen_along": [1, 0, 0], "points_mm": [[1950, 535, 1000], [1952, 535, 760]], "bends": 4}`. points_mm are places read off the outline in a photo from the side, bends 4 lets the face turn away faster towards its ends.

Look at the result with a close view of 1 mm per pixel at every end of a line, every panel corner and every place where three gaps meet. That is where bad work shows first.
