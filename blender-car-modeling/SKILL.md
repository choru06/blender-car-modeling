---
name: blender-car-modeling
description: Reconstruct vehicles from photos, patent sheets or orthographic drawings in Blender. Use for editable car exteriors, interior proportions, camera matching, 3D panel boundaries, angular and rounded edges, subdivision and late cuts, finished parts and export. Survey the whole vehicle, disclose estimates and keep the body bound to editable lines. 자동차 모델링, 하드서피스, 키프리스 디자인 도면, 정투상도, 실내, 3D 선따기, 파팅라인, 모서리, 섭디 역산.
---

# Cars from photos

Version 2.30. Tested with Blender 5.3.1. Entry point: `python -B <skill>/scripts/car.py <tool>`. Run `doctor` once. All commands are in the [command guide](references/tools.md).

The goal is a car that other people can use for film, games and product pictures: right proportions, crisp lines, calm sheets, real gaps, parts of their own, an interior behind the glass. Not a draft that looks like one.

## Three rules

1. **Big before small.** Outline and proportions, then the large sheets, then lines and openings, then parts, then small details. Do not polish a badge while the roof is 20 mm too low. `critique` names the stage you are in. Work only there.
2. **The matched photos never leave.** Solved cameras are not only for tracing. After every change, of lines, sheets, parts or materials, look at the car from every photo again with `critique`, read what is most wrong, repair it, look again. If verdict says undo, take the change back. See [the loop](references/loop.md).
3. **You are the harshest judge.** finished is false until every stage holds. Say what is wrong before the user does. Never call a draft finished, never leave out what you know is missing, never pass off work by hand as automatic.

## The path

| Stage | Do | Aim |
| --- | --- | --- |
| 0 Look | `start`, `gather`, `frames`: many photos from many sides, dimensions, which trim. Read the car: volumes, one main gesture, what each line does, [design](references/design.md) | 10 minutes |
| 1 Cameras | [`aim`](references/aim.md) finds viewpoint and lens of every photo from a few named places. Look at aim-*.jpg before you go on. Then [`trace`](references/trace.md) solves all cameras and first lines together from rough clicks. Wheels and wheelbase give the scale. Everything later hangs on it, so repair a camera that is more than 3 px off before anything else | exact lens and viewpoint |
| 2 Draft | Main lines only: roof, belt, sill, arches, lamps, glass, bumper edges, one or two creases. Panels, [`live`](references/live.md), look at it from all photos | whole car within 15 minutes after the cameras, honest and rough |
| 3 Big masses | [`outline`](references/settle.md), look at every picture, then [`settle`](references/settle.md): lines, cameras and metal correct each other. Read again what it doubts, also on the far side of the car. Then `critique`, stage outline, then sheets | under 1 mm at the lines, under 3 px at the outline |
| 4 Lines | Draw every edge: faceted places corner by corner with [`joints`](references/strokes.md), long ones with `stroke` from ruled enlargements, small ones with [`wire`](references/wire.md). Then the ledger: missing.jpg shows every edge in the photos that nobody drew | nothing unexplained left |
| 5 Parts | [`parts`](references/parts.md): lamps with depth, wheels, mirrors, grille, handles, wiper, aerial, plates, interior. `critique` with car | parts hold |
| 6 Hand over | [`structure`](references/structure.md): does it open, are the insides there. [`asset`](references/asset.md): doors, bonnet and gate open on their hinges, wheels turn, unwrapped, several densities, glb, fbx, usd | checked files |

Keep going from stage to stage without asking. A friendly answer is a yes. Ask only when a photo or a size is missing that you cannot find yourself. Show pictures early: photo and model side by side from the same viewpoint, with a plain list of what is still wrong.

**After every finished body, before parts and small details: is the structure true?** [`witness`](references/witness.md) asks all photos about every line: is a joint there at all, how wide, how far beside it does the drawn line lie. It also holds the outline of the body against the outline in every photo, which catches what no line shows: a hood without its shoulder, a spoiler that is too short. `pull` then moves all lines and cameras to where the photos saw them, hands the outline to the sheets, and proves it on photos that had no say. On a body that looked finished joints were 3 mm off in the middle and 13 at the worst places, outlines up to 12. Say to the user what is confirmed, what was wrong, and what no photo shows.

**Do not do by hand what [`converge`](references/loop.md) does by itself.** It builds, draws the body from every photo, measures lines, outlines, creases, faces and doors, mends, builds again, and keeps a round only if the whole car got better. Start it on the first body that opens, then spend your own eyes on its pictures: what stays wrong from round to round is a line that is missing or drawn on the wrong edge, and only you can see that. Between rounds the polygons stay the same and go along with the lines (net in [live](references/live.md)). Look at the car with its parts on, too: `shots` with car.

## How things are made

- **Lines are rules.** A line on a car is straight, one calm bow, or two of them with a rounded corner between. Type a few points per photo, the tool finds the rule. Shaky input never reaches the model. A line starts and ends on another line, or fades where a photo shows it.
- **Every border is a line.** Another material, another colour, every slight edge, every shut line.
- **Corners first.** Lamps, grille, bumper facets: read the corner points in every photo and solve them with the edges between them ([`joints`](references/strokes.md)). A level edge seen from eye height says nothing about its own depth, its two corners do. What is one pressed face is said to be one face.
- **Every character line has its own strength.** A line in the right place that turns too little makes a car look bland. It also swells and dies along its way: [`strength`](references/finish.md) reads that off the photos piece by piece and writes it into the plan. A power line on a bonnet is mostly a pressed step (step_mm), not a turn.
- **A line stays where the photos show it.** When the model puts it elsewhere, the depth is wrong or a sheet holds two surfaces. Look with `zoom`: red is what you drew, green what was built.
- **A line no photo has read is the worst line.** It lies where you drew it, through every round, and no median tells. `pull` and `converge` name them in never_read: click those first, large, in four photos.
- **A crease runs on over a door gap, straight or in one calm bow, and turns as much behind it as before it.** CREASE_ELSEWHERE, TURN_BREAKS and LINE_LOST name lines that every median missed: a haunch that sagged 20 mm, a lamp whose front end stood 17 mm wrong.
- **Trim runs level and even.** The strip under a windscreen, a belt moulding, a roof seam keep their height or follow one long bow to a millimetre. If yours dips by 5 mm in the middle, it was never measured there.
- **Ugly metal means a wrong line.** The sheets are both the finished surface and the inspector of the lines. A wave, a belly or a hump names a line with the wrong depth, or one that is no edge at all: the image of a spoiler in the rear window, the shadow of a step. Read it again large, in the shade with "dark": true, on both sides of the car. See [settle](references/settle.md).
- **No wobbly face, no nibbled edge.** `live` irons the body, lays both lips of each gap from one line and refuses to pass a face whose light wobbles by more than 4 degrees or closes to a ring. SHEET_WAVY, SHEET_BLOTCHED, SHEET_NICKED, SHEET_HOLLOW (a roof or pane with a dip half a metre long), JOINT_SWERVES, NEEDLE_CORNER, LIP_NIBBLED and GAP_UNEVEN name the place and the cause. Cure them before anything else, see [finish](references/finish.md).
- **Sheets are few and large.** One sheet runs from the front wing over both doors to the tail. Edges are where two sheets cross. Never chase a dent by moving points. Ask which line has the wrong depth or which sheets were put together. See [sheets](references/sheets.md).
- **Real geometry.** Shut lines are cut gaps with rolled lips and a flange, character lines are bevelled faces of their own radius. Never a texture, a normal map or a dark stripe.
- **A car is parts, not a skin with lines.** Fixed frame, hung panels, bolted fenders and bumpers, set in lamps, laid on cladding, glued glass. Give every panel its role with anatomy: then each joint gets the width, step, edge and depth it has on a real car, and what cannot be is told. `structure` cuts through every joint, opens doors, hood and tailgate and looks for what they hit. Read [structure](references/structure.md) before you write gaps.
- **Another material is another mesh.** Glass, lamps, plastic and paint share a drawn line, not a point.
- **Polygons and subdivision, never sculpting.** Even squares that run along the car.
- **Both halves come from one curve.** Only what is truly one-sided is not mirrored.
- **Nothing is folded to 90 degrees or to a knife edge.** Sheet metal has radii, see [making](references/making.md).
- How the squares have to lie, what the tool does for it and which panels a net can live with: [topology](references/topology.md). Read it before you write panels.
- What users asked for again and again is in [agreed](references/agreed.md). Read it before you start. It holds without being asked.

## Time

- First picture of the whole car early. If the draft is not there 15 minutes after the cameras, you are polishing: stop and build.
- Settle one question per run. Change several unrelated things together, but never two that could explain the same result.
- Look at the net with [`flow`](references/topology.md), before subdivision and with every parting line open. Do it after each `live` run, before any render.
- A place looks dirty or bland: look at it with [`peek`](references/loop.md) before you change anything. A section shows a belly or a wrong depth, the net shows crowded or folded squares.
- After two rounds without gain on one spot, look for another cause: the line, the depth, the grouping of sheets, the camera. Do not turn the same knob a third time.
- Read numbers first, then the one picture that shows the worst place. Do not open every image after every run.
- Light from photos (paint) makes sheets truer and costs a minute. Leave it out for drafts.

## Honesty

- Held out photos take no part in fitting. Their error is the only proof that a shape is truer and not only different.
- Never loosen a limit, remove a held photo or rename a stage to get a pass. PASS speaks only for the checks it names.
- Tell the user what was read from photos, what was estimated, what you laid out by hand (panels, clicks) and what was computed.
- Never fabricate an approval, a source or a measurement. Material from the web only as its owner allows. Leave brand marks blank unless the user supplies them.

## Other routes

Look for [registered designs](references/designs.md) before the first line: six square views of the real body and of its parts. They fix proportions, lines and the lean of every panel. Read bumpers, lamps and grilles from their own sheets with `partline`; name those lines in surface.fixed so that nothing pushes them away.

True elevations or design sheets: [ortho](references/ortho.md) and [drawings](references/drawings.md). Interiors to scale: [cabin](references/cabin.md). A frozen, approved master that is cut late: [frozen route](references/frozen.md). Self-running repair of waves: [polish](references/polish.md). Camera trouble: [photos](references/photos.md), [corner review](references/corner-review.md).

Use a saved working copy. Never reset or apply modifiers in a file that belongs to the user. Background runs cannot see unsaved changes.
