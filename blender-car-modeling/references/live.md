# Live: a CAD for agents

For an agent-authored Blender script use the [direct tools](artist.md). A live job can add a `design` path to check line roles and measured ratios against a [design reading](design.md). Use [project_gaps](infer.md) when the original skin is known and only the 2D path of a gap is reliable.

Use `live spec.json q1 --cage-only --compact` while choosing panels. This performs the control solve and local topology tests without Blender. Reuse `--previous q1` only on the preview path. It checks inputs, code, dependency versions and artifacts. Paint jobs always recompute. Do a full live run to see evaluated geometry and measured lips. A cached prediction cannot replace that run.

`live` makes the body from the drawing and keeps it bound to the lines. You, the agent, change lines with commands and read back numbers and one picture. Nobody drags handles, nobody moves a polygon, and nothing has to be approved before a surface exists. The user only looks at results and says what is wrong in their own words.

~~~powershell
python -B $T live live.json body
~~~

~~~json
{"lines": "traced/lines.json", "details": ["more/lines.json"], "cameras": "traced/request.json",
 "edits": [
  {"op": "connect", "line": "FenderCrest@end", "to": "Shoulder@start"},
  {"op": "through", "line": "Shoulder", "point_mm": [200, 842, 905], "reach_mm": 400, "why": "photo P2 is 6 px higher here"}],
 "fades": {"RearFrit@end": "hidden behind the wiper in every photo"},
 "layout": "hatch", "names": {"Belt": ["BeltFront", "BeltLow"]}, "drop": ["Nose*"],
 "nodes": {"b": "Belt*DoorGap"}, "panels": {"DoorUpper": ["Belt: a > b", "DoorGap: b > c", "Shoulder: c > d", "DoorFront: d > a"]},
 "folds": {"Shoulder": {"radius_mm": 40, "hold": 0.8, "fade_mm": [250, 250]}, "Fog_*": "crisp", "Belt": 12},
 "gaps": {"DoorGap": 4, "HoodSide*": 3.5, "Sill": [5, 10], "FuelDoor_*": 3}, "inset": {"FuelDoor": "Quarter"}, "joint_mm": 3, "strips": ["FogLip*"], "fair": 1, "even_mm": 100,
 "paint": {"images": "traced/request.json", "hold_out": ["P7", "P8"], "skip": ["Roof*", "Plate"], "hide": ["Handle*", "Badge*"]},
 "look": [["Glass*", "glass"], ["Clad*", "plastic"], ["Guard*", "silver"], ["*", "paint"]]}
~~~

## The loop

1. Run `live`. Read brief and open views.jpg: six sides, body with its materials, orange lines that shape it, cyan details on it, red circles on every loose end.
2. Write what is wrong as edits, all of them in one go. Run again. A draft takes seconds, a whole car with light from photos about three minutes.
3. Put the result back into the photos with [critique](loop.md) and compare photo_shift_px_per_1000 of each edit. An edit that moves a traced line by more than 2 contradicts a photo. Correct the reading in `trace` or `wire` instead.
4. Stop when missing is empty and large renders show no dent. missing names in plain words what was [agreed for every car](agreed.md) and is not there yet.

When the drawing is complete and nothing is loose, let [polish](polish.md) do the rounds.

## Commands

| op | What it does |
| --- | --- |
| connect line@end to | Brings an end to another line, to another end or to a point. A small gap is pulled shut. A larger one is continued in the direction the line already has and lands without a kink. how: pull or extend decides it yourself. Gaps above up_to_mm (160) are refused, because there a piece is missing: trace it. |
| through line point_mm | The nearest part of the line passes this point, reach_mm to both sides comes along softly |
| move line by_mm | Whole line, or only around at (0 to 1) within reach_mm |
| trim line@end to | Cuts off what sticks out over another line |
| smooth line points | Fewest control points again |
| offset line name by_mm | A second line beside it, for the other edge of a band |
| open line@end from to_mm | The strip between this line and the one in from ends in a needle: both give way by half until it is to_mm wide there. Where they lie that far apart by themselves nothing moves. For character lines that have faded out where they meet, see STRIP_ENDS_IN_NEEDLE |
| form lines trust | Side windows, frames and the roof edge go on to one calm form, straight in or out, see [finish](finish.md) |
| set, remove | Replace, add or delete a line. To replace one while its neighbours stay, remove it first |

Lines and nodes that touch a changed line come along. took_along names them.

## Mouldings have one width

The two edges of a belt strip, a cowl trim or a wheel arch cladding are one line and a width, not two lines:

~~~json
"bands": {"BeltUp": {"beside": "Belt", "mm": 19, "fade_mm": 200}, "ArchIn": {"beside": "Arch", "mm": [54, 61, 65, 60, 55]}}
~~~

mm is one width, or a few along the other line when the photos show that it grows. fade_mm leaves the ends where they are, for a strip that goes on into another one. A strip that nearly has one width gets it without being asked, but there the line only goes along as one calm move, and not at all if that would take more than 8 mm. Lines that ended on the moved edge are carried on or cut short in their own direction.

## Every line ends somewhere

On a car a line meets another line, runs over the middle to the other half, closes to a loop, or fades out where a photo shows it. LOOSE_END and LOOSE_DETAIL name everything else with the nearest line and the gap. Connect it or give the reason in fades. Never write a reason you did not see in a photo.

## Lines and details

- lines shape the sheet. Each needs a panel edge, otherwise LINE_NOT_USED.
- details lie on the finished skin: lamp internals, handles, fuel door, sensors, trims, sunroof. They come from [wire](wire.md), follow the skin in every run and stay at their own depth if it was solved behind a lens. Later they become parts and cuts.

Both are drawn on both halves from one curve, so the sides cannot drift apart.

## How crisp each character line is

Give every line in folds its own edge: a word (knife 1.5, crisp 4, firm 10, soft 25, gentle 60 mm), a radius in mm, or radius_mm with hold (0 to 1, how much of the angle is held) and fade_mm [over how many mm it dies away at the start of its line, at the end]. The radius is real, see below. A border between two materials always folds, because glass, plastic and paint are separate meshes.

## A mesh for every material

Glass, lamps, plastic, silver trim, grille mesh and paint are separate parts on a real car. look tells `live` which panel is which, and every material area gets a mesh of its own. No point is shared. What they share is the drawn line between them: paint is solved first and settles that line, the others take it over exactly.

- So give a panel its true material in look before anything else. That border decides where the net may change its rhythm. A dense grille no longer pushes rows into the bumper around it.
- Where another part lies beside a rim, the border is a parting line of its own: joint_mm wide (3, 0 to 6), rolled lips, a flange and a dark bottom. A rim with nothing beside it, like a wheel arch, rolls in, goes 12 mm deep and is folded back, so it has a thickness from below. Use gaps for real shut lines and wherever a joint needs another width or depth: [mm, depth_mm]. {"mm": 8.5, "edge": "RoofS"} keeps the edge of that panel on the drawn line and takes the whole width from the other side.
- Both lips keep the same distance to the drawn line, so a gap has one width from end to end. gap_widths lists every line. GAP_UNEVEN and LIP_NIBBLED say where that failed and at which place. A flange never goes deeper than half the way to the next skin behind it.
- A gap divides the net as well: each part has its own squares, see [topology](topology.md).
- Better than joint_mm: [anatomy](structure.md). Every panel has a role, and each joint gets the width, step, depth and edges it has on a real car. Then write null in gaps instead of a number.
- Only paint has to be one calm sheet. parts in the report lists material, panels and quads of every part.
- rows may name lines: `"rows": {"Recess": {"GateLow": 1, "ShelfUp": 1}}` gives one square along each of the two short ends. The message says which wish cannot be met.
- Leave out slivers. A panel narrower than 15 mm between two materials folds over sooner or later. Let the part end at the line.
- strips names narrow panels that run around an opening, like the painted lip of a lamp or fog opening. They stay one strip although they bend. Without it such a lip is taken for a triangle and gets far too many rows.

## The sheets behind the net

The body is made from a few large sheets that cross in the drawn edges, see [sheets](sheets.md). Nothing has to be set for that. When a corner is lumpy or a line is pushed off its place, name the panels that belong together in surface.sheets.

surface.fixed names lines whose place in space is known, from [part drawings](designs.md) or from three photos. They stay where they are, but for surface.fixed_mm (2.5), and the sheets come to them. A sheet does not follow every last millimetre: where two drawings contradict each other it would ripple. A line that gives way by the full slack has a wrong neighbour: look for the click that is off, do not raise the number.

## Density and flow of the net

- even_mm (40 to 300) is the size of a plain square, the same on every part of the car. **90 suits a finished body: 3,500 to 4,000 squares.** From 60 mm up the net is wide only where nothing would be lost: small bends, narrow faces and round lids get smaller squares, and a few squares further on the common size is back. The sheets are worked out on a net of 60 mm in any case, so a wide net never costs shape by itself. `"dense": false` makes all squares alike. The [house rules](topology.md) say what the net has to look like. Without it the net follows sag_mm: few points on flat metal, many in corners, and squares of very different size next to each other. Waves start at such jumps.
- Rows run through. Where a character line dies out inside a panel, go on with a free row from its tip to the next gap (a line whose name starts with F_), and let the panels above and below end on it. A row that stops in the middle of a door leaves a star of edges and a dent.
- Let panels follow the design: long strips between the belt, the shoulder, the crease and the sill, not blocks between door gaps.
- **"net": "body8" keeps the polygons of an earlier body.** Each point stays at its own place on its line and the squares between go along. That is what a modeller does with a small change: nobody divides a door anew because its crease went up by 3 mm. Each part of the car is judged for itself, and a shut line parts them: name the sides of the front wing otherwise, and only the wing gets a new net. The doors and the bonnet keep theirs, and the wing takes its steps from them, so the squares still meet across every gap. A part is laid anew where its panels are planned otherwise, where a square would lean too far, or where the net of that body had folded (`SHEET_NICKED`). Name several bodies, `"net": ["body9", "body7", "body6"]`, and **every part takes the net on which its metal came out calmest**: the faults that report.json of each body names on its panels are added up, in degrees. A net that came out well is left alone, also where another looks tidier on paper. `nets` in the report says which panels and why. A place that was clean stays clean, and the build takes two minutes less. `converge` does it by itself. A square that lies over itself, mostly where two lines meet at a slant, does not stay either: its points look for a better place first, the ones amid the sheet, then the ones on a line along that line. If that does not free it the part is laid again in other counts and, where that is not enough, without the steps of its neighbours. The net with the fewest crushed squares and the fewest poles wins, and the nets of earlier bodies are in the race: every pole is a place where the light turns a little. `untangled` in `nets` names it. A clean net of its own comes before squares that meet over a gap. To have a net laid anew on purpose, leave the field out.
- **"anew": ["Wing*"] lays one part again and keeps the rest to the last square**, whatever else the plan says about squares. It needs "net". A part is what lies between the parting lines around the named panels. `"anew": "hurt"` picks the parts itself: all that have not come out well on any body named in "net". Names and "hurt" go together in one list. passed_over in `nets` says why a calmer net of an earlier body was not taken. Each time the same part is laid again its squares are a little larger or smaller, as the same words would only bring the same net. So go on like this: build, build with "net" and "hurt", and last of all with "net" naming all of them and without "anew". `converge` does it as its step `squares`.
- **Rows nobody asked for go all the way round.** One corner asks for a row, the parting line hands it on, and in the end every panel carries rows that belong to another. Once all nets are laid each row is followed over every gap, and the ones that make their neighbours narrower than even_mm asks for come out as a whole, as a modeller picks a loop and dissolves it. Nothing ends, both sides of a gap still meet, and a net that leans more afterwards keeps its row. `nets` in the report says squares_before and squares. `"fewer": false` leaves them in.
- A lamp or a pane between finished parts takes its steps from them. Where that turns its rows across its own edges it gets steps of its own, `own_steps` in `nets`.
- "guides" are helper lines for the flow of the squares and never shape the metal, see [topology](topology.md).
- **The finished body has few polygons where it is plain.** light.npz leaves out every row of the finished net that no eye would miss: 0.35 mm and 0.7 degrees, three rougher levels, no point moved, both sides of a gap alike. `"light": false` turns it off, a list [[mm, degrees, squares between two rows], ...] sets other levels. polygons in the report counts cage, light and full net.
- net.jpg shows the main lines on the subdivided skin, as Blender does with Optimal Display. Judge the flow there. The wire of the subdivision only hides it. In Live.blend the same lines are the object Net.
- Corners shaped like an L are pinned by themselves where two folds meet at more than 28 degrees, so an edge does not swing out around the corner of a window or lamp.

## Paint bends the sheet

Lines say where edges are. Between them only light tells how the metal bends. Shaded [design drawings](designs.md) say it best (paint.drawings), photos come second. paint fits the sheet to the brightness of the paint in all photos at once, moves lines in depth where photos leave them open, and works out the sky and ground of each photo in the same system. A run takes about two minutes.

| Field | Meaning |
| --- | --- |
| images | view: photo, or the trace request. Three or more |
| hold_out | One or two photos that take no part. Afterwards they show whether the new shape is true. With other photos than those in images, write view: photo and give their cameras in cameras |
| skip | Panels in another colour, under a plate, or full of small parts. Strips narrower than 40 mm are left out by themselves |
| hide | Details that cover paint: handles, badges, letters. Without this the sheet gets dents where they sit |
| hints | line: mm, plus is out of the car. For shapes the photos explain both ways round |
| seconds | Time for the search, 90 |

Read paint in report.json:

- proof has the error of the held out photos before and after, in grey levels. If they do not get better the result is thrown away and PAINT_NOT_USED says so. Never remove hold_out photos to get a result.
- IN_OR_OUT: a groove and a ridge can give the same light. Zoom into a photo, decide what it is, write it in hints and run again.
- Paint cannot find a groove whose edges were not drawn. Draw them first.
- line_depth_mm lists how far each line may still move in depth. A level line seen from eye level is open by 10 mm or more, however many photos there are. A photo from higher up or lower down helps, more side views do not.
- END_STANDS_OUT: the last stretch of a line comes out of the sheet, which makes a pit beside it. Compare with a photo from the side. Most often the crease ends earlier and softer than it was drawn.

## Character lines are fillets, as in a CAD program

The net has one plain edge for each character line and no rows for its bevel. The bevel is a feature that is laid on last: **a radius in mm for each line, never faces in the mesh.** Body in Live.blend and Car.blend carries three modifiers for it. Fillets holds one number per line, by the name the line has in the plan, and a factor for all. Fillet roll is Blender's own bevel. Fillet light lets the light run over from the way of one sheet to the way of the other. Set a radius to 0 and the edge is sharp, set it higher and the metal beside it stays where it is.

- Change it in the plan: folds radius_mm. fade_mm and turn_deg make it stronger and weaker along the line, and a line that fades opens its radius until it has melted into the sheet. In an open file: `live_build.radius(body, "Shoulder", 18)`, or type the number in the modifier.
- Never bevel an edge by hand, never add holding rows for one, never apply the modifiers before the car is handed over. `asset` does that when it exports. Its rougher levels keep the edges and leave the rolls out.
- What `finish` measures is the same metal with the rolls worked out in numbers, so waves and creases are judged on what the light will see. Where the metal beside a line is narrower than its roll, in tight corners mostly, the radius gives way over a hand's breadth, `eased` in skin.json says where. What cannot be saved that way is FILLET_TORN.
- character_lines in the report shows for each line the angle, the bevel in mm and the radius that came out. Use 5 to 9 mm for the crisp edges of a door recess or a tailgate, 9 to 16 for the main crease, 20 to 30 for a soft shoulder. Above 32 mm the line stays a wide soft roll.
- LINE_TURNS_BACK: a line runs back the way it came, mostly two traces put together in the wrong order. Everything beside it folds. Draw it in one go.
- An ERROR that is no broken rule carries "at", the place in the code.
- LINE_IS_FLAT means the sheet does not turn there. No bevel helps, the depth of the lines is wrong. paint usually finds it.
- turn_deg gives a line its strength: how far the skin turns there in degrees, **+ for a ridge, - for a valley**. One number, or a list spread evenly from start to end of the line, then the list replaces fade_mm. Calm sheets turn at a line only as much as two big surfaces happen to, a designer's line is harder than that. The two sheets take the turn as a whole, so nothing is dented beside the line. It is the whole turn, not what is added to it: TURN_NOT_LIKE_LINES tells where the lines on both sides already make another one. A fold with a dark or bright band beside it is two lines, not one hard one: draw the band as a panel of its own, with a tip where it runs out. Take the numbers from `strength` or from creases in the report of `critique`, not from taste. A sign that contradicts the lines around it is taken for a slip and told (TURN_WRITTEN_WRONG_WAY): bent the wrong way, 20 degrees leave a trench of 7 mm on both sides.
- STRIP_PINCHED: a strip that gets narrow in its middle and wide again, or thinner than 10 mm. One of its two lines was drawn into the other. It was mended, look whether the photo agrees.
- step_mm presses a step, with fade_mm its height runs out before the end: `"HoodRidge": {"radius_mm": 8, "step_mm": 6, "step_side": "Hood2", "step_wide_mm": 26, "fade_mm": [450, 160]}`. step_side names the panels that lie deeper, step_wide_mm is the width of the ramp, fade_mm how long the height takes to run out at the start and at the end of the line. Power lines on bonnets and the recessed field of a tailgate are steps. The two edges run on as a pair to the next shut line or border, only the height runs out, so the net stays all squares. The height is gone 30 mm before the border, so the lip of the gap runs on in one line, and the two edges soften along with it. Two sharp edges with no step between them would lie in a heap there. End the line on a shut line or border.
- A band that runs out in a point (a haunch, a blade): end both its lines at a tip about 12 mm wide, name the panel in strips so it is one square across, and give the tip edge to the neighbour whose side ends there.
- Two folds closer than about 30 mm scratch each other near their ends. A photo mostly shows one crisp line and a soft surface beside it: fold only the crisp one.

## Panels inside a panel

inset {"FuelDoor": "Quarter"} takes a closed detail line, makes it a panel of its own and sets it into the grid of the panel around it: a block of squares gives way, and the lid gets as many points as that block has around it. Add FuelDoor_* to gaps and it is cut like a door. one_side {"FuelDoor_*": "left"} opens it on one side of the car only, left as the driver sees it.

rounds {"corner": 30} gives a panel corner its radius in mm: panes, lamps, windows. Panes of glass have 12 without being asked, no ground edge is sharper. What lies around the corner gets the gap more, so the joint keeps its width all the way round.

seats {"pane": 25} says how far behind its mouldings a pane may lie, 0 to 40 mm. A windscreen and a rear window have 20 without being asked. Their rim is drawn where one sees it, along the edge of the moulding, but the moulding is not the glass: it rises at the cowl, turns into the pillar and dips at the roof, while the glass goes on below it in one bowl. So the bowl is told by the middle of the pane, round in every direction, never in front of the moulding, and the moulding gets a wall down to it. finish tells under seats how far each pane lies behind at least, mostly and at most. If a pane still stands in front of its moulding (in_front_mm), the line there lies too deep: look at it from the side. 0 leaves the pane on its line, as flush glass is.

ridges {"CrownPillar": {"panel": "PillarA", "points_mm": [[x, y, z], ...], "radius_mm": 40}} lays a middle line into a panel. A strip with one row of squares lies flat between its two edges, and no photo can bend it: a pillar, the pod of a lamp, a moulding with a crown. points_mm are the places in stands of `witness`, taken over as they are. The line runs on to the two edges it points at, the panel becomes two of the same part, the neighbours learn of the new corners, and an edge nobody drew rises with the crown. radius_mm says how round it is: 40 for a pillar, 9 for the edge of a lens. sure_mm (2) is how well the line is known, so the sheet comes to it. A round crown is touched by every line of sight at another place, so they cross a little outside of it: lay the ridge about halfway out, and let `pull` move it afterwards. pull writes the new points_mm into the plan from what the outlines say about both halves. A ridge that ends on the ridge of the next part, pillar into roof, shares its corner. `converge` does all this by itself for every narrow panel that stands names; "ridges": false in converge.json forbids it.

faces {"Gate": {"lines": ["GateFold", "Ledge_*", "GateLow_*"], "trust": ["GateBand"], "seen_along": [1, 0, 0], "points_mm": [[1950, 535, 1000], [1952, 535, 760]], "bends": 4}} says that these lines lie on one pressed face. It is the edit form (see [finish](finish.md)), but it holds for every body made of this plan: `pull` moves lines in depth where no photo knows it, and a tailgate gets its blotches back in every round. Use it for every large face that is seen from one side only: tailgate, bumper, door skin below the belt. one_way true keeps the form from bending back anywhere, which is right for a sheet that was pressed between two creases.

proud {"Lamp": {"LampF_3": 10, "HoodLip_1": 6, "*": 2}} lets a part stand out of the body it is set into, by so many mm at each of its edges, calmly in between, or {"Lamp": 5} all round. The lines of a headlamp are drawn where its joint meets the metal, but the lens is a lid that rises beside the joint and catches a light of its own. It shows in the outline from behind: a photo from the rear sees the lens past the fender. -15 to 20. What lies behind its frame has less than 0. Panes have seats.

LINE_PUSHED names a line the sheets have pushed by more than 10 mm over most of its length. A line that is new in the plan has no weight in depth yet, and the calm sheet wins. If three photos know it, write it into surface.sure.

sweeps {"RoofRail": {"top": "RailTop", "base": "RailBase", "width_mm": 30, "material": "plastic"}} makes a closed bar between two lines, mirrored, with ends that run down. A raised rail has air below it: bar_mm is how thick the bar itself is, foot_mm how long its feet are, front and rear, web true sets a black plate behind the opening, back from the edge. top runs in the middle of the bar, so for a line read off its outer edge go half the width inwards.

## Parting lines come with the sheet

gaps opens shut lines in the same run. The skin is split along these edges, both lips are laid at half the gap from the one line, rolled, and get a flange. skin.npz keeps the sheet whole. A black seal closes the gap at the bottom, so it looks as dark as on a car. A shut line follows its own curve, whatever the squares beside it do. Where little room lies behind, as above a bumper or a sill, give [mm, depth_mm], or the flange comes out on the other side. Only lines that are panel edges can open. GAP_NOT_CUT names the others.

## How the body is made

1. Edits run in their order. Ends that meet within weld_mm become one point. Then every line is pulled **taut**: of all lines within taut_mm (1 unless told otherwise, 0 switches it off) of what was drawn the one is taken whose bend changes at the fewest places. So a car line is what it nearly always is, a straight one with a little bow in it, and a wriggle that no photo can show goes. Lines that go on into each other are one string, what ends on another line goes along with it, and a corner or an S higher than the tube stays. It is done once more after sheets and lines were solved together.
2. Lines turn into edge chains with few points. Facing chains get the same number.
3. Points between the lines settle like a bent sheet. Folds work as hinges. Points on lines never move.
4. Large sheets and whole lines are solved together, then the net is set down on them. A line stays where its photos show it and gives way in depth. Where several lines meet, all of them meet in one point. fair 0 keeps all lines rigid.
5. [finish](finish.md) subdivides, irons, rolls the character lines and opens the gaps. No wavy, crumpled or dented face passes: SHEET_CRUMPLED and SHEET_WAVY are a FAIL.

Panels, nodes and layouts work as in [cage](cage.md). Runs of a line with corners are called Line_0, Line_1 and so on. folds accepts patterns. look gives each panel a material: paint, glass, gloss black, plastic, silver, satin (dark metal), lamp, red, mesh, chrome. Only the panel plan is laid out by hand. Say so when asked.

## Read the result

- skin_to_line_mm is the usual distance between skin and lines. SKIN_OFF_LINE names lines above 6 mm.
- PANEL_CORNER names a corner that folds the panel. Move the corner or split the panel.
- A dent between two lines almost always means that one of them has the wrong depth. Repair the line, not the skin.
- Lines and views cannot show a sheet that bulges differently. [gloss](gloss.md) compares the light on it with the photos.
- Never keep a dent, a chewed edge or a wave. Nothing on a real car looks nibbled.
- Live.blend holds the finished Body for later steps and the Cage, hidden. used.json, details.json and nodes.json are the drawing after all edits. skin.npz is the body for `wire`.

The panel cuts of `seams`, `cut` and `dress` still start from a frozen body. Freeze the lines through `estimate` and `confirm` when the shape is settled and the user wants separate parts.
