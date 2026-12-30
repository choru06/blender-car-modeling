# The lines that make it this car

After [`fit`](first-body.md) the car has the right proportions and the face of nobody. It is a neutral car, and a neutral car has no creases of its own, no lamp shapes, no haunch. What makes a car recognisable is thirty to sixty lines and how far the metal turns at them. `draw` takes both from you and lays the lines on the draft. Nobody writes a panel, a node or a depth.

~~~powershell
python -B $T draw draw.json draw1          # half a minute: the lines on the car, the panels between them
python -B $T sketch draw1/live.json seen1  # half a minute: the faces, beside the photos
python -B $T desk open draw.json desk1     # and from then on one or two seconds for each change, see desk.md
python -B $T live desk1/plan1/live.json body1  # seven to ten minutes: the body
~~~

**Draw everything once, then go to the [desk](desk.md) until the faces look like the car.** There a click moves and the metal beside the photo follows within a second or two. A face is the best judge of the lines around it. Never spend a body on finding out that a line is wrong.

~~~json
{"plan": "fit1/live.json", "cameras": "fit1/request.json", "images": "fit1/request.json",
 "lines": {
  "Shoulder": {"P1": [[866, 670], [1000, 667], [1206, 666], [1352, 661]], "P3": [[1052, 461], [1107, 456], [1297, 442]], "kind": "crease", "radius_mm": 14, "turn_deg": 10},
  "TailOut":  {"P5": [[1060, 638], [1045, 597], [1020, 540], [978, 519]], "P1": [[1678, 718], [1647, 649], [1560, 617]], "kind": "edge"},
  "GateLow":  {"P5": [[1133, 668], [1318, 661]], "P7": [[319, 456], [592, 450]], "kind": "gap", "gap_mm": 6}},
 "drop": ["Fog_*", "FenderCrest"], "inside": {"Fog*": "lamp", "MeshTop GuardLow": "mesh"}, "look": {"Roof": "gloss black"},
 "outline": {"P1": [[[215, 640], [262, 588], [418, 541], [640, 520], [905, 372], [1080, 338]], [[1420, 361], [1602, 437], [1640, 560]]]}}
~~~

`next` prepares the file with an empty list. Look at **cells.jpg**, every cell of the car in a colour of its own and with its name, and at the photos with the lines on them: yellow what you clicked, red what was drawn, blue what is still the neutral car.

## First the car against the sky: `outline`

The edge of the car against its background is the surest form there is in a photo, and the draft is not on it: on the first car this was tried on, windscreen and tail stood 40 to 90 mm off. So click it before any line inside. `draw` bends the whole draft there, with all its lines, and only then lays yours on it, and the faces have to touch it too.

- **The view from the side first**: bonnet, windscreen, roof, rear window, tail, both bumpers. Then one from the front and one from behind, for the width at the roof, the shoulder and the bumpers.
- Eight to fifteen points on a piece, on the metal itself. A new piece begins wherever something stands before the metal.
- **Leave out what is not body**: roof rails, mirrors, aerial, tyres, and a spoiler that stands out over the glass. The roof is bent up to whatever you click.
- `outline_mm` in the report says for each photo how far the draft was off before and after. It should come down to 1 or 2. If one photo stays bad, its camera is wrong, or a piece follows something that is not the car.

## How to click

- Work from an enlargement with rulers, [`zoom`](strokes.md) makes them. Three to nine points on a line, on the edge itself, more only where it bends. They are laid through a calm curve and drawn to the edge that runs along them, so a pixel or two does no harm.
- **Every line in two photos that look at it from different sides**, one of them as square as there is. One photo is allowed: the line then lies on the skin of the draft and is right in that photo only. `one_photo_only` names them. A level line seen twice from behind has no depth either. It needs the side view. **Where two looks cross, the line lies in space by itself** and the draft has no say in it. A line that runs level across the nose or the tail is known to a few cm at best, however many photos show it. So all of them are taken for one bow each, and the outline from the side says how far out its middle lies.
- **Where lines meet, click the same pixel, in every photo.** A corner that two photos show is a place in space. All lines that end there go through it, and nothing that is done to them later takes them away from it. A third photo that shows only one of these lines has a say in it too. A line that ends on the side of another one: click its end on that line.
- **A line goes from corner to corner.** Where it turns sharply it ends, and the next one begins on the same pixel: a mesh with a point at its side is three lines, a bonnet gap that climbs to the windscreen is two. One line around a corner gives a cell no net of squares fits into. This counts for the view from above as well: the foot of a pillar that runs outward to the door, and the lower edge of the windows behind it, are two lines.
- **Click only what can be seen in that photo.** Where a joint is lost in the glare its next click is the next place you do see, a notch in the trim for one. A top end that was guessed 28 px off pushed the lower edge of the windows out by 6 cm, and a shoulder line read along a reflection dented two doors.
- Where one line crosses another in two photos is a place in space like a corner. That is how a level line gets its depth: from the shut lines that cross it. So draw all shut lines, even where the neutral car seems to have them right.
- A trim narrower than a finger, as below the windscreen, is no face of the body. Draw the joint, and lay the trim on it as a [part](parts.md).
- What another photo sees more of is carried on by itself. In the middle of the car a line may run across: it is cut there. The other half of the car counts as well: write "P2 left" where the half cannot be seen from the camera.
- **A line that the neutral car has keeps its name** and takes its place, and the old one tells about how deep it lies: seed1/nodes.png shows them. A new one gets a name of its own. Names with one beginning can be asked for together, so call the edges of a lamp Fog and the crease above it something else.
- drop: what the neutral car has and this one does not. inside: what the cell between these lines is made of, names or patterns with a space between them. look: the same by the name of the panel.

| kind | What it is | Give |
| --- | --- | --- |
| crease | The metal turns, one sheet goes on | radius_mm: 3 to 6 a pressed step or lip, 8 to 14 a sharp character line, 25 to 60 a soft one. turn_deg. fade_mm [150, 0] dies away over 150 mm at its start |
| gap | Two parts | gap_mm, 4 unless told. turn_deg too where the metal turns there, as beside a bonnet |
| edge | Another material or an opening begins | nothing. turn_deg where it is a corner |
| part | The edge of something bolted on, like a spoiler | nothing. It shapes no metal and goes to part_lines.json, for [`parts`](parts.md) |

A line that no photo shows, like the far edge of a shelf, is said beside one that they do show: `{"beside": "LipUp", "mm": [18, 0, -30], "kind": "crease"}`. x runs to the tail, y to the side, z up. A list of such triples goes from the first click of that line to its last.

## How far does it turn: `turn_deg`

A crease without it is a line on flat metal, and nobody sees it. This number is what gives a car its form. + is a ridge: it sticks out, the metal falls away on both sides. - is a hollow: the metal rises on both sides. One number, or a list from the start of the line to its end. Read it off the light: what faces the sky is bright, what faces the ground is dark.

| It looks like | Degrees |
| --- | --- |
| A line that shows only when light runs along it | 6 to 10 |
| A shoulder line along the doors, the edge of a hollow at the foot of the door | 10 to 20 |
| A haunch, the edge of a step in a tailgate, the chamfer of a bumper block | 25 to 40 |
| A lip, a shelf seen from above | 50 and more |

Many forms are two lines. A **haunch** is a hollow above and a ridge below, with a bright band between them. A **pressed step** in a tailgate is two ridges with a trough between them. The **hollow at the foot of a door** is a soft hollow above and a sharp ridge below that meet in a point. A **block** in the corner of a bumper is a ridge around its face, and a hollow where its side meets the recess.

## The list to go through

Big before small. Whatever changes colour, material or part is a line, and so is every place where the light breaks. Look for each of these, and say to yourself which of them this car does not have.

1. **Cabin**: side edges of windscreen and rear window, top of the windscreen, end of the roof. They set how the car stands. The edge between roof colour and body.
2. **Side**: shut line of bonnet and fender. Lower edge of the windows with its kick at the back. Shoulder line, where it begins, where it dies. The haunch, upper and lower line. The hollow in the doors, upper and lower line. Rear edge of the rear door.
3. **Face**: bonnet lip and its step to the lamps. Lamp outline from corner to corner. The brow or bar above the grille. Frame of the grille, outside and inside. Intakes. Fog lamps and the crease round them. Top of the cladding. Lip or guard below.
4. **Tail**: lower edge of the glass. Lamp outline. Crease or step across the tailgate, upper and lower edge. Tailgate gap, sides and bottom. Recess of the number plate. The block or the vents in the corners of the bumper, its shelf. Top of the cladding, guard, reflector.
5. **Above**: crease or bulge of the bonnet. Roof rails belong to [`parts`](parts.md).

## What it does by itself

- A crease that ends amid metal, or at a gap with no crease behind it, fades over its last 250 mm. fade_mm says otherwise.
- Creases that stop in the metal are led on by helpers, red in cells.jpg. Islands like a lamp amid a bumper are tied to the shore. The point of a hollow is led on to the next line, for above and below it the metal faces two ways.
- Panels of one metal become one sheet over their gaps: fender, doors and quarter below the shoulder. Only a crease or a corner of the car parts two sheets. A lamp, a mesh and a black field lie in the sheet around them, and what only a helper parts stays whole. Small panels left to themselves are what makes a bumper look crumpled. `surface.sheets` in live.json has them, change it if you know better.
- What runs into the middle of the car goes level over it. No bonnet and no roof has a tent there.
- **Depth is made simple, the picture is left alone.** In the photo that leads nothing moves. Along the look every line changes its depth evenly, and across the car it is one bow that is never hollow. What ends on the side of a line comes to it, and that line does not even flinch.
- Where a strip a finger wide opens into a wide face, a helper cuts it off at the inner corner, straight across, as a modeller would. Both pieces stay one material and one sheet.
- A pane and its pillar may turn against each other though nobody said so. Paint, plastic and lamps lie flush within 3 degrees. **If a drawn edge is a real corner, give it turn_deg**, or the sheets fight over it and push the line aside.
- The relief of the neutral car is ironed out of its metal. Its hollows are in the wrong places on this car and look like bruises in the doors.
- Every line says how well it is known, all ways. The metal decides the rest, so no error of a click makes a dent.
- Mesh lies 15 mm behind its frame. Old panels lend their names and materials to the cells that lie on them, `Name_1` is a further piece.

## What it says

| Code | Do |
| --- | --- |
| END_HANGS | A line stops in the metal with nothing ahead of it. Carry it on to the next line, or draw that one |
| LINE_PARTS_NOTHING | The same cell lies on both sides of it: some line near it does not reach where it should. The line to look at is named. Click both ends on the same pixel, in every photo |
| PHOTOS_DISAGREE | One reading follows another edge, or the other half of the car |
| CORNERS_DISAGREE | The looks through one corner, or through the end of one line, pass each other by so many mm. One of the clicks lies on another corner. Enlarge both and click it again |
| PASSES_BEHIND | In the picture a line ends on another one, in space it passes far beside it. A click was guessed, often where a joint drowns in the glare, or follows a reflection. Mend these before anything else: one such click bends the lines around it by cm |
| OPENING_IS_OPEN | A window frame of the draft lost one of its corners, for the lines around the opening no longer meet there. End them on the same pixel |
| CORNER_IN_LINE | It turns by more than 50 degrees somewhere in its middle. Make two lines of it that end on that pixel |
| NO_SUCH_PANEL | look names a panel that is not there. Names change with the lines, inside does not |
| SHEETS_APART (`sketch`) | The faces on both sides of a line pass each other. One of the lines around them lies at the wrong depth. Give it a photo from another side |
| a cell where none should be | Two lines cross just before they meet. Same cure as LINE_PARTS_NOTHING |

In the report of `sketch` turns_deg beside each line is what the metal really does there. Far below what you asked: the lines around it do not leave room for it, look at their depth.

## What it is worth

One real car, eleven photos, some seventy lines read by eye, no depth typed. The first body from it has its own shoulder, haunch, doors, lamps, tailgate and bumper block, and a buyer would name the car. It is a draft all the same: the corners of the bumpers, the ends of the haunch and narrow faces at the grille still turn by a few degrees where they should not, a spoiler that stands out over the glass is not solved from photos taken from behind, and `live` calls it FAIL with good reason. From there it is [converge](loop.md) and the [bench](bench.md).

## Later

`draw` works on any plan, also on one with a finished body: `"body": "body3"` takes the skin of that instead of the draft. A plan whose lines you have changed by hand gets its panels from **`fill`**: `{"plan": "live.json"}`. It draws nothing and moves nothing. `"open": ["Vent*"]` leaves the cell between these lines without metal, `"keep": false` forgets connectors somebody has written by hand.
