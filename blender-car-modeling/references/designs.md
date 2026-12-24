# Registered designs as rulers

Makers register the look of a car and of its parts. Patent offices show these sheets to everyone: KIPRIS in Korea, DesignView in Europe, J-PlatPat in Japan. Since about 2012 many are shaded pictures of the real surfaces from six sides, square on and without perspective. Nothing on the web fixes proportions, lines and the lean of a surface better. Look for them before the first line is drawn.

They are for measuring only. The rights stay with the maker: do not hand them on, do not put them into a repository or a model.

## Find them

1. Search by maker and year, not by the name of the car, which is hardly ever written there. After a change of owner search for the new name too.
2. Take one year before the launch, and the same for every facelift. Doors, wings, glass and roof usually stay, bumpers, lamps and bonnet change.
3. Look for the whole body first, then each part: bumper, lamp, grille, bonnet, door, tailgate, arch trim.
4. Lay every part beside a photo of the car you build. Another model of the same maker looks much alike.

Parts tell how the car is put together: which pieces are one moulding, where a lip runs on below its neighbour, where a character line dies out.

## Lay them on the car

All views of one sheet have one scale. A part of another sheet has its own. `blueprint.py` holds what is needed:

| Function | What it does |
| --- | --- |
| camera(size, view, mm, at, px) | A drawing as a camera from very far away. Every tool that takes a photo takes it: `stroke`, `live`, `zoom`, `critique` |
| middle(grey) | The mirror line of a view from the front, the rear or above |
| lay_on(grey, lines, guess) | Scale and shift that put known lines on the drawing |
| snap(grey, line, reach, kind) | The edge that runs along a line, as one path. kind: gap, border or fold |
| relief(grey, k) | The drawing in false colours. Every fold is a change of colour |

- Check the scale with two dimensions from the data sheet, length and width. If photos and drawing disagree in one direction only, the cameras were wrong: photos alone can be 2 or 3 percent off in one direction and still look perfect.
- Move the whole car into the world of the drawing, then solve the cameras of the photos again from lines whose place is now known.
- A part finds its place through edges it shares with the body, or through three photos.

## Lines

Give `snap` the line you have, then `stroke.as_rule` with the places it found in two or three views. A line seen in one view only needs `near`. Side and top view together fix most lines. Upright gaps need the front view or a photo for how far out they lie.

A soft fold shows as a gradual change of grey, a crisp one as a step. Take the radius in folds from the width of that change.

## Parts, one after the other

Bumpers, lamps, grilles and trim have their own sheets, and these show edges that no photo shows: under the lamp, behind the wheel, inside the fog opening. `partline` reads them:

~~~json
{"views": {"front": {"image": "bumper-front.png", "zero": [46.5, 0]}, "right": {"image": "bumper-side.png", "zero": [0, -7], "zoom": 1}},
 "lines": {"Brow": {"front": [[1055, 255], [1078, 330], [1081, 450]], "right": [[470, 246], [433, 323], [430, 443]], "bends": 1}}}
~~~

1. zero is the same place of the part in every view, in pixels: the mirror line across, any clear edge up and along. zoom puts the views on one scale.
2. Give three to seven clicks per line, the same number in every view, and let the first belong to the first. A level line has no other way to tell its depth. {"at": [...], "snap": false} takes a view as it is clicked.
3. Look at marks.png. It shows the drawing as a relief: one colour is one way the metal faces, so every fold is a change of colour. A white line has to run along such a change. In the grey picture two or three steps of grey are easily missed, and a click 20 px beside the fold looks right.
4. MARK_BESIDE_EDGE names clicks with hardly an edge under them and a strong one beside. Look at each. A soft crease beside an outline may stay.

Then put the parts on the car with `partline.seat`: scale, place and pitch of every sheet are found together with the cameras of the photos. Give it ties, lines of two parts that run along each other on the finished car. Without them scale and place trade against each other. Check with an edge that was not used.

- Take the depth of a level line from a drawing, never from photos taken from behind or from the front. Those show how high it lies and nothing else. If the edge of a tailgate comes from photos and the bumper below it from a drawing, the bumper is right.
- Two parts that meet were drawn on two sheets, so their common edge comes out twice, 2 to 8 mm apart. Take the one whose sheet shows it square on, and let the other part follow.
- Where three lines should meet and miss each other by more than 5 mm, one was clicked wrong. Do not average them. Look at the relief.

Say in [live](live.md) which lines stand: `"surface": {"fixed": ["Brow", "Lamp_*"], "fixed_mm": 2.5}`. The sheets then come to these lines and not the other way round.

## Surfaces

In such a picture brightness depends only on how the surface faces the eye. There are no reflections, so it tells more than any photo:

~~~json
"cameras": "cameras-with-drawings.json",
"paint": {"drawings": {
  "Side": {"image": "side.png", "only": ["Door*", "Quarter*"], "lamp": [0, 5]},
  "Top": {"image": "top.png", "only": ["Hood*", "Roof*"], "lamp": [0, 5]}}}
~~~

- only names the panels that are the same on the car you build. "!Name" takes one out.
- lamp is where the light stands, in degrees to the right and up from the eye. Left out, it is found from the body as it is. Find it on large panels first, then give the same lamp to every view of that sheet. A small part finds a wrong one. Some sheets have a second, shiny light: a third number is its sharpness, [0, 5, 60].
- surface.light 1.0 is fine here. With photos it would be far too much.
- Build once without paint before. The lamp is found from that body.

Then shade the body like the drawing and lay both side by side. What still differs is a wrong surface, not a wrong light.
