# The net: model it as a person would

Start with [routing decisions by feature](routing.md) or the [visual reference index](wire-studies.md). On direct Blender work use [focus](artist.md). For live jobs `flow` can take `"metrics_only":true` to skip six pictures. Inspect topology.issues for Blender base-face indices, panel names and XYZ in mm. Both halves are checked. Open boundaries can be intended. Folded or degenerate quads, duplicate faces, inconsistent winding, split vertex fans and non-manifold edges need local investigation. An aspect ratio above 8 or an area jump above 4 is a review cue, especially on broad paint. A narrow return may justify both. `pair_counts` gives the denominator for gap alignment. No available pairs means facing is null.

A good net is not a dense net. It says with few squares how the metal runs, so subdivision stays calm and a colleague can go on working with it. `live` lays it by itself when even_mm is set, and says in report.json under net what it did. You give the panels, it does the rest. Know the rules anyway, because a poor panel plan cannot be repaired by any net.

## The house rules

Filling faces is the tool's work, never the agent's: draw lines, name panels, and let `live` lay the squares. These rules hold for every car. Each has a part that does it and a check that catches it, in report.json under polygons.flow.

| Rule | Done by | Caught by |
| --- | --- | --- |
| Few squares. A whole body is 3,000 to 4,000 before subdivision | even_mm 80 to 110. fewer.py takes out whole rows, over all gaps at once, that only pass through | polygons.cage |
| One size for the whole car, front wing and rear wing alike. Smaller only at the few places that need it, the smaller the detail the more so, and a few squares on the common size is back | dense.py: bends, narrow faces, round lids | polygons.sizes, one mean per part |
| Judge the main lines on the subdivided skin (Optimal Display), never the wire of the subdivision | net.jpg, the object Net in Live.blend | |
| No stretched squares and no leaning ones | weave.upright: every square as a rectangle, all in one solve | STRETCHED_QUAD, DENSITY_STEP |
| Every row runs along the edges of its panel. A row across them is the worst fault of all | along.field: the direction of the edges carried into the panel | FLOW_ACROSS |
| The first row beside an edge or a crease has one width from end to end, or the edge puckers under subdivision. What has to give does so further in | along.one_width | FRONT_ROW_UNEVEN |
| A bevel is a fillet, not topology: one plain edge in the net, a radius in the modifier | finish: plain.npz, live_build.filleted | FILLET_TORN |
| That width says how strong a crease is: close for a sharp one, wide for a soft one, opening slowly where it dies away | along.by_crease, from radius_mm and fade_mm | |
| Rows end (three into one) where a neighbour's density would only crowd a plain face. Never beside an edge or a crease, never on the middle of the car | weave: AT_EDGE, POLE | ROWS_CROWD |
| Say of every corner whether it holds or goes round. Subdivision rounds whatever it is given. Window frames and pillars are nearly always square: the rail runs through, the pillar begins straight below it, no slanted cut as in a picture frame. Lamps, arches and bumper corners are round: there the rows go round the corner | guide.squared, from the angle and the radius of the drawn corner | square_corners in the report names each one |
| No row begins as a wedge, a few mm beside a corner of the rim and as wide as all others one square further in. The metal folds at the thin end | stay.unpinched: the point slides along the line | SHEET_NICKED |
| Two character lines that fade out side by side end one row apart, not in a needle. Nobody sees a faded line, but every square beside it has to follow | edits: open | STRIP_ENDS_IN_NEEDLE, names the edit |
| No triangles, and no square that is one to the eye. Least of all at an edge or a crease | weave.price | TRIANGLE_AT_EDGE |
| A parting line parts. What lies on its other side is another net | gaps, anew | |
| Parting lines run into each other, or into a glass, a lamp, a wheel arch | edit.joined up to 12 mm | SHUT_LINE_OPEN |

Lay one part again and keep the others to the last square: `"net": "body7/net.npz", "anew": ["Fender*"]`. The part is whatever lies between the parting lines around those panels. The new squares take their steps from the neighbours that stay.

### Guide lines

A guide helps the flow and is not on the car. It cuts a panel in two for the net, so rows can follow the edges on both sides, and it has no say in the shape: sheets are worked out without it. The net looks for guides itself where a panel would run askew, lays the best few for real and keeps one only if it pays. Add your own where that is not enough:

~~~json
{"guides": {"Fender": [["arch_top", [-830, 875, 735]]], "Hood": []}}
~~~

Each is a pair of places on the outline of the panel, a node or a point in mm. An empty list keeps a panel as it is, `"guides": false` turns them all off. report.json says under guides who drew each one and whether it was used. Never make a guide a fold, a gap or a material border.

## What a modeller does, and what the tool does for it

| Rule | Why | In the tool |
| --- | --- | --- |
| Surface first, net second | Moving squares about to find the shape gives waves | The sheets are fitted on a plain scaffold. Then the final net is laid over the finished sheets, so its rows never pull at the shape |
| Parts that are apart on the car are apart in the mesh | A row that one headlamp corner needs must not run through door, wing and bonnet | Every shut line in gaps divides the body. Door, wing, bonnet, tailgate and bumper each get their own net |
| Both sides of a gap show the same squares | The gap reads as one cut, and bevels line up | A part takes its steps from the neighbour that is finished, door and wing as well as lamp and bumper. Where one side has a step more it is left over in one spot and all the others still meet. Where that would spoil a panel the panel wins. matched and facing say how many points have a partner |
| A panel is divided the way that looks best, not the way a rule says | A needle corner cut off helps one panel and shatters the next | Every way is laid out to the end, with corners cut, with one pole, with four plain sides, and each panel keeps the cheapest. Parts with a gap between them are judged each on its own, so one bad fender does not decide how a door is divided. divided in the report says which |
| A crease is held by its points | One edge three times as long as the others along a character line leaves the metal there to itself, and it ripples | Costs as much as a pole, so another way to divide the panel wins |
| A net that worked is kept | Small changes must not deal the cards anew | net in [live](live.md) |
| The cage itself is clean, not only the skin | What a modeller edits is the cage. Points that swing past each other under a calm skin cannot be worked with | lay_even puts a point right across the sheet and across its line, and leaves it where the net wants it along them |
| Points share a line by length and by bend | Even steps chop a corner, all points in the corner stretch the rest | One step per square length and one more for every 50 degrees, on both sides of a gap alike |
| Edge loops follow lines, wheel arches and openings | Light follows the loops | Lines are panel edges, rows run along them |
| A row ends where nobody needs it | Three rows into one, with two poles inside and two beside, in a flat place | thin and split in weave.py. A transition has a price, so there are few |
| Poles have three or five edges, never six, and stand in calm metal | A pole on a crease or near a rim shows as a dent | poles, poles_on_folds and high_poles in the report |
| A round lid sits in the grid | A ring of fifty points in a flat side is a star in every reflection | inset takes a block of squares out and gives the lid exactly the points that block has around it |
| Squares are square, neighbours alike | Sudden jumps of size ripple the reflection | Every square turns towards a rectangle, points slide along their lines and never off them |
| Small corners keep their points | A corner of 15 mm on two squares comes out chopped | Points stand close there and spread again within a few squares |

## Panels a net can live with

- Four corners near 90 degrees and opposite sides of similar length. Three or five corners get one pole, placed where every row meets a row of its own length.
- An outline with an inner corner, like an L, is two panels. The tool cuts it, but a cut you choose, along a bend of the metal, is better.
- An end that is cut at a slant, like the foot of a pillar on the belt, belongs to the long side. Give the side beside it both lines in one list. Taken as a side of its own it is twice as long as the other end, and its rows crowd up the whole pillar.
- Two lines that run beside each other never touch or cross in between. If they do, the drawing is wrong: click the line again in the photos before you touch the net.
- A narrow strip that ends inside a panel, like a chrome bar, ends with a short edge of its own. Beside that end the panel gets one row of the same width.
- A panel that narrows to less than a third of its width is two panels. Split it where it gets narrow.
- A frame around an opening is a strip with a mitre at each corner: one panel along each side, joined from the inner corner to the outer one. Never one panel around the corner.
- Two lines that leave a corner at ten degrees are the two edges of one strip, not two sides of a square. Better still, look at the photo again: mostly the inner line keeps its distance and turns with the corner.
- A line that is not in the drawing cannot be an edge. A border between two materials without a line leaves a hole at its ends. BORDER_WITHOUT_LINE names it.

## Reading the numbers

square_mean 1 is all right angles. 0.9 is a clean body, below 0.85 something leans. folded has to be 0 on paint: worst says where. jump_p95 is how much larger a square is than its neighbour, 2 is calm. long_p95 above 4 means long thin squares: right in a narrow strip, wrong in a door.

## Judge it before subdivision, with the gaps open

`flow flow.json seen` with {"body": "body7"} draws the cage itself, never the subdivided skin: a wire of the skin has sixteen lines where the net has one, and hides where rows really run. Every part is apart, every gap has its real width, its holding loops, its flange and its dark bottom. No Blender.

- Black: gaps. Blue: character lines. Pink: squares that lean badly. Green dots: poles. Red dots: points at a gap without one across from them.
- facing in its report is the share of points that have a partner. squareness low5 is the worst twentieth: above 0.5 is clean, below 0.3 something is folded.
- Look at every view, then close up at each pink place with views: from [turn, height] in degrees, at [x, y, z], half_mm. A turn of 90 looks at the side, 150 at the front corner, 30 at the rear corner.
- cage.npz holds the open cage as points and squares, for your own pictures.

If you would not sign it as your own work, change the panels or the lines, not the points.

Set weave to false only to compare. It keeps the scaffold as the final net.

Sources: Pixar's modelling notes for OpenSubdiv (few poles, few spans), Pietroni and others 2021 (layouts from feature lines, convex panels, one singularity per panel), Tarini 2021 and Takayama 2014 (where the pole of a three or five sided panel belongs), Bouaziz 2012 (shape from projections), and the practice of car modellers: match the segments of touching shapes, set round shapes between existing rows, end rows in flat places, keep the panel one surface until its reflections are right.
