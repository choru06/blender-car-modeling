# The body as a polygon cage

`cage` joins the approved lines into one polygon mesh with live subdivision. Every line is a chain of edges. Facing chains get the same number of points and the panel between them is filled with plain rows. No solver invents the shape. Use it for real cars. `shell` computes the calmest skin through a few rows, which suits a simple smooth body and overshoots on a car with ridges, ledges and lamps.

~~~powershell
python -B $T design design.json read --blend Draft.blend
python -B $T cage cage.json sharp --blend Draft.blend
python -B $T cage cage-surface.json body --blend Draft.blend --trial
~~~

## Start from a layout

`"layout": "hatch"` loads the panel plan of a five-door hatchback or SUV with 52 panels, so nobody plans it from zero. Name your lines in the same way or map them, drop groups that this car does not share and add your own panels. A missing line is reported together with the panels that need it.

~~~json
{"line_approval": "approved/approval.json", "design": "design.json", "object": "Body", "layout": "hatch",
 "names": {"HoodSideMid": "HoodEdge", "Belt": ["BeltFront", "BeltRear"]}, "drop": ["Nose*"],
 "nodes": {"crest_mid": "FenderCrest@rear+0.5"}, "panels": {"NoseTop": ["HoodLip: a > b", "b > c", "FrameTop: c > d", "C_Nose: d > a"]}}
~~~

A list in names joins several lines into one. The panels Hood, Fender, Quarter, Door, Clad and the glass house fit most cars. Nose and tail differ most and are the first to be replaced. The layout is a start, not a proof. Judge cage.jpg as usual.

## Plan once, then build

Decide the whole edge flow before the first face exists. When the result is wrong, go back to the lines or to the panel plan and build again. Adding polygons to chase a shape, smoothing points by hand or patching one dent after another is how a model is lost.

1. **Name nodes.** A node is where lines meet or a panel turns: `"hl_out": "HoodLamp@start"`, `"b_low": "DoorMid*Shoulder"` for a crossing, `"aq": "ArchFront@x=-985"`, `Curve@0.4`, `Curve@front`, `@rear`, `@upper`, `@lower`, `@outer`, `@inner`, `@top`, `Curve@front+0.2` for a share of the length from that end, `Curve@center`, `Curve@node` for the nearest point, or coordinates.
2. **Cut the body into four-sided panels along the lines.** `"Curve: a > b"` follows a line. `"a > b"` alone is a free edge where the car has none. Several pieces may form one side. `{"free": "a > b", "like": ["C_Hood: x > y"]}` gives a free edge the bend of a neighbouring line, `via_mm` bends it through points. Three, five and six real corners are fine: the tool counts them and puts a pole in the calm middle.
3. **stage lines.** All lines are temporary sharp edges. Look at cage.jpg: lines, bare cage, rounded skin. The lines are in Vertex Groups by name. This stage always ends in REVIEW and is for judging flow.
4. **stage surface.** Only the lines in creases stay folds and get a radius. `"creases": {"Haunch": {"radius_mm": 14, "fade_mm": [400, 0]}}` lets a ridge fade over 400 mm at its front end. Few ridges on a car stop suddenly. Joints and graphics become plain loops.

~~~json
{"line_approval": "approved/approval.json", "design": "design.json", "object": "Body", "stage": "lines",
 "nodes": {"a": "Belt@start", "b": "Belt*DoorMid", "c": "DoorMid*Shoulder", "d": "DoorFront*Shoulder"},
 "panels": {"DoorUpper": ["Belt: a > b", "DoorMid: b > c", "Shoulder: c > d", "DoorFront: d > a"]},
 "rows": {"Roof": [4, 5]}, "leave_out": {"Spoiler*": "separate part"}}
~~~

## Where to cut panels

- Put a panel corner at every point where the outline turns. PANEL_CORNER names points hidden inside a side.
- A pointed end, like the tip of a lamp or duct, is a corner of the panels around it. Run a free edge from the tip to the next line. A panel that wraps around a tip folds.
- Run a ring of narrow panels around each wheel opening and split it where other lines arrive. The strip between a door gap and the wheel opening gets its own panel, or its quads collapse at the bottom.
- Follow a lamp or grille outline with the panels on both sides. Do not run rows across it.
- Do not chain a line with a strong kink into the side of a large calm panel. The kink runs through the whole panel. Put a free edge beside it and keep it in a narrow strip.

## Fields

| Field | Default | Meaning |
| --- | --- | --- |
| sag_mm | [4, 3, 2] | Allowed distance between a straight edge and its line. The first value that keeps all lines wins. Points gather where a line bends and stay rare where it is flat. |
| longest_mm | 420 | Longest edge |
| rows | none | Number of quads along the first and second side of a panel. Set it by hand for large calm panels. |
| quad_budget | 600 | Above this per half the report asks which line causes it |
| push_mm | 12 | How far a point may be lifted so the rounded skin meets the line |
| guide_mm, section_mm | 4, 10 | Largest distance of the skin from real lines and from helper sections |
| leave_out | none | Lines that are no edges, with the reason |

base_p95_mm, check, check_mm, level, creases and fold_radius_mm work as in [shell](shell.md).

## Read the result

- Cage.blend is saved even after FAIL, so the shape can be looked at. Only Trial.blend may continue to `seams`.
- LINE_NOT_EDGE lists approved lines that float over the mesh. Lines were drawn to be used.
- SPARE_ROWS names panels that keep their shape with half the rows.
- PANEL_AGAINST_FORM: the panel bends against the [reading](design.md). Look for two lines with different depth, do not add rows.
- **blemishes.jpg** shows small faults with numbers: folded skin, dents, wavy lines, pinched quads and sudden size changes. Open it every time and clear it before showing the body. Overall numbers stay perfect while a torn lamp corner is the first thing a person sees. TORN_CORNER blocks the trial. On stage surface every dent, lump, fold and wavy edge blocks it as NIBBLED_SURFACE. exceptions takes a list of xyz_mm, radius_mm, reason and seen_in for a shape the real car has.
- how_made states what was laid out by hand and what was filled in. Quote it when the user asks how the mesh was made. The number of panels and named lines is manual planning. Rows and inner points are computed unless rows says otherwise. Subdivision is live and not counted.

Two rounds that do not improve the same spot mean the cause is upstream. Repair the line, confirm it with the user if it moved, and build from the start.
