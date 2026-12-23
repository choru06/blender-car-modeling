# Live: edit lines, never polygons

`live` makes the body from the drawing and keeps it bound to the lines. Change a curve and the skin follows at once, on both halves. Nobody moves a polygon, and nothing has to be approved before a surface exists, because every line stays open for change afterwards.

~~~powershell
python -B $T live live.json body
~~~

~~~json
{"lines": "traced/lines.json", "layout": "hatch", "names": {"Belt": ["BeltFront", "BeltLow"]}, "drop": ["Nose*"],
 "nodes": {"b": "Belt*DoorGap"}, "panels": {"DoorUpper": ["Belt: a > b", "DoorGap: b > c", "Shoulder: c > d", "DoorFront: d > a"]},
 "folds": {"Shoulder": {"radius_mm": 40, "fade_mm": [250, 250]}, "Fog_*": {"radius_mm": 4}},
 "look": [["Glass*", "glass"], ["Clad*", "plastic"], ["Guard*", "silver"], ["*", "paint"]]}
~~~

Panels, nodes and layouts work as in [cage](cage.md). Runs of a line with corners are called Line_0, Line_1 and so on. folds accepts patterns. look gives each panel a material, so every colour border shows as a line. Materials: paint, glass, gloss black, plastic, silver, lamp, red, mesh, chrome.

## How the body is made

1. Ends that meet within weld_mm become one point.
2. Lines turn into edge chains with few points. Facing chains get the same number.
3. Points between the lines settle like a bent sheet. Folds work as hinges. Points on lines never move.
4. Subdivision rounds the result. The fewest Bezier handles that keep a line within 0.6 mm are written to Live.blend.

Only the panel plan is laid out by hand. Say so when asked.

## Work in Live.blend

- The collection Lines holds one curve per line, named by number and line. Orange lines are read from photos. Blue ones, starting with C_ or F_, are helpers in the middle of the car or across a calm wall.
- Select a line, press Tab, move handles. Select several lines first to edit them together. Lines meet at their ends, so move both ends when a corner moves.
- Keep the number in front of the name, because the body finds its lines by order. New lines need a panel edge: add them to live.json and run `live` again.
- Reach in the modifier Follow the lines says how far a moved line carries its surroundings along.
- For a new car state, write the changed lines back to lines.json before running `live` again.

## Read the result

- skin_to_line_mm is the usual distance between skin and lines. SKIN_OFF_LINE names lines above 6 mm.
- LINE_NOT_USED shapes nothing. PANEL_CORNER names a corner that folds the panel. Move the corner or split the panel.
- Render it glossy from six sides. A dent between two lines almost always means that one of them has the wrong depth. Repair the line in `trace`, not the skin.
- Never keep a dent, a chewed edge or a wave. Nothing on a real car looks nibbled.

The panel cuts of `seams`, `cut` and `dress` still start from a frozen body. Freeze the lines through `estimate` and `confirm` when the shape is settled and the user wants separate parts.
