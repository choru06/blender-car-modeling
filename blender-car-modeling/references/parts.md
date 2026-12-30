# Parts

A body alone is a shell. `parts` bolts real geometry onto it: wheels, lamps with depth, grille, mirrors, handles, interior.

~~~powershell
python -B $T parts parts.json car7
~~~

~~~json
{"body": "body7", "cameras": "traced/request.json", "cover": {"lamp": "clear", "glass": "tinted"}, "drop": ["mesh"],
 "materials": {"dark glass": {"colour": [0.07, 0.08, 0.085], "rough": 0.01, "clear": 0.93}},
 "parts": [
  {"type": "wheel", "name": "Wheel front", "centre_mm": [-1290, 778, 328], "tyre": "215/50R18", "spokes": 5},
  {"type": "recess", "name": "Lamp housing", "panel": "Lamp", "deep_mm": 62, "material": "gloss black"},
  {"type": "slab", "name": "Lamp light bar", "line": {"photo": "P2", "px": [[72, 138], [260, 124], [812, 82], [812, 114], [72, 174]], "panel": "Lamp", "sink_mm": 14}, "material": "light"},
  {"type": "honeycomb", "name": "Grille", "panel": "Grille", "cell_mm": [60, 34], "wall_mm": 5, "deep_mm": 18}]}
~~~

Lines of what is bolted on are drawn with [`draw`](draw.md) as `"kind": "part"`, and `"lines": "draw3/part_lines.json"` brings them here. Such a thing is never metal of the body: a spoiler pressed into the roof bends roof and glass with it.

A line is the name of a drawn line (name! runs backwards), points in mm, points in the plane of a panel, or pixels of a photo that are thrown onto a panel, sink_mm behind it. The last one is the quickest way to get lamp internals right: read them off a `zoom`.

| Type | What it needs |
| --- | --- |
| wheel | centre_mm, tyre, spokes. Real tyre section, rim, spokes, disc and caliper. hub: {"P1": [722.8, 869.6], "P2": [971.8, 692.9]}, the middle of the cap clicked in two photos or more, says where it stands. arm: {"r": [0.2, 0.5, 0.66, 0.985], "left": [-0.13, -0.165, -0.2, -0.37], "right": [0.13, 0.15, 0.165, 0.27], "fork": 0.7}, one spoke read off a photo from the side in parts of the rim radius |
| well | line: inner edge of the arch, to_mm |
| recess | panel, deep_mm: walls and a floor behind an opening |
| honeycomb, fins | panel and size: grille mesh, upright ribs |
| slab | line: closed outline, out_mm, deep_mm, crown_mm, sink_mm |
| bar, tube, frame | a body between two lines, a rod on a line, a border along the rim of a panel |
| bowl, leds | reflector with its light, a row of small lenses |
| spoiler | edge: its rear edge, root: the end of the roof. thick_mm, over_mm, under_mm. It goes on from the roof without a step and comes back to the glass below |
| handle | dish and grip. The dish is cut into the door |
| mirror | outline seen from behind, glass_x_mm, split_z_mm, foot_mm |
| wiper, mast | pivot and tip on the glass, foot on the roof |
| box, loft | plates and blocks, a body through several sections |
| structure | from: folder made by [`structure`](structure.md). Shut faces, inner panels, door frames, pillars, sill, seals |
| seat, steering | for the interior behind the glass |

- Order: wheels first, because everybody sees them. Then lamps, glass, grille and openings, mirrors. Then handles, plates, wiper. Then what is seen through the glass: seats, dashboard, wheel, door cards, roof lining.
- **Wheels stand where the photos show them, not where the data sheet of another car has them.** Click both caps before anything else is judged. A front wheel 40 mm too low left a black gap in the arch that was blamed on the body for days. Leave out photos with the front wheels turned: the cap swings by 30 mm. The two axles need not come out at the same height, because the frame the car was drawn in may lean by a degree against the road. `asset` sets the car on its wheels.
- cover turns a panel of the body into clear glass, drop removes it because a part takes its place.
- Every part has a material of its own and is a mesh of its own. materials describes new ones: colour, metal, rough, clear, glow, coat.
- Sizes that no photo shows are estimates. Say so.
- Plates and badges stay blank unless the user supplies the mark.
- Afterwards run `critique` with car.
