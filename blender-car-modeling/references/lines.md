# Character lines

Each line of a car is straight or bends calmly. Get all of them, get them smooth, get them mirrored. Draw the main ones with [trace](trace.md), the many others with [wire](wire.md), and let [live](live.md) make the body from them. `hunt` finds what is still missing. `snap` repairs single lines of an existing drawing.

~~~powershell
python -B $T hunt hunt.json seen
python -B $T snap snap.json fitted
python -B $T draft intake/lineplan.json draft --request fitted/request.json
~~~

## Rules without discussion

1. **Straight or one calm bend.** Designers draw with sweeps and splines, and dies cannot press a shaky ridge. A line changes the direction of its bend at most once. A joint that climbs the body side is judged from the side only, because seen from the front it rides over every ridge. Begin with an almost straight curve and add a control point only when the pictures clearly demand it. Never start with a dense curve and smooth it afterwards. It keeps every wrong click.
2. **Nothing looks nibbled.** Shaking lines, chewed corners, dents and lumps do not exist on a production car. WAVY_LINE, NIBBLED_LINE and NIBBLED_SURFACE stop the work. The only way past is exceptions with a reason and the picture that shows it, for a car that really has such a part.
3. **Mirrored.** Draw one half of a side line and set mirror. A line across the car is symmetric about Y=0. NOT_MIRRORED stops the work. Real differences, a fuel door or a single exhaust, are separate parts and get their own entry.
4. **Two different lines are two lines.** Split at a real corner. A frame with a top bar and slanted sides is three lines, not one curve pulled around the corner.
   A guide that runs from nose to tail over hood, screen, roof and deck changes its bend at every volume. Split it where the volumes meet, or list it in exceptions with that reason. The user sees every exception in the approval question.
5. **As many as exist.** Before surfaces every kind of character line is either drawn or marked as absent with the pictures that prove it. `estimate` blocks on CHARACTER_LINE_OPEN.

6. **Every material and colour border is a line.** Paint against black plastic, silver trim, chrome, glass, lamp, mesh, reflector. No exception, however short.
7. **Every angle is a line.** If a surface breaks even slightly, as if an edge had been marked sharp, it gets a line: chamfers, recess rims, the step beside a lamp, both edges of a narrow band.
8. **Corners shaped like an L are rounded, and each by its own amount.** Lamp tips, fog recesses, grille openings, trim frames, plate recesses and tailgate folds turn in a corner that is neither sharp nor one long curve. Draw two runs that meet in a corner and let `trace` read the rounding from the photos. Never pull one curve around the corner and never use one radius for all.
9. **No loose ends.** A line meets another line, crosses the middle, closes, or fades out where a photo shows it. `live` lists every other end.

## Hunt for missing lines

`hunt` projects all drawn lines into every registered picture and numbers the strong edges that none of them explains. It also keeps the checklist.

~~~json
{"request": "paths.json", "images": {"P1": "photos/front.jpg"},
 "found": {"shoulder": ["Shoulder"], "hood_ribs": "none, looked at P1 P4 and film02"},
 "skip": {"P1": [[0, 900, 400, 1200]]}}
~~~

Look at each number once. A real line stays on the same place of the body in every picture. A reflection slides when the camera moves. Check doubtful ones against a second picture, then `snap` decides: clicks of a reflection do not meet in space and give CLICKS_DISAGREE. When only one picture shows a line, look for more pictures with [gather](gather.md) before giving up.

found uses: shoulder, beltline, side_crease, lower_crease, sill_crease, front_fender, rear_haunch, arch_flare, c_pillar, hood_ribs, hood_edge, brow, bumper_front, intake_frame, skid_front, gate_creases, lamp_shelf, bumper_rear, skid_rear, roof_edge, roof_rack, roof_end, glass_edge, material_border, small_angle. Put the finished found block into estimate.json.

## Snap to the pictures

`snap` moves lines onto measured edges in all pictures together and adds new lines from rough clicks. The clicks of two pictures need not be the same points. Points on the same line are enough.

~~~json
{"request": "paths.json", "hunt": "seen/report.json", "images": {"P1": "photos/front.jpg", "P2": "photos/rear.jpg"},
 "new": [{"id": "GateFold", "family": "rear_fold", "type": "hard_edge", "side": "across", "source": "three photos", "symmetric": true,
          "start_mm": [[1880, 480, 1150], [1900, 0, 1160], [1880, -480, 1150]], "clicks": {"P1": ["#4 0.1-0.9"], "P2": [[812, 455], [1250, 462]]}}],
 "lines": {"GateFold": {"edge": "step", "window_px": 4, "meets": "C_Tail", "plan": "GateBottom"}, "Door*": {"edge": "gap", "views": ["P1", "P2"]}}}
~~~

| Field | Meaning |
| --- | --- |
| edge | gap is a dark joint, step is any change in brightness |
| bright | above, below, outside or inside. Tells two close edges apart. |
| window_px | Search distance for a picture 1600 px wide. Keep it smaller than the distance to the next line. |
| control | Most control points allowed. Fewer are used when they fit. |
| meets, plan | For lines across the car. Pictures at eye level hardly show how far forward such a line lies. meets names the measured centre profile it crosses, or gives x in mm when a side photo shows the end directly, like the tip of a spoiler, plan a neighbour with the same curve from above. |
| keep_depth | For a door gap whose distance from the centre was already settled by the shoulder and crease it crosses. Only its position seen from the side is refined. |
| both_sides | Also use the far flank where it is visible |

Clicks: `"P1"` is the near side of the car, `"P1 far"` the far side. `"#4 0.1-0.9"` takes a part of number 4 from hunt.

Read the result: held_out_px is the error in a picture that was left out of the fit. Below 2 is good. other_edge lists pictures that followed something else. bends should be 0 or 1. TWO_VIEWS_ONLY and END_NOT_SEEN name what to search next. Open snap-1.jpg, yellow is the new line, red the old one.
