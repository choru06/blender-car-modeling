# The loop

Compare the same photos with identical registered pixels, camera definitions, limits and measurement protocol. `before` from an older report without these identities requires a fresh baseline. A changed test, lost metric or changed reference mask cannot yield a keep recommendation. Duplicate shots and unusable frames stop before rendering. Use `major` to name important line patterns that must match an edge. An unobserved stage remains open. A body-only result cannot certify the parts stage. Reserve independent photos outside fitting and inspect the result of the actual shot.

Solved cameras are the ruler of the whole project, from the first line to the last screw. `critique` puts the model back into every photo and says what is most wrong. Run it after every change, whatever was changed.

~~~powershell
python -B $T critique critique.json seen7
~~~

~~~json
{"body": "body7", "cameras": "traced/request.json", "images": "traced/request.json", "before": "seen6/report.json",
 "car": "car7/Car.blend", "true_mm": {"length": 4300, "width": 1800}, "limits": {"outline_mm": 8}}
~~~

Without car it takes under a minute and judges the body. With car it renders the finished picture too and judges the parts.

true_mm is the size from the data sheet, width without mirrors. A body more than 0.8 percent off comes before everything else: photos alone can agree with each other and still be a little short.

A panel belongs to a zone (roof, bonnet, screen, nose, tail, side) by its name, for instance Roof* or Door*. Any other name gets its zone from where the panel lies. "zones": {"bonnet": "Lid*"} says it yourself.

## Stages

A stage is open only when the one before holds. finished stays false until all hold.

| Stage | Compared | Usual cause when it fails |
| --- | --- | --- |
| outline | Rim of the car in the photo and rim of the model, mm by zone | proportions, a camera, a line at the wrong depth. What is not built yet (mirror, rack) shows here too |
| sheets | The model in the light of that photo, grey levels by panel | two surfaces in one sheet, a line at the wrong depth, a crease missing |
| lines | Distance of every line to the edge in the photos, how far it wanders from its own calm rule, every edge nobody drew, and how hard each character line breaks the light | drawn on another edge, or bent afterwards: look with `zoom` |
| parts | Tone and colour of each part | material, depth behind the glass, a part that is missing |

## The ledger of edges

What nobody drew cannot be found by looking at the drawing. So `critique` goes the other way: it takes all clear edges out of the photos, strikes out what the model explains, and carries the rest over to the other photos. An edge that sits in the same place of the car from two viewpoints belongs to the car. One that moves is a reflection. missing in the report and missing.jpg list the first kind with length, panel, photos and points in mm. Each needs one of three answers: draw it (`stroke` or `wire`), build the part it belongs to, or say what you see in the photo that makes it neither. Do not go to parts with open entries longer than 120 mm that three photos show.

## How strong is a character line

creases in the report compares the jump of brightness across every fold in the photos with the same jump on the model, in the light of each photo. model_deg is how far the skin turns there now (+ ridge, - valley), lacks_deg what is missing, unsure_deg how sure that is, pieces the same every 110 mm. half_width_mm tells crisp from soft: up to 4 is crisp, 11 and more is a soft roll.

- When the reading is reliable and more than 6 degrees off, set `turn_deg` in `folds` to one number or a list from start to end (model_deg + lacks_deg of the pieces). Use signed samples on their own, or nonnegative magnitudes with `turn_kind` set to `ridge` or `hollow`. Keep the sign of every sample when a profile changes direction. See [live](live.md).
- The photo shows a clear line and lacks_deg says nothing: up, then down again within 40 mm is a pressed step, use step_mm.
- Four photos or fewer, or a line between narrow bands: look at it yourself. The number is a hint there.

## Why does it look wrong

~~~json
{"body": "body7", "cameras": "traced/request.json",
 "cuts": [{"across": "y", "at_mm": 560, "box": [1820, 480, 2060, 790]}],
 "nets": [{"photo": "P3", "box": [960, 560, 1300, 830], "scale": 3.5}]}
~~~

`flow flow.json seen` shows the net before subdivision with the gaps open, see [topology](topology.md). Always judge how the squares run there.

`peek peek.json seen` takes two seconds. A cut shows the section of the finished skin with every line that passes it: a gutter, a belly between two lines, a line at the wrong depth. A net shows the squares over the shaded skin from a solved photo: rows that crowd at a sharp corner, a panel that folds over. Crowded rows mean the layout is wrong there, not the shape: let the border between two panels meet a line squarely instead of running into its end.

## Round after round by itself: converge

~~~powershell
python -B $T converge converge.json c1
~~~

~~~json
{"plan": "live.json", "cameras": "request.json", "images": "request.json", "rounds": 4, "minutes": 240,
 "body": "body8", "pull": {"kinds": {"BeltUp": "none"}}, "paint": [0.32, 0.36, 0.42]}
~~~

What would otherwise be ten commands and a good memory is one. It builds the plan (or takes the finished body), draws it from every photo camera, asks `witness`, `strength` and `structure`, lets `pull` move lines, cameras and outlines and `strength` turn the creases, builds that, and measures again with the same tools. **A round stays only if the body as a whole is better.** Nearer lines are not bought with a wobbly sheet, a broken rule or a door that no longer opens, and what is no gain is thrown away. A plan that does not build is tried again half the way.

- **The polygons stay.** Every round lays the net of the best body on the moved lines, see net in [live](live.md). What changes from round to round is the shape, not the layout.
- **Only a part that came out badly gets other squares.** When neither lines nor creases help any more the step `squares` lays every part anew whose metal folded or waved, `lay` (2) times in other sizes and without photos, and then gives each part the net on which it came out calmest. Ask for it alone with `"moves": [["squares"]]`.
- **What broke goes back, the rest is kept.** If the lines came nearer but the metal broke in a few places, the lines there return to where the body was whole, over 40 cm they go over into the new ones, and it is built once more. Such a round is called 1-mended.
- **What came nearer is kept, the rest goes back.** A round that is not better as a whole mostly holds five lines that are and three that are not. Each line is judged by its own photos, before and after: those that came nearer by 0.7 mm or more go into the plan that stood, everything else stays as it was, a corner that both share stays where the staying line has it, and lines nobody can measure follow. Creases are sifted the same way by their turn. This is built and judged like any other round and is called 1-sifted, with the lines it took under did. Round creases count like any other line, and a panel in which bowls left less of a hollow keeps them.
- **The same plan gives the same car.** car.py starts every tool with one seed, so sets are gone through in the same order each time. Without it two builds of one plan differed by 9 mm where a pane, a pillar and a spoiler meet, one roof was calm and the next one wavy, and nobody could say what a change had done. If you call a script yourself, set PYTHONHASHSEED=0.
- **A plan that comes out of pull closes.** Two lines that cross in a corner and have been moved apart each give way by half, a line that passes one corner and ends in the next one 12 mm on counts as passing. A round that cannot be built is a round lost.
- **A narrow panel gets its crown.** Where stands of witness runs along a pillar or a strip, the plan gets a middle line there, see ridges in [live](live.md). did names it. Set `"ridges":false` to skip adding crowns. A local repair blends existing crowns and rim constraints back toward their previous positions and drops a new crown at the defect.
- **A crease keeps its direction.** Both sifting and repair resolve the last matching fold rule. They copy the turn and its direction together, leaving the shared pattern and other lines alone. Fold keys use shell patterns. For a line named `Edge[1]`, the literal key is `Edge[[]1]`. Write `[*]` for a literal star and `[?]` for a literal question mark.

### How a round earns its place

The full score and the score on the original observations must both improve by at least 3 percent. The second comparison retains the original weights. Extra visible lines cannot dilute unchanged errors. A zero score tied with zero stays put. With no baseline measurements, establish a new baseline first.

Compare the same joints, edges, soft crease intervals, strength stations, recorded views and opening checks. A missing reading, fewer supporting photos for a joint or turn, or a new blocking issue disqualifies the candidate. A defect on another panel or at least 60 mm from the old location counts as new, even if the total falls. The loop also rejects a local increase larger than one score unit (1.5 mm for a joint, 3 mm for a ledge or photo outline, 6 mm for a soft crease, 6 degrees for a turn). Review the reason in `rounds.json`. An accepted round can still have unresolved issues.

Strength sections start at the beginning of each line and span `strength.piece_mm` (default 110 mm). A line growing from 300 to 304 mm moves the last centre from 260 to 262 mm. Both readings belong to the section starting at 220 mm. A missing interior section still blocks the round.

For each measured section, keep the original independent photo pairs in `view_pairs`. Each pair needs four shared stations with enough angular separation. An empty pair list gives that section no vote in the score or in sifting. `TURN_HELD` and `TURN_UNSEEN` leave the line out of the turn score and keep the retained result open for review. See `brief.left` and the strength report.

### Reading and resuming a run

- report.json, rounds: every round with joints_mm, joints_far_mm (the worst tenth), edges_mm (ledges and bevels), creases_mm (shoulder, haunch: round creases, where three photos name one place), lines_avg_mm (all of them, no line counting more than 12 mm, so that one door gap that comes 6 mm nearer is heard), outline_mm, crease_deg, bad_faces, whether everything opens, kept or not, and why. Show this table to the user as it is.
- best/live.json and best/cameras.json: go on from here. best.body in the report is the body.
- pictures/pairs.jpg and close.jpg: photo, first body, best body, and the places the photos like least, cut out at the same size. **Open them.** Numbers say how far, pictures say what.
- One round takes as long as one build and about six minutes more. It may run while you sleep. With body the first build is saved.
- Resume a run with `{"from":"c1","images":"request.json"}`. Keep the earlier run and its inputs available. By default the loop follows the plan path in `c1/best.json`. To use an edited copy, also supply `"plan":"c1/best/live.json"`.
- The `plan_sources` entry in `best.json` records paths and content hashes for the plan and its inputs, including drawings, surface constraints, reused nets and paint references. A changed path or file, or an older checkpoint without these hashes, triggers a fresh build and measurements in `round0`, even with `"rounds":0`. Its `why` entry records the rebuild.
- The plan, camera and photo inputs must stay consistent during each build. A change invalidates that trial. Resume from the last valid checkpoint once the source files are stable. Custom layout paths follow the plan to `best/live.json`. A bundled layout such as `hatch` keeps its name.
- With unchanged build inputs, the loop checks photo and camera files, drawing mode, measurement settings, body files, reports and rendered views against `observations.json`. Missing or changed observations trigger fresh measurements on the retained body. Use `cameras` to supply a revised measurement camera file. Start a new run after editing the body itself.
- For a short trial use `"rounds":1,"pictures":false`. The latter omits the render evidence and pictures. Read `rounds.json`. Re-enable pictures for review. With `"rounds":0`, inspect the starting state only. The minute budget checks whether to start another attempt, including a half step or repair. It never interrupts a running build.
- `BEST_BLOCKED` means the retained body has a blocking issue. `BEST_UNRESOLVED` points to outstanding local checks. `NO_HELD_VIEW` means the pull lacked an independent comparison. Inspect another angle. `--compact` shows the retained round, key measurements and two leading concerns. This command always reports `finished=false`.
- never_read in the report names the lines no round has read. Do these by hand first: large cuts with `zoom`, `stroke`, a true width in gaps. Then start again.
- NOTHING_BETTER, or left over things that stay where they are from round to round: moving lines does not help there. A line is missing, a corner is drawn on the wrong edge, a step is drawn as a crease. Look, draw it right, start converge again. The loop does the patience, you do the seeing.

`shots shots.json s1` makes the pictures alone: the finished body through the photo cameras, pairs.jpg, close.jpg with "close": [["gate", "P13", [1940, 0, 1120], 420]] (name, photo, place in mm, half the width) or "worst": "w1", and with "before": "s0" three columns instead of two. With "car": "car7", a folder of `parts` made on this body, the whole car stands there with wheels, lamps and glass. **That is the picture to show the user**, and the one in which big things show that no number names: a roof with two humps, a guard in the wrong tone. "scene": "road" puts the car where most photos are taken: a grey sky, one thin dark row of trees, a field and the road. The trees are a dead straight line, so where it wriggles on the metal the metal does. Studio light forgives such a face.

## One round

1. Read stage, verdict and first. Open next.jpg: each row is one place, photo left, model right.
2. Name the cause in one sentence before touching anything. Compare with the photo at full size.
3. Change lines, sheets or parts. Run the build, then `critique` with before.
4. verdict: keep, undo, or better in sum but worse in one thing. Undo means undo. Do not stack a second change on one that did not help.
5. After about five rounds render the whole car beside the photos and look at it as the user would. Numbers miss what everybody sees.

Numbers of different kinds are weighed by what they have to reach, so 1 mm of outline and 1 grey level are not mixed up.
