# Running the tools

**`python -B $T next JOB` says which of them comes next** and prepares its input. The rest of this page is for looking things up.

Start with `--compact` for console output. Read report.json when the short reply names an issue. For in-memory [OpenCV photo tools](photo-workflow.md), use the host Python API before and between panel edits.

## The road

| Stage | Command after car.py | Scope |
| --- | --- | --- |
| | next JOB | Looks at a job folder, says where it stands, what to run, what to read and when that stage is good enough. Prepares the input in JOB/next. Never overwrites what you changed. |
| 1 photos | gather gather.json seen | [Reference search](gather.md). Which views are missing, which doubts of other reports need a picture, and what to search. Repeat whenever something is unclear. |
| 1 photos | frames films.json stills | Sharp stills of every new viewpoint from walkaround, review and POV films, with contact sheets. |
| 2 draft | seed seed.json seed1 | [A neutral car](first-body.md) of the given size: every line, panel, gap and material, ready to be bent. |
| 2 draft | fit fit.json fit1 | [The neutral car bent onto the photos](first-body.md), and all cameras, from a few dozen named places. No line is drawn. Two minutes. |
| 2 draft | aim aim.json aimed | [Where each photo stood](aim.md). Camera and lens of all photos from five to twelve named places each, without any camera to start from. Finds swapped sides, misread clicks and cropped photos, and writes the start of trace.json. |
| 2 draft | trace trace.json traced | Solve all cameras and lines together from rough clicks. Runs meet in corners whose rounding is read from the photos. |
| 3 body | draw draw.json draw1 | [The outline and the lines of this car](draw.md), clicked on photos. The draft is bent to the outline, the lines are laid on it, and the panels between them found anew. No panel, node or depth is written. Clicks that cannot be right are named. Twenty seconds. |
| 3 body | desk open draw.json desk1 | [The drawing that stays switched on](desk.md). One click or one turn moves, and one or two seconds later the metal stands beside the photo. Mend lines here, never with whole runs. |
| 3 body | sketch draw1/live.json seen1 | [The faces between the lines](draw.md), beside the photos, in half a minute, no Blender. For a plan that did not come from draw.json. |
| 3 body | fill fill.json f1 | [Panels from lines](draw.md#later) for a plan whose lines were changed by hand. |
| 3 body | live live.json body | [CAD for agents](live.md). Body bound to its lines, changed by commands, answered with numbers and views.jpg. No approval needed. |
| 3 body | flow flow.json seen | [The net before subdivision](topology.md), every part apart and every gap open at its real width. Marks leaning squares, poles and points at a gap without a partner. No Blender. |
| 3 body | peek peek.json seen | [Why does it look wrong](loop.md). Sections through the skin with the lines that pass, and the net over a photo. Two seconds, no Blender. |
| 3 body | zoom zoom.json cuts | [Enlargements](strokes.md) with rulers in photo pixels, on request with the drawing in red and the built line in green. |
| 4 true | loops loops.json L1 | [Lines with few numbers](bench.md): openings, lamps and creases as sides and radii, fitted to all photos at once, meeting in their corners and lying on calm faces. Five minutes, no Blender. |
| 4 true | shots shots.json s1 | [The body through the photo cameras](loop.md), beside each photo, and the worst places cut out at the same size. Two to three minutes for ten photos. |
| 4 true | witness witness.json w1 | [Is it really there](witness.md). Every line of a finished body as a question to all photos: joint or not, how wide, how far beside the line. strips.jpg lays every joint flat, photo above model. outline.jpg shows where the car in the photo ends beside the model. Three minutes, no Blender. |
| 4 true | pull pull.json p1 | [Lines go where the photos saw them](witness.md): all lines, corners and cameras in one system, checked on photos that had no say. One to three minutes. |
| 4 true | plumb plumb.json p1 | [How deep does each line lie](witness.md#depth-of-lines). Sweeps every line in and out through all photos at once. Finds lines drawn at the wrong depth and creases drawn too short. One minute, no clicks. |
| 4 true | mirror mirror.json m1 | [What the paint mirrors](sheets.md#the-paint-is-a-mirror-mirror): the horizon in the photos says which way a face looks. The good curves go to surface.mirror. |
| 4 true | strength strength.json round1 | [Strong here, soft there](finish.md). Reads off the photos how hard every character line breaks the light along its way and writes the plan that does the same. |
| 4 true | converge converge.json c1 | [The whole loop by itself](loop.md): build, draw, measure, mend, build again. Keeps a round only if the body as a whole is better. One build and six minutes a round. |
| 4 true | outline outline.json rim1 | [The car cut out of every photo](settle.md), with the body as it stands drawn over it. Shows wrong cameras, wrong depths and missing bulges at one look. |
| 4 true | settle settle.json set1 | [Lines, cameras and metal correct each other](settle.md) until they agree with all photos and outlines. Writes the live file with the better lines. |
| 4 true | critique critique.json seen | [The loop](loop.md). Model against every photo: outline, sheets, lines, edges nobody drew, how hard each character line turns, parts. Names the stage, the worst places and whether the last change helped. |
| 4 true | gloss gloss.json light | [Reflections](gloss.md). Compares how light runs over the paint in the photos and over the model, panel by panel. |
| 4 true | stroke strokes.json drawn | [Lines from typed pixels](strokes.md) in two or more photos, no matching points. Gives each line as a calm rule and says how sure its depth is. |
| 4 true | joints joints.json corners | [Corners first](strokes.md). Corner points read in every photo and the edges between them solved together, pressed faces kept flat, hooks and false depth avoided. |
| 4 true | wire wire.json more | [Fast lines](wire.md). Two to four clicks in one photo give a whole line on the body. Proposes edges nobody drew yet. |
| 4 true | hunt hunt.json seen | [Character lines](lines.md). Numbers strong edges no drawn line explains and keeps the checklist of line types. |
| 4 true | partline marks.json part | [Lines of one part from its drawings](designs.md): bumper, lamp, grille. Shows every fold in colour and names clicks that lie beside the edge. |
| 5 faces | bench bench.json b1 | [A few panels alone](bench.md) beside the photos, with what is wrong there. About a minute. |
| 5 faces | suspect live.json metal1 | One half of settle: calm metal through all lines, and which lines it does not believe. Ten seconds. |
| 5 faces | adjust adjust.json round1 | The other half: all lines and cameras against all photos at once, with clicks along lines that were read again. |
| 5 faces | snap snap.json fitted | Pull lines onto the real edges in all pictures, simplest curve first, mirrored. Also starts new lines from rough clicks. |
| 5 faces | polish live.json round1 --minutes 40 [--tries tries.json] | [Round after round](polish.md). Judges the body, tries cures for the worst places side by side, keeps what helps. Go on from round1/best.json until finished is true. |
| 6 parts | parts parts.json car | [Parts](parts.md): wheels, lamps, grille, mirrors, handles, interior as real geometry on the body. |
| 7 opens | structure structure.json out | [How the parts meet and move](structure.md). Cuts through every joint, hinges of doors, hood and tailgate, what they hit on the way, inner panels and door frames. Two to three minutes, no Blender. |
| 8 hand over | asset asset.json out | [Hand over](asset.md): doors, bonnet and gate on hinges, UVs, several densities, glb, fbx, usd. |

## A mesh shaped by hand

For a panel or a body you build yourself with [Study](mesh-study.md) or in Blender. These need no plan.

| Command | Use |
| --- | --- |
| references list.json photos --compact | [Reference selection](shape.md#collect-and-select), source tracking, missing angles, optional map subsets and verified reuse. Add `--fetch` only for named public Commons files. |
| mark rough.json marks --compact | [Image-only edges](shape.md#freeze-the-drawing) for review before comparing models. Keep the original corners when uncertain. |
| shape pass.json q2 --previous q1 --compact | [Exterior study](shape.md) from authored rails, saved geometry or live sheets. Use `--blend car.blend` for a native asset. Optional [joint checks](shape-joints.md). |
| shape given.json q2 --blend Body.blend --sheet --previous q1 --compact | [Single OpenCV sheet](image-review.md) for fixed views, mask differences, part changes, axial depth and paired defect crops. Omit `--previous` for the first sheet. |
| live body.json q2 --cage-only --previous q1 | Same control solve without Blender, evaluated checks or render. A preview stays provisional. |
| cues selection.json views --compact | [Scan, infer or query](cues.md). Read one contact sheet or a short answer from a saved view. Optional estimators use local weights. |
| relief check.json section --compact | [Recess or raised feature](relief.md). Compare master surfaces, registered ties, local reflections or map profiles. |
| atlas "wheel arch" --compact | Search [one illustrated case](atlas/index.md) by an English or Korean part name. Local PNG and open OBJ patch. No job folder. |
| audit pass.json check --blend car.blend | [Check selected saved meshes](production.md#inspect-a-saved-scene) for coincident controls, tiny evaluated triangles and optional UV problems. |
| focus view.json check --blend model.blend | [One authored mesh or assembly](artist.md), source wire, evaluated form, stripes and optional photo overlay. Reuse focus.npz for other views. |
| infer propose.json proposed | [Transfer observed sections or place openings](infer.md). Add blend to see separate editable guides. |
| delta comparison.json difference | [Skin comparison](production.md) on a fixed orthographic grid with an offline viewer. |
| study quarter-test | Reproducible synthetic case, from the original four rails to Blender and reimported LODs. Inspect comparison/compare.html, retain/Live.blend and guides/Proposals.blend. |
| design design.json out [--blend Draft.blend] | [Read the car](design.md): proportions, volumes, purpose of each line, form of each panel. Finds lines that miss each other in depth. |
| panel checks.json out --blend master.blend --hints | Cage, stack, cross-section envelope, symmetry, gap, offset and flush checks. |
| sections comb.json out --blend master.blend --hints | Two fitting spans and optional 3D curvature combs. |
| catalog pick.json out --blend source.blend | Empty object {} inventories the scene. For a mesh, specify object and near_mm, vertices or selected IDs. |
| place move.json out --blend source.blend --hints --trial | Report explicit cage adjustments, draw original-scale 3D arrows and write a passed candidate. |
| align edges.json out --blend source.blend --trial | Match existing open quad-strip counts without infill. |
| organize groups.json out --blend source.blend --trial | Group an explicit set of local, unanimated objects in a new file. |
| ortho sheets.pdf intake | [Design sheets](ortho.md). Also accepts one image or a local folder. Select figures and identify datums in ortho.json. |
| ortho intake/ortho.json out | Register axes and scales, test independent dimensions and generate drawing windows, stations and a spatial preview. Use --previous with an earlier ortho output folder. |
| drawings drawings.json out | Triangulate physical crossings at given stations, challenge mirrored and withheld observations, then build and check Blender curves. See [registered drawings](drawings.md). |
| doctor | Check executable and host packages. |

The tools of the earlier routes, with an approved line drawing, a cut at the end and measured test cases, are in [tools of the earlier routes](tools-earlier.md). They still work and nothing on the road needs them.

## What they have in common

Tested on Windows, Blender 5.3.1, Python 3.14, NumPy 2.4, SciPy 1.17 and OpenCV 4.13. Host Python 3.11+ is recommended. Native scripts use Blender's own NumPy. Photo processing runs in host Python. No add-on, cloud key or network is required. Use an existing working installation, or isolate host dependencies in a project environment.

Use a new output directory each time except for iterate, which manages numbered revisions in a dedicated directory. Use `--blender <absolute executable>` or BLENDER_EXE if needed. The wrapper starts Blender in a clean background process with automatic scripts disabled. Simple parameter drivers are embedded in the cut demo. Keep the saved original. Files containing linked external assets should be tested again at their delivery path.

The last stdout line is JSON. Read result.json and the linked report.json, audit.json or Guides.quality.json. Exit 0 is PASS, INFO or ESTIMATE (a saved surface with listed assumptions), 2 indicates REVIEW or FAIL, 1 indicates a technical error. Invalid CLI arguments can also exit 2 before a result exists. Require an explicit status. An absent trial file is expected for a blocked job. Calling the low-level .py files directly bypasses wrapper exit handling. Never upload a review folder automatically because it includes embedded copies of input photographs.

A preview picture is rendered in a separate process. If the graphics driver fails, the guides and measurements are kept and result.json carries a preview note.

Each working folder holds one vehicle. The wrapper keeps .car-budget.json next to the output folders and counts failed camera solves and drafts. A photos run past the limit returns DRAFT_FIRST or SOLVE_LIMIT without starting the solver.
