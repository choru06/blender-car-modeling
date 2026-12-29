# Running the tools

For in-memory [OpenCV photo tools](photo-workflow.md), use the host Python API before and between panel edits.

Start with `--compact` for console output. Read report.json when the short reply names an issue. Use the native tools below independently. No step requires running the example first.

| Command | Use |
|---|---|
| `references list.json photos --compact` | [Reference selection](shape.md#collect-and-select), source tracking, missing angles, optional map subsets and verified reuse. Add `--fetch` only for named public Commons files. |
| `mark rough.json marks --compact` | [Image-only edges](shape.md#freeze-the-drawing) for review before comparing models. Keep the original corners when uncertain. |
| `shape pass.json q2 --previous q1 --compact` | [Exterior study](shape.md) from authored rails, saved geometry or live sheets. Use `--blend car.blend` for a native asset. Optional [joint checks](shape-joints.md). |
| `shape given.json q2 --blend Body.blend --sheet --previous q1 --compact` | [Single OpenCV sheet](image-review.md) for fixed views, mask differences, part changes, axial depth and paired defect crops. Omit `--previous` for the first sheet. |
| `cues selection.json views --compact` | [Scan, infer or query](cues.md). Read one contact sheet or a short answer from a saved view. Optional estimators use local weights. |
| `relief check.json section --compact` | [Recess or raised feature](relief.md). Compare master surfaces, registered ties, local reflections or map profiles. |
| `atlas "wheel arch" --compact` | Search [one illustrated case](atlas/index.md) by an English or Korean part name. Local PNG and open OBJ patch. No job folder. |
| `audit pass.json check --blend car.blend` | [Check selected saved meshes](production.md#inspect-a-saved-scene) for coincident controls, tiny evaluated triangles and optional UV problems. |
| `focus view.json check --blend model.blend` | [One authored mesh or assembly](artist.md), source wire, evaluated form, stripes and optional photo overlay. Reuse focus.npz for other views. |
| `infer propose.json proposed` | [Transfer observed sections or place openings](infer.md). Add blend to see separate editable guides. |
| `live body.json q2 --cage-only --previous q1` | Same control solve without Blender, evaluated checks or render. A preview stays provisional. |
| `delta comparison.json difference` | [Skin comparison](production.md) on a fixed orthographic grid with an offline viewer. |
| `study quarter-test` | Reproducible synthetic case, from the original four rails to Blender and reimported LODs. Inspect comparison/compare.html, retain/Live.blend and guides/Proposals.blend. |

Tested on Windows, Blender 5.3.1, Python 3.14, NumPy 2.4, SciPy 1.17 and OpenCV 4.13. Host Python 3.11+ is recommended. Native scripts use Blender's own NumPy. Photo processing runs in host Python. No add-on, cloud key or network is required. Use an existing working installation, or isolate host dependencies in a project environment.

~~~powershell
$S = "$HOME/.codex/skills/blender-car-modeling"
$T = "$S/scripts/car.py"
$R = "$S/references"
python -B $T doctor
python -B $T iterate "$R/iterate.json" ./survey-runs
python -B $T ortho "$R/ortho.json" ./registered-sheets
python -B $T drawings "$R/drawings.json" ./traced
python -B $T edgecheck "$R/edgecheck.json" ./scores --blend ./traced/Guides.blend --controls ./traced/controls.json
python -B $T photos "$S/assets/fixture/case.json" ./demo
python -B $T recheck ./demo/controls.json ./recheck --blend ./demo/Guides.blend
python -B $T loft "$R/loft.json" ./panel-study --trial
python -B $T library ./node-library
python -B $T cutcheck "$R/cut.json" ./inspect --blend "$S/assets/PanelDemo.blend"
python -B $T cutcheck "$R/compound.json" ./dual --blend "$S/assets/CompoundDemo.blend"
python -B $T panel "$R/shading.json" ./normals --blend "$S/assets/PanelDemo.blend" --hints
~~~

Use a new output directory each time except for iterate, which manages numbered revisions in a dedicated directory. Use `--blender <absolute executable>` or BLENDER_EXE if needed. The wrapper starts Blender in a clean background process with automatic scripts disabled. Simple parameter drivers are embedded in the cut demo. Keep the saved original. Files containing linked external assets should be tested again at their delivery path.

| Command after car.py | Scope |
| --- | --- |
| doctor | Check executable and host packages. |
| start pictures intake | Index photos, detect print borders and repeated shots, rank axle candidates and prepare inputs. Preserve IDs with --previous old/lineplan.json. |
| gather gather.json seen | [Reference search](gather.md). Which views are missing, which doubts of other reports need a picture, and what to search. Repeat whenever something is unclear. |
| frames films.json stills | Sharp stills of every new viewpoint from walkaround, review and POV films, with contact sheets. |
| hunt hunt.json seen | [Character lines](lines.md). Numbers strong edges no drawn line explains and keeps the checklist of line types. |
| aim aim.json aimed | [Where each photo stood](aim.md). Camera and lens of all photos from five to twelve named places each, without any camera to start from. Finds swapped sides, misread clicks and cropped photos, and writes the start of trace.json. |
| trace trace.json traced | Solve all cameras and lines together from rough clicks. Runs meet in corners whose rounding is read from the photos. |
| wire wire.json more | [Fast lines](wire.md). Two to four clicks in one photo give a whole line on the body. Proposes edges nobody drew yet. |
| zoom zoom.json cuts | [Enlargements](strokes.md) with rulers in photo pixels, on request with the drawing in red and the built line in green. |
| partline marks.json part | [Lines of one part from its drawings](designs.md): bumper, lamp, grille. Shows every fold in colour and names clicks that lie beside the edge. |
| stroke strokes.json drawn | [Lines from typed pixels](strokes.md) in two or more photos, no matching points. Gives each line as a calm rule and says how sure its depth is. |
| joints joints.json corners | [Corners first](strokes.md). Corner points read in every photo and the edges between them solved together, pressed faces kept flat, hooks and false depth avoided. |
| flow flow.json seen | [The net before subdivision](topology.md), every part apart and every gap open at its real width. Marks leaning squares, poles and points at a gap without a partner. No Blender. |
| peek peek.json seen | [Why does it look wrong](loop.md). Sections through the skin with the lines that pass, and the net over a photo. Two seconds, no Blender. |
| outline outline.json rim1 | [The car cut out of every photo](settle.md), with the body as it stands drawn over it. Shows wrong cameras, wrong depths and missing bulges at one look. |
| settle settle.json set1 | [Lines, cameras and metal correct each other](settle.md) until they agree with all photos and outlines. Writes the live file with the better lines. |
| suspect live.json metal1 | One half of settle: calm metal through all lines, and which lines it does not believe. Ten seconds. |
| adjust adjust.json round1 | The other half: all lines and cameras against all photos at once, with clicks along lines that were read again. |
| critique critique.json seen | [The loop](loop.md). Model against every photo: outline, sheets, lines, edges nobody drew, how hard each character line turns, parts. Names the stage, the worst places and whether the last change helped. |
| strength strength.json round1 | [Strong here, soft there](finish.md). Reads off the photos how hard every character line breaks the light along its way and writes the plan that does the same. |
| parts parts.json car | [Parts](parts.md): wheels, lamps, grille, mirrors, handles, interior as real geometry on the body. |
| witness witness.json w1 | [Is it really there](witness.md). Every line of a finished body as a question to all photos: joint or not, how wide, how far beside the line. strips.jpg lays every joint flat, photo above model. outline.jpg shows where the car in the photo ends beside the model. Three minutes, no Blender. |
| plumb plumb.json p1 | [How deep does each line lie](witness.md#depth-of-lines). Sweeps every line in and out through all photos at once. Finds lines drawn at the wrong depth and creases drawn too short. One minute, no clicks. |
| mirror mirror.json m1 | [What the paint mirrors](sheets.md#the-paint-is-a-mirror-mirror): the horizon in the photos says which way a face looks. The good curves go to surface.mirror. |
| pull pull.json p1 | [Lines go where the photos saw them](witness.md): all lines, corners and cameras in one system, checked on photos that had no say. One to three minutes. |
| loops loops.json L1 | [Lines with few numbers](bench.md): openings, lamps and creases as sides and radii, fitted to all photos at once, meeting in their corners and lying on calm faces. Five minutes, no Blender. |
| bench bench.json b1 | [A few panels alone](bench.md) beside the photos, with what is wrong there. About a minute. |
| shots shots.json s1 | [The body through the photo cameras](loop.md), beside each photo, and the worst places cut out at the same size. Two to three minutes for ten photos. |
| converge converge.json c1 | [The whole loop by itself](loop.md): build, draw, measure, mend, build again. Keeps a round only if the body as a whole is better. One build and six minutes a round. |
| structure structure.json out | [How the parts meet and move](structure.md). Cuts through every joint, hinges of doors, hood and tailgate, what they hit on the way, inner panels and door frames. Two to three minutes, no Blender. |
| asset asset.json out | [Hand over](asset.md): doors, bonnet and gate on hinges, UVs, several densities, glb, fbx, usd. |
| gloss gloss.json light | [Reflections](gloss.md). Compares how light runs over the paint in the photos and over the model, panel by panel. |
| live live.json body | [CAD for agents](live.md). Body bound to its lines, changed by commands, answered with numbers and views.jpg. No approval needed. |
| polish live.json round1 --minutes 40 [--tries tries.json] | [Round after round](polish.md). Judges the body, tries cures for the worst places side by side, keeps what helps. Go on from round1/best.json until finished is true. |
| snap snap.json fitted | Pull lines onto the real edges in all pictures, simplest curve first, mirrored. Also starts new lines from rough clicks. |
| iterate intake/project.json runs | [Default survey](first-pass.md). Prepare survey.json once, then repeat after each set of changes. Reuses unchanged results and returns three priority groups. |
| handoff runs/r00001 local | Package a hash-checked draft, offline review and CSV tables in Line-review.zip. Keeps the original review status. Contains photos. Never publish this archive with the skill. |
| preflight case.json out | Check exterior input structure, physical sides, dimensions, image identity and part conflicts before fitting. |
| firstpass case.json out --request survey.json | Initial spatial landmarks and curves. Optional --registration audit.json or rimhint report.json, --previous old/overview.json. |
| ortho sheets.pdf intake | [Design sheets](ortho.md). Also accepts one image or a local folder. Select figures and identify datums in ortho.json. |
| ortho intake/ortho.json out | Register axes and scales, test independent dimensions and generate drawing windows, stations and a spatial preview. Use --previous with an earlier ortho output folder. |
| corners profiles.json out | [Corner profiles](corner-review.md) with independent measurements, or confirmed gap scanning using --registration pose/audit.json. |
| spotcheck held.json out --blend Draft.blend | Reopen the actual curves and rank residuals per view and side. Use --previous old/report.json for frozen comparisons. |
| clicks case.json out | Enlarge every click from a case or spotcheck set, suspects first. Also runs inside iterate. |
| estimate estimate.json out | [Whole-vehicle checkpoint with disclosed estimates](estimate.md). Blocks on defects, otherwise writes ask-user.txt. Use --previous old/overview.json to compare revisions. |
| network rows.json out --blend Draft.blend | [Dry run of the patch layout](shell.md) from a few named rows. Finds missing spans, proposes shell.json. No surface. |
| seams seams.json out --blend Body.blend --trial | Lay approved parting lines on the finished body and prepare cut.json. Cuts nothing. |
| design design.json out [--blend Draft.blend] | [Read the car](design.md): proportions, volumes, purpose of each line, form of each panel. Finds lines that miss each other in depth. |
| cage cage.json out --blend Approved.blend --trial | [Polygon cage](cage.md) from the approved lines, first with all lines sharp, then with the real folds. Pictures of the cage and of every small blemish. |
| shell body.json out --blend Approved.blend --trial | [One continuous uncut body](shell.md) from the approved curves, with mirror, arches, interior sections and held curves. |
| rimhint seed.json out | Measure actual cap and rim candidates, perturb inputs and diagnose systematic discrepancies. Use --previous prior/report.json to reuse unchanged per-view fits. |
| draft lineplan.json out --request paths.json | Build an unapproved spatial first pass or inspect an existing line-only file. Use --previous prior/overview.json to compare revisions. |
| seamfit case.json out --registration pose/audit.json --request paths.json --hints | Compare provisional 3D adjustments against independently held photos. |
| lines lineplan.json out --blend Guides.blend --controls controls.json | Check vehicle-wide boundaries, physical edge sections and the actual native curves. Show review.html and wait for the user's decision. |
| confirm decision.json out | Record only the actual user approval after an eligible review. See [agent workflow](workflow.md). |
| bodycheck checks.json out --blend Master.blend | Test the continuous master, control cage, projections, intervening sections and guide contact. |
| bodyfit checks.json out --blend Master.blend --hints --trial | Test bounded changes of broad shape after confirmation. Requires independent depth checks. |
| drawings drawings.json out | Triangulate physical crossings at given stations, challenge mirrored and withheld observations, then build and check Blender curves. See [registered drawings](drawings.md). |
| edgecheck edgecheck.json out --blend Guides.blend --controls controls.json | After freezing a reconstruction, compare the evaluated 3D guides with the unique open edges of a known GLB at the same stations. |
| assemble groups.json out | Restore registered local datums and combine accepted drawing sets into a fresh 3D guide file. Include edge scores during reference validation. |
| photos case.json out | Camera checks, optional 3D rails, Blender verification, review.html and audit.json. Add --analysis-only to defer Blender. A calibration-only project omits rails. |
| measure case.json out --registration pass/audit.json --request new.json | Triangulate provisional points and predict image search positions. Optionally measure cross sections. |
| wheel spec.json out | Separate nominal 3D wheel references. |
| rails controls.json out | Measured drawings or existing 3D landmarks. Includes unverified diagnostics and hidden ribbon cages. |
| recheck controls.json out --blend Guides.blend --hints | Inspect saved world-space guides against controls, opposite side, cameras and SubD strips. |
| catalog pick.json out --blend source.blend | Empty object {} inventories the scene. For a mesh, specify object and near_mm, vertices or selected IDs. |
| place move.json out --blend source.blend --hints --trial | Report explicit cage adjustments, draw original-scale 3D arrows and write a passed candidate. |
| align edges.json out --blend source.blend --trial | Match existing open quad-strip counts without infill. |
| loft patch.json out --trial | Fit a candidate patch to world-space guides and cross sections. With --blend Guides.blend also provide --controls controls.json for generated guides. |
| panel checks.json out --blend master.blend --hints | Cage, stack, cross-section envelope, symmetry, gap, offset and flush checks. |
| sections comb.json out --blend master.blend --hints | Two fitting spans and optional 3D curvature combs. |
| cut split.json out --blend master.blend --trial | Final procedural split. Refuses a premature or failed result. |
| dress cut.json out --blend cut/Trial.blend --trial | [Glass, lenses with housings, seals and roof mouldings](dress.md) from the audited cut, which stays unchanged. |
| cutcheck split.json out --blend live.blend | Recalculate the cut using edited controls. |
| library out | Generate six Blender node assets in VehicleNodes.blend. |
| organize groups.json out --blend source.blend --trial | Group an explicit set of local, unanimated objects in a new file. |
| occupant person.json out --blend cabin.blend --hints | Mock-up reach, space and sight checks. |

The last stdout line is JSON. Read result.json and the linked report.json, audit.json or Guides.quality.json. Exit 0 is PASS, INFO or ESTIMATE (a saved surface with listed assumptions), 2 indicates REVIEW or FAIL, 1 indicates a technical error. Invalid CLI arguments can also exit 2 before a result exists. Require an explicit status. An absent trial file is expected for a blocked job. Calling the low-level .py files directly bypasses wrapper exit handling. Never upload a review folder automatically because it includes embedded copies of input photographs.

A preview picture is rendered in a separate process. If the graphics driver fails, the guides and measurements are kept and result.json carries a preview note.

Each working folder holds one vehicle. The wrapper keeps .car-budget.json next to the output folders and counts failed camera solves and drafts. A photos run past the limit returns DRAFT_FIRST or SOLVE_LIMIT without starting the solver.

## Reusable inputs

For a more curved test use references/compound.json with assets/fixture/compound.blend as the uncut source. Use the same spec with assets/CompoundDemo.blend to check the two independent live cuts. Change Gap forward or Gap rear on Panel Controls in a separate working copy. The 121 wall sections per cut are checked separately, followed by a whole-output topology and shading inspection. The bundled library marks its node groups as version 2.7. When cut meets a scene with an earlier version, it renames those groups and leaves the panels that use them as they are. Do not silently overwrite existing user node groups.

Use the paired fixtures under assets/fixture. Supply base.blend to place or panel, open.blend to align, cabin.blend to occupant, and shell.blend to cut. The corresponding specs are named after their commands. Use assets/PanelDemo.blend for cutcheck and references/shading.json for the standalone panel normal audit. The six Geometry Nodes assets in assets/VehicleNodes.blend can also be generated with library. The synthetic drawings use assets/plates. Keep assets/validation out of the recovery workspace until scoring.

The fixture under assets/fixture contains synthetic reference images, no commercial model. references/458.json and wheel0/2.json contain historic example measurements with estimated wheel offsets. The images are intentionally not bundled. references/rails.json includes old estimated spatial controls and is a **negative** control for independent verification. references/interior.json is synthetic. Other JSON examples refer to named test meshes or a local study file. Replace dimensions, thresholds and object names.

## Registered 3D benchmark

Isolate the car and use the same datum and ppm in both runs. First create an orthographic drawing set. Keep the original mesh and depth archive out of the reconstruction workspace. For final scoring only, sample the candidate in the same world frame. Use --frame 6 3 2.5 for larger vehicles and --include with explicit object names to avoid lights, floors or helper geometry. --auto-center makes the result relative only. Normalized front and rear maps share image axes. They are independent depth casts with a common alignment, so their mask overlap is not two independent shape tests.

~~~powershell
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P "$S/scripts/project.py" -- --model input.glb --front y --out original.npz
python "$S/scripts/drawing.py" --maps original.npz --out plans
blender -b --factory-startup --disable-autoexec trial.blend --python-exit-code 1 -P "$S/scripts/project.py" -- --out trial.npz
python "$S/scripts/score.py" original.npz trial.npz comparison
~~~

Depth residuals are first-hit differences and can switch physical parts at occlusions. Inspect the per-station errors and both sides. Overall IoU can hide local mistakes. The exported views.json sidecar contains the calibrated projection matrices in the normalized world coordinates. Use --exclude StudioFloor to omit a named studio floor. For a negative direction use --front=-x or --front=-y. The default is -x.
