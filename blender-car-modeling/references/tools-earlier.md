# Tools of the earlier routes

Kept because old jobs use them and because they measure things in their own way. **A new car takes [the road](tools.md#the-road).** What runs here starts from [lines somebody approves](workflow.md), lofts or shells a body over them and [cuts it at the end](frozen.md).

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

| Command after car.py | Scope |
| --- | --- |
| start pictures intake | Index photos, detect print borders and repeated shots, rank axle candidates and prepare inputs. Preserve IDs with --previous old/lineplan.json. |
| iterate intake/project.json runs | [Default survey](first-pass.md). Prepare survey.json once, then repeat after each set of changes. Reuses unchanged results and returns three priority groups. |
| handoff runs/r00001 local | Package a hash-checked draft, offline review and CSV tables in Line-review.zip. Keeps the original review status. Contains photos. Never publish this archive with the skill. |
| preflight case.json out | Check exterior input structure, physical sides, dimensions, image identity and part conflicts before fitting. |
| firstpass case.json out --request survey.json | Initial spatial landmarks and curves. Optional --registration audit.json or rimhint report.json, --previous old/overview.json. |
| corners profiles.json out | [Corner profiles](corner-review.md) with independent measurements, or confirmed gap scanning using --registration pose/audit.json. |
| spotcheck held.json out --blend Draft.blend | Reopen the actual curves and rank residuals per view and side. Use --previous old/report.json for frozen comparisons. |
| clicks case.json out | Enlarge every click from a case or spotcheck set, suspects first. Also runs inside iterate. |
| estimate estimate.json out | [Whole-vehicle checkpoint with disclosed estimates](estimate.md). Blocks on defects, otherwise writes ask-user.txt. Use --previous old/overview.json to compare revisions. |
| network rows.json out --blend Draft.blend | [Dry run of the patch layout](shell.md) from a few named rows. Finds missing spans, proposes shell.json. No surface. |
| seams seams.json out --blend Body.blend --trial | Lay approved parting lines on the finished body and prepare cut.json. Cuts nothing. |
| cage cage.json out --blend Approved.blend --trial | [Polygon cage](cage.md) from the approved lines, first with all lines sharp, then with the real folds. Pictures of the cage and of every small blemish. |
| shell body.json out --blend Approved.blend --trial | [One continuous uncut body](shell.md) from the approved curves, with mirror, arches, interior sections and held curves. |
| rimhint seed.json out | Measure actual cap and rim candidates, perturb inputs and diagnose systematic discrepancies. Use --previous prior/report.json to reuse unchanged per-view fits. |
| draft lineplan.json out --request paths.json | Build an unapproved spatial first pass or inspect an existing line-only file. Use --previous prior/overview.json to compare revisions. |
| seamfit case.json out --registration pose/audit.json --request paths.json --hints | Compare provisional 3D adjustments against independently held photos. |
| lines lineplan.json out --blend Guides.blend --controls controls.json | Check vehicle-wide boundaries, physical edge sections and the actual native curves. Show review.html and wait for the user's decision. |
| confirm decision.json out | Record only the actual user approval after an eligible review. See [agent workflow](workflow.md). |
| bodycheck checks.json out --blend Master.blend | Test the continuous master, control cage, projections, intervening sections and guide contact. |
| bodyfit checks.json out --blend Master.blend --hints --trial | Test bounded changes of broad shape after confirmation. Requires independent depth checks. |
| edgecheck edgecheck.json out --blend Guides.blend --controls controls.json | After freezing a reconstruction, compare the evaluated 3D guides with the unique open edges of a known GLB at the same stations. |
| assemble groups.json out | Restore registered local datums and combine accepted drawing sets into a fresh 3D guide file. Include edge scores during reference validation. |
| photos case.json out | Camera checks, optional 3D rails, Blender verification, review.html and audit.json. Add --analysis-only to defer Blender. A calibration-only project omits rails. |
| measure case.json out --registration pass/audit.json --request new.json | Triangulate provisional points and predict image search positions. Optionally measure cross sections. |
| wheel spec.json out | Separate nominal 3D wheel references. |
| rails controls.json out | Measured drawings or existing 3D landmarks. Includes unverified diagnostics and hidden ribbon cages. |
| recheck controls.json out --blend Guides.blend --hints | Inspect saved world-space guides against controls, opposite side, cameras and SubD strips. |
| loft patch.json out --trial | Fit a candidate patch to world-space guides and cross sections. With --blend Guides.blend also provide --controls controls.json for generated guides. |
| cut split.json out --blend master.blend --trial | Final procedural split. Refuses a premature or failed result. |
| dress cut.json out --blend cut/Trial.blend --trial | [Glass, lenses with housings, seals and roof mouldings](dress.md) from the audited cut, which stays unchanged. |
| cutcheck split.json out --blend live.blend | Recalculate the cut using edited controls. |
| library out | Generate six Blender node assets in VehicleNodes.blend. |
| occupant person.json out --blend cabin.blend --hints | Mock-up reach, space and sight checks. |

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
