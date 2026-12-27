---
name: blender-car-modeling
description: Design, build, correct or audit editable Blender vehicles from photos, dimensions, patent sheets or meshes. Match cameras, exterior and cabin proportions, creases, topology and moving parts. 자동차 모델링, 실차 재현, 키프리스 도면, 하드서피스, 음각과 양각, 토폴로지.
---

# Build the specific vehicle

Use `python -B <skill>/scripts/car.py ACTION input.json new_folder --compact`. Exit 2 means inspect the report and named image. Work on saved copies. Keep private photos local. Blender metres, geometry mm, nose −X, right +Y, ground Z=0.

**Start at the mesh.** For calibrated photos put `scripts` on the host `PYTHONPATH`. Reuse the projection, topology and export helpers in your own modelling code. This takes a positive-Y half panel in mm.

~~~python
from mesh_study import Study
s = Study("given.json")  # dimensions and guide views
s.grid(hood_rows, [0, 0, 1], name="Hood", mirror=True)
# Add other panels with grid() or s.add(name, points, quads, role=...).
print(s.diagnose(2), s.topology())
s.review_sheet("pass1")
s.save_blend("Body.blend")
~~~

**Already in Blender?** Run `shape given.json pass1 --blend Body.blend --sheet --compact`. Open [sheet.jpg](references/image-review.md). Fix the worst visible defect and repeat in a new folder with `--previous pass1`. Inspect the same crop and another angle. Check for a different supporting part before moving a contour. Keep the final verification views separate.

**Fast edits** · Use [Guides](references/photo-guides.md) for matches, [fit rails](references/rail-residual.md) with your controls and [probe](references/mesh-study.md) one panel at a time. Compare `probe.review(points)` motion with each camera's `response`. If only one angle changes, verify depth from a second guide or a measured section.

**Live plan** · Run [converge](references/loop.md) on the first usable body. Reuse its best net. Inspect `never_read`, local crease errors and paired shots with parts fitted. Check shoulders across the door gap and taper at both ends. Use `critique` to decide the next edit. Revert a worse trial.

**Whole shell** · [Worked route](references/shape.md)

1. Lock generation, trim, wheel package and stance. `references` groups photos, suggests missing angles and keeps check views out of the working set. Register wheels and fixed points with [aim](references/aim.md). Mark uncertain regions.
2. Draw the car's own geometry. Resolve wheel openings, cowl, glass perimeter, roof and bumper plan taper. Fix the section at each axle and pillar before spending loops on trim. Test foreshortening with a second angle. [Design decisions](references/form-decisions.md).
3. Freeze camera and contour evidence. Use `mark` before fitting. Use `shape` on a sketch, live surface or `--blend`. Compare unlit volumes at matched angles. Fix the largest coherent error. Preserve wheel placement and test the next proposal with `--previous`. A check view used to direct revisions becomes development evidence.
4. Model returns, seals and real ownership. Route [loops](references/routing.md) through the highlight. Recheck contours, reflected stripes, gaps, moving parts and reopened files. Run [audit](references/production.md) with `"evaluated":true,"uv":"shared"` on the render mesh. Report what still fails.

| Local task | Read only this |
|---|---|
| Package, elevations or interior | [Registered designs](references/designs.md) · [Ortho](references/ortho.md) · [Cabin](references/cabin.md) |
| Scripted patches, arch loops, camera rays | [Artist tools](references/artist.md) |
| Ambiguous ridge or recess | [Relief](references/relief.md) · [Optional photo cues](references/cues.md) |
| Guide network and topology | [Live](references/live.md) · [Flow](references/topology.md) |
| Existing assembly | [Joints](references/shape-joints.md) · [Structure](references/structure.md) · [Checks](references/verification.md) |
| Detail or export | [Part atlas](references/atlas/index.md) · [Delivery](references/production.md) · [Tools](references/tools.md) |

Keep observations, authored choices and unknowns separate. Preserve check views and tolerances. PASS covers measured checks only. Report missing work. Never infer photographic equivalence or production readiness from a score.
