---
name: blender-car-modeling
description: Design, build, correct or audit editable Blender vehicles from photos, dimensions, patent sheets or meshes. Match cameras, exterior and cabin proportions, creases, topology and moving parts. 자동차 모델링, 실차 재현, 키프리스 도면, 하드서피스, 음각과 양각, 토폴로지.
---

# Model the specific car

Work on a copy. Blender metres, design mm. Front −X, right +Y, ground Z=0, origin midway between axles. Keep private photos local. Separate working and unseen views before fitting. A view used to edit becomes a guide.

1. Lock trim, tyres, stance and cameras. Use the [OpenCV workflow](references/photo-workflow.md) for shot selection, registration, matching corners and tracing physical edges before any mesh. With drawings use [ortho](references/ortho.md) or [designs](references/designs.md).
2. Shape the [signature](references/form-decisions.md) from axle and pillar sections. Check cowl, canopy, plan taper and arches from another angle. Distinguish fixed seams from moving silhouettes. Test [relief](references/relief.md) against the uncut skin.
3. Put `scripts` on the host Python path. Follow [Study](references/mesh-study.md) for editable patches and [shape](references/shape.md) for saved models.

~~~python
from mesh_study import Study
s = Study("given.json")  # dimensions and registered photos
p = s.photo("P1", width=1200)
roof = p.trace(clicks, radius=5, path="roof.png")  # inspect before use
s = s.with_contour("crown", "up", roof)
s.grid(hood_rows, [0, 0, 1], "Hood", mirror=True)
# Add the remaining sheets. Compare fixed views after each change.
print(s.diagnose(2), s.topology())
s.save_blend("Body.blend", uv="charts")
~~~

Use `python -B <skill>/scripts/car.py ACTION input.json new_folder --compact`. With Blender use `shape given.json first --blend Body.blend --sheet --compact`. Inspect [sheet.jpg](references/image-review.md) and exit 2 issues. Recheck a fresh folder with `--previous first`.

- **Adjust** with [rails](references/section-rails.md), [local sections](references/section-trial.md), [fixed borders](references/panel-flow.md) or [fast probes](references/study-linearize.md). Revert regressions.
- **Construct** [loops](references/routing.md), [corners](references/rounded-panel.md), [shut lines](references/panel-returns.md) and [cabins](references/cabin.md). [Topology atlas](references/atlas/index.md).
- **Live plans** fit [loops, bench one region](references/bench.md), then [converge](references/loop.md). Inspect `SHEET_CRUMPLED`, `LINE_WOBBLES` and `GAP_FOLDS`.
- **Reopen** and check [interfaces](references/shape-joints.md), highlights, [movement](references/structure.md) and [evaluated geometry and UVs](references/production.md). [All tools](references/tools.md).

Preserve tolerances. Separate evidence, assumptions and unresolved regions. Checks alone cannot certify photographic equivalence or production readiness.
