---
name: blender-car-modeling
description: Design, build, correct or audit editable Blender vehicles from photos, dimensions, patent sheets or meshes. Match cameras, exterior and cabin proportions, creases, topology and moving parts. 자동차 모델링, 실차 재현, 키프리스 도면, 하드서피스, 음각과 양각, 토폴로지.
---

# Model the specific car

Work from a copy. Blender metres, design mm, nose −X, right +Y, ground Z=0, origin midway between axles. Use `python -B <skill>/scripts/car.py ACTION input.json new_folder --compact`. On exit 2 inspect the reported issue and image.

1. **Choose evidence.** Lock generation, trim, tyres and stance. Keep private photos local. Use `references`, [aim](references/aim.md) and `mark` for selection, registration and native clicks. Reserve checks. Any shot used for edits becomes a guide.
2. **Design the shell.** Place hubs, cowl, glass opening, roof crown and wheel lips. Compare sections at each axle and pillar. Shape plan taper, shoulder and fascia from a second angle. Protect the [signature](references/form-decisions.md) in neutral light before adding trim. [Worked route](references/shape.md).
3. **Test one change.** Fix lens, crop and marks. Use `s.evidence` to check which part sets the edge. Compare another angle. Revert a worse change.

## Author patches

Put `scripts` on the host Python path. Start with [mm rulers](references/photo-plane.md) and [Guides](references/photo-guides.md) for correspondences. Use [Study](references/mesh-study.md) for in-memory trials.

~~~python
from mesh_study import Study
s = Study("given.json")  # dimensions and calibrated views
g = s.guides(width=1800)  # anchors, on, pair, follow, mirror_trace
# s.mark("P1", "roof", "up", clicks, width=1800)  # new full-frame trace
s.grid(hood_rows, [0, 0, 1], name="Hood", mirror=True)  # +Y half
# Add other panels with grid() or add(name, points, quads, role=...).
print(s.diagnose(2), s.topology())
s.look("P1", "match.jpg", edges=True)  # material preview and photo
s.save_blend("Body.blend")  # uv="charts" for textured panels
~~~

Already in Blender? Run `shape given.json first --blend Body.blend --sheet --compact`. Open [sheet.jpg](references/image-review.md). Repeat with a fresh folder and `--previous first`.

| Question | Use just this |
|---|---|
| Which edge? | [Native crop](references/mark-evidence.md) · [Ridge or recess](references/relief.md) · [Optional photo maps](references/cues.md) |
| How to adjust? | [Rail](references/section-rails.md) · [Local section](references/section-trial.md) · [Fixed borders](references/panel-flow.md) · [Buried trim](references/panel-standoff.md) |
| Repeating edits? | [probe.linearize](references/study-linearize.md) · [Studio](references/study-look.md) · `s.review_sheet("first")` · [Openings](references/image-review.md#find-daylight-through-the-body) |
| How to construct? | [Patches](references/artist.md) · [Round corners](references/rounded-panel.md) · [Loops](references/routing.md) · [Shut line](references/panel-returns.md) · [Atlas](references/atlas/index.md) |
| Other starting data? | [Registered designs](references/designs.md) · [Ortho](references/ortho.md) · [Cabin](references/cabin.md) |
| Live plan? | [Loops, then bench](references/bench.md) panel by panel. [Converge](references/loop.md) on the first usable shell. Reuse its best net. Inspect unread regions, `SHEET_CRUMPLED`, `LINE_WOBBLES`, `GAP_FOLDS` and dressed views. |

Reopen the file. Check [interfaces](references/shape-joints.md), [movement](references/structure.md), highlights and [UV charts](references/study-uv.md). Run [audit](references/production.md) on evaluated geometry with shared UVs for mirrored panels. [All tools](references/tools.md).

Separate evidence, design choices and unknowns. Preserve tolerances. Report remaining work. Passing checks cannot establish photographic equivalence or production readiness.
