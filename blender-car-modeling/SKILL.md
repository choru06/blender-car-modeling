---
name: blender-car-modeling
description: Design, build, correct or audit editable Blender vehicles from photos, dimensions, patent sheets or meshes. Match cameras, exterior and cabin proportions, creases, topology and moving parts. 자동차 모델링, 실차 재현, 키프리스 도면, 하드서피스, 음각과 양각, 토폴로지.
---

# Build the vehicle from shared dimensions

Assist the agent making design decisions. Keep the master, named parts and rebuild instructions. Work on a copy. Blender metres, design mm, front −X, right +Y, ground Z=0, axle midpoint origin.

For a new car follow [vehicle construction](references/vehicle-build.md). For a local edit use the matching step and preserve existing upstream work.

1. **Read this car.** Lock trim and cameras. [Gather](references/gather.md) low-glare studio views first, from distinct angles. Reserve other views. Use [OpenCV](references/photo-workflow.md), [drawings](references/designs.md) and [design cues](references/design.md). Label facts, estimates and unknowns. Never transfer another car's shape.
2. **Build the master.** Establish axles, floor, cowl, cabin and apertures. [Fit silhouette and character lines together](references/primary-form.md) on the first sections. Never harden a highlight. Check proportions, curvature, density and evaluated bevel, crease and subdivision effects. Repair any regression before smaller work. Use [Study](references/mesh-study.md) or a [live network](references/bench.md), whose squares keep the [house rules](references/topology.md): few, along the edges, every character line one plain edge with a radius in a modifier.
3. **Separate real parts.** Classify joints, folds, graphics and reflections. For a moving closure replace the continuous sheet with two owners and inward returns. Never depict a shut line with raised geometry, dark strips or a painted stroke. Use a [rebuildable panel plan](references/panel-plan.md) or [cut](references/pipeline.md). Prove the opening with [panel](references/modeling.md) across the evaluated assembly. Leave unsupported features unresolved.
4. **Assemble and test.** Fit the [structure](references/structure.md), jambs, mechanisms, [cabin](references/cabin.md), running gear and trim to shared mounts. Check [interfaces](references/shape-joints.md), travel and [relief](references/relief.md) before polish. Keep early shells labelled as studies.
5. **Deliver the model.** Reopen, inspect the [actual geometry and UVs](references/production.md), change a control and recheck the affected parts. Show the editable file and the remaining limitations. Keep diagnostic galleries internal unless requested.

Run `python -B <skill>/scripts/car.py ACTION input.json new_folder --compact`. Use [local probes](references/study-linearize.md) and [bench](references/bench.md) on one region before whole-body runs. For a saved model use [shape](references/shape.md) with `--blend Body.blend`. Review regressions. [Tool index](references/tools.md).
