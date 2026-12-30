---
name: blender-car-modeling
description: Design, build, correct or audit editable Blender vehicles from photos, dimensions, patent sheets or meshes. Match cameras, exterior and cabin proportions, creases, topology and moving parts. 자동차 모델링, 실차 재현, 키프리스 도면, 하드서피스, 음각과 양각, 토폴로지.
---

# Build the vehicle from shared dimensions

Assist the agent making design decisions. Keep the master, named parts and rebuild instructions. Work on a copy. Blender metres, design mm, front −X, right +Y, ground Z=0, axle midpoint origin.

## One road, one command

~~~powershell
python -B <skill>/scripts/car.py next JOB
~~~

JOB is a folder for one car with its pictures in JOB/photos. `next` looks at what is there, names the stage, prepares the input of the next tool, and says what to run, the one page to read and when the stage is good enough. Do that, then ask again. Start and resume every job this way, without waiting for a yes in between. Before the first run read [what holds for every car](references/agreed.md): it is what users asked for again and again.

| Stage | With | Good enough when |
| --- | --- | --- |
| 1 photos | `gather`, `frames` | all round, and four sizes from a data sheet |
| 2 draft | [`seed`, `fit`](references/first-body.md) | cameras and a neutral car with the right proportions, from named places |
| 3 body | [`draw`](references/draw.md), then the [`desk`](references/desk.md), then [`live`](references/live.md) | at the desk the metal looks like this car beside every photo, a second or two after each change. Then it builds, and net.jpg shows few squares that run along the [edges](references/topology.md) |
| 4 true | [`converge`](references/loop.md), [`loops`](references/bench.md), then `stroke` | the photos agree: joints within 2.5 mm, outline within 3 |
| 5 faces | [`bench`](references/bench.md), then `live` | no FAIL. A face that looks wavy, crumpled or dented fails whatever else is right |
| 6 parts | [`parts`](references/parts.md) | nothing in the photos is missing on the car |
| 7 opens | [`structure`](references/structure.md) | doors, bonnet and tailgate open |
| 8 hand over | [`asset`](references/asset.md) | the exported file opens clean |

Big before small: never leave a stage for a later one because it is more fun. For a local edit begin at the matching stage and preserve existing upstream work. To shape one panel or a mesh of your own by hand, use [Study](references/mesh-study.md) and [vehicle construction](references/vehicle-build.md). For a saved model use [shape](references/shape.md) with `--blend Body.blend`.

## What to respect on the way

1. **Read this car.** Lock trim and cameras. [Gather](references/gather.md) low-glare studio views first, from distinct angles. Reserve other views. Use [OpenCV](references/photo-workflow.md), [drawings](references/designs.md) and [design cues](references/design.md). Label facts, estimates and unknowns. Never transfer another car's shape.
2. **Build the master.** Establish axles, floor, cowl, cabin and apertures. [Fit silhouette and character lines together](references/primary-form.md) on the first sections. Never harden a highlight. Check proportions, curvature, density and evaluated bevel, crease and subdivision effects. Repair any regression before smaller work. Squares keep the [house rules](references/topology.md): few, along the edges, every character line one plain edge with a radius in a modifier.
3. **Separate real parts.** Classify joints, folds, graphics and reflections. For a moving closure replace the continuous sheet with two owners and inward returns. Never depict a shut line with raised geometry, dark strips or a painted stroke. Use a [rebuildable panel plan](references/panel-plan.md) or [cut](references/pipeline.md). Prove the opening with [panel](references/modeling.md) across the evaluated assembly. Leave unsupported features unresolved.
4. **Assemble and test.** Fit the [structure](references/structure.md), jambs, mechanisms, [cabin](references/cabin.md), running gear and trim to shared mounts. Check [interfaces](references/shape-joints.md), travel and [relief](references/relief.md) before polish. Keep early shells labelled as studies.
5. **Deliver the model.** Reopen, inspect the [actual geometry and UVs](references/production.md), change a control and recheck the affected parts. Show the editable file and the remaining limitations. Keep diagnostic galleries internal unless requested.

Every other tool runs as `python -B <skill>/scripts/car.py ACTION input.json new_folder --compact`. Use [local probes](references/study-linearize.md) and [bench](references/bench.md) on one region before whole-body runs. Review regressions. [Tool index](references/tools.md).
