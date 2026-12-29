# One master, two real panels

For an open, regular quad sheet with one control row at each station. A cut runs from the first row to the last. Use [chains and cut](pipeline.md) for closed apertures, mixed topology, branches or poles. [Paired returns](panel-returns.md) also work on two existing open borders.

~~~python
from mesh_study import Study
from panel_plan import PanelPlan

# Example in mm. Supply the actual target sheet and measured design choices.
s = Study("given.json")
rows = [[[x, 900, z] for x in range(-180, 181, 30)] for z in range(250, 801, 50)]
s.grid(rows, [0,1,0], "Side", mirror=True)
step = dict(name="Side", at=[6.0]*len(rows), out=[0,1,0],
            names=["Door","Quarter"], owners=["FrontClosure","FixedBody"],
            band=[3,9], spans=[3,3], gap_mm="$Gap", radius_mm=1,
            depth_mm="$Depth", min_clear_mm=2.8)
plan = PanelPlan(s, [step], {"Gap":[3,4,5], "Depth":[6,8,10]})
trial, joints = plan.build(Gap=3.5)
print(trial.topology(), joints[0]["clear_mm"])
plan.save_blend("Side.blend")
~~~

Each entry of `at` is a fractional column index in the corresponding row. `band` selects the two fixed control columns bracketing the cut. `spans` sets the number of outer spans between each fixed column and the final support. Outside columns survive exactly. Each panel continues through its own radius and turns into the opening. The original master remains in `s` and is absent from the exported visible geometry. A second step can cut the output of the first. Recalculate column indices on that result.

The agent chooses gap, radius, depth and minimum clearance. Gap means nominal spacing of the straight walls. The visible mouth includes both rounded edges. Conservative span bounds may reject a tight turn. Inspect the correspondences, local normals and sample density. Never fix rejection by drawing a substitute seam. Resampling can change the shape inside the band. Compare sections and reflected light. For a single edit use `s.partition(...)` with numeric arguments and keep its returned study.

## Change a dimension

Select **Panel dimensions** in the Outliner and edit Custom Properties. Each named control uses author-specified minimum, nominal and maximum mm. The file contains ordinary shape keys driven by these shared properties. The keys linearly interpolate offsets from two independently rebuilt limits. This preview assumes additive motion. For interacting parameters, topology changes or a final fit, call `plan.build(**values)` and check that exact result, including combined extremes.

Text block **Panel construction.json** stores construction inputs for affected master grids only. Save `plan.recipe()` as JSON if working outside Blender. Use `PanelPlan.restore(study, data)` on the same project without those masters or their descendants, with the same coordinate frame. Keep other components and the original project separately.

## Check the actual gap

~~~python
from panel_plan import seam_check
from quality import write
from pathlib import Path

_, nominal = plan.build()
mark = seam_check(nominal[0], name="DoorRear", omit_ends=1,
                  gap_range_mm=[3.8,4.6], max_flush_mm=.25, max_offset_mm=.5)
write(Path("seams.json"), {"seams":[mark]})
~~~

Use `car.py panel seams.json checked --blend Side.blend --compact`. The helper resamples the exterior vectors, includes the export shift and keeps the rail in the [panel spec](panel.json). Pass `panels=["A","B"]` if later cuts changed the final names. Avoid unrelated crossings at the ends. Choose visible-mouth tolerances from the target before testing. Inspect `SEAM_OBSTRUCTED` and `SEAM_UNMEASURED`, then [check movement](structure.md). These samples cannot certify every clearance or the entire car.
