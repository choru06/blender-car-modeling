# Vehicle construction

The deliverable is an editable assembly. Build the smallest useful part of it on each pass. Stop at the requested scope. Keep studies, validated parts and guesses distinct. No gallery is required.

## 1. Package the specific car

Start with a variant, shared axle coordinates and [sources](gather.md). Distinguish the loaded tyre radius from the nominal diameter. Position axles, tracks, overhangs and ground first. Record the front axle to cowl and A-pillar distances separately. Compare the roof apex against the occupant area and rear axle. Determine how much of the side is glass, how the glass narrows toward the roof, where the shoulders are widest in plan and how the lower body tucks under. Use [design](design.md) with curves or [physical landmarks](photo-guides.md). A perspective distance in pixels cannot serve as a dimension across depth.

Mark floor, sill, axle envelopes, cowl, pillars, roof rails and cabin room in the same file. Reserve wheel travel, engine or battery space, hinge axes, latch recesses and seat positions as envelopes until sourced. Identify unibody, separate frame or other construction before planning attachments. Avoid detailing unseen mechanics while the visible package is still changing.

## 2. Read form before construction

Follow one primary gesture across several panels. Find where its supporting surfaces roll, sharpen or fade. Trace aperture corners and the tops of both arches. Compare sections at both axles, cowl, pillars, roof crown and deck using the target's own [outline bounds](photo-sections.md). Inspect a bare model under broad light from matched side, front, rear and a different quarter. If extra trim is necessary to recognize the silhouette, revisit the large volumes.

| Observation | Decision | Failure to avoid |
| --- | --- | --- |
| A stripe slides across a panel as the camera moves | Read the rate of turn from [reflections](relief.md). | Tracing the reflected object into metal. |
| A fixed line fades without an opening | Shape a crown, channel or supported crease. Test both signs relative to the local uncut sheet. | A constant-depth bead around the vehicle. |
| A line opens to reveal a jamb or runs to a latch | Author two edges, inner return, mount and clearance. | An embossed line, painted strip, shadow tube or overlapping skin. |
| A real molding sits on a continuous panel | Establish endpoints, seating surface, thickness and stand-off. | Treating jewelry as a closure or mistaking a physical seal for an exterior gap. |

Example specific to the [Genesis G80](https://newsroom.genesis.com/genesis-reveals-all-new-g80-newest-expression-of-athletic-elegance-design-language/). Read the gently descending line from the lamps through the doors against the rising lower brightwork. On the [redesign](https://newsroom.genesis.com/genesis-unveils-newly-designed-g80/) check grille, lamps and wheel option separately. Never transfer that relationship to a different body by default.

For a section study, compare the signed distance from the same local chord at several heights and neighbouring stations. Distinguish a broad crown, an early peak and a hollow that reverses direction. A change of chord can change the sign. [NVIDIA SimReady](https://huggingface.co/datasets/nvidia/simready-assets) fenders A01, C01 and D01 illustrate different solutions. Treat them as examples of loop placement only. Use the target photos to decide the break, sign and extent. Do not average donors into a generic fender.

## 3. Keep dependencies editable

Use a master sheet across adjoining closures. For a grid use [PanelPlan](panel-plan.md). For a larger network use [bench](bench.md) then the [cut and dress workflow](pipeline.md). Name each owner, mounting frame and moving child. Preserve the generator, uncut state, reference IDs, units and parameter limits. A new target model changes the inputs and may need different panel connectivity.

1. Preview the clear opening and returns on a single assembly. Look through it in section. Check the evaluated scene with [panel](modeling.md) including all nearby parts. A positive obstruction, filled gap or unmeasured lip is unresolved. Fix that before adding handles, trim or seals.
2. Mount fixed structure, then moving closures and their inner panels. Verify pivots, clearances and the swept volume in actual poses. Fit lamps and glass into the resulting openings. Place suspension, steering, powertrain, cabin, wheels, underfloor and hardware according to scope. Use shared mount coordinates. Identify missing parts explicitly.
3. Test the source and a changed dimension. Reopen the saved file in a fresh process, verify both sides, inspect [evaluated mesh](production.md), smooth reflections and held views. Return to the first incorrect dependency. Preserve earlier good work. A photo fit, quad count or topology pass alone never proves a vehicle complete.

## Why keep the source

[Procedura](https://arxiv.org/abs/2608.26238) studies procedural assemblies with mating constraints. [QuadLoom](https://arxiv.org/abs/2612.09587) treats loop placement as a planning problem. [BlenderArena](https://arxiv.org/abs/2612.19785) motivates checking the scene as well as the image. These are engineering references. Validate this vehicle independently.
