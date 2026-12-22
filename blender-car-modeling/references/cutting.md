# Late procedural separation

**Mark parting lines early. Cut them only after the whole exterior shape is accepted.** A line is a positional reference through lofting, reflection review and base-cage validation. Keep an intact sheet across future panel gaps. Do not extrude unrelated doors and fenders to approximate an already continuous surface.

## Master acceptance

1. Save a dedicated master version. Inspect the live Catmull-Clark cage and verify shape with subdivision disabled. Check unbroken contours, highlights, transverse ribs and held-out witnesses. Include both sides and local extrema. Use panel, sections, and the stripe views from blender-auto-fairing.
2. Resolve folds, nonmanifold edges, singular transformations and unknown portions. Use a single connected open mesh surface with outward normals. Final thickness and Boolean modifiers must be downstream from this master. Avoid animated, linked or multiply organized sources.
3. Prepare actual 3D Bezier cutting rails without modifiers. The rail is separate from the master. Open rails must extend just past both free sheet boundaries. Closed loops must be consistently oriented and unknotted. Use local groups for regions with different normals. Never project through another body layer. Choose a local outward axis and a short depth that covers only the intended sheet, or set out to "skin" for a line that wraps around the body. An open rail may also end in the middle of another cut that it names in joins.
4. Copy [cut.json](cut.json) into the work folder. Supply a unique output name, master, expected_islands, witness_mm spanning the surface, witness_tolerance_mm and named cuts. Use shape_review="approved" only after doing the independent checks. "fixture" is reserved for synthetic tests. Use pending for unfinished geometry. The tool cannot infer approval from a pretty image.
5. Run cut first without --trial. Review the reported physical section widths, post-cut topology, intersections, lip extents, untouched-surface distances, face normal differences and coverage. Include --trial only for a new output copy. For subsequent edits change Panel Controls and re-run cutcheck on that working copy. Do not call cut twice on one stack.

## Geometry Nodes and live controls

Use Blender 5.3.1. Run library to generate a reusable .blend or use the bundled VehicleNodes.blend. In another Blender project use File → Append → NodeTree → Vehicle | Cut by object. Five dependencies are appended with it. This group is intended as a modifier on an inward-solidified sheet. Assign a **separate** clean master object and a 3D Bezier with display bevel depth and extrude set to zero. Do not create a dependency cycle by pointing Master at the output. Use a transform-aligned copy with unit scale and Units per mm equal to 0.001 divided by scene scale_length. Appending alone does not run QA.

| Asset | Function |
| --- | --- |
| Vehicle &#124; Lip profile | Generates the full-width wall section with adjustable rolled outer lips. |
| Vehicle &#124; Conform rail | Samples in physical units, projects onto the master and uses the local normal to orient the tool. Adds a station on each facet edge the guide crosses, never closer than a sixth of the pitch, and rests the tool on both lips. |
| Vehicle &#124; Parting tool | Produces the closed cutter and a projected center path. |
| Vehicle &#124; Slice sheet | Applies the exact difference, joins vertices closer than 0.07 mm (less on a small roll), drops corners that only lie on a straight line and splits every face the tool touched. Intact quads stay as they were. |
| Vehicle &#124; Restore skin normals | Transfers intact face-corner normals to the outside skin and separates side-wall shading. |
| Vehicle &#124; Cut by object | One modifier with object inputs. The script connects controls and names each operation. |

The default profile method puts the bevel in the tool cross section. Gap is nominal wall separation. Bevel is the outer shoulder width. Segments and Profile affect shape. The blade sweeps through the master along Axis. Pitch controls spacing and Depth limits the sweep. Thickness is the inward output Solidify. The derived result contains separate connected pieces in a single object. Keep this editable stack. Make a separate applied export only on request.

The script removes display thickness from the guide in the trial only. The master stays intact and hidden in the background. To change the path, unhide the rail temporarily and move its handles. Revalidate it. If role metadata, lens, scale or geometry changed, repeat earlier checks. A trial can be invalidated by later edits.

For strongly curved guides use finer spacing, and for straight cuts avoid oversampling collinear edges. Optional alternate_pitch_mm is a list like [{"door":4},{"door":6}]. It only changes sampling, never acceptance thresholds, and only on the cuts that the last issues point to. Supplied pitch is never changed unless alternatives were specified. If a trial fails, do not disable overlap protection. Inspect lip profile, crossing cuts, minimum edge length and the master under different views. The optional method "native" uses external cutter objects and a weighted native Bevel. It is sensitive to tiny Boolean edges and gets the same final inspection.

The profile method first prepares a hidden "<output> cut skin": the master, with any vertex that lies within 0.1 mm of a gap wall or lip slid along the surface until it is clear, and the quads beside the cut split along the diagonal they already had. Sheet and tool both read that skin, and the master itself is never edited. It stays live, so a moved guide clears its own path again. Do not delete it.

## Keep the reflected image stable at edges

Check both polygon_edges and edges (tessellation). A valid mesh can still produce overlapping display triangles if a cut-wall n-gon and the inside surface choose the same internal diagonal. Several corners almost on one straight lip can also span a needle triangle whose direction means nothing. The last stage of the cut therefore splits every face the tool touched around its own middle, or into plain triangles where the face bends inward. It leaves the master cage intact. CUT_TRIANGULATION, CUT_NONMANIFOLD and CUT_INTERSECTION are distinct failures. Do not ignore any of them. Recheck all seams on a multi-cut output after editing any of its controls.

Before copying normals use flow_checks with [shading.json](shading.json) or the automatic master_flow stage of cut. Check both saved editing and final tessellation densities. A local least-squares quadratic predicts each point independently of its own location as a sample. The sampled neighborhood is selected by connected edge rings, so a nearby door on the other side of the gap is excluded. The perimeter, its first inner row and the field are reported separately. The default review budgets are 0.30 mm signed sag, 1 degree normal deviation and two neighborhoods of 3 and 5 rings. Set flow on the cut spec to define part-specific limits before testing.

A repeated deviation at both scales is a possible pinch. Inspect the cage, move the highlight across it, and check designed creases, curvature changes and panel transitions. A fit on a one-sided border is extrapolation. If a second neighborhood is unavailable, the budget of 15,000 vertices is exceeded or results depend on span, the region requires review. Supply a local patch or a justified larger budget. Do not polish away a real change of curvature. This test does not certify global fairness.

After separation, compare actual split corner normals with interpolated master shading using shading_checks. Include rails in the standalone panel test and require_tangent=true for a rolled edge. The default band is 12 mm, surface tolerance is 0.10 mm and normal tolerance is 1 degree. The report distinguishes the original perimeter (rim), retained field (skin), outer cut band (lip), neighboring bevel loops sharing the contact (tangent) and hard side walls (wall). For a live cut specify the same values in shading. The cut command checks the tangent contact automatically for a rolled profile. Sampling is limited to areas meeting the geometric masks. Inspect the rest with moving light strips. Do not transfer a flat field onto the entire fillet. Check actual geometry and edge-roll extent even when shading passes.

## Scene hygiene

Generated output is grouped under one named parent with role collections. Only applicable branches are created. Individual guides are grouped by function. Contacts and inspected geometry are in separate output copies. Use organize with an explicit allowlist, e.g. {"root":"Concept","roles":{"master":["Outer"],"guides":["Seam"],"panels":["Part"]}}. Optional rename is an old-to-new map. Keep helpers hidden from renders. Check world transforms, modifier dependencies, stable names, and cross-links. Move the vehicle root as a rigid unit. Verify that editing the guide updates the live panel. Do not move vehicle subparts independently to fix camera error.
