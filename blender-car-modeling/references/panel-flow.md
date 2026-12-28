# Ease a pinch on one quad panel

Use host Python with `scripts` on the import path. Choose a smooth patch before mirroring or subdivision. Supply XYZ millimetres and local quad indices in consistent winding. Row order and world axes are arbitrary.

~~~python
from panel_flow import propose

trial, report = propose(points_mm, quads, max_move_mm=8,
                        fixed=station_ids, sharp=crease_edges)
print(report["status"], report["tradeoffs"], report["worst_face"])
print(report["before"], report["after"])
if report["status"] == "REVIEW":
    candidate, guide = study.probe(panel_name).review(trial)
    print(guide["folds"], guide["response"])
~~~

With a [Study](mesh-study.md) and guide marks, call `candidate, report = s.reflow(panel_name, max_move_mm=8)`. Pass the same optional `fixed` and `sharp`. Use an original name without a mirror suffix. A returned `REVIEW` includes the full `guides` comparison. A refusal or unchanged patch returns the original Study. This wrapper also rejects local guide regressions or folds. For a standalone mesh without marks use `propose` directly.

Set the limit to the largest tolerable **3D vertex displacement**. Every boundary, including holes, stays fixed in XYZ. Pass measured stations or nearby trim supports as `fixed` vertex IDs or a boolean mask. Pass confirmed crease edges as `sharp=[(i, j), ...]`. Both incident quads stay fixed to preserve the dihedral. Omit either argument when empty. Unmarked bends are editable.

The fit evens out edge lengths and corner angles, reduces twist and smooths changes of face normals along opposite-edge strips. Smooth areas resist motion along the original vertex normal. `max_normal_mm` measures that component. Where the panel forms a broad coherent bulge, `trial_crown_ratio` compares signed volume to the fixed rim centre. A change over 10% rejects the trial. Saddles and local dents may have no reliable volume proxy. Lock critical crown points.

* **REVIEW** gives a separate candidate. Compare the worst face and every metric listed in `tradeoffs`. Larger `minimum` and `low5` corner scores are better. Smaller aspect, adjacent area jump, bend angles, peak twist and `swing_rms` are better. Swing measures RMS second differences of unit face normals. Sharp hinges are excluded.
* **UNCHANGED** returns a copy of the original when all vertices are locked or no metric improves by over 1%.
* **REJECTED** also returns the original coordinates. Read `reason` and, when present, `attempted`. Checks include solver failure, turned faces or corners, collapsed area, new or worsened severe pinches, stretch, density jumps and bends. Invalid input raises `ValueError`. Use one connected open patch.

Recheck both guide angles, reflected stripes, seam stand-off and the evaluated mesh before adopting a copy. Fixed borders alone cannot protect trim clearance. The local checks do not test global intersections, camera fit or the subdivided result. If the same tight corner persists, redirect a loop or revise its boundary with evidence.

## When to reroute the boundary

The Study wrapper limits the body envelope and can also guard [trim clearance](panel-standoff.md). If `locked_corner` appears, the three listed vertices are fixed. The sine of their included angle is an upper bound on the projected corner score, even if the remaining vertex moves. A `ceiling` below 0.3 cannot meet the usual threshold by interior edits alone. The middle ID is the corner. `count` counts such angles. Study also lists up to six other patches with a control at that point within 0.001 mm. Check their owners before changing anything.

On a development car, an opening lip and door edge met in a single tip at the sill. The fixed angles limited both corner scores to about 0.17. Two working shots showed a narrow land between the front edge and the door cut. The artist split the tip into two bottom stations, continued the quad rows into the sill and matched the trim underneath. Minimum scores rose above 0.30 on both panels. The land widths were design estimates. Confirm the actual corner in a detail view before making the same change elsewhere.
