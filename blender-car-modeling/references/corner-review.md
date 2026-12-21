# Corner shape and held photographs

A line can turn sharply on a smooth panel. A straight rail can mark a hard change of surface normal. Make these decisions separately. Run a coarse pass over the entire guide network first. Use the three highest-impact conflicts to target the next measurements.

## Inspect the actual saved curves

Draft writes spatial.json and corner-candidates.json. Review a missed landmark, a short concentrated turn and a broad roll with the corner selector in review.html. Candidate stations are fractions of 3D arc length. The detector samples short and long distances in millimetres, checks the distance from original turning marks, and merges neighboring peaks. Its results are locations to investigate. They are never material or shape labels. Check the saved curves on both sides and compare adjacent sections.

~~~powershell
python -B $T corners "$S/references/corners.json" local
python -B $T draft intake/lineplan.json local-check --request local/proposals.json
python -B $T corners optical-corners.json local-gap --registration pose/audit.json
~~~

- Start with the [three analytic examples](corners.json). Each row needs an id, kind, physical basis, source, evidence and measured uncertainty sigma_mm. Use kind path for an in-plane path bend or section for a transverse shape. Use evidence physical_measurement, registered_section or drawing_section. Include family to generate editable local proposals. Set expected to angular, rounded or chamfer when checking an existing claim.
- Provide independent world coordinates in mm. Supply a_mm and b_mm with three or more points on each flank, ordered from near the transition outward. In `through_mm` give at least five distinct transition samples ordered from A to B, including the middle and both shoulders. Reserve other sections and shots. A fit derived from its own proposed curve is circular evidence.
- The tool extrapolates the two flank directions in a common plane. It compares a sharp vertex, a tangent circular radius and a symmetric flat bevel, checks the residual over the transition itself and reports compatible widths. It rejects off-plane, poorly covered or indistinguishable cases. resolve_width_mm sets the full transition width to distinguish, default 5 mm. Angular means a smaller radius is still possible. A variable or asymmetric blend can require more local sections. The compatibility interval is a sampling diagnostic.
- The generated spans use a common corner, two tangent contacts or a flat middle segment. Check proposal_limit_error_mm and proposal_base_error_mm and inspect their placement on the original guide. Merge only supported intervals. Never extend a local result over a whole body. A profile check does not approve a crease, new surface or cut.
- For an independently confirmed physical gap use kind path, basis shut, evidence registered_gap, scan true, physical_gap true, sigma_px and lists fit and hold. Add case at the top level pointing to the measured case. Provide at least two registered visible fitting shots and one unused visible angle. Supply measured 3D flanks and omit through_mm. The tool scans the entire supported transition in the local plane and compares the 3D positions implied by visible troughs. A moved highlight, ambiguous bands, a changed part or a contradicting held view cannot establish a new profile. A dark stripe on its own is never sufficient. Use physical sections for hard edges and rolls.

## Check points that did not guide placement

~~~powershell
python -B $T spotcheck held.json checks --blend rough/Draft.blend
python -B $T spotcheck held.json delta --blend next/Draft.blend --previous checks/report.json
~~~

The following fragment shows the structure of a single sample. Supply an actual camera or measured datums and a complete original photograph. Do not copy coordinates from predicted pixels.

~~~json
{
  "max_px": 6,
  "photos": {
    "H": {
      "image": "side.png",
      "size": [1600,1000],
      "samples": [
        {"id":"aft1","curve":"Door.direct","other_curve":"Door.opposite",
         "side":"negative","basis":"shut","pixel":[418,376],"span":[0.2,0.4]}
      ]
    }
  }
}
~~~

Set camera to a registered pinhole pose including width, height, f_px, principal and matrix_world in metres. Alternatively supply anchors_mm as seven or more noncoplanar rows [X_mm,Y_mm,Z_mm,u,v] for a new pose. Add at least three separate pose_checks_mm. For known distortion also give the original focal length, principal point and OpenCV coefficients. Verify framing first. Keep held sources out of fitting and mark shared exposures with exposure_id. A standalone diagnostic cannot independently prove that a pose or measurement was held out.

The exact saved name and physical Y side are required. Use negative, positive or center. Use across only for a single transverse curve, with a local span to avoid another branch. Center is a 2 mm band. Identify occlusion with occluded true and uncertain reflections with basis unknown. Use target_parts and part declarations as in [the first pass](first-pass.md). Only genuine physical observations can enter the metric.

Read outliers.jpg first. The cross marks the measurement, the circle the 3D projection. Ranking takes the worst residual per view, curve and side. Use the selector in review.html to inspect individual points. Compare per-view errors in native pixels. A pooled RMS is descriptive across a fixed test set only. The tool scores nearest projected distance on the designated span, which can miss sliding along a line. Use fixed endpoints, depth checks and intermediate sections to constrain that direction.

Freeze the mark IDs, source hash, pose, side, interval and limit. If a hand-picked point was on a reflection, keep its original run, correct the reading with revision_reason and rescore both geometries with the same revised set. The comparison replays the prior pixels on the new geometry wherever possible and identifies omitted, changed and incomparable entries. Inspect regressions even if the average improves. Keep a separate untouched source for final validation after refining.
