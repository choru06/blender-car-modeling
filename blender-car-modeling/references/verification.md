# Check what the artist will actually receive

This local extension targets v2.27. Keep the reference model and the proposed edit in separate folders. Use a small region, one unedited comparison and a different view when deciding whether to accept a change.

## Reference lines

- `fit` reports the saved camera and reprojected final landmark errors after edge refinement and endpoint reconciliation. `landmarks.json` includes the two wheel centres. Review the tail of the error distribution. A low median can hide a missed pillar on the opposite side.
- `pull` records the number of usable withheld cameras in `brief.held_views`. A requested check without usable data produces `NO_HELD_VIEW`. An isolated seam study has no complete panel layout and reports null for `layout_checked`. A full drawing must survive the initial live layout check. `PULL_LAYOUT` names the edge or input to repair. Restore a shared endpoint with matching intent on both panels and inspect the silhouette again. Increasing the snap tolerance hides the mismatch. This preflight covers the drawing only.
- Use `live --cage-only --compact` between edits, and `--previous path/to/preview` only for an identical preview. Surface files including certainty, metal and rim constraints are part of the cache key. A changed drawing requires a new solve. Keep the original shape for comparisons. Any explicit use of `weave.improve_angles` needs a finished-surface comparison. Local corner metrics can improve while creases and seams fold elsewhere.

## Raised or recessed

Inspect the adjacent panels, the cross section and a second angle. For broad surfaces use [relief](relief.md) and an editable base patch. For a line with a known section, place a signed request under folds in a live plan.

~~~json
{
  "folds": {
    "Hood*": 20,
    "HoodRidge": {"radius_mm": 6, "turn_deg": [0, 5, 8, 5, 0], "turn_kind": "ridge"},
    "Channel": {"radius_mm": 9, "turn_deg": 7, "turn_kind": "hollow"}
  }
}
~~~

Direction is relative to the outward panel normal. With a named kind, use nonnegative magnitudes in degrees. `ridge` is raised and `hollow` is recessed. `auto` estimates a sign from the initial cage, so it is unsuitable as proof. Without a kind, v2.28 uses a signed angle. For example, `{"turn_deg":-7}` and `{"turn_deg":7,"turn_kind":"hollow"}` both request an inward turn. The last matching rule wins. Split a run at a real inflection. A height step uses its own controls.

`strength` estimates changes from fitted light on each photo. The same file or camera centre cannot supply two votes. Keep reference images distinct and select genuinely different angles. For each section the tool needs at least four station samples per view, sufficient sensitivity to a turn, a target of at least 1.5° and twice the estimated uncertainty, and an overlapping pair of supporting views for at least half the strong sections. A conflicting strong sign, an opposite explicit request, a step, or a crowded run holds the change. See `turns.json`. These thresholds are heuristics. The same light model may be wrong in multiple photos. The opinion never certifies a shape.

Inspect `signed_sections` from the full `live` build. It samples outward normals on the actual post-roll sheets near both flanks, about 9 mm from the line. `TURN_REVERSED` flags a majority reversal. `TURN_UNCONFIRMED` marks weak, mixed or sparse profiles. Look for thin lips and neighbouring surfaces in that band. Inspect the painted highlight after changing a crease radius.

## Body and motion

1. `live` reports `crossings` for the actual Blender Body. It tests non-adjacent painted exterior triangles in both directions. Read the dominant panel pair, two zero-based polygon IDs and a nearby location in mm. Select those faces on the saved Body and repair the source curves or patch. The reported point is the centre of the triangle pair. A zero count covers strict penetrations only. Tests omit shared vertices, coplanar overlap, contacts within 0.01 mm of the plane at a segment endpoint, other materials and inner surfaces.
2. Decide which parts actually move. A sedan backlight can stay still. A liftgate may carry the rear window. Explicitly set `{"body":"body","follows":{"RearGlass":"gate"}}` in the structure request if supported. Assign attachment panel names to an existing `gate`, `hood`, `front_door`, `rear_door` or `fixed`. Regenerate structure, inners, groups and parts together. An outer edge clearance cannot certify the interior. Audit group membership for seals, mirrors, trim and lighting.
3. `parts` carries structure issues and failed body checks into its report. Failed assemblies block delivery. For files created outside this workflow the upstream report can be missing. Inspect these assemblies explicitly. The coordinate convention is nose −X, right +Y. This changes legacy left and right labels. Check rigs and scripts keyed by name.
4. Set `"verify": true` on asset requests. Explicit axis hinges enable verification by default. Use a point, an axis and a positive opening angle in degrees for each moving group. The verifier reopens every LOD and checks the local axis, GLB opening metadata and strict moving-to-stationary triangle contacts at sampled poses. GLB stores custom properties as extras. Inspect any custom material metadata before sharing. Review `roundtrip.json` for the moving and fixed part names and angles. Any failed export that has already written files is for diagnosis only. A failed upstream assembly writes no asset. Verification disabled on an explicit hinge gives `MOTION_UNVERIFIED`.
5. Check continuously in the intended rig. Seven samples on a typical door can miss an intermediate collision. Rubber compression, nested groups, soft parts, multiple moving assemblies, animated constraints, UV suitability for a specific shader and restoration of metadata outside GLB require separate review. The tests do not certify manufacturability or visual equivalence.
