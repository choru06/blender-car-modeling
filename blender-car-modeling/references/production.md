# Review at the closest intended shot

The agent is the artist. Use only the checks that resolve an actual decision. The tools offer measurements and candidates. They cannot decide where the design should turn, which edge is a reflection or which compromise is acceptable in a hero shot.

## First usable pass

- Read wheel centres and actual tyre diameter, wheelbase, overhang, cowl, roof peak, belt rise and daylight opening together. Keep the body taper visible in plan. One ambiguous photo never gives dependable depth.
- Sketch a continuous primary skin and lay out the largest panels first. Choose a sparse editable cage, especially where light travels a long way. Reflections can explain an edge better than geometry.
- On an existing model use Blender Python with the current data. No need to convert it into a live job just to inspect it. Keep the source and work copy separate. Never hide roughness with normals or extra subdivision.
- For live jobs check `--cage-only --compact` and `flow` after layout changes. Use `metrics_only: true` for a quick check. A single close view of a questionable corner often answers more than six turntable views.
- For the actual decision compare a matched camera, a grazing reflection and the wire at the same spot. Look at full size. Record one reason for each accepted change. If an improvement disappears in a withheld view, keep the old shape until the cause is understood.

## Compare the skin under a joint

`python -B $T delta delta.json difference --compact` compares visible depth on the same grid across live folders. The [example](quarter/delta.json) uses a synthetic test budget in mm. Choose an appropriate budget for the shot. Unmeasured points and a missing budget cause REVIEW. Use the same frame conventions as [infer](infer.md).

For your own Blender models, [capture](artist.md#one-look-at-the-decision) the corresponding panels in each version. Point to the two focus.npz files. Select only the sheet you want in each capture. A trim, backing or roof can hide the panel. The optional material filter applies only to live results.

~~~json
{"master":"original/focus.npz","body":"revision/focus.npz","view":"left","box_mm":[-810,510,-120,930],"samples":[121,81],"limit_mm":0.4,"normal_limit_deg":1.0}
~~~

Open compare.html locally. Move the light, toggle the control cage and select a section. Switch to 법선 변화 to see a change in slope despite a small change in depth. The angle is an estimate from central differences with four neighbouring samples. Spacing matters. Repeat with a tighter grid near a crease. Set an angle budget only for places meant to keep the same form. A discontinuous lip, part boundary or back wall in the sample box can dominate the result.

The graphs use the intersection of measured points in all versions. Limits also check the current body against every available master sample. Coverage gaps are reported. Measure a physical joint separately in gap_widths and check it against a close photo. These checks cannot certify continuity class, material response or dimensional accuracy of the master.

## Inspect a saved scene

Run `python -B $T audit pass.json check --blend car.blend --compact`. The input is a selection and the checks that make sense for this delivery.

~~~json
{"objects":["Wing*","Door*"],"exclude":["*helper*"],"uv":"unique","unit_tile":true,"evaluated":true,"subdivision":"render"}
~~~

- `{}` checks all render-enabled meshes in the active layer. It reports the first close control pair per instance (near_mm defaults to 0.002), tiny evaluated triangles (area_mm2 defaults to 0.0000001), and the heaviest five objects. Inspect the indicated vertex or face IDs in report.json. A repeated position with different vertex indices deserves inspection, especially between adjacent patches. Keep intentional seams separate.
- `uv` defaults to skip and controls the **source** mesh only. Use shared to inspect the active layer for missing, invalid, collapsed and reversed UVs. Use unique to also test positive-area triangle overlaps inside each mesh data block. Edges that only touch are allowed. Check unit_tile only for a 0–1 layout. Very dense overlap candidates can return UV_UNRESOLVED. Linked instances, mirrored copies and different objects can still share texture space.
- Add `"evaluated":true` to inspect each instance after modifiers, even with `"uv":"skip"`. EVAL_INVALID_QUAD means a quad has nonpositive corner squareness. EVAL_COLLAPSED_UV counts triangles with `|2A| < 1e-13` on the default render UV map (fallback to the active map). Reversed winding alone is allowed here. Both defects and EVAL_NONFINITE_UV fail. Missing or incomplete UV data gives EVAL_MISSING_UV and REVIEW.
- Read `brief.topology` for totals and `instances[name].evaluated` for each part. Issues give the object, count and first zero-based **evaluated polygon** index per defect. Cage UV results stay under `meshes`. A Solidify rim can collapse in UV space while its source island stays intact.
- `subdivision` defaults to viewport for ordinary audits. With `evaluated:true` it defaults to render and temporarily matches modifier visibility to render settings on selected objects. Render uses Subdivision Surface render levels. Set `"subdivision":"viewport"` for a faster comparison at editing levels. Both use Blender’s viewport dependency graph in an unsaved background session. Visibility differences are flagged. Render-only effects, material-specific UV maps, displacement, collisions, texel density and UV padding remain separate checks. Use [focus](artist.md) for cage analysis.

## Before delivery

- Inspect arch, wheel fit, lamp seating, rear corner, windscreen to roof, handle recesses and gaps at the intended distance. Examine both sides. Strong reflections should cross uninterrupted panels cleanly.
- Validate the evaluated state and the base cage. The most distorted quad, pole placement, section profile, edge density and silhouette matter more than a high quad percentage.
- Reopen the working blend and reimport requested formats with [verification](asset.md). Check hinges, steering, glass thickness, seals, interior visibility, UV islands, shading, material response and texture resolution in the target renderer. Check animation travel and collision where relevant.
- Report evidence separately for shape, finish and export. A successful geometry test gives no evidence of an unseen side or perfect realism. Keep assumptions, missing shots and limitations in plain language.
