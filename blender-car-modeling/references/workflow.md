# Photo folder to an approved 3D guide file

Use this route for an approved line master and [frozen panel cuts](frozen.md). For independent modelling from photos, start with [the exterior study](shape.md) or [live surfaces](live.md). Those routes let the agent iterate directly.

The agent handles input preparation, measurement and file generation. The user's only routine intervention is a decision on the displayed 3D line revision. Never send their photos elsewhere. Use public vehicle identifiers to find missing dimensions, official trim specifications and additional views. Keep references, variant differences and access rights explicit. Use the user's language for the review.

## First pass

Use a separate, new working directory for every result. Commands below assume the current directory contains the source photo directory `pictures`. Replace the example paths with the actual work paths. Output exit code 2 means inspect REVIEW or FAIL and continue with the remaining work.

~~~powershell
$T = "$HOME/.codex/skills/blender-car-modeling/scripts/car.py"
python -B $T start pictures intake
python -B $T iterate intake/project.json runs
python -B $T rimhint measured-seeds.json wheels
python -B $T photos calibrated-case.json audit
python -B $T photos revised-case.json audit-next --previous audit/audit.json
~~~

The agent fills intake/survey.json with selected cameras, wheel hints and named landmarks before running iterate. Repeat the same command for revisions. See [the short path](first-pass.md). For design elevations use [ortho](ortho.md). Keep the original coordinates when the picture is inset on a page. Use full photos calibration after reviewing provisional geometry. Previous outputs never authorize a vehicle build.

1. Inspect survey sheets first. Open original resolution only to identify or measure a feature. Classify the model, equipment, paint, lighting, weather, physical sides, mirror flips, wheel package, accessory policy and crop. Add additional files with stable IDs and hashes. Never treat duplicate, mirrored or cropped copies as independent views. For drawings register the plates first and use the plate IDs in lineplan.
2. The initial camera file is a worksheet for the agent. Fill `car` in mm and choose views with usable wheels. Use `wheel_seeds.front.hint` and `wheel_seeds.rear.hint` as [cap_x,cap_y,metal_radius_px]. Set polarity to 1 for bright metal inside, -1 for dark, 0 for uncertain. For a known manually measured cap use cap_mode manual. The tool returns sampled image gradients, cap proposals, diagnostic overlays and a draft for photos. Never generate wheel guide curves.
3. Inspect the original and candidate positions, correct them and set each rim_review.status to verified only for actually reviewed measurements. If the source changes, remeasure it. Use `--previous wheels/report.json` on later rimhint calls. Global camera checks and relative cap-depth tests are repeated. WHEEL_DATUM_CONFLICT suggests a shared discrepancy between a visible metal edge and physical dimensions. Never silently substitute those estimates. Recheck cap plane, lip, steering, load and camera distortion.
4. For the separate `draft` command use one source of cameras. Provide a `cameras` object in the request, or use `--registration` with a photos audit or rimhint report. For each item in `paths`, give id, family, type, source, closed, mirror and sparse `marks` of the same physical points from multiple images. Example below. Alternatively use `marks_mm` in world XYZ or `cage_mm` for a measured spatial cage. Never put an image trace on a plane. Draft colors differentiate functions. All are unapproved.
5. To inspect an existing line-only scene, pass `--blend Lines.blend` and a request containing `cameras` plus `bindings` instead of paths. Map exact object names to family, role, instance and views. Any missing binding remains unclassified. No skin may be present, including a hidden blockout.

~~~json
{"paths":[{"id":"LampOuter","type":"assembly","family":"headlamp","source":"lens flange at measured junctions","closed":true,"mirror":true,
"marks":[{"V001":[300,420],"V002":[841,311]},{"V001":[330,434],"V002":[879,322]},{"V001":[325,463],"V002":[870,360]},{"V001":[296,449],"V002":[833,354]}]}]}
~~~

Example coordinates only. Do not copy these marks into a project. An opposite-side observation is recorded with a trailing ~ on the camera ID. It is a second actual click. The tool never manufactures one from the prediction.

## Efficient review

- Keep stable IDs. Include a coarse span for every supported major component before refining a particular lamp or vent. Preserve the initial whole-vehicle pass. Use the compact terminal summary and overview.json. Open a detailed residual or native object only when it can change the next decision. Use --full for the complete command summary.
- First fix scale, lens, cropping and registration errors shared by many lines. Then cover missing large spans, opposite sides and junctions. Finally address local deviations and crown. Process up to three related high-impact groups together per pass. Inspect nearby joins, between-guide sections and opposite sides. A revision need not regenerate unrelated hypotheses. Never use a cached draft for final authorization.
- Use --previous with the prior overview.json to compare changed, added and removed curves and cameras. An unchanged draft can reuse its checked native output. Rerun the complete line check before the user decision. Preserve the independent test images and points. Stop repetitive fitting without measurable held-view improvement and collect different evidence.
- Run `photos` using [photo protocol](photos.md). For a supplemental frontal, rear or overhead camera without visible wheels use registration landmarks, side 0 for axial views and known or rectilinear lens parameters. Use at least seven distributed noncoplanar anchors and four separate validation features. Tie and check landmarks must already be observed by three calibrated core cameras. Alternatively use independently measured anchor/check rows and identify datum_source. The supplementary view cannot change the core solution. A cropped unknown principal point remains unresolved.
- For established gaps only, `seamfit case.json hints --registration calibrated/audit.json --request paths.json --hints` suggests limited changes to an existing cubic spatial cage. Each paths record uses id, kind parting, evidence physical, source, cage_mm or marks_mm, closed, mirror, optional pinned control indices, search_mm up to 45, and fit/hold maps from observation IDs to visible [start,end] intervals. Reserve at least three fitting cameras and a separate check camera. Hold both physical sides of each image together. Only paired dark transitions vote. Bright bands, stable decals and competing peaks require extra physical evidence. Inspect review.html and Inspection.blend. Always remeasure the revised guide with photos. The hint file cannot be used as an approved master.

## Inventory and permission

`lineplan.json` starts with five zones and 28 categories. Keep every category. Expand a split headlamp, separate intakes and multiple passenger doors into distinct instances. Record additional major features specific to the car, including sharp facet boundaries on continuous panels. Add their IDs in zones.<zone>.additional and their records in features. Set vehicle and variant, each source decision to use or exclude and give exclusions a reason. In every zone record reviewed_images, a short second_look note from the full recheck, and unresolved major boundaries. Use matching evidence_views for each category. Missing visibility is not evidence of absence.

- Present groups need state present, observed_count (one mirrored pair counts as one unit), and instances. For genuine absence give state absent, absence_basis verified_design or confirmed_unbroken, two corroborating views and a specific reason. The form section groups cannot be absent.
- Curves saved by draft, firstpass and iterate end in .direct and .opposite and have no measured control manifest. `lines` cannot bind them. Pass that folder to `estimate`.
- An instance includes id, type, side, basis, description, views and ordered rails matching exact IDs in the generated controls manifest. Use side paired, negative, positive, center, across or unique. A paired unit requires independently tested mirrored curves. For asymmetry record distinct sides and the physical reason. Types are shut, assembly, opening, throat, hard_edge, soft_roll, section, glass and trim. Basis is measured, joint, paired_banks, section_break, registered_drawing, surface_section or lip_turn.
- Use boundary loop for a closed perimeter. For an open run ending at structural stops use boundary junctions and junctions containing the two other rail IDs. Use the actual lens-to-fender mounting perimeter, not internal LED graphics. A flared duct lip is commonly a continuous shape transition. Its measured recess is represented by inner.state present, distinct rails, views and depth_stations with lip_mm, throat_mm, inward, sigma_mm, source and views. Document a physically absent insert or return separately. A dark patch is not evidence of depth.
- For a definite edge record stations near both ends and midspan, including a held check. Supply guide, t, role, sigma_mm, evidence (physical_measurement, registered_section or drawing_section), source, views, a_mm, b_mm and through_mm. Each bank needs three or more independent XYZ samples in one normal plane, ordered outward. Measure the interior separately following [the corner protocol](corner-review.md). Never sample the proposed mesh itself. A soft roll needs two bounding rails. Preserve two shoulders of a chamfer separately. Do not split the panel at a fold.
- Include longitudinal, transverse and intervening sections in form. A smooth silhouette cannot exclude a dent between the measured lines. Check roof crown, hood, shoulders, arch transitions, doors and rear quarters with unused profiles. Do not invent hidden depth to clear the gate.

Set registration in the plan to a record with mode photos or drawings, case and audit (paths relative to the plan). Run the matching full photos or drawings job. Bind the resulting native curves to each inventory record. Only native guide QA ribbons are allowed in the line file alongside the curves and cameras.

~~~powershell
python -B $T lines intake/lineplan.json review --blend verified/Guides.blend --controls verified/controls.json --previous overview/overview.json
~~~

Present review.html and the guide file. Use the 3D view, mirrored physical views, photo overlays, measured turn banks and issue list. An incomplete draft is suitable for feedback only. Pass requires both the inventory and independent geometry checks. When photographs cannot supply them, use the [estimate route](estimate.md) instead of repeating the campaign. When approval_state is AWAITING_USER, ask for confirmation in chat and wait. Do not ask the user to fill JSON. For an unambiguous actual approval only, the agent records a decision JSON with origin user_chat, actual_reply verbatim, decision approve, the exact review_id, and report pointing to review/report.json. Never produce such a record ahead of the reply. A button only prepares text. The record is an agent audit trail and cannot authenticate chat identity.

Run `confirm decision.json approved` after the real decision. Reference approved/approval.json as line_approval relative to each downstream spec. Use the approved guide file with --controls. Keep all reviewed curves, cameras and QA objects intact in the working copy. For a scripted first surface, call vehicle_approval.native_guard against that saved guide scene before any mesh construction, preserve its revision property and write a new scene. Never use direct bpy, MCP, example fixtures, diagnostic studies or an earlier decision to bypass review. A changed line, camera, plan or photo invalidates the decision.

## Only after the line decision

Use the local `place` solver or `bodyfit` for controlled broad movements. Audit with `bodycheck checks.json out --blend Master.blend`. Use master, car with box_policy, guides, optional symmetry_mm, and measured probes. Each probe uses id, role fit or check, target_mm (XYZ), out (unit direction), evidence, limit_mm and base_limit_mm. Add image contacts only for exposed skin extrema, with id, role, camera, pixel, out (2D), evidence outer_skin, mode section or support and limit_px. Use registration.project and registration.audit relative to the spec. For calibrated distortion use corrected pinhole pixels and registration.pixels corrected. Contacts are view-specific. Stick to consistent inclusion rules for mirrors, wheels and antennae.

For bodyfit include fields with id, center_mm, radius_mm and direction, then source and max_move_mm. Hold out complete images for optical fitting and separate 3D stations. Keep physical mirror symmetry unless documented. The input stack must be live Catmull–Clark, optionally preceded by Mirror. GuideLock, FairingLock, creases, seams with sharp markings and bevel weights should remain protected. `--hints` generates bounded inspection arrows. `--trial` saves only on a positive check. Inspect surface fairness and normals, then [cut last](cutting.md).
