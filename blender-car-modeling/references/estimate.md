# From a complete draft to an estimated body

Ordinary photographs seldom prove every return, crown and hidden end. Use this route when the whole car is drawn and the remaining questions are unknowns. The user sees the list, decides once, and the build continues. Use `lines` instead when the photos or drawings audit already passes.

## Sequence

~~~powershell
python -B $T iterate intake/project.json runs
python -B $T estimate estimate.json ask
python -B $T confirm decision.json approved
python -B $T shell body.json body --blend runs/r00003/Draft.blend --trial
~~~

1. Finish the whole vehicle with [iterate](first-pass.md). Its Draft.blend already carries family, role and side, so nothing is mapped twice. Set holdout in the project to photos that were never fitted. The held report must describe the exact same Blender file.
   Then run [network](shell.md) once. A line set that cannot carry a continuous body is not ready to show.
2. Copy [estimate.json](estimate.json) and fill it. Run estimate. Exit code 2 is normal because an estimate is never reported as PASS. Read approval_state.
3. BLOCKED means something is wrong. Fix the listed codes. AWAITING_ESTIMATE means only unknowns remain. Stop refining and ask.
4. Show the user review.html, a rendered view and the text of ask-user.txt in their language. State the largest photo error and every kind of estimate. Wait for a real reply.
5. Record the reply verbatim. Use decision approve_estimates and copy review_id and disclosed_id from report.json. A plain approve is refused. Never write this file before the reply.

~~~json
{"origin":"user_chat","decision":"approve_estimates","review_id":"...","disclosed_id":"...","report":"ask/report.json","asked":"...","actual_reply":"..."}
~~~

   Put the approval question that came directly before the reply in asked, verbatim. Any affirmative wording then counts. A reply that refuses, asks something, postpones or changes a line is not approval, even with a yes in it. Without asked, only the fixed phrases count.

6. Build the body with [shell](shell.md). Set line_approval to approved/approval.json in each shell, loft, place, align, bodyfit or cut request. Loft needs no --controls here. Unmeasured shape between guides appears under assumptions with status ESTIMATE. Folds, twist, intersections and guide drift still reject the patch.
7. Edited curves, new photo checks or a changed plan require another estimate and another reply. State that the body contains estimates in every handoff. The scene property guide_basis keeps this visible.

## Fields

| Field | Meaning |
| --- | --- |
| vehicle, variant | Identified model, year and trim. Required. |
| car | length, width, height in mm and source. Optional when the draft already contains them. |
| draft or blend | An iterate, firstpass or draft folder, or a separate line file. Use both after editing the curves by hand. |
| held | A spotcheck report on unfitted photos. Defaults to held/report.json inside the draft folder. |
| lines | For self-made curves only. Glob to family and role, for example {"Hood.*":{"family":"hood","role":"shut"}}. The longest matching pattern wins. |
| bindings | An existing draft request or report whose bindings object maps the curve names. |
| absent, deferred | Catalog family to reason. Absent means the car has no such feature. Deferred means it is not drawn yet. |
| exclude_box | Globs for mirrors, antennas and roof rails outside the published box. |
| unknown | Plain sentences in the user's language for anything else that is assumed. |

Never deferrable: hood, doors, lamps, bumpers, glazing, arches, sills, deck, roof, longitudinal and cross sections. Draw them coarsely and list what is uncertain.

## What a user decision cannot waive

- Surfaces already present in the line file, unreadable or collapsed curves, a half crossing the center plane, a missing side
- Overall size outside the published dimensions. The limits are 1 percent over, 3 percent short and 6 percent short in height
- Fewer than 12 held points over 2 unfitted photos, a median error above 0.5 percent of the projected vehicle size or any point above 3 percent

These limits catch a badly posed vehicle. They do not certify an accurate one. Residuals above 1 percent are named in the disclosure.

## Line quality and completeness

found answers the checklist of [character lines](lines.md): a list of drawn lines, or a sentence that says where you looked and found none. Every open entry blocks as CHARACTER_LINE_OPEN. WAVY_LINE, NIBBLED_LINE and NOT_MIRRORED also block. exceptions takes reason and seen_in per line, only for a car that really looks like that.
