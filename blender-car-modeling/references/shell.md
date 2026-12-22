# One continuous body from approved curves

`shell` turns the approved guide network into a single uncut quad skin with live subdivision. Neighbouring patches share vertices, so there is no seam to join later. For a real car with ridges, ledges and lamps use [cage](cage.md). This tool computes the calmest skin, which cuts across such features. Use loft only for a separate part such as a spoiler or a mirror cap.

~~~powershell
python -B $T network rows.json layout --blend runs/r00003/Draft.blend
python -B $T shell body.json body --blend runs/r00003/Draft.blend --trial
python -B $T seams seams.json laid --blend body/Trial.blend --trial
~~~

## 1. Name rows, not patches

Run `network` while drawing, before asking for approval. It builds no surface. It tells you which spans are missing while adding them is still cheap.

~~~json
{
  "rows": [["Long.Hood", "Long.Canopy", "Long.Hatch"], ["Shoulder.direct"], ["Lip.Front", "Sill.direct", "Lip.Rear"]],
  "arches": ["ArchFront.direct", "ArchRear.direct"],
  "nose": "Long.Fascia",
  "tail": "Long.RearFace"
}
~~~

- A row runs from nose to tail. The first is the centre line of hood, glass and roof. The last is the lower edge of the body, in front of, between and behind the wheels. Put one or two rows between them, for example roof rail and shoulder. All rows below the centre use the same side.
- Give a list when a row consists of several curves. Small gaps are bridged. Gaps above 250 mm are reported as ROW_GAP. Draw them, except over a wheel opening.
- A bumper lip across the whole car is fine in a row. Only the working half is used.
- nose and tail are the centre lines of the front and rear faces. With them the rows close on the centre plane and the faces are not left open. Without them the ends are guessed and reported as OPEN_END.
- Columns come from sections that cross the rows, plus one on each side of every wheel. Add x positions in mm in columns only when a long smooth area needs one.
- NETWORK_OPEN names the curve to repair. shell.json in the output folder is ready for the next step.

## 2. Build

Copy the proposed [shell.json](shell.json). Move some curves from fit to check, for example door and hood gaps. A curve cannot do both. Without check curves the shape between the rows is unknown. List verified folds in creases. They get a radius; the cage keeps one clean line.

| Field | Default | Meaning |
| --- | --- | --- |
| quad_mm | [190, 140, 100, 75] | Tried from coarse to fine. |
| settle_mm, settle_deg | 2, 3 | A cage is accepted only when the next finer one agrees this closely. |
| snap_mm | 5 | Allowed gap between curve ends at a corner. Repair larger gaps in the draft. |
| relax_mm | 2.5 | How far an inner guide may move to calm the surface. Openings and creases stay exact. |
| fold_radius_mm | 8 | Radius of the lines in creases. Raised where a press could not form it. |
| guide_mm | 4 | Largest distance from a used curve to the subdivided skin. |
| check_mm | 30 | Largest distance to a check curve. Tighten it when the sections are reliable. |
| base_p95_mm | 12 | Distance between the bare cage and the subdivided skin. |

Use patches instead of grid only for an unusual layout. Each patch has four sides in order. A side is a curve with a span, a list of pieces, or {"bridge":["Curve@0.3","Other@end"]}. A station is 0..1, start, end or @OtherCurve. An entry with arch, front, rear, top and sill builds the flow around one wheel.

## 3. Read the result

- ESTIMATE saves Trial.blend and lists assumptions. FAIL names the patch or curve and saves nothing.
- "A and B are 38 mm apart" means a wrong span or curve. Do not raise snap_mm for it.
- HELD_CURVE_MISS means the rows do not describe the volume. Add a section through that region.
- SHAPE_NOT_SETTLED means the skin still changes with quad size. Add 60 to quad_mm or a section.
- CURVES_OFF_SKIN lists approved curves away from the body. Separate parts are fine. A door gap is not.
- Look at moving stripes from both ends and compare with the photos before cutting.

On the analytic test body 678 quads stay within 1.1 mm median, 4.6 mm at the 95th percentile and 8 mm maximum of the true surface. That body has clean guides and no trim. Expect more on a real car, where the photo error of the guides dominates.

## 4. Parting lines last

`seams` lays the approved gaps onto the skin. Give all openings of the car at once, so shared gaps are drawn once. Several curves may form one opening, and a line that wraps over the body, like a hood, needs no splitting.

~~~json
{"line_approval":"approved/approval.json","master":"Body","lines":{"DoorL":["Door.Front.direct","Door.Sill.direct","Door.Rear.direct","Door.Top.direct"],"PillarL":"Door.Pillar.direct","Hood":["Hood.Edge.direct","Hood.Edge.opposite"]},"witness":["Hood.Side.direct"]}
~~~

| An open end | What happens |
| --- | --- |
| Within join_mm (15) of another line | It ends exactly in the middle of that gap. Front and rear door share one pillar line this way. |
| Within extend_mm (25) of the sheet's edge | It runs past the edge. |
| Anywhere else | SEAM_OPEN_END names the nearest line and the distance. Correct the draft; do not raise the limits. |

Corners are rounded for you: turns inside one opening, joints between openings and ends at an open edge of the sheet. Set corner_mm from a photo. CORNER_ROOM means the radius does not fit there. The sharp tip behind a round corner falls off as waste, like in the shop; PART_LIKE_OFFCUT means a real part is just as small. Lines may meet at a slant. SEAM_JOINT_ANGLE appears only below 30 degrees. SEAMS_TOUCH: two lines run side by side with no room for two gaps. Compare panels in the report with the parts you expect. Every line whose family ends in _arch and lies on the body is folded inward by flange_mm (15, 0 for none) with flange_radius_mm 3. See [how a car is made](making.md) for gaps, radii and the press check.

It writes cut.json with shape_review pending. Confirm the body first, then follow [cutting](cutting.md). cut.json lists five spare sampling pitches. When a sliver is left, cut changes only the line it lies on, judges the result with the same limits and records all attempts in the report. If all of them fail, deliver the uncut body with the laid lines and say so. Never loosen the checks.
