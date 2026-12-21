# One continuous body from approved curves

Use `shell` after `confirm`. It turns the approved guide network into a single uncut quad skin with live subdivision. Neighbouring patches share vertices, so there is no seam to join later. Use loft only for a separate part such as a spoiler or a mirror cap.

~~~powershell
python -B $T shell body.json body --blend runs/r00003/Draft.blend --trial
~~~

## Plan the patches

Work on one half with mirror true. Each patch has exactly four sides, listed in order around it. Follow [shell.json](shell.json).

1. Choose three or four long rails: center, roof rail, belt or shoulder, sill. Choose columns where the shape changes: nose, both sides of each wheel, windscreen base, B-post, tail.
2. Write each side as a curve with a span. A station is 0..1, start, end, or @OtherCurve for the closest approach. Prefer @. It survives edits. @Other:start uses an endpoint.
3. Use an arch entry for a wheel opening: arch, front, rear, top and sill. It builds three patches whose rows follow the opening. Never let one four-sided patch swallow an arch foot.
4. A side may chain several pieces in a list. Where no curve exists use {"bridge":["Curve@0.3","Other@end"]}. An inner bridge only sets quad flow. A bridge on an open edge is a guess and is reported. Add via_mm to shape it.
5. Keep lamps, grille and glass inside the skin. The skin runs over them and is cut last. Leave only true openings such as wheel arches and the underside.
6. Put interior sections in fit. Put other curves that lie on the body, such as door and hood gaps, in check. A curve cannot do both. Without check curves the shape between the rails is unknown.
7. List verified folds in creases. Everything else stays in one smooth flow.

## Settings

| Field | Default | Meaning |
| --- | --- | --- |
| quad_mm | [190, 140, 100, 75] | Tried from coarse to fine. The first passing cage is kept. |
| snap_mm | 5 | Allowed gap between curve ends at a corner. Repair larger gaps in the draft. |
| relax_mm | 2.5 | How far an inner guide may move to calm the surface. Openings and creases stay exact. |
| guide_mm | 4 | Largest distance from a used curve to the subdivided skin. |
| check_mm | 30 | Largest distance to a check curve. Tighten it when the sections are reliable. |
| base_p95_mm | 12 | Distance between the bare cage and the subdivided skin. |

## Read the result

- ESTIMATE saves Trial.blend and lists assumptions. FAIL names the patch or curve to repair and saves nothing.
- "A and B are 38 mm apart" means a wrong span, not a small gap. Do not raise snap_mm for it.
- HELD_CURVE_MISS means the rails do not describe the volume. Add a section through that region.
- CURVES_OFF_SKIN lists approved curves away from the body. Separate parts are fine. A door gap is not.
- Then run [stripes](../../blender-auto-fairing/SKILL.md) when that skill is installed, look from both ends, and compare with the photos before cutting. A corner where three or five patches meet can still show a kink. Move it away from a long highlight.

On the bundled analytic body, 516 quads built from the guides alone stay within 1.2 mm median, 4.7 mm at the 95th percentile and 8 mm maximum of the true surface. That body has clean guides and no trim. Expect more on a real car, where the photo error of the guides dominates.
