# Estimate a hidden run without inventing evidence

You choose what a line does. A camera silhouette slides, a stamped shoulder changes the section, a panel joint lies **on** the sheet. These are different constraints. Keep the original observations. Every proposal needs another view or an independent section before it becomes a measurement.

## A hidden stretch between two rails

Use `python -B $T infer propose.json proposed --compact`. File paths are relative to the job JSON. Use the [example](quarter/propose.json) with the [measured stations](quarter/observed.json). `study` runs it from a working copy.

~~~json
{"lines":"observed.json","requests":{"Highlight":{"kind":"bone","rails":["Sill","Belt"],"at_x_mm":[-150,0,150]}}}
~~~

All three lines are XYZ arrays in mm. Supply at least three observed anchors for Highlight, ordered by increasing X. Pick lower and upper rails spanning the requested locations. The tool transfers relative height and signed relief along a changing body section. For glass use Belt and RoofEdge to transfer inward lean. Other kinds are shoulder, bone, undercut and light_catcher. Use separate runs at a corner, fade or change of section. Never extrapolate past anchors.

Read withheld_max_mm in report.json. It tests the result after excluding each interior anchor. It cannot prove what happens in the hidden region. proposals.json contains original anchors and proposed samples. Keep the alternative if both are plausible.

## Openings and joints

Use an existing uncut **full live** result as body. A gap, graphic or opening takes ordered uv_mm in a registered orthographic plane. Right and left use XZ, front and rear use YZ, top uses XY. These are mm, not photo clicks. The tool intersects the outermost triangle on the requested half of the chosen material. Split at occlusions and overhangs. A ray through a hole is unresolved.

~~~json
{"body":"master","blend":true,"requests":{"Arch":{"kind":"opening","view":"right","material":"paint","uv_mm":[[-420,350],[-350,570],[-210,705],[0,750],[210,705],[350,570],[420,350]],"rows_mm":[32,70]}}}
~~~

Positive row offsets go left along the path in the UV plane. Reverse sign for the other side. Use more contour samples where the tangent changes fast. The paired quad strip is a separate candidate. Decide which rows survive, where they turn into the wing and how to terminate them. `blend` writes Proposals.blend with estimates hidden from render.

## Keep an existing sheet under a new gap

Add this to live.json only for an ordinary gap crossing a continuous exterior. See [retain.json](quarter/retain.json).

Fairing can change a projected line before the rolled edges are built. After an accepted retention solve, the guide is sampled against the uncut master again. Only the requested depth axis can move. Endpoints and tied junctions stay put. Missing coverage or a correction over the cap holds the guide. See `projection.retention.final_rails`, then compare the resulting surface on an independent grid.

~~~json
{"gaps":{"DoorGap":4},"project_gaps":{"master":"master","cuts":{"DoorGap":"right"},"retain":{"view":"right","panels":["Wing","Door"],"cap_mm":6}}}
~~~

`cuts` discards the input view depth **before** welding. Use the +Y half for a mirrored side. A projected gap cannot be a fixed reference or a crease. Without retain, only the input line is projected. With retain, a bounded inverse subdivision solve moves free mirrored controls in depth on the named panels. It locks non-gap guides, pins, creases and borders with other panels. Inspect projection.retention, especially missed samples. A changed master or edit needs a fresh comparison. Use [delta](production.md) on the evaluated result. Do not use this on an intentional offset, changing material, stamped recess or a compound silhouette.
