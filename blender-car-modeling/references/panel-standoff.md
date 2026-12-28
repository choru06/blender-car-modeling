# Is the trim still outside the panel?

An unchanged silhouette can hide a buried moulding. Use the two **specific** sheet patches that meet at the detail. A badge with sides perpendicular to the carrier needs a separate seating surface.

~~~python
panel, trim = "Quarter - Arch shoulder", "Shut lines - Rear latch"
out = [0, 1, 0]  # outward on the right side
print(s.standoff(panel, trim, out))
trial, r = s.reflow(panel, max_move_mm=20, clearance=[(trim, out, 0.6)])
print(r["status"], r.get("clearance"))
~~~

- Supply a finite, nonzero direction. For a left-hand mirror choose both names with `~` and reverse the Y component. The unit vector points from the panel toward the trim. A positive `minimum_mm` places the trim ahead of the panel wherever their projections overlap. A negative value puts some trim behind the panel on that axis. A zero can be simple contact. `NO_FOOTPRINT` gives no clearance information.
- Each quad contributes both possible diagonals. Over a projected triangle pair, depth difference is linear plus a constant. Its extremes lie at contained corners and projected edge crossings. The range covers all such triangle pairs, including internal diagonals and coincident contours. The actual triangulation can have a narrower range. `panel_face` and `trim_face` are local quad IDs. The triangle lists index the four corners of each face. Both witness points are in axle-centred mm.
- A [reflow](panel-flow.md) guard takes a list of `(name, out, minimum_mm)`. Choose a limit suited to the assembly. A candidate with a lower minimum or lost overlap is refused. Read the first failing witness. A nonoverlapping starting pair or an edge-on or concave projected quad raises an error. Split at the roll and inspect adjacent surfaces separately. Keep the query local, at most 100,000 quads per patch, 24 million face pairs before culling and 80,000 overlapping box pairs.
- In one development test a 30 mm reflow cap left all 123 projected marks unchanged. The rear accent's minimum over both diagonals went from −0.385 to −0.522 mm. The trial was refused. Lifting the affected trim stations by up to 1.28 mm with fixed endpoints and retesting the panel gave +0.730 mm. These are design-test distances on the model.

The distance is directional. It does not measure shortest 3D distance, confirm edge coverage, prove collision freedom during articulation or include subdivision. Inspect the assembled evaluated mesh and the actual motion separately.
