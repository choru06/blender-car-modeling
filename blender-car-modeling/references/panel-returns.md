# Roll two sides of an existing shut line

Starting from one intact regular sheet? Use [PanelPlan](panel-plan.md) to replace the master with two jointly controlled skins. Here the two physical borders already exist.

Use `panel_returns.returns` on two open exterior borders in mm. Author the
opening first. Match the N stations in order, with **along × (B − A)**
pointing outside. On a +Y door side, walk up from the sill with the front
door first. Supply the expected exterior direction and two distinct owners.

In this [Study](mesh-study.md) example the last row of `front` and the
first row of `rear` face each other. The settings are illustrative. Inspect
the result before adding it to a separate trial.

~~~python
from panel_returns import returns

a, b, info = returns(front[-1], rear[0], [0, 1, 0],
                     owners=("Front door", "Rear door"),
                     radius_mm=1., depth_mm=7., segments=4, min_clear_mm=1.)
print(info["width_mm"], info["clear_mm"], info["spans"])
~~~

Each editable array is `(segments + 2, N, 3)`. Row 0 copies the exact exterior
edge. The next 3–32 spans sample a quarter circle, tangent to the estimated
skin and then to the wall. The last span continues straight inward to
`depth_mm` **including** the radius. For separate patches use the returned
winding hints. A deep wall can be edge-on to the exterior direction.

~~~python
for rows, owner, view in zip((a, b), info["owners"], info["out"]):
    trial.grid(rows, view, name=owner + " return", owner=owner,
               role="body", material="paint", mirror=True)
print(trial.topology())
trial.save_blend("returns-01.blend", uv="charts")
~~~

For a shared edge on each panel, extend its own grid before adding it.
Use `np.concatenate([front, a[1:]])` and `np.concatenate([b[:0:-1], rear])`
with the original skin winding checked, or [stitch](artist.md#share-only-intended-boundaries)
each strip to its own border. Keep the two owners separate. Build any seal
behind the walls and assign its mounting explicitly.

## Inspect the section

- `width_mm` gives the minimum and maximum station widths perpendicular to
  the centreline tangent. `max_skew_deg` measures departure from square.
  Longitudinal mismatch earns no extra room.
- `gap_bound_mm` and `clear_mm` are conservative lower bounds for the original
  opening and the space left between strips. The latter must reach
  `min_clear_mm`. Check the limiting zero-based span indices in `spans` (A, B).
  A pair of local width axes bounds all vertices of each nearby span pair,
  including different spans. Both triangle diagonals stay within those bounds.
- `min_corner` is the smaller signed quad corner score. A score below 0.3,
  projected fold or crossing, uncertain clearance, sharp turn or poor station
  pairing raises `ValueError`. Correct the controls or split at a natural
  break. The function never moves the opening or shrinks the radius.

The frame uses the gap as a local skin secant. Check flushness and actual
skin tangents separately. A sweeping or twisted seam can fail a conservative
projection even when clear. Recheck [UVs](study-uv.md), thickness, end caps,
neighbouring parts, subdivision and moving clearance on the assembled model.
