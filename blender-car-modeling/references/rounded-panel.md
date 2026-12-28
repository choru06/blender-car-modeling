# Rounded plates, vents and badges

Use a flat cap when the outline has four equal circular fillets. With
`scripts` on the Python path, build the cage in mm and reuse its border
for a return.

~~~python
import numpy as np
from car_tools import rounded_panel

p, q, rim = rounded_panel(520, 110, 10, spans=(20, 6), corner_steps=2)
# Optional 4 mm return. Share the front edge and leave the back open.
back = len(p) + np.arange(len(rim))
wall = np.column_stack((rim, back, np.roll(back, -1), np.roll(rim, -1)))
p = np.vstack((p, p[rim] - [0, 0, 4]))
q = np.vstack((q, wall))
~~~

The cap is centred on XY at Z=0, facing +Z. `rim` contains counterclockwise
vertex IDs starting on the lower left diagonal, with no repeated end.
To mount it, rotate the local axes so X crosses the plate, Y runs up it
and X × Y faces out. Translate to the measured centre and use
`s.add("Plate", p, q)` in a [Study](mesh-study.md).

- Keep the radius positive and below half the shorter side.
- `spans` counts straight intervals along X and Y. Increase the long side
  count if a thin return produces stretched quads.
- `corner_steps` counts equal intervals per 45°. Each quarter has one
  interior valence-three pole. The border samples lie on the circle.
  Subdivision can shift the silhouette.

Use [UV charts](study-uv.md) for the poles and check the mounted cage
with `s.topology()`.
