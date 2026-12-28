# Fit one authored rail to photo marks

For smooth, anchored corrections on a window outline, start with [refine_rail](section-rails.md). Use the controls below for your own displacements.

Both proposal methods check the final polyline for self-intersection and flag support transfers to a distant segment at a turnback. Inspect the actual spline and all panel intersections separately.

Put `scripts` on the Python path. `RailResidual(reference_file, feature, views=None, *, miss=None)` reads a [shape reference](shape.md#freeze-the-drawing) once. Use calibrated pinhole cameras as in [Guides](photo-guides.md). Only NumPy is required for the measurement.

Pass an ordered, open N×3 polyline in axle-centred mm on the photographed side. Keep all stations in front of each selected camera. Sample your own spline first and split at gaps. The helper neither mirrors nor edits the rail. It measures the rail alone, without checking visibility against other parts.

- Only explicit `"use":"guide"` views with this feature contribute. `views` filters by name. Held marks are ignored even if requested. An empty selection or a guide sharing a held camera pose or photo raises `ValueError`. Photo checks compare resolved paths, declared SHA-256 values and available file contents.
- `err = fit(points_mm)` gives one signed number per mark in reference view and mark order. At the mark's X, `up` takes the least projected Y and `down` the greatest. At its Y, `left` takes the least X and `right` the greatest. Each error is `(projected - marked) * 1000 / native_width`. Positive means down or right.
- A missed scan stays in place as NaN. Set `miss=30` for a constant finite penalty in the same units. A constant gives no direction back to the mark. Start with a rail spanning the marks and check coverage again with the default. Use `fit.by_view(points_mm)` or slice existing errors with `err[fit.slices["P1"]]`.

## Try a small correction with NumPy

Supply K displacements in mm as a K×N×3 array. Each one describes a shape you permit in either direction. Zero all modes at locked stations. Choose the photographed side yourself. The helper adds no controls or reflections.

~~~python
import numpy as np
from rail_residual import RailResidual

fit = RailResidual("given.json", "rear arch")
base = np.asarray(opening_mm, dtype=float)
x, y, z = base.T
t = (x - x[len(x) // 2]) / 510          # this arch's station scale
w = np.clip((z - 370) / 500, 0, 1)      # anchor the legs
modes = np.zeros((4, *base.shape))
modes[0, :, 2] = 10 * w                 # crown rise
modes[1, :, 2] = 10 * w * t             # taper
modes[2, :, 0] = 10 * w * t             # spread
modes[3, :, 1] = -10 * w                # shoulder roll
candidate, info = fit.propose(base, modes, max_move_mm=10)
print(info)
~~~

- On success, `candidate = base + np.einsum("k,kij->ij", info["coefficients"], modes)`. Each coefficient stays in [−1, 1]. The total motion of each station is capped at `max_move_mm` (default 10). Inspect `peak_mm` and each guide's [before, after] `rms` per 1000 px of width.
- Each guide independently predicts a signed step per mode from local finite differences. Keep only directions that agree and lower RMS in **every** guide without increasing P95 or peak absolute error. Refit surviving modes together per photo, cross-check those predictions and reproject the median step. A denser trace gets no extra vote. For each guide, `cross_rms` is its worst RMS under steps fitted to other guides individually.
- For the base, every per-guide prediction (single and joint) and the final step, the sampled outer intersections must lie inside each image (`0 ≤ x < width`, `0 ≤ y < height`). Unsampled rail ends may extend outside. Each mark initially within its guide feature's positive `per_1000` tolerance must stay within it. Zero or omitted means no limit. These checks apply only to `propose`. Raw measurements retain signed errors even for off-image hits, without clipping.
- A refusal returns the original input object with `accepted=False` and a `reason`. One guide, duplicate poses or photos, crossing angles ≤3° at moving stations and missed scans can all block a proposal. A finite `miss` never masks missing evidence. After normalizing modes to 1 mm peak travel, the sensitivity checks use a minimum singular value of 0.01 in RMS error units and a maximum condition number of 30. Malformed inputs raise `ValueError`.

In one local trial with these modes the single-guide front arch stayed fixed. On the rear arch only shoulder roll survived (3.37 mm peak). Guide P95 fell from 2.95 to 2.77 on P1 and 2.31 to 1.33 on P3. The first P1 mark still worsened by 0.83. Inspect individual errors with `by_view`. All guides influence mode selection. Freeze the candidate and check independent photos, adjacent joins and section shape before adopting it.

## Use a custom loss

This optional SciPy example uses the raw errors without the proposal checks. It adjusts three height offsets along an existing roofline. Each 12 mm departure from the authored heights adds a unit residual. Choose those anchors and bounds for your own design.

~~~python
import numpy as np
from scipy.optimize import least_squares
from rail_residual import RailResidual

fit = RailResidual("given.json", "roof", views=["P1", "P3"], miss=30)
base = np.asarray(roof_mm, dtype=float)  # your ordered samples
t = np.linspace(0, 1, len(base))

def trial(dz):
    q = base.copy()
    q[:, 2] += np.interp(t, [0, 0.5, 1], dz)
    return q

def loss(dz):
    return np.r_[fit(trial(dz)), dz / 12]

result = least_squares(loss, np.zeros(3), bounds=(-30, 30))
candidate = trial(result.x)
print(fit.by_view(candidate))
~~~
