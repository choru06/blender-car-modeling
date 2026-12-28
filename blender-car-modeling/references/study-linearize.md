# Measure the effect of your own shape controls

Use a [Study probe](mesh-study.md#try-one-region-repeatedly) with your current XYZ points in input mm. Supply `n` displacements as a NumPy array of shape `(n, len(probe.points), 3)`. Keep locked vertices and mirrored seam Y displacements zero.

~~~python
import numpy as np

err, J = probe.linearize(points)           # omit points to use probe.points
n = len(modes)
A = J @ modes.reshape(n, -1).T            # one column per control
usable = np.isfinite(err) & (J.getnnz(axis=1) > 0)
predicted = err + A @ step                # your small coefficient changes
trial = points + np.einsum("i,ijk->jk", step, modes)
actual = probe.residuals(trial)
~~~

This replaces one finite-difference scan per mode with a single scan and a sparse product. No geometry changes. `err` matches `probe.residuals(points)` in guide, feature and mark order. Positive means right or down per 1000 px of image width. Held marks never enter the calculation. If your loop disables a feature, set `usable[probe.marks[view, feature]] = False` and apply the same mask to `err` and `A`.

`J` is a SciPy CSR matrix with one row per mark and columns in `probe.points.ravel()` order. Each row touches at most two XYZ vertices. The calculation fixes the winning edge, lets the intersection slide along it and uses perspective-correct weights. Reflections map back to the original vertices. Leave the bounds-to-axles shift to the probe.

- Misses keep NaN. Stationary winners, exact ties with stationary parts and off-image hits give zero rows. The same applies to grazing edges (absolute screen slope above 8) and intersections outside or within `1e-8` of either end in edge fraction. Residuals stay unclipped. Use `usable` for local predictions and track all marks for coverage and regression checks.
- Among coincident moving edges the scan picks the nearest depth, then keeps one edge on a depth tie. Another edge can win after a tiny move. Compare `actual` and `predicted` by `probe.marks[view, feature]`. If they disagree, try a smaller step in both directions, downweight unstable rows and relinearize at the new points. Reject lost coverage and inspect `probe.review(trial)` for folds and regressions before adopting an edit.
