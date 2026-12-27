# Check a physical interface before styling

Declare only homologous **whole borders** in the shape job. These budgets are illustrative.

```json
{
  "joints": {
    "glass header": {"a":["Windshield","top"], "b":["Roof","bottom"], "tol_mm":0.25, "owners":"same"},
    "roof centre": {"a":["Roof","left"], "b":["Roof~","left"], "tol_mm":0.1, "owners":"same", "max_normal_deg":2},
    "gate shut": {"a":["Gate centre","right"], "b":["Gate end","left"], "gap_mm":3, "tol_mm":0.5, "owners":"different"}
  }
}
```

Use exact patch names, including `~` for a mirror. In sketch order, bottom/top are the first/last rows and left/right the first/last columns. Split partial borders into matching spans before checking.

- `gap_mm` defaults to zero for coincident design lines. Glass and paint can share a line without sharing a tangent. For a real shut line specify the measured gap, a smaller tolerance and different owners. A shared pre-cut centreline alone says nothing about opening clearance.
- Optional `owners` compares the current assembly labels. Use `same` for pieces moving together or `different` across a split. Only request `max_normal_deg` on continuous skin. It samples outward normals from the first inward row at both sets of stations. This cannot establish G2 continuity.
- The check reverses B when that reduces squared endpoint distances. It measures 3D separation at equal fractions of border length, including interior minima between knots. `max_error_mm` is the largest absolute departure from the target. Inspect `worst.s` along A, `actual_mm` and both XYZ positions. `normal_at` locates a separate angle peak. Unequal tessellation can contribute error. This check never welds borders or simulates motion.

Use `joints` in a [shape job](shape.md) with `sketch`. Inspect `report.json` → `joints` for the measured interfaces after any proposed moves. For an existing Blender asset, use the [native audit](production.md) and check the [actual moving assembly](structure.md).
