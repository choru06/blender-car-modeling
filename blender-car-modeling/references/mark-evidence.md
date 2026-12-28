# Check which boundary a mark follows

Before moving a panel, inspect the disputed scan in a [mesh study](mesh-study.md).
Use the original zero-based mark index, including any earlier misses.

~~~python
r = s.evidence("P4", "liftgate", 2)  # JSON-ready, no file written
if r["state"] == "CHECK_BOUNDARY":
    print(r["part"], r["pair_px"])
    s.evidence("P4", "liftgate", 2, "gate-scan.png")
~~~

The left crop preserves the guide pixels at 1:1. The right crop adds a cyan
diamond for the projected support and a coral ring for the mark. Follow each
edge across the clean crop. Check where it meets the neighboring glass, trim
or panel in another working angle. A selected support may be hidden.

- `edge` is the requested extremum. The profile runs along increasing `axis`,
  right for x or down for y. `station_px` fixes the other coordinate. The scan
  uses its integer row or column. `shift_px` is mark minus projection.
- `part` is the selected contour. `at_projection` and `at_mark` are the frontmost
  modeled parts along the corresponding subpixel camera rays. A background
  or grazing hit may give null. `hidden_by` flags a surface over 0.1 mm ahead
  of the selected edge in axial depth (`ahead_mm`). The test treats glazing as
  opaque. Confirm visibility and the chosen feature parts before moving the body.
- Green ticks show up to six `candidates`. At `at_px` = k, `delta_gray` is
  gray[k] minus gray[k−1] on the central scan. `lines` counts agreeing scans
  out of 13. `slope` estimates the change in edge position per adjacent scan.
- `CHECK_BOUNDARY` flags two separated breaks near the endpoints.
  `pair_px` lists the projection-side break first, then the mark-side break.
  Each must be within 40% of the gap, capped at 18 px along the scan and
  10 px normal to the local track.
  For example, a projection at y = 1200.17 and a mark at 1238.09 may have
  nearby breaks at 1201 and 1239. Neither break identifies the physical edge.
  Reflections and background lines can persist across scans.
- `UNRESOLVED` gives a `reason`. The local test covers gaps of 12–192 native
  pixels. It requires jumps of at least 10 gray levels, a three-pixel change
  of at least 28 and consistent polarity on at least 10 scans. Border scans,
  clutter and narrow paired highlights can remain unresolved.

Only the requested guide is decoded. A missing projection or photo, an
off-frame projection or an excessive gap returns a report without a PNG.
Choose a fresh PNG path. Neither state validates depth, changes a mark or
authorizes a geometry edit.
