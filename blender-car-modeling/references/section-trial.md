# Try a bounded local change across panels

Use after [diagnosing](mesh-study.md#find-the-patch-that-sets-the-contour) a working feature. Choose the direction and support from the design. A roof adjustment may allow only Z. An arch correction should usually keep the wheel and sill in place.

~~~python
candidate, r = s.try_section("P2", "rear arch", axes="XZ",
                             radius=[300, 285, 300], max_mm=12)
if r["proposed"]:
    print(r["pair"], r["before"], r["after"], r["opposing"])
    candidate.review_sheet("trial", previous="first", cache=False)
else:
    print(r["reason"], r.get("inspect"))
~~~

Inspect both shots, the opposite side and the associated trim. Keep the original variable until the visual review is complete. A refusal returns the same Study. A proposal is a **separate** Study. Neither launches Blender.

- Choose the zero-based `index` or omit it for the largest covered error on the feature. Check misses first. Use `s.evidence(view, feature, index, "crop.png")` for an [ambiguous boundary](mark-evidence.md). Two strong transitions can put a correction on hold. No confusion warning establishes that the correct edge was marked.
- The movement follows a smooth, compact ellipsoid. Supply three positive XYZ radii and a Euclidean limit `max_mm` up to 100. Axes are distinct uppercase letters. Positive Y moves out on both sides, fading at the centre. The field reaches **all** nearby parts. Wheels with role `wheel` and optional `lock=["Sill*", "owner:lamp"]` stay fixed. Matching controls on neighboring panels are pinned at locked vertices within 0.001 mm. Check `parts`, owner boundaries and clearances.
- `nearby` searches for the nearest hit on the **same named feature and source patch** inside half the ellipsoid in another working view. Camera rays must differ by over 8° away from parallel and antiparallel. Explicit mirrors use reflected rays. A byte-identical second photo cannot support the target. The paired hit is a nearby surface sample, never a triangulated tie.
- `before` and `after` use projected minus marked pixels per 1000 of width. `response_per_mm` shows that error and its local XYZ derivatives with disabled axes at zero. `shift_mm` gives the centre motion parameter. `motion_mm` measures peak vertex travel. `response` counts affected scans. `opposing` flags views with greater weighted squared error. Check individual changes in `candidate.diagnose(samples=True)`.
- The trial seeks two local improvements, lower weighted error in those views and overall, no lost marks, no new tolerance failure, and a per-mark increase within `harm` (default 1 per 1000). It also checks the paired support again, relative edge length change (`strain=.12`), [folds](mesh-study.md#check-folds-even-when-the-guide-is-unchanged) and the outer body envelope. Existing excess sets a ceiling. Mirrors, aerials, wheels and interior are outside this dimensional check.

The two supporting hits must be in frame before and after a proposal. A common camera centre cannot corroborate itself through a mirror. The review tracks contributing edges and rejects discontinuous support jumps. Only the target and its inspected local matches can pull the panel. Other samples can veto damage but do not earn an improvement. Newly covered marks are listed in `gained` with their signed error and budget. Check every unbudgeted gain.

Unobserved depths remain uncertain. Check section shape, silhouette, highlights, joins, possible self-intersections and the evaluated assembly independently. For one authored curve use [refine_rail](section-rails.md). For surface flow at fixed borders use [reflow](panel-flow.md).
