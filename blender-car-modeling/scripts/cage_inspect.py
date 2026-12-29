"""World-space density and actual modifier settings. Thin returns can be intentional."""

import numpy as np

from quality import check, flag


def inspect(obj, spec, issues, mm):
    me = obj.data
    xyz = np.empty(len(me.vertices) * 3, "f")
    me.vertices.foreach_get("co", xyz)
    linear = np.asarray(obj.matrix_world, dtype=float)[:3, :3]
    p = xyz.reshape(-1, 3) @ linear.T * mm
    rows = np.empty((len(me.edges), 2), "i")
    me.edges.foreach_get("vertices", rows.ravel())
    lengths = np.linalg.norm(p[rows[:, 0]] - p[rows[:, 1]], axis=1)
    stack = []
    for m in obj.modifiers:
        if m.type not in ("BEVEL", "SUBSURF"):
            continue
        entry = dict(type=m.type, name=m.name, render=m.show_render, preview=m.show_viewport)
        if m.type == "BEVEL":
            entry.update(
                mode=m.limit_method, amount_type=m.offset_type, segments=m.segments, clamp=m.use_clamp_overlap
            )
            # A width setting is not a measured fillet radius. Percentage always stays dimensionless.
            if m.offset_type == "PERCENT":
                entry["percent"] = m.width_pct
            else:
                entry["local_width_mm"] = m.width * mm
            if m.limit_method == "WEIGHT":
                entry["edge_attribute"] = getattr(m, "edge_weight", "bevel_weight_edge")
        else:
            entry.update(type_name=m.subdivision_type, levels=m.levels, render_levels=m.render_levels)
        stack.append(entry)

    def positives(name):
        x = me.attributes.get(name)
        if x is None or x.domain != "EDGE" or x.data_type != "FLOAT":
            return np.zeros(len(rows), bool)
        bits = np.empty(len(rows), "f")
        x.data.foreach_get("value", bits)
        return bits > 0

    creased = positives("crease_edge")
    beveled = np.zeros(len(rows), bool)
    for entry in stack:
        if entry.get("edge_attribute") and entry["render"]:
            beveled |= positives(entry["edge_attribute"])
    both = np.where(creased & beveled)[0]
    info = dict(
        stack=stack,
        scale=np.linalg.svd(linear, compute_uv=False).tolist(),
        crease_edges=int(creased.sum()),
        weighted_bevel_edges=int(beveled.sum()),
        overlap_edge_ids=both[:12].tolist(),
    )
    if len(lengths):
        info["edge_mm_p05_p50_p95"] = np.percentile(lengths, [5, 50, 95]).tolist()
    # Compare long/short edges of each quad in world mm. Do not conflate this
    # with corner angles or a Jacobian metric.
    quads = np.asarray([f.index for f in me.polygons if len(f.vertices) == 4], int)
    if len(quads):
        starts = np.empty(len(me.polygons), "i")
        me.polygons.foreach_get("loop_start", starts)
        ids = np.empty(len(me.loops), "i")
        me.loops.foreach_get("edge_index", ids)
        span = lengths[ids[starts[quads, None] + np.arange(4)]]
        ratio = span.max(axis=1) / np.maximum(span.min(axis=1), 1e-10)
        worst = quads[int(ratio.argmax())]
        info.update(
            edge_ratio_p95=float(np.percentile(ratio, 95)),
            max_edge_ratio=float(ratio.max()),
            longest_ratio_face=int(worst),
        )
        if "max_edge_ratio" in spec:
            limit = spec["max_edge_ratio"]
            check(type(limit) in (int, float) and np.isfinite(limit) and limit >= 1, "Use a finite ratio >= 1")
            if ratio.max() > limit:
                flag(
                    issues,
                    "CAGE_SPACING",
                    obj.name,
                    "Inspect the long quad. Keep intentional support rows local.",
                    "REVIEW",
                    face=int(worst),
                    count=int((ratio > limit).sum()),
                    ratio=float(ratio.max()),
                )
    return info
