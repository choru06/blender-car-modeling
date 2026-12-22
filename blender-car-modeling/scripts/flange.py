"""Turn the lip of a wheel opening inward, with a bend a press can make."""

import math
from cut_nodes import feed, graph, info, link, node, output

BENDS = 4
FADE = 130.0  # mm
SLIDE = 40.0  # mm of skin that slides back to make room for the bend
LIP = 2.5  # mm of flat border before the bend starts


def strip_mm(radius):
    """Width of skin that the bend and its flat border use up beside the opening."""
    return radius * math.pi / 2 + LIP


def arch_points(spec, mm):
    """Points every 5 mm along the evaluated wheel arch lines."""
    import bpy
    import numpy as np

    dg = bpy.context.evaluated_depsgraph_get()
    points = []
    for name in spec["rails"]:
        source = bpy.context.scene.objects[name]
        ob = source.copy()
        ob.data = source.data.copy()  # the drawn line is a tube; measure its middle
        ob.data.bevel_depth = ob.data.extrude = 0.0
        bpy.context.scene.collection.objects.link(ob)
        dg.update()
        ob = ob.evaluated_get(dg)
        me = ob.to_mesh()
        p = np.array([ob.matrix_world @ v.co for v in me.vertices]) * mm
        for e in me.edges:
            a, b = p[list(e.vertices)]
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / 5)))
            points.append(a + (b - a) * (np.arange(n + 1) / n)[:, None])
        ob.to_mesh_clear()
        curve = ob.original.data
        bpy.data.objects.remove(ob.original)
        bpy.data.curves.remove(curve)
    return np.concatenate(points)


def inspect_fold(skin, sheet, spec, points, seams, name, issues):
    """Measure the finished lip: the opening keeps its outline and the lip reaches its depth."""
    import numpy as np
    from mathutils import Vector
    from mathutils.kdtree import KDTree

    from quality import flag

    tree = KDTree(len(points))
    for k, p in enumerate(points):
        tree.insert(Vector(p), k)
    tree.balance()
    away, turned = [], []
    full = spec["clear_mm"] + FADE
    for p in points:
        if seams.find(Vector(p))[2] < spec["clear_mm"]:
            continue
        # Seen square to the skin the opening must end where the body ended, at whatever depth the
        # lip has. What the body itself misses of the arch line is not caused by the lip.
        inward = -skin.tree.find_nearest(Vector(p))[1]
        steps = np.linspace(0.0, spec["width_mm"], 41)
        found = min(sheet.tree.find_nearest(Vector(p) + inward * s)[3] for s in steps)
        away.append(max(0.0, found - skin.tree.find_nearest(Vector(p))[3]))
        if seams.find(Vector(p))[2] > full:
            inside = Vector(p) + inward * spec["width_mm"] * 0.6
            turned.append(sheet.tree.find_nearest(inside)[3] < 0.3 * spec["width_mm"])
    report = dict(samples=len(away), width_mm=spec["width_mm"], radius_mm=spec["radius_mm"])
    if not away:
        return report, tree
    report["outline_mm"] = float(max(away))
    if turned:
        report["folded_share"] = float(np.mean(turned))
        if report["folded_share"] < 0.9:
            flag(
                issues,
                "ARCH_LIP_MISSING",
                name,
                "Part of the wheel arch has no inner lip. Check that the arch lines lie on the opening.",
                folded_share=report["folded_share"],
            )
    allowed = 0.5
    if max(away) > allowed:
        flag(
            issues,
            "ARCH_OUTLINE_MOVED",
            name,
            "The folded lip leaves the wheel arch line. Use a smaller flange radius or width.",
            xyz_m=points[int(np.argmax(away))] / 1000,
            distance_mm=float(max(away)),
            allowed_mm=allowed,
        )
    return report, tree


def fold_in(obj, spec, mm, ctrl, before):
    """Live fold along the rim beside the given arch curves. It keeps the silhouette of the opening."""
    import bpy

    g = graph(obj, "01 | Arch flange", True)

    def m(op, a, b=None, c=None):
        n = node(g, "ShaderNodeMath", 0, 0)
        n.operation = op
        for sock, v in zip(n.inputs, (a, b, c)):
            if isinstance(v, bpy.types.NodeSocket):
                feed(g, v, sock)
            elif v is not None:
                sock.default_value = v
        return n.outputs[0]

    def v(op, a, b=None):
        n = node(g, "ShaderNodeVectorMath", 0, 0)
        n.operation = op
        feed(g, a, n.inputs[0])
        if isinstance(b, bpy.types.NodeSocket):
            feed(g, b, n.inputs["Scale" if op == "SCALE" else 1])
        elif b is not None:
            n.inputs["Scale"].default_value = b
        return n.outputs["Value" if op in ("DOT_PRODUCT", "DISTANCE", "LENGTH") else "Vector"]

    def on(value, domain, kind="FLOAT_VECTOR"):
        n = node(g, "GeometryNodeFieldOnDomain", 0, 0)
        n.data_type, n.domain = kind, domain
        feed(g, value, n.inputs["Value"])
        return n.outputs[0]

    whole = node(g, "NodeGroupInput", 0, 0).outputs[0]
    curves = node(g, "GeometryNodeJoinGeometry", 0, 0)
    for name in spec["rails"]:
        feed(g, info(g, bpy.context.scene.objects[name], 0, 0), curves.inputs[0])
    line = node(g, "GeometryNodeCurveToMesh", 0, 0)
    feed(g, curves.outputs[0], line.inputs["Curve"])
    near = node(g, "GeometryNodeProximity", 0, 0, "Beside the arch")
    near.target_element = "EDGES"
    feed(g, line.outputs[0], near.inputs[0])
    position = node(g, "GeometryNodeInputPosition", 0, 0).outputs[0]
    rim = m("LESS_THAN", node(g, "GeometryNodeInputMeshEdgeNeighbors", 0, 0).outputs["Face Count"], 1.5)
    ends = node(g, "GeometryNodeInputMeshEdgeVertices", 0, 0)
    along = v("NORMALIZE", v("SUBTRACT", ends.outputs["Position 2"], ends.outputs["Position 1"]))
    # The sill also starts at the arch. Its edges point another way than the nearest arch line.
    feet = []
    for way in (-10.0, 10.0):
        aside = node(g, "GeometryNodeProximity", 0, 0, "A little farther along")
        aside.target_element = "EDGES"
        feed(g, line.outputs[0], aside.inputs[0])
        feed(g, v("ADD", position, v("SCALE", along, way / mm)), aside.inputs["Sample Position"])
        feet.append(aside.outputs["Position"])
    # Past the end of the arch line both feet stay on its last point.
    run = v("SCALE", v("SUBTRACT", feet[1], feet[0]), mm / 20.0)
    level = m("GREATER_THAN", m("ABSOLUTE", v("DOT_PRODUCT", run, along)), 0.6)
    chosen = m("MULTIPLY", m("MULTIPLY", rim, m("LESS_THAN", near.outputs["Distance"], 9.0 / mm)), level)
    grown = None
    if spec.get("stops"):
        # Beside a panel corner the lip lies flat and turns in over FADE mm. Sheet metal cannot jump
        # from flat to a right angle, and the fold must not have a loose end there.
        far = node(g, "GeometryNodeProximity", 0, 0, "Clear of corners")
        far.target_element = "POINTS"
        feed(g, info(g, spec["stops"], 0, 0), far.inputs[0])
        ramp = node(g, "ShaderNodeMapRange", 0, 0, "Opening of the fold")
        ramp.interpolation_type = "LINEAR"
        feed(g, far.outputs["Distance"], ramp.inputs["Value"])
        ramp.inputs["From Min"].default_value = spec["clear_mm"] / mm
        ramp.inputs["From Max"].default_value = (spec["clear_mm"] + FADE) / mm
        grown = ramp.outputs["Result"]
    corner = node(g, "GeometryNodeCornersOfEdge", 0, 0)
    face = node(g, "GeometryNodeFaceOfCorner", 0, 0)
    feed(g, corner.outputs["Corner Index"], face.inputs["Corner Index"])
    middle = node(g, "GeometryNodeFieldAtIndex", 0, 0)
    middle.data_type, middle.domain = "FLOAT_VECTOR", "FACE"
    feed(g, position, middle.inputs["Value"])
    feed(g, face.outputs["Face Index"], middle.inputs["Index"])
    out = v("SUBTRACT", position, middle.outputs[0])
    out = v("SUBTRACT", out, v("SCALE", along, v("DOT_PRODUCT", out, along)))
    out = on(v("SCALE", v("NORMALIZE", out), chosen), "EDGE")
    normal = node(g, "GeometryNodeInputNormal", 0, 0).outputs["Normal"]
    keep = node(g, "GeometryNodeCaptureAttribute", 0, 0, "Frame of the lip")
    keep.domain = "POINT"
    keep.capture_items.new("VECTOR", "Out")
    keep.capture_items.new("VECTOR", "Normal")
    keep.capture_items.new("FLOAT", "Grown")
    keep.capture_items.new("VECTOR", "Start")
    feed(g, whole, keep.inputs["Geometry"])
    square = v("SUBTRACT", out, v("SCALE", normal, v("DOT_PRODUCT", out, normal)))
    feed(g, v("NORMALIZE", square), keep.inputs["Out"])
    feed(g, normal, keep.inputs["Normal"])
    feed(g, position, keep.inputs["Start"])
    if grown is not None:
        feed(g, grown, keep.inputs["Grown"])
    else:
        keep.inputs["Grown"].default_value = 1.0
    pick = node(g, "GeometryNodeCaptureAttribute", 0, 0, "Rim to fold")
    pick.domain = "EDGE"
    pick.capture_items.new("BOOLEAN", "Rim")
    feed(g, keep.outputs["Geometry"], pick.inputs["Geometry"])
    feed(g, chosen, pick.inputs["Rim"])
    radius = node(g, "ShaderNodeValue", 0, 0, "Bend")
    link(radius.outputs[0], "default_value", ctrl, "Flange radius", 1 / mm)
    width = node(g, "ShaderNodeValue", 0, 0, "Depth of the flange")
    link(width.outputs[0], "default_value", ctrl, "Flange width", 1 / mm)
    o, n, open_ = keep.outputs["Out"], keep.outputs["Normal"], keep.outputs["Grown"]
    start = keep.outputs["Start"]
    full = m("MULTIPLY", open_, math.pi / 2)
    deep = m("MULTIPLY", open_, open_)  # the turn leads, the depth follows
    rest = m("SUBTRACT", m("SUBTRACT", width.outputs[0], radius.outputs[0]), LIP / mm)
    flat = m("ADD", m("MULTIPLY", rest, deep), LIP / mm)
    # The bent strip keeps its length, so a shallow bend is a wide one and never a crease.
    full = m("MAXIMUM", full, 0.002)
    bend = m("DIVIDE", m("MULTIPLY", radius.outputs[0], math.pi / 2), full)
    reach = m("ADD", m("MULTIPLY", bend, m("SINE", full)), m("MULTIPLY", flat, m("COSINE", full)))
    # Pull the sheet back from the opening so the finished fold keeps its outline. The rows behind
    # the rim slide with it on the same skin; moving the rim alone would fold it over its neighbours.
    border = node(g, "GeometryNodeSeparateGeometry", 0, 0, "Rim only")
    border.domain = "EDGE"
    feed(g, pick.outputs["Geometry"], border.inputs["Geometry"])
    feed(g, pick.outputs["Rim"], border.inputs["Selection"])
    here = node(g, "GeometryNodeSampleNearest", 0, 0)
    here.domain = "POINT"
    feed(g, border.outputs["Selection"], here.inputs["Geometry"])

    def there(value, kind):
        n = node(g, "GeometryNodeSampleIndex", 0, 0)
        n.data_type, n.domain = kind, "POINT"
        feed(g, border.outputs["Selection"], n.inputs["Geometry"])
        feed(g, value, n.inputs["Value"])
        feed(g, here.outputs["Index"], n.inputs["Index"])
        return n.outputs[0]

    gone = v("LENGTH", v("SUBTRACT", position, there(position, "FLOAT_VECTOR")))
    hold = m("MAXIMUM", m("SUBTRACT", 1.0, m("DIVIDE", gone, SLIDE / mm)), 0.0)
    pull = m("MULTIPLY", m("MULTIPLY", hold, hold), m("MULTIPLY", there(reach, "FLOAT"), -1.0))

    def on_skin(p):
        n = node(g, "GeometryNodeProximity", 0, 0, "Stay on the skin")
        n.target_element = "FACES"
        feed(g, whole, n.inputs[0])
        feed(g, p, n.inputs["Sample Position"])
        return n.outputs["Position"]

    slid = on_skin(v("ADD", position, v("SCALE", there(o, "FLOAT_VECTOR"), pull)))
    back = node(g, "GeometryNodeSetPosition", 0, 0, "Keep the outline")
    feed(g, pick.outputs["Geometry"], back.inputs["Geometry"])
    feed(g, m("GREATER_THAN", hold, 0.0), back.inputs["Selection"])
    feed(g, slid, back.inputs["Position"])
    mesh, top = back.outputs[0], pick.outputs["Rim"]
    for i in range(BENDS + 1):
        extrude = node(g, "GeometryNodeExtrudeMesh", 0, 0, f"Fold {i + 1}")
        extrude.mode = "EDGES"
        feed(g, mesh, extrude.inputs["Mesh"])
        feed(g, top, extrude.inputs["Selection"])
        extrude.inputs["Offset Scale"].default_value = 0.0
        # Every row starts from the skin above it and sinks by the depth of the bend there. So a lip
        # that still lies flat is the skin itself, and the last row always ends on the arch line.
        turn = m("MULTIPLY", full, min(i + 1, BENDS) / BENDS)
        left = m("SUBTRACT", reach, m("MULTIPLY", bend, m("SINE", turn)))
        sunk = m("MULTIPLY", bend, m("SUBTRACT", 1.0, m("COSINE", turn)))
        if i == BENDS:
            left = 0.0
            sunk = m("ADD", sunk, m("MULTIPLY", flat, m("SINE", full)))
        above = on_skin(v("SUBTRACT", start, v("SCALE", o, left)))
        row = node(g, "GeometryNodeSetPosition", 0, 0, f"Row {i + 1}")
        feed(g, extrude.outputs["Mesh"], row.inputs["Geometry"])
        feed(g, extrude.outputs["Top"], row.inputs["Selection"])
        feed(g, v("SUBTRACT", above, v("SCALE", n, sunk)), row.inputs["Position"])
        mesh, top = row.outputs[0], extrude.outputs["Top"]
    join = node(g, "GeometryNodeMergeByDistance", 0, 0, "Close the tapered start")
    join.inputs["Distance"].default_value = 0.01 / mm
    feed(g, mesh, join.inputs["Geometry"])
    mesh = join.outputs[0]
    smooth = node(g, "GeometryNodeSetShadeSmooth", 0, 0)
    feed(g, mesh, smooth.inputs[0])
    output(g, smooth.outputs[0], 0)
    from cut_nodes import arrange

    arrange(g)
    obj.modifiers.move(len(obj.modifiers) - 1, [x.name for x in obj.modifiers].index(before))
    return obj.modifiers["01 | Arch flange"]

