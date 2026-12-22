"""Live cut stack for Blender 5.3. Master remains untouched. Values in UI are millimeters."""

import math
import bpy
import numpy as np
from quality import check

CLEAR = 0.1  # mm between a skin vertex and either edge line of a cut


def node(g, id, x, y, title=""):
    o = g.nodes.new(id)
    o.location = (x, y)
    o.label = title
    return o


def feed(g, a, b):
    g.links.new(a, b)


def info(g, ob, x, y):
    n = node(g, "GeometryNodeObjectInfo", x, y, ob.name)
    n.transform_space = "RELATIVE"
    n.inputs["Object"].default_value = ob
    n.inputs["As Instance"].default_value = False
    return n.outputs["Geometry"]


def graph(obj, title, source=False):
    mod = obj.modifiers.new(title, "NODES")
    g = bpy.data.node_groups.new(title, "GeometryNodeTree")
    mod.node_group = g
    if source:
        g.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    return g


def output(g, geo, x):
    feed(g, geo, node(g, "NodeGroupOutput", x, 100).inputs[0])


def knob(obj, name, value, low, high, description):
    check(low <= value <= high, name + " outside supported range")
    obj[name] = value
    obj.id_properties_ui(name).update(min=low, max=high, description=description)
    return name


def link(obj, attr, controller, key, scale=1.0, index=None):
    f = obj.driver_add(attr) if index is None else obj.driver_add(attr, index)
    d = f.driver
    d.type = "SCRIPTED"
    variable = d.variables.new()
    variable.name = "value"
    variable.type = "SINGLE_PROP"
    variable.targets[0].id = controller
    variable.targets[0].data_path = '["' + key + '"]'
    d.expression = "value" if scale == 1 else f"value*({scale:.14g})"
    return f


def blank(col, name):
    check(name not in bpy.data.objects, "Duplicate object: " + name)
    ob = bpy.data.objects.new(name, bpy.data.meshes.new(name + " live"))
    col.objects.link(ob)
    return ob


def prepare_rail(item):
    rail = bpy.context.scene.objects[item["rail"]]
    check(
        rail.type == "CURVE" and rail.data.dimensions == "3D" and not rail.modifiers,
        "Use an editable 3D Bezier cutter guide",
    )
    if rail.data.users > 1:
        rail.data = rail.data.copy()
    rail.data.bevel_depth = 0
    rail.data.extrude = 0
    rail.data.offset = 0
    rail.data.resolution_u = max(64, rail.data.resolution_u)
    rail.data.render_resolution_u = rail.data.resolution_u
    for spline in rail.data.splines:
        spline.resolution_u = rail.data.resolution_u
    return rail


def curtain(col, ctrl, item, mm):
    rail = prepare_rail(item)
    rail.data.bevel_object = None
    rail.data.bevel_mode = "ROUND"
    key = item["id"]
    cut = blank(col, "Tool " + key)
    cut.display_type = "WIRE"
    cut.hide_render = True
    cut["reference_rail"] = rail.name
    g = graph(cut, "01 | Sweep " + key)
    src = info(g, rail, -850, 100)
    sample = node(g, "GeometryNodeResampleCurve", -600, 100, "Guide spacing")
    sample.inputs["Mode"].default_value = "Length"
    sample.inputs["Length"].default_value = item.get("pitch_mm", 4.0) / mm
    feed(g, src, sample.inputs["Curve"])
    mesh = node(g, "GeometryNodeCurveToMesh", -360, 100, "Construction edge")
    feed(g, sample.outputs[0], mesh.inputs["Curve"])
    offset = node(g, "GeometryNodeSetPosition", -130, 100, "Begin below skin")
    ex = node(g, "GeometryNodeExtrudeMesh", 100, 100, "Through the outer skin")
    ex.mode = "EDGES"
    feed(g, mesh.outputs[0], offset.inputs["Geometry"])
    feed(g, offset.outputs[0], ex.inputs["Mesh"])
    d = np.array(item["out"], float)
    d /= np.linalg.norm(d)
    depth = knob(
        ctrl,
        "Depth " + key,
        float(item.get("depth_mm", 55)),
        1.0,
        1000.0,
        "Total sweep depth in mm",
    )
    begin = node(g, "ShaderNodeCombineXYZ", -410, -180, "Half reach")
    rise = node(g, "ShaderNodeCombineXYZ", -120, -230, "Full reach")
    for i, val in enumerate(d):
        link(begin.inputs[i], "default_value", ctrl, depth, -0.5 * val / mm)
        link(rise.inputs[i], "default_value", ctrl, depth, val / mm)
    feed(g, begin.outputs[0], offset.inputs["Offset"])
    feed(g, rise.outputs[0], ex.inputs["Offset"])
    output(g, ex.outputs["Mesh"], 360)
    solid = cut.modifiers.new("02 | Gap width", "SOLIDIFY")
    solid.offset = 0.0
    solid.use_even_offset = True
    width = knob(
        ctrl,
        "Gap " + key,
        float(item["gap_mm"]),
        0.15,
        100.0,
        "Nominal full panel gap in mm",
    )
    link(solid, "thickness", ctrl, width, 1 / mm)
    return cut


def weights(obj, cutters, mm, ctrl, spec):
    g = graph(obj, "04 | Cut edge selection", True)
    source = node(g, "NodeGroupInput", -680, 350).outputs[0]
    join = node(g, "GeometryNodeJoinGeometry", -570, -30)
    for i, c in enumerate(cutters):
        feed(g, info(g, c, -870, -i * 340), join.inputs["Geometry"])
    near = node(g, "GeometryNodeProximity", -360, 0, "Distance to groove")
    near.target_element = "FACES"
    feed(g, join.outputs[0], near.inputs[0])
    gate = node(g, "ShaderNodeMath", -100, 0, "On cutting plane")
    gate.operation = "LESS_THAN"
    feed(g, near.outputs["Distance"], gate.inputs[0])
    angle = node(g, "GeometryNodeInputMeshEdgeAngle", -350, -300)
    sharp = node(g, "ShaderNodeMath", -100, -230, "Turn angle")
    sharp.operation = "GREATER_THAN"
    feed(g, angle.outputs["Unsigned Angle"], sharp.inputs[0])
    prop = knob(
        ctrl,
        "Minimum angle",
        float(spec.get("angle_deg", 38)),
        1.0,
        160.0,
        "Minimum angle in degrees for cut-edge bevel",
    )
    link(sharp.inputs[1], "default_value", ctrl, prop, math.pi / 180)
    product = node(g, "ShaderNodeMath", 120, 0, "New cut edges")
    product.operation = "MULTIPLY"
    feed(g, gate.outputs[0], product.inputs[0])
    feed(g, sharp.outputs[0], product.inputs[1])
    merge = node(g, "GeometryNodeMergeByDistance", 125, 385, "Near-cut slivers only")
    # Limit to the contact region and never weld the original cage.
    link(
        merge.inputs["Distance"],
        "default_value",
        ctrl,
        knob(
            ctrl,
            "Seam cleanup",
            float(spec.get("cleanup_mm", 0.12)),
            0.0,
            2.0,
            "Local distance, never across thin sheet layers",
        ),
        1 / mm,
    )
    link(gate.inputs[1], "default_value", ctrl, "Seam cleanup", 1.4 / mm)
    feed(g, source, merge.inputs["Geometry"])
    feed(g, gate.outputs[0], merge.inputs["Selection"])
    store = node(g, "GeometryNodeStoreNamedAttribute", 365, 300, "Bevel weights")
    store.data_type = "FLOAT"
    store.domain = "EDGE"
    store.inputs["Name"].default_value = "cut_weight"
    feed(g, merge.outputs[0], store.inputs[0])
    feed(g, product.outputs[0], store.inputs["Value"])
    output(g, store.outputs[0], 620)


def set_controls(ctrl, spec):
    knob(ctrl, "Bevel", float(spec["bevel_mm"]), 0.01, 20.0, "Outer lip width, in mm")
    knob(ctrl, "Segments", int(spec.get("segments", 4)), 1, 16, "Segments per outer lip")
    knob(ctrl, "Profile", float(spec.get("profile", 0.5)), 0.15, 0.85, "Profile fullness")
    # Folded sheet is round on both sides of the edge.
    knob(ctrl, "Inner", float(spec.get("inner_mm", spec["bevel_mm"])), 0.01, 20.0, "Inner lip width, in mm")
    for item in [*spec["cuts"], *spec.get("corners", [])]:
        k = item["id"]
        knob(
            ctrl,
            "Depth " + k,
            float(item.get("depth_mm", 55)),
            2.0,
            1000.0,
            "Total sweep depth in mm",
        )
        knob(
            ctrl,
            "Pitch " + k,
            float(item.get("pitch_mm", 3)),
            0.25,
            40.0,
            "Curve sample spacing in mm",
        )
        knob(
            ctrl,
            "Gap " + k,
            float(item["gap_mm"]),
            0.15,
            100.0,
            "Nominal clear gap in mm",
        )


def clear_blade(skin, item, mm, ctrl, conform):
    """Slide skin vertices off the two walls of one cut, along the skin.

    A vertex a few microns from a wall turns into a sliver no cleanup can judge. Moving
    it a fraction of a millimeter along the surface keeps the shape and removes the case.
    """
    key = item["id"]
    g = graph(skin, "02 | Clear " + key, True)

    def math_(op, a, b, title=""):
        n = node(g, "ShaderNodeMath", 0, 0, title)
        n.operation = op
        for sock, v in zip(n.inputs, (a, b)):
            if isinstance(v, bpy.types.NodeSocket):
                feed(g, v, sock)
            else:
                sock.default_value = v
        return n.outputs[0]

    def vector(op, a, b):
        n = node(g, "ShaderNodeVectorMath", 0, 0)
        n.operation = op
        feed(g, a, n.inputs[0])
        feed(g, b, n.inputs["Scale" if op == "SCALE" else 1])
        return n.outputs[0]

    whole = node(g, "NodeGroupInput", 0, 0).outputs[0]
    rail = node(g, "GeometryNodeGroup", 0, 0, "Blade path")
    rail.node_tree = conform
    feed(g, whole, rail.inputs["Skin"])
    feed(g, info(g, bpy.context.scene.objects[item["rail"]], 0, 0), rail.inputs["Guide"])
    follow = item["out"] == "skin"
    rail.inputs["Follow skin"].default_value = follow
    if not follow:
        rail.inputs["Axis"].default_value = item["out"]
    rail.inputs["Units per mm"].default_value = 1 / mm
    link(rail.inputs["Pitch mm"], "default_value", ctrl, "Pitch " + key)
    link(rail.inputs["Depth mm"], "default_value", ctrl, "Depth " + key)
    link(rail.inputs["Gap mm"], "default_value", ctrl, "Gap " + key)
    link(rail.inputs["Bevel mm"], "default_value", ctrl, "Bevel")
    line = node(g, "GeometryNodeCurveToMesh", 0, 0)
    feed(g, rail.outputs[0], line.inputs["Curve"])
    near = node(g, "GeometryNodeProximity", 0, 0, "Distance to blade")
    near.target_element = "EDGES"
    feed(g, line.outputs[0], near.inputs[0])
    half = node(g, "ShaderNodeValue", 0, 0, "Half gap")
    link(half.outputs[0], "default_value", ctrl, "Gap " + key, 0.5 / mm)
    roll = node(g, "ShaderNodeValue", 0, 0, "Roll")
    link(roll.outputs[0], "default_value", ctrl, "Bevel", 1 / mm)
    distance = near.outputs["Distance"]
    # Two lines matter: the wall itself, and where its roll meets the skin.
    top = math_("ADD", half.outputs[0], roll.outputs[0], "Roll meets skin")
    far = math_("GREATER_THAN", distance, math_("MULTIPLY", math_("ADD", half.outputs[0], top), 0.5))
    line_at = math_("ADD", half.outputs[0], math_("MULTIPLY", far, roll.outputs[0]))
    off = math_("SUBTRACT", distance, line_at)
    chosen = math_("LESS_THAN", math_("ABSOLUTE", off, 0), CLEAR / mm, "Too close")
    # Step to the nearer side. With a tiny roll there is no room between the lines, so step out.
    tight = math_("LESS_THAN", roll.outputs[0], 2 * CLEAR / mm)
    outside = math_("MULTIPLY_ADD", far, 2)
    outside.node.inputs[2].default_value = -1
    nearer = math_("MULTIPLY_ADD", math_("GREATER_THAN", off, 0), 2)
    nearer.node.inputs[2].default_value = -1
    way = math_(
        "ADD",
        math_("MULTIPLY", tight, outside),
        math_("MULTIPLY", math_("SUBTRACT", 1, tight), nearer),
    )
    goal = math_("ADD", line_at, math_("MULTIPLY", way, CLEAR / mm))
    here = node(g, "GeometryNodeInputPosition", 0, 0).outputs[0]
    foot = near.outputs["Position"]
    slid = vector(
        "ADD", foot, vector("SCALE", vector("SUBTRACT", here, foot), math_("DIVIDE", goal, distance))
    )
    land = node(g, "GeometryNodeProximity", 0, 0, "Stay on the skin")
    land.target_element = "FACES"
    feed(g, whole, land.inputs[0])
    feed(g, slid, land.inputs["Sample Position"])
    # A slightly twisted quad has two readings. Fix the master's own diagonal around the cut,
    # so the parts left and right of it keep exactly the skin they had.
    area = node(g, "GeometryNodeInputMeshFaceArea", 0, 0).outputs[0]
    beside = math_("LESS_THAN", distance, math_("MULTIPLY", math_("SQRT", area, 0), 2.0), "Beside the cut")
    split = node(g, "GeometryNodeTriangulate", 0, 0, "Keep the diagonal")
    split.inputs["Quad Method"].default_value = "Fixed"
    feed(g, whole, split.inputs["Mesh"])
    feed(g, beside, split.inputs["Selection"])
    move = node(g, "GeometryNodeSetPosition", 0, 0, "Clear the walls")
    feed(g, split.outputs["Mesh"], move.inputs["Geometry"])
    feed(g, chosen, move.inputs["Selection"])
    feed(g, land.outputs["Position"], move.inputs["Position"])
    output(g, move.outputs[0], 0)
    arrange(g)


def arrange(g):
    """Columns by dependency depth."""
    depth = {}

    def layer(n):
        if n.name not in depth:
            sources = [layer(k.from_node) for s in n.inputs for k in s.links]
            depth[n.name] = 1 + max(sources, default=-1)
        return depth[n.name]

    columns = {}
    for n in g.nodes:
        columns.setdefault(layer(n), []).append(n)
    for i, column in columns.items():
        for j, n in enumerate(column):
            n.location = (i * 220, -j * 230)


def drop_offcuts(obj, area):
    """Let loose tips fall away: every separate piece with less skin than the given area."""
    g = graph(obj, "05 | Drop offcuts", True)
    source = node(g, "NodeGroupInput", -600, 100).outputs[0]
    island = node(g, "GeometryNodeInputMeshIsland", -600, -100)
    total = node(g, "GeometryNodeAccumulateField", -380, -100, "Skin of this piece")
    total.data_type = "FLOAT"
    total.domain = "FACE"
    feed(g, node(g, "GeometryNodeInputMeshFaceArea", -600, -250).outputs[0], total.inputs["Value"])
    feed(g, island.outputs["Island Index"], total.inputs["Group ID"])
    small = node(g, "ShaderNodeMath", -160, -100, "Waste")
    small.operation = "LESS_THAN"
    small.inputs[1].default_value = area
    feed(g, total.outputs["Total"], small.inputs[0])
    drop = node(g, "GeometryNodeDeleteGeometry", 60, 100)
    drop.domain = "FACE"
    feed(g, source, drop.inputs["Geometry"])
    feed(g, small.outputs[0], drop.inputs["Selection"])
    output(g, drop.outputs[0], 280)


def hem_rim(obj, ctrl, mm):
    """Round the open edge of the sheet: wheel arches, sills and every other free border."""
    rim = obj.modifiers.new("02 | Hemmed rim", "BEVEL")
    rim.limit_method = "ANGLE"
    rim.angle_limit = math.radians(60)  # only the two borders of the sheet are this sharp
    rim.offset_type = "OFFSET"
    rim.use_clamp_overlap = True
    rim.harden_normals = False
    rim.miter_outer = "MITER_ARC"
    link(rim, "width", ctrl, "Inner", 1 / mm)
    link(rim, "segments", ctrl, "Segments")


def embedded(ob, master, item, mm, ctrl, group):
    rail = prepare_rail(item)
    key = item["id"]
    mod = ob.modifiers.new("03 | " + key, "NODES")
    mod.node_group = group
    fields = {
        x.name: x.identifier
        for x in group.interface.items_tree
        if x.item_type == "SOCKET" and x.in_out == "INPUT"
    }
    props = mod.properties.inputs
    props[fields["Master"]]["value"] = master
    props[fields["Rail"]]["value"] = rail
    props[fields["Follow skin"]]["value"] = item["out"] == "skin"
    if item["out"] != "skin":
        props[fields["Axis"]]["value"][:] = list(item["out"])
    props[fields["Units per mm"]]["value"] = float(1.0 / mm)
    for name, prop in [
        ("Gap mm", "Gap " + key),
        ("Depth mm", "Depth " + key),
        ("Pitch mm", "Pitch " + key),
        ("Bevel mm", "Bevel"),
        ("Inner mm", "Inner"),
        ("Thickness mm", "Thickness"),
        ("Profile", "Profile"),
        ("Segments", "Segments"),
    ]:
        link(
            ob,
            mod.path_from_id() + '.properties.inputs["' + fields[name] + '"]["value"]',
            ctrl,
            prop,
        )
    ob.update_tag()
    mod.show_expanded = False
    return mod


def setup(spec, master, mm):
    from hierarchy import Vehicle

    scene = bpy.context.scene
    check(
        "Panel Controls" not in scene.objects and spec["output"] not in scene.objects,
        "A live output already exists. Recheck or edit it; do not duplicate the stack.",
    )
    rig = Vehicle(spec.get("root", "Vehicle"))
    col = rig.bucket("panels")
    ctrl = bpy.data.objects.new("Panel Controls", None)
    col.objects.link(ctrl)
    ctrl.empty_display_type = "PLAIN_AXES"
    ctrl.empty_display_size = 85 / mm
    obj = blank(col, spec["output"])
    use_profile = spec.get("method", "profile") == "profile"
    # The blade path and the sheet must read the very same facets.
    skin = blank(col, spec["output"] + " cut skin") if use_profile else master
    if use_profile:
        g = graph(skin, "01 | Master skin")
        output(g, info(g, master, -250, 100), 70)
        skin.hide_render = True
    g = graph(obj, "01 | Continuous outer skin")
    output(g, info(g, skin, -250, 100), 70)
    s = obj.modifiers.new("02 | Sheet gauge", "SOLIDIFY")
    s.offset = -1.0
    s.use_even_offset = True
    link(
        s,
        "thickness",
        ctrl,
        knob(
            ctrl,
            "Thickness",
            float(spec["thickness_mm"]),
            0.15,
            100.0,
            "Sheet thickness, inside only",
        ),
        1 / mm,
    )
    if use_profile:
        from panel_library import library

        shelf = library()
        tool = shelf[-1]
        set_controls(ctrl, spec)
        for item in [*spec["cuts"], *spec.get("corners", [])]:
            prepare_rail(item)
            clear_blade(skin, item, mm, ctrl, shelf[1])
        hem_rim(obj, ctrl, mm)
    stops = None
    if use_profile and spec.get("flange"):
        from flange import fold_in

        f = spec["flange"]
        knob(ctrl, "Flange width", float(f["width_mm"]), 4.0, 60.0, "Depth of the inward fold at the arches")
        knob(ctrl, "Flange radius", float(f["radius_mm"]), 1.0, 20.0, "Bend between skin and flange")
        if f.get("stops_mm"):
            stops = bpy.data.objects.new("Flange stops", bpy.data.meshes.new("Flange stops"))
            stops.data.from_pydata([[x / mm for x in q] for q in f["stops_mm"]], [], [])
            stops.hide_render = True
            col.objects.link(stops)
        fold_in(obj, dict(rails=f["rails"], stops=stops, clear_mm=float(f.get("clear_mm", 0))), mm, ctrl,
                "02 | Sheet gauge")  # fmt: skip
    cutters = []
    for item in [*spec["cuts"], *(spec.get("corners", []) if use_profile else [])]:
        if use_profile:
            embedded(obj, skin, item, mm, ctrl, tool)
            continue
        cut = curtain(col, ctrl, item, mm)
        cutters.append(cut)
        b = obj.modifiers.new("03 | " + item["id"], "BOOLEAN")
        b.operation = "DIFFERENCE"
        b.solver = "EXACT"
        b.object = cut
    if not use_profile:
        weights(obj, cutters, mm, ctrl, spec)
        bevel = obj.modifiers.new("05 | Rolled cut edges", "BEVEL")
        bevel.limit_method = "WEIGHT"
        bevel.edge_weight = "cut_weight"
        bevel.use_clamp_overlap = True
        bevel.harden_normals = True
        link(
            bevel,
            "width",
            ctrl,
            knob(
                ctrl,
                "Bevel",
                float(spec["bevel_mm"]),
                0.0,
                25.0,
                "Cut edge radius control in mm",
            ),
            1 / mm,
        )
        link(
            bevel,
            "segments",
            ctrl,
            knob(ctrl, "Segments", int(spec.get("segments", 3)), 1, 12, "Bevel segments"),
        )
        link(
            bevel,
            "profile",
            ctrl,
            knob(
                ctrl,
                "Profile",
                float(spec.get("profile", 0.5)),
                0.05,
                0.95,
                "Bevel profile",
            ),
        )
    if spec.get("offcut_mm2"):
        drop_offcuts(obj, float(spec["offcut_mm2"]) / mm**2)
    from panel_library import library

    g = graph(obj, "06 | Restore skin normals", True)
    n = node(g, "GeometryNodeGroup", 0, 270, "Master shading")
    n.node_tree = library()[4]
    feed(g, node(g, "NodeGroupInput", -400, 460).outputs[0], n.inputs["Panels"])
    feed(g, info(g, master, -400, 100), n.inputs["Skin"])
    output(g, n.outputs[0], 350)
    # Build and file the stack asleep. Every scene update would otherwise cut the whole body again.
    asleep = [m for o in (obj, skin) if o is not master for m in o.modifiers]
    for m in asleep:
        m.show_viewport = False
    bpy.context.view_layer.update()
    rig.assign([ctrl], "controls")
    rig.assign([obj], "panels")
    rig.assign([master], "master", hide=True)
    if use_profile:
        rig.assign([skin, *([stops] if stops else [])], "cutters", hide=True)
    if cutters:
        rig.assign(cutters, "cutters")
    guides = [scene.objects[i["rail"]] for i in [*spec["cuts"], *spec.get("corners", [])]]
    if not all(o in rig.root.children_recursive for o in guides):
        rig.assign(guides, "guides", hide=True)
    for guide in guides:
        guide.hide_render = True
        guide.hide_set(True)
    for modifier in obj.modifiers:
        modifier.show_expanded = False
    bpy.context.view_layer.update()
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    for m in asleep:
        m.show_viewport = True
    bpy.context.view_layer.update()
    return obj, ctrl
