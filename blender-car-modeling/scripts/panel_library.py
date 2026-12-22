"""Reusable Blender geometry assets. Their inputs are geometry and physical dimensions only."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import math
import bpy
from quality import check

NAMES = [
    "Vehicle | Lip profile",
    "Vehicle | Conform rail",
    "Vehicle | Parting tool",
    "Vehicle | Slice sheet",
    "Vehicle | Restore skin normals",
    "Vehicle | Cut by object",
]
FAMILY = "Automotive panel tools "
SOURCE = FAMILY + "2.5"
LOOK = 0.03  # mm between looks for a facet edge, inside the weld so the station joins it
WELD = 0.07  # mm; joins a station and the skin edge it lands beside
SIZES = [
    (
        "Gap mm",
        "FLOAT",
        4.0,
        0.15,
        100.0,
        "Space at the vertical walls, excluding the rolls",
    ),
    (
        "Bevel mm",
        "FLOAT",
        0.4,
        0.01,
        20.0,
        "Outer edge rollover measured across the sheet",
    ),
    ("Segments", "INT", 4, 1, 16, "Segments per rounded shoulder"),
    ("Profile", "FLOAT", 0.5, 0.15, 0.85, "Cross section fullness. 0.5 is circular"),
    ("Depth mm", "FLOAT", 55.0, 2.0, 1000.0, "Total cutting tool height"),
    (
        "Units per mm",
        "FLOAT",
        0.001,
        0.0000001,
        10.0,
        "Set to 0.001 / scene scale_length",
    ),
]
PATH = [
    (
        "Axis",
        "VECTOR",
        (0.0, 0.0, 1.0),
        None,
        None,
        "Outward in the tool object coordinates",
    ),
    ("Pitch mm", "FLOAT", 3.0, 0.25, 40.0, "Guide sampling interval in millimeters"),
]
KINDS = {
    "FLOAT": "NodeSocketFloat",
    "INT": "NodeSocketInt",
    "GEO": "NodeSocketGeometry",
    "VECTOR": "NodeSocketVector",
    "OBJECT": "NodeSocketObject",
    "BOOL": "NodeSocketBool",
}


class Graph:
    def __init__(self, name, inputs, outputs, description):
        g = bpy.data.node_groups.new(name, "GeometryNodeTree")
        self.g = g
        g["authoring"] = SOURCE
        g.description = description
        for mode, sockets in [("INPUT", inputs), ("OUTPUT", outputs)]:
            for definition in sockets:
                key, kind = definition[:2]
                sock = g.interface.new_socket(name=key, in_out=mode, socket_type=KINDS[kind])
                if len(definition) > 2:
                    value, lo, hi, tips = definition[2:]
                    sock.default_value = value
                    if lo is not None:
                        sock.min_value = lo
                    if hi is not None:
                        sock.max_value = hi
                    sock.description = tips
        self.input = self.node("NodeGroupInput", -1600, 300)
        self.output = self.node("NodeGroupOutput", 1700, 300)
        self.cursor = {}

    def node(self, kind, x, y, label=""):
        n = self.g.nodes.new(kind)
        n.location = (x, y)
        n.label = label
        return n

    def wire(self, src, dest):
        if isinstance(src, bpy.types.NodeSocket):
            self.g.links.new(src, dest)
        else:
            dest.default_value = src

    def inp(self, key, x=None, y=None):
        source = self.input if x is None else self.node("NodeGroupInput", x, y)
        if x is not None:
            for port in source.outputs:
                port.hide = port.name != key
        return source.outputs[key]

    def done(self, key, value):
        self.wire(value, self.output.inputs[key])

    def calc(self, op, a, b=None, col=0, title=""):
        row = self.cursor.get(col, 0)
        self.cursor[col] = row + 1
        n = self.node("ShaderNodeMath", col * 205, 150 - row * 205, title)
        n.operation = op
        self.wire(a, n.inputs[0])
        if b is not None:
            self.wire(b, n.inputs[1])
        return n.outputs[0]

    def vec(self, op, a, b, x, y, label=""):
        n = self.node("ShaderNodeVectorMath", x, y, label)
        n.operation = op
        self.wire(a, n.inputs[0])
        if b is not None:
            self.wire(b, n.inputs["Scale" if op == "SCALE" else 1])
        return n.outputs[0]

    def sub(self, group, x, y, label):
        n = self.node("GeometryNodeGroup", x, y, label)
        n.node_tree = group
        n.width = 220
        for sock in n.inputs:
            if sock.name in self.input.outputs:
                self.wire(self.inp(sock.name), sock)
        return n

    def asset(self):
        # Place operations in columns by dependency depth. Compact calculations, keep interface groups visible.
        if self.g.name == NAMES[0]:
            depth = {}

            def layer(node):
                if node.name not in depth:
                    depth[node.name] = 1 + max(
                        (layer(link.from_node) for port in node.inputs for link in port.links),
                        default=-1,
                    )
                return depth[node.name]

            columns = {}
            for node in self.g.nodes:
                columns.setdefault(layer(node), []).append(node)
            for i, column in columns.items():
                for j, node in enumerate(column):
                    node.location = (i * 215 - 1600, (len(column) - 1) * 120 - j * 240)
                    if node.type == "MATH" and all(s.is_linked for s in list(node.inputs)[:2]):
                        node.hide = True
                    if node.label:
                        node.use_custom_color = True
                        node.color = (0.065, 0.245, 0.29)
        self.g.asset_mark()
        self.g.asset_data.description = self.g.description
        self.g.asset_data.author = "Automotive 3D Surfacing"
        self.g.use_fake_user = True
        self.g.nodes.active = self.output
        for n in self.g.nodes:
            n.select = False
        return self.g


def lip_profile():
    G = Graph(
        NAMES[0],
        SIZES,
        [("Profile curve", "GEO")],
        "Closed two-shoulder tool profile. Flat side walls fix the gap independent of the rolls.",
    )
    G.input.location = (-2500, 0)
    G.output.location = (2310, 500)
    op = G.calc
    seg = G.inp("Segments")
    half_count = op("ADD", seg, 3, -11, "Samples on one side")
    total = op("MULTIPLY", half_count, 2, -10, "Total samples")
    line = G.node("GeometryNodeMeshLine", -1740, 600, "Parametric section")
    G.wire(total, line.inputs["Count"])
    idx = G.node("GeometryNodeInputIndex", -2110, -330).outputs[0]
    # First half rises from the bottom, second half returns reflected.
    end = op("SUBTRACT", op("SUBTRACT", total, 1, -9), idx, -8)
    local = op("MINIMUM", idx, end, -7, "Distance from bottom corner")
    sign = op("SIGN", op("SUBTRACT", end, idx, -7), None, -6)
    s = op("DIVIDE", op("SUBTRACT", local, 1, -6), seg, -5)
    theta = op(
        "MULTIPLY",
        op("MINIMUM", op("MAXIMUM", s, 0, -4), 1, -3),
        math.pi / 2,
        -2,
        "Roll angle",
    )
    cosine = op("MAXIMUM", op("COSINE", theta, None, -1), 0, 0)
    sine = op("MAXIMUM", op("SINE", theta, None, -1), 0, 0)
    fullness = op("MULTIPLY", op("SUBTRACT", 1.0, G.inp("Profile"), -2), 2, -1, "Exponent")
    x = op("SUBTRACT", 1.0, op("POWER", cosine, fullness, 1), 2)
    y = op("SUBTRACT", op("MULTIPLY", op("POWER", sine, fullness, 1), 1.005, 2), 1.0, 3)
    radius = G.inp("Bevel mm")
    wall = op("MULTIPLY", G.inp("Gap mm"), 0.5, 2, "Half gap")
    abs_x = op("ADD", wall, op("MULTIPLY", x, radius, 3), 4)
    xx = op("MULTIPLY", abs_x, sign, 5)
    z = op("MULTIPLY", y, radius, 4)
    depth = op("MULTIPLY", G.inp("Depth mm"), 0.5, 1)
    bottom = op("LESS_THAN", local, 0.5, 1)
    top = op("GREATER_THAN", local, op("ADD", seg, 1.5, 0), 2)
    cap = op("SUBTRACT", top, bottom, 3)
    zz = op(
        "ADD",
        op("MULTIPLY", depth, cap, 4),
        op("MULTIPLY", z, op("SUBTRACT", 1.0, op("ABSOLUTE", cap, None, 4), 5), 6),
        7,
    )
    pairs = G.node("ShaderNodeCombineXYZ", 1630, 80, "Profile in mm")
    G.wire(xx, pairs.inputs[0])
    G.wire(zz, pairs.inputs[1])
    scale = G.vec("SCALE", pairs.outputs[0], G.inp("Units per mm"), 1850, 80, "Scene units")
    pos = G.node("GeometryNodeSetPosition", 1620, 570)
    G.wire(line.outputs[0], pos.inputs["Geometry"])
    G.wire(scale, pos.inputs["Position"])
    curves = G.node("GeometryNodeMeshToCurve", 1830, 570)
    cyclic = G.node("GeometryNodeSetSplineCyclic", 2040, 570)
    G.wire(pos.outputs[0], curves.inputs["Mesh"])
    G.wire(curves.outputs[0], cyclic.inputs[0])
    cyclic.inputs["Cyclic"].default_value = True
    G.done("Profile curve", cyclic.outputs[0])
    return G.asset()


def conform():
    G = Graph(
        NAMES[1],
        [("Skin", "GEO"), ("Guide", "GEO"), *PATH, *SIZES[-2:]],
        [("Path", "GEO")],
        "Project a 3D guide along a local outward axis onto the evaluated master sheet. Preserve overrun at open ends.",
    )
    G.input.location = (-1710, 460)
    G.output.location = (1260, 330)
    n = G.vec("NORMALIZE", G.inp("Axis"), None, -1400, -260, "Outward")
    pitch = G.calc("MULTIPLY", G.inp("Pitch mm"), G.inp("Units per mm"), -6)
    reach = G.calc("MULTIPLY", G.inp("Depth mm"), G.inp("Units per mm"), -6)
    half = G.calc("MULTIPLY", reach, 0.5, -5)
    sample = G.node("GeometryNodeResampleCurve", -870, 480, "Resample in millimeters")
    sample.inputs["Mode"].default_value = "Length"
    G.wire(G.inp("Guide"), sample.inputs["Curve"])
    looks = G.calc("DIVIDE", G.inp("Pitch mm"), LOOK, -5, "Looks per station")
    looks = G.calc("MAXIMUM", G.calc("ROUND", looks, None, -4), 1, -3)
    G.wire(G.calc("DIVIDE", pitch, looks, -2), sample.inputs["Length"])
    pos = G.node("GeometryNodeInputPosition", -1040, -280).outputs[0]
    start = G.vec("ADD", pos, G.vec("SCALE", n, half, -790, -100), -580, -100)
    ray = G.node("GeometryNodeRaycast", -300, 50, "Find master surface")
    G.wire(G.inp("Skin"), ray.inputs["Target Geometry"])
    G.wire(start, ray.inputs["Source Position"])
    G.wire(G.vec("SCALE", n, -1.0, -550, -365), ray.inputs["Ray Direction"])
    G.wire(reach, ray.inputs["Ray Length"])
    # Past the sheet the guide keeps its own height. Carry the last contact outward,
    # or the tool climbs before it reaches the edge.
    touching = G.node("GeometryNodeDeleteGeometry", -560, 1900, "Looks on the skin")
    touching.domain = "POINT"
    G.wire(sample.outputs[0], touching.inputs["Geometry"])
    G.wire(G.calc("SUBTRACT", 1.0, ray.outputs["Is Hit"], -1), touching.inputs["Selection"])
    contacts = G.node("GeometryNodeCurveToPoints", -360, 1900, "Contacts")
    contacts.mode = "EVALUATED"
    G.wire(touching.outputs[0], contacts.inputs["Curve"])
    closest = G.node("GeometryNodeSampleNearest", -160, 1900, "Closest contact")
    closest.domain = "POINT"
    G.wire(contacts.outputs["Points"], closest.inputs["Geometry"])

    def carried(value, y, label):
        n = G.node("GeometryNodeSampleIndex", 40, y, label)
        n.data_type = "FLOAT_VECTOR"
        n.domain = "POINT"
        G.wire(contacts.outputs["Points"], n.inputs["Geometry"])
        G.wire(value, n.inputs["Value"])
        G.wire(closest.outputs["Index"], n.inputs["Index"])
        return n.outputs["Value"]

    drop_to = G.vec("SUBTRACT", ray.outputs["Hit Position"], pos, -160, 2150)
    outside = G.node("GeometryNodeSetPosition", -160, 480, "Continue past the edge")
    G.wire(sample.outputs[0], outside.inputs["Geometry"])
    G.wire(G.calc("SUBTRACT", 1.0, ray.outputs["Is Hit"], -1), outside.inputs["Selection"])
    G.wire(carried(drop_to, 1900, "Height"), outside.inputs["Offset"])
    settle = G.node("GeometryNodeSetPosition", 30, 480, "Land on skin")
    G.wire(outside.outputs[0], settle.inputs["Geometry"])
    G.wire(ray.outputs["Is Hit"], settle.inputs["Selection"])
    G.wire(ray.outputs["Hit Position"], settle.inputs["Position"])
    # A straight tool between two stations sinks below the skin where facets meet,
    # and leaves a step a few microns high. Put a station on every facet edge it crosses.
    index = G.node("GeometryNodeInputIndex", -560, 760).outputs[0]
    before = G.node("GeometryNodeSampleIndex", -60, 800, "Facet just before")
    before.data_type = "FLOAT_VECTOR"
    before.domain = "POINT"
    before.clamp = True
    G.wire(sample.outputs[0], before.inputs["Geometry"])
    G.wire(ray.outputs["Hit Normal"], before.inputs["Value"])
    G.wire(G.calc("SUBTRACT", index, 1, -1), before.inputs["Index"])
    turn = G.node("ShaderNodeVectorMath", 150, 800, "Facet turn")
    turn.operation = "DISTANCE"
    G.wire(before.outputs["Value"], turn.inputs[0])
    G.wire(ray.outputs["Hit Normal"], turn.inputs[1])
    crossed = G.calc("GREATER_THAN", turn.outputs["Value"], 0.0003, 1, "On a facet edge")
    beat = G.calc("LESS_THAN", G.calc("MODULO", index, looks, 0), 0.5, 1, "Regular station")
    # Two stations almost on top of each other fold the tool over itself in a bend.
    # Facet edges keep their distance from one another, regular stations from them.
    apart = G.calc("DIVIDE", pitch, 6.0, -4, "Least spacing")

    def drop(geometry, field, y, label):
        n = G.node("GeometryNodeDeleteGeometry", 340, y, label)
        n.domain = "POINT"
        G.wire(geometry, n.inputs["Geometry"])
        G.wire(field, n.inputs["Selection"])
        return n.outputs[0]

    edges = drop(settle.outputs[0], G.calc("LESS_THAN", crossed, 0.5, 2), 960, "Facet edges")
    prior = G.node("GeometryNodeSampleIndex", 340, 1180, "Edge before")
    prior.data_type = "FLOAT_VECTOR"
    prior.domain = "POINT"
    prior.clamp = True
    G.wire(edges, prior.inputs["Geometry"])
    G.wire(pos, prior.inputs["Value"])
    G.wire(G.calc("SUBTRACT", index, 1, 2), prior.inputs["Index"])
    step = G.node("ShaderNodeVectorMath", 540, 1180, "Step")
    step.operation = "DISTANCE"
    G.wire(prior.outputs["Value"], step.inputs[0])
    G.wire(pos, step.inputs[1])
    crowd = G.calc("LESS_THAN", step.outputs["Value"], apart, 3)
    crowd = G.calc("MULTIPLY", crowd, G.calc("GREATER_THAN", index, 0.5, 3), 4)
    edges = drop(edges, crowd, 1400, "Spaced facet edges")
    dots = G.node("GeometryNodeCurveToPoints", 540, 1400, "As points")
    dots.mode = "EVALUATED"
    G.wire(edges, dots.inputs["Curve"])
    near = G.node("GeometryNodeProximity", 740, 1400, "Nearest facet edge")
    near.target_element = "POINTS"
    G.wire(dots.outputs["Points"], near.inputs[0])
    gap = near.outputs["Distance"]
    found = near.outputs["Is Valid"]
    # A closed guide must not end right beside its first station.
    size = G.node("GeometryNodeSplineLength", -60, 1500, "Samples")
    loop = G.node("GeometryNodeInputSplineCyclic", -60, 1650, "Closed guide").outputs[0]
    left = G.calc("SUBTRACT", size.outputs["Point Count"], index, 0)
    tail = G.calc("LESS_THAN", left, G.calc("MULTIPLY", looks, 0.5, 0), 1)
    tail = G.calc("MULTIPLY", tail, loop, 2)
    clear = G.calc("GREATER_THAN", gap, apart, 3)
    clear = G.calc("MAXIMUM", clear, G.calc("SUBTRACT", 1.0, found, 3), 4)
    beat = G.calc("MULTIPLY", G.calc("MULTIPLY", beat, clear, 5), G.calc("SUBTRACT", 1.0, tail, 3), 6)
    exact = G.calc("LESS_THAN", gap, 1e-9, 3)
    exact = G.calc("MULTIPLY", G.calc("MULTIPLY", exact, found, 4), crossed, 5)
    ends = G.node("GeometryNodeCurveEndpointSelection", -60, 1250, "Free ends")
    ends = G.calc("MULTIPLY", ends.outputs[0], G.calc("SUBTRACT", 1.0, loop, 1), 2)
    keep = G.calc("ADD", G.calc("ADD", exact, beat, 7), ends, 8)
    thin = drop(settle.outputs[0], G.calc("LESS_THAN", keep, 0.5, 9), 660, "Stations that carry shape")
    # Sample the tangent only after the guide has conformed to the shell.
    tangent = G.node("GeometryNodeInputTangent", 120, -290).outputs[0]
    axis = G.node("GeometryNodeSwitch", 85, -55, "Surface normal or extension axis")
    axis.input_type = "VECTOR"
    G.wire(ray.outputs["Is Hit"], axis.inputs["Switch"])
    G.wire(carried(ray.outputs["Hit Normal"], 2100, "Direction"), axis.inputs["False"])
    G.wire(ray.outputs["Hit Normal"], axis.inputs["True"])
    normal = G.vec("CROSS_PRODUCT", axis.outputs[0], tangent, 375, -100, "Transverse")
    normal = G.vec("NORMALIZE", normal, None, 580, -100)
    frame = G.node("GeometryNodeSetCurveNormal", 650, 450, "Stable frame")
    frame.inputs["Mode"].default_value = "Free"
    G.wire(thin, frame.inputs["Curve"])
    G.wire(normal, frame.inputs["Normal"])
    radius = G.node("GeometryNodeSetCurveRadius", 870, 440)
    G.wire(frame.outputs[0], radius.inputs["Curve"])
    radius.inputs["Radius"].default_value = 1.0
    tilt = G.node("GeometryNodeSetCurveTilt", 1060, 440)
    G.wire(radius.outputs[0], tilt.inputs["Curve"])
    tilt.inputs["Tilt"].default_value = 0.0
    G.done("Path", tilt.outputs[0])
    return G.asset()


def sweep(profile, rail):
    G = Graph(
        NAMES[2],
        [("Skin", "GEO"), ("Guide", "GEO"), *PATH, *SIZES],
        [("Cutter", "GEO"), ("Path", "GEO")],
        "Sweep a closed roll profile over the projected rail. Connect the Cutter to an Exact Difference.",
    )
    G.input.location = (-710, 350)
    G.output.location = (470, 240)
    channel = G.sub(rail, -390, 490, "Project guide")
    section = G.sub(profile, -390, 70, "Generate profile")
    mesh = G.node("GeometryNodeCurveToMesh", 65, 275, "Closed cutter")
    G.wire(channel.outputs[0], mesh.inputs["Curve"])
    G.wire(section.outputs[0], mesh.inputs["Profile Curve"])
    mesh.inputs["Fill Caps"].default_value = True
    G.done("Cutter", mesh.outputs[0])
    G.done("Path", channel.outputs[0])
    return G.asset()


def restore_normals():
    G = Graph(
        NAMES[4],
        [("Panels", "GEO"), ("Skin", "GEO")],
        [("Panels", "GEO")],
        "Transfer master shading on outer faces. Keep hard walls independent from the continuous skin.",
    )
    G.input.location = (-1000, 380)
    G.output.location = (1940, 340)
    normal = G.node("GeometryNodeInputNormal", -925, -110, "Original normals")
    sample = G.node("GeometryNodeSampleNearestSurface", -645, 50, "Intact master shading")
    sample.data_type = "FLOAT_VECTOR"
    G.wire(G.inp("Skin"), sample.inputs["Mesh"])
    G.wire(normal.outputs["Normal"], sample.inputs["Value"])
    source = G.vec("NORMALIZE", sample.outputs["Value"], None, -391, 20)
    # Test each face, not its mixed vertex normals. Outer corners must not inherit wall directions.
    face = G.node("GeometryNodeFieldOnDomain", -620, -265, "Real face direction")
    face.data_type = "FLOAT_VECTOR"
    face.domain = "FACE"
    G.wire(normal.outputs["Normal"], face.inputs["Value"])
    dot = G.node("ShaderNodeVectorMath", -160, 0, "Local alignment")
    dot.operation = "DOT_PRODUCT"
    G.wire(source, dot.inputs[0])
    G.wire(face.outputs["Value"], dot.inputs[1])
    mask = G.node("ShaderNodeMath", 65, 20, "Outer and inner skin")
    mask.operation = "ABSOLUTE"
    G.wire(dot.outputs["Value"], mask.inputs[0])
    test = G.node("ShaderNodeMath", 260, 0, "Within 4 degrees")
    test.operation = "GREATER_THAN"
    test.inputs[1].default_value = math.cos(math.radians(4))
    G.wire(mask.outputs[0], test.inputs[0])
    side = G.node("ShaderNodeMath", 70, -230, "Interior sign")
    side.operation = "SIGN"
    G.wire(dot.outputs["Value"], side.inputs[0])
    target = G.vec("SCALE", source, side.outputs[0], 305, -220, "Original surface")
    # The first bevel polygon and the outer skin share a tangent at their common
    # vertices. Transfer onto both sides of this contact, not just the flat side.
    # FACE -> POINT averages the incident labels. Even one skin face is enough.
    skin_faces = G.node("GeometryNodeFieldOnDomain", 470, 25, "Skin faces")
    skin_faces.data_type = "FLOAT"
    skin_faces.domain = "FACE"
    G.wire(test.outputs[0], skin_faces.inputs["Value"])
    adjacent = G.node("GeometryNodeFieldOnDomain", 675, 25, "Incident skin share")
    adjacent.data_type = "FLOAT"
    adjacent.domain = "POINT"
    G.wire(skin_faces.outputs[0], adjacent.inputs["Value"])
    touches = G.node("ShaderNodeMath", 885, 25, "Tangent contact")
    touches.operation = "GREATER_THAN"
    touches.inputs[1].default_value = 0.0001
    G.wire(adjacent.outputs[0], touches.inputs[0])
    roll = G.node("ShaderNodeMath", 875, -215, "Exclude hard walls")
    roll.operation = "GREATER_THAN"
    roll.inputs[1].default_value = math.cos(math.radians(46))
    G.wire(mask.outputs[0], roll.inputs[0])
    joint = G.node("ShaderNodeMath", 1090, 30, "Skin and tangent loops")
    joint.operation = "MULTIPLY"
    G.wire(roll.outputs[0], joint.inputs[0])
    G.wire(touches.outputs[0], joint.inputs[1])
    pick = G.node("GeometryNodeSwitch", 1320, 60, "Preserve wall shading")
    pick.input_type = "VECTOR"
    G.wire(joint.outputs[0], pick.inputs["Switch"])
    G.wire(target, pick.inputs["True"])
    G.wire(normal.outputs["Normal"], pick.inputs["False"])
    sharp = G.node("GeometryNodeSetShadeSmooth", -180, 475, "Split sharp side walls")
    sharp.domain = "EDGE"
    angle = G.node("GeometryNodeInputMeshEdgeAngle", -905, 617)
    sharp_mask = G.node("ShaderNodeMath", -664, 610, "Wall angle")
    sharp_mask.operation = "GREATER_THAN"
    sharp_mask.inputs[1].default_value = 0.85
    G.wire(angle.outputs["Unsigned Angle"], sharp_mask.inputs[0])
    G.wire(sharp_mask.outputs[0], sharp.inputs["Selection"])
    sharp.inputs["Shade Smooth"].default_value = False
    G.wire(G.inp("Panels"), sharp.inputs[0])
    final = G.node("GeometryNodeSetMeshNormal", 1620, 385, "Restore per corner")
    final.mode = "FREE"
    final.domain = "CORNER"
    G.wire(sharp.outputs[0], final.inputs["Mesh"])
    G.wire(pick.outputs[0], final.inputs["Custom Normal"])
    G.done("Panels", final.outputs[0])
    return G.asset()


def slice_sheet(tool, normal_group):
    G = Graph(
        NAMES[3],
        [("Sheet", "GEO"), ("Skin", "GEO"), ("Guide", "GEO"), *PATH, *SIZES],
        [("Panels", "GEO"), ("Cutter", "GEO"), ("Path", "GEO")],
        "Late split. Sheet must be solidified inward. Skin is the intact pre-thickness master surface.",
    )
    G.input.location = (-860, 340)
    G.output.location = (1650, 240)
    cutter = G.sub(tool, -400, 240, "Tool from the unbroken skin")
    boolean = G.node("GeometryNodeMeshBoolean", -20, 370, "Keep both banks")
    boolean.operation = "DIFFERENCE"
    boolean.solver = "EXACT"
    G.wire(G.inp("Sheet"), boolean.inputs[0])
    G.wire(cutter.outputs[0], boolean.inputs[1])
    weld = G.node("GeometryNodeMergeByDistance", 250, 375, "Boolean tolerances")
    # Never as large as one segment of the roll.
    small = G.calc("MULTIPLY", G.calc("DIVIDE", G.inp("Bevel mm"), G.inp("Segments"), -2), 0.45, -1)
    dist = G.calc("MINIMUM", small, WELD, 0, "Boolean cleanup")
    dist = G.calc("MULTIPLY", G.inp("Units per mm"), dist, 1)
    G.wire(boolean.outputs[0], weld.inputs["Geometry"])
    G.wire(dist, weld.inputs["Distance"])
    # The boolean leaves n-gons wherever the tool crosses a face, with several corners
    # almost on one straight lip. Blender may span those corners with a needle whose
    # direction is meaningless, or run two faces through one interior diagonal.
    # Resolve every n-gon here. Intact quads stay untouched.
    neighbors = G.node("GeometryNodeInputMeshFaceNeighbors", 320, 10, "Face corners")
    ngon = G.node("ShaderNodeMath", 525, 10, "N-gons only")
    ngon.operation = "GREATER_THAN"
    ngon.inputs[1].default_value = 4.5
    G.wire(neighbors.outputs["Vertex Count"], ngon.inputs[0])
    walls = G.node("GeometryNodeTriangulate", 925, 385, "Stabilize cut faces")
    walls.inputs["N-gon Method"].default_value = "Beauty"
    G.wire(weld.outputs[0], walls.inputs["Mesh"])
    G.wire(ngon.outputs[0], walls.inputs["Selection"])
    restore = G.sub(normal_group, 1190, 390, "Isolate side walls")
    G.wire(walls.outputs[0], restore.inputs["Panels"])
    G.done("Panels", restore.outputs[0])
    G.done("Cutter", cutter.outputs[0])
    G.done("Path", cutter.outputs[1])
    return G.asset()


def object_cut(cut):
    G = Graph(
        NAMES[5],
        [("Geometry", "GEO"), ("Master", "OBJECT"), ("Rail", "OBJECT"), *PATH, *SIZES],
        [("Geometry", "GEO")],
        "Modifier on a solidified copy. Assign the uncut master and a 3D guide with zero display bevel.",
    )
    G.input.location = (-850, 270)
    G.output.location = (420, 180)
    G.g.is_modifier = True
    mod = G.sub(cut, 0, 280, "Split panels")
    G.wire(G.inp("Geometry"), mod.inputs["Sheet"])
    for j, (key, dest) in enumerate([("Master", "Skin"), ("Rail", "Guide")]):
        n = G.node("GeometryNodeObjectInfo", -505, 445 - j * 420, key)
        n.transform_space = "RELATIVE"
        G.wire(G.inp(key), n.inputs["Object"])
        G.wire(n.outputs["Geometry"], mod.inputs[dest])
    G.done("Geometry", mod.outputs[0])
    return G.asset()


def library():
    found = [bpy.data.node_groups.get(name) for name in NAMES]
    if all(n is not None and n.get("authoring") == SOURCE for n in found):
        return found
    if all(n is not None and str(n.get("authoring", "")).startswith(FAMILY) for n in found):
        # Panels cut by an earlier release keep their own nodes.
        for n in found:
            n.name = n.name + " | " + n["authoring"][len(FAMILY) :]
        found = []
    check(
        not any(found),
        "Existing node library has conflicting names. Use a new master scene or compatible library.",
    )
    prof = lip_profile()
    rail = conform()
    tool = sweep(prof, rail)
    normals = restore_normals()
    cut = slice_sheet(tool, normals)
    return [prof, rail, tool, cut, normals, object_cut(cut)]


if __name__ == "__main__":
    out = Path(sys.argv[sys.argv.index("--") + 1])
    check(
        bpy.app.background and not bpy.data.filepath and out.suffix == ".blend" and not out.exists(),
        "Fresh background file required",
    )
    bpy.ops.wm.read_factory_settings(use_empty=True)
    print([g.name for g in library()])
    bpy.data.texts.new("Panel tools - read me").write(
        "Append Vehicle | Cut by object from NodeTree. Dependencies follow automatically.\n"
        "On a copy, feed a sheet solidified inward. Master is the separate intact outer surface.\n"
        "Rail is a 3D Bezier with zero display bevel and no extrude. Axis points out.\n"
        "Match the unit scale. Keep the lip below half the sheet thickness.\n"
        "The agent tool cut builds and verifies this stack. Manually appended nodes alone do not validate a model."
    )
    bpy.ops.wm.save_as_mainfile(filepath=str(out.resolve()))
