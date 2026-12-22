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
SOURCE = FAMILY + "2.7"
TURN = 0.16  # radians between two stations on a tight bend, about 9 degrees
LOOK = 0.05  # mm between looks for a facet edge, inside the weld so the station joins it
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
    ("Thickness mm", "FLOAT", 2.0, 0.15, 100.0, "Sheet thickness at the cut, for the inner roll"),
    ("Inner mm", "FLOAT", 0.4, 0.01, 20.0, "Inner edge rollover. With Bevel it must fit in Thickness"),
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
    (
        "Follow skin",
        "BOOL",
        False,
        None,
        None,
        "Use the local outward direction of the skin instead of Axis, for a guide that wraps around",
    ),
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
        "Closed tool profile with a roll on the outer and the inner edge. Flat walls between them fix the gap.",
    )
    G.input.location = (-2500, 0)
    G.output.location = (2310, 500)
    op = G.calc
    seg = G.inp("Segments")
    # Each side: corner, lean, inner roll, outer roll, lean, corner. The inner half mirrors the outer.
    half_count = op("ADD", op("MULTIPLY", seg, 2, -12), 6, -11, "Samples on one side")
    total = op("MULTIPLY", half_count, 2, -10, "Total samples")
    line = G.node("GeometryNodeMeshLine", -1740, 600, "Parametric section")
    G.wire(total, line.inputs["Count"])
    idx = G.node("GeometryNodeInputIndex", -2110, -330).outputs[0]
    # First half rises from the bottom, second half returns reflected.
    end = op("SUBTRACT", op("SUBTRACT", total, 1, -9), idx, -8)
    rise = op("MINIMUM", idx, end, -7, "Distance from bottom corner")
    sign = op("SIGN", op("SUBTRACT", end, idx, -7), None, -6)
    outer = op("GREATER_THAN", rise, op("ADD", seg, 2.5, -8), -6, "Outer half")
    up = op("SUBTRACT", rise, op("ADD", seg, 2, -8), -6)
    down = op("SUBTRACT", op("ADD", seg, 3, -8), rise, -6)
    local = op("ADD", down, op("MULTIPLY", outer, op("SUBTRACT", up, down, -5), -5), -5, "Steps from the wall")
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
    lower = G.inp("Inner mm")
    radius = op(
        "ADD", lower, op("MULTIPLY", outer, op("SUBTRACT", G.inp("Bevel mm"), lower, 0), 1), 2, "Roll of this half"
    )
    wall = op("MULTIPLY", G.inp("Gap mm"), 0.5, 2, "Half gap")
    abs_x = op("ADD", wall, op("MULTIPLY", x, radius, 3), 4)
    # Past the top of the roll the tool leans on outward instead of standing up. Skin that lies
    # a few microns higher between two stations then meets the same slope, not a vertical step.
    over = op("GREATER_THAN", local, op("ADD", seg, 1.5, 0), 2)
    flare = op("MULTIPLY", op("MULTIPLY", radius, 0.4, 2), over, 3, "Lean outward")
    abs_x = op("ADD", abs_x, flare, 5)
    xx = op("MULTIPLY", abs_x, sign, 5)
    z = op("ADD", op("MULTIPLY", y, radius, 4), op("MULTIPLY", flare, 0.25, 4), 5)
    corner = op("GREATER_THAN", local, op("ADD", seg, 2.5, 0), 2, "Tool corner")
    depth = op("MULTIPLY", G.inp("Depth mm"), 0.5, 1)
    above = op(
        "ADD",
        op("MULTIPLY", depth, corner, 4),
        op("MULTIPLY", z, op("SUBTRACT", 1.0, corner, 5), 6),
        7,
        "Height over the outer face",
    )
    # Below, the same shape stands on its head on the inner face. The tool corner stays at its depth.
    sheet = op("MULTIPLY", G.inp("Thickness mm"), op("SUBTRACT", 1.0, corner, 5), 6)
    below = op("SUBTRACT", op("MULTIPLY", above, -1.0, 8), sheet, 9)
    zz = op("ADD", below, op("MULTIPLY", outer, op("SUBTRACT", above, below, 10), 11), 12)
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
        [("Skin", "GEO"), ("Guide", "GEO"), *PATH, *SIZES[:2], *SIZES[-2:]],
        [("Path", "GEO")],
        "Project a 3D guide along a local outward axis onto the evaluated master sheet. Preserve overrun at open ends.",
    )
    G.input.location = (-1710, 460)
    G.output.location = (1260, 330)
    fixed = G.vec("NORMALIZE", G.inp("Axis"), None, -1400, -260, "Outward")
    local = G.node("GeometryNodeSampleNearestSurface", -1400, -560, "Outward here")
    local.data_type = "FLOAT_VECTOR"
    G.wire(G.inp("Skin"), local.inputs["Mesh"])
    face = G.node("GeometryNodeInputNormal", -1600, -560).outputs["Normal"]
    G.wire(face, local.inputs["Value"])
    n = G.node("GeometryNodeSwitch", -1200, -400, "Fixed or local axis")
    n.input_type = "VECTOR"
    G.wire(G.inp("Follow skin"), n.inputs["Switch"])
    G.wire(fixed, n.inputs["False"])
    G.wire(local.outputs["Value"], n.inputs["True"])
    n = G.vec("NORMALIZE", n.outputs[0], None, -1000, -400)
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
    # Past the sheet the guide keeps its own height, and the tool would climb or tilt before it
    # reaches the edge. Continue the nearest skin outward as a plane instead.
    edge = G.node("GeometryNodeProximity", -560, 1900, "Nearest skin")
    edge.target_element = "FACES"
    G.wire(G.inp("Skin"), edge.inputs[0])
    slope = G.vec("NORMALIZE", local.outputs["Value"], None, -560, 2150)
    over = G.vec("DOT_PRODUCT", G.vec("SUBTRACT", edge.outputs["Position"], pos, -360, 1900), slope, -160, 1900)
    drop_to = G.vec("SCALE", slope, over.node.outputs["Value"], 40, 1900, "Onto its plane")
    outside = G.node("GeometryNodeSetPosition", -160, 480, "Continue past the edge")
    G.wire(sample.outputs[0], outside.inputs["Geometry"])
    G.wire(G.calc("SUBTRACT", 1.0, ray.outputs["Is Hit"], -1), outside.inputs["Selection"])
    G.wire(drop_to, outside.inputs["Offset"])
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
    # Regular stations follow Pitch, and close up where the guide turns around a panel corner.
    step = []
    for way in (-1, 1):
        aside = G.node("GeometryNodeOffsetPointInCurve", -560, 2400 - 150 * way)
        aside.inputs["Offset"].default_value = way * round(1.0 / LOOK)
        there = G.node("GeometryNodeSampleIndex", -360, 2400 - 150 * way)
        there.data_type = "FLOAT_VECTOR"
        there.domain = "POINT"
        G.wire(settle.outputs[0], there.inputs["Geometry"])
        G.wire(pos, there.inputs["Value"])
        G.wire(aside.outputs["Point Index"], there.inputs["Index"])
        arm = G.vec("SCALE", G.vec("SUBTRACT", there.outputs["Value"], pos, -160, 2400), float(way), 0, 2400)
        step.append((G.vec("NORMALIZE", arm, None, 160, 2400), aside.outputs["Is Valid Offset"]))
    bend = G.vec("DISTANCE", step[0][0], step[1][0], 360, 2400).node.outputs["Value"]
    bend = G.calc("MULTIPLY", G.calc("MULTIPLY", bend, step[0][1], 2), step[1][1], 3, "Turn per mm")
    share = G.calc("DIVIDE", 1.0, looks, -2)
    tight = G.calc("MULTIPLY", G.calc("DIVIDE", bend, TURN, 4), G.calc("MULTIPLY", share, G.inp("Pitch mm"), -1), 5)
    count = G.node("GeometryNodeAccumulateField", 560, 2400, "Stations so far")
    count.data_type = "FLOAT"
    count.domain = "POINT"
    G.wire(G.calc("MAXIMUM", tight, share, 6), count.inputs["Value"])
    lead = G.calc("FLOOR", count.outputs["Leading"], None, 7)
    beat = G.calc("GREATER_THAN", lead, G.calc("FLOOR", count.outputs["Trailing"], None, 7), 8, "Regular station")
    beat = G.calc("MAXIMUM", beat, G.calc("LESS_THAN", index, 0.5, 8), 9)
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
    G.wire(slope, axis.inputs["False"])
    G.wire(ray.outputs["Hit Normal"], axis.inputs["True"])
    normal = G.vec("CROSS_PRODUCT", axis.outputs[0], tangent, 375, -100, "Transverse")
    normal = G.vec("NORMALIZE", normal, None, 580, -100)
    # Beside a facet edge that runs along the cut, one normal fits only one bank. Rest the
    # tool on both lips instead, so the two rolls get the same height.
    wide = G.calc("ADD", G.calc("MULTIPLY", G.inp("Gap mm"), 0.5, 5), G.inp("Bevel mm"), 6)
    wide = G.calc("MULTIPLY", wide, G.inp("Units per mm"), 7, "Lip to center")

    def bank(sign, y):
        reach_out = G.vec("SCALE", normal, G.calc("MULTIPLY", wide, sign, 8), 780, y)
        lifted = G.vec("ADD", G.vec("ADD", pos, reach_out, 980, y), G.vec("SCALE", n, half, 980, y - 200), 1180, y)
        probe = G.node("GeometryNodeRaycast", 1380, y, "Lip")
        G.wire(G.inp("Skin"), probe.inputs["Target Geometry"])
        G.wire(lifted, probe.inputs["Source Position"])
        G.wire(G.vec("SCALE", n, -1.0, 1180, y - 200), probe.inputs["Ray Direction"])
        G.wire(reach, probe.inputs["Ray Length"])
        return probe

    one, two = bank(1.0, -500), bank(-1.0, -1000)
    seated = G.calc("MULTIPLY", one.outputs["Is Hit"], two.outputs["Is Hit"], 9, "Both lips on the sheet")
    chord = G.vec("SUBTRACT", one.outputs["Hit Position"], two.outputs["Hit Position"], 1600, -500)
    middle = G.vec("ADD", one.outputs["Hit Position"], two.outputs["Hit Position"], 1600, -700)
    middle = G.vec("SCALE", middle, 0.5, 1800, -700)
    chosen = [normal, None]

    def rest(when, side, spot, y, label):
        """Use this direction and place where the condition holds."""
        for k, value in enumerate((side, spot)):
            pick = G.node("GeometryNodeSwitch", 2000, y - 200 * k, label)
            pick.input_type = "VECTOR"
            G.wire(when, pick.inputs["Switch"])
            if chosen[k] is not None:
                G.wire(chosen[k], pick.inputs["False"])
            else:
                G.wire(pos, pick.inputs["False"])
            G.wire(value, pick.inputs["True"])
            chosen[k] = pick.outputs[0]

    # Along an open edge there is sheet on one side only. Take height and slope from that side.
    for probe, way, y in ((one, 1.0, -900), (two, -1.0, -1400)):
        side = G.vec("CROSS_PRODUCT", probe.outputs["Hit Normal"], tangent, 1600, y)
        side = G.vec("NORMALIZE", side, None, 1700, y)
        out = G.vec("SCALE", side, G.calc("MULTIPLY", wide, -way, 8), 1800, y)
        spot = G.vec("ADD", probe.outputs["Hit Position"], out, 1900, y)
        rest(probe.outputs["Is Hit"], side, spot, y, "Rest on one lip")
    rest(seated, G.vec("NORMALIZE", chord, None, 1800, -550), middle, -400, "Rest on both lips")
    lands = G.calc("MAXIMUM", one.outputs["Is Hit"], two.outputs["Is Hit"], 9, "Any lip on the sheet")
    # Both fields belong to the path before it moves.
    store = G.node("GeometryNodeCaptureAttribute", 2000, -200, "Remember the banks")
    store.domain = "POINT"
    store.capture_items.new("VECTOR", "Across")
    G.wire(thin, store.inputs["Geometry"])
    G.wire(chosen[0], store.inputs["Across"])
    seat = G.node("GeometryNodeSetPosition", 2200, 200, "Seat the tool")
    G.wire(store.outputs["Geometry"], seat.inputs["Geometry"])
    G.wire(lands, seat.inputs["Selection"])
    G.wire(chosen[1], seat.inputs["Position"])
    thin, normal = seat.outputs[0], store.outputs["Across"]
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
    # The body may carry shading of its own, for example along a rounded fold. Judge real faces.
    G.wire(normal.outputs["True Normal"], face.inputs["Value"])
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


def straighten(G, mesh, x):
    """Pull every corner with just two edges onto its nearer neighbor and join them."""

    def at(value, index, domain, kind, y):
        n = G.node("GeometryNodeFieldAtIndex", x, y)
        n.data_type = kind
        n.domain = domain
        G.wire(value, n.inputs["Value"])
        G.wire(index, n.inputs["Index"])
        return n.outputs[0]

    ends = G.node("GeometryNodeInputMeshEdgeVertices", x, -1200)
    length = G.vec("DISTANCE", ends.outputs["Position 1"], ends.outputs["Position 2"], x, -1350)
    length = length.node.outputs["Value"]
    pick = G.node("GeometryNodeEdgesOfVertex", x, -1500, "Shorter arm")
    G.wire(length, pick.inputs["Weights"])
    edge = pick.outputs["Edge Index"]
    index = G.node("GeometryNodeInputIndex", x, -1650).outputs[0]
    first = at(ends.outputs["Vertex Index 1"], edge, "EDGE", "INT", -1800)
    second = at(ends.outputs["Vertex Index 2"], edge, "EDGE", "INT", -1950)
    other = G.calc("SUBTRACT", G.calc("ADD", first, second, 7), index, 8, "Other end")
    count = G.node("GeometryNodeInputMeshVertexNeighbors", x, -2100).outputs["Vertex Count"]
    idle = G.calc("LESS_THAN", count, 2.5, 7)
    # Of two idle corners side by side only one moves, or they would trade places.
    busy = G.calc("GREATER_THAN", at(count, other, "POINT", "INT", -2250), 2.5, 9)
    turn = G.calc("MAXIMUM", busy, G.calc("LESS_THAN", index, other, 9), 10)
    here = G.node("GeometryNodeInputPosition", x, -2400).outputs[0]
    pull = G.node("GeometryNodeSetPosition", x, 375, "Drop idle corners")
    G.wire(mesh, pull.inputs["Geometry"])
    G.wire(G.calc("MULTIPLY", idle, turn, 11), pull.inputs["Selection"])
    G.wire(at(here, other, "POINT", "FLOAT_VECTOR", -2550), pull.inputs["Position"])
    join = G.node("GeometryNodeMergeByDistance", x + 200, 375, "Join them")
    G.wire(pull.outputs[0], join.inputs["Geometry"])
    G.wire(G.calc("MULTIPLY", G.inp("Units per mm"), 0.0005, 6), join.inputs["Distance"])
    return join.outputs[0]


def fan(G, mesh, chosen):
    """Split faces around their own middle. Triangulation refuses to flip an exact straight line
    of corners; a fan gives every one of them its own full triangle."""
    middle = G.node("GeometryNodeCaptureAttribute", 1100, 800, "Middle of the face")
    middle.domain = "FACE"
    middle.capture_items.new("VECTOR", "Middle")
    G.wire(mesh, middle.inputs["Geometry"])
    G.wire(G.node("GeometryNodeInputPosition", 900, 800).outputs[0], middle.inputs["Middle"])
    lift = G.node("GeometryNodeExtrudeMesh", 1300, 800, "Stabilize cut faces")
    lift.mode = "FACES"
    G.wire(middle.outputs["Geometry"], lift.inputs["Mesh"])
    G.wire(chosen, lift.inputs["Selection"])
    lift.inputs["Offset Scale"].default_value = 0.0
    lift.inputs["Individual"].default_value = True
    pull = G.node("GeometryNodeSetPosition", 1500, 800, "To the middle")
    G.wire(lift.outputs["Mesh"], pull.inputs["Geometry"])
    G.wire(lift.outputs["Top"], pull.inputs["Selection"])
    G.wire(middle.outputs["Middle"], pull.inputs["Position"])
    join = G.node("GeometryNodeMergeByDistance", 1700, 800, "Close the fan")
    G.wire(pull.outputs[0], join.inputs["Geometry"])
    G.wire(lift.outputs["Top"], join.inputs["Selection"])
    G.wire(G.calc("MULTIPLY", G.inp("Units per mm"), 0.0005, 8), join.inputs["Distance"])
    return join.outputs[0]


def hollow(G):
    """Faces with a corner that bends inward by more than half a micron."""
    index = G.node("GeometryNodeInputIndex", 300, -900).outputs[0]
    spot = G.node("GeometryNodeInputPosition", 300, -1000).outputs[0]
    place = []
    for step in (-1, 1):
        beside = G.node("GeometryNodeOffsetCornerInFace", 500, -900 - 150 * step)
        G.wire(index, beside.inputs["Corner Index"])
        beside.inputs["Offset"].default_value = step
        there = G.node("GeometryNodeFieldAtIndex", 700, -900 - 150 * step)
        there.data_type = "FLOAT_VECTOR"
        there.domain = "CORNER"
        G.wire(spot, there.inputs["Value"])
        G.wire(beside.outputs[0], there.inputs["Index"])
        place.append(there.outputs[0])
    normal = G.node("GeometryNodeFieldOnDomain", 700, -1300, "Face direction")
    normal.data_type = "FLOAT_VECTOR"
    normal.domain = "FACE"
    G.wire(G.node("GeometryNodeInputNormal", 500, -1300).outputs["True Normal"], normal.inputs["Value"])
    turn = G.vec(
        "CROSS_PRODUCT",
        G.vec("SUBTRACT", spot, place[0], 900, -800),
        G.vec("SUBTRACT", place[1], spot, 900, -1000),
        1100,
        -900,
    )
    span = G.vec("DISTANCE", place[1], place[0], 900, -1200).node.outputs["Value"]
    side = G.vec("DOT_PRODUCT", turn, normal.outputs[0], 1300, -900).node.outputs["Value"]
    depth = G.calc("DIVIDE", side, G.calc("MULTIPLY", span, G.inp("Units per mm"), 6), 7, "Bend in mm")
    corner = G.node("GeometryNodeFieldOnDomain", 1500, -900, "Bends inward")
    corner.data_type = "FLOAT"
    corner.domain = "CORNER"
    G.wire(G.calc("LESS_THAN", depth, -0.0005, 8), corner.inputs["Value"])
    face = G.node("GeometryNodeFieldOnDomain", 1700, -900)
    face.data_type = "FLOAT"
    face.domain = "FACE"
    G.wire(corner.outputs[0], face.inputs["Value"])
    return G.calc("GREATER_THAN", face.outputs[0], 0.0001, 8, "Hollow")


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
    # Corners that carry no shape: two edges, one straight line. They are what needles are made of,
    # and two faces that share both edges may be split along one and the same diagonal.
    welded = weld.outputs[0]
    for turn in range(2):
        welded = straighten(G, welded, 470 + 900 * turn)
    # The boolean leaves n-gons wherever the tool crosses a face, with several corners
    # almost on one straight lip. Blender may span those corners with a needle whose
    # direction is meaningless, or run two faces through one interior diagonal.
    # Resolve every n-gon here with a fan. Intact quads stay untouched.
    neighbors = G.node("GeometryNodeInputMeshFaceNeighbors", 320, 10, "Face corners")
    ngon = G.node("ShaderNodeMath", 525, 10, "N-gons only")
    ngon.operation = "GREATER_THAN"
    ngon.inputs[1].default_value = 4.5
    G.wire(neighbors.outputs["Vertex Count"], ngon.inputs[0])
    # A quad along the tool can hide the same needle: three corners in one line.
    touched = G.node("GeometryNodeFieldOnDomain", 110, -560, "Cut by the tool")
    touched.data_type = "FLOAT"
    touched.domain = "EDGE"
    G.wire(boolean.outputs["Intersecting Edges"], touched.inputs["Value"])
    quad = G.calc("GREATER_THAN", neighbors.outputs["Vertex Count"], 3.5, 3)
    quad = G.calc("MULTIPLY", quad, G.calc("GREATER_THAN", touched.outputs[0], 0.0001, 3), 4)
    chosen = G.calc("MAXIMUM", quad, ngon.outputs[0], 6, "Faces to split")
    # The middle of a face that bends inward may lie outside it. Those keep plain triangles.
    dent = hollow(G)
    plain = G.node("GeometryNodeTriangulate", 925, 385, "Split hollow faces")
    plain.inputs["N-gon Method"].default_value = "Beauty"
    plain.inputs["Quad Method"].default_value = "Beauty"
    G.wire(welded, plain.inputs["Mesh"])
    G.wire(G.calc("MULTIPLY", chosen, dent, 9), plain.inputs["Selection"])
    walls = fan(G, plain.outputs[0], chosen)
    restore = G.sub(normal_group, 1190, 390, "Isolate side walls")
    G.wire(walls, restore.inputs["Panels"])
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
