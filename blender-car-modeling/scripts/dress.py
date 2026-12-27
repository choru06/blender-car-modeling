"""Turn the audited cut into sheet metal, glass, lamps and joint strips. The cut itself stays as it is."""

import argparse
from collections import Counter
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree
from cut_identity import indexed_distance, oriented
from cut_nodes import arrange, blank, feed, graph, info, knob, link, node, output
from late_cut import components
from panel_audit import Panel
from quality import check, flag, read, result, write
from sheet import (
    BOWL_MM,
    FRIT_MM,
    LENS_MM,
    PANE_DEEP_MM,
    PANE_MM,
    SCREEN_DEEP_MM,
    SCREEN_MM,
    hard_edges,
)

NAMES = dict(metal="Body panels", screen="Bonded glass", pane="Side glass", lamp="Lenses", bowl="Lamp housings")
CODE = dict(screen=1, pane=2, lamp=3)
STRIP = dict(seal=dict(name="Glass seals", under=1.0, high=5.0), moulding=dict(name="Roof mouldings", under=0.8, high=6.0))
SLACK = 0.3  # mm between a strip and each wall of its gap
WALL = 2.0  # mm of plastic around a lamp
NOISE = 0.01  # mm; moving a part of the audited cut shifts its corners by a few thousandths against each other
BEHIND = 2.0  # mm between a lens and its housing


class Tree:
    """Short names for the node types used here."""

    def __init__(self, ob, title, source=False):
        self.g, self.ob = graph(ob, title, source), ob

    def put(self, kind, title="", **fields):
        n = node(self.g, kind, 0, 0, title)
        for k, v in fields.items():
            setattr(n, k, v)
        return n

    def set(self, n, **values):
        for k, v in values.items():
            sock = n.inputs[k.replace("_", " ")]
            if isinstance(v, bpy.types.NodeSocket):
                feed(self.g, v, sock)
            else:
                sock.default_value = v
        return n

    def m(self, op, *args, clamp=False):
        n = self.put("ShaderNodeMath", operation=op, use_clamp=clamp)
        for sock, v in zip(n.inputs, args):
            if isinstance(v, bpy.types.NodeSocket):
                feed(self.g, v, sock)
            else:
                sock.default_value = v
        return n.outputs[0]

    def v(self, op, a, b=None):
        n = self.put("ShaderNodeVectorMath", operation=op)
        feed(self.g, a, n.inputs[0])
        if b is not None:
            sock = n.inputs["Scale"] if op == "SCALE" else n.inputs[1]
            if isinstance(b, bpy.types.NodeSocket):
                feed(self.g, b, sock)
            else:
                sock.default_value = b
        return n.outputs["Value" if op in ("DOT_PRODUCT", "DISTANCE", "LENGTH") else "Vector"]

    def value(self, ctrl, key, scale):
        n = self.put("ShaderNodeValue", key)
        n.outputs[0].default_value = ctrl[key] * scale  # right from the first evaluation on
        link(n.outputs[0], "default_value", ctrl, key, scale)
        return n.outputs[0]

    def position(self):
        return self.put("GeometryNodeInputPosition").outputs[0]

    def named(self, name, kind="FLOAT"):
        n = self.put("GeometryNodeInputNamedAttribute", data_type=kind)
        n.inputs["Name"].default_value = name
        return n.outputs["Attribute"]

    def near(self, geometry, element, at=None):
        n = self.put("GeometryNodeProximity", target_element=element)
        feed(self.g, geometry, n.inputs[0])
        if at is not None:
            feed(self.g, at, n.inputs["Sample Position"])
        return n.outputs["Position"], n.outputs["Distance"]

    def normal_of(self, skin, at):
        """Outward direction of the uncut skin beside a point, without steps from face to face."""
        smooth = self.put("GeometryNodeFieldOnDomain", data_type="FLOAT_VECTOR", domain="POINT")
        feed(self.g, self.put("GeometryNodeInputNormal").outputs["Normal"], smooth.inputs[0])
        n = self.put("GeometryNodeSampleNearestSurface", data_type="FLOAT_VECTOR")
        feed(self.g, skin, n.inputs["Mesh"])
        feed(self.g, smooth.outputs[0], n.inputs["Value"])
        feed(self.g, at, n.inputs["Sample Position"])
        return self.v("NORMALIZE", n.outputs[0])

    def move(self, geometry, position):
        n = self.put("GeometryNodeSetPosition")
        feed(self.g, geometry, n.inputs["Geometry"])
        feed(self.g, position, n.inputs["Position"])
        return n.outputs[0]

    def finish(self, geometry, material):
        n = self.put("GeometryNodeSetMaterial")
        feed(self.g, geometry, n.inputs["Geometry"])
        n.inputs["Material"].default_value = material
        output(self.g, n.outputs[0], 0)
        arrange(self.g)


def paint(name, colour, rough=0.4, metal=0.0, coat=0.0, clear=0.0, frit=None):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    tree = mat.node_tree
    base = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    for key, value in (("Base Color", (*colour, 1)), ("Roughness", rough), ("Metallic", metal),
                       ("Coat Weight", coat), ("Transmission Weight", clear)):  # fmt: skip
        base.inputs[key].default_value = value
    mat.diffuse_color = (*colour, 0.45 if clear else 1)
    if frit is not None:
        # The border is printed on the glass. It fades over the last few millimetres like the dot pattern.
        edge = tree.nodes.new("ShaderNodeAttribute")
        edge.attribute_name = "edge_mm"
        step = tree.nodes.new("ShaderNodeMapRange")
        step.inputs["From Min"].default_value = frit - 2
        step.inputs["From Max"].default_value = frit + 2
        tree.links.new(edge.outputs["Fac"], step.inputs["Value"])
        tree.links.new(step.outputs["Result"], base.inputs["Transmission Weight"])
        mix = tree.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        a, b = [s for s in mix.inputs if s.type == "RGBA"]
        a.default_value, b.default_value = (0.005, 0.005, 0.006, 1), (*colour, 1)
        tree.links.new(step.outputs["Result"], mix.inputs[0])
        tree.links.new(next(s for s in mix.outputs if s.type == "RGBA"), base.inputs["Base Color"])
    return mat


def marks(col, parts, mm):
    """One point of skin per fitted part. The live graph finds the piece again from it."""
    ob = blank(col, "Part marks")
    me = ob.data
    me.from_pydata([[x / mm for x in r["seed_mm"]] for r in parts], [], [])
    for name, kind, values in (
        ("kind", "INT", [CODE[r["kind"]] for r in parts]),
        ("reach", "FLOAT", [(r["reach_mm"] + 0.05) / mm for r in parts]),
        ("room", "FLOAT", [r["room_mm"] / mm for r in parts]),
    ):
        me.attributes.new(name, kind, "POINT").data.foreach_set("value", values)
    me.attributes.new("inward", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", [x for r in parts for x in r["axis"]])
    ob.hide_render = True
    return ob


def pick(t, source, seeds, codes):
    """Keep the loose pieces that carry a mark of these kinds. Without codes keep all others."""
    chosen = None
    for code in codes or CODE.values():
        only = t.put("GeometryNodeSeparateGeometry", domain="POINT")
        feed(t.g, seeds, only.inputs["Geometry"])
        same = t.m("COMPARE", t.named("kind"), float(code), 0.1)
        feed(t.g, same, only.inputs["Selection"])
        gap = t.near(only.outputs["Selection"], "POINTS")[1]
        hit = t.m("LESS_THAN", gap, sampled(t, only.outputs["Selection"], t.named("reach")))
        # An empty set of marks reports distance zero.
        size = t.put("GeometryNodeAttributeDomainSize", component="MESH")
        feed(t.g, only.outputs["Selection"], size.inputs[0])
        hit = t.m("MULTIPLY", hit, t.m("GREATER_THAN", size.outputs["Point Count"], 0.5))
        chosen = hit if chosen is None else t.m("MAXIMUM", chosen, hit)
    island = t.put("GeometryNodeInputMeshIsland").outputs["Island Index"]
    total = t.put("GeometryNodeAccumulateField", data_type="FLOAT", domain="POINT")
    feed(t.g, chosen, total.inputs["Value"])
    feed(t.g, island, total.inputs["Group ID"])
    marked = t.m("GREATER_THAN", total.outputs["Total"], 0.5)
    drop = t.put("GeometryNodeDeleteGeometry", domain="POINT")
    feed(t.g, source, drop.inputs["Geometry"])
    feed(t.g, t.m("SUBTRACT", 1.0, marked) if codes else marked, drop.inputs["Selection"])
    return drop.outputs[0]


def sampled(t, cloud, field, kind="FLOAT"):
    here = t.put("GeometryNodeSampleNearest", domain="POINT")
    feed(t.g, cloud, here.inputs["Geometry"])
    n = t.put("GeometryNodeSampleIndex", data_type=kind, domain="POINT")
    feed(t.g, cloud, n.inputs["Geometry"])
    feed(t.g, field, n.inputs["Value"])
    feed(t.g, here.outputs["Index"], n.inputs["Index"])
    return n.outputs[0]


def edge_distance(t, spec, kind, mm):
    """Distance to the edge of a glass or lens in mm. Joints that only end on it do not count."""
    least = None
    own = {r["line"] for r in spec["parts"] if r["kind"] == kind}
    for c in [c for c in spec["cuts"] if c["id"] in own] or spec["cuts"]:
        line = t.put("GeometryNodeCurveToMesh")
        feed(t.g, info(t.g, bpy.context.scene.objects[c["rail"]], 0, 0), line.inputs["Curve"])
        d = t.m("SUBTRACT", t.m("MULTIPLY", t.near(line.outputs[0], "EDGES")[1], mm), c["gap_mm"] / 2)
        least = d if least is None else t.m("MINIMUM", least, d)
    return t.m("MAXIMUM", least, 0.0)


def housings(spec):
    """One housing per closed lamp line, however many lenses lie inside it."""
    from qa_native import coords

    mm = bpy.context.scene.unit_settings.scale_length * 1000
    rows = []
    for c in spec["cuts"]:
        mine = [r for r in spec.get("parts") or [] if r["kind"] == "lamp" and r["line"] == c["id"]]
        if not mine:
            continue
        loop = np.asarray(coords(bpy.context.scene.objects[c["rail"]])[0][0], float) * mm
        axis = np.mean([r["axis"] for r in mine], 0)
        axis /= np.linalg.norm(axis)
        turn = np.cross(loop - loop.mean(0), np.roll(loop, -1, 0) - loop.mean(0)).sum(0) @ axis
        rows.append(dict(rail=c["rail"], gap=c["gap_mm"], centre=loop.mean(0), axis=axis, flip=turn > 0,
                         room=max(r["room_mm"] for r in mine)))  # fmt: skip
    return rows


def bowl(t, base, lamp, ctrl, mm):
    """A parabolic reflector behind the lens, laid out as rings from the lamp line to its middle."""
    grid = t.put("GeometryNodeMeshGrid")
    t.set(grid, Size_X=1.0, Size_Y=1.0, Vertices_X=97, Vertices_Y=17)
    place = t.put("ShaderNodeSeparateXYZ")
    feed(t.g, t.position(), place.inputs[0])
    around, ring = (t.m("ADD", place.outputs[i], 0.5) for i in (0, 1))
    line = t.put("GeometryNodeSampleCurve", mode="FACTOR", data_type="FLOAT_VECTOR", use_all_curves=True)
    feed(t.g, info(t.g, bpy.context.scene.objects[lamp["rail"]], 0, 0), line.inputs["Curves"])
    feed(t.g, around, line.inputs["Factor"])
    at, _ = t.near(base, "FACES", line.outputs["Position"])
    up = t.normal_of(base, at)
    centre = t.put("FunctionNodeInputVector", "Middle of the lamp")
    centre.vector = lamp["centre"] / mm
    centre = centre.outputs[0]
    aside = t.v("NORMALIZE", t.v("CROSS_PRODUCT", line.outputs["Tangent"], up))
    side = t.m("SIGN", t.v("DOT_PRODUCT", aside, t.v("SUBTRACT", centre, at)))
    rim = t.v("ADD", at, t.v("SCALE", aside, t.m("MULTIPLY", side, (lamp["gap"] / 2 + 1.5) / mm)))
    low = t.m("ADD", t.value(ctrl, "Lens thickness", 1 / mm), t.value(ctrl, "Lens depth", 1 / mm))
    rim = t.v("SUBTRACT", rim, t.v("SCALE", up, t.m("ADD", low, BEHIND / mm)))
    deep = t.m("MINIMUM", t.value(ctrl, "Housing depth", 1 / mm), 0.9 * lamp["room"] / mm)
    inward = t.put("FunctionNodeInputVector", "Away from the lens")
    inward.vector = lamp["axis"]
    # Even rings, then one wider step to the middle point. Needles there would fold in the wall.
    left = t.m("MULTIPLY", t.m("SUBTRACT", 1.0, t.m("MULTIPLY", ring, 0.9)), t.m("LESS_THAN", ring, 0.97))
    fall = t.m("MULTIPLY", deep, t.m("SUBTRACT", 1.0, t.m("MULTIPLY", left, left)))
    spot = t.v("ADD", t.v("ADD", rim, t.v("SCALE", t.v("SUBTRACT", centre, rim), t.m("SUBTRACT", 1.0, left))), t.v("SCALE", inward.outputs[0], fall))
    weld = t.put("GeometryNodeMergeByDistance")
    feed(t.g, t.move(grid.outputs["Mesh"], spot), weld.inputs["Geometry"])
    weld.inputs["Distance"].default_value = 0.02 / mm
    if lamp["flip"]:
        turn = t.put("GeometryNodeFlipFaces")
        feed(t.g, weld.outputs[0], turn.inputs[0])
        return turn.outputs[0]
    return weld.outputs[0]


def rounded(ob, width):
    rim = ob.modifiers.new("Rounded edges", "BEVEL")
    rim.limit_method, rim.angle_limit = "ANGLE", math.radians(60)
    rim.width, rim.segments, rim.use_clamp_overlap = width, 4, True
    rim.miter_outer = "MITER_ARC"


def build(spec, mm):
    scene = bpy.context.scene
    from hierarchy import Vehicle

    rig = Vehicle(spec.get("root", "Vehicle"))
    source = scene.objects[spec["output"]]
    skin = scene.objects.get(spec["output"] + " cut skin")
    check(skin and "Panel Controls" in scene.objects, "Dress the live cut that car.py cut produced")
    check("Part marks" not in scene.objects, "This cut is dressed already. Change its controls, or start from the cut")
    parts, strips = spec.get("parts") or [], spec.get("strips") or []
    lamps = housings(spec)
    awake = [m for m in source.modifiers if m.show_viewport]
    for m in awake:
        m.show_viewport = False  # every change below would otherwise compute the whole cut again
    wish = spec.get("dress", {})
    t0 = float(spec["thickness_mm"])
    col, metal_col = rig.bucket("parts"), rig.bucket("panels")
    seeds = marks(col, parts, mm)
    # Separate from the cut controls, so that moving a glass does not compute the whole cut again.
    ctrl = bpy.data.objects.new("Fitting Controls", None)
    col.objects.link(ctrl)
    ctrl.empty_display_type, ctrl.empty_display_size = "PLAIN_AXES", 85 / mm
    made = {}
    kinds = {r["kind"] for r in parts}
    mats = dict(
        metal=paint("Paint", (0.32, 0.36, 0.42), 0.35, 0.5, 1.0),
        screen=paint("Bonded glass", (0.86, 0.92, 0.9), 0.02, clear=1.0, frit=float(wish.get("frit_mm", FRIT_MM))),
        pane=paint("Side glass", (0.86, 0.92, 0.9), 0.02, clear=1.0),
        lamp=paint("Lens", (0.95, 0.96, 0.98), 0.03, clear=1.0),
        bowl=paint("Lamp housing", (0.05, 0.05, 0.055), 0.45),
        seal=paint("Rubber", (0.012, 0.012, 0.013), 0.7),
        moulding=paint("Moulding", (0.02, 0.02, 0.022), 0.45),
    )

    ob = made["metal"] = blank(metal_col, NAMES["metal"])
    t = Tree(ob, "01 | Sheet metal only")
    whole = info(t.g, source, 0, 0)
    t.finish(pick(t, whole, info(t.g, seeds, 0, 0), None) if parts else whole, mats["metal"])

    sizes = dict(
        screen=(wish.get("screen_mm", SCREEN_MM), wish.get("screen_deep_mm", SCREEN_DEEP_MM), "Screen"),
        pane=(wish.get("pane_mm", PANE_MM), wish.get("pane_deep_mm", PANE_DEEP_MM), "Side glass"),
        lamp=(wish.get("lens_mm", LENS_MM), wish.get("lens_deep_mm", 0.0), "Lens"),
    )
    for kind in ("screen", "pane", "lamp"):
        if kind not in kinds:
            continue
        thick, deep, word = sizes[kind]
        check(thick >= t0, f"{word} must be at least as thick as the cut, {t0:g} mm")
        knob(ctrl, word + " thickness", float(thick), t0, 30.0, "Thickness of the part in mm")
        knob(ctrl, word + " depth", float(deep), 0.0, 30.0, "Outer face below the sheet metal in mm")
        ob = made[kind] = blank(col, NAMES[kind])
        t = Tree(ob, f"01 | {NAMES[kind]}")
        kept = pick(t, info(t.g, source, 0, 0), info(t.g, seeds, 0, 0), [CODE[kind]])
        base = info(t.g, skin, 0, 0)
        p = t.position()
        under = t.near(base, "FACES", p)[1]
        # Only the inner half moves, so the round edges keep their radius.
        inner = t.m("GREATER_THAN", under, t0 / 2 / mm)
        grow = t.m("MULTIPLY", inner, t.m("SUBTRACT", t.value(ctrl, word + " thickness", 1 / mm), t0 / mm))
        sink = t.m("ADD", grow, t.value(ctrl, word + " depth", 1 / mm))
        # The inner face of the cut is true to a few hundredths. On clear glass even that shows, so
        # its corners go exactly to the asked depth.
        short = t.m("SUBTRACT", t0 / mm, under)
        level = t.m("LESS_THAN", t.m("ABSOLUTE", short), 0.03 / mm)
        sink = t.m("ADD", sink, t.m("MULTIPLY", level, short))
        store = t.put("GeometryNodeStoreNamedAttribute", data_type="FLOAT", domain="POINT")
        feed(t.g, kept, store.inputs["Geometry"])
        store.inputs["Name"].default_value = "edge_mm"
        feed(t.g, edge_distance(t, spec, kind, mm), store.inputs["Value"])
        t.finish(t.move(store.outputs[0], t.v("SUBTRACT", p, t.v("SCALE", t.normal_of(base, p), sink))), mats[kind])

    if lamps and float(wish.get("housing_mm", BOWL_MM)) > 0:
        knob(ctrl, "Housing depth", float(wish.get("housing_mm", BOWL_MM)), 5.0, 300.0, "Deepest point behind the lens in mm")
        ob = made["bowl"] = blank(col, NAMES["bowl"])
        t = Tree(ob, "01 | Lamp housings")
        base = info(t.g, skin, 0, 0)
        both = t.put("GeometryNodeJoinGeometry")
        for lamp in lamps:
            feed(t.g, bowl(t, base, lamp, ctrl, mm), both.inputs[0])
        smooth = t.put("GeometryNodeSetShadeSmooth")
        feed(t.g, both.outputs[0], smooth.inputs[0])
        t.finish(smooth.outputs[0], mats["bowl"])
        wall = ob.modifiers.new("02 | Wall", "SOLIDIFY")
        wall.thickness, wall.offset, wall.use_even_offset = WALL / mm, -1.0, True
        rounded(ob, 0.6 / mm)

    for kind, shape in STRIP.items():
        rows = [r for r in strips if r["kind"] == kind]
        if not rows:
            continue
        ob = made[kind] = blank(col, shape["name"])
        t = Tree(ob, f"01 | {shape['name']}")
        base = info(t.g, skin, 0, 0)
        both = t.put("GeometryNodeJoinGeometry")
        parts_of = {r["line"]: r["kind"] for r in parts}
        for r in rows:
            under = shape["under"] + (sizes[parts_of[r["line"]]][1] if kind == "seal" else 0.0)
            wide = r["gap_mm"] - 2 * SLACK
            check(wide >= 1.0, f"{r['line']}: this gap is too narrow for a strip")
            curve = info(t.g, scene.objects[r["rail"]], 0, 0)
            even = t.put("GeometryNodeResampleCurve")
            even.inputs["Mode"].default_value = "Length"
            even.inputs["Length"].default_value = 4.0 / mm
            feed(t.g, curve, even.inputs["Curve"])
            curve = even.outputs[0]
            if not r["closed"]:
                trim = t.put("GeometryNodeTrimCurve", mode="LENGTH")
                feed(t.g, curve, trim.inputs["Curve"])
                whole = t.put("GeometryNodeCurveLength")
                feed(t.g, curve, whole.inputs[0])
                a, b = [s for s in trim.inputs if s.type == "VALUE" and s.enabled][-2:]
                a.default_value = r["short_mm"][0] / mm
                feed(t.g, t.m("SUBTRACT", whole.outputs[0], r["short_mm"][1] / mm), b)
                curve = trim.outputs[0]
            p = t.position()
            up = t.normal_of(base, p)
            at, _ = t.near(base, "FACES", p)
            curve = t.move(curve, t.v("SUBTRACT", at, t.v("SCALE", up, (under + shape["high"] / 2) / mm)))
            stand = t.put("GeometryNodeSetCurveNormal")
            stand.inputs["Mode"].default_value = "Free"
            feed(t.g, curve, stand.inputs["Curve"])
            feed(t.g, up, stand.inputs["Normal"])
            box = t.put("GeometryNodeCurvePrimitiveQuadrilateral")
            t.set(box, Width=shape["high"] / mm, Height=wide / mm)
            curl = t.put("GeometryNodeFilletCurve")
            curl.inputs["Mode"].default_value = "Poly"
            feed(t.g, box.outputs[0], curl.inputs["Curve"])
            curl.inputs["Count"].default_value = 4
            curl.inputs["Radius"].default_value = min(1.5, 0.45 * wide) / mm
            sweep = t.put("GeometryNodeCurveToMesh")
            feed(t.g, stand.outputs[0], sweep.inputs["Curve"])
            feed(t.g, curl.outputs[0], sweep.inputs["Profile Curve"])
            sweep.inputs["Fill Caps"].default_value = True
            feed(t.g, sweep.outputs[0], both.inputs[0])
        smooth = t.put("GeometryNodeSetShadeSmooth")
        feed(t.g, both.outputs[0], smooth.inputs[0])
        t.finish(smooth.outputs[0], mats[kind])
        rounded(ob, 0.5 / mm)
    ctrl.update_tag()  # its newest values must reach the drivers
    # The audited object stays in the file, out of sight, as the source of everything above.
    source.hide_render = True
    source.hide_set(True)
    rig.assign([o for k, o in made.items() if k != "metal"] + [seeds, ctrl], "parts")
    rig.assign([made["metal"]], "panels")
    seeds.hide_set(True)
    for m in awake:
        m.show_viewport = True
    return made, sizes, lamps


def review(spec, made, sizes, lamps, mm):
    scene, issues = bpy.context.scene, []
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    parts, strips = spec.get("parts") or [], spec.get("strips") or []
    seen, report = {}, {}
    count = {k: sum(r["kind"] == k for r in parts) for k in CODE}
    count.update(metal=spec["expected_islands"] - len(parts), bowl=len(lamps))
    count.update({k: sum(r["kind"] == k for r in strips) for k in STRIP})
    for kind, ob in made.items():
        tree = [n.message for m in ob.evaluated_get(dg).modifiers if m.type == "NODES" for n in m.node_warnings]
        try:
            body = seen[kind] = Panel(ob, dg, mm)
        except ValueError as exc:
            flag(issues, "PART_MISSING", ob.name, "Nothing was made. Check the part marks.", reason=str(exc))
            continue
        pieces, edge = components(body.faces), hard_edges(body.p, body.faces, noise_mm=NOISE)
        report[kind] = dict(object=ob.name, pieces=pieces, **body.polygon_edges, hard_edges=edge["count"])
        if tree:
            flag(issues, "PART_GRAPH", ob.name, "The live graph reports a problem.", messages=tree)
        if pieces != count[kind]:
            flag(issues, "PART_COUNT", ob.name, "A part is missing or doubled. Check that each mark lies inside its part.",
                 found=pieces, expected=count[kind])  # fmt: skip
        if any(body.polygon_edges.values()):
            flag(issues, "PART_OPEN", ob.name, "This part is not a closed solid.", **body.polygon_edges)
        if edge["count"]:
            flag(issues, "HARD_EDGE", ob.name, "No real part has an edge without a radius.", count=edge["count"],
                 turn_deg=float(edge["turn_deg"].max()), xyz_m=edge["xyz_mm"][0] / 1000)  # fmt: skip
    if "bowl" in seen:
        body = seen["bowl"]
        own = [(a, b) for a, b in body.tree.overlap(body.tree) if a < b and not {*body.faces[a]} & {*body.faces[b]}]
        if own:
            flag(issues, "HOUSING_FOLDS", made["bowl"].name,
                 "This lamp outline is too bent for one simple housing. Set dress.housing_mm to 0 and model it by hand.",
                 faces=len(own), xyz_m=body.p[body.faces[own[0][0]]].mean(0) / 1000)  # fmt: skip
    keys = list(seen)
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            hit = seen[a].tree.overlap(seen[b].tree)
            if hit:
                at = seen[a].p[seen[a].faces[hit[0][0]]].mean(0)
                flag(issues, "PARTS_COLLIDE", f"{made[a].name} / {made[b].name}",
                     "These parts run into each other. Reduce the housing depth, or move the glass.",
                     faces=len(hit), xyz_m=at / 1000)  # fmt: skip
    skin = Panel(scene.objects[spec["output"] + " cut skin"], dg, mm)
    measured = []
    for r in parts:
        if r["kind"] not in seen:
            continue
        thick, deep, _ = sizes[r["kind"]]
        q, n, _, _ = skin.tree.find_nearest(Vector(r["seed_mm"]))
        tree = seen[r["kind"]].tree
        top = tree.ray_cast(q + n * 5, -n, 60)
        low = tree.ray_cast(top[0] - n * 0.2, -n, 60) if top[0] else (None,)
        if top[0] is None or low[0] is None:
            flag(issues, "PART_MISSING", r["line"] or r["kind"], "No part at its mark.", xyz_mm=r["seed_mm"])
            continue
        row = dict(kind=r["kind"], line=r["line"], depth_mm=round(top[3] - 5, 2), thickness_mm=round(low[3] + 0.2, 2))
        if r["kind"] == "lamp" and "bowl" in seen:
            floor = seen["bowl"].tree.ray_cast(low[0] - n * 0.2, -n, 500)
            row["housing_mm"] = round(floor[3], 1) if floor[0] else None
        measured.append(row)
        if abs(row["depth_mm"] - deep) > 0.15 or abs(row["thickness_mm"] - thick) > 0.25:
            flag(issues, "PART_SIZE", r["line"] or r["kind"], "Depth or thickness is not what was asked for.",
                 wanted=[deep, thick], **row)  # fmt: skip
    return issues, report, measured


def moved(before, after):
    """What is different between two evaluations of the cut, whatever the order of points and faces. Blender on Windows numbers the same cut anew each time.

    Every point of one must lie on a point of the other, and every face must join the same points"""
    far = indexed_distance(before, after)
    if far is not None:
        return dict(points=0, faces=0, edges=0, far_mm=far)
    if not len(before.p) or not len(after.p):
        return dict(points=abs(len(before.p)-len(after.p)), faces=0, edges=0, far_mm=0.0)
    tree = KDTree(len(before.p))
    for i, x in enumerate(before.p):
        tree.insert(x, i)
    tree.balance()
    a, b = [tree.find(x) for x in before.p], [tree.find(x) for x in after.p]
    faces = lambda body, hit: Counter(oriented(f, hit) for f in body.faces)
    fa, fb = faces(before, a), faces(after, b)
    edges = lambda body, hit: Counter(tuple(sorted((hit[i][1],hit[j][1]))) for i,j in getattr(body,"e",()))
    ea, eb = edges(before,a), edges(after,b)
    pa, pb = Counter(h[1] for h in a), Counter(h[1] for h in b)
    return dict(points=(pa - pb).total() + (pb - pa).total(), faces=(fa - fb).total() + (fb - fa).total(),
                edges=(ea-eb).total()+(eb-ea).total(),far_mm=float(max(h[2] for h in b)))


def run(spec, trial=None):
    scene = bpy.context.scene
    mm = scene.unit_settings.scale_length * 1000
    parts = spec.get("parts") or []
    check(spec.get("output") in scene.objects, "Open the blend file that car.py cut saved")
    before = Panel(scene.objects[spec["output"]], bpy.context.evaluated_depsgraph_get(), mm)
    check(components(before.faces) == spec["expected_islands"] and not any(before.polygon_edges.values()),
          "This is not the cut that belongs to the specification")  # fmt: skip
    made, sizes, lamps = build(spec, mm)
    issues, report, measured = review(spec, made, sizes, lamps, mm)
    after = Panel(scene.objects[spec["output"]], bpy.context.evaluated_depsgraph_get(), mm)
    change = moved(before, after)
    check(change["points"] == change["faces"] == change["edges"] == 0 and change["far_mm"] < 1e-3,
          f"The audited cut changed: {change}")
    from hierarchy import Vehicle

    issues += Vehicle(spec.get("root", "Vehicle")).audit()["issues"]
    notes = []
    if not parts:
        notes.append("No closed glass or lamp line was cut, so only strips and paint were added.")
    asked = spec.get("dress", {})
    guess = [k for k in ("screen_mm", "screen_deep_mm", "frit_mm", "pane_mm", "pane_deep_mm", "lens_mm", "housing_mm") if k not in asked]
    if parts and guess:
        notes.append("Usual production sizes were used for: " + ", ".join(guess) + ".")
    data = dict(status=result(issues), scope="Fitted parts on the audited cut. Lamp internals and cabin are not modelled.",
                basis=scene.get("guide_basis", "measured"), issues=issues, assumed=notes, objects=report, parts=measured,
                trial=None)  # fmt: skip
    if trial and data["status"] == "PASS":
        check(trial.suffix == ".blend" and not trial.exists(), "Fresh .blend required")
        bpy.ops.wm.save_as_mainfile(filepath=str(trial.resolve()), copy=True)
        data["trial"] = trial.name
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("spec", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--trial", type=Path)
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    check(bpy.app.background and bpy.data.filepath, "Open the saved cut")
    from vehicle_approval import native_guard

    if native_guard(a.spec, a.report, "dress"):
        write(a.report, run(read(a.spec), a.trial))
