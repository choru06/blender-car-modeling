"""Turn the audited cut into sheet metal, glass, lamps and joint strips. The cut itself stays as it is."""

import argparse
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
import numpy as np
from mathutils import Vector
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


def edge_distance(t, spec, mm):
    """Distance to the nearest opening, in mm, measured from the wall of the gap."""
    least = None
    for c in spec["cuts"]:
        line = t.put("GeometryNodeCurveToMesh")
        feed(t.g, info(t.g, bpy.context.scene.objects[c["rail"]], 0, 0), line.inputs["Curve"])
        d = t.m("SUBTRACT", t.m("MULTIPLY", t.near(line.outputs[0], "EDGES")[1], mm), c["gap_mm"] / 2)
        least = d if least is None else t.m("MINIMUM", least, d)
    return t.m("MAXIMUM", least, 0.0)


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
    ctrl = scene.objects.get("Panel Controls")
    check(skin and ctrl, "Dress the live cut that car.py cut produced")
    check("Part marks" not in scene.objects, "This cut is dressed already. Change its controls, or start from the cut")
    parts, strips = spec.get("parts") or [], spec.get("strips") or []
    wish = spec.get("dress", {})
    t0 = float(spec["thickness_mm"])
    col, metal_col = rig.bucket("parts"), rig.bucket("panels")
    seeds = marks(col, parts, mm)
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
        store = t.put("GeometryNodeStoreNamedAttribute", data_type="FLOAT", domain="POINT")
        feed(t.g, kept, store.inputs["Geometry"])
        store.inputs["Name"].default_value = "edge_mm"
        feed(t.g, edge_distance(t, spec, mm), store.inputs["Value"])
        t.finish(t.move(store.outputs[0], t.v("SUBTRACT", p, t.v("SCALE", t.normal_of(base, p), sink))), mats[kind])

    if "lamp" in kinds:
        knob(ctrl, "Housing depth", float(wish.get("housing_mm", BOWL_MM)), 5.0, 300.0, "Deepest point behind the lens in mm")
        ob = made["bowl"] = blank(col, NAMES["bowl"])
        t = Tree(ob, "01 | Lamp housings")
        cloud = info(t.g, seeds, 0, 0)
        base = info(t.g, skin, 0, 0)
        kept = pick(t, info(t.g, source, 0, 0), cloud, [CODE["lamp"]])
        p = t.position()
        # The back face of the lens, laid out again as a bowl.
        back = t.put("GeometryNodeFieldOnDomain", data_type="FLOAT", domain="FACE")
        feed(t.g, t.near(base, "FACES", p)[1], back.inputs[0])
        drop = t.put("GeometryNodeDeleteGeometry", domain="FACE")
        feed(t.g, kept, drop.inputs["Geometry"])
        feed(t.g, t.m("LESS_THAN", back.outputs[0], (t0 - 0.05) / mm), drop.inputs["Selection"])
        fine = t.put("GeometryNodeSubdivideMesh")
        feed(t.g, drop.outputs[0], fine.inputs["Mesh"])
        fine.inputs["Level"].default_value = 2
        lamps = t.put("GeometryNodeSeparateGeometry", domain="POINT")
        feed(t.g, cloud, lamps.inputs["Geometry"])
        feed(t.g, t.m("COMPARE", t.named("kind"), float(CODE["lamp"]), 0.1), lamps.inputs["Selection"])
        lamps = lamps.outputs["Selection"]
        room = sampled(t, lamps, t.named("room"))
        depth = t.m("MINIMUM", t.value(ctrl, "Housing depth", 1 / mm), t.m("MULTIPLY", room, 0.9))
        far = t.m("DIVIDE", t.m("DIVIDE", edge_distance(t, spec, mm), mm), t.m("MULTIPLY", room, 0.8))
        rest = t.m("SUBTRACT", 1.0, far, clamp=True)
        shape = t.m("SUBTRACT", 1.0, t.m("MULTIPLY", rest, rest))
        soft = t.put("GeometryNodeBlurAttribute", data_type="FLOAT")
        feed(t.g, shape, soft.inputs["Value"])
        soft.inputs["Iterations"].default_value = 24
        at, _ = t.near(base, "FACES", p)
        start = t.v("SCALE", t.normal_of(base, p), t.m("ADD", t.value(ctrl, "Lens thickness", 1 / mm), BEHIND / mm))
        down = t.v("SCALE", sampled(t, lamps, t.named("inward", "FLOAT_VECTOR"), "FLOAT_VECTOR"),
                   t.m("MULTIPLY", soft.outputs[0], depth))  # fmt: skip
        smooth = t.put("GeometryNodeSetShadeSmooth")
        feed(t.g, t.move(fine.outputs[0], t.v("ADD", t.v("SUBTRACT", at, start), down)), smooth.inputs[0])
        t.finish(smooth.outputs[0], mats["bowl"])
        wall = ob.modifiers.new("02 | Wall", "SOLIDIFY")
        wall.thickness, wall.offset, wall.use_even_offset = WALL / mm, -1.0, False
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
    # The audited object stays in the file, out of sight, as the source of everything above.
    source.hide_render = True
    source.hide_set(True)
    rig.assign([o for k, o in made.items() if k != "metal"] + [seeds], "parts")
    rig.assign([made["metal"]], "panels")
    seeds.hide_set(True)
    return made, sizes


def review(spec, made, sizes, mm):
    scene, issues = bpy.context.scene, []
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    parts, strips = spec.get("parts") or [], spec.get("strips") or []
    seen, report = {}, {}
    count = {k: sum(r["kind"] == k for r in parts) for k in CODE}
    count.update(metal=spec["expected_islands"] - len(parts), bowl=count["lamp"])
    count.update({k: sum(r["kind"] == k for r in strips) for k in STRIP})
    for kind, ob in made.items():
        tree = [n.message for m in ob.evaluated_get(dg).modifiers if m.type == "NODES" for n in m.node_warnings]
        try:
            body = seen[kind] = Panel(ob, dg, mm)
        except ValueError as exc:
            flag(issues, "PART_MISSING", ob.name, "Nothing was made. Check the part marks.", reason=str(exc))
            continue
        pieces, edge = components(body.faces), hard_edges(body.p, body.faces)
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


def run(spec, trial=None):
    scene = bpy.context.scene
    mm = scene.unit_settings.scale_length * 1000
    parts, strips = spec.get("parts") or [], spec.get("strips") or []
    check(spec.get("output") in scene.objects, "Open the blend file that car.py cut saved")
    before = Panel(scene.objects[spec["output"]], bpy.context.evaluated_depsgraph_get(), mm)
    check(components(before.faces) == spec["expected_islands"] and not any(before.polygon_edges.values()),
          "This is not the cut that belongs to the specification")  # fmt: skip
    made, sizes = build(spec, mm)
    issues, report, measured = review(spec, made, sizes, mm)
    after = Panel(scene.objects[spec["output"]], bpy.context.evaluated_depsgraph_get(), mm)
    check(len(after.p) == len(before.p) and np.abs(after.p - before.p).max() < 1e-3, "The audited cut changed")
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
