"""Puts the parts of parts_built.json on a live body: a mesh per part, mirrored by a modifier, real openings where a part is let in"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy

src, data, dst, *metal = sys.argv[sys.argv.index("--") + 1 :]
bpy.ops.wm.open_mainfile(filepath=src)
D = json.loads(Path(data).read_text(encoding="utf8"))
# colour, metal, roughness, clear (0..1), glow
KNOWN = {
    "gloss black": ((0.012, 0.012, 0.013), 0.0, 0.10, 0, 0), "plastic": ((0.028, 0.028, 0.03), 0.0, 0.55, 0, 0), "liner": ((0.008, 0.008, 0.008), 0.0, 0.85, 0, 0),
    "rubber": ((0.010, 0.010, 0.010), 0.0, 0.75, 0, 0), "interior": ((0.035, 0.035, 0.037), 0.0, 0.70, 0, 0),
    "tyre": ((0.016, 0.016, 0.017), 0.0, 0.62, 0, 0), "metal": ((0.55, 0.55, 0.56), 1.0, 0.30, 0, 0), "silver": ((0.42, 0.43, 0.45), 0.9, 0.34, 0, 0), "chrome": ((0.85, 0.85, 0.86), 1.0, 0.06, 0, 0),
    "clear": ((0.97, 0.98, 1.0), 0.0, 0.02, 0.96, 0), "tail glass": ((0.50, 0.42, 0.43), 0.0, 0.02, 0.94, 0), "tinted": ((0.30, 0.33, 0.34), 0.0, 0.01, 0.97, 0), "light": ((0.95, 0.97, 1.0), 0.0, 0.25, 0, 0.7), "lens": ((0.75, 0.80, 0.86), 0.6, 0.08, 0, 0.05),
    "red light": ((0.50, 0.006, 0.010), 0.0, 0.18, 0, 0.22), "reflector": ((0.42, 0.008, 0.010), 0.0, 0.16, 0, 0.05), "bowl": ((0.86, 0.87, 0.88), 1.0, 0.12, 0, 0), "led": ((1.0, 1.0, 1.0), 0.0, 0.3, 0, 6.0), "fabric": ((0.035, 0.036, 0.040), 0.0, 0.88, 0, 0), "leather": ((0.022, 0.022, 0.024), 0.0, 0.48, 0, 0), "screen": ((0.006, 0.007, 0.009), 0.0, 0.08, 0, 0), "red": ((0.55, 0.012, 0.012), 0.0, 0.25, 0, 0), "white": ((0.8, 0.8, 0.8), 0.0, 0.4, 0, 0), "mesh": ((0.010, 0.010, 0.011), 0.0, 0.45, 0, 0), "cutter": ((1, 0, 1), 0, 1, 0, 0),
}  # fmt: skip


def look(mat, v):
    colour, metal, rough, clear, glow = v
    mat.use_nodes = True
    b = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs
    b["Base Color"].default_value = (*colour, 1)
    b["Metallic"].default_value, b["Roughness"].default_value = metal, rough
    b["Transmission Weight"].default_value = clear
    if clear:
        b["IOR"].default_value = 1.05  # a thin pane, it must not bend what lies behind it
        b["Coat Weight"].default_value, b["Coat Roughness"].default_value = 0.35, 0.01
    b["Emission Color"].default_value = (*colour, 1)
    b["Emission Strength"].default_value = glow
    mat.diffuse_color, mat.metallic, mat.roughness = (*colour, 1), metal, rough


def material(n):
    mat = bpy.data.materials.get(n)
    if mat is None:
        check = n in KNOWN or n in D["materials"]
        if not check:
            raise SystemExit(f"Unknown material {n}. Describe it in materials: colour, metal, rough, clear, glow")
        mat = bpy.data.materials.new(n)
        if n in KNOWN:
            look(mat, KNOWN[n])
    return mat


body = bpy.data.objects["Body"]
if metal:  # the same body with all its small squares wherever something is let in
    from live_build import metal_of

    old = body.data
    body.data = metal_of(metal[0])
    bpy.data.meshes.remove(old)
    body.data.name = "Body"
for n, v in D["materials"].items():
    mat = bpy.data.materials.get(n) or bpy.data.materials.new(n)
    if isinstance(v, str):
        look(mat, KNOWN[v])
    else:
        look(mat, (v["colour"], v.get("metal", 0), v.get("rough", 0.3), v.get("clear", 0), v.get("glow", 0)))
        if "coat" in v:
            next(x for x in mat.node_tree.nodes if x.type == "BSDF_PRINCIPLED").inputs["Coat Weight"].default_value = v["coat"]
slots = [m.name for m in body.data.materials]
for n, v in D["cover"].items():  # panes of the body that become clear covers
    if n in slots:
        new = bpy.data.materials.new(n + " cover")
        if v in KNOWN:
            look(new, KNOWN[v])
        else:
            v = D["materials"][v]
            look(new, (v["colour"], v.get("metal", 0), v.get("rough", 0.3), v.get("clear", 0), v.get("glow", 0)))
        body.data.materials[slots.index(n)] = new
if D["drop"]:
    import bmesh

    b = bmesh.new()
    b.from_mesh(body.data)
    gone = {slots.index(n) for n in D["drop"] if n in slots}
    bmesh.ops.delete(b, geom=[f for f in b.faces if f.material_index in gone], context="FACES")
    b.to_mesh(body.data)
    b.free()

top = bpy.data.collections.new("Parts")
bpy.context.scene.collection.children.link(top)
folders, cutters = {}, []
for p in D["parts"]:
    me = bpy.data.meshes.new(p["name"])
    me.from_pydata([[x / 1000 for x in v] for v in p["points"]], [], p["faces"])
    me.validate()
    me.update()
    ob = bpy.data.objects.new(p["name"], me)
    # A single collection can contain both moving and fixed layers.
    owner = p.get("owner")
    if isinstance(owner, str) and owner.strip():
        ob["owner"] = owner
    if p["material"] == "cutter":
        cutters.append(ob)
        ob.display_type, ob.hide_render = "WIRE", True
    where = folders.get(p["part"])
    if where is None:
        where = folders[p["part"]] = bpy.data.collections.new(p["part"])
        top.children.link(where)
    where.objects.link(ob)
    me.materials.append(material(p["material"]))
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    if p["sharp"] < 180 and not p["smooth"]:
        me.set_sharp_from_angle(angle=p["sharp"] * 3.14159265 / 180)
    if p["mirror"]:
        m = ob.modifiers.new("Other side", "MIRROR")
        m.use_axis = (False, True, False)
        m.use_mirror_merge = False
    if p["bevel"]:
        m = ob.modifiers.new("Edges", "BEVEL")
        m.width, m.segments, m.limit_method, m.angle_limit, m.harden_normals = p["bevel"] / 1000, 2, "ANGLE", 0.6, False
    if p["smooth"]:
        m = ob.modifiers.new("Round", "SUBSURF")
        m.levels = m.render_levels = p["smooth"]


def openings(obs):
    """Deletes the skin where a cutter lies in front of or behind it"""
    g = bpy.data.node_groups.new("Openings", "GeometryNodeTree")
    g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    new = g.nodes.new
    a, z, joint, cut, pos, up = new("NodeGroupInput"), new("NodeGroupOutput"), new("GeometryNodeJoinGeometry"), new("GeometryNodeDeleteGeometry"), new("GeometryNodeInputPosition"), new("GeometryNodeInputNormal")
    for o in obs:
        i = new("GeometryNodeObjectInfo")
        i.inputs["Object"].default_value = o
        i.transform_space = "RELATIVE"
        g.links.new(i.outputs["Geometry"], joint.inputs[0])
    back = new("ShaderNodeVectorMath")
    back.operation = "MULTIPLY_ADD"
    back.inputs[1].default_value = (-0.03, -0.03, -0.03)
    g.links.new(up.outputs[0], back.inputs[0]), g.links.new(pos.outputs[0], back.inputs[2])
    ray = new("GeometryNodeRaycast")
    ray.inputs["Ray Length"].default_value = 0.06
    g.links.new(joint.outputs[0], ray.inputs["Target Geometry"]), g.links.new(back.outputs[0], ray.inputs["Source Position"]), g.links.new(up.outputs[0], ray.inputs["Ray Direction"])
    cut.domain = "FACE"
    g.links.new(a.outputs[0], cut.inputs["Geometry"]), g.links.new(ray.outputs["Is Hit"], cut.inputs["Selection"]), g.links.new(cut.outputs[0], z.inputs[0])
    return g


if cutters:
    m = body.modifiers.new("Openings", "NODES")
    m.node_group = openings(cutters)
bpy.ops.wm.save_as_mainfile(filepath=dst, compress=True)
