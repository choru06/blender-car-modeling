"""Geometric mock-up checks. Never infer comfort, visibility regulations or restraint safety."""

from pathlib import Path
import argparse, sys, math

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
from mathutils import Vector
import numpy as np

from panel_audit import Panel, unit
from quality import array, check, flag, read, write, result


def reach(origin, target, pole, lengths):
    a, b = lengths
    check(min(a, b) > 0, "Lengths must be positive")
    axis = target - origin
    requested = np.linalg.norm(axis)
    if requested < 1.0e-5:
        raise ValueError("Contact cannot coincide with limb root")
    direction = axis / requested
    elbow = pole - origin
    perp = unit(elbow - direction * (elbow @ direction))
    d = np.clip(requested, max(0.0001, abs(a - b)), a + b)
    offset = (a * a - b * b + d * d) / (2 * d)
    h = math.sqrt(max(0, a * a - offset * offset))
    return (
        origin + offset * direction + h * perp,
        origin + d * direction,
        float(requested - d),
    )


def assess(spec, make_guides=False):
    scene = bpy.context.scene
    dg = bpy.context.evaluated_depsgraph_get()
    mm = scene.unit_settings.scale_length * 1000
    issues = []
    results = {}
    cache = {}

    def part(k):
        if k not in cache:
            cache[k] = Panel(scene.objects[k], dg, mm)
        return cache[k]

    out = None
    if make_guides:
        out = bpy.data.collections.new("Occupant study | geometry only")
        scene.collection.children.link(out)
        out.hide_render = True

    def mark(name, p, size=12):
        if not out:
            return
        obj = bpy.data.objects.new(name, None)
        obj.empty_display_type = "SPHERE"
        obj.empty_display_size = size / mm
        obj.show_in_front = True
        obj.hide_render = True
        obj.location = Vector(p) / mm
        out.objects.link(obj)

    def line(name, pts):
        if not out:
            return
        data = bpy.data.curves.new(name, "CURVE")
        data.dimensions = "3D"
        data.bevel_depth = 5 / mm
        sp = data.splines.new("POLY")
        sp.points.add(len(pts) - 1)
        for q, p in zip(sp.points, pts):
            q.co = (*list(np.asarray(p) / mm), 1)
        ob = bpy.data.objects.new(name, data)
        out.objects.link(ob)
        ob.show_in_front = True
        ob.hide_render = True

    ids = set()
    for actor in spec["occupants"]:
        ident = actor["id"]
        check(ident not in ids, "Repeated occupant")
        ids.add(ident)
        if actor.get("basis") not in ("measured", "approved_fixture"):
            flag(
                issues,
                "OCCUPANT_ESTIMATE",
                ident,
                "Treat body and seat dimensions as a scenario, not measured data.",
                "REVIEW",
            )
        if not actor.get("state"):
            flag(
                issues,
                "SEAT_STATE_UNKNOWN",
                ident,
                "Record seat rail position, recline and column settings.",
                "REVIEW",
            )
        p = {}
        for label, value in actor["points"].items():
            if isinstance(value, str):
                obj = scene.objects[value]
                p[label] = np.array(obj.evaluated_get(dg).matrix_world.translation) * mm
            else:
                p[label] = array(value, (3,), label)
        info = dict(
            state=actor.get("state"),
            basis=actor.get("basis"),
            reach=[],
            clearance=[],
            sight=[],
            offsets=[],
        )
        for limb in actor.get("limbs", []):
            k = limb["id"]
            where = ident + "/" + k
            start, target, pole = [p[limb[x]] for x in ("root", "target", "pole")]
            joint, end, miss = reach(start, target, pole, array(limb["length_mm"], (2,), k))
            check(k not in p, "Joint ID conflicts with a point")
            p[k] = joint
            info["reach"].append(dict(id=k, error_mm=miss, joint_mm=joint, end_mm=end))
            mark(where + " root", start)
            mark(where, joint)
            mark(where + " target", target)
            line(where + " links", [start, joint, end])
            if abs(miss) > limb.get("tolerance_mm", 1.0):
                flag(
                    issues,
                    "REACH_DISTANCE",
                    where,
                    "Verify joint lengths, contact offset and adjustment state.",
                    mm=miss,
                    xyz_m=target / 1000,
                )
        for item in actor.get("clearance", []):
            center = p[item["point"]]
            r = float(item["radius_mm"])
            check(r > 0, "Positive proxy radius required")
            label = ident + "/" + item["point"]
            mark(label + " envelope", center, r)
            best = None
            for name in item["against"]:
                target = part(name)
                pos, normal, _, dist = target.tree.find_nearest(Vector(center))
                if best is None or dist < best[0]:
                    best = (dist, name, np.array(pos))
            check(best is not None, "No clearance object")
            margin = best[0] - r
            info["clearance"].append(
                dict(
                    point=item["point"],
                    nearest=best[1],
                    margin_mm=margin,
                    nearest_mm=best[2],
                )
            )
            line(label + " clearance", [center, best[2]])
            if margin < item.get("minimum_mm", 0):
                flag(
                    issues,
                    "PROXY_CLEARANCE",
                    label,
                    "Inspect the sphere and nearest face at this seat setting.",
                    mm=margin,
                    obstacle=best[1],
                    xyz_m=best[2] / 1000,
                )
        for item in actor.get("offsets", []):
            a, b = p[item["a"]], p[item["b"]]
            d = float((b - a) @ unit(array(item.get("axis", [0, 0, 1]), (3,), "axis")))
            info["offsets"].append(dict(id=item["id"], distance_mm=d))
            lo, hi = item["range_mm"]
            check(lo <= hi, "Reversed offset interval")
            if not lo <= d <= hi:
                flag(
                    issues,
                    "OCCUPANT_OFFSET",
                    ident + "/" + item["id"],
                    "Review the selected component height.",
                    mm=d,
                    xyz_m=b / 1000,
                )
        for item in actor.get("sight", []):
            eye = p[item["eye"]]
            target = p[item["target"]]
            delta = target - eye
            dist = np.linalg.norm(delta)
            check(
                dist > 1 and item["obstacles"],
                "Need sight distance and explicit opaque objects",
            )
            ray = delta / dist
            hits = []
            for name in item["obstacles"]:
                hit, _, _, d = part(name).tree.ray_cast(Vector(eye), Vector(ray), float(dist - 0.25))
                if hit is not None:
                    hits.append((d, name, np.array(hit)))
            info["sight"].append(
                dict(
                    target=item["target"],
                    occluded=bool(hits),
                    first=min(hits, key=lambda x: x[0])[1] if hits else None,
                )
            )
            mark(ident + " eye", eye, 7)
            line(ident + " sight " + item["target"], [eye, target])
            if hits:
                d, name, hit = min(hits, key=lambda x: x[0])
                flag(
                    issues,
                    "SIGHT_OBSTRUCTED",
                    ident + "/" + item["target"],
                    "Review the selected eye ray and named opaque object.",
                    object=name,
                    distance_mm=d,
                    xyz_m=hit / 1000,
                )
        check(
            any(info[k] for k in ("reach", "clearance", "sight", "offsets")),
            "No occupant checks",
        )
        results[ident] = info
    check(results, "No occupants")
    if make_guides:
        for area in bpy.context.screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.overlay.show_overlays = True
                area.spaces.active.overlay.show_extras = True
    return dict(
        status=result(issues),
        issues=issues,
        occupants=results,
        scope="Two-link reach, sphere proximity, supplied offsets and sight segments only. No safety certification.",
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("spec", type=Path)
    a.add_argument("report", type=Path)
    a.add_argument("--preview", type=Path)
    opt = a.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    check(
        bpy.app.background
        and bpy.data.filepath
        and opt.report.suffix == ".json"
        and not opt.report.exists(),
        "New report and saved background scene required",
    )
    if opt.preview:
        check(
            opt.preview.suffix == ".blend" and not opt.preview.exists(),
            "Fresh preview required",
        )
    info = assess(read(opt.spec), bool(opt.preview))
    write(opt.report, info)
    if opt.preview:
        bpy.ops.wm.save_as_mainfile(filepath=str(opt.preview.resolve()), copy=True)
    print("Cabin", info["status"], len(info["issues"]), "findings")
