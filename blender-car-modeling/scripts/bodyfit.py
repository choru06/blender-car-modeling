"""Bounded corrections of broad shape using the live Blender modifier stack."""

from pathlib import Path
import argparse, sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bpy
import numpy as np
import bodycheck
from mesh_tracking import positions, triangles
from place import face_health, group, annotate
from quality import check, read, write, flag, result, array, summary, projection, valid_name
from shell_geometry import contact


def fields(obj, cage, spec):
    modes = spec["fields"]
    check(1 <= len(modes) <= 28, "Use 1..28 broad shape directions per local study")
    fixed = group(obj, "FairingLock") | group(obj, "GuideLock") | set(spec.get("locked", []))
    check(all(type(i) is int and 0 <= i < len(cage) for i in fixed), "Invalid locked vertex index")
    if not spec.get("allow_features", False):
        for attr in ("crease_edge", "bevel_weight_edge", "sharp_edge"):
            data = obj.data.attributes.get(attr)
            if data is not None:
                for edge in obj.data.edges:
                    if data.data[edge.index].value:
                        fixed.update(edge.vertices)
        data = obj.data.attributes.get("crease_vert")
        if data is not None:
            fixed.update(i for i, d in enumerate(data.data) if d.value)
    matrix = []
    names = []
    for m in modes:
        names.append(valid_name(m["id"]))
        center = array(m["center_mm"], (3,), "field center").copy()
        radius = array(m["radius_mm"], (3,), "extent")
        check(np.min(radius) >= 10 and max(radius) < 20000, "Use physical radii in mm")
        direction = array(m["direction"], (3,), "displacement direction").copy()
        check(np.linalg.norm(direction) > 1.0e-9, "Direction must be nonzero")
        direction /= np.linalg.norm(direction)
        both = m.get("mirror", True)
        diff = cage - center
        if both:
            # Add two reflected smooth fields. In the lateral direction the two
            # contributions cancel on the vehicle center plane.
            copies = [(diff, direction), (cage - center * [1, -1, 1], direction * [1, -1, 1])]
            if abs(center[1]) < 0.01 and abs(direction[1]) > 0.001:
                raise ValueError("Place a width handle off the center plane")
        else:
            check(
                not any(mod.type == "MIRROR" and mod.show_viewport for mod in obj.modifiers),
                "A live Mirror cannot express independent side edits",
            )
            copies = [(diff, direction)]
        field = np.zeros_like(cage)
        for q, d in copies:
            t = np.clip(np.linalg.norm(q / radius, axis=1), 0, 1)
            field += (1 - t[:, None] ** 2) ** 3 * d
        if "group" in m:
            selected = group(obj, m["group"])
            check(selected, "Empty editable vertex group")
            mask = np.zeros(len(cage), bool)
            mask[list(selected)] = True
            field[~mask] = 0
        field[list(fixed)] = 0
        peak = np.linalg.norm(field, axis=1).max()
        check(peak > 1.0e-5, m["id"] + ": no unlocked vertices in range")
        matrix.append(field / peak)
    check(len(set(names)) == len(names), "Use distinct field IDs")
    return np.stack(matrix, axis=2), names, fixed


def observations(spec, where, issues):
    tags = []
    seen = {}
    probes = []
    cameras = bodycheck.registration(spec, where) if spec.get("contacts") else {}
    fit_views = set()
    test_views = set()
    for group_name in ("contacts", "probes"):
        for row in spec.get(group_name, []):
            role = row["role"]
            check(role in ("fit", "check"), "Mark each constraint as fit or check")
            tag = valid_name(row["id"])
            check(tag not in tags, "Repeated observation ID")
            tags.append(tag)
            P = None
            if group_name == "contacts":
                key = row["camera"]
                (fit_views if role == "fit" else test_views).add(key)
                P = projection(cameras[key])
                uv = array(row["pixel"], (2,), "calibrated contour contact")
                check(row.get("evidence") == "outer_skin", "Only use the visible body envelope")
                pos = (key, *uv.tolist())
                scale = row.get("limit_px", 4.0)
            else:
                check(
                    row.get("evidence") in ("measured", "registered", "fixture"),
                    "Identify the physical 3D probe source",
                )
                xyz = array(row["target_mm"], (3,), "3D probe")
                # Do not let a mirror of an existing datum count as an independent held feature.
                pos = ("3D", xyz[0], abs(xyz[1]), xyz[2])
                scale = row.get("limit_mm", 4.0)
            check(0 < scale < 1000, "Invalid probe uncertainty")
            for other, prev in seen.values():
                if (
                    pos[0] == other[0]
                    and np.linalg.norm(np.subtract(pos[1:], other[1:])) < 1.0
                    and prev != role
                ):
                    raise ValueError("A measurement or its mirror was reused as a check")
            seen[tag] = (pos, role)
            probes.append((row, P, scale))
    check(not fit_views & test_views, "Hold out the entire camera including both physical sides")
    fit = [v for v in probes if v[0]["role"] == "fit"]
    hold = [v for v in probes if v[0]["role"] == "check"]
    depth = [row["target_mm"] for row, P, _ in hold if P is None]
    unique = []
    for p in depth:
        loc = np.array([p[0], abs(p[1]), p[2]])
        if all(np.linalg.norm(loc - other) >= 1 for other in unique):
            unique.append(loc)
    if len(unique) < 3:
        flag(
            issues,
            "BODY_NO_DEPTH",
            "fit",
            "Silhouette agreement does not establish the intervening shape. Add at least three independent spatial section checks.",
            "REVIEW",
        )
    check(len(fit) >= len(spec["fields"]), "Fewer fitting observations than fields")
    if len(hold) < 3 or (fit_views and not test_views):
        flag(
            issues,
            "BODY_NO_HOLDOUT",
            "fit",
            "Reserve at least three independent features. Hold out a camera for photo fitting.",
            "REVIEW",
        )
    if not spec.get("source"):
        flag(issues, "BODY_SOURCE", "fit", "Record how the 3D reference probes were obtained.", "REVIEW")
    return fit, hold


def residual(panel, items):
    out = []
    for row, P, scale in items:
        if P is None:
            sample = bodycheck.probe(panel, row)
            if sample is None or sample["incidence"] < 0.2:
                return None
            value = sample["error_mm"]
        else:
            sample = contact(panel.p, panel.e, P, row)
            if not sample:
                return None
            value = sample["error_px"]
        out.append(value / scale)
    return np.asarray(out, float)


def solve(obj, spec, where, trial=None, hints=None):
    check(
        obj.type == "MESH"
        and obj.mode == "OBJECT"
        and obj.data.users == 1
        and not obj.data.shape_keys
        and not obj.library
        and not obj.data.library,
        "Choose a local single-user construction cage in Object Mode",
    )
    stack = [m for m in obj.modifiers if m.show_viewport]
    check(
        all(m.show_render == m.show_viewport for m in obj.modifiers), "Match viewport and render settings"
    )
    check(
        [m.type for m in stack] in (["MIRROR", "SUBSURF"], ["SUBSURF"])
        and stack[-1].subdivision_type == "CATMULL_CLARK"
        and stack[-1].levels == stack[-1].render_levels
        and stack[-1].levels >= 1,
        "Use a live Catmull-Clark master with an optional preceding Mirror. Match the actual render level.",
    )
    check(
        not obj.constraints and not obj.animation_data and not obj.data.animation_data,
        "Work on an uncoupled construction mesh",
    )
    mm = bpy.context.scene.unit_settings.scale_length * 1000.0
    M = np.array(obj.matrix_world)
    check(np.linalg.det(M[:3, :3]) > 0, "Resolve negative or singular world scale on a working copy")
    me = obj.data
    original = np.array([v.co[:] for v in me.vertices], dtype="f")
    initial = positions(me, M, mm)
    faces = triangles(me)
    directions, names, fixed = fields(obj, initial, spec)
    issues = []
    fit, hold = observations(spec, where, issues)
    bound = float(spec["max_move_mm"])
    check(0 < bound <= 80, "Choose a physical movement budget up to 80 mm")
    source = bodycheck.read_state(obj, mm)
    zero = np.zeros(len(names))
    before = residual(source, fit)
    check(
        before is not None,
        "A fitting ray missed the original body. Check its surface, direction and camera.",
    )

    def apply(delta):
        raw = initial + delta
        local = np.asarray((raw / mm - M[:3, 3]) @ np.linalg.inv(M[:3, :3]).T, dtype="f")
        # Serialize untouched coordinates exactly, including locked and out-of-range vertices.
        idle = (delta == 0).all(1)
        local[idle] = original[idle]
        me.vertices.foreach_set("co", local.reshape(-1))
        me.update()
        bpy.context.view_layer.update()
        return local

    def evaluate(values):
        apply(directions @ values)
        panel = bodycheck.read_state(obj, mm)
        check(
            panel.p.shape == source.p.shape and np.array_equal(panel.e, source.e),
            "The modifier stack changed connectivity. Reduce movement or fix the mirror first.",
        )
        return residual(panel, fit)

    def cost(x):
        return float(np.sum(np.sqrt(1 + x * x) - 1))

    history = []
    pos = zero.copy()
    current = before.copy()
    try:
        for step in range(6):
            J = []
            for i, vec in enumerate(np.eye(len(names))):
                y = evaluate(pos + vec * 0.5)
                check(y is not None, "A fitting ray crossed an occlusion under a small perturbation")
                J.append((y - current) * 2.0)
            J = np.stack(J, axis=1)
            s = np.linalg.svd(J, compute_uv=False)
            if s[-1] < max(1.0e-5, s[0] * 1.0e-4):
                flag(
                    issues,
                    "BODY_UNOBSERVABLE",
                    "fit",
                    "Split redundant handles and add observations with different normal directions.",
                    "REVIEW",
                    singular_values=s,
                )
                break
            weights = (1 + current * current) ** (-0.25)
            reg = max(0.0001, 0.05 / bound)
            update = np.linalg.lstsq(
                np.vstack([J * weights[:, None], np.eye(len(pos)) * reg]),
                np.r_[-current * weights, -pos * reg],
                rcond=None,
            )[0]
            size = float(np.max(np.linalg.norm(directions @ update, axis=1)))
            history.append(
                dict(iteration=step, cost=cost(current), unbounded_step_mm=size, condition=s[0] / s[-1])
            )
            if size < 0.01:
                break
            success = False
            for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625):
                candidate = pos + update * fraction
                amplitude = float(np.max(np.linalg.norm(directions @ candidate, axis=1)))
                if amplitude > bound:
                    candidate *= bound / amplitude
                y = evaluate(candidate)
                if y is not None and cost(y) < cost(current) - 1.0e-7:
                    pos, current = candidate, y
                    success = True
                    break
            if not success:
                break
        delta = directions @ pos
        apply(delta)
        proposed = positions(me, M, mm)
        changed = bodycheck.read_state(obj, mm)
        # Independent measurements are read here for the first time after the position is fixed.
        old_hold = residual(source, hold)
        new_hold = residual(changed, hold)
        actual = residual(changed, fit)
        check(actual is not None, "Lost a fitting ray during final evaluation")
        bounded = np.linalg.norm(proposed - initial, axis=1)
        if max(bounded) > bound + 0.002 or (max(bounded) > bound - 0.01 and abs(actual).max() > 1):
            flag(
                issues,
                "BODY_MOVE_LIMIT",
                obj.name,
                "The bounded change cannot satisfy the reference. Recheck stations and split the problem.",
            )
        if cost(actual) >= cost(before) - 1.0e-6:
            flag(
                issues,
                "NO_SHAPE_GAIN",
                obj.name,
                "Preserve the input. The fit did not improve.",
                "REVIEW",
            )
        if hold and (
            old_hold is None
            or new_hold is None
            or abs(new_hold).max() > 1
            or np.any(abs(new_hold) > abs(old_hold) + 0.3)
        ):
            flag(
                issues,
                "BODY_CHECK_REGRESSION",
                obj.name,
                "Independent probes failed or worsened. Revisit the reference frame and crown before any transfer.",
            )
        if max(abs(actual)) > 1:
            flag(
                issues,
                "BODY_FIT_MISS",
                obj.name,
                "One or more fitting probes remain outside the declared budget.",
            )
        # Preserve index correspondence even if a deformed quad changes triangulation.
        health = {}
        for state, a, b, f in (
            ("cage", initial, proposed, faces),
            ("evaluated", source.p, changed.p, source.faces),
        ):
            health[state] = face_health(a, b, f, dict(max_turn_deg=20), state, issues)
        audit = bodycheck.run(spec, where)
        issues.extend(audit["issues"])
        controls = [
            dict(
                vertex=int(i),
                from_mm=initial[i],
                to_mm=proposed[i],
                delta_mm=proposed[i] - initial[i],
                length_mm=bounded[i],
            )
            for i in np.argsort(-bounded)
            if bounded[i] > 0.001
        ]
        data = dict(
            status=result(issues),
            scope="Broad shape trial only. Review reflection flow before cutting.",
            ready_for_panel_trial=False,
            issues=issues,
            master=obj.name,
            coefficients_mm=dict(zip(names, pos)),
            controls=controls,
            locked_count=len(fixed),
            movement_mm=summary(bounded),
            history=history,
            health=health,
            fit_ids=[r["id"] for r, _, _ in fit],
            hold_ids=[r["id"] for r, _, _ in hold],
            normalized_fit_before=before,
            normalized_fit_after=actual,
            normalized_hold_before=old_hold,
            normalized_hold_after=new_hold,
            checks=audit,
        )
        if trial and data["status"] == "PASS":
            check(not trial.exists(), "A new trial filename is required")
            bpy.ops.wm.save_as_mainfile(filepath=str(trial.resolve()), copy=True, compress=True)
            data["trial"] = trial.name
    finally:
        me.vertices.foreach_set("co", original.reshape(-1))
        me.update()
        bpy.context.view_layer.update()
    if hints and controls:
        arrows = controls[:20]
        targets = [dict(id="v" + str(r["vertex"]), guard=False, goal_mm=r["to_mm"]) for r in arrows[:3]]
        annotate(dict(data, controls=arrows, targets=targets), hints, mm)
        data["hints"] = hints.name
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("config", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--trial", type=Path)
    cli.add_argument("--hints", type=Path)
    args = cli.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    from vehicle_approval import native_guard

    if not native_guard(args.config, args.output, "bodyfit"):
        sys.exit(0)
    cfg = read(args.config)
    write(
        args.output,
        solve(bpy.context.scene.objects[cfg["master"]], cfg, args.config.parent, args.trial, args.hints),
    )
