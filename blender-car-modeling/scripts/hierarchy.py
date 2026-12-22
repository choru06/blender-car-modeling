"""Deterministic Blender organization for explicitly owned or generated objects."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import re
import bpy
import numpy as np
from quality import check, flag, read, write, result

GROUPS = {
    "controls": "00 Controls",
    "master": "01 Master",
    "guides": "02 Guides",
    "panels": "03 Panels",
    "parts": "06 Fitted parts",
    "wheels": "04 Wheel proxies",
    "interior": "05 Cabin",
    "cutters": "80 Cut tools",
    "cameras": "90 Cameras",
    "review": "91 Review",
    "qa": "99 QA cages",
}
HIDDEN = {"cutters", "cameras", "qa", "review"}


def named_collection(parent, label):
    col = parent.children.get(label)
    if col:
        return col
    check(
        label not in bpy.data.collections,
        "Collection name already used outside this rig: " + label,
    )
    col = bpy.data.collections.new(label)
    parent.children.link(col)
    return col


class Vehicle:
    def __init__(self, name="Vehicle"):
        check(
            isinstance(name, str) and name.strip() and len(name.encode()) <= 25,
            "Vehicle name must fit in 25 bytes",
        )
        self.name = name
        self.scene = bpy.context.scene
        self.col = self.scene.collection.children.get(name)
        if self.col:
            check(
                self.col.get("vehicle_layout") == 2,
                "Choose another vehicle name. This collection is not tool-owned.",
            )
            self.root = self.col.objects.get(name)
            check(
                self.root and self.root.type == "EMPTY",
                "Vehicle registration is incomplete",
            )
        else:
            check(name not in bpy.data.objects, "Vehicle root name already exists")
            self.col = named_collection(self.scene.collection, name)
            self.col["vehicle_layout"] = 2
            self.root = bpy.data.objects.new(name, None)
            self.root.empty_display_type = "PLAIN_AXES"
            self.root.empty_display_size = 0.25 / self.scene.unit_settings.scale_length
            self.root.hide_render = True
            self.col.objects.link(self.root)

    def bucket(self, role):
        check(role in GROUPS, "Unknown role " + role)
        return named_collection(self.col, self.name + " | " + GROUPS[role])

    def assign(self, objects, role, parent=None, hide=None):
        target = self.bucket(role)
        parent = parent or self.root
        objects = list(objects)
        if not objects:
            return
        bpy.context.view_layer.update()
        transforms = {ob: ob.matrix_world.copy() for ob in objects}
        for ob in objects:
            check(ob != parent, "Cannot parent an object to itself")
            check(
                not ob.library
                and not ob.override_library
                and not ob.constraints
                and not ob.parent_type == "BONE",
                "Requires a local, unconstrained object: " + ob.name,
            )
            check(
                ob.parent in (None, parent)
                or ob.parent in objects
                or ob.parent in self.root.children_recursive,
                "Preserve external hierarchy first: " + ob.name,
            )
            check(
                not ob.animation_data or not ob.animation_data.action,
                "Animated source needs a manual parent plan",
            )
            check(
                len(ob.users_collection) <= 1,
                "Multiple external links, isolate the object before grouping.",
            )
            for old in list(ob.users_collection):
                if old != target:
                    old.objects.unlink(ob)
            if target.objects.get(ob.name) is None:
                target.objects.link(ob)
            if ob.parent is None:
                ob.parent = parent
                ob.matrix_parent_inverse = parent.matrix_world.inverted()
                ob.matrix_world = transforms[ob]
            if ob.data and ob.data.users == 1 and not ob.data.library and ob.data.name != ob.name:
                ob.data.name = ob.name
            for modifier in ob.modifiers:
                modifier.show_expanded = False
        bpy.context.view_layer.update()
        for ob in objects:
            check(
                np.max(np.abs(np.array(ob.matrix_world) - np.array(transforms[ob]))) < 1.0e-5,
                "World transform changed while grouping " + ob.name,
            )
            if hide is True or (hide is None and role in HIDDEN):
                ob.hide_render = True
                if ob.name in bpy.context.view_layer.objects:
                    ob.hide_set(True)
            elif hide is False:
                if ob.name in bpy.context.view_layer.objects:
                    ob.hide_set(False)

    def audit(self):
        problems = []
        names = {}
        descendants = set(self.root.children_recursive)
        for collection in self.col.children:
            for ob in collection.all_objects:
                names.setdefault(ob.name, set()).add(collection.name)
                if ob not in descendants:
                    flag(
                        problems,
                        "WRONG_PARENT",
                        ob.name,
                        "Preserve the world transform under the vehicle root.",
                    )
                if re.search(r"\.\d{3}$", ob.name) or re.fullmatch(
                    r"(Cube|Plane|Mesh|BezierCurve|Empty|Object|Cylinder)", ob.name
                ):
                    flag(
                        problems,
                        "GENERIC_NAME",
                        ob.name,
                        "Use a stable part name and side or function.",
                        "REVIEW",
                    )
                if (
                    not np.isfinite(np.array(ob.matrix_world)).all()
                    or abs(ob.matrix_world.determinant()) < 1.0e-12
                ):
                    flag(
                        problems,
                        "INVALID_TRANSFORM",
                        ob.name,
                        "Check object scale and parent matrix.",
                    )
                if (
                    collection.name.endswith("Cut tools") or collection.name.endswith("QA cages")
                ) and not (ob.hide_render or collection.hide_render):
                    flag(
                        problems,
                        "HELPER_RENDER",
                        ob.name,
                        "Exclude QA tools and temporary cutters from delivery.",
                    )
        for name, cols in names.items():
            if len(cols) > 1:
                flag(
                    problems,
                    "MULTIPLE_GROUPS",
                    name,
                    "Review cross-linked objects.",
                    "REVIEW",
                )
        return dict(
            status=result(problems),
            issues=problems,
            root=self.name,
            object_count=len(names),
            collections={c.name: len(c.all_objects) for c in self.col.children},
        )


def organize(spec, trial=None):
    scene = bpy.context.scene
    rig = Vehicle(spec["root"])
    used = set()
    for key, names in spec["roles"].items():
        check(
            len(names) == len(set(names)) and not set(names) & used,
            "Roles must be disjoint",
        )
        used.update(names)
        objects = [
            scene.objects[n] if n in scene.objects else scene.objects[spec.get("rename", {}).get(n, n)]
            for n in names
        ]
        for ob in objects:
            check(
                len(ob.users_collection) <= 1,
                "Do not change external collection links: " + ob.name,
            )
            if ob.name in spec.get("rename", {}) and spec["rename"][ob.name] != ob.name:
                target = spec["rename"][ob.name]
                check(
                    target not in bpy.data.objects and len(target.encode("utf-8")) <= 60,
                    "Name collision: " + target,
                )
                ob.name = target
        rig.assign(objects, key)
    check(used, "No objects explicitly selected")
    r = rig.audit()
    if trial and not r["issues"]:
        check(trial.suffix == ".blend" and not trial.exists(), "Fresh file required")
        bpy.ops.wm.save_as_mainfile(filepath=str(trial.resolve()), copy=True)
        r["trial"] = trial.name
    return r


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("spec", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--trial", type=Path)
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    check(
        bpy.app.background and bpy.data.filepath and a.report.suffix == ".json" and not a.report.exists(),
        "New report required",
    )
    r = organize(read(a.spec), a.trial)
    write(a.report, r)
    print("Hierarchy", r["status"])
