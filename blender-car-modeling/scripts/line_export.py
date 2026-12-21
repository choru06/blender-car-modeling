"""Read a lines-only checkpoint inside Blender. No surface is created or modified."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import bpy
from curve_math import bezier_samples
from qa_native import coords, verify, label, matrices
from quality import read, write, flag, result, check, file_id


def snapshot(controls=None):
    scene = bpy.context.scene
    if bpy.app.background and scene.view_layers.get("03 All guides") and scene.objects.get("Line draft"):
        # Activate the complete evaluation layer in this private read-only process.
        # The saved near-side presentation must not hide any guide from the audit.
        bpy.context.window.view_layer = scene.view_layers["03 All guides"]
        bpy.context.view_layer.update()
    factor = scene.unit_settings.scale_length * 1000
    issues = []
    rails = {}
    tags = {}
    P = {}
    native = None
    allowed = set()
    if controls:
        try:
            data = read(controls)
            native = verify(data)
            issues.extend(native["issues"])
            P = matrices(data)
            for r in data["rails"]:
                for sign in [1, -1] if r.get("mirror") else [1]:
                    k = label(r, sign)
                    allowed.add("QA " + k)
        except Exception as exc:
            flag(
                issues,
                "LINE_NATIVE",
                str(controls),
                "Restore the original control set, camera, QA cage and spatial rails.",
                reason=str(exc),
            )
    else:
        flag(
            issues,
            "NO_LINE_CONTROLS",
            "scene",
            "Provide registered measurements and native SubD control cages.",
            "REVIEW",
        )
    for ob in scene.objects:
        if ob.type == "MESH":
            is_ribbon = (
                ob.name in allowed and ob.data.attributes.get("rail_side") is not None and ob.hide_render
            )
            if len(ob.data.polygons) and not is_ribbon:
                flag(
                    issues,
                    "SURFACE_BEFORE_LINES",
                    ob.name,
                    "Archive the surface separately. Use a guide-only checkpoint, including its hidden objects.",
                )
            elif not is_ribbon:
                flag(
                    issues,
                    "UNVERIFIED_EDGES",
                    ob.name,
                    "Use spatial 3D curves and matching measurement controls.",
                    "REVIEW",
                )
        elif ob.type == "CURVE":
            try:
                check(ob.data.dimensions == "3D" and not ob.modifiers, "Verify a native 3D centerline")
                check(len(ob.data.splines) == 1, "Split the labeled guide into one spline per curve")
                spline = ob.data.splines[0]
                closed = bool(spline.use_cyclic_u)
                if spline.type == "BEZIER":
                    xyz, _ = coords(ob)
                    points = bezier_samples(*xyz, closed, 48)
                elif spline.type == "POLY":
                    points = np.array([tuple(ob.matrix_world @ p.co.xyz) for p in spline.points])
                    if closed:
                        points = np.vstack([points, points[0]])
                    flag(
                        issues,
                        "POLY_ONLY",
                        ob.name,
                        "Inspect this hypothesis and validate the editable SubD limit before approval.",
                        "REVIEW",
                    )
                else:
                    raise ValueError("Unresolved spline type")
                check(len(points) >= 2 and np.isfinite(points).all(), "Insufficient spatial samples")
                rails[ob.name] = dict(
                    points_mm=points * factor, cyclic=closed, role=ob.get("role", "unclassified")
                )
                tags[ob.name] = dict(
                    family=ob.get("family"),
                    instance=ob.get("instance"),
                    side=ob.get("side_intent"),
                    role=ob.get("feature_type"),
                    evidence=ob.get("evidence"),
                )
            except Exception as exc:
                flag(issues, "LINE_READ", ob.name, str(exc))
        elif ob.type in ("SURFACE", "META", "VOLUME", "CURVES", "FONT") or ob.instance_collection:
            flag(
                issues,
                "SURFACE_BEFORE_LINES",
                ob.name,
                "Separate the actual model and keep a guide-only checkpoint.",
            )
    if not rails:
        flag(issues, "NO_LINES", "scene", "Create editable 3D lines before approval.", "REVIEW")
    return dict(
        issues=issues,
        status=result(issues),
        curves=rails,
        tags=tags,
        projection={k: v for k, v in P.items() if not k.endswith("~")},
        native=native,
        blend_sha256=file_id(bpy.data.filepath),
    )


if __name__ == "__main__":
    args = [Path(s) for s in sys.argv[sys.argv.index("--") + 1 :]]
    check(bpy.app.background and bpy.data.filepath, "Open a saved line file in background mode")
    write(args[0], snapshot(args[1] if len(args) > 1 else None))
