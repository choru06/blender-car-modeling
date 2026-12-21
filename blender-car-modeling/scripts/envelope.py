"""World-aligned extents of evaluated geometry, selected separately for each axis."""

import bpy, numpy as np, json, sys, fnmatch
from pathlib import Path


def audit(cfg):
    scene = bpy.context.scene
    dg = bpy.context.evaluated_depsgraph_get()
    fac = 1000 * scene.unit_settings.scale_length
    boxes = {}

    def match(name, patterns):
        return any(fnmatch.fnmatchcase(name, p) for p in patterns)

    for ob in scene.objects:
        if (
            ob.type not in ("CURVE", "MESH", "SURFACE", "FONT")
            or not match(ob.name, cfg["include"])
            or match(ob.name, cfg.get("ignore", []))
        ):
            continue
        ev = ob.evaluated_get(dg)
        m = ev.to_mesh()
        try:
            if not m or not m.vertices:
                continue
            co = np.empty(3 * len(m.vertices), np.float32)
            m.vertices.foreach_get("co", co)
            M = np.array(ev.matrix_world)
            pts = (co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]) * fac
            boxes[ob.name] = (pts.min(0), pts.max(0))
        finally:
            ev.to_mesh_clear()

    def measure(names, k):
        if not names:
            raise ValueError("Empty object set")
        low = min(names, key=lambda name: boxes[name][0][k])
        high = max(names, key=lambda name: boxes[name][1][k])
        lo = float(boxes[low][0][k])
        hi = float(boxes[high][1][k])
        return dict(min_mm=lo, max_mm=hi, span_mm=hi - lo, extremes=[low, high])

    result = {}
    for k, label in enumerate(("length", "width", "height")):
        rule = cfg[label]
        names = [n for n in boxes if not match(n, rule.get("exclude", []))]
        box = measure(names, k)
        actual = box["max_mm"] - rule["ground_mm"] if "ground_mm" in rule else box["span_mm"]
        result[label] = dict(
            all_parts=measure(list(boxes), k),
            selected=box,
            included=names,
            excluded=sorted(set(boxes) - set(names)),
            rule=rule,
            actual_mm=actual,
            error_mm=actual - rule["target_mm"] if rule.get("target_mm") else None,
        )
        print(label, round(actual, 2), box["extremes"], result[label]["excluded"])
    return result


if __name__ == "__main__":
    src, out = map(Path, sys.argv[sys.argv.index("--") + 1 :])
    if out.exists() or out.suffix != ".json":
        raise ValueError("New JSON required")
    out.write_text(json.dumps(audit(json.loads(src.read_text(encoding="utf-8-sig"))), indent=2))
