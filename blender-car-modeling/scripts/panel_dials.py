"""Blender-native, bounded interpolation of matched panel variations. No handlers."""

import json
import numpy as np

from quality import check


def install(recipe, variants):
    import bpy
    from panel_plan import ranges

    controls = recipe["controls"]
    ranges(controls)
    check(controls.keys() == variants.keys(), "Each control must drive its own panels")
    block = bpy.data.texts.new("Panel construction.json")
    block.write(json.dumps(recipe, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    if not controls:
        return
    master = bpy.data.objects.new("Panel dimensions", None)
    bpy.context.scene.collection.objects.link(master)
    master.empty_display_size = 0.065
    master.show_in_front = False
    master["recipe"] = block.name
    for label, (low, nominal, high) in controls.items():
        master[label] = float(nominal)
        master.id_properties_ui(label).update(
            min=float(low),
            max=float(high),
            default=float(nominal),
            description="Millimetres. Rebuild for final clearance.",
        )
        for part, deltas in variants[label].items():
            ob = bpy.context.scene.objects[part]
            if ob.data.shape_keys is None:
                ob.shape_key_add(name="Basis", from_mix=False)
            xyz = np.empty(3 * len(ob.data.vertices), dtype=np.float32)
            ob.data.vertices.foreach_get("co", xyz)
            xyz = xyz.reshape(-1, 3)
            check(deltas.shape == (2, *xyz.shape) and np.isfinite(deltas).all(), "Invalid panel deltas")
            for suffix, delta, end in zip(("min", "max"), deltas, (low, high)):
                key = ob.shape_key_add(name=label + " " + suffix, from_mix=False)
                key.data.foreach_set("co", (xyz + delta * 0.001).astype("f").ravel())
                driver = key.driver_add("value").driver
                var = driver.variables.new()
                var.name = "v"
                var.type = "SINGLE_PROP"
                var.targets[0].id = master
                var.targets[0].data_path = f'["{label}"]'
                driver.expression = f"min(1,max(0,(v-{float(nominal)})/({float(end - nominal)})))"
    bpy.context.view_layer.update()
    return master
