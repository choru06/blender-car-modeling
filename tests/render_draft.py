"""Check true layer visibility in a disposable reopened scene, including actual pixels."""

import sys
from pathlib import Path
import bpy
import numpy as np
import json

root = Path(sys.argv[sys.argv.index("--") + 1]).resolve(strict=True)
scene = bpy.context.scene
assert not any(o.type == "MESH" for o in scene.objects)
assert len(scene.view_layers) == 3
assert [v.use for v in scene.view_layers] == [True, False, False]
outputs = {}
scene.render.resolution_x = 700
scene.render.resolution_y = 400
scene.render.resolution_percentage = 100
scene.render.film_transparent = True
# Which layer shows what does not depend on the renderer. Workbench needs a graphics card, and Blender crashes on a machine without one
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 4
scene.cycles.use_denoising = False
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
for i, layer in enumerate(scene.view_layers):
    names = {o.name for o in layer.objects if o.type == "CURVE"}
    assert len(names) == (6 if i == 2 else 3)
    if i < 2:
        assert all(n.endswith((".opposite", ".direct")[i]) for n in names)
    if i:
        for other in scene.view_layers:
            other.use = layer == other
        bpy.context.window.view_layer = layer
    path = root / f"layer-{i}.png"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(str(path))
    pixels = np.empty(len(image.pixels), dtype=np.float32)
    image.pixels.foreach_get(pixels)
    outputs[layer.name] = int((pixels[3::4] > 0.05).sum())
    bpy.data.images.remove(image)
print("Layers", json.dumps(outputs))
a, b, whole = outputs.values()
assert min(a, b) > 40 and whole > max(a, b) * 1.35
