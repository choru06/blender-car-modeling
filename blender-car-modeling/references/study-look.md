# Check materials in a guide camera

Use a [Study](mesh-study.md) with a calibrated perspective or orthographic guide. Keep the pose and palette fixed while you change a panel.

~~~python
palette = {
    "paint": dict(rgb=[.48, .013, .023], metallic=.51, roughness=.24),
    "glass": [.019, .043, .066],
}
studio = s.look("P1", palette=palette)
pair = s.look("P1", "door-01.png", width=1200, palette=palette, edges=True)
~~~

`s.look(view, path=None, *, palette=None, width=960, edges=False)` returns a uint8 BGR image. Omit the path for in-memory work or choose a fresh PNG or JPEG. Material names and linear RGB, metallic, roughness and emission overrides follow [save_blend](mesh-study.md#save-once-after-review).

With `edges=True`, the guide needs a photo. The right half shows the same crop with a green silhouette and cyan boundaries between visible parts. Each half is `width` pixels wide. Both use one visibility pass. Mirror partners count as one part. Hidden edges and quad diagonals stay out of the photo.

Follow the reflected strips across the shoulder and glass. A break can come from curvature, a flat patch or a material change. Try the same finish on both parts, then inspect the [review sheet](image-review.md) for geometry issues.

This CPU preview shades the submitted quads with softboxes, a sky gradient and approximate floor contact. Smooth patches share normals across exact mirror centres. Glass is opaque. Highlights roll off before sRGB conversion. There is no Blender launch, subdivision, ray tracing or colour match to the photograph. Check views remain unavailable.
