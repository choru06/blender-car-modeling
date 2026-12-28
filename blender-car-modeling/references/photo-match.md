# Transfer a physical corner before modeling

Use nearby calibrated guide photos of the same visible trim junction, lamp tip or printed corner. Pick a small region approximately parallel to a coordinate plane. Give the possible depth along its normal in axle mm. A front lamp uses an X range, a door a Y range and a roof a Z range.

~~~python
from mesh_study import Study
from photo_match import match

s = Study("given.json")
rows = match(s, ["G5", "G9"], [[1740, 1755]], x=(-2460, -2100))
for xyz, info in rows:
    if xyz is None:
        print(info["warning"])
        continue
    print(info["pixels"], xyz.round(), round(info["sigma_mm"], 1))
~~~

- Supply two or more distinct working views. Click in the first. Use native pixels or set `width` to the full displayed width as in `s.mark`. Batch nearby seeds to decode each photo once. No files or geometry are created.
- Set exactly one increasing `x`, `y` or `z` interval. It clips each ray and orients a 25 px patch. The search must span 2–1024 target pixels. The nearest distinct corner within `snap_px=6` native pixels refines the seed. Set zero to preserve an accurate click.
- Inspect `pixels` in every native photo. `score` is the lowest normalized correlation in either direction. `roundtrip_px` is the largest return error. Ambiguity, poor texture, grazing views, weak depth or disagreement in any requested view can leave a row unresolved.
- [Guides](photo-guides.md) fits the accepted observations with `noise_px=1.5` in native pixels. This also sets the search half-width to twice that noise. `sigma_mm` assumes fixed cameras and correct identity. A similar reflection or repeated part can still fit.

In the example the inner tip of the upper running light transferred near [2556, 1996] in G9. The estimate was about [−2191, 620, 654] mm with 5 mm local uncertainty. Verify the physical tip in both crops before using it. For a steeply tilted patch, changed lighting or repeated grille cells, click known mates with `s.guides().anchors`. Leave hidden points unresolved.
