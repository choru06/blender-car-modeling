# Compare a body section on a common ruler

Use this before a mesh exists. Start with two [registered](aim.md) working shots of the same side. A raked A-pillar, curved roof and door skin sit at different depths. Draw each on a plausible local plane first.

~~~python
from photo_plane import plane

r = plane("given.json", ["P5", "P32"], "glass.jpg",
          x=[-740, 1350], y=-640, z=[600, 1400], feature="window canopy")
print(r["views"]["P5"]["trace_mm"])
~~~

The two crops share an axle-centred X/Z ruler. Negative Y is the left side. On the coupe study, two marks near the trailing end landed at X=947 and 964 mm with this assumption. Changing Y to −730 spread them to 756 and 1109 mm. The marks sample different positions on the curve. Compare the shape over the common interval. Check the rear corner separately with [Guides](photo-guides.md). The lower belt and the outer shoulder need their own planes.

1. Set one of `x, y, z` to a fixed value in mm. Give increasing ranges for the other two. Fix Y for a side elevation, X for an end, Z for a plan. Horizontal/vertical are X/Z, Y/Z or X/Y respectively. Positive values increase right and up, even in a reverse-angle view.
2. Use one to four guide names and a **new** JPG or PNG path. Input is a [shape reference](shape.md#freeze-the-drawing). A rigid pinhole camera or a registered orthographic elevation is required. Pick a local crop seen by every camera. The default `width=900` allows 240–1440 pixels and a proportional height of 48–1440. The rendered board reports `coverage`, the fraction on the photo, including hidden surfaces and background. `minimum_incidence` is a cosine. A grazing angle below the 0.08 cutoff is rejected.
3. Omit `feature` to see the photos alone. Otherwise orange rings follow just that feature. `trace_mm` gives XYZ at the assumed plane in original mark order, with `None` outside the crop. `corners_px` is top-left, top-right, bottom-left, bottom-right in native pixels. Omit the output path for numbers alone. Grid spacing and pose stay independent of the mesh.

Everything off the assumed plane will slide or stretch. A mirror, reflection or apparent silhouette can align by accident. A mismatch may also indicate pose error or lens distortion. Never submit a rectified image, back-projected mark or another plane of the same photo as additional evidence.
