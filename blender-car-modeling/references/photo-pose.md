# Register one guide before modeling

Use [aim](aim.md) for unknown landmarks or focal length. When both are known, pair each measured axle-frame XYZ in mm with its visible native UV in one undistorted photo. Use square pixels, zero skew and the calibrated principal point after cropping. Omitting `principal` assumes the image centre.

Run this synthetic example on host Python with `scripts` on the import path.

~~~python
from photo_pose import register

controls = {
    "front contact": ([-1300,-790,0],   [600,778]),
    "rear contact":  ([1300,-790,0],    [1131,622]),
    "lamp far":      ([-1940,540,740],  [249,513]),
    "lamp near":     ([-1900,-650,700], [412,609]),
    "cowl near":     ([-780,-700,1020], [707,460]),
    "cowl far":      ([-760,700,1010],  [509,387]),
    "roof corner":   ([430,570,1450],   [767,253]),
}
checks = {"rear glass": ([810,-620,1330], [1028,314])}
camera, report = register(controls, size=[1600,1080], f_px=2000.5,
                          principal=[766.4,493.2], checks=checks, noise_px=1.0)
print(report["rms_px"], report["rejected"], report["checks_px"])
views = {"P1": {"camera": camera}}
~~~

Expect about 0.33 px inlier RMS and 0.42 px check error. Review `errors_px` by name. Add the approved view and its `image` path to your [Study](mesh-study.md) reference. The Blender transform uses metres. Registration reads and writes no files.

- Spread 6–256 controls over both ends, heights and depths. OpenCV RANSAC and iterative refinement need at least six inliers and 70% support. Set `noise_px` to the expected per-axis click deviation. The radial cutoff is 3× this value and the RMS limit is 2×.
- Optional `checks` use distinct names, points and pixels. Each can veto the pose at the same radial cutoff. Keep this working photo separate from independent views.
- Weak spread, behind-camera points or unstable fits raise `ValueError`. Local one-sigma estimates `centre_sigma_mm` and `rotation_sigma_deg` must stay within 100 mm and 1°. They assume exact hardpoints and intrinsics. A shared scale or frame error can fit perfectly.
