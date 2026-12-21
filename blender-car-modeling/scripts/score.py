"""Use sealed reference only after reconstruction. Same registered scale, no stretching."""

from pathlib import Path
import cv2 as cv, numpy as np, json, sys

ref, trial, out = map(Path, sys.argv[1:])
a, b = np.load(ref), np.load(trial)
if a["ppm"] != b["ppm"]:
    raise ValueError("Raster scale mismatch")
if ("frame" in a) != ("frame" in b):
    raise ValueError("Mix of old and registered captures")
if "frame" in a and (not np.allclose(a["frame"], b["frame"]) or a["centered"] != b["centered"]):
    raise ValueError("Mismatched frames or recenter flags")
out.mkdir()


def png(name, img):
    ok, data = cv.imencode(".png", img)
    if not ok:
        raise IOError("Failed to encode " + name)
    with (out / name).open("xb") as f:
        f.write(data.tobytes())


results = {}
images = []
for name in ["side", "top", "front", "rear"] + (
    ["opposite"] if "opposite" in a and "opposite" in b else []
):
    x, y = a[name][:, :, 0], b[name][:, :, 0]
    m, n = np.isfinite(x), np.isfinite(y)
    both = m & n
    if not both.any():
        raise ValueError("No overlapping geometry in " + name)
    d = abs(x[both] - y[both]) * 1000
    img = np.zeros((*m.shape, 3), np.uint8)
    img[:] = (40, 30, 20)
    img[m] = (40, 124, 253)
    img[n] = (221, 192, 29)
    img[both] = (235, 233, 225)
    # Foremost visible surface can switch between parts in overlaps.
    z = np.where(both, np.minimum(abs(x - y) * 1000, 120), 0)
    err = cv.applyColorMap(np.uint8(z * 2), cv.COLORMAP_TURBO)
    err[~both] = 0
    png(name + "-depth.png", err)
    rows = []
    for i in range(0, m.shape[1], max(1, int(a["ppm"] / 10))):
        if not m[:, i].any() or not n[:, i].any():
            continue
        left = np.flatnonzero(m[:, i])
        right = np.flatnonzero(n[:, i])
        rows.append(
            [
                int(i),
                float((right[0] - left[0]) * 1000 / a["ppm"]),
                float((right[-1] - left[-1]) * 1000 / a["ppm"]),
            ]
        )
    results[name] = dict(
        iou=float(both.sum() / (m | n).sum()),
        median_depth_mm=float(np.median(d)),
        p90_depth_mm=float(np.percentile(d, 90)),
        station_px_upper_lower_mm=rows,
    )
    print(
        name,
        results[name]["iou"],
        results[name]["median_depth_mm"],
        results[name]["p90_depth_mm"],
    )
    images.append(img)
rows = [*images[:2], np.hstack(images[2:4]), *images[4:]]
width = max(r.shape[1] for r in rows)
png(
    "overlay.png",
    np.vstack([np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0))) for r in rows]),
)
results["registration"] = (
    "relative only" if "frame" not in a or a["centered"] else "registered world frame"
)
(out / "score.json").write_text(json.dumps(results, indent=2))
