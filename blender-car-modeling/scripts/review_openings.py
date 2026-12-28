"""Locate enclosed background samples in a camera projection. No fitting or repairs."""

import cv2 as cv
import numpy as np
from quality import check


def locate(part, names, scale, limit=3):
    """Measure empty rays. Cluster nearby misses without adding pixels to the counts."""
    # A crop or diagonal passage to the outside is not an enclosed opening.
    air = np.pad((part < 0).astype(np.uint8), 1, constant_values=1)
    cv.floodFill(air, None, (0, 0), 0, flags=8)
    holes = np.ascontiguousarray(air[1:-1, 1:-1])
    h, w = holes.shape
    info = {"size": [w, h], "pixels": cv.countNonZero(holes), "clusters": 0, "largest": []}
    if not info["pixels"]:
        return info, holes

    # Group a dotted crack for inspection. SAUF orders labels by first row and column.
    count, labels = cv.connectedComponentsWithAlgorithm(cv.dilate(holes, None), 8, cv.CV_32S, cv.CCL_SAUF)
    info["clusters"] = count - 1
    labels[holes == 0] = 0
    sizes = np.bincount(labels[holes != 0], minlength=count)
    for i in np.argsort(-sizes[1:], kind="stable")[:limit] + 1:
        mask = cv.compare(labels, int(i), cv.CMP_EQ)
        x, y, width, height = cv.boundingRect(mask)
        # Enclosed by construction, so one pixel of margin fits on every side.
        box = np.s_[y - 1 : y + height + 1, x - 1 : x + width + 1]
        region = mask[box]
        adjacent = part[box]
        border = adjacent[(cv.dilate(region, None) != 0) & (adjacent >= 0)]
        ids, votes = np.unique(border, return_counts=True)
        order = np.argsort(-votes, kind="stable")[:6]
        parts = [str(names[ids[k]]) for k in order]
        # Report a real empty sample even for a crescent or a broken line.
        distance = cv.distanceTransform(region, cv.DIST_L2, cv.DIST_MASK_3)
        u, v = cv.minMaxLoc(distance)[3]
        xy = [x + u - 1, y + v - 1]
        native = ((np.asarray(xy) + 0.5) / scale - 0.5).round(4).tolist()
        info["largest"].append(
            {
                "pixels": int(sizes[i]),
                "box": [x, y, width, height],
                "xy": xy,
                "native_xy": native,
                "parts": parts,
            }
        )
    return info, holes


def inspect(study, view, path, width, limit):
    """Return a short report and optionally save a fresh annotated guide projection."""
    from mesh_study import _output, _width
    from review_maps import _bands
    from shape_view import pixel_grid, preview

    _width(width)
    check(type(limit) is int and 1 <= limit <= 10, "Use a limit of 1..10 clusters")
    item = study._views.get(view) if isinstance(view, str) else None
    check(
        item and item.get("use") != "check" and (item.get("camera") or item.get("ortho")),
        "Choose a calibrated guide view",
    )
    _, cam, _, _, _ = study._guides({view})[0]
    model = study._packed()
    image, ids = preview(model, cam, width, mask_only=path is None)
    check(ids.max() >= 0, "No geometry in this view. Check centre, scale or camera.")
    for rows in _bands(ids.shape):
        block = ids[rows]
        hit = block >= 0
        block[hit] = model["part"][block[hit]]
    info, holes = locate(ids, model["names"], pixel_grid(cam.size, width)[1], limit)
    if path is not None:
        for j, row in enumerate(info["largest"], 1):
            x, y, w, h = row["box"]
            cv.rectangle(image, (x - 3, y - 3), (x + w + 2, y + h + 2), (15, 145, 255), 1)
            origin = (max(1, min(x, width - 21)), max(11, y - 6))
            for colour, weight in [((15, 26, 31), 3), ((255, 255, 255), 1)]:
                cv.putText(image, str(j), origin, cv.FONT_HERSHEY_SIMPLEX, 0.5, colour, weight, cv.LINE_AA)
        # Even a single missed sample at a frame corner must survive its label.
        image[holes != 0] = (0, 55, 255)
        _output(image, path)
    return info
