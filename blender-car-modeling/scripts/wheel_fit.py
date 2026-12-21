"""Legacy single-view diagnostic. A photo alone never unlocks 3D reconstruction."""

from pathlib import Path
import sys
import cv2 as cv
import numpy as np
from quality import check, read, write, flag, result
from calibration import policy
import lens
from photo_data import prepare


def run(car, obs, image, out):
    issues = []
    views, _, images = prepare(
        dict(car=car, photos={"photo": dict(obs, image=image.name)}),
        image.parent,
        issues,
    )
    view = views["photo"]
    cfg = policy({})
    initial, multi = lens.solve(car, view, False)
    pose, _ = lens.solve(car, view, True, initial)
    before = lens.inspect("wheel", view, initial, [], cfg)
    after = lens.inspect("refined", view, pose, issues, cfg)
    flag(
        issues,
        "SINGLE_VIEW",
        "photo",
        "Use photos with independent views for spatial work.",
        "REVIEW",
    )
    before["passed"] = after["passed"] = False
    P = lens.matrix(pose, view)
    im = images["photo"]
    for e in view["wheels"]:
        for kind, color in [("rim", (240, 220, 60)), ("tyre", (104, 204, 194))]:
            pts = np.int32(lens.pixel(P, lens.ring(e, kind)))
            cv.polylines(im, [pts], True, color, 1, cv.LINE_AA)
    for row in view["checks"]:
        a = np.int32(row[3:])
        b = np.int32(lens.pixel(P, row[:3]))
        cv.circle(im, a, 5, (37, 176, 250), 1)
        cv.line(im, a, b, (37, 176, 250), 2)
    cv.imencode(".png", im)[1].tofile(out.with_suffix(".png"))
    write(
        out,
        dict(
            status=result(issues),
            wheels=before,
            refined=after,
            issues=issues,
            starts=multi,
        ),
    )


if __name__ == "__main__":
    car, photo, image, out = map(Path, sys.argv[1:])
    check(
        not out.exists() and not out.with_suffix(".png").exists() and out.suffix == ".json",
        "Choose a fresh report",
    )
    obj = read(photo)
    if "size" not in obj:
        im = cv.imdecode(
            np.fromfile(image, dtype="uint8"),
            cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION,
        )
        obj["size"] = list(im.shape[1::-1])
    run(read(car), obj, image, out)
