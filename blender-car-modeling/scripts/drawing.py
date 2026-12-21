"""Use host Python with numpy and opencv-python. No Blender dependency."""

import cv2 as cv, numpy as np, argparse
from pathlib import Path


def grow(x, r=2):
    return cv.dilate(x.astype("uint8"), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0


def classify(frames, shape=None):
    # All frames registered, identical camera and geometry, different lights.
    edges = [cv.Canny(cv.GaussianBlur(f, (5, 5), 0.85), 35, 90) > 0 for f in frames]
    persistent = edges[0] & np.logical_and.reduce([grow(e, 1) for e in edges[1:]])
    transient = edges[0] & ~persistent
    backed = np.zeros_like(persistent) if shape is None else persistent & grow(shape, 1)
    return transient, persistent & ~backed, backed


def geom(img):
    z = img[:, :, 0]
    mask = np.isfinite(z)
    n = np.nan_to_num(img[:, :, 1:])
    n[n[:, :, 2] < 0] *= -1
    n = cv.GaussianBlur(n, (5, 5), 0.9)
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)
    bound = mask & grow(~mask, 1)
    jump = np.zeros_like(mask)
    turn = jump.copy()
    for k in (0, 1):
        jump |= abs(z - np.roll(z, 1, k)) > 0.035
        turn |= np.linalg.norm(n - np.roll(n, 2, k), axis=2) > 0.36
    turn &= mask & ~grow(jump | bound, 2)
    return mask, bound, jump, turn, n


def photo(n, mask, t):
    # Analytic reflected virtual strip on a neutral, glossy surface.
    r = 2 * n[:, :, 2:] * n
    val = r[:, :, 0] * 0.55 + r[:, :, 1] * 0.835
    return np.where(mask, 35 + 185 * np.exp(-(((val - t) / 0.095) ** 2)), 247).astype("uint8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--maps", type=Path)
    p.add_argument("--photos", nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--flip", action="store_true")
    a = p.parse_args()
    a.out.mkdir()

    plates = {}

    def save(name, img):
        from quality import file_id

        target = a.out / (name + ".png")
        ok, png = cv.imencode(".png", img)
        if not ok:
            raise IOError(name)
        with target.open("xb") as out:
            out.write(png.tobytes())
        if name in (
            "side",
            "top",
            "front",
            "rear",
            "opposite",
            "tilt_fore",
            "tilt_aft",
            "yaw_p",
            "yaw_n",
            "bank_p",
            "bank_n",
        ):
            plates[name] = dict(size=list(img.shape[1::-1]), sha256=file_id(target))

    if a.photos:
        frames = [
            cv.imdecode(np.fromfile(f, np.uint8), cv.IMREAD_GRAYSCALE | cv.IMREAD_IGNORE_ORIENTATION)
            for f in a.photos
        ]
        if len(frames) < 3 or any(f is None or f.shape != frames[0].shape for f in frames):
            p.error("Supply at least three registered images with identical resolution")
        t, u, b = classify(frames)
        img = cv.cvtColor(frames[0], cv.COLOR_GRAY2BGR)
        img[t] = (10, 100, 245)
        img[u] = (40, 210, 240)
        save("review", img)
        return
    data = np.load(a.maps)
    drawings = []
    for name in ("side", "top", "front", "rear"):
        key = {"front": "rear", "rear": "front"}.get(name, name) if a.flip else name
        img = data[key].copy()
        if a.flip and name in ("side", "top"):
            img = img[:, ::-1].copy()
            img[:, :, 1] *= -1
        mask, bound, jump, turn, n = geom(img)
        drawing = np.full(mask.shape, 255, np.uint8)
        drawing[mask] = 238
        drawing[turn] = 145
        drawing[jump] = 78
        drawing[bound] = 8
        save(name, drawing)
        drawings.append(drawing)
        if name == "side":
            frames = [photo(n, mask, t) for t in (0.14, -0.42, 0.61)]
            t, u, b = classify(frames, turn & ~grow(jump | bound, 2))
            overlay = cv.cvtColor(frames[0], cv.COLOR_GRAY2BGR)
            overlay[t] = (25, 81, 248)
            overlay[u] = (20, 210, 233)
            overlay[b] = (145, 209, 20)
            save(
                "lights",
                np.vstack([*map(lambda f: cv.cvtColor(f, cv.COLOR_GRAY2BGR), frames), overlay]),
            )
            print(
                "transient / unverified / geometry-supported pixels",
                *[int(m.sum()) for m in (t, u, b)],
            )
    for name in ("opposite", "tilt_fore", "tilt_aft", "yaw_p", "yaw_n", "bank_p", "bank_n"):
        if name not in data:
            continue
        mask, bound, jump, turn, _ = geom(data[name])
        drawing = np.full(mask.shape, 255, np.uint8)
        drawing[mask] = 238
        drawing[turn] = 145
        drawing[jump] = 78
        drawing[bound] = 8
        save(name, drawing)
    manifest = a.maps.with_suffix(".views.json")
    if manifest.is_file() and not a.flip:
        from quality import read, write, check, file_id

        reg = read(manifest)
        if "map_sha256" in reg:
            check(reg.pop("map_sha256") == file_id(a.maps), "Mismatched map and projection sidecar")
        reg["plates"] = plates
        write(a.out / "plates.json", reg)
    rows = [*drawings[:2], np.hstack(drawings[2:])]
    width = max(r.shape[1] for r in rows)
    save(
        "sheet",
        np.vstack([np.pad(r, ((0, 0), (0, width - r.shape[1])), constant_values=255) for r in rows]),
    )


if __name__ == "__main__":
    main()
