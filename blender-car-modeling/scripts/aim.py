"""The first step: where did each photo stand, and through which lens. From a handful of named points per photo, with no camera to start from.

The car itself is the calibration target. Wheels and wheelbase give the scale, both halves are alike, and places every car has (lamp corner,
mirror, corner of the windscreen) are roughly known before anything is measured. A photo from straight ahead without a single wheel works too,
because it shares points with the others. All photos are solved together. The result starts `trace`, which then refines on whole edges."""

import re
import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from quality import check, flag, read, result, write
from tracer import unpack

FIELDS = {"images", "car", "clicks", "views", "points", "hold", "click_px"}
CAR = {"length", "width", "height", "wheelbase", "front_overhang", "track_front", "track_rear", "tyre", "tyre_front", "tyre_rear"}
VIEW = {"f_px", "cropped", "seen_from", "exif_crop", "rims"}
FROM = {"front": 0, "front right": 45, "right": 90, "rear right": 135, "rear": 180, "rear left": 225, "left": 270, "front left": 315}
CLICK = 2.0  # px of a 1000 px wide picture that a careful click may be off
SOFT = 2.5  # beyond this many sigma a click counts less and less

# Usual places on a car: x as a share of the front overhang before the front axle (-1..0), of the wheelbase (0..1) or of the rear overhang (1..2),
# y as a share of half the width, z as a share of the height, then how far cars differ, in mm. y 0 is the middle of the car.
PLACES = dict(
    lamp_front_outer=(-0.45, 0.88, 0.48, 170, 60, 100), lamp_front_inner=(-0.85, 0.60, 0.46, 130, 120, 100),
    lamp_rear_outer=(1.60, 0.90, 0.56, 170, 60, 130), lamp_rear_inner=(1.88, 0.62, 0.57, 120, 170, 130),
    mirror=(0.24, 1.10, 0.66, 130, 60, 80), badge_front=(-0.97, 0, 0.50, 70, 5, 110), badge_rear=(1.93, 0, 0.62, 110, 5, 140),
    plate_front=(-0.98, 0, 0.30, 60, 40, 90), plate_rear=(1.93, 0, 0.48, 110, 15, 170),
    screen_low=(0.10, 0.76, 0.66, 170, 70, 70), screen_top=(0.40, 0.60, 0.95, 170, 60, 50),
    rear_glass_top=(1.15, 0.58, 0.92, 420, 70, 80), rear_glass_low=(1.60, 0.68, 0.68, 300, 90, 90),
    door_front_low=(0.17, 0.93, 0.22, 90, 50, 60), door_split_low=(0.58, 0.93, 0.21, 110, 50, 60),
    bumper_front_low=(-0.92, 0.55, 0.14, 80, 200, 50), bumper_rear_low=(1.92, 0.55, 0.18, 80, 200, 70),
)  # fmt: skip
EXACT = ("hub_front", "hub_rear", "ground_front", "ground_rear")


def tyre_radius(text):
    m = re.fullmatch(r"\s*(\d{3})\s*/\s*(\d{2,3})\s*Z?R\s*(\d{2})\s*", str(text).upper())
    check(m, f"car: tyre is written like 215/50R18, not {text}")
    w, a, r = map(float, m.groups())
    return r * 12.7 + w * a / 100


class Car:
    """Millimetres from the data sheet. Front at -x, right side of the car at +y, ground at z 0"""

    def __init__(self, d):
        check(not set(d) - CAR, "car: use " + ", ".join(sorted(CAR)))
        check(all(d.get(k) for k in ("length", "width", "height", "wheelbase")), "car needs length, width, height and wheelbase in mm from the data sheet")
        self.L, self.W, self.H, self.B = (float(d[k]) for k in ("length", "width", "height", "wheelbase"))
        check(2000 < self.L < 9000 and 1000 < self.W < 3000 and 800 < self.H < 4000 and 0.4 * self.L < self.B < 0.85 * self.L, "car: these are not the sizes of a car in mm. Width is without mirrors")
        over = self.L - self.B
        self.F = float(d.get("front_overhang", 0.47 * over))
        check(0.15 * over < self.F < 0.85 * over, "car: front_overhang does not fit length and wheelbase")
        self.R = over - self.F
        self.x = {"front": self.F - self.L / 2, "rear": self.F + self.B - self.L / 2}
        self.r, self.track = {}, {}
        for a in ("front", "rear"):
            t = d.get("tyre_" + a, d.get("tyre"))
            self.r[a] = (tyre_radius(t) * 0.975, 6.0) if t else (0.215 * self.H, 25.0)
            self.track[a] = float(d["track_" + a]) if "track_" + a in d else None

    def place(self, name):
        """-> usual place, how sure it is, or None for a name nobody can know"""
        if name in EXACT:
            what, a = name.split("_")
            z, dz = self.r[a] if what == "hub" else (0.0, 4.0)
            y = self.track[a] / 2 + (55 if what == "hub" else 0) if self.track[a] else self.W / 2 - (45 if what == "hub" else 115)
            return np.array([self.x[a], y, z]), np.array([1.5, 35.0 if what == "hub" else 60.0, dz if what == "hub" else 5.0])
        if name in PLACES:
            x, y, z, *s = PLACES[name]
            x = self.x["front"] + (x * self.F if x < 0 else x * self.B if x <= 1 else self.B + (x - 1) * self.R)
            return np.array([x, y * self.W / 2, z * self.H]), np.array(s, float)
        return None

    def box(self):
        return np.array([[x, y, z] for x in (-self.L / 2, self.L / 2) for y in (-self.W / 2, self.W / 2) for z in (0, self.H)])


def aimed(az, el, roll=0.0):
    """Rotation of a camera that looks at the car from az degrees (0 is straight ahead of the car, 90 its right side) and el degrees up"""
    a, e = np.radians(az), np.radians(el)
    back = np.array([-np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    x = np.cross([0, 0, 1.0], back)
    x /= np.linalg.norm(x)
    R = np.array([x, -np.cross(back, x), -back])
    return Rotation.from_euler("z", roll, degrees=True).as_matrix() @ R


GRID = [(a, e, r) for e in (-4, 3, 10, 20, 34, 50) for a in range(0, 360, 9) for r in ((0,) if e > 12 else (-4, 0, 4))]
TURNS = np.array([aimed(*g) for g in GRID])
LENS = np.geomspace(0.45, 7.0, 13)


def crop_prior(file, size):
    """35 mm equivalent focal length refers to diagonal field, including the pre-crop area."""
    from PIL import Image
    with Image.open(file) as im:
        exif = im.getexif()
        tags = exif.get_ifd(34665)
        w, h, mm = (tags.get(k) for k in (40962, 40963, 41989))
        check(w and h and mm and 5 < mm < 2000, "exif_crop requires original pixel dimensions and 35 mm equivalent focal length")
        if exif.get(274, 1) in (5, 6, 7, 8):
            w, h = h, w
    check(w >= size[0] and h >= size[1], "exif_crop cannot describe a resized image")
    scale = max(size)
    return float(mm * np.hypot(w, h) / np.hypot(36, 24) / scale), (np.array([w, h]) - size) / (2 * scale)


class Photo:
    def __init__(self, name, file, hint):
        im = cv.imdecode(np.fromfile(file, np.uint8), cv.IMREAD_COLOR)
        check(im is not None, f"Cannot read {file}")
        check(not set(hint) - VIEW, f"views.{name}: use " + ", ".join(sorted(VIEW)))
        check(hint.get("seen_from") in (None, *FROM), f"views.{name}: seen_from is one of " + ", ".join(FROM))
        self.name, self.im, self.hint = name, im, hint
        self.size = (im.shape[1], im.shape[0])
        self.w = max(self.size)
        self.px = self.w / 1000
        self.f = float(hint["f_px"]) / self.w if hint.get("f_px") else None
        self.pp = 0.16 if hint.get("cropped") else 0.0 if self.f and hint.get("cropped") is False else 0.025
        self.meta = None
        if hint.get("exif_crop"):
            check(self.f is None and hint["exif_crop"] is True, "exif_crop requires a native unscaled crop and no f_px")
            self.meta = crop_prior(file, self.size)
        self.who, self.uv, self.c, self.names, self.half = [], np.empty((0, 2)), None, [], 0.9

    def beside(self):
        """1 or -1 when this photo must have been taken from the right or left of the car: a door, or the wheels of one side only, are not seen through the body"""
        flank = {s for i, s in self.who if s and self.names[i].startswith("door_")}
        wheel = {s for i, s in self.who if s and self.names[i].startswith(("hub_", "ground_"))}
        one = flank or wheel
        return one.pop() if len(one) == 1 else 0

    def middle(self, c):
        return np.array(self.size) / 2 + c[7:9] * self.w


def shoot(c, photo, X):
    """Pixels, and depth in mm"""
    Y = Rotation.from_rotvec(c[:3]).apply(X) + c[3:6] * 1000
    z = np.maximum(Y[:, 2], 50.0)
    return Y[:, :2] / z[:, None] * np.exp(c[6]) * photo.w + photo.middle(c), Y[:, 2]


def rim_for(photo):
    """Optional visible lip extents. An observed rim is centred on a fitted hub plus a named outset."""
    boxes = photo.hint.get("rims") or {}
    edges = []
    for row, (i, side) in enumerate(photo.who):
        name = photo.names[i]
        if not side or name not in ("hub_front", "hub_rear"):
            continue
        key = name[4:] + (" right" if side > 0 else " left")
        if key not in boxes:
            continue
        b = boxes[key]
        check(isinstance(b, dict) and set(b) <= {"box_px", "radius_mm", "outset_mm", "sigma_px"} and
              {"box_px", "radius_mm"} <= set(b), "rims: supply box_px, radius_mm, optional outset_mm and sigma_px")
        box = np.asarray(b["box_px"], float)
        radius = float(b["radius_mm"])
        sigma = float(b.get("sigma_px", max(1., 2 * photo.px)))
        outset = float(b.get("outset_mm", 0))
        check(box.shape == (4,) and np.isfinite(box).all() and (box[2:] > box[:2]).all()
              and 0 < radius < 700 and 0 < sigma < 1000 and abs(outset) < 200, f"Invalid rim dimensions for {key}")
        t = np.arange(96) * (2*np.pi / 96)
        ring = np.c_[radius*np.cos(t), np.full(len(t), side*outset), radius*np.sin(t)]
        edges.append((row, key, ring, box, sigma))
    return edges


def rim_box(c, photo, centre, ring):
    xy, _ = shoot(c, photo, ring + centre)
    return np.r_[xy.min(0), xy.max(0)]


def tame(d, s):
    """Residuals of one click each: honest near zero, slower beyond SOFT sigma. A misread click must not turn the whole photo"""
    d = d / s[:, None]
    n = np.linalg.norm(d, axis=1) + 1e-12
    return d * np.where(n < SOFT, 1, np.sqrt(SOFT * SOFT * (1 + 2 * np.log(np.maximum(n, SOFT) / SOFT))) / n)[:, None]


def search(photo, X, S, click, keep=10):
    """Every direction and lens is tried. For a given one, the place of the camera follows from linear equations"""
    uv = (photo.uv - np.array(photo.size) / 2) / photo.w
    n = len(uv)
    P = np.einsum("gij,nj->gni", TURNS, X / 1000)
    lens = np.array([photo.f]) if photo.f else LENS
    if n < 3:
        return []
    wide = np.ptp(uv, axis=0).max() + 1e-6
    big = np.ptp(X, axis=0).max() / 1000 + 1e-6
    out = []
    w = 1 / np.hypot(click / 1000, S.mean(1) / 1000 * wide / big)
    for f in lens:
        # f (x + tx) = u (z + tz)
        A = np.zeros((2 * n, 3))
        A[:n, 0] = A[n:, 1] = f
        A[:n, 2], A[n:, 2] = -uv[:, 0], -uv[:, 1]
        ww = np.r_[w, w]
        b = np.concatenate([uv[:, 0] * P[..., 2] - f * P[..., 0], uv[:, 1] * P[..., 2] - f * P[..., 1]], 1)
        T = (np.linalg.pinv(A * ww[:, None]) @ (b * ww).T).T
        Z = P[..., 2] + T[:, None, 2]
        E = f * (P[..., :2] + T[:, None, :2]) / np.maximum(Z, 0.1)[..., None] - uv
        e = np.minimum(np.linalg.norm(E, axis=2) * w, 6)
        cost = (e**2).sum(1) + 1e3 * (Z.min(1) < 0.4)
        eye = -np.einsum("gji,gj->gi", TURNS, T)
        cost += 1e3 * (eye[:, 2] < -0.3)
        if photo.beside():
            cost += 1e3 * (photo.beside() * eye[:, 1] < photo.half)
        if photo.hint.get("seen_from"):
            az = np.degrees(np.arctan2(eye[:, 1], -eye[:, 0]))
            cost += 1e3 * (np.abs((az - FROM[photo.hint["seen_from"]] + 180) % 360 - 180) > 50)
        for g in np.argsort(cost)[:14]:
            out.append((float(cost[g]), np.r_[Rotation.from_matrix(TURNS[g]).as_rotvec(), T[g], np.log(f), 0, 0]))
    out.sort(key=lambda t: t[0])
    picked = []
    for t in out:  # different directions, not one direction ten times
        if t[0] < 900 and sum(turned(t[1], p[1]) < 14 for p in picked) < 2:
            picked.append(t)
        if len(picked) == keep:
            break
    return picked


def turned(a, b):
    return float(np.degrees((Rotation.from_rotvec(a[:3]) * Rotation.from_rotvec(b[:3]).inv()).magnitude()))


def own(photo, c):
    """What is known about the camera itself"""
    r = []
    if photo.f:
        r.append((c[6] - np.log(photo.f)) / 0.01)
    elif photo.meta is not None:
        r.append((c[6] - np.log(photo.meta[0])) / 0.06)
    else:
        r.append((c[6] - np.log(1.6)) / 1.1)
    s = max(photo.pp, 1e-4)
    if photo.meta is None:
        r += [c[7] / s, c[8] / s]
    else:
        # Soft prior: the unknown crop centre can move at most half the discarded pixels.
        # Allow a small native optical offset even when there was no crop.
        off, limit = c[7:9], photo.meta[1]
        r.extend(off / (limit + 0.01) + np.sign(off) * np.maximum(np.abs(off) - limit, 0) / 0.008)
    M = Rotation.from_rotvec(c[:3]).as_matrix()
    r.append(M[0, 2] / np.radians(7))  # people hold cameras roughly level
    eye = -M.T @ c[3:6]
    r.append(min(eye[2] - 0.05, 0) / 0.05)  # and above the ground
    r.append(min(photo.beside() * eye[1] - photo.half, 0) / 0.05 if photo.beside() else 0.0)
    return np.array(r)


def settle(photo, X, S, click, starts, skip=None):
    """The camera of one photo against points whose places are roughly known -> [(cost, camera)], best first"""
    k = np.arange(len(X)) != skip if skip is not None else np.ones(len(X), bool)
    X, S, uv = X[k], S[k], photo.uv[k]

    def f(c):
        p, z = shoot(c, photo, X)
        M = Rotation.from_rotvec(c[:3]).as_matrix()
        across = np.sqrt(np.maximum((S**2) @ (M[:2] ** 2).T, 0)).mean(1)  # what a point may be off, seen from here
        s = np.hypot(click * photo.px, across * np.exp(c[6]) * photo.w / np.maximum(z, 300))
        s0 = np.hypot(click * photo.px, S.mean(1) * np.exp(c[6]) * photo.w / np.maximum(np.median(z), 300))
        return np.concatenate([tame(p - uv, s).ravel(), np.sqrt(2 * np.log(np.maximum(s / s0, 1))), own(photo, c), 5 * np.minimum(z / 1000 - 0.4, 0)])

    out = []
    for _, c in starts:
        q = least_squares(f, c, x_scale=np.r_[0.05, 0.05, 0.05, 0.2, 0.2, 0.5, 0.1, 0.01, 0.01], max_nfev=40)
        out.append((2 * q.cost, q.x))
    return sorted(out, key=lambda t: t[0])


class Rig:
    """All photos and all points"""

    def __init__(self, spec, folder):
        check(not set(spec) - FIELDS and all(spec.get(k) for k in ("images", "car", "clicks")), "aim needs images, car and clicks, and may have " + ", ".join(sorted(FIELDS - {"images", "car", "clicks"})))
        self.car, self.click = Car(spec["car"]), float(spec.get("click_px", CLICK))
        self.photos = {v: Photo(v, (folder / f).resolve(strict=True), (spec.get("views") or {}).get(v, {})) for v, f in spec["images"].items()}
        check(not set(spec.get("views") or {}) - set(self.photos), "views names a photo that is not in images")
        self.names, self.mean, self.sigma, self.mid = [], [], [], []
        extra = spec.get("points") or {}
        rows, held = self.parse(spec["clicks"]), self.parse(spec.get("hold") or {})
        overlap = {(v, n, s) for v, n, s, _ in rows} & {(v, n, s) for v, n, s, _ in held}
        check(not overlap, f"hold and clicks must be disjoint. Repeated photo, landmark and side: {sorted(overlap)[:3]}")
        check(np.isfinite(self.click) and self.click > 0, "click_px must be positive")
        for n in dict.fromkeys([r[1] for r in rows + held]):
            known = self.car.place(n)
            d = extra.get(n, {})
            check(not set(d) - {"about_mm", "sure_mm"}, f"points.{n}: use about_mm and sure_mm")
            if "about_mm" in d:
                known = np.array(d["about_mm"], float) * [1, np.sign(d["about_mm"][1]) or 1, 1], np.ones(3) * np.array(d.get("sure_mm", 100.0), float)
            middle = any(r[2] == 0 for r in rows + held if r[1] == n)
            check(not middle or all(r[2] == 0 for r in rows + held if r[1] == n), f"{n}: write middle in every photo or in none")
            if known is None:
                known = np.array([0, 0 if middle else 0.8 * self.car.W / 2, 0.5 * self.car.H]), np.array([self.car.L * 0.4, 300, 500])
            m, s = known
            if middle:
                m, s = m * [1, 0, 1], np.r_[s[0], 4.0, s[2]]
            self.names.append(n), self.mean.append(m), self.sigma.append(s), self.mid.append(middle)
        check(not set(extra) - set(self.names), "points names a place nobody clicked: " + ", ".join(sorted(set(extra) - set(self.names))))
        self.mean, self.sigma = np.array(self.mean), np.array(self.sigma)
        self.vague = np.array([self.car.place(n) is None and "about_mm" not in extra.get(n, {}) for n in self.names])
        self.X = self.mean.copy()
        self.held = [(v, self.names.index(n), s, uv) for v, n, s, uv in held]
        for v, p in self.photos.items():
            mine = [r for r in rows if r[0] == v]
            p.who = [(self.names.index(n), s) for _, n, s, _ in mine]
            p.uv = np.array([r[3] for r in mine], float).reshape(-1, 2)
            p.names, p.half = self.names, self.car.W / 2000
            check(len(rim_for(p)) == len(p.hint.get("rims") or {}),
                  f"{v}: every rim needs a matching hub click. Use front left, front right, rear left or rear right.")

    def parse(self, table):
        rows = []
        for v, d in table.items():
            check(v in self.photos, f"clicks: {v} is not in images")
            for key, uv in d.items():
                n, _, side = key.partition(" ")
                check(side in ("left", "right", "middle"), f"{v}, {key}: say which side of the car, as its driver sees it: left, right or middle")
                check(isinstance(uv, list) and len(uv) == 2 and all(isinstance(x, (int, float)) and np.isfinite(x) for x in uv),
                      f"{v}, {key}: one click is a finite [x, y]")
                rows.append((v, n, {"left": -1, "right": 1, "middle": 0}[side], uv))
        return rows

    def seen(self, p, X=None):
        X = self.X if X is None else X
        i, s = np.array([a for a, _ in p.who]), np.array([b for _, b in p.who])
        return X[i] * np.stack([np.ones(len(i)), np.where(s == 0, 1, s), np.ones(len(i))], 1)

    def spread(self, p, S):
        return S[[a for a, _ in p.who]]

    def together(self, views, rounds=60, cov=False):
        """Cameras of these photos and every point they show, at once"""
        V = [self.photos[v] for v in views]
        ids = sorted({i for p in V for i, _ in p.who})
        at = {i: k for k, i in enumerate(ids)}
        z0 = np.concatenate([p.c for p in V] + [self.X[ids].ravel() / 100])
        n9 = 9 * len(V)
        look = [(p, np.array([at[i] for i, _ in p.who]), np.array([[1, s or 1, 1] for _, s in p.who], float)) for p in V]
        rims = {p.name: rim_for(p) for p in V}
        M, S = self.mean[ids], self.sigma[ids]

        def f(z):
            C, X = z[:n9].reshape(-1, 9), z[n9:].reshape(-1, 3) * 100
            u = ((X - M) / S).ravel()
            r = [np.sign(u) * np.where(np.abs(u) < 2.5, np.abs(u), np.sqrt(np.maximum(2 * 2.5 * np.abs(u) - 2.5**2, 0)))]  # a car may be unusual in one place
            for c, (p, i, s) in zip(C, look):
                q, z_ = shoot(c, p, X[i] * s)
                r += [tame(q - p.uv, np.full(len(q), self.click * p.px)).ravel(), own(p, c), 5 * np.minimum(z_ / 1000 - 0.4, 0)]
                for row, _, ring, box, sigma in rims[p.name]:
                    diff = rim_box(c, p, X[i[row]]*s[row], ring) - box
                    r.append(tame(diff.reshape(2, 2), np.full(2, sigma)).ravel())
            return np.concatenate(r)

        # which unknown touches which residual
        rows = []
        for i in range(len(ids)):
            for a in range(3):
                rows.append([n9 + 3 * i + a])
        for k, (p, i, s) in enumerate(look):
            cam = list(range(9 * k, 9 * k + 9))
            for j in i:
                rows += [cam + [n9 + 3 * j, n9 + 3 * j + 1, n9 + 3 * j + 2]] * 2
            rows += [cam] * 6 + [cam + [n9 + 3 * j, n9 + 3 * j + 1, n9 + 3 * j + 2] for j in i]
            for row, *_ in rims[p.name]:
                j = i[row]
                rows += [cam + [n9 + 3*j, n9 + 3*j + 1, n9 + 3*j + 2]] * 4
        from scipy.sparse import lil_matrix

        J = lil_matrix((len(rows), len(z0)), dtype=int)
        for a, cols in enumerate(rows):
            J[a, cols] = 1
        scale = np.r_[np.tile([0.05, 0.05, 0.05, 0.2, 0.2, 0.5, 0.1, 0.01, 0.01], len(V)), np.ones(3 * len(ids))]
        q = least_squares(f, z0, jac_sparsity=J, x_scale=scale, max_nfev=rounds, method="trf", tr_solver="lsmr") if len(z0) > 60 else least_squares(f, z0, x_scale=scale, max_nfev=rounds)
        for p, c in zip(V, q.x[:n9].reshape(-1, 9)):
            p.c = c
        self.X[ids] = q.x[n9:].reshape(-1, 3) * 100
        if cov:
            A = q.jac.toarray() if hasattr(q.jac, "toarray") else q.jac
            K = np.linalg.pinv(A.T @ A)
            self.cov = {p.name: K[9 * k : 9 * k + 9, 9 * k : 9 * k + 9] for k, p in enumerate(V)}
            self.loose = {ids[k]: 100 * np.sqrt(np.maximum(np.diag(K)[n9 + 3 * k : n9 + 3 * k + 3], 0)) for k in range(len(ids))}
        return 2 * q.cost

    def known_now(self, views):
        """How sure each place is once these photos are solved. Two photos from different sides pin a point, one only narrows it"""
        S = self.sigma.copy()
        eyes = {}
        for v in views:
            p = self.photos[v]
            eye = -Rotation.from_rotvec(p.c[:3]).as_matrix().T @ p.c[3:6] * 1000
            for i, s in p.who:
                eyes.setdefault(i, []).append((eye * [1, s or 1, 1], np.exp(p.c[6]) * p.w, p.px))
        for i, e in eyes.items():
            A = np.diag(1 / self.sigma[i] ** 2)
            for eye, f, px in e:
                d = self.X[i] - eye
                far = np.linalg.norm(d)
                d /= far
                A += (np.eye(3) - np.outer(d, d)) / (1.5 * self.click * px * far / f + 6.0) ** 2
            S[i] = np.sqrt(np.diag(np.linalg.inv(A)))
        return S

    def solve(self):
        """Best supported photos first, the others against what those have fixed, then all at once, and each photo is asked again"""
        left = [v for v, p in self.photos.items() if len(p.who) >= 3]
        fixed = np.array([n in EXACT for n in self.names])

        def worth(v):
            p = self.photos[v]
            hubs = {(self.names[i], s) for i, s in p.who if fixed[i]}
            pairs = len({n for n, _ in hubs if n.startswith("hub")}) == 2
            good = sum(not self.vague[i] for i, _ in p.who)
            return (pairs, good + len(hubs))

        done, self.turned = [], []
        while left:
            S = self.known_now(done)
            known = {i for v in done for i, _ in self.photos[v].who}
            v = max(left, key=lambda v: (worth(v)[0], worth(v)[1]) if not done else (sum(i in known for i, _ in self.photos[v].who) >= 5, worth(v)[0], sum(i in known for i, _ in self.photos[v].who), worth(v)[1]))
            left.remove(v)
            p = self.photos[v]
            sure = np.array([not self.vague[i] or i in known for i, _ in p.who])
            if sure.sum() < 3:
                continue
            all_who, all_uv = p.who, p.uv
            p.who, p.uv = [w for w, k in zip(p.who, sure) if k], p.uv[sure]
            for sign in (1, -1):  # no camera at all can see it like this: then the sides are mixed up
                p.who = [(i, s * sign) for i, s in p.who]
                X, Q = self.seen(p), self.spread(p, S)
                starts = search(p, X, Q, self.click)
                got = settle(p, X, Q, self.click, starts) if starts else []
                if got:
                    break
            if got and sign < 0:
                self.turned.append(v)
                all_who = [(i, -s) for i, s in all_who]
            p.who, p.uv = all_who, all_uv
            if not got:
                continue
            p.c = got[0][1]
            for (i, s), uv in zip(p.who, p.uv):  # a new name starts on the ray of its click, beside the body
                if self.vague[i] and i not in known:
                    self.X[i] = self.on_ray(p, uv, s, self.mid[i])
            done.append(v)
            if len(done) > 1:
                self.together(done, 25)
        check(len(done) >= 1, "No photo has enough named points. Click at least five per photo, among them wheels or lamps")
        self.together(done)
        for _ in range(3):  # a photo that fell into the wrong direction gets a second chance with the places now known
            changed = False
            for v in done:
                p = self.photos[v]
                S = self.known_now([d for d in done if d != v])
                X, Q = self.seen(p), self.spread(p, S)
                old = settle(p, X, Q, self.click, [(0, p.c)])[0]
                new = settle(p, X, Q, self.click, search(p, X, Q, self.click, 6))
                if new and new[0][0] < 0.8 * old[0] - 2 and turned(new[0][1], p.c) > 4:
                    before, keep = self.together(done, 1), ({d: self.photos[d].c.copy() for d in done}, self.X.copy())
                    p.c = new[0][1]
                    if self.together(done) < before - 1:
                        changed = True
                    else:
                        for d in done:
                            self.photos[d].c = keep[0][d]
                        self.X = keep[1]
            if not changed:
                break
        self.done = done
        return done

    def on_ray(self, p, uv, side, middle):
        R = Rotation.from_rotvec(p.c[:3]).as_matrix()
        eye = -R.T @ p.c[3:6] * 1000
        d = R.T @ np.r_[(uv - p.middle(p.c)) / np.exp(p.c[6]) / p.w, 1]
        d /= np.linalg.norm(d)
        t = np.linspace(300, np.linalg.norm(eye) + 5000, 4000)
        Q = eye + t[:, None] * d
        half = np.array([self.car.L / 2, self.car.W / 2, self.car.H / 2])
        g = (np.abs((Q - [0, 0, half[2]]) / half) ** 4).sum(1)
        q = Q[int(np.argmax(g < 1)) if (g < 1).any() else int(g.argmin())]
        if middle:
            q = Q[np.abs(Q[:, 1]).argmin()] if abs(d[1]) > 0.1 else q
        return q * [1, 0 if middle else side or 1, 1]

    def miss(self, p):
        q, _ = shoot(p.c, p, self.seen(p))
        return np.linalg.norm(q - p.uv, axis=1) / p.px


def misread(rig, done):
    """Clicks that contradict everything else are taken out, one at a time.

    The largest error is often not the culprit: a wrong click drags its point along and the honest clicks on that point look bad. So the suspects
    are taken out in turn, and the one goes without which everything else fits best"""
    out, SURE = [], 14.0

    def state():
        return {v: rig.photos[v].c.copy() for v in done}, rig.X.copy()

    def back(kept):
        for v, c in kept[0].items():
            rig.photos[v].c = c.copy()
        rig.X = kept[1].copy()

    for _ in range(sum(len(rig.photos[v].who) for v in done) // 6 + 1):
        errors = {v: rig.miss(rig.photos[v]) for v in done}
        top = sorted(((e, v, k) for v in done if len(rig.photos[v].who) > 4 for k, e in enumerate(errors[v])), reverse=True)
        if not top or top[0][0] < 2.5 * rig.click:
            break
        names = {rig.photos[v].who[k][0] for e, v, k in top[:3] if e > 2.5 * rig.click}
        suspects = [(v, k) for e, v, k in top if rig.photos[v].who[k][0] in names or e > 2.5 * rig.click][:9]
        now, kept, best = rig.together(done, 8), state(), None
        for v, k in suspects:
            p = rig.photos[v]
            who, uv = p.who, p.uv
            p.who, p.uv = who[:k] + who[k + 1 :], np.delete(uv, k, 0)
            cost = rig.together(done, 12)
            if best is None or cost < best[0]:
                best = (cost, v, k, state())
            p.who, p.uv = who, uv
            back(kept)
        if now - best[0] < SURE:
            break
        _, v, k, after = best
        p = rig.photos[v]
        i, s = p.who[k]
        out.append(dict(view=v, point=rig.names[i] + " " + {-1: "left", 1: "right", 0: "middle"}[s], clicked=p.uv[k].round(1).tolist(), index=(i, s)))
        p.who, p.uv = p.who[:k] + p.who[k + 1 :], np.delete(p.uv, k, 0)
        back(after)
        rig.together(done)
    for r in out:
        p = rig.photos[r["view"]]
        i, s = r.pop("index")
        q, _ = shoot(p.c, p, (rig.X[i] * [1, s or 1, 1])[None])
        r["expected"] = q[0].round(1).tolist()
        r["px_per_1000"] = round(float(np.linalg.norm(q[0] - r["clicked"]) / p.px), 1)
    return out


def swapped(rig):
    """Left and right mixed up is the commonest slip. Looked for before any click is thrown out, or the clicks that are right would go one by one.

    A photo that fits badly is judged by the car the other photos agree on: does it fit far better with the sides exchanged?"""
    out = list(rig.turned)
    for _ in range(max(1, len(rig.done) // 2)):
        found = []
        for v in rig.done:
            p = rig.photos[v]
            if v in out or all(s == 0 for _, s in p.who) or np.median(rig.miss(p)) < 1.2 * rig.click and rig.miss(p).max() < 5 * rig.click:
                continue
            others = [d for d in rig.done if d != v]
            keep = {d: rig.photos[d].c.copy() for d in rig.done}, rig.X.copy()
            if others:
                rig.together(others, 25)
            S, cost = rig.known_now(others), []
            for sign in (1, -1):
                who = p.who
                p.who = [(i, s * sign) for i, s in who]
                X, Q = rig.seen(p), rig.spread(p, S)
                got = settle(p, X, Q, rig.click, search(p, X, Q, rig.click, 5) + ([(0, p.c)] if sign > 0 else []))
                p.who = who
                cost.append(got[0] if got else (1e9, None))
            for d, c in keep[0].items():
                rig.photos[d].c = c
            rig.X = keep[1]
            if cost[0][0] > 12 + len(p.who) and cost[1][0] < 0.45 * cost[0][0]:
                found.append((cost[1][0] / cost[0][0], v, cost[1][1]))
        if not found:
            break
        _, v, c = min(found, key=lambda t: t[0])
        p = rig.photos[v]
        p.who, p.c = [(i, -s) for i, s in p.who], c
        out.append(v)
        rig.together(rig.done)
    return out


def left_out(rig, v):
    """Conditional camera sensitivity. The joint 3D points still depend on the omitted click."""
    p = rig.photos[v]
    if len(p.who) < 6:
        return None
    S = rig.known_now([d for d in rig.done if d != v])
    X, Q, e = rig.seen(p), rig.spread(p, S), []
    for k in range(len(X)):
        c = settle(p, X, Q, rig.click, [(0, p.c)], skip=k)[0][1]
        e.append(np.linalg.norm(shoot(c, p, X[k : k + 1])[0][0] - p.uv[k]) / p.px)
    return float(np.median(e))


def draw(rig, p, issues):
    """The photo with the car box, the ground, the wheels, the horizon, and click against prediction"""
    f = max(1.0, 1500 / p.w)
    im = cv.resize(p.im, None, fx=f, fy=f, interpolation=cv.INTER_CUBIC if f > 1 else cv.INTER_AREA)
    t = max(1, round(p.w * f / 1100))
    car = rig.car

    def path(X, colour, wide=1):
        X = np.asarray(X, float)
        for a, b in zip(X[:-1], X[1:]):
            q, z = shoot(p.c, p, np.linspace(a, b, 12))
            if z.min() > 200 and np.abs(q).max() < 20 * p.w:
                cv.polylines(im, [np.round(q * f * 16).astype(np.int32)], False, colour, wide * t, cv.LINE_AA, 4)

    x0, x1, y, h = -car.L / 2, car.L / 2, car.W / 2, car.H
    for z in (0, h):
        path([[x0, -y, z], [x1, -y, z], [x1, y, z], [x0, y, z], [x0, -y, z]], (0, 200, 255))
    for x in (x0, x1):
        for s in (-y, y):
            path([[x, s, 0], [x, s, h]], (0, 200, 255))
    path([[x0, 0, 0], [x0, 0, h], [x1, 0, h], [x1, 0, 0]], (255, 160, 60))
    a = np.linspace(0, 2 * np.pi, 49)
    for k in ("front", "rear"):
        r = car.r[k][0]
        for s in (1, -1):
            hub = rig.X[rig.names.index("hub_" + k)] if "hub_" + k in rig.names else car.place("hub_" + k)[0]
            path(np.c_[hub[0] + r * np.cos(a), np.full(49, s * hub[1]), hub[2] + r * np.sin(a)], (90, 230, 90))
    R = Rotation.from_rotvec(p.c[:3]).as_matrix()
    up = R @ [0, 0, 1.0]  # horizon: directions at right angles to up
    if abs(up[1]) > 1e-3:
        m, F = p.middle(p.c), np.exp(p.c[6]) * p.w
        line = [[u, m[1] - (up[0] * (u - m[0]) + up[2] * F) / up[1]] for u in (0, p.size[0])]
        if abs(np.array(line)[:, 1]).max() < 10 * p.w:
            cv.polylines(im, [np.round(np.array(line) * f).astype(np.int32)], False, (255, 90, 255), t, cv.LINE_AA)
    q, _ = shoot(p.c, p, rig.seen(p))
    for (i, s), a_, b in zip(p.who, p.uv, q):
        A, B = tuple(int(v) for v in np.round(a_ * f)), tuple(int(v) for v in np.round(b * f))
        cv.line(im, A, B, (0, 0, 255), t, cv.LINE_AA)
        cv.drawMarker(im, A, (0, 0, 255), cv.MARKER_CROSS, 12 * t, t, cv.LINE_AA)
        cv.circle(im, B, 6 * t, (255, 255, 0), t, cv.LINE_AA)
        for col, d in (((0, 0, 0), t), ((255, 255, 255), 0)):
            cv.putText(im, rig.names[i], (B[0] + 8 * t + d, B[1] - 6 * t + d), 0, 0.42 * t, col, t, cv.LINE_AA)
    return im


def depth_support(rig, cameras):
    """Per landmark, count real rays on the same side. Symmetry is never another exposure."""
    rays, out = {}, {}
    for v, cam in cameras.items():
        eye = np.asarray(cam["matrix_world"])[:3, 3] * 1000
        for i, side in rig.photos[v].who:
            d = eye - rig.X[i] * [1, side or 1, 1]
            rays.setdefault((i, side), []).append(d / max(np.linalg.norm(d), 1e-9))
    for (i, side), group in rays.items():
        D = np.array(group)
        angle = float(np.degrees(np.arccos(np.clip(np.min(np.abs(D @ D.T)), 0, 1)))) if len(D) > 1 else 0.0
        name = rig.names[i] + " " + {-1: "left", 1: "right", 0: "middle"}[side]
        out[name] = dict(photos=len(D), crossing_deg=round(angle, 2), sigma_mm=rig.loose[i].round(1).tolist(),
                         estimated=len(D) < 2 or angle < 8.0)
    return out


def run(src, dst):
    spec = read(src)
    rig = Rig(spec, src.parent)
    issues = []
    done = rig.solve()
    lost = [v for v in rig.photos if v not in done]
    for v in lost:
        flag(issues, "TOO_FEW_POINTS", v, "This photo has no camera. Click at least five places that other photos show as well, spread over the car.", "FAIL")
    turned_ = swapped(rig)
    count = {v: len(rig.photos[v].who) for v in done}
    wrong = misread(rig, done)
    rig.together(done, 80, cov=True)
    held = {}
    errors = []
    solved = {i for v in done for i, _ in rig.photos[v].who}
    for v, i, s, uv in rig.held:
        if v in done:
            p = rig.photos[v]
            if i not in solved:
                flag(issues, "HOLD_UNOBSERVED", v, f"{rig.names[i]} has no fitted 3D point. Do not score a generic prior.", "REVIEW")
                continue
            predicted = shoot(p.c, p, (rig.X[i] * [1, s or 1, 1])[None])[0][0]
            error = float(np.linalg.norm(predicted - uv) / p.px)
            held.setdefault(v, []).append(error)
            errors.append(dict(view=v, point=rig.names[i], side=s, clicked=uv, expected=predicted.round(2).tolist(), px_per_1000=round(error, 2)))
            if error > 6:
                flag(issues, "HOLD_DISAGREES", v, f"Check held {rig.names[i]} against an independent view.", "REVIEW", px_per_1000=round(error, 2))
    views, cams = {}, {}
    body = np.vstack([rig.car.box() * [0.9, 0.9, 0.85] + [0, 0, 100], [[x, y, 0.45 * rig.car.H] for x in np.linspace(-0.45, 0.45, 5) * rig.car.L for y in (-0.45 * rig.car.W, 0.45 * rig.car.W)]])
    for v in done:
        p = rig.photos[v]
        e, c = rig.miss(p), p.c
        R = Rotation.from_rotvec(c[:3]).as_matrix()
        eye = -R.T @ c[3:6]
        # how much anything on the car may still be off in this photo
        q0 = shoot(c, p, body)[0]
        D = np.stack([(shoot(c + h, p, body)[0] - q0).ravel() / 1e-5 for h in np.eye(9) * 1e-5], 1)
        off = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", D, rig.cov[v], D), 0)).reshape(-1, 2)
        seen = np.maximum((q0 > -0.05 * p.w).all(1) & (q0 < np.array(p.size) + 0.05 * p.w).all(1), 0)
        unsure = float(np.median(np.linalg.norm(off, axis=1)[seen > 0] if seen.any() else np.linalg.norm(off, axis=1)) / p.px)
        lens = float(np.sqrt(max(rig.cov[v][6, 6], 0)) * 100)
        loo = left_out(rig, v)
        fov = float(np.degrees(2 * np.arctan(p.size[0] / 2 / (np.exp(c[6]) * p.w))))
        views[v] = dict(points=len(p.who), fits_px_per_1000=round(float(np.median(e)), 2), worst_px_per_1000=round(float(e.max()), 1), left_out_px_per_1000=round(loo, 2) if loo is not None else None,
                        held_px_per_1000=round(float(np.median(held[v])), 2) if v in held else None, unsure_px_per_1000=round(unsure, 1),
                        seen_from_deg=round(float(np.degrees(np.arctan2(eye[1], -eye[0])) % 360)), eye_height_mm=round(float(eye[2] * 1000)), distance_m=round(float(np.linalg.norm(eye)), 1),
                        lens_mm_on_full_frame=round(float(np.exp(c[6]) * 36)), lens_unsure_percent=round(lens, 1), width_of_view_deg=round(fov, 1), optical_centre_off_percent=(100 * c[7:9]).round(1).tolist())  # fmt: skip
        cams[v] = unpack(c, p.size)
        if p.hint.get("rims"):
            checks = {}
            for row, name, ring, box, sigma in rim_for(p):
                predicted = rim_box(c, p, rig.seen(p)[row], ring)
                miss = float(np.abs(predicted - box).max())
                checks[name] = dict(expected_px=predicted.round(2).tolist(), max_px=round(miss,2), sigma_px=sigma)
                if miss > 3*sigma:
                    flag(issues, "RIM_DISAGREES", v + " " + name, "Inspect steering angle, occlusion and the visible lip radius.", "REVIEW")
            if len(checks) != len(p.hint["rims"]):
                flag(issues, "RIM_UNUSED", v, "A hub was removed or swapped. Recheck rim and hub labels.", "REVIEW")
            views[v]["rim_checks"] = checks
        if p.meta is not None:
            views[v]["exif_prior_px"] = round(p.meta[0] * p.w, 1)
            views[v]["crop_range_px"] = (p.meta[1] * p.w).tolist()
        gone = sum(r["view"] == v for r in wrong)
        if v in turned_:
            flag(issues, "SIDES_SWAPPED", v, "Left and right of the car were exchanged in this photo, only then does it fit the others. Left is the driver's left, not the left of the picture. Correct the names in clicks.", "REVIEW")
        if views[v]["fits_px_per_1000"] > 6 or (loo or 0) > 14 or gone > count[v] / 4 and gone > 1:
            flag(issues, "CAMERA_BAD", v, "The clicks of this photo do not go together. Open aim-" + v + ".jpg: red is clicked, blue is where the car says it should be. Check names, sides and whether it is the same trim.", "FAIL", left_out=gone)
        elif unsure > 6 or lens > 12:
            flag(issues, "CAMERA_LOOSE", v, "Several lenses explain these clicks. Add points where the car is nearest and farthest, or far apart in height. A wheel on the other side helps most.", "REVIEW", unsure_px_per_1000=round(unsure, 1), lens_unsure_percent=round(lens, 1))
        if len(p.who) < 6:
            flag(issues, "FEW_POINTS", v, "With five points nothing checks this camera. Click three more.", "REVIEW")
        if max(abs(c[7:9])) > 0.06 and not p.hint.get("cropped"):
            flag(issues, "LOOKS_CROPPED", v, "The optical centre is not in the middle of the picture, as after cropping. Set cropped to true in views and run again.", "REVIEW")
    for r in wrong:
        flag(issues, "MISREAD", r["view"] + " " + r["point"], "Left out, it contradicts the rest. Look again near expected.", "REVIEW", clicked=r["clicked"], expected=r["expected"])
    X = {n: rig.X[i].round(1).tolist() for i, n in enumerate(rig.names)}
    out = sorted((float(np.abs((rig.X[i] - rig.mean[i]) / rig.sigma[i]).max()), n) for i, n in enumerate(rig.names) if not rig.vague[i])
    for s, n in out[::-1]:
        if s > 3.5:
            flag(issues, "ODD_PLACE", n, "This point ended far from where cars have it. Usually another corner was clicked under this name in one photo.", "REVIEW", at_mm=X[n])
    write(dst / "request.json", dict(cameras=cams, images={v: str((src.parent / spec["images"][v]).resolve()) for v in done}))
    # the start of trace.json: everything but the lines is there
    points = {}
    for i, n in enumerate(rig.names):
        clicks = {}
        for v in done:
            p = rig.photos[v]
            for (j, s), uv in zip(p.who, p.uv):
                if j == i:
                    clicks[v + " " + {-1: "left", 1: "right", 0: "middle"}[s]] = uv.round(2).tolist()
        if len(clicks) < 2 and n not in EXACT or not clicks:
            continue
        points[n] = dict(start_mm=X[n], clicks=clicks)
        if n in EXACT:
            m, s = rig.car.place(n)
            points[n]["known"] = {"x": [round(float(m[0]), 1), 2], "z": [round(float(m[2]), 1), round(float(s[2]), 1)]}
        elif rig.mid[i]:
            points[n]["known"] = {"y": [0, 2]}
    write(dst / "trace-start.json", dict(images={v: str((src.parent / spec["images"][v]).resolve()) for v in done}, cameras="request.json", points=points, lines={}, clicks={}))
    files = []
    for v in done:
        files.append(f"aim-{v}.jpg")
        cv.imencode(".jpg", draw(rig, rig.photos[v], issues), [1, 88])[1].tofile(str(dst / files[-1]))
    worst = sorted(done, key=lambda v: -(views[v]["left_out_px_per_1000"] if views[v]["left_out_px_per_1000"] is not None else 99))
    sensitivities = [row["left_out_px_per_1000"] for row in views.values() if row["left_out_px_per_1000"] is not None]
    report = dict(status=result(issues), scope="Camera and lens of every photo from named points. Good enough to start trace, not to judge shape", issues=issues, views=views, points_mm=X, misread=wrong,
                  brief=dict(photos=len(done), without_camera=lost, points=len(rig.names), median_px_per_1000=round(float(np.median([views[v]["fits_px_per_1000"] for v in done])), 2),
                             left_out_px_per_1000=round(float(np.median(sensitivities)), 2) if sensitivities else None, misread=len(wrong),
                             first=[f"{v}: {views[v]['left_out_px_per_1000']} px per 1000 left out" for v in worst[:3]], look_at=[f"aim-{v}.jpg" for v in worst[:3]], next="Fill lines and clicks into trace-start.json and run trace"))  # fmt: skip
    report["held_checks"] = errors
    report["depth_support"] = support = depth_support(rig, cams)
    report["brief"]["weak_depth"] = sum(s["estimated"] for s in support.values())
    if support and all(s["estimated"] for s in support.values()):
        flag(issues, "WEAK_BASELINE", "cameras", "Add an oblique view of the same landmarks from another direction.", "REVIEW")
        report["status"] = result(issues)
    report["left_out_basis"] = "Conditional camera refit with shared 3D points. Use held_checks for excluded observations."
    report["brief"]["held"] = len(errors)
    if errors:
        report["brief"]["held_worst_px_per_1000"] = max(r["px_per_1000"] for r in errors)
    if issues:
        report["brief"]["next"] = "Check the flagged photos and weak depths before using the camera solution."
    write(dst / "report.json", report)
    return report
