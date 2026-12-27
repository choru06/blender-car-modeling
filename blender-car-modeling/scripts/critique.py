"""The loop that runs after every change, whatever was changed: the car is looked at again from the solved viewpoint of every photo,
and what is most wrong comes out first. Big things before small ones: outline, large sheets, lines, then parts.

A stage is only open when the one before it holds. Nothing here says finished as long as one stage does not."""

from collections import defaultdict
import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree
import bite
import crooked
import edit
import fairing
import ledger
import view_evidence as evidence
import shell_net as net
from quality import check, file_id, read, write
from tracer import pack, shoot

# what a stage has to reach. mm on the car, grey levels for light
PASS = dict(size_percent=0.8, outline_mm=8.0, outline_worst_mm=20.0, sheet=14.0, line_mm=5.0, wander_mm=1.0, missing_mm=120.0, crease_deg=6.0, parts=16.0)
STAGES = ("outline", "sheets", "lines", "parts")
ZONES = dict(roof="Roof* Spoil* Rail*", bonnet="Hood*", screen="Screen PillarA Cowl*", nose="Nose* Brow* Frame* Guard? Grille Slot Lip* Fog Lamp Corner Clad* Low*", tail="Gate* Tail* Block Band* Recess Plate Shelf Ledge* GuardR* Mesh Ref* RearGlass", side="Door* Fender* Haunch Spear* Quarter* Fuel* Win* Glass? Side* Frame? Strip* Rocker Bevel* CStrip")


def fine_skin(folder, levels=2, step=35.0):
    """The finished skin, fine enough to carry light. A draft of a few large squares is divided more often, or its panels have too few points to be judged"""
    if (folder / "finished.npz").exists():  # the metal itself, rolls and all
        with np.load(folder / "finished.npz", allow_pickle=False) as z:
            sheet = z["kind"] < 3  # lips and flanges are seen too, against the light they are the outline
            used, q = np.unique(z["quads"][sheet], return_inverse=True)
            return z["points"][used].astype(float), q.reshape(-1, 4), np.array([str(o).split("~")[0].split(".")[0] for o in z["panel"][sheet]])
    with np.load(folder / "plan.npz") as z:
        V, q, owner = z["control"], z["quads"], np.array([str(o).split("~")[0].split(".")[0] for o in z["owner"]])
        at = {tuple(sorted(map(int, e))): float(w) ** 2 * 10 for e, w in zip(z["sharp"], z["strength"])} | {(int(v),): float(s) for v, s in zip(z["pin"], z["pin_steps"])}
    n = len(V)
    wide = float(np.median(np.linalg.norm(V[q] - V[np.roll(q, -1, 1)], axis=2)))
    while levels < 5 and wide / 2**levels > step and len(q) * 4 ** (levels + 1) < 150000:
        levels += 1
    for _ in range(levels):
        M, q, at, *_e = fairing.subdivide(q, n, at)
        V, n, owner = M @ V, M.shape[0], np.repeat(owner, 4)
    return V, q, owner


def zone_of(panel, table):
    from fnmatch import fnmatchcase

    return next((z for z, pats in table.items() if any(fnmatchcase(panel, p) for p in pats.split())), "side")


def named(table, X, N, q, owner):
    """Panels whose names say nothing get their zone from where they lie and which way they face. The front of the car is at -x"""
    from fnmatch import fnmatchcase

    table = dict(table)
    low, high, top = X[:, 0].min(), X[:, 0].max(), X[:, 2].max()
    for p in sorted(set(owner)):
        if any(fnmatchcase(p, k) for pats in table.values() for k in pats.split()):
            continue
        v = np.unique(q[owner == p])
        nx, ny, nz = np.abs(N[v]).mean(0)
        front, z = X[v, 0].mean() < (low + high) / 2, X[v, 2].mean() / top
        if nz > 0.75:
            zone = "roof" if z > 0.75 else "bonnet" if front else "tail"
        elif nx > ny:
            zone = ("screen" if z > 0.65 else "nose") if front else "tail"
        else:
            zone = "side"
        table[zone] = (table.get(zone, "") + " " + p).strip()
    return table


def mean(rows, key, weight, digits=2):
    """Weighted mean over the rows that have a value, None when there are none"""
    rows = [(key(r), r[weight]) for r in rows if key(r) is not None]
    return round(float(np.average([a for a, _ in rows], weights=[b for _, b in rows])), digits) if rows else None


class Eye:
    """One photo, the car in it, and the same picture of the model"""

    def __init__(self, name, cam, photo, X, q, owner, want=1000):
        self.name, self.cam, self.photo = name, cam, photo
        self.size = (cam["width"], cam["height"])
        self.c = pack(cam)
        M = np.asarray(cam["matrix_world"], float)
        self.eye = M[:3, 3] * 1000
        uv = shoot(self.c, self.size, X)
        lo, hi = np.maximum(uv.min(0) - 0.04 * np.ptp(uv, 0), 0), np.minimum(uv.max(0) + 0.04 * np.ptp(uv, 0), self.size)
        self.box = [int(lo[0]), int(lo[1]), int(np.ceil(hi[0])), int(np.ceil(hi[1]))]
        self.k = float(np.clip(want / max(hi - lo), 0.2, 1.6))  # the car itself fills the picture, not the car park
        far = np.linalg.norm(X.mean(0) - self.eye)
        self.mm = far / cam["f_px"]  # mm per photo pixel
        W, H = int(self.size[0] * self.k), int(self.size[1] * self.k)
        self.shape = (H, W)
        # which panel each pixel shows
        self.tri = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        self.of = np.r_[owner, owner]
        from wire import Body

        self.body = Body(X, self.tri)
        self.ids = self.body.seen(self.c, self.size, self.k)

    def crop(self, im, pad=0):
        x0, y0, x1, y1 = [int(round(t * self.k)) for t in self.box]
        return im[max(0, y0 - pad) : y1 + pad, max(0, x0 - pad) : x1 + pad]


def car_in(photo, mask):
    """The car in the photo, found from where the model says it is. Only the border is open"""
    a = max(5, int(0.012 * max(mask.shape)))
    b = max(9, int(0.030 * max(mask.shape)))
    disc = lambda r: cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    sure, maybe = cv.erode(mask, disc(a)), cv.dilate(mask, disc(b))
    g = np.where(sure > 0, cv.GC_FGD, np.where(maybe > 0, np.where(mask > 0, cv.GC_PR_FGD, cv.GC_PR_BGD), cv.GC_BGD)).astype(np.uint8)
    cv.setRNGSeed(1)
    try:
        cv.grabCut(photo, g, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv.GC_INIT_WITH_MASK)
    except cv.error:
        return None
    m = np.isin(g, (cv.GC_FGD, cv.GC_PR_FGD)).astype(np.uint8)
    m = cv.morphologyEx(m, cv.MORPH_OPEN, disc(2))
    return cv.morphologyEx(m, cv.MORPH_CLOSE, disc(2))


def rim(mask):
    c, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    return max(c, key=len)[:, 0].astype(float) if c else np.zeros((0, 2))


def outline(eye, m, photo, X, table, known=None):
    """How far the outline of the model lies outside (+) or inside (-) the outline of the car, by zone, in mm"""
    m = max_part(m)
    f = known if known is not None else car_in(photo, m)
    if f is None:
        return [], None
    f = max_part(f)
    P, Q = rim(m), rim(f)
    grey = cv.GaussianBlur(cv.cvtColor(photo, cv.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
    g = np.hypot(cv.Sobel(grey, cv.CV_32F, 1, 0), cv.Sobel(grey, cv.CV_32F, 0, 1))
    if not len(P) or not len(Q):
        return [], f
    d, i = cKDTree(Q).query(P)
    x, y = Q[i].astype(int).T
    clear = g[np.clip(y, 0, g.shape[0] - 1), np.clip(x, 0, g.shape[1] - 1)] > 25  # the photo really shows an edge there
    inside = f[np.clip(P[:, 1].astype(int), 0, f.shape[0] - 1), np.clip(P[:, 0].astype(int), 0, f.shape[1] - 1)] > 0
    uv = shoot(eye.c, eye.size, X) * eye.k
    far, j = cKDTree(uv).query(P)
    mm = np.where(inside, -d, d) * eye.mm / eye.k
    ok = clear & (far < 14) & (X[j, 2] > 330) & (np.abs(mm) < 70)  # tyres, shadow, ground and what is bolted on do not count
    rows = []
    zone = np.array([zone_of(p, table) for p in eye.at_vertex[j]])
    for z in sorted(set(zone[ok])):
        w = ok & (zone == z)
        if w.sum() < 25:
            continue
        k = np.flatnonzero(w)
        bad = k[np.argmax(np.abs(mm[k]))]
        # the longest stretch that is off, not one stray pixel
        s = cv.blur(np.where(w, mm, 0).astype(np.float32).reshape(1, -1), (25, 1))[0]
        bad = k[np.argmax(np.abs(s[k]))]
        rows.append(dict(zone=z, view=eye.name, typical_mm=round(float(np.median(np.abs(mm[k]))), 1), worst_mm=round(float(s[bad]), 1), at_mm=X[j[bad]].round().astype(int).tolist(), at_px=(P[bad] / eye.k).round(1).tolist(), share=int(w.sum())))
    return rows, f


def in_its_light(eye, X, q, N, vert, paint):
    """The model as this photo would show it: the light is read off the photo itself, so whatever still looks different is shape.
    Everything that is not paint gets the middle colour the photo has there"""
    from sheen import Paint, light, mirrored

    ids, H, W = eye.ids, *eye.shape
    out = np.full((H, W, 3), 58, np.float32)
    seen = ids >= 0
    t = eye.tri[ids[seen]]
    uv = shoot(eye.c, eye.size, X) * eye.k
    y, x = np.nonzero(seen)
    a, b, c = uv[t[:, 0]], uv[t[:, 1]], uv[t[:, 2]]
    d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    d = np.where(np.abs(d) < 1e-6, 1e-6, d)
    u = np.clip(((b[:, 1] - c[:, 1]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (y - c[:, 1])) / d, 0, 1)
    v = np.clip(((c[:, 1] - a[:, 1]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (y - c[:, 1])) / d, 0, 1)
    w = np.clip(1 - u - v, 0, 1)
    s = (u + v + w)[:, None]
    n = (N[t[:, 0]] * u[:, None] + N[t[:, 1]] * v[:, None] + N[t[:, 2]] * w[:, None]) / s
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-9
    P = (X[t[:, 0]] * u[:, None] + X[t[:, 1]] * v[:, None] + X[t[:, 2]] * w[:, None]) / s
    name = eye.of[ids[seen]]
    coat = np.isin(name, list(paint))
    pic = np.zeros((len(t), 3), np.float32)
    photo = eye.small[seen].astype(np.float32)
    lit = None
    p = Paint(eye.name, eye.photo, eye.c, eye.size, X, q, np.isin(vert, list(paint)))
    if len(p.at) >= 400:
        p.fit(X, N)
        lit = p
        e = P[coat] - eye.eye
        e /= np.linalg.norm(e, axis=1)[:, None]
        m = n[coat]
        g = np.clip(light(mirrored(e, m), m) @ p.co, 0, 255)
        grey = photo[coat] @ [0.114, 0.587, 0.299]
        tint = np.median(photo[coat] / np.maximum(grey, 20)[:, None], 0)
        pic[coat] = np.clip(g[:, None] * tint, 0, 255)
    elif coat.any():  # too little paint in this photo to read its light: the middle colour, not black
        pic[coat] = np.median(photo[coat], 0)
    for k in set(name[~coat]):
        i = (name == k) & ~coat
        pic[i] = np.median(photo[i], 0) if i.sum() > 20 else 40
    out[seen] = pic
    # joints between panels as thin dark lines
    num = {k: i for i, k in enumerate(sorted(set(eye.of)))}
    lab = np.full((H, W), -1, np.int32)
    lab[seen] = [num[k] for k in name]
    return out.astype(np.uint8), lit


def max_part(m):
    n, lab, st, _ = cv.connectedComponentsWithStats(m)
    return (lab == 1 + int(np.argmax(st[1:, cv.CC_STAT_AREA]))).astype(np.uint8) if n > 1 else m


def mask_ids(dst):
    """Hashes of actual mask files written for this result."""
    return {p.stem: file_id(p) for p in (dst / "masks").glob("*.png") if p.is_file()}


def sheets(eyes, X, q, owner, paint):
    """Light on the big sheets: one calm lighting is fitted to each photo, what is left over is the shape"""
    out = defaultdict(list)
    vert = np.empty(len(X), object)
    vert[q.ravel()] = np.repeat(owner, 4)
    for e in eyes:
        # The identical fit for the comparison picture already includes the residuals.
        p = e.lit
        if p is None:
            continue
        o = vert[p.at]
        for n in set(o):
            w = o == n
            if w.sum() > 40:
                r = np.minimum(np.abs(p.r[w]), 60)
                out[n].append((float(np.sqrt(np.mean(r**2))), e.name, X[p.at[w][int(np.argmax(np.convolve(r, np.ones(9) / 9, "same")))]], int(w.sum())))
    rows = []
    for n, r in out.items():
        r.sort(key=lambda x: x[0])
        mid = r[len(r) // 2]  # one photo full of trees does not judge a panel
        rows.append(dict(panel=n, off=round(mid[0], 1), view=r[-1][1], at_mm=r[-1][2].round().astype(int).tolist(), photos=len(r), weight=mid[3]))
    return sorted(rows, key=lambda r: -r["off"] * np.sqrt(r["weight"]))


def lines(eyes, folder, major):
    """Every line against the edges in the photos, and against its own calm rule"""
    with np.load(folder / "plan.npz") as z:
        runs = crooked.runs(z)
        wander = {r["line"]: r["off_mm"] for r in crooked.measure(z)}
    from snap import View  # noqa: F401  (the same edge pictures as everywhere)

    rows = []
    look = []
    for e in eyes:
        g = cv.GaussianBlur(cv.cvtColor(e.photo, cv.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.2)
        look.append(g)
    for n, ss in runs.items():
        if n.startswith(("F_", "C_")) or not ss:
            continue
        X = max(ss, key=lambda s: edit.measure(s)[-1])
        if edit.measure(X)[-1] < 80:
            continue
        got = []
        for e, g in zip(eyes, look):
            for side in (1, -1):
                Y = X * [1, side, 1]
                if side < 0 and abs(X[:, 1]).max() < 1:
                    continue
                off = beside(e, g, Y)
                if off is not None:
                    got.append((off, e.name, side))
        if got:
            got.sort(key=lambda x: abs(x[0]))
            mid = got[len(got) // 2]
            rows.append(dict(line=n, off_mm=round(mid[0], 1), view=mid[1], photos=len({g[1] for g in got}), wander_mm=wander.get(n, 0.0), mm=round(float(edit.measure(X)[-1])), at_mm=X[len(X) // 2].round().astype(int).tolist()))
        else:
            rows.append(dict(line=n, off_mm=None, view=None, photos=0, wander_mm=wander.get(n, 0.0), mm=round(float(edit.measure(X)[-1])), at_mm=X[len(X) // 2].round().astype(int).tolist()))
    return sorted(rows, key=lambda r: -max(abs(r["off_mm"] or 0) - 2, 2 * r["wander_mm"]) * np.sqrt(r["mm"]))


def creases(eyes, folder, body, X, N, vert, paint):
    """How hard the character lines break the light, photo against model. A line in the right place that turns too little is what makes a car look bland"""
    with np.load(folder / "plan.npz") as z:
        runs = crooked.runs(z)
    names = [r["line"] for r in body.get("character_lines", []) if r.get("kind") in ("bevel", "soft crease", "none") and r["line"] in runs and not r["line"].startswith("F_")]
    rows = [r for r in bite.measure(eyes, runs, X, N, vert, paint, names) if r["photos"]]
    for r in rows:
        r["sure"] = bool(r["photos"] >= 4 and r["unsure_deg"] < 3.5 and abs(r["lacks_deg"]) > 1.5 * r["unsure_deg"])
        r["at_mm"] = (runs[r["line"]][0][len(runs[r["line"]][0]) // 2]).round().astype(int).tolist()
    return sorted(rows, key=lambda r: -abs(r["lacks_deg"]) * r["sure"])


def beside(e, g, X, reach=24.0):
    """Median distance from a line to the strongest edge beside it, in mm. None where the photo does not show the line"""
    s = edit.measure(X)
    Y = np.stack([np.interp(np.linspace(0, s[-1], 60), s, c) for c in X.T], 1)
    p = shoot(e.c, e.size, Y)
    t = np.gradient(p, axis=0)
    size = np.linalg.norm(t, axis=1)
    if size.sum() < 25:
        return None
    t /= size[:, None] + 1e-9
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    i = (p * e.k).round().astype(int)
    ok = (i >= 2).all(1) & (i[:, 0] < e.ids.shape[1] - 2) & (i[:, 1] < e.ids.shape[0] - 2)
    d = np.linalg.norm(Y - e.eye, axis=1)
    front = np.full(len(Y), 1e9)
    for a in (-2, 0, 2):
        for b in (-2, 0, 2):
            j = np.clip(i + [a, b], 0, np.array(e.ids.shape[::-1]) - 1)
            f = e.ids[j[:, 1], j[:, 0]]
            z = np.where(f >= 0, np.linalg.norm(e.mid[np.maximum(f, 0)] - e.eye, axis=1), 1e9)
            front = np.minimum(front, z)
    ok &= d < front + 40
    if ok.sum() < 20:
        return None
    r = max(4, int(np.ceil(reach / e.mm)))
    u = np.arange(-r - 1, r + 2)
    q = p[ok][:, None] + n[ok][:, None] * u[None, :, None]
    prof = cv.remap(g, q[..., 0].astype(np.float32), q[..., 1].astype(np.float32), cv.INTER_LINEAR)
    # a joint is a dark or bright line, a border is a step. Whatever is there along most of the line wins
    step = np.abs(prof[:, 2:] - prof[:, :-2])
    ridge = np.abs(prof[:, 2:] + prof[:, :-2] - 2 * prof[:, 1:-1])
    v = np.maximum(step, 1.5 * ridge)
    v = np.minimum(v, 40)
    mean = cv.GaussianBlur(np.median(v, 0).astype(np.float32).reshape(1, -1), (0, 0), 0.8)[0]
    if mean.max() < 5:
        return None
    at = np.arange(-r, r + 1)
    k = int(np.argmax(mean * np.exp(-((at * e.mm / 18.0) ** 2) / 2)))
    return float(at[k] * e.mm)


def tones(eyes, table, skip=()):
    """Everything that is not paint: does the model show dark where the photo is dark. Coarse on purpose, words and lights in the photo do not matter"""
    rows = []
    for e in eyes:
        a = cv.GaussianBlur(cv.cvtColor(e.small, cv.COLOR_BGR2LAB).astype(np.float32), (0, 0), 3.0)
        b = cv.GaussianBlur(cv.cvtColor(e.full[..., :3], cv.COLOR_BGR2LAB).astype(np.float32), (0, 0), 3.0)
        m = (e.ids >= 0) & (e.full[..., 3] > 200)
        if m.sum() < 500:
            continue
        x, y = b[..., 0][m], a[..., 0][m]
        k = np.polyfit(np.percentile(x, np.arange(5, 96, 5)), np.percentile(y, np.arange(5, 96, 5)), 1)
        d = np.abs(np.polyval(k, b[..., 0]) - a[..., 0]) * 100 / 255
        col = np.hypot(a[..., 1] - b[..., 1], a[..., 2] - b[..., 2])
        name = e.of[np.maximum(e.ids, 0)]
        for p in set(name[m]):
            w = m & (name == p)
            if w.sum() > 150:
                y_, x_ = np.nonzero(w)
                rows.append((p, float(np.mean(np.minimum(d[w] + 0.3 * col[w], 60))), e.name, (np.array([x_.mean(), y_.mean()]) / e.k).round(1).tolist(), int(w.sum())))
    out = defaultdict(list)
    for r in rows:
        out[r[0]].append(r)
    res = []
    for p, r in out.items():
        r.sort(key=lambda x: x[1])
        mid = r[len(r) // 2]
        res.append(dict(panel=p, off=round(mid[1], 1), view=r[-1][2], at_px=r[-1][3], photos=len(r), weight=mid[4]))
    return sorted(res, key=lambda r: -r["off"] * np.sqrt(r["weight"]))


def beside_each_other(e, at, half, mark, title):
    """The same cut-out of photo and model"""
    x, y = np.asarray(at) * e.k
    h = int(half * e.k)
    out = []
    for im in (e.small, e.over):
        p = cv.copyMakeBorder(im, h, h, h, h, cv.BORDER_CONSTANT)
        c = p[int(y) : int(y) + 2 * h, int(x) : int(x) + 2 * h]
        c = cv.resize(c, (360, 360), interpolation=cv.INTER_CUBIC)
        if mark:
            cv.circle(c, (180, 180), 26, (0, 200, 255), 1, cv.LINE_AA)
        out.append(c)
    r = np.hstack(out)
    cv.rectangle(r, (0, 0), (720, 20), (0, 0, 0), -1)
    cv.putText(r, title, (4, 14), 0, 0.42, (255, 255, 255), 1, cv.LINE_AA)
    return r


def explained(e):
    """What the finished picture of the model shows as an edge is there, line or part"""
    a = e.full[..., 3:].astype(np.float32) / 255
    g = cv.GaussianBlur(cv.cvtColor((e.full[..., :3] * a + 110 * (1 - a)).astype(np.uint8), cv.COLOR_BGR2GRAY), (0, 0), 1.0)
    r = max(2, int(14 * e.k / e.mm))
    return cv.dilate(cv.Canny(g, 40, 90), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0


def verdict(score, old, limit):
    """Did this round help? Measured against what each number has to reach, so 1 mm of outline and 1 grey level do not get mixed up"""
    ask = dict(outline_mm=limit["outline_mm"], sheets=limit["sheet"], lines_mm=limit["line_mm"], wander_mm=limit["wander_mm"], missing_m=1.0, crease_deg=limit["crease_deg"], parts=limit["parts"])
    step = {k: (score[k] - old[k]) / ask[k] for k in ask if score.get(k) is not None and old.get(k) is not None}
    if not step:
        return None
    worse = [k for k, v in step.items() if v > 0.08]
    total = sum(step.values())
    return dict(keep=bool(total < -0.005 and not worse), total=round(total, 3), worse=worse, say="keep" if total < -0.005 and not worse else "undo" if total >= -0.005 else "better in sum but worse in " + ", ".join(worse) + ": look before keeping")


def run(src, dst, background):
    spec = read(src)
    ok = {"true_mm", "car", "body", "cameras", "images", "views", "zones", "paint", "before", "limits", "major", "samples"}
    check(not set(spec) - ok, "critique.json holds car, body, cameras, images, and if needed views, zones, paint, before, limits, major, samples, true_mm")
    base = src.parent
    folder = (base / spec["body"]).resolve(strict=True)
    cams = read((base / spec["cameras"]).resolve(strict=True))
    cams = cams.get("cameras", cams)
    images, at = spec["images"], base
    if isinstance(images, str):
        at = (base / images).resolve(strict=True).parent
        images = read(base / images)
        images = images.get("images", images)
    limit = {**PASS, **(spec.get("limits") or {})}
    check(set(limit) == set(PASS) and all(np.isfinite(v) and v > 0 for v in limit.values()), "Use known positive critique limits")
    photos, test, issues = evidence.collect(spec, images, at, cams, limit)
    if issues:
        return evidence.blocked(dst, test, issues, spec.get("before"))
    prior = read(base / spec["before"]) if spec.get("before") else None
    changed = evidence.changes(prior, test) if prior is not None else []
    X, q, owner = fine_skin(folder)
    vert = np.empty(len(X), object)
    vert[q.ravel()] = np.repeat(owner, 4)
    N = net.normals(X, q)
    table = named({**ZONES, **(spec.get("zones") or {})}, X, N, q, owner)
    eyes = []
    for v, im in photos.items():
        e = Eye(v, cams[v], im, X, q, owner)
        e.at_vertex, e.mid = vert, X[e.tri].mean(1)
        e.small = cv.resize(im, e.shape[::-1], interpolation=cv.INTER_AREA if e.k < 1 else cv.INTER_CUBIC)
        eyes.append(e)
    body = read(folder / "report.json")
    check(not body.get("brief", {}).get("cage_only"), "critique needs a full live run. The preview has no evaluated skin.")
    paint = set(spec["paint"]) if spec.get("paint") else {n for p in body.get("parts", []) if p["material"] == "paint" for n in p["panels"]}
    old = (base / spec["before"]).resolve(strict=True).parent if prior is not None and not changed else None
    if spec.get("car"):  # the finished picture with parts and materials. Slow, so only when the parts are looked at
        ask = dst / "cameras.json"
        write(ask, dict(cameras={e.name: dict(e.cam, k=e.k, box=e.box) for e in eyes}, samples=spec.get("samples", 10)))
        background("critique_build.py", [(base / spec["car"]).resolve(strict=True), ask, dst], None)
    shapes, sheet = [], []
    (dst / "masks").mkdir()
    for e in eyes:
        e.model, e.lit = in_its_light(e, X, q, N, vert, paint)
        e.solid = (e.ids >= 0).astype(np.uint8)
        if spec.get("car"):
            m = cv.imread(str(dst / f"model-{e.name}.png"), cv.IMREAD_UNCHANGED)
            check(m is not None, "critique: no picture for " + e.name)
            e.full = cv.resize(m, e.shape[::-1]) if m.shape[:2] != e.shape else m
        known = None
        if old:
            path = old / "masks" / f"{e.name}.png"
            if path.is_file() and prior.get("mask_ids", {}).get(e.name) == file_id(path):
                mask = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
                if mask is not None:
                    known = (cv.resize(mask, e.shape[::-1], interpolation=cv.INTER_NEAREST) > 127).astype(np.uint8)
            if known is None:
                changed.append(f"missing or changed reference mask {e.name}")
        rows, f = outline(e, e.solid, e.small, X, table, known)
        if f is not None:
            cv.imwrite(str(dst / "masks" / f"{e.name}.png"), f * 255)
        shapes += rows
        e.over = e.model
        line = e.small.copy()
        cv.drawContours(line, cv.findContours(e.solid, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0], -1, (0, 0, 255), 1, cv.LINE_AA)
        if f is not None:
            cv.drawContours(line, cv.findContours(f, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0], -1, (0, 220, 0), 1, cv.LINE_AA)
        row = [e.crop(e.small), e.crop(e.over), e.crop(line)]
        if spec.get("car"):
            a = e.full[..., 3:].astype(np.float32) / 255
            row.insert(2, e.crop((e.full[..., :3] * a + 58 * (1 - a)).astype(np.uint8)))
        sheet.append(np.hstack([cv.resize(r, (640, int(640 * r.shape[0] / r.shape[1]))) for r in row]))
    cv.imwrite(str(dst / "views.jpg"), np.vstack(sheet), [cv.IMWRITE_JPEG_QUALITY, 88])
    # by zone over all photos: a zone is off when more than one photo says so
    by = defaultdict(list)
    for r in shapes:
        by[r["zone"]].append(r)
    zones = []
    for z, r in by.items():
        r.sort(key=lambda x: -abs(x["worst_mm"]))
        peak = r[1] if len(r) > 2 else r[0]
        zones.append(dict(zone=z, typical_mm=round(float(np.median([x["typical_mm"] for x in r])), 1),
                          worst_mm=peak["worst_mm"], view=peak["view"], at_mm=peak["at_mm"], at_px=peak["at_px"], photos=len(r)))
    zones.sort(key=lambda r: -max(r["typical_mm"], abs(r["worst_mm"]) / 2.5))
    light_ = sheets(eyes, X, q, owner, paint)
    strokes = lines(eyes, folder, spec.get("major"))
    turns = creases(eyes, folder, body, X, N, vert, paint)
    have = {n: np.asarray(p, float) for n, p in read(folder / "used.json").items() if not n.startswith(("F_", "C_"))}
    have |= {"detail " + n: np.asarray(p["points_mm"], float) for n, p in read(folder / "details.json").items()} if (folder / "details.json").exists() else {}
    solid = {n for p in body.get("parts", []) if p["material"] in ledger.SOLID for n in p["panels"]}
    kept, wandered = ledger.book(eyes, have, solid, {e.name: explained(e) for e in eyes} if spec.get("car") else None)
    ledger.show(eyes, kept, dst / "missing.jpg")
    missing = [dict(panel=r["panel"], mm=round(r["mm"]), seen_in=r["seen_in"], view=r["view"], at_mm=r["points_mm"][len(r["points_mm"]) // 2].round().astype(int).tolist(), at_px=r["px"].mean(0).round(1).tolist(), points_mm=r["points_mm"][:: max(1, len(r["points_mm"]) // 16)].round(1).tolist()) for r in kept]
    tone = [t for t in tones(eyes, table) if t["panel"] not in paint] if spec.get("car") else []
    bad = dict(
        outline=[z for z in zones if z["typical_mm"] > limit["outline_mm"] or abs(z["worst_mm"]) > limit["outline_worst_mm"]],
        sheets=[r for r in light_ if r["off"] > limit["sheet"]],
        lines=[r for r in missing if r["mm"] >= limit["missing_mm"] and len(r["seen_in"]) > 2] + [r for r in strokes if abs(r["off_mm"] or 0) > limit["line_mm"] or r["wander_mm"] > limit["wander_mm"]] + [r for r in turns if r["sure"] and abs(r["lacks_deg"]) > limit["crease_deg"]],
        parts=[r for r in tone if r["off"] > limit["parts"]],
    )
    score = dict(outline_mm=round(float(np.average([z["typical_mm"] for z in zones])), 2) if zones else None, sheets=round(float(np.average([r["off"] for r in light_], weights=[r["weight"] for r in light_])), 2) if light_ else None,
                 lines_mm=mean(strokes, lambda r: None if r["off_mm"] is None else abs(r["off_mm"]), "mm"), wander_mm=mean(strokes, lambda r: r["wander_mm"], "mm"), missing_m=round(sum(r["mm"] for r in missing if len(r["seen_in"]) > 2) / 1000, 2), crease_deg=round(float(np.average([min(abs(r["lacks_deg"]), 30) for r in turns if r["photos"] >= 4 and r["unsure_deg"] < 3.5], weights=[r["mm"] for r in turns if r["photos"] >= 4 and r["unsure_deg"] < 3.5])), 1) if any(r["photos"] >= 4 and r["unsure_deg"] < 3.5 for r in turns) else None, parts=round(float(np.average([r["off"] for r in tone], weights=[r["weight"] for r in tone])), 2) if tone else None)  # fmt: skip
    # the first thing anybody can check with a data sheet
    size = {k: round(float(np.ptp(X[:, i]))) if k != "height" else round(float(X[:, 2].max())) for i, k in enumerate(("length", "width", "height"))}
    told = spec.get("true_mm") or {}
    check(set(told) <= set(size), "critique: true_mm holds length, width (without mirrors) and height")
    sizes = {k: dict(model_mm=size[k], true_mm=v, off_percent=round(100 * (size[k] / v - 1), 2)) for k, v in told.items()}
    bad["outline"] = [dict(zone="whole car, " + k, typical_mm=abs(r["model_mm"] - r["true_mm"]), worst_mm=float(r["model_mm"] - r["true_mm"]), view=None, at_mm=[0, 850, 800]) for k, r in sizes.items() if abs(r["off_percent"]) > limit["size_percent"]] + bad["outline"]
    unseen = evidence.coverage(shapes, light_, strokes, tone, photos, bool(spec.get("car")), spec.get("major"))
    stage = next((s for s in STAGES if bad[s] or s in unseen), None)
    eye = {e.name: e for e in eyes}
    todo, crops = [], []
    px = lambda e, p: shoot(e.c, e.size, np.array([p], float))[0]
    for s in STAGES:  # everything is listed, but the work is on the first stage that does not hold
        if s in unseen and not bad[s]:
            todo.append(dict(stage=s, where=s, what=unseen[s], view=None, at_mm=None))
        for r in bad[s][: 8 if s == stage else 3]:
            what = r.get("zone") or r.get("panel") or r.get("line")
            words = {"outline": lambda: f"outline {r['worst_mm']:+.0f} mm (+ too big)", "sheets": lambda: f"shape does not explain the light, {r['off']:.0f} grey levels", "lines": lambda: f"turns {r['model_deg']:.0f} deg, the photos ask for {r['model_deg'] + r['lacks_deg']:.0f}" if "lacks_deg" in r else f"nobody drew this edge, {r['mm']} mm long, in {len(r['seen_in'])} photos" if "seen_in" in r else f"{r['off_mm'] or 0:+.0f} mm off the edge, wanders {r['wander_mm']:.1f} mm", "parts": lambda: f"tone off by {r['off']:.0f}"}[s]()
            todo.append(dict(stage=s, where=what, what=words, view=r.get("view"), at_mm=r.get("at_mm")))
            e = eye.get(r.get("view")) or eyes[0]
            p = r.get("at_px")
            if p is None:
                P = np.array(r["at_mm"], float)
                near = min((P, P * [1, -1, 1]), key=lambda Q: np.linalg.norm(Q - e.eye))
                p = px(e, near)
            crops.append(beside_each_other(e, p, 330 / e.mm, True, f"{len(todo)} {s}: {what}  {words}  [{e.name}] photo | model"))
    if crops:
        if len(crops) % 2:
            crops.append(np.zeros_like(crops[0]))
        cv.imwrite(str(dst / "next.jpg"), np.vstack([np.hstack(crops[i : i + 2]) for i in range(0, len(crops), 2)]), [cv.IMWRITE_JPEG_QUALITY, 88])
    change, judged = {}, None
    if prior is not None:
        changed.extend(evidence.lost_metrics(prior, score))
        if changed or "score" not in prior:
            judged = evidence.incomparable(changed or ["previous score missing"])
        else:
            old = prior["score"]
            judged = verdict(score, old, limit)
            change = {k: round(v - old[k], 2) for k, v in score.items() if v is not None and old.get(k) is not None}
            if judged and judged["keep"]:
                earlier = prior.get("stage")
                if stage and earlier in (*STAGES, "all hold") and STAGES.index(stage) < (*STAGES, "all hold").index(earlier):
                    judged.update(keep=False, say="undo", reopened=stage)
    report = dict(status="REVIEW" if stage else "PASS", scope="The model against every photo from the same viewpoint", finished=not stage, stage=stage or "all hold", score=score, change=change, verdict=judged, size=sizes, missing=missing, reflections=wandered, todo=todo,
                  outline=zones, sheets=light_, lines=strokes, creases=turns, parts=tone, limits=limit, issues=[dict(code="STAGE_" + s.upper(), severity="review", where=", ".join(str(r.get("zone") or r.get("panel") or r.get("line")) for r in bad[s][:10]), why=f"{len(bad[s])} places do not hold") for s in STAGES if bad[s]],
                  brief=dict(finished=not stage, stage=stage or "all hold", score=score, change=change, verdict=judged, first=[f"{t['where']}: {t['what']}" for t in todo[:5]], look_at=[f for f in ("next.jpg", "missing.jpg", "views.jpg") if (dst / f).is_file()]))  # fmt: skip
    report.update(evidence=test, mask_ids=mask_ids(dst),
                  outline_by_view=shapes, unmeasured=unseen, body_pending=body.get("missing", []))
    for s, why in unseen.items():
        report["issues"].append(dict(code="UNCHECKED_" + s.upper(), severity="REVIEW", where=s, action=why))
    if judged and judged["say"] == "not comparable":
        report["issues"].append(dict(code="COMPARISON_CHANGED", severity="REVIEW", where="before", action="Establish a new baseline on the same views."))
    if body.get("missing") or body.get("issues") or body.get("brief", {}).get("finished") is False:
        report["issues"].append(dict(code="BODY_PENDING", severity="REVIEW", where="body", action="Resolve the live report before delivery."))
    if report["issues"]:
        report["status"] = "REVIEW"
        report["finished"] = report["brief"]["finished"] = False
        if not stage:
            report["stage"] = report["brief"]["stage"] = "review"
            report["brief"]["first"] = [i["action"] for i in report["issues"][:3]]
    write(dst / "report.json", report)
    return report
