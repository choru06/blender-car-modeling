"""Is it really there? Every line of the plan is called as a statement about the real car, and the photos answer.

For a joint the photo has to show a dark line, and how much light is missing says how wide it is, even where it is narrower than a pixel: the light that is
missing does not change when a picture is unsharp, only its width on the picture does. Astronomers weigh spectral lines this way (equivalent width).
The profile is taken on the metal, in mm, square to the line, so a slanted view does not make a gap narrower. What the photos do not show is said to be not shown."""

from fnmatch import fnmatchcase

import cv2 as cv
import edit
import numpy as np
from quality import check, flag, read, result, write
from scipy.spatial import cKDTree
from scipy.special import erf
from tracer import shoot

STEP, ALONG, HALF = 0.5, 4.0, 42.0  # mm: across, along, how far to each side
REACH = 16.0  # mm a drawn line may lie beside the real one and still be found
DARK = 0.10  # light that comes out of a joint, as a part of what the metal beside it gives
TIGHT = 8.0  # mm radius up to which light says where an edge lies
EVEN = 60.0  # mm of line judged together
LOW = 0.33  # of the height: below it wheels and the road end the car, not the sheet


def metal(folder):
    """The sheet itself without its lips: where it lies and which way it faces"""
    with np.load(folder / "finished.npz", allow_pickle=False) as z:
        q, X, k = z["quads"], z["points"].astype(float), z["kind"]
        owner = np.array([str(o).split("~")[0].split(".")[0] for o in np.unique(z["panel"])])
        of = np.searchsorted(np.unique(z["panel"]), z["panel"])
    f = q[k == 0]
    n = np.cross(X[f[:, 2]] - X[f[:, 0]], X[f[:, 3]] - X[f[:, 1]])
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
    return X, q[k < 3], owner[of[k < 3]], X[f].mean(1), n


def frame(P, C, N, tree):
    """Along every point of a line: its direction, and on either side the way across on the metal there"""
    t = np.gradient(P, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None] + 1e-12
    d, i = tree.query(P, k=220, distance_upper_bound=34.0)
    ok = np.isfinite(d)
    i = np.where(ok, i, 0)
    near = np.where(ok, d, 0)
    n0 = (N[i] * np.where(ok, np.exp(-((near / 14) ** 2)), 0)[..., None]).sum(1)
    n0 /= np.linalg.norm(n0, axis=1)[:, None] + 1e-12
    b0 = np.cross(n0, t)
    b0 /= np.linalg.norm(b0, axis=1)[:, None] + 1e-12
    out = []
    for s in (-1, 1):
        a = s * np.einsum("ijk,ik->ij", C[i] - P[:, None], b0)
        w = np.where(ok & (a > 3), np.exp(-((near / 16) ** 2)), 0)
        n = (N[i] * w[..., None]).sum(1)
        bad = w.sum(1) < 1e-6
        n[bad] = n0[bad]
        n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
        b = s * np.cross(n, t)
        b /= np.linalg.norm(b, axis=1)[:, None] + 1e-12
        out.append((n, b, ~bad))
    return t, out


def aside(P, sides, C, tree, own, edge, mm):
    """Some joints are drawn along one of their edges: a chrome strip keeps its line and all of the gap goes to the hood. The dark is then half a gap beside the line, away from the panel that keeps it. -> mm across to its middle"""
    d, i = tree.query(P, k=60, distance_upper_bound=34.0)
    ok = np.isfinite(d)
    i = np.where(ok, i, 0)
    mine = np.array([fnmatchcase(o, edge) for o in own])[i] & ok
    side = [float((mine & (np.einsum("ijk,ik->ij", C[i] - P[:, None], b) > 2)).sum()) for _, b, _ in sides]
    return 0.0 if max(side) == 0 else 0.5 * mm * (1 if side[0] > side[1] else -1)


def light(photo):
    """Linear light, not the values in the file: only then a part of the light missing is a part of the width"""
    g = photo[..., :3].astype(np.float32) / 255
    g = np.where(g <= 0.04045, g / 12.92, ((g + 0.055) / 1.055) ** 2.4)
    return (g @ np.array([0.0722, 0.7152, 0.2126], np.float32)).astype(np.float32)


def tones(photo):
    """The same light in its three colours"""
    g = photo[..., :3].astype(np.float32) / 255
    return np.where(g <= 0.04045, g / 12.92, ((g + 0.055) / 1.055) ** 2.4).astype(np.float32)


def twin(file):
    """The picture of the model, and what in it tells where the model ends. A picture without a background knows that exactly, with its rails and mirrors. Against a painted
    background a dark pillar before a dark wall would have no end"""
    m = cv.imread(str(file), cv.IMREAD_UNCHANGED)
    check(m is not None, f"No picture of the model: {file}")
    if m.ndim == 3 and m.shape[2] == 4 and m[..., 3].min() < 128:
        a = m[..., 3:].astype(np.float32) / 255
        return (m[..., :3] * a + 58 * (1 - a)).astype(np.uint8), dict(mask=a[..., 0].copy())
    m = m[..., :3] if m.ndim == 3 else cv.cvtColor(m, cv.COLOR_GRAY2BGR)
    return m, light(m)


class Look:
    """One photo with its solved camera, and what of the car it shows"""

    def __init__(self, name, cam, photo, X, q, owner):
        from critique import Eye

        self.e = Eye(name, cam, photo, X, q, owner)
        self.e.mid = X[self.e.tri].mean(1)
        f = np.where(self.e.ids >= 0, np.linalg.norm(self.e.mid - self.e.eye, axis=1)[np.maximum(self.e.ids, 0)], 1e9)
        self.depth = cv.erode(f.astype(np.float32), np.ones((3, 3), np.uint8))
        self.far = f.astype(np.float32)
        self.name, self.lin, self.tones = name, light(photo), tones(photo)

    def sees(self, P):
        p = shoot(self.e.c, self.e.size, P) * self.e.k
        h, w = self.depth.shape
        i = p.round().astype(int)
        inside = (i >= 3).all(1) & (i[:, 0] < w - 3) & (i[:, 1] < h - 3)
        j = np.clip(i, 0, [w - 1, h - 1])
        return inside & (np.linalg.norm(P - self.e.eye, axis=1) < self.depth[j[:, 1], j[:, 0]] + 45)


def strip(eye, P, sides, u):
    """The photo laid out along a line, in mm of metal. Also mm per pixel across, and which stretches can be seen"""
    (n1, b1, _), (n2, b2, _) = sides
    way = eye.e.eye - P
    way /= np.linalg.norm(way, axis=1)[:, None]
    ok = eye.sees(P + 9 * b1 + 2 * n1) & eye.sees(P + 9 * b2 + 2 * n2)
    ok &= (np.einsum("ij,ij->i", way, n1) > 0.22) & (np.einsum("ij,ij->i", way, n2) > 0.22)
    Y = P[:, None] + np.maximum(-u, 0)[None, :, None] * b1[:, None] + np.maximum(u, 0)[None, :, None] * b2[:, None]
    p = shoot(eye.e.c, eye.e.size, Y.reshape(-1, 3)).reshape(len(P), len(u), 2)
    k = np.abs(np.linalg.norm(p[:, -1] - p[:, 0], axis=1) / (u[-1] - u[0]))
    I = cv.remap(eye.lin, p[..., 0].astype(np.float32), p[..., 1].astype(np.float32), cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
    return I, 1 / np.maximum(k, 1e-6), ok


def track(R, u, stay=11.0):
    """The way along the strip with the most of what is looked for, without jumps"""
    n, m = R.shape
    cost = -R + 0.12 * (u / stay) ** 2
    G, back = cost.copy(), np.zeros((n, m), np.int16)
    for i in range(1, n):
        three = np.stack([np.r_[np.inf, G[i - 1, :-1]] + 0.03, G[i - 1], np.r_[G[i - 1, 1:], np.inf] + 0.03])
        j = three.argmin(0)
        G[i] += three[j, np.arange(m)]
        back[i] = j - 1
    way = np.zeros(n, int)
    way[-1] = G[-1].argmin()
    for i in range(n - 1, 0, -1):
        way[i - 1] = np.clip(way[i] + back[i, way[i]], 0, m - 1)
    return way


def weigh(u, F, mm, dark=DARK, width=np.arange(0, 15.01, 0.25), place=np.arange(-2, 2.01, 1.0)):
    """How much light is missing in each profile, in mm of black. Two lit sheets, each with its own tone that may change towards the line, a dark slot between them,
    and all of it as unsharp as the photo. Every width and place is tried, the tones follow by themselves"""
    near = np.abs(u) <= max(11.0, 4.2 * mm, 0.9 * width[-1] if width[-1] > 15 else 0)
    u, F = u[near], np.atleast_2d(F)[:, near]
    s, far = 0.8 * mm + 0.15, 0.55 * u.max()
    a, b = (np.maximum(np.median(F[:, k], 1), 0) for k in (u < -far, u > far))
    low, top = dark * np.minimum(a, b), np.maximum(np.maximum(a, b), 1e-4)
    best, out = np.full(len(F), np.inf), np.zeros((len(F), 4))
    for x in place:
        for w in width:
            e1, e2 = (0.5 * (1 + erf((u - x - d) / (np.sqrt(2) * s))) for d in (-w / 2, w / 2))
            A = np.stack([1 - e1, e2, np.minimum(u - x, 0) * (1 - e1) / 20, np.maximum(u - x, 0) * e2 / 20], 1)
            Y = F - low[:, None] * (e1 - e2)
            Q, R = np.linalg.qr(A)
            c = Y @ Q
            cost = np.square(Y - c @ Q.T).sum(1) / top**2 + 1e-3 * w * 0.02
            k = cost < best
            if k.any():
                best[k] = cost[k]
                t = np.linalg.solve(R, c[k].T).T
                out[k] = np.c_[np.full(k.sum(), w), np.full(k.sum(), x), t[:, :2]]
    return [dict(mm=float(w), at=float(x), sides=(float(p), float(q)), step=float(abs(p - q) / t)) for (w, x, p, q), t in zip(out, top)]


def opens(v, F, at, side=None, said=None):
    """A joint that opens into a hollow, like the lower edge of a tailgate over the place for the number plate: the dark no longer has the width of a gap, and its middle is a place in the hollow.
    There the line is the edge that goes on from where the joint is a joint. v: mm across, F: one profile for every 60 mm, at: where its middle was looked for, side: which edge it is, 0 or 1, if that is known already,
    said: a list that takes what this photo votes for -> mm to add to each"""
    more = np.zeros(len(F))
    if len(F) < 4:
        return more
    E = np.full((len(F), 2), np.nan)
    for i, f in enumerate(F):
        near = np.flatnonzero(np.abs(v) <= 4)
        k = near[np.argmin(f[near])]
        for s, way in enumerate((-1, 1)):
            g, x = f[k::way] if way > 0 else f[k::-1], v[k::way] if way > 0 else v[k::-1]
            top = float(g.max())
            if top < 1.5 * g[0] + 0.01:  # dark as far as one looks
                continue
            half = 0.5 * (top + g[0])
            j = int(np.argmax(g > half))
            E[i, s] = x[j - 1] + (x[j] - x[j - 1]) * (half - g[j - 1]) / max(g[j] - g[j - 1], 1e-9) if j else x[0]
    W = np.where(np.isfinite(E).all(1), E[:, 1] - E[:, 0], 1e3)
    usual = float(np.maximum(W[1:], W[:-1]).min())  # two neighbours are that narrow
    wide = W > max(1.6 * usual, usual + 4.5, 12.0)  # no gap on a car is that wide
    if usual > 14 or not wide.any():
        return more
    here = E + np.asarray(at, float)[:, None]
    runs = np.flatnonzero(np.diff(np.r_[False, wide, False].astype(int)))
    for a, b in zip(runs[::2], runs[1::2]):
        beside = [(i, j) for i, j in ((a, a - 1), (b - 1, b)) if 0 <= j < len(F) and not wide[j]]
        if b - a < 2 or not beside or (~wide).sum() < 2:  # one leaf, one shadow
            continue
        gap = [np.mean([abs(here[i, s] - way * usual / 2 - here[j].mean()) for i, j in beside]) for s, way in enumerate((-1, 1))]
        gap = [g if np.isfinite(g) else 30.0 for g in gap]
        if said is not None:
            said.append(((b - a) * min(gap[1], 15.0), (b - a) * min(gap[0], 15.0)))  # the farther the other edge jumps away, the surer
        s = int(np.argmin(gap)) if side is None else side
        ok = np.isfinite(E[a:b, s])
        if ok.any() and (side is not None or (gap[s] < 6 and gap[1 - s] > gap[s] + 1.5 and ok.all())):
            more[a:b][ok] = (E[a:b, s] + (usual / 2 if s == 0 else -usual / 2))[ok]
    return more


def ridge(I, u, a):
    """Darker than both sides, as a part of their light"""
    j = max(1, int(round(a / STEP)))
    L, Rr = np.roll(I, j, 1), np.roll(I, -j, 1)
    low = np.minimum(L, Rr)
    r = (low - I) / (0.5 * (L + Rr) + 0.02)
    r[:, : j + 1] = r[:, -j - 1 :] = -1
    return r


def step(J, a):
    """How far the light jumps across, as a part of itself"""
    j = max(1, int(round(a / 2 / STEP)))
    L, R = np.roll(J, j, 1), np.roll(J, -j, 1)
    r = (R - L) / (R + L + 0.04)
    r[:, : j + 1] = r[:, -j - 1 :] = 0
    return r


def jump(J, u, m, like=0, course=False, reach=REACH, stay=11.0):
    """Where the light jumps for good, brighter or darker: the edge of a ledge or a bevel, the border of two materials. -> mm beside the line, how clear it is, and which way it jumps.
    like: the way it jumps there on the model, in the picture through the same camera. A bumper step has four edges within 15 mm, bright, dark, bright and dark again.
    The strongest may be another one, so an edge that jumps the right way is taken as long as it is not much weaker"""
    window, best = np.abs(u) <= reach, {}
    for sign in (1, -1):
        R = sign * step(J, max(4.0, 1.6 * m))[:, window]
        way = track(R, u[window], 5.0 if sign == like else stay)  # of two that jump the same way the nearer one is meant
        best[sign] = float(np.mean(np.abs(u[window][way]))), max(0.0, float(np.median(R[np.arange(len(R)), way]))), u[window][way]
    sign = 1 if best[1][1] >= best[-1][1] else -1
    if like and best[like][1] > max(0.12, 0.35 * best[sign][1]):
        sign = like
    return (*best[sign][:2], sign, best[sign][2]) if course else (*best[sign][:2], sign)


def soft(folder, widest=30.0, least=12.0):
    """Creases that turn a lot on a radius a finger wide, a shoulder or a haunch. Where the light jumps wanders with what they mirror, by a few mm, but not by ten"""
    f = folder / "report.json"
    rows = read(f).get("character_lines", []) if f.is_file() else []
    return {r["line"] for r in rows if TIGHT < float(r.get("asked_radius_mm") or 0) <= widest and float(r.get("turn_deg") or 0) >= least}


def beside_model(r, m):
    """On a round crease the light does not change on the line itself but a few mm beside it, on the model as on the real car. Only the difference says that the line lies wrong"""
    if m["jump"] < 0.12 or m["jump_way"] != r["jump_way"] or not m["jump_along"]:
        return r["jump_along"]
    k, x = np.array(m["jump_along"], float).T
    far = np.abs(x) > 12  # the model turns on its own line. So far off it is something else
    return [[i, round(v - float(np.interp(i, k, np.where(far, 0.0, x))), 1)] for i, v in r["jump_along"]]


def trace(r):
    """Hardly a fifth of the planned joint, beside the line, in a few photos only: noise or a seam of light was read where the line was drawn, and the real joint runs elsewhere. What eight photos see at one place is no noise"""
    return bool(r.get("planned_mm") and r.get("says") == "joint" and r.get("gap_mm") is not None and r["gap_mm"] < 0.2 * r["planned_mm"] and (r.get("off_mm") or 0) > 3 and (r.get("photos") or 0) <= 4)


def heard(r):
    """Does this photo say anything about a round crease?"""
    return r["jump"] > 0.08 and r["tone"] > 0.012 and r["mm_per_px"] < 6


APART = 40.0  # degrees round the car between the first and the last photo that have to see one round crease in one place


def strayed(rows, n, least=3):
    """How far beside the line a soft crease really runs, one number for every EVEN mm on which so many photos agree, None elsewhere. Seen on the right half of the car.
    One photo is no witness: where the light changes on a round edge wanders with what it mirrors. Three that stand in different places and name the same mm are one.
    In different places means round the car: three photos of the front corner, left and right, mirror the same bank of clouds in the same shoulder, and agreed on a crease 13 mm beside the real one"""
    k = max(1, int(np.ceil(n * ALONG / EVEN)))
    box = [[] for _ in range(k)]
    for r in rows:
        if heard(r):
            for i, x in r["jump_along"]:
                box[min(k - 1, int(i * ALONG / EVEN))].append((x * (1 if r["side"] == "right" else -1), 1 / r["mm_per_px"] ** 2, r["photo"], r.get("stands")))
    out = []
    for b in box:
        x, w = (np.array([q[j] for q in b], float) for j in (0, 1)) if b else (np.zeros(0), np.zeros(0))
        m = middle(x, w) if len(b) else 0.0
        with_ = np.abs(x - m) < max(3.0, 0.4 * abs(m))
        from_ = [q[3] for q, k in zip(b, with_) if k]
        round_ = None in from_ or len(from_) > 1 and max(from_) - min(from_) >= APART
        out.append(round(m, 1) if len({q[2] for q, k in zip(b, with_) if k}) >= least and w[with_].sum() > 0.6 * w.sum() and round_ else None)
    return out


def pressed(folder):
    """Lines the body turns on a tight radius. There the light jumps at the edge itself, whatever it mirrors"""
    f = folder / "report.json"
    rows = read(f).get("character_lines", []) if f.is_file() else []
    return {r["line"] for r in rows if 0 < float(r.get("asked_radius_mm") or 0) <= TIGHT and float(r.get("turn_deg") or 0) >= 8}


def bias(there, places, most=8.0, least=0.5):
    """Where the same eye sees the joint on the model, through the same camera: a step, a wide slot or a rolled edge puts the dark beside the line, and so it does on the real car. there: (place, mm beside, width) of each piece on the model.
    -> mm to take off at each place. Nothing if the model does not show it for most of the way"""
    good = [(k, x) for k, x, w in there or () if w > 0.45 and abs(x) <= most]
    if len(good) < max(1, least * len(there or ())):
        return np.zeros(len(places))
    k, x = np.array(good, float).T
    x = np.array([np.median(x[max(0, i - 1) : i + 2]) for i in range(len(x))])
    return np.interp(places, k, x)


def ask(eye, P, sides, dark=DARK, side=None, like=0, beside=0.0, wide=15.0, own=None, crease=False):
    """What one photo says about one line. side: the edge that goes on where the joint opens into a hollow, see opens, like: see jump, beside: where the middle of its gap is meant to lie, see aside, wide: the widest gap that is looked for, own: what the model shows there, see bias, crease: see soft"""
    said = []
    u = np.arange(-HALF, HALF + STEP / 2, STEP)
    I, mm, ok = strip(eye, P, sides, u + beside)
    if ok.sum() * ALONG < 80:
        return None
    m = float(np.median(mm[ok]))
    I, ok_ = I[ok], np.flatnonzero(ok)
    J = cv.GaussianBlur(I, (0, 0), sigmaX=1e-3 + 0.35 * m / STEP, sigmaY=10 / ALONG)
    a = max(5.0, 2.1 * m)
    window = np.abs(u) <= REACH
    R = ridge(J, u, a)
    seen = {}
    for sign, tag in ((1, "dark"), (-1, "bright")):
        way = track((sign * R)[:, window], u[window])
        at = u[window][way]
        pieces, places = [], []
        n = max(4, int(EVEN / ALONG))
        v = np.arange(1 - wide - 2 * m, wide - 1 + 2 * m + STEP / 2, STEP)
        v = v[(v + at.min() >= u[0]) & (v + at.max() <= u[-1])]
        for s in range(0, len(at) - n // 2, n):
            k = slice(s, s + n)
            if np.ptp(ok_[k]) <= 2 * n:
                f = np.median([np.interp(x + v, u, y) for x, y in zip(at[k], I[k])], 0)
                pieces.append(f if sign > 0 else 2 * np.median(f) - f)
                places.append(dict(at_line=float(np.median(at[k])), first=int(ok_[k][0])))
        more = opens(v, np.array(pieces), [p["at_line"] for p in places], side, said) if pieces and sign > 0 else np.zeros(len(places))
        pieces = [dict(p, **q) for p, q in zip(weigh(v, np.array(pieces), m, dark, np.arange(0, wide + 0.01, 0.25)), places)] if pieces else []
        for p, x in zip(pieces, more):
            if x:  # its middle is no place on the line, and how wide the hollow is says nothing about the gap
                p.update(at=float(x), mm=float(np.median([q["mm"] for q, y in zip(pieces, more) if not y])))
        seen[tag] = pieces
    got = seen["dark"]
    if not got:
        return None
    w, other = np.array([p["mm"] for p in got]), np.array([p["mm"] for p in seen["bright"]])
    off = np.array([p["at_line"] + p["at"] for p in got])
    lean = bias(own, [p["first"] for p in got])
    edge, clear, sign_, course = jump(J, u, m, like, True)
    if crease:  # drawn by eye once and never measured since, it may lie far off
        edge, clear, sign_, course = jump(J, u, m, like, True, 32.0, 40.0)
    each = max(4, int(EVEN / ALONG))
    tone = float(np.median([np.mean(p["sides"]) for p in got]))
    to = eye.e.eye - P[len(P) // 2]
    return dict(photo=eye.name, stands=round(float(np.degrees(np.arctan2(to[0], abs(to[1]))))), mm_per_px=round(m, 2), length=round(float(ok.sum() * ALONG)), gap=round(float(np.median(w)), 2), spread=round(float(np.percentile(w, 75) - np.percentile(w, 25)) / 2, 2), found=round(float((w > 0.45).mean()), 2),
                noise=round(float(np.median(other)), 2), off=round(float(np.median(off - lean)), 1), beside=round(float(np.mean(np.abs(off - lean))), 1), places=[(p["first"], round(float(x), 2), round(p["mm"], 2)) for p, x in zip(got, off)], step=round(float(np.median([p["step"] for p in got])), 2), tone=round(tone, 3), jump=round(clear, 2), jump_mm=round(edge, 1), jump_way=sign_, jump_along=[[int(ok_[s]), round(float(np.median(course[s : s + each])), 1)] for s in range(0, len(course) - each // 2, each)], pieces=[[p["first"], round(p["mm"], 2)] for p in got], **({"hollow": np.sum(said, 0).round(1).tolist()} if said else {}))  # fmt: skip


def verdict(rows):
    """What the photos together say. A joint is dark in every light, a crease is dark in one and bright in the next"""
    good = [r for r in rows if r["tone"] > 0.012 and r["mm_per_px"] < 7 and r["gap"] < r.get("wide", 15.0)]
    if not good:
        return dict(says="not shown", photos=0)
    weight = np.array([r["length"] / r["mm_per_px"] ** 2 for r in good])
    g = np.array([r["gap"] for r in good])
    yes = np.array([r["found"] >= 0.6 and r["gap"] > max(0.45, r["noise"] if r["noise"] < 1.5 else 0.45) for r in good])
    share = float(weight[yes].sum() / weight.sum())
    step = float(np.average([r["step"] for r in good], weights=weight))
    says = "joint" if share >= 0.6 else ("border" if step > 0.45 else "no joint") if share <= 0.25 else "unclear"
    use = yes if yes.any() else ~yes
    return dict(says=says, photos=len(good), share=round(share, 2), seen_mm=round(middle(g[use], weight[use]), 1), step=round(step, 2))


def middle(x, w):
    """Weighted median"""
    x, w = np.asarray(x, float), np.asarray(w, float)
    i = np.argsort(x)
    heap = np.cumsum(w[i])
    return float(np.interp(0.5 * heap[-1], heap - w[i] / 2, x[i]))


def along(rows, n):
    """Width along the line, one value every EVEN mm. The sharp photos count most, one alone is no witness"""
    k = max(1, int(np.ceil(n * ALONG / EVEN)))
    box = [[] for _ in range(k)]
    for r in rows:
        if r["tone"] > 0.012 and r["mm_per_px"] < 7 and r["gap"] < r.get("wide", 15.0):
            for i, w in r["pieces"]:
                box[min(k - 1, int(i * ALONG / EVEN))].append((w, r["mm_per_px"] ** -2.0))
    return [round(middle(*zip(*b)), 1) if len(b) > 1 else None for b in box]


def changes(w):
    """Where a line stops being one joint and becomes another: (place, before, after)"""
    v = np.array([np.nan if x is None else x for x in w])
    best = None
    for i in range(3, len(v) - 2):
        a, b = v[:i], v[i:]
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if len(a) < 3 or len(b) < 3:
            continue
        p, q = np.median(a), np.median(b)
        rough = np.mean(np.r_[np.abs(a - p), np.abs(b - q)])
        if max(p, q) > 2 * min(p, q) and abs(p - q) > 2.5 and abs(p - q) > 2.2 * rough and (best is None or abs(p - q) / (rough + 0.3) > best[0]):
            best = abs(p - q) / (rough + 0.3), (i * EVEN, round(float(p), 1), round(float(q), 1))
    return best and best[1]


EDGE = 2.0  # mm: two round edges look dark as well. Found by asking pictures of a model whose gaps are known


def unrolled(eye, photo, P, sides, half=32.0, wide=1150, high=150):
    """The photo beside a line, laid flat: the line runs from left to right through the middle"""
    u = np.arange(-half, half, 0.25)
    (_, b1, _), (_, b2, _) = sides
    Y = P[:, None] + np.maximum(-u, 0)[None, :, None] * b1[:, None] + np.maximum(u, 0)[None, :, None] * b2[:, None]
    p = shoot(eye.e.c, eye.e.size, Y.reshape(-1, 3)).reshape(len(P), len(u), 2).astype(np.float32)
    g = cv.remap(photo[..., :3], p[..., 0], p[..., 1], cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE).transpose(1, 0, 2)[::-1]
    g = cv.resize(np.ascontiguousarray(g), (wide, high), interpolation=cv.INTER_AREA)
    g[high // 2 - 1 : high // 2 + 1, :10] = g[high // 2 - 1 : high // 2 + 1, -10:] = (0, 0, 255)
    return g


def pictures(where, names, cams, spec):
    images, at = spec, where
    if isinstance(images, str):
        at = (where / images).resolve(strict=True).parent
        images = read(where / images)
        images = images.get("images", images)
    return {v: (at / f).resolve() for v, f in images.items() if v in cams and (names is None or v in names)}


def widest(planned):
    """The widest gap that is looked for in a photo. A hood ends 10 mm before the strip under the windscreen, and that is dark, too"""
    return max(15.0, 2.5 * float(planned or 0))


def skin_of(folder):
    """The panel each face of metal() belongs to"""
    with np.load(folder / "finished.npz", allow_pickle=False) as z:
        return np.array([str(p).split("~")[0].split(".")[0] for p in z["panel"][z["kind"] == 0]])


def painted(folder, own):
    """The panels in the colour of the car: black plastic and glass show no steady light"""
    look = read(folder / "look.json") if (folder / "look.json").is_file() else []
    return [p for p in sorted(set(own.tolist())) if next((m for k, m in look if fnmatchcase(p, k)), "paint") == "paint"]


def lines_of(folder):
    """The lines of a finished body, a place every ALONG mm"""
    out = {}
    for name, P in read(folder / "lines.json").items():
        P = np.asarray(P, float)
        s = edit.measure(P)
        k = max(3, int(round(s[-1] / ALONG)) + 1)
        out[name] = np.stack([np.interp(np.linspace(0, s[-1], k), s, c) for c in P.T], 1)
    return out


def run(src, dst):
    import brink
    import hollow

    spec = read(src)
    ok = {"body", "cameras", "images", "views", "lines", "model", "strips"}
    check(not set(spec) - ok and {"body", "cameras", "images"} <= set(spec), "witness.json holds body, cameras, images, and if needed views, lines, model, strips")
    base = src.parent
    folder = (base / spec["body"]).resolve(strict=True)
    cams = read((base / spec["cameras"]).resolve(strict=True))
    cams = cams.get("cameras", cams)
    photos = pictures(base, spec.get("views"), cams, spec["images"])
    check(photos, "witness needs a photo with a solved camera")
    model = pictures(base, photos, cams, spec["model"]) if spec.get("model") else {}
    X, q, owner, C, N = metal(folder)
    tree = cKDTree(C)
    eyes, twins, ends, files = [], {}, {}, {}
    for v, f in photos.items():
        im = cv.imread(str(f))
        check(im is not None and im.shape[1] == cams[v]["width"], f"{v}: the photo is not the one its camera was solved for")
        eyes.append(Look(v, cams[v], im, X, q, owner))
        files[v] = [im]
        if v in model and model[v].exists():
            m, ends[v] = twin(model[v])
            check(m.shape[:2] == im.shape[:2], f"{v}: the picture of the model must be as large as the photo")
            twins[v] = light(m)
            files[v].append(m)
    gaps = read(folder / "gaps.json")
    plan, sharp, round_ = {r["line"]: r["mm"] for r in gaps}, pressed(folder), soft(folder)
    sided = {r["line"]: (r["edge"], float(r["asked_mm"])) for r in gaps if r.get("edge")}
    own = skin_of(folder)
    want = spec.get("lines") or ["*"]
    out, issues, frames, course = [], [], {}, {}
    for name, P in lines_of(folder).items():
        if name.startswith(("F_", "C_")) or not any(fnmatchcase(name, w) for w in want) or ALONG * len(P) < 80:
            continue
        rows, same = [], []
        for side in (1, -1):
            if side < 0 and np.abs(P[:, 1]).max() < 1:
                continue
            Q = P * [1, side, 1]
            _, sides = frame(Q, C, N, tree)
            frames[name, side] = Q, sides
            how = dict(beside=aside(Q, sides, C, tree, own, *sided[name]) if name in sided else 0.0, wide=widest(sided.get(name, (0, plan.get(name)))[1]))
            for e in eyes:
                m = None
                if e.name in twins:
                    keep, e.lin = e.lin, twins[e.name]
                    m = ask(e, Q, sides, crease=name in round_, **how)
                    e.lin = keep
                like = m["jump_way"] if m and m["jump"] > 0.12 and m["jump_mm"] < 4 else 0
                r = ask(e, Q, sides, like=like, own=m and m["places"], crease=name in round_, **how)
                if not r:
                    continue
                rows.append(dict(r, side="left" if side < 0 else "right", like=like, beside_mm=how["beside"], wide=how["wide"], own=m and m["places"]))
                if m and name in round_:
                    rows[-1]["jump_along"] = beside_model(r, m)
                if m:
                    rows[-1]["model"] = m["gap"]
                    same.append((m["gap"] - plan.get(name, 0), r["length"] / r["mm_per_px"] ** 2))
        votes = np.sum([r["hollow"] if r["side"] == "right" else r["hollow"][::-1] for r in rows if "hollow" in r] or [[0, 0]], 0)
        if votes.max() > 1.3 * votes.min():  # it is the same edge in every photo. The two halves of the car count the other way round
            lead = int(np.argmax(votes))
            for r in rows:
                if "hollow" in r:
                    Q, sides = frames[name, 1 if r["side"] == "right" else -1]
                    r.update(ask(next(e for e in eyes if e.name == r["photo"]), Q, sides, side=lead if r["side"] == "right" else 1 - lead, like=r["like"], beside=r["beside_mm"], wide=r["wide"], own=r["own"]))
        rows.sort(key=lambda r: r["mm_per_px"] / np.sqrt(r["length"]))
        row = dict(line=name, planned_mm=plan.get(name), length_mm=round(ALONG * (len(P) - 1)), at_mm=P[len(P) // 2].round().astype(int).tolist(), **verdict(rows))
        good = [r for r in rows if r["found"] >= 0.6 and r["mm_per_px"] < 7]
        row["off_mm"] = round(middle([r["beside"] for r in good], [r["length"] / r["mm_per_px"] ** 2 for r in good]), 1) if good else None
        clear = [r for r in rows if r["jump"] > 0.12 and r["tone"] > 0.012 and r["mm_per_px"] < 7 and (r["like"] or r["photo"] not in twins)]  # where the model shows no edge itself, black on black, that of the photo is another one
        row["edge_mm"] = round(middle([r["jump_mm"] for r in clear], [r["length"] / r["mm_per_px"] ** 2 for r in clear]), 1) if name in sharp and len(clear) > 2 else None
        if row["says"] == "joint":
            edge = middle(*zip(*same)) if same and plan.get(name) else EDGE  # what this eye makes of a gap that is known
            edge = edge if abs(edge) < 5 else EDGE
            row["gap_mm"] = round(max(0.3, row["seen_mm"] - edge), 1)
            row["edges_mm"] = round(edge, 1)
        row["crease_mm"] = strayed(rows, len(P)) if name in round_ else None
        row["along_mm"] = along(rows, len(P))
        row["changes"] = changes(row["along_mm"]) if row["says"] == "joint" else None
        out.append(dict(row, rows=rows))
        course[name] = P
    borrowed(out, course)
    for row in out:
        told(row, issues)
    issues.sort(key=lambda i: -float(i.get("mm") or 20))
    show = spec.get("strips") or list(dict.fromkeys(i["where"] for i in issues))[:14]
    sheet = []
    for name in show:
        r = next((r for r in out if fnmatchcase(r["line"], name) and r["rows"]), None)
        if r is None:
            continue
        best = next((b for b in r["rows"] if b["photo"] in twins), r["rows"][0])
        e = next(e for e in eyes if e.name == best["photo"])
        Q, sides = frames[r["line"], -1 if best["side"] == "left" else 1]
        head = np.full((22, 1150, 3), 255, np.uint8)
        cv.putText(head, f"{r['line']}   {best['photo']} {best['side']}   {r['length_mm']} mm long, 64 mm high   plan {r['planned_mm'] or 0} mm, photo {r.get('gap_mm', 0)} mm" + ("   above: photo, below: model" if len(files[e.name]) > 1 else ""), (4, 16), 0, 0.5, (0, 0, 0), 1, cv.LINE_AA)
        sheet += [head] + [x for f in files[e.name] for x in (unrolled(e, f, Q, sides), np.full((3, 1150, 3), 255, np.uint8))]
    if sheet:
        cv.imwrite(str(dst / "strips.jpg"), np.vstack(sheet), [cv.IMWRITE_JPEG_QUALITY, 90])
    dents = hollow.find(eyes, (X, q, owner, C, N), own, painted(folder, own)) if want == ["*"] else []
    hollow.told(dents, issues)
    rows, stands = brink.run(eyes, ends, X[:, 2].min() + LOW * np.ptp(X[:, 2]), (C, N, own))
    brink.told(rows, issues, stands)
    im = brink.picture(eyes, {v: f[0] for v, f in files.items()}, rows)
    if im is not None:
        cv.imwrite(str(dst / "outline.jpg"), im, [cv.IMWRITE_JPEG_QUALITY, 90])
    seen = [r for r in out if r["photos"]]
    report = dict(status=result(issues), issues=issues, lines=out, dents=dents, asked=dict(body=str(folder), cameras=str((base / spec["cameras"]).resolve()), images={v: str(f) for v, f in photos.items()}, model={v: str(f) for v, f in model.items()}),
                                    brief=dict(lines=len(out), shown=len(seen), joints_confirmed=sum(1 for r in seen if r["planned_mm"] and r["says"] == "joint"), joints_planned=sum(1 for r in seen if r["planned_mm"]),
                                               off_mm=round(float(np.median([r["off_mm"] for r in seen if r["off_mm"] is not None and r["planned_mm"] and r["says"] == "joint"] or [0])), 1) if seen else None, outline_off_mm=round(float(np.median([r["off_mm"] for r in rows if r["off_mm"] is not None] or [0])), 1), strips="strips.jpg", next="pull"), outline=[dict(r, places=[{k: v for k, v in x.items() if k != "px"} for x in r["places"]]) for r in rows], stands=stands)  # fmt: skip
    write(dst / "report.json", report)
    return report


def borrowed(rows, course):
    """Two joints run side by side, as above and below a chrome strip, and one of them cannot be seen because dark glass follows on it. Then the eye finds the other one, as far off as the strip
    is wide, and says it with great certainty. Such a reading belongs to the neighbour and says nothing about this line"""
    sure = {r["line"]: r["off_mm"] for r in rows if r["says"] == "joint" and r["photos"] and r["off_mm"] is not None}
    trees = {n: cKDTree(course[n]) for n in sure}
    for r in rows:
        off = sure.get(r["line"])
        if off is None or off < 5 or not r["planned_mm"]:
            continue
        for n, tree in trees.items():
            if n == r["line"] or sure[n] > 0.5 * off:
                continue
            d = tree.query(course[r["line"]])[0]
            if np.mean(np.abs(d - off) < max(3.5, 0.35 * off)) > 0.6:
                r["says"], r["belongs_to"] = "joint of another", n
                break


def told(r, issues):
    if r.get("belongs_to"):
        return flag(issues, "JOINT_OF_ANOTHER", r["line"], f"The joint seen {r['off_mm']} mm beside this line is that of {r['belongs_to']}. The photos do not show this one: glass or black plastic hides it. Its place comes from the lines around it, not from pull.", "REVIEW", at_mm=r["at_mm"])
    n, p, at = r["line"], r["planned_mm"], dict(at_mm=r["at_mm"])
    if trace(r):
        return flag(issues, "LINE_LOST", n, f"Planned {r['planned_mm']} mm wide, and all the photos show here is a trace of {r['gap_mm']} mm, {r['off_mm']} mm beside the line. The real joint most likely runs farther off, out of reach, or two bright surfaces hide it. Nothing pulls this line: cut it large out of all photos with zoom, also those from the other end of the car, click it, solve it with stroke.", "REVIEW", mm=r["off_mm"], **at)
    if p and r["says"] in ("no joint", "border") and r["photos"] >= 2:
        flag(issues, "JOINT_NOT_THERE", n, f"The plan opens a joint here, {r['photos']} photos show none. Look at strips.jpg. If it is really not there, take the line out of gaps; two materials may still meet there.", "REVIEW", **at)
    if not p and r["says"] == "joint" and r["photos"] >= 2 and r["share"] >= 0.75 and r["gap_mm"] >= 2.0:
        flag(issues, "JOINT_NOT_DRAWN", n, f"A dark line runs along here in {r['photos']} photos, about {r['gap_mm']} mm wide, and the plan has none. A joint, the rubber under a trim strip or the shadow under an edge: look, then build what it is.", "REVIEW", mm=r["gap_mm"], **at)
    if r.get("changes"):
        s, a, b = r["changes"]
        flag(issues, "JOINT_CHANGES", n, f"One line, two joints: {a} mm wide up to {s:.0f} mm from its start, {b} mm after that. Other parts meet there. Divide the line where the part ends and give each piece its own joint.", "REVIEW", at_along_mm=s, **at)
    elif p and r["says"] == "joint" and r["photos"] >= 2 and abs(r["gap_mm"] - p) > max(1.2, 0.3 * p):
        flag(issues, "GAP_NOT_LIKE_PHOTO", n, f"Drawn {p} mm wide, the photos say {r['gap_mm']} mm. Write the width into gaps, or the photo into your doubts if a lamp or a black edge lies beside it.", "REVIEW", mm=r["gap_mm"], **at)
    if r.get("edge_mm") is not None and r["edge_mm"] > 4 and not p:
        flag(issues, "EDGE_BESIDE_ITSELF", n, f"The metal turns sharply here and the light jumps {r['edge_mm']} mm beside the line. A ledge or a bevel drawn beside its place comes out as mush. pull moves it, across and in depth. Where the photo shows more than 15 mm, draw it anew in three photos with stroke.", "REVIEW", mm=r["edge_mm"], **at)
    stray = [(abs(x), i) for i, x in enumerate(r.get("crease_mm") or []) if x is not None and abs(x) > 7]
    if stray:
        flag(issues, "CREASE_ELSEWHERE", n, f"Three photos and more see this crease up to {max(stray)[0]} mm beside the line, along {len(stray) * EVEN:.0f} mm. Nothing pulls a soft crease, so it stays there in every round: cut it large out of these photos with zoom, click it, solve it with stroke.", "REVIEW", mm=max(stray)[0], at_along_mm=round((max(stray)[1] + 0.5) * EVEN), **at)
    if r["off_mm"] is not None and r["off_mm"] > 3 and r["says"] == "joint" and r["photos"] >= 2:
        flag(issues, "LINE_BESIDE_ITSELF", n, f"The line lies {r['off_mm']} mm beside the joint in the photos. Run pull on this report: it moves all lines and cameras at once.", "REVIEW", mm=r["off_mm"], **at)
