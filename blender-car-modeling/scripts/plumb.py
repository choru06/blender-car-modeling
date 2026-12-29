"""How deep does a drawn line lie? From one photo nobody can tell: the line may be moved along the line of sight and still covers its edge. Photos taken from the front and from behind can:
a line drawn 10 mm too far out stands 20 mm ahead of its edge in one and 20 mm behind it in the other.

So every line is pushed in and out, and aside, in steps of a mm, and all photos are asked at once whether an edge lies under it there. The place where most photos say yes is where the metal is.
That is a plane sweep, as in stereo (Collins 1996), along a line instead of a picture, and the way along the line is found as in semi-global matching (Hirschmueller 2005).
Nothing has to be clicked, and no photo has to be read alone: an edge in the mirrored world moves with the eye, so the photos never agree about it.

One thing to know: light on a rounded edge does not lie on the metal. A round edge mirrors like a round rod, and what a rod mirrors stands up to half its radius behind its surface. Joints, glass and
material borders are as deep as they look, a crease rolled over 20 mm looks up to 10 mm deeper than it is. That much is never called an error.

The same sweep is carried on past every end that lies free on the metal: a crease that is drawn too short is found by the edge that goes on without it."""

from fnmatch import fnmatchcase

import cv2 as cv
import edit
import numpy as np
from quality import check, flag, read, result, write
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from tracer import shoot
import witness

DEEP, ASIDE = 24, 10  # mm in and out, mm to either side
STEP = 8.0  # mm between two places along a line
CALM = 24.0  # mm along the line that are judged together
FLOOR = 1.5  # Lab units per pixel. Less than this is the grain of the photo and no edge
LEAST = 0.45  # of a photo's best edge nearby. From here on it says yes
SOFT = 24.0  # mm radius. On a softer edge the light wanders with the eye and says nothing about depth
ON = 160.0  # mm past a free end that are looked at
APART = 1.0  # mm on the metal per mm of depth between the photo that looks most from the front and the one that looks most from behind


def slopes(photo, blur):
    """How light and colour change in a photo, along x and along y"""
    lab = cv.cvtColor(photo[..., :3], cv.COLOR_BGR2LAB).astype(np.float32) * np.array([1.0, 1.4, 1.4], np.float32)
    lab = cv.GaussianBlur(lab, (0, 0), blur)
    return np.stack([cv.Sobel(lab, cv.CV_32F, 1, 0, ksize=3) / 8, cv.Sobel(lab, cv.CV_32F, 0, 1, ksize=3) / 8], -1)


def hollows(photo, blur):
    """How strongly a photo is darker along a line than on both sides of it: the three second slopes of its light"""
    g = cv.GaussianBlur(cv.cvtColor(photo[..., :3], cv.COLOR_BGR2LAB)[..., 0].astype(np.float32), (0, 0), blur)
    return np.stack([cv.Sobel(g, cv.CV_32F, 2, 0, ksize=3) / 4, cv.Sobel(g, cv.CV_32F, 1, 1, ksize=3) / 4, cv.Sobel(g, cv.CV_32F, 0, 2, ksize=3) / 4], -1)


def frames(P, C, N, tree):
    """Along the line, across it on the metal, and out of the metal, at every place"""
    t, sides = witness.frame(P, C, N, tree)
    n = sides[0][0] + sides[1][0]
    n = gaussian_filter1d(n, 2, axis=0, mode="nearest")
    n -= (n * t).sum(1)[:, None] * t
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
    return t, np.cross(n, t), n


def asked(eye, G, P, t, a, n, side):
    """What one photo says to every guess: how hard an edge that runs along the line lies there. -> (place, depth, aside), what one mm of depth shifts on the metal, and where it can be seen"""
    turn = np.array([1, side, 1])
    Q, T, A, O = P * turn, t * turn, a * turn, n * turn
    deep, to = np.arange(-DEEP, DEEP + 1.0), np.arange(-ASIDE, ASIDE + 1.0)
    X = Q[:, None, None] + deep[None, :, None, None] * O[:, None, None] + to[None, None, :, None] * A[:, None, None]
    c, size = eye.e.c, eye.e.size
    way = eye.e.eye - Q
    way /= np.linalg.norm(way, axis=1)[:, None]
    lean = np.einsum("ij,ij->i", way, O)
    seen = eye.sees(Q + 3 * O) & (lean > 0.2)
    if seen.sum() < 4:
        return None
    p = shoot(c, size, X.reshape(-1, 3)).reshape(*X.shape[:3], 2)
    q0, q1 = shoot(c, size, Q), shoot(c, size, Q + 5 * T)
    d = q1 - q0
    d /= np.linalg.norm(d, axis=1)[:, None] + 1e-12
    m = np.stack([-d[:, 1], d[:, 0]], 1)  # across the line in the picture
    mm = 5 / np.maximum(np.abs(((shoot(c, size, Q + 5 * A) - q0) * m).sum(1)), 1e-3)  # of metal per pixel, square to the line
    shift = -np.einsum("ij,ij->i", way, A) / np.maximum(lean, 0.05)  # further out by one mm looks like this much to the side
    h, w = eye.depth.shape
    k = eye.e.k
    x, y = p[..., 0].astype(np.float32), p[..., 1].astype(np.float32)
    flat = lambda im: cv.remap(im, x.reshape(len(P), -1), y.reshape(len(P), -1), cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE).reshape(*x.shape, -1)
    u, v = m[:, None, None, None, 0], m[:, None, None, None, 1]
    if G.ndim == 3:  # a joint is dark between two edges. Asked for an edge every photo would name the one it likes
        g = np.maximum((flat(G) * np.concatenate([u * u, 2 * u * v, v * v], -1)).sum(-1), 0)
    else:
        g = np.linalg.norm(flat(G[..., 0]) * u + flat(G[..., 1]) * v, axis=-1)
    inside = (q0[:, 0] > 4) & (q0[:, 1] > 4) & (q0[:, 0] < w / k - 5) & (q0[:, 1] < h / k - 5)
    return g, shift, seen & inside, mm


def heard(g, seen):
    """Each photo in its own measure: the best edge it has near a place counts 1, bare metal 0"""
    best = np.percentile(g.reshape(len(g), -1), 97, axis=1)
    best = np.where(seen, best, 0)
    calm = gaussian_filter1d(best, 3, mode="nearest") / np.maximum(gaussian_filter1d(seen.astype(float), 3, mode="nearest"), 0.05)
    return np.clip(g / np.maximum(0.8 * calm + FLOOR, 1e-6)[:, None, None], 0, 1)


def course(S, turn=2, slip=2, price=0.03):
    """The way through (place, depth, aside) with the most of what the photos say, and no jumps"""
    n, a, b = S.shape
    best, back = S[0].copy(), []
    for i in range(1, n):
        top, frm = np.full((a, b), -1e9), np.zeros((a, b), int)
        for da in range(-turn, turn + 1):
            for db in range(-slip, slip + 1):
                x = np.full((a, b), -1e9)
                x[max(0, da) : a + min(0, da), max(0, db) : b + min(0, db)] = best[max(0, -da) : a + min(0, -da), max(0, -db) : b + min(0, -db)]
                x = x - price * (abs(da) + abs(db))
                k = x > top
                top, frm = np.where(k, x, top), np.where(k, (da + turn) * (2 * slip + 1) + db + slip, frm)
        best = top + S[i]
        back.append(frm)
    i, j = np.unravel_index(best.argmax(), best.shape)
    out = [(i, j)]
    for frm in reversed(back):
        k = frm[i, j]
        i, j = i - (k // (2 * slip + 1) - turn), j - (k % (2 * slip + 1) - slip)
        out.append((i, j))
    return np.array(out[::-1])


def sweep(eyes, maps, P, C, N, tree):
    """One line: how far out (+) or in (-) and how far aside its edge lies, at every place, and who says so"""
    t, a, n = frames(P, C, N, tree)
    votes = []
    for e in eyes:
        for side in (1, -1):
            if side < 0 and np.abs(P[:, 1]).max() < 1:
                continue
            r = asked(e, maps[e.name], P, t, a, n, side)
            if r is None:
                continue
            g, shift, seen, mm = r
            votes.append(dict(photo=e.name, side="left" if side < 0 else "right", says=heard(g, seen), shift=shift, seen=seen, mm=mm))
    if len(votes) < 3:
        return None
    W = np.array([np.where(v["seen"], np.clip(3.0 / v["mm"], 0.2, 1.0), 0.0) for v in votes])  # a coarse photo says less
    S = sum(w[:, None, None] * v["says"] for w, v in zip(W, votes)) / np.maximum(W.sum(0), 0.5)[:, None, None]
    S = gaussian_filter1d(S, CALM / STEP, axis=0, mode="nearest")
    deep, to = np.arange(-DEEP, DEEP + 1.0), np.arange(-ASIDE, ASIDE + 1.0)
    T = S - 0.0006 * deep[None, :, None] ** 2 / 4 - 0.002 * to[None, None, :] ** 2 / 4  # where the photos do not care the line stays
    way = course(T)
    k = np.arange(len(P))
    i, j = way.T
    top = T[k, i, j]
    fine = np.zeros((2, len(P)))
    for axis, (at, most) in enumerate(((i, len(deep)), (j, len(to)))):  # between two steps
        lo, hi = np.maximum(at - 1, 0), np.minimum(at + 1, most - 1)
        L, H = (T[k, lo, j], T[k, hi, j]) if axis == 0 else (T[k, i, lo], T[k, i, hi])
        bend = L - 2 * top + H
        fine[axis] = np.where(bend < -1e-6, np.clip(0.5 * (L - H) / np.where(bend < -1e-6, bend, -1), -0.5, 0.5), 0)
    out, aside = deep[i] + fine[0], to[j] + fine[1]
    over = T.max(2)  # the best that each depth can do
    wide = np.array([(over[p] > over[p, i[p]] - 0.06).sum() / 2 for p in k], float)  # +- mm that are nearly as good
    yes = np.array([(v["says"][k, i, j] > LEAST) & v["seen"] for v in votes])
    shift = np.array([v["shift"] for v in votes])
    front = np.where(yes, shift, np.inf).min(0)
    back_ = np.where(yes, shift, -np.inf).max(0)
    names = np.array([v["photo"] for v in votes])
    photos = np.array([len(set(names[yes[:, p]])) for p in k])
    asked_ = np.array([len(set(names[[v["seen"][p] for v in votes]])) for p in k])
    good = (photos >= 3) & (photos >= 0.55 * asked_) & (back_ - front >= APART) & (wide <= 6) & (np.abs(deep[i]) < DEEP - 1) & (np.abs(to[j]) < ASIDE - 0.5)
    here = S[k, DEEP, ASIDE]
    return dict(out=out, aside=aside, wide=wide, photos=photos, asked=asked_, good=good, gain=S[k, i, j] - here, frame=(t, a, n), votes=[dict(photo=v["photo"], side=v["side"], yes=y, shift=v["shift"], seen=v["seen"]) for v, y in zip(votes, yes)])


def spaced(P):
    P = np.asarray(P["points"] if isinstance(P, dict) else P, float)
    s = edit.measure(P)
    return np.stack([np.interp(np.linspace(0, s[-1], int(s[-1] / STEP) + 1), s, c) for c in P.T], 1) if s[-1] > STEP else P


def past(P, C, N, tree):
    """The line carried straight on over the metal from its last point"""
    k = min(len(P) - 1, int(60 / STEP))
    way = P[-1] - P[-1 - k]
    way /= np.linalg.norm(way) + 1e-9
    out, p = [P[-1]], P[-1]
    for _ in range(int(ON / STEP)):
        i = tree.query(p + way * STEP, k=6)[1]
        n = N[i].mean(0)
        n /= np.linalg.norm(n) + 1e-9
        way = way - (way @ n) * n
        way /= np.linalg.norm(way) + 1e-9
        q = p + way * STEP
        q = q - ((q - C[i[0]]) @ n) * n
        if np.linalg.norm(q - C[i[0]]) > 40 or q[1] < 0:  # the metal ends here
            break
        out.append(q)
        p = q
    return np.array(out)


def runs(ok, most=2):
    """How many places from the start on are good, small holes forgiven"""
    last, bad = 0, 0
    for i, x in enumerate(ok):
        bad = 0 if x else bad + 1
        if bad > most:
            break
        last = i + 1 if x else last
    return last


def run(src, dst):
    spec, base = read(src), src.parent
    check(not set(spec) - {"body", "cameras", "images", "views", "lines", "drawn"} and {"body", "cameras", "images"} <= set(spec), "plumb.json holds body, cameras, images, and if needed views, lines, drawn")
    folder = (base / spec["body"]).resolve(strict=True)
    cams = read((base / spec["cameras"]).resolve(strict=True))
    cams = cams.get("cameras", cams)
    X, q, owner, C, N = witness.metal(folder)
    tree = cKDTree(C)
    eyes, edges, dark, photos = [], {}, {}, {}
    for v, f in witness.pictures(base, spec.get("views"), cams, spec["images"]).items():
        im = cv.imread(str(f))
        check(im is not None and im.shape[1] == cams[v]["width"], f"{v}: the photo is not the one its camera was solved for")
        eyes.append(witness.Look(v, cams[v], im, X, q, owner))
        edges[v], dark[v], photos[v] = slopes(im, 1.0), hollows(im, 1.2), im
    check(len(eyes) >= 3, "plumb needs three photos with solved cameras, one of them from another end of the car")
    drawn = read((base / spec["drawn"]).resolve(strict=True)) if spec.get("drawn") else read(folder / "lines.json")
    if "panels" in drawn:  # a plan
        drawn = read(((base / spec["drawn"]).parent / drawn["lines"]).resolve(strict=True)) if isinstance(drawn["lines"], str) else drawn["lines"]
    joints = {r["line"] for r in read(folder / "gaps.json")}
    told = read(folder / "report.json").get("character_lines", []) if (folder / "report.json").is_file() else []
    round_ = {r["line"]: float(r.get("asked_radius_mm") or 0) for r in told}
    lines = {n: spaced(P) for n, P in drawn.items() if not n.startswith(("F_", "C_"))}
    want, issues, rows, show = spec.get("lines") or ["*"], [], [], []
    for n, P in lines.items():
        if len(P) * STEP < 80 or not any(fnmatchcase(n, w) for w in want):
            continue
        r = sweep(eyes, dark if n in joints else edges, P, C, N, tree)
        if r is None:
            continue
        g, half = r["good"], round_.get(n, 0.0) / 2 if n not in joints else 0.0
        off = np.where(r["out"] < 0, np.minimum(r["out"] + half, 0), r["out"])  # what is left when the light may stand behind the metal
        sure = g & (np.abs(off) > np.maximum(4.0, r["wide"] + 2))
        row = dict(line=n, kind="joint" if n in joints else "crease" if n in round_ else "edge", length_mm=round(STEP * (len(P) - 1)), known=round(float(g.mean()), 2),
                   out_mm=round(float(np.median(r["out"][g])), 1) if g.any() else None, light_behind_mm=round(half, 1),
                   places=[dict(at_mm=P[i].round().astype(int).tolist(), out_mm=round(float(r["out"][i]), 1), aside_mm=round(float(r["aside"][i]), 1), unsure_mm=float(r["wide"][i]), photos=int(r["photos"][i]), of=int(r["asked"][i])) for i in range(0, len(P), 5) if g[i]])
        if sure.sum() * STEP >= 60 and g.mean() >= 0.3 and half <= SOFT / 2:
            i = np.flatnonzero(sure)[np.abs(off[sure]).argmax()]
            x = float(np.median(off[sure]))
            row["wrong_mm"] = round(x, 1)
            flag(issues, "LINE_DEPTH", n, f"{sure.sum() * STEP:.0f} mm of this line lie {abs(x):.0f} mm too far {'in' if x > 0 else 'out'}, worst at {P[i].round().astype(int).tolist()}: photos from the front see its edge on one side of it, those from behind on the other. Move it in depth there, or draw it again with `stroke`", "REVIEW")
            show.append((abs(x) * sure.sum(), n, P, r))
        if n in round_:
            for end, Q in ((0, P[::-1]), (1, P)):
                if min((np.linalg.norm(o - Q[-1], axis=1).min() for m, o in lines.items() if m != n), default=99) < 9:
                    continue
                E = past(Q, C, N, tree)
                more = sweep(eyes, edges, E, C, N, tree) if len(E) * STEP > 60 else None
                k = runs(more["good"] & (more["gain"] > -0.05)) if more else 0
                if k * STEP >= 40:
                    a = more["frame"][1]
                    to = (E[k - 1] + more["aside"][k - 1] * a[k - 1]).round().astype(int).tolist()
                    row.setdefault("goes_on", []).append(dict(end="end" if end else "start", mm=round(k * STEP), to_mm=to))
                    flag(issues, "LINE_GOES_ON", n, f"At its {'end' if end else 'start'} the photos show the edge for another {k * STEP:.0f} mm, to about {to}. Draw it to where it dies out", "REVIEW")
                    show.append((9 * k, n + " goes on", E, more))
        rows.append(row)
    sheet = []
    for _, n, P, r in sorted(show, key=lambda x: -x[0])[:8]:
        votes = sorted((v for v in r["votes"] if v["yes"].sum() > 0.4 * len(P)), key=lambda v: float(np.median(v["shift"][v["yes"]])))
        for v in ([votes[0], votes[-1]] if len(votes) > 1 else votes):
            e = next(e for e in eyes if e.name == v["photo"])
            Q = P * [1, -1 if v["side"] == "left" else 1, 1]
            Q = np.stack([np.interp(np.arange(0, len(Q) - 1, 2 / STEP), np.arange(len(Q)), c) for c in Q.T], 1)
            strip_ = witness.unrolled(e, photos[e.name], Q, witness.frame(Q, C, N, tree)[1])
            head = np.full((20, strip_.shape[1], 3), 255, np.uint8)
            cv.putText(head, f"{n}   {v['photo']} {v['side']}   {STEP * (len(P) - 1):.0f} mm long, 64 mm high, the line runs through the middle", (6, 15), 0, 0.45, (0, 0, 0), 1, cv.LINE_AA)
            sheet += [head, strip_]
    if sheet:
        cv.imwrite(str(dst / "strips.jpg"), np.vstack(sheet), [cv.IMWRITE_JPEG_QUALITY, 90])
    known = [r for r in rows if r["kind"] == "joint" and r["known"] > 0.3]
    report = dict(status=result(issues), issues=issues, lines=rows,
                  brief=dict(lines=len(rows), wrong=sum("wrong_mm" in r for r in rows), go_on=sum("goes_on" in r for r in rows), joints_off_mm=round(float(np.median([abs(r["out_mm"]) for r in known])), 1) if known else None,
                             look_at="strips.jpg" if sheet else None, next="joints_off_mm says how far cameras and metal agree at all: above 4 mm solve the cameras first. Then the longest lines"))
    write(dst / "report.json", report)
    return report
