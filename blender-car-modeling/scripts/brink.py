"""Does the car end where the photo says it ends? The outline of the finished body against the outline in the photo, in mm.

A joint is caught by its dark line. A spoiler that is black on black, or a pane that bulges too far, has no line to be caught by, but against the sky it has an edge.
Where the picture of the model through the same camera ends somewhere else than the sheet does, another part stands there, a rail or a mirror, and nothing is said."""

import cv2 as cv
import numpy as np
import witness
from quality import flag
from tracer import shoot

ALONG, HALF, REACH = 5.0, 34.0, 18.0  # mm: along the outline, how far to each side it is looked at, how far beside the model it may lie
OFF, LONG = 4.0, 80.0  # mm: what counts, and over which length


def rims(eye, low):
    """The outline of the body in one photo: places and outward directions in photo pixels, mm per pixel, the place on the car. Without the edge of the picture and what stands on the road"""
    e = eye.e
    k = e.k * float(np.clip(2400 / max(e.box[2] - e.box[0], e.box[3] - e.box[1]) / e.k, 1, 4))
    ids = e.body.seen(e.c, e.size, k)
    h, w = ids.shape
    mask = cv.morphologyEx((ids >= 0).astype(np.uint8), cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    out = []
    for loop in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]:
        p = loop[:, 0].astype(np.float32)
        if len(p) < 300:
            continue
        p = np.stack([cv.GaussianBlur(np.r_[c[-20:], c, c[:20]].reshape(-1, 1), (1, 13), 2.5)[20:-20, 0] for c in p.T], 1).astype(float)
        t = np.roll(p, -4, 0) - np.roll(p, 4, 0)
        t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9
        n = np.stack([t[:, 1], -t[:, 0]], 1)
        inside = lambda s: mask[np.clip((p + s * 6 * n)[:, 1].round().astype(int), 0, h - 1), np.clip((p + s * 6 * n)[:, 0].round().astype(int), 0, w - 1)]
        if inside(1).mean() > inside(-1).mean():
            n = -n
        i = np.clip((p - 4 * n).round().astype(int), 0, [w - 1, h - 1])
        f = ids[i[:, 1], i[:, 0]]
        at = e.mid[np.maximum(f, 0)]
        mm = np.linalg.norm(at - e.eye, axis=1) / e.cam["f_px"] / k
        ok = (f >= 0) & (at[:, 2] > low) & (p > 5).all(1) & (p < [w - 6, h - 6]).all(1)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1) * mm[1:])]
        j = np.searchsorted(s, np.arange(0, s[-1], ALONG)).clip(0, len(p) - 1)
        f = np.maximum(f, 0)[j]
        out.append(dict(p=p[j] / k, n=n[j], mm=mm[j] * k, at=at[j], ok=ok[j], panel=e.of[f], up=e.body.n[f]))
    return out


def edge(lin, r, far):
    """Where the picture itself ends the car: mm outwards from the outline of the model, and how clear that is"""
    from pull import step

    u = np.arange(-HALF, HALF + witness.STEP / 2, witness.STEP)
    X = r["p"][:, None] + r["n"][:, None] * (u[None, :, None] / r["mm"][:, None, None])
    I = cv.remap(lin, X[..., 0].astype(np.float32), X[..., 1].astype(np.float32), cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
    off, much = np.full(len(r["p"]), np.nan), np.zeros(len(r["p"]))
    turn = np.flatnonzero(np.diff(np.r_[False, r["ok"], False].astype(int)))
    near = np.abs(u) <= far
    for a, b in zip(turn[::2], turn[1::2]):
        if (b - a) * ALONG < LONG:
            continue
        m = float(np.median(r["mm"][a:b]))
        J = cv.GaussianBlur(I[a:b], (0, 0), sigmaX=1e-3 + 0.35 * m / witness.STEP, sigmaY=12 / ALONG)
        R = np.abs(step(J, max(5.0, 2.0 * m)))
        way = witness.track(R[:, near], u[near], far)
        i = np.flatnonzero(near)[way]
        off[a:b], much[a:b] = u[i], R[np.arange(b - a), i]
        much[a:b][np.abs(u[i]) > far - 1] = 0
    return off, much


def ask(eye, low, twin=None):
    """Stretches where photo and model end in different places"""
    out, seen, long = [], [], 0.0
    for r in rims(eye, low):
        off, much = edge(eye.lin, r, REACH)
        ok = much > 0.12
        if twin is not None:
            own, sure = edge(twin, r, REACH)
            ok &= (sure > 0.12) & (np.abs(own) < 2.5)
            off = off - np.where(np.isfinite(own), own, 0)
        k = np.flatnonzero(ok)
        if len(k) < LONG / ALONG:
            continue
        calm = np.full(len(off), np.nan)
        half = int(30 / ALONG)
        for i in k:
            near = np.arange(max(0, i - half), min(len(off), i + half + 1))
            near = near[ok[near]]
            if len(near) > half:
                calm[i] = np.median(off[near])
        good = np.isfinite(calm)
        seen.append(calm[good])
        long += good.sum() * ALONG
        for sign in (1, -1):
            wide = np.flatnonzero(np.diff(np.r_[False, np.nan_to_num(sign * calm) > OFF, False].astype(int)))
            for a, b in zip(wide[::2], wide[1::2]):
                if (b - a) * ALONG >= LONG:
                    m = slice(a, b)
                    names, count = np.unique(r["panel"][m], return_counts=True)
                    out.append(dict(photo=eye.name, mm=round(float(np.median(calm[m])), 1), most_mm=round(float(calm[m][np.abs(calm[m]).argmax()]), 1), length_mm=round((b - a) * ALONG), panels=names[np.argsort(-count)][:3].tolist(), from_mm=r["at"][a].round().astype(int).tolist(), to_mm=r["at"][b - 1].round().astype(int).tolist(), clear=round(float(np.median(much[m])), 2), px=[r["p"][m][:: max(1, (b - a) // 12)].round(1).tolist(), (r["p"] + r["n"] * (calm / r["mm"])[:, None])[m][:: max(1, (b - a) // 12)].round(1).tolist()]))  # fmt: skip
    every = np.concatenate(seen) if seen else np.zeros(0)
    return dict(photo=eye.name, seen_mm=round(long), off_mm=round(float(np.median(np.abs(every))), 1) if len(every) else None, places=sorted(out, key=lambda x: -abs(x["mm"]) * x["length_mm"]))


def readings(eyes, twins, low, lines, panels):
    """Every clear place of every outline, and which lines carry the sheet there: the borders of the panel, near ones more than far ones. What the photo says about the sheet is so said to its lines"""
    from pull import carried

    out = []
    for j, e in enumerate(eyes):
        M = np.asarray(e.e.cam["matrix_world"], float)[:3, :3]
        for r in rims(e, low):
            off, much = edge(e.lin, r, REACH)
            ok = much > 0.12
            if e.name in twins:
                own, sure = edge(twins[e.name], r, REACH)
                ok &= (sure > 0.12) & (np.abs(own) < 2.5)
                off = off - np.where(np.isfinite(own), own, 0)
            ok &= np.isfinite(off)
            turn = np.flatnonzero(np.diff(np.r_[False, ok, False].astype(int)))
            for a, b in zip(turn[::2], turn[1::2]):
                if (b - a) * ALONG < LONG:
                    continue
                for c in range(a, b, 24):  # 120 mm speak with one voice
                    k = np.arange(c, min(c + 24, b))[::2]
                    if len(k) < 6:
                        continue
                    way = r["n"][k, :1] * M[:, 0] - r["n"][k, 1:] * M[:, 1]
                    ray = r["at"][k] - e.e.eye
                    ray /= np.linalg.norm(ray, axis=1)[:, None]
                    way -= np.einsum("ij,ij->i", way, ray)[:, None] * ray
                    p, cam = shoot(e.e.c, e.e.size, r["at"][k]), []
                    for i in range(7):
                        d = 1e-4 if i < 3 else 1e-3
                        c7 = np.array(e.e.c, float)
                        c7[i] += d
                        cam.append(np.einsum("ij,ij->i", (shoot(c7, e.e.size, r["at"][k]) - p) / d, r["n"][k]) * r["mm"][k])
                    trust = np.clip((np.median(much[k]) - 0.08) / 0.25, 0, 1) / np.hypot(2.0, 0.5 * r["mm"][k])
                    out.append(dict(photo=j, at=r["at"][k], way=way, panel=r["panel"][k], up=r["up"][k], off=off[k], w=trust, cam=np.stack(cam, 1), carry=carried(r["at"][k], r["panel"][k], lines, panels)))
    return out


def agreed(rims, cam, names, near=160.0, alike=6.0):
    """The readings two photos share, as places the sheet has to reach: the lines have gone where they belong, but between them a sheet has a crown of its own, and only the outline shows it.
    A photo that is alone counts half, one that contradicts the others is a tree or a mirror and does not count"""
    flip = lambda X: X * np.where(X[..., 1:2] < 0, [1, -1, 1], 1)
    rows = []
    for o in rims:
        side = np.where(o["at"][:, 1:2] < 0, [1, -1, 1], 1)
        rows.append(dict(photo=o["photo"], left=o["at"][:, 1].mean() < 0, at=o["at"] * side, way=o["way"] * side, up=o["up"] * side, panel=o["panel"], mm=o["off"] - o["cam"] @ cam[o["photo"]], w=o["w"]))
    out, told = [], dict(kept=0, alone=0, contradicted=0)
    for i, a in enumerate(rows):
        m, x, v = np.median(a["mm"]), a["at"].mean(0), a["way"].mean(0)
        others = [np.median(b["mm"]) for j, b in enumerate(rows) if (b["photo"], b["left"]) != (a["photo"], a["left"]) and np.linalg.norm(b["at"].mean(0) - x) < near and b["way"].mean(0) @ v > 0.8]
        close = sum(abs(o - m) < alike for o in others)
        # alone, but along 300 mm of one panel the same: no branch runs so true
        run = sum(b["photo"] == a["photo"] and b["left"] == a["left"] and b["panel"][0] == a["panel"][0] and np.linalg.norm(b["at"].mean(0) - x) < 2 * near and abs(np.median(b["mm"]) - m) < 3 for b in rows)
        if others and close * 2 < len(others) or not others and abs(m) > 8 and run < 3:
            told["contradicted" if others else "alone"] += 1
            continue
        told["kept"] += 1
        sure = float(1.0 if close > 1 else 1.3 if close else 2.0)  # mm. The light on a panel speaks in thousands of squares, the outline in a few places. It must be heard all the same
        for p, w, n, q, d in zip(a["at"], a["way"], a["up"], a["panel"], a["mm"]):
            out.append(dict(at=p.round(3).tolist(), half=-1.0 if a["left"] else 1.0, out=w.round(4).tolist(), mm=round(float(d), 2), sure=sure, panel=str(q), photo=names[a["photo"]], round=bool(abs(n @ w) > 0.85), agreed=bool(close)))
    return out, told


def run(eyes, twins, low):
    return [ask(e, low, twins.get(e.name)) for e in eyes]


def told(rows, issues):
    """Two photos that see the same panel end elsewhere are a finding, one alone is a question"""
    of = {}
    for r in rows:
        for x in r["places"]:
            of.setdefault((x["panels"][0], x["mm"] > 0), []).append(x)
    for (panel, out), xs in of.items():
        x = max(xs, key=lambda x: abs(x["mm"]) * x["length_mm"])
        way = "outside" if out else "inside"
        flag(issues, "OUTLINE_NOT_LIKE_PHOTO", panel, f"In {', '.join(sorted({x['photo'] for x in xs}))} the car ends {abs(x['mm'])} mm {way} the model, over {x['length_mm']} mm. No line tells you that. Look at outline.jpg: if it is the car and not a tree behind it, move the lines there square to the view, in depth.", "REVIEW", mm=abs(x["mm"]), at_mm=x["from_mm"])


def picture(eyes, photos, rows, most=8):
    """Each place cut out of its photo: red ends the model, green the car"""
    tiles = []
    for x in sorted((x for r in rows for x in r["places"]), key=lambda x: -abs(x["mm"]) * min(x["length_mm"], 600))[:most]:
        im = photos[x["photo"]]
        a, b = np.array(x["px"][0]), np.array(x["px"][1])
        lo, hi = np.minimum(a.min(0), b.min(0)), np.maximum(a.max(0), b.max(0))
        mid, size = (lo + hi) / 2, max(40.0, 1.25 * (hi - lo).max())
        k = 420 / size
        M = np.array([[k, 0, 210 - mid[0] * k], [0, k, 210 - mid[1] * k]])
        t = cv.warpAffine(im[..., :3], M, (420, 420), flags=cv.INTER_CUBIC if k > 1 else cv.INTER_AREA, borderMode=cv.BORDER_REPLICATE)
        bare = t.copy()
        for q, c in ((a, (0, 0, 255)), (b, (0, 220, 0))):
            cv.polylines(t, [np.round((q * k + M[:, 2]) * 8).astype(int)], False, c, 2, cv.LINE_AA, 3)
        cv.putText(t, f"{x['photo']} {x['panels'][0]} {x['mm']:+} mm", (6, 20), 0, 0.55, (0, 0, 0), 3, cv.LINE_AA)
        cv.putText(t, f"{x['photo']} {x['panels'][0]} {x['mm']:+} mm", (6, 20), 0, 0.55, (255, 255, 255), 1, cv.LINE_AA)
        tiles.append(np.vstack([bare, t]))
    if not tiles:
        return None
    n = min(4, len(tiles))
    tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % n)
    return np.vstack([np.hstack(tiles[i : i + n]) for i in range(0, len(tiles), n)])
