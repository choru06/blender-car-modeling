"""Does the car end where the photo says it ends? The outline of the finished body against the outline in the photo, in mm.

A joint is caught by its dark line. A spoiler that is black on black, or a pane that bulges too far, has no line to be caught by, but against the sky it has an edge.
Where the picture of the model through the same camera ends somewhere else than the sheet does, another part stands there, a rail or a mirror, and nothing is said."""

import cv2 as cv
import numpy as np
import witness
from quality import flag
from scipy.spatial import cKDTree
from tracer import shoot

ALONG, HALF, REACH = 5.0, 34.0, 18.0  # mm: along the outline, how far to each side it is looked at, how far beside the model it may lie
OFF, LONG = 4.0, 80.0  # mm: what counts, and over which length
PART = 4.0  # mm the model may end beside its own sheet. More is another part, a rail or a mirror


def rims(eye, low):
    """The outline of the body in one photo: places and outward directions in photo pixels, mm per pixel, the place on the car. Without the edge of the picture and what stands on the road"""
    e = eye.e
    k = e.k * float(np.clip(2400 / max(e.box[2] - e.box[0], e.box[3] - e.box[1]) / e.k, 1, 4))
    ids = e.body.seen(e.c, e.size, k)
    h, w = ids.shape
    mask = cv.morphologyEx((ids >= 0).astype(np.uint8), cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    out, soft = [], mask.astype(np.float32)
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
        p = p + n * np.nan_to_num(crossing(soft, p, n, np.arange(-3, 3.01, 0.25)))[:, None]  # a contour runs through the middle of the last pixels, the car ends at their far side
        f = ids[i[:, 1], i[:, 0]]
        at = e.mid[np.maximum(f, 0)]
        mm = np.linalg.norm(at - e.eye, axis=1) / e.cam["f_px"] / k
        ok = (f >= 0) & (at[:, 2] > low) & (p > 5).all(1) & (p < [w - 6, h - 6]).all(1)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1) * mm[1:])]
        j = np.searchsorted(s, np.arange(0, s[-1], ALONG)).clip(0, len(p) - 1)
        f = np.maximum(f, 0)[j]
        out.append(dict(p=p[j] / k, n=n[j], mm=mm[j] * k, at=at[j], ok=ok[j], panel=e.of[f], up=e.body.n[f]))
    return out


def crossing(mask, p, n, u):
    """Where a mask from 1 to 0 ends the car, along n from p: the place nearest to 0, nan where there is none"""
    X = p[:, None] + n[:, None] * (u[None, :, None] if u.ndim == 1 else u[..., None])
    u = np.broadcast_to(u, X.shape[:2])
    I = cv.remap(mask, X[..., 0].astype(np.float32), X[..., 1].astype(np.float32), cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    a, b = I[:, :-1], I[:, 1:]
    out = (a >= 0.5) & (b < 0.5)
    at = np.where(out, u[:, :-1] + (a - 0.5) / np.maximum(a - b, 1e-6) * (u[:, 1:] - u[:, :-1]), np.nan)
    k = np.where(np.isfinite(at), np.abs(at), 1e9).argmin(1)
    return at[np.arange(len(at)), k]


def end_of_model(twin, r, far):
    """Where the picture of the model ends it, in the same mm, and where that can be relied on. A mask knows it to a part of a pixel. In a picture with a background it is looked for like in the photo"""
    if isinstance(twin, dict):
        u = np.arange(-HALF, HALF + 0.25, 0.5)
        own = crossing(twin["mask"], r["p"], r["n"], u[None] / r["mm"][:, None])
        return own, np.isfinite(own) & (np.abs(own) < PART)
    own, sure = edge(twin, r, far)
    return own, (sure > 0.12) & (np.abs(own) < 2.5)


def outermost(R, u):
    """The car ends at the last edge that runs along with it, not at the strongest one: beside a bright pillar edge lies black rubber, and black against glass is the stronger contrast.
    What lies behind the car has edges as well, but none that keeps its distance for long. -> for every place the edge that is meant, nan where there is none"""
    n, m = R.shape
    wide = cv.dilate(R.astype(np.float32), np.ones((1, 5), np.uint8))  # it may run a little askew
    want = np.full(n, np.nan)
    size = int(LONG / ALONG) * 2
    for a in range(0, n, size // 2):
        a = max(0, min(a, n - size))
        P = np.percentile(wide[a : a + size], 25, axis=0)
        P = cv.GaussianBlur(P.reshape(1, -1), (0, 0), 1.0)[0]
        peak = np.flatnonzero((P[1:-1] >= P[:-2]) & (P[1:-1] >= P[2:]) & (P[1:-1] > max(0.07, 0.25 * P.max()))) + 1
        if len(peak):
            want[a : a + size] = np.fmax(want[a : a + size], u[peak[-1]])
    return want


def edge(lin, r, far):
    """Where the picture itself ends the car: mm outwards from the outline of the model, and how clear that is"""
    from witness import step

    u = np.arange(-HALF, HALF + witness.STEP / 2, witness.STEP)
    X = r["p"][:, None] + r["n"][:, None] * (u[None, :, None] / r["mm"][:, None, None])
    I = cv.remap(lin, X[..., 0].astype(np.float32), X[..., 1].astype(np.float32), cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE).reshape(*X.shape[:2], -1)
    off, much = np.full(len(r["p"]), np.nan), np.zeros(len(r["p"]))
    turn = np.flatnonzero(np.diff(np.r_[False, r["ok"], False].astype(int)))
    near = np.abs(u) <= far
    for a, b in zip(turn[::2], turn[1::2]):
        if (b - a) * ALONG < 2 * LONG:
            continue
        m = float(np.median(r["mm"][a:b]))
        # a brown lamp before a blue wall is as light as the wall. Its colour is not
        J = [cv.GaussianBlur(I[a:b, :, c], (0, 0), sigmaX=1e-3 + 0.35 * m / witness.STEP, sigmaY=12 / ALONG) for c in range(I.shape[2])]
        R = np.max([np.abs(step(x, max(3.0, 1.4 * m))) for x in J], 0)[:, near]
        want = outermost(R, u[near])
        beside = np.abs(u[near][None] - np.nan_to_num(want)[:, None]) > 4.0
        top = R >= cv.dilate(R.astype(np.float32), np.ones((1, 5), np.uint8)) - 1e-6  # the flank of a stronger edge beside it is no edge
        way = witness.track(np.where(beside, 0.0, np.where(cv.dilate(top.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, R, 0.2 * R)), u[near], far)
        i = np.flatnonzero(near)[way]
        off[a:b], much[a:b] = u[i], R[np.arange(b - a), way]
        much[a:b][(np.abs(u[i]) > far - 1) | ~np.isfinite(want)] = 0
    return off, much


def looked(eye, low, twin=None):
    """Every outline of the car in one photo, and how many calm mm the photo ends the car beside the model. nan where nothing can be said"""
    for r in rims(eye, low):
        off, much = edge(eye.tones, r, REACH)
        ok = much > 0.12
        if twin is not None:
            own, sure = end_of_model(twin, r, REACH)
            ok &= sure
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
        yield r, calm, much


def ask(eye, low, twin=None, look=None):
    """Stretches where photo and model end in different places"""
    out, seen, long = [], [], 0.0
    for r, calm, much in looked(eye, low, twin) if look is None else look:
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


def air(views, own, P, foot, up, sign):
    """Lines of sight touch a round crown each at another place, so they cross outside of it, 10 mm and more over a pillar. The model has that air over its own crown, too: the same photos,
    with the model's outline instead of the car's, say how much. Without that a crown that lies right is pushed out again every round. -> mm to take off at each point of P"""
    import stroke

    try:
        Q = stroke.even(stroke.solve([(v, p) for (v, _), p in zip(views, own)], None, n=30)[0], 200)
    except (ValueError, np.linalg.LinAlgError):
        return 0.0
    d, i = cKDTree(Q).query(P)
    h = sign * ((Q[i] - foot) * up).sum(1)
    return sign * np.where(d < 60, np.clip(h, 0, 1.6 * REACH), 0.0)


def voted(said, P, foot, up, h, near=70.0, step=6):
    """Only photos that end the car beside the model have drawn the curve. Those in which it ends where it should have a vote, too: five photos wanted a pillar 9 mm further out and six were content with it,
    so it went out, and back again in the next round. Every reading is one number along its own direction, and two or three numbers are the move of a place. The one move most photos agree with counts.
    said: (places, ways out, mm) of every outline of every photo, all on the right half. h: what the crossing says, kept where fewer than three photos have looked at the place itself"""
    along = np.gradient(P, axis=0)
    along /= np.linalg.norm(along, axis=1)[:, None] + 1e-9
    trees = [cKDTree(at) for at, _, _ in said]
    at, new = [], []
    for k in np.unique(np.r_[np.arange(0, len(P), step), len(P) - 1]):
        W, m = [], []
        for t, (_, way, mm) in zip(trees, said):
            i = t.query_ball_point(foot[k], near)
            if len(i) * ALONG >= 20:
                w = way[i].mean(0)
                if w @ up[k] > 0.35:  # what is seen edge on from below says nothing about the top
                    W.append(w), m.append(np.median(mm[i]))
        if len(W) < 3:
            continue
        W, m = np.array(W), np.array(m)
        W = W - (W @ along[k])[:, None] * along[k]
        d = np.zeros(3)
        for _ in range(40):  # least sum of the mere distances: a tree does not pull harder because it is farther off
            q = 1 / np.maximum(np.abs(W @ d - m), 1.0)
            d = np.linalg.solve((W * q[:, None]).T @ W + 0.05 * np.eye(3), (W * q[:, None]).T @ m)
        at.append(k), new.append(d @ up[k])
    if len(at) < 2:
        return h
    k = np.arange(len(P))
    asked = np.interp(k, at, new)
    far = np.abs(k[:, None] - np.array(at)[None]).min(1) > step
    return np.where(far, h, asked)


def crossed(eyes, looks, skin, near=160.0, sure_px=1.6):
    """Where three photos and more end the car beside the model, their outlines cross in space, and that is where it really ends: a lamp that stands out like a pod, the crown of a pillar.
    One outline alone is given to the sheet it happens to pass, 15 cm before the part that is meant. A handrail behind the car crosses with nothing.
    -> [the curve in mm on the right half, how far it stands off the skin there, the panel it belongs to, the photos]"""
    import stroke

    mid, up, owner = skin
    tree, rows, out, said = cKDTree(mid), [], [], []
    for e, look in zip(eyes, looks):
        turn = np.asarray(e.e.cam["matrix_world"], float)[:3, :3]
        for r, calm, _ in look:
            k = np.flatnonzero(np.isfinite(calm))
            half = np.where(r["at"][k, 1:2] < 0, [1.0, -1.0, 1.0], 1.0)
            for right in (True, False):
                i = (half[:, 1] > 0) == right
                if i.any():
                    said.append((r["at"][k][i] * half[i], (r["n"][k, :1] * turn[:, 0] - r["n"][k, 1:] * turn[:, 1])[i] * half[i], calm[k][i]))
            for sign in (1, -1):
                wide = np.flatnonzero(np.diff(np.r_[False, np.nan_to_num(sign * calm) > OFF, False].astype(int)))
                for a, b in zip(wide[::2], wide[1::2]):
                    if (b - a) * ALONG >= 60:
                        k = np.arange(a, b)
                        side = 1.0 if r["at"][k, 1].mean() > 0 else -1.0
                        rows.append(dict(eye=e, side=side, sign=sign, at=r["at"][k] * [1, side, 1], px=(r["p"] + r["n"] * (calm / r["mm"])[:, None])[k], own=r["p"][k], scale=float(np.median(r["mm"][k]))))
    free = sorted(range(len(rows)), key=lambda i: -len(rows[i]["at"]))
    while free:
        i = free.pop(0)
        a = rows[i]
        T = cKDTree(a["at"])
        team = [i] + [j for j in free if rows[j]["sign"] == a["sign"] and rows[j]["eye"] is not a["eye"] and (T.query(rows[j]["at"])[0] < near).sum() * ALONG >= 50]
        while len({rows[j]["eye"].name for j in team}) >= 3:
            views = [(stroke.View(rows[j]["eye"].e.cam, rows[j]["side"]), rows[j]["px"]) for j in team]
            try:
                P, _, unsure = stroke.solve(views, None, n=30)
            except (ValueError, np.linalg.LinAlgError):
                break
            off = np.array([np.median(cKDTree(v.px(stroke.even(P, 300))).query(p)[0]) for v, p in views])
            worst = int(off.argmax())
            if off[worst] <= max(sure_px, 3.0 / rows[team[worst]]["scale"]):
                d, f = tree.query(P)
                h = ((P - mid[f]) * up[f]).sum(1)
                k = (d < 60) & (np.sign(h) == a["sign"]) & (np.abs(h) < 1.6 * REACH)  # round a corner the lines of sight part, and what they still seem to cross in lies in the air
                h = h - air(views, [rows[j]["own"] for j in team], P, mid[f], up[f], a["sign"])
                h = voted(said, P, mid[f], up[f], h)
                if np.median(unsure) < 8 and k.mean() > 0.7 and a["sign"] * np.median(h[k]) > OFF:
                    names, count = np.unique(owner[f[k]], return_counts=True)
                    out.append(dict(points_mm=P[k].round(1).tolist(), on_mm=mid[f[k]].round(1).tolist(), out=up[f[k]].round(4).tolist(), mm=round(float(np.median(h[k])), 1), each_mm=h[k].round(1).tolist(), panels=[str(n) for n in names[np.argsort(-count)]], owner=[str(o) for o in owner[f[k]]],
                                    photos=sorted({rows[j]["eye"].name for j in team}), px=round(float(off.max()), 1), length_mm=round(float(np.linalg.norm(np.diff(P[k], axis=0), axis=1).sum()))))  # fmt: skip
                free = [j for j in free if j not in team]
                break
            if worst == 0 and len(team) < 5:
                break
            team.pop(worst)
    sure = []
    for x in sorted(out, key=lambda x: (-len(x["photos"]), -abs(x["mm"]) * x["length_mm"])):  # where most photos agree the others have looked past the car
        if not any((cKDTree(y["points_mm"]).query(x["points_mm"])[0] < 80).mean() > 0.5 for y in sure):
            sure.append(x)
    return sorted(sure, key=lambda x: -abs(x["mm"]) * x["length_mm"])


def given(found, stands, near=120.0):
    """What stands off the skin goes to the sheet it stands on. The single readings around it, which passed it to a neighbour or spoke against it, are silent"""
    if not stands:
        return found
    T = cKDTree(np.vstack([x["on_mm"] for x in stands]))
    holds = {o for x in stands for o in x["owner"]}
    out = [f for f in found if f["panel"] not in holds or T.query(np.abs(np.array(f["at"]) * [0, 1, 0]) + np.array(f["at"]) * [1, 0, 1])[0] > near]
    for x in stands:
        for at, way, mm, panel in zip(x["on_mm"], x["out"], x["each_mm"], x["owner"]):
            out.append(dict(at=at, half=1.0, out=way, mm=mm, sure=0.25, panel=panel, photo="+".join(x["photos"]), round=True, agreed=True))
    return out


def instead(e, at, way, off, panel, panes, skin):
    """A pane never stands out beyond its frame. Where a photo shows the car further out than the glass, it is the pillar beside it that is still too flat: what the photo says goes to the pillar, at the place nearest to the line of sight"""
    names, count = np.unique(panel, return_counts=True)
    p = str(names[count.argmax()])
    near = panes.get(p)
    if not near or np.median(off) < 2.0:
        return None
    mid, up, owner = skin
    f = np.flatnonzero(np.isin(owner, sorted(near)) & (mid[:, 1] * np.sign(at[:, 1].mean()) > 0) & (np.linalg.norm(mid - at.mean(0), axis=1) < 400))
    if len(f) < 4:
        return None
    X = at + way * off[:, None]
    ray = X - e.e.eye
    ray /= np.linalg.norm(ray, axis=1)[:, None]
    d = X[:, None] - mid[f][None]
    d -= np.einsum("nfk,nk->nf", d, ray)[..., None] * ray[:, None]  # from each face straight to the line of sight
    i = np.linalg.norm(d, axis=2).argmin(1)
    h, n = d[np.arange(len(X)), i], up[f[i]]
    mm = np.linalg.norm(h, axis=1)
    if np.median(mm) > 45:
        return None
    sign = np.where(np.einsum("ij,ij->i", h, n) < 0, -1.0, 1.0)
    return mid[f[i]], h / (mm[:, None] + 1e-9) * sign[:, None], mm * sign, owner[f[i]], n


def readings(eyes, twins, low, lines, panels, panes=None, skin=None, read=()):
    """Every clear place of every outline, and which lines carry the sheet there: the borders of the panel, near ones more than far ones. What the photo says about the sheet is so said to its lines"""
    from pull import carried

    out = []
    for j, e in enumerate(eyes):
        M = np.asarray(e.e.cam["matrix_world"], float)[:3, :3]
        for r in rims(e, low):
            off, much = edge(e.tones, r, REACH)
            ok = much > 0.12
            if e.name in twins:
                own, sure = end_of_model(twins[e.name], r, REACH)
                ok &= sure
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
                    at, gap, who, up = r["at"][k], off[k], r["panel"][k], r["up"][k]
                    other = instead(e, at, way, gap, who, panes, skin) if panes else None
                    if other:
                        at, way, gap, who, up = other
                    p, cam = shoot(e.e.c, e.e.size, r["at"][k]), []
                    for i in range(7):
                        d = 1e-4 if i < 3 else 1e-3
                        c7 = np.array(e.e.c, float)
                        c7[i] += d
                        cam.append(np.einsum("ij,ij->i", (shoot(c7, e.e.size, r["at"][k]) - p) / d, r["n"][k]) * r["mm"][k])
                    trust = np.clip((np.median(much[k]) - 0.08) / 0.25, 0, 1) / np.hypot(2.0, 0.5 * r["mm"][k])
                    carry, part = carried(at, who, lines, panels, read=read)
                    out.append(dict(photo=j, at=at, way=way, panel=who, up=up, off=gap, w=trust, part=part, cam=np.stack(cam, 1), carry=carry, frame=bool(other)))
    return out


def one_sheet(rims, cam, alike=6.0, sway=3.0):
    """One panel is one calm sheet: how far it lies from the photos may tilt and bow over the panel, but not leap. Where the car ends in a photo a roof rail or a mirror may stand
    before the metal, and two photos can fall for the same rail. Together they would raise a hump there. All readings of a panel are laid on one calm field, and what stands off it by
    more than `alike` mm belongs to something else. -> for each of rims which of its points stay"""
    keep = [np.ones(len(o["at"]), bool) for o in rims]
    table = [(i, k, str(p).split("~")[0].split(".")[0]) for i, o in enumerate(rims) for k, p in enumerate(o["panel"])]
    for panel in sorted({p for *_, p in table}):
        rows = [(i, k) for i, k, p in table if p == panel]
        photo = np.array([rims[i]["photo"] for i, _ in rows])
        if len(rows) < 20 or len(set(photo.tolist())) < 3:
            continue
        X = np.array([rims[i]["at"][k] * ([1, -1, 1] if rims[i]["at"][k][1] < 0 else [1, 1, 1]) for i, k in rows], float)
        m = np.array([float(rims[i]["off"][k] - rims[i]["cam"][k] @ cam[rims[i]["photo"]]) for i, k in rows])
        T = (X - X.mean(0)) @ np.linalg.svd(X - X.mean(0), full_matrices=False)[2][:2].T
        T /= T.std(0) + 1e-9
        B = np.c_[np.ones(len(T)), T, T[:, 0] ** 2, T[:, 0] * T[:, 1], T[:, 1] ** 2]
        own = 1 / np.sqrt([(photo == p).sum() for p in photo])  # a photo that sees much of the panel is still one photo
        rest = m - np.median(m)
        for turn in range(40):
            w = own / np.maximum(np.abs(rest), 1.0) if turn < 8 else own / (1 + (rest / sway) ** 2) ** 2
            rest = m - B @ np.linalg.solve((B * w[:, None]).T @ B + np.diag([0.0, 0.1, 0.1, 0.2, 0.2, 0.2]) + 1e-9 * np.eye(6), (B * w[:, None]).T @ m)
        for (i, k), d in zip(rows, rest):
            keep[i][k] = abs(d) <= alike
    return keep


def agreed(rims, cam, names, near=160.0, alike=6.0):
    """The readings two photos share, as places the sheet has to reach: the lines have gone where they belong, but between them a sheet has a crown of its own, and only the outline shows it.
    A photo that is alone counts half, one that contradicts the others is a tree or a mirror and does not count"""
    flip = lambda X: X * np.where(X[..., 1:2] < 0, [1, -1, 1], 1)
    rows = []
    for o in rims:
        on = np.broadcast_to(np.asarray(o["w"], float), len(o["at"])) > 0  # what stood off the sheet has no weight any more
        if not on.any():
            continue
        o = {k: v[on] if isinstance(v, np.ndarray) and len(v) == len(on) else [x for x, y in zip(v, on) if y] if isinstance(v, (list, tuple)) and len(v) == len(on) else v for k, v in o.items()}
        side = np.where(o["at"][:, 1:2] < 0, [1, -1, 1], 1)
        rows.append(dict(photo=o["photo"], left=o["at"][:, 1].mean() < 0, at=o["at"] * side, way=o["way"] * side, up=o["up"] * side, panel=o["panel"], frame=o.get("frame", False), mm=o["off"] - o["cam"] @ cam[o["photo"]], w=o["w"]))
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
        sure = float(0.25 if close > 1 else 0.33 if close else 2.0)  # mm. The light on a panel speaks in thousands of squares, the outline in a few places. Held out photos fit twice as well when it is heard this loud
        for p, w, n, q, d in zip(a["at"], a["way"], a["up"], a["panel"], a["mm"]):
            out.append(dict(at=p.round(3).tolist(), half=-1.0 if a["left"] else 1.0, out=w.round(4).tolist(), mm=round(float(d), 2), sure=sure, panel=str(q), photo=names[a["photo"]], round=bool(a["frame"] or abs(n @ w) > 0.85), agreed=bool(close)))
    return out, told


def one_voice(found, near=90.0, wide=45.0):
    """Two photos that see one place of a roof say 2 and 7 mm, each quite sure, at places a finger apart, and a sheet that listens to both waves. What the photos say about one place and one direction becomes one number, and every photo has one vote"""
    if not found:
        return found
    base, photo = (np.array([str(f[k]).split("_")[0] if k == "panel" else str(f[k]) for f in found]) for k in ("panel", "photo"))
    X, W, mm = np.array([f["at"] for f in found], float), np.array([f["out"] for f in found], float), np.array([f["mm"] for f in found], float)
    half = np.where(X[:, 1:2] < 0, [1.0, -1.0, 1.0], 1.0)  # both halves of the car are one sheet
    X, W, out = X * half, W * half, []
    W = W / (np.linalg.norm(W, axis=1)[:, None] + 1e-9)
    for i, js in enumerate(cKDTree(X).query_ball_point(X, near)):
        js = np.array(js)
        js = js[(js == i) | (base[js] == base[i]) & (W[js] @ W[i] > 0.94)]
        g = np.exp(-((np.linalg.norm(X[js] - X[i], axis=1) / wide) ** 2))
        for p in set(photo[js]):  # a photo with small steps does not speak louder than one with large ones
            g[photo[js] == p] *= g[photo[js] == p].max() / g[photo[js] == p].sum()
        out.append(dict(found[i], mm=round(float(g @ mm[js] / g.sum()), 2)))
    return out


def ending(found, near=150.0):
    """Where the readings of a sheet stop, the sheet does not go back by itself: five mm asked for up to here and nothing beyond is a step, and light sees it at once, a wave on the roof that no photo has shown.
    So the last hand's breadth asks softly for what it wants to be moved, and the metal finds its own way out"""
    base = np.array([str(f["panel"]).split("_")[0] for f in found])
    X = np.array([f["at"] for f in found], float).reshape(-1, 3)
    for name in set(base):
        for side in (1, -1):
            k = np.flatnonzero((base == name) & (np.where(X[:, 1] < 0, -1, 1) == side))
            if len(k) < 2:
                continue
            tree = cKDTree(X[k])
            for a, js in zip(k, tree.query_ball_point(X[k], near)):
                lone = np.linalg.norm(X[k[js]].mean(0) - X[a]) / near  # 0 in the middle of a run, a half at its end
                soft = np.clip((lone - 0.2) / 0.25, 0, 1) * min(abs(found[a]["mm"]), 6.0) * 0.5
                found[a]["sure"] = round(float(found[a]["sure"] + soft), 2)
    return found


def run(eyes, twins, low, skin=None):
    """-> what every photo says about the outline, and what stands off the model where several outlines cross"""
    looks = [list(looked(e, low, twins.get(e.name))) for e in eyes]
    return [ask(e, low, look=x) for e, x in zip(eyes, looks)], crossed(eyes, looks, skin) if skin else []


def told(rows, issues, stands=()):
    """Two photos that see the same panel end elsewhere are a finding, one alone is a question"""
    for x in stands:
        flag(issues, "STANDS_PROUD" if x["mm"] > 0 else "STANDS_TOO_FAR", x["panels"][0], f"{len(x['photos'])} photos ({', '.join(x['photos'])}) end the car {abs(x['mm'])} mm {'outside' if x['mm'] > 0 else 'inside'} the model over {x['length_mm']} mm, and their outlines cross in one curve in space to {x['px']} px. That is the shape of the car, not a tree. "
             "pull gives it to the sheet. If the photo shows an edge there, a lamp that stands out like a pod or the ridge of a pillar, draw it as a line: the curve is in stands of report.json.", "REVIEW", mm=abs(x["mm"]), at_mm=[round(v) for v in x["points_mm"][len(x["points_mm"]) // 2]])  # fmt: skip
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
