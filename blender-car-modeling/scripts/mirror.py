"""Paint is a mirror. Where a photo shows the horizon on a door, the metal there leans just so that the ray from the camera leaves level: one number per place, exact to half a degree,
that neither a line nor a shade of grey can give.

surface.mirror in live.json: {"door horizon": {"photo": "P3", "panels": ["DoorF*"], "px": [[x, y], ...], "up_deg": 0, "sure_deg": 0.5}}
px: a curve in the photo along which the paint mirrors something at a known height over the horizon: up_deg 0 for the foot of far trees or the end of a flat road.
up_deg null: nobody knows how high the thing is, only that it runs level, like a curb or the foot of a hedge. Then the height is worked out along with the metal, and what counts is that the curve is even.
"side": "over" or "under" where only a bound is known: a face that mirrors nothing but sky looks over the tree tops, one that mirrors the road looks under the horizon"""

from fnmatch import fnmatchcase

import numpy as np
from quality import check

FIELDS = {"photo", "panels", "px", "up_deg", "sure_deg", "side"}
STEP = 30.0  # mm between two places that are asked


def asked(spec, cams):
    """Every curve as rays from its camera, close enough together. -> [{name, eye, way, up, sure, side, panels}]"""
    out = []
    for name, r in (spec or {}).items():
        check(isinstance(r, dict) and {"photo", "panels", "px"} <= set(r) <= FIELDS, f"mirror {name}: photo, panels, px, and if needed up_deg, sure_deg, side")
        check(cams and r["photo"] in cams, f"mirror {name}: no camera {r['photo']}")
        check(r.get("side") in (None, "over", "under"), f"mirror {name}: side is over or under")
        px, c = np.atleast_2d(np.asarray(r["px"], float)), cams[r["photo"]]
        check(px.shape[1] == 2 and np.isfinite(px).all(), f"mirror {name}: px is a list of [x, y]")
        M = np.asarray(c["matrix_world"], float)
        if len(px) > 1:
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(px, axis=0), axis=1))]
            t = np.linspace(0, s[-1], max(len(px), int(s[-1] / 4) + 1))
            px = np.stack([np.interp(t, s, x) for x in px.T], 1)
        u0, v0 = c.get("principal", [c["width"] / 2, c["height"] / 2])
        d = np.c_[(px[:, 0] - u0) / c["f_px"], -(px[:, 1] - v0) / c["f_px"], -np.ones(len(px))] @ M[:3, :3].T
        out.append(dict(name=name, eye=M[:3, 3] * 1000, way=d / np.linalg.norm(d, axis=1)[:, None], up=0.0 if r.get("up_deg", 0.0) is None else float(r.get("up_deg", 0.0)), level="up_deg" in r and r["up_deg"] is None, sure=float(r.get("sure_deg", 0.5)), side=r.get("side"), panels=list(r["panels"])))
        check(not (out[-1]["level"] and out[-1]["side"]), f"mirror {name}: a bound needs its height")
        check(-60 < out[-1]["up"] < 60 and 0.1 <= out[-1]["sure"] <= 10, f"mirror {name}: up_deg within 60, sure_deg from 0.1 to 10")
    return out


def hits(P, quads, eye, ways):
    """Where rays first meet the net: (which ray, quad, place)"""
    T = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    A, U, V = P[T[:, 0]], P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]
    s = eye - A
    q = np.cross(s, U)
    out = []
    for i, d in enumerate(ways):
        p = np.cross(d, V)
        det = (U * p).sum(1)
        det = np.where(np.abs(det) < 1e-9, 1e-9, det)
        a, b, t = (s * p).sum(1) / det, q @ d / det, (V * q).sum(1) / det
        k = np.flatnonzero((a >= -1e-6) & (b >= -1e-6) & (a + b <= 1 + 1e-6) & (t > 0))
        if len(k):
            k = k[t[k].argmin()]
            out.append((i, int(k % len(quads)), eye + t[k] * d))
    return out


def places(asks, P, quads, owner, root):
    """What each sheet is asked, on the half that is solved. owner: panel of every quad, root: panel -> sheet. -> {sheet: [{name, at, way, up, sure, side}]}"""
    out, who = {}, np.array([str(o).split("~")[0].split(".")[0] for o in owner])
    for r in asks:
        mine = np.flatnonzero([any(fnmatchcase(w, k) for k in r["panels"]) for w in who])
        if not len(mine):
            continue
        got, last = [], None
        for i, f, at in hits(P, quads[mine], r["eye"], r["way"]):
            if last is None or np.linalg.norm(at - last) >= STEP:
                got.append((i, mine[f], at))
                last = at
        for i, f, at in got:
            m = np.array([1.0, -1.0 if at[1] < 0 else 1.0, 1.0])
            out.setdefault(root[who[f]], []).append(dict(name=r["name"], at=at * m, way=r["way"][i] * m, up=np.sin(np.radians(r["up"])), sure=np.cos(np.radians(r["up"])) * np.radians(r["sure"]), side=r["side"], level=r["level"]))
    return out


def lifted(d, n):
    """How high the mirrored ray goes (sine) and how that follows the way out n of the metal"""
    a = (d * n).sum(1)
    J = -2 * (d * n[:, 2:3])
    J[:, 2] -= 2 * a
    return d[:, 2] - 2 * a * n[:, 2], J


GRID = 4.0  # mm a texel of the flattened face, less where the face is small
TEXELS = 300  # that a face is wide, if 4 mm allow it
LONG = 140.0  # mm. Shorter edges are handles, badges and dirt


def flat(P, quads, normal, grid=GRID):
    """A face laid flat: (u along the car, v up) on a grid of so many mm -> places, ways out, mask"""
    from scipy.interpolate import LinearNDInterpolator

    ids = np.unique(quads)
    X, N = P[ids], normal[ids]
    way = N.mean(0) * [1, 1, 0]
    way /= np.linalg.norm(way) + 1e-9
    side = np.array([way[1], -way[0], 0.0])  # level, along the face
    u, v = X @ side, X[:, 2]
    lo = np.array([u.min(), v.min()])
    w, h = int(np.ptp(u) / grid) + 1, int(np.ptp(v) / grid) + 1
    g = np.stack(np.meshgrid(lo[0] + np.arange(w) * grid, lo[1] + np.arange(h)[::-1] * grid), -1)
    f = LinearNDInterpolator(np.c_[u, v], np.c_[X, N])(g)
    ok = np.isfinite(f[..., 0])
    c = np.stack([P[quads].mean(1) @ side, P[quads].mean(1)[:, 2]], 1)  # the net of triangles also spans holes and the hollows of the outline
    from scipy.spatial import cKDTree

    ok &= cKDTree(c).query(g)[0].reshape(h, w) < 2.0 * np.percentile(np.linalg.norm(P[quads[:, 0]] - P[quads[:, 2]], axis=1), 90)
    f = np.where(ok[..., None], f, 0.0)
    n = f[..., 3:]
    return f[..., :3], n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9), ok


def laid(im, c, X, ok):
    """The photo on the flattened face"""
    import cv2 as cv

    M = np.asarray(c["matrix_world"], float)
    q = (X / 1000 - M[:3, 3]) @ M[:3, :3]
    u0, v0 = c.get("principal", [c["width"] / 2, c["height"] / 2])
    z = np.where(q[..., 2] < -0.1, -q[..., 2], np.nan)
    px = np.stack([u0 + c["f_px"] * q[..., 0] / z, v0 - c["f_px"] * q[..., 1] / z], -1)
    inside = ok & np.isfinite(px).all(-1) & (px[..., 0] > 2) & (px[..., 1] > 2) & (px[..., 0] < c["width"] - 3) & (px[..., 1] < c["height"] - 3)
    m = np.where(inside[..., None], px, -9).astype(np.float32)
    return cv.remap(im, m[..., 0], m[..., 1], cv.INTER_CUBIC), px, inside


def paths(G, ok, most=9, room=4):
    """The strongest lines from left to right through a picture of edges, one after the other: what a seam does, but along the edges and not around them"""
    G = np.where(ok, G, 0).copy()
    h, w = G.shape
    out = []
    for _ in range(most):
        best, back = np.zeros((h, w)), np.zeros((h, w), int)
        best[:, 0] = G[:, 0]
        for x in range(1, w):
            pad = np.pad(best[:, x - 1], 2, constant_values=-1e9)
            near = np.stack([pad[k : k + h] - 0.06 * abs(k - 2) for k in range(5)])
            back[:, x] = near.argmax(0) - 2
            best[:, x] = near.max(0) + G[:, x]
        y = int(best[:, -1].argmax())
        row = np.zeros(w, int)
        for x in range(w - 1, -1, -1):
            row[x] = y
            y = int(np.clip(y + back[y, x], 0, h - 1))
        if G[row, np.arange(w)].max() <= 0:
            break
        out.append(row)
        for k in range(-room, room + 1):
            G[np.clip(row + k, 0, h - 1), np.arange(w)] = 0
    return out


def curves(T, ok, still, least=0.35, grid=GRID):
    """Edges in what the paint mirrors, as runs of texels. still: texels near drawn lines, whose edges belong to the car and not to the mirror"""
    import cv2 as cv

    lab = cv.cvtColor(cv.bilateralFilter(T, 9, 25, 5), cv.COLOR_BGR2LAB).astype(np.float32)
    inner = cv.erode(cv.copyMakeBorder(ok.astype(np.uint8), 9, 9, 9, 9, cv.BORDER_CONSTANT, value=0), np.ones((17, 17), np.uint8))[9:-9, 9:-9] > 0  # the edge of the face itself mirrors nothing
    g = np.stack([cv.GaussianBlur(cv.Sobel(lab[..., k], cv.CV_32F, 0, 1, ksize=5) / 48, (0, 0), sigmaX=4, sigmaY=1.0) for k in range(3)], -1)
    size = np.linalg.norm(g * [1.0, 1.6, 1.6], axis=-1)  # a change of colour counts as well as one of brightness
    use = inner & ~still
    if use.sum() < 200:
        return []
    size = np.where(use, size, 0)
    scale = np.percentile(size[use], 97) + 1e-6
    G = np.clip(size / scale, 0, 1.5) - 0.25
    out = []
    for row in paths(np.where(use, G, 0.0), use):
        x = np.arange(len(row))
        good = (size[row, x] > least * scale) & use[row, x] & (size[row, x] > 1.2)
        steep = np.abs(np.gradient(cv.GaussianBlur(row.astype(np.float32)[None], (0, 0), 3)[0])) > 0.7  # it jumps from one edge to another there
        good &= ~steep
        good = cv.morphologyEx(good.astype(np.uint8)[None], cv.MORPH_CLOSE, np.ones((1, 7), np.uint8))[0] > 0
        good &= ~steep
        edges = np.flatnonzero(np.diff(np.r_[0, good.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            if (b - a) * grid < LONG:
                continue
            k = x[a:b]
            r = row[k]
            near = np.clip(r[None] + np.arange(-3, 4)[:, None], 1, len(T) - 2)  # to the middle of the edge
            r = near[size[near, k].argmax(0), np.arange(len(k))]
            r_ = np.clip(r, 1, len(T) - 2)
            lo, mid, hi = size[r_ - 1, k], size[r_, k], size[r_ + 1, k]
            bend = lo - 2 * mid + hi
            fine = r_ + np.where(np.abs(bend) > 1e-6, np.clip(0.5 * (lo - hi) / np.where(np.abs(bend) > 1e-6, bend, 1), -0.5, 0.5), 0)
            over, under = (np.median(lab[np.clip(r + d, 0, len(T) - 1), k], 0) for d in (-6, 6))
            out.append(dict(x=k, y=cv.GaussianBlur(fine.astype(np.float32)[None], (0, 0), 3)[0], loud=float(np.median(size[r, k])), over=over.round().tolist(), under=under.round().tolist()))
    out.sort(key=lambda r: -r["loud"] * len(r["x"]))
    kept = []
    for r in out:  # two paths may have run the same way for a while
        if all(np.mean([abs(float(np.interp(x, q["x"], q["y"], left=-99, right=-99)) - y) < 4 for x, y in zip(r["x"], r["y"])]) < 0.4 for q in kept):
            kept.append(r)
    return kept


def kind(over, under):
    """A first guess, for the eye to agree with"""
    bright = over[0] - under[0]
    if bright > 25 and under[0] < 95:
        return "skyline: up_deg null, or the height of the trees"
    if bright < -25 and over[0] < 95 and under[2] <= 128:
        return "skyline upside down: the metal curls outwards below it, up_deg as for the skyline"
    if over[0] < 95 and under[0] < 150:
        return "foot of the trees or end of the road: up_deg 0"
    return "unknown"


def clear(T, inside):
    """The same picture with its light pulled apart. A dark car mirrors the whole country in a tenth of the range, and nobody sees it there"""
    import cv2 as cv

    lab = cv.cvtColor(T, cv.COLOR_BGR2LAB).astype(np.float32)
    lo, hi = np.percentile(lab[..., 0][inside], [3, 97])
    lab[..., 0] = np.where(inside, np.clip((lab[..., 0] - lo) / max(hi - lo, 8.0), 0, 1) * 235 + 10, 0)
    return cv.cvtColor(lab.astype(np.uint8), cv.COLOR_LAB2BGR)


def run(src, dst):
    """Finds the edges of what stands around the car in its own paint, so that nobody has to click them.
    mirror.json: {"body": "body8", "cameras": "request.json", "images": "request.json", "faces": {"front door": ["DoorF*"], ..}, "views": ["P3"], "most": 8}. most: curves per face and photo"""
    import cv2 as cv
    from fnmatch import filter as pick
    from quality import read, result, write

    spec, base = read(src), src.parent
    check(not set(spec) - {"body", "cameras", "images", "faces", "views", "most"} and {"body", "cameras", "images", "faces"} <= set(spec), "mirror.json holds body, cameras, images, faces, and if needed views, most")
    folder = (base / spec["body"]).resolve(strict=True)
    cams = read((base / spec["cameras"]).resolve(strict=True))
    cams = cams.get("cameras", cams)
    images, at = spec["images"], base
    if isinstance(images, str):
        at = (base / images).resolve(strict=True).parent
        images = read(base / images)
        images = images.get("images", images)
    z = np.load(folder / "finished.npz", allow_pickle=False)
    P, Q, N = z["points"], z["quads"], z["point_normal"]
    who = np.array([str(o).split("~")[0].split(".")[0] for o in z["panel"]])
    left = P[Q].mean(1)[:, 1] < 0
    lines = [np.asarray(v["points"] if isinstance(v, dict) else v, float) for n, v in read(folder / "lines.json").items() if not n.startswith(("F_", "C_"))]
    found, tiles = [], []
    for v in spec.get("views") or sorted(set(images) & set(cams)):
        im = cv.imread(str((at / images[v]).resolve()))
        check(im is not None and im.shape[1] == cams[v]["width"], f"{v}: the photo is not the one its camera was solved for")
        eye = np.asarray(cams[v]["matrix_world"], float)[:3, 3] * 1000
        for face, pats in spec["faces"].items():
            names = {n for p in pats for n in pick(sorted(set(who)), p)}
            check(names, f"faces {face}: no such panel")
            for half, tag in ((left, "left"), (~left, "right")):
                k = np.isin(who, sorted(names)) & half
                if not k.any():
                    continue
                c = P[Q[k]].mean(1)
                n = N[Q[k]].mean(1)
                look = ((c - eye) * n).sum(1) / np.linalg.norm(c - eye, axis=1)
                if np.median(look) > -0.12:
                    continue
                grid = float(np.clip(np.linalg.norm(np.ptp(P[Q[k]].reshape(-1, 3), axis=0)) / TEXELS, 1.0, GRID))
                X, W, ok = flat(P, Q[k], N, grid)
                d = X - eye
                d /= np.linalg.norm(d, axis=-1, keepdims=True) + 1e-9
                ok &= (d * W).sum(-1) < -0.05
                T, px, inside = laid(im, cams[v], X, ok)
                if inside.sum() * grid**2 < 3e4:
                    continue
                m = np.array([1, -1 if tag == "left" else 1, 1])
                from scipy.spatial import cKDTree

                near = cKDTree(np.concatenate([L * m for L in lines])).query(X[inside])[0]
                still = np.zeros(ok.shape, bool)
                still[inside] = near < 14
                up = d[..., 2] - 2 * (d * W).sum(-1) * W[..., 2]
                T = clear(T, inside)
                view = T.copy()
                for r in curves(T, inside, still, grid=grid):
                    if sum(f["photo"] == v and f["face"] == face and f["half"] == tag for f in found) >= int(spec.get("most", 8)):
                        break
                    y, x = np.round(r["y"]).astype(int), r["x"]
                    e = np.degrees(np.arcsin(np.clip(up[y, x], -1, 1)))
                    if abs(np.median(e)) > 30:  # the sky right above, a lamp, the ground under the car: nothing whose height is known
                        continue
                    i = np.unique(np.linspace(0, len(x) - 1, max(3, min(14, int(len(x) * grid / 60)))).astype(int))
                    a, b = np.floor(r["y"][i]).astype(int), r["y"][i] % 1
                    p = px[a, x[i]] * (1 - b[:, None]) + px[np.minimum(a + 1, len(T) - 1), x[i]] * b[:, None]
                    name = f"{v} {face} {tag} {sum(f['photo'] == v and f['face'] == face and f['half'] == tag for f in found) + 1}"
                    found.append(dict(name=name, photo=v, face=face, half=tag, panels=list(pats), px=p.round(1).tolist(), long_mm=round(len(x) * grid), looks_up_deg=[round(float(q), 1) for q in np.percentile(e, [10, 50, 90])], over_lab=r["over"], under_lab=r["under"], may_be=kind(r["over"], r["under"])))
                    cv.polylines(view, [np.stack([x, y], 1).astype(np.int32)], False, (0, 255, 255), 1, cv.LINE_AA)
                    cv.putText(view, name.split()[-1], (int(x[0]) + 3, max(12, int(y[0]) - 4)), 0, 0.5, (0, 255, 0), 1, cv.LINE_AA)
                both = np.vstack([T, np.zeros((4, T.shape[1], 3), np.uint8), view])
                cv.putText(both, f"{v} {face} {tag}", (4, 14), 0, 0.5, (255, 255, 255), 1, cv.LINE_AA)
                tiles.append(both)
    if tiles:  # one column after the other, none higher than 1600 px
        columns, high = [[]], 0
        for t in tiles:
            if high and high + len(t) > 1600:
                columns.append([])
                high = 0
            columns[-1].append(t)
            high += len(t) + 8
        up_ = max(sum(len(t) + 8 for t in c) for c in columns)
        out = []
        for c in columns:
            w = max(t.shape[1] for t in c)
            x = np.vstack([np.pad(t, ((0, 8), (0, w - t.shape[1] + 8), (0, 0))) for t in c])
            out.append(np.pad(x, ((0, up_ - len(x)), (0, 0), (0, 0))))
        cv.imwrite(str(dst / "mirrors.jpg"), np.hstack(out), [cv.IMWRITE_JPEG_QUALITY, 92])
    report = dict(status=result([]), issues=[], curves=found, brief=dict(curves=len(found), look_at="mirrors.jpg", next="Choose the curves that are the horizon or run level, write them to surface.mirror of live.json, and build"))
    write(dst / "report.json", report)
    return report
