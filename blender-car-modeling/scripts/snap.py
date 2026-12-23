"""Pull rough 3D lines onto the real edges in all photos at once. Clicks are good to a few pixels, edges to a fraction of one."""

import cv2 as cv
import numpy as np
from fnmatch import fnmatchcase
from scipy.interpolate import BSpline
from scipy.optimize import least_squares
from flowline import audit, waves
from quality import check, file_id, flag, project, projection, read, result, write

KINDS = ("gap", "step")
FIELDS = {"edge", "bright", "window_px", "views", "both_sides", "control", "max_move_mm", "stiff", "fixed_ends", "symmetric", "meets", "meets_mm", "plan", "keep_depth"}


def basis(k, t):
    d = min(3, k - 1)
    return BSpline(np.r_[[0] * d, np.linspace(0, 1, k - d + 1), [1] * d], np.eye(k), d)(np.clip(t, 0, 1))


def even(p, n):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return np.stack([np.interp(np.linspace(0, s[-1], n), s, c) for c in p.T], 1)


class View:
    def __init__(self, name, camera, file):
        self.name = name
        im = cv.imdecode(np.fromfile(file, np.uint8), cv.IMREAD_GRAYSCALE)
        check(im is not None, f"Cannot read {file}")
        check((im.shape[1], im.shape[0]) == (camera["width"], camera["height"]), f"{name}: camera and picture differ in size")
        self.im = im.astype(np.float32)
        self.scale = max(im.shape) / 1600  # windows are given for a 1600 px picture
        self.P = projection(camera)
        self.soft = cv.GaussianBlur(self.im, (0, 0), max(0.6, 0.8 * self.scale))
        self.eye = np.array(camera["matrix_world"])[:3, 3]

    def px(self, mm, side):
        return project(self.P, np.asarray(mm) * [1, side, 1] / 1000)


def trace(view, P, spec, wide):
    """Find the strongest continuous edge near a projected line. Dynamic programming keeps it from jumping to a neighbour."""
    sc = view.scale
    h, w = view.im.shape
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if s[-1] < 20 * sc:
        return None
    m = int(np.clip(s[-1] / (3 * sc), 10, 220))
    at = np.linspace(0, s[-1], m)
    p = np.stack([np.interp(at, s, c) for c in P.T], 1)
    t = np.interp(at, s, np.linspace(0, 1, len(P)))
    g = np.gradient(p, axis=0)
    g /= np.linalg.norm(g, axis=1)[:, None] + 1e-9
    n = np.stack([-g[:, 1], g[:, 0]], 1)
    n *= -np.where(np.abs(n[:, 1:]) > 0.05, np.sign(n[:, 1:]), 1)  # points up in the picture
    if spec.get("bright") in ("outside", "inside"):
        away = p - (p[0] + p[-1]) / 2
        n *= np.where((away * n).sum(1) < 0, -1, 1)[:, None]
    o = np.arange(-wide * sc - 4 * sc, (wide + 4) * sc + 0.01, 0.25 * sc)
    k = np.arange(-3, 3.01, 1)[:, None] * sc
    A = p[:, None, None] + k[None, ..., None] * g[:, None, None] + o[None, None, :, None] * n[:, None, None]
    val = cv.remap(view.soft, A[..., 0].reshape(m, -1).astype(np.float32), A[..., 1].reshape(m, -1).astype(np.float32),
                   cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE).reshape(m, -1, len(o)).mean(1)  # fmt: skip
    q = 5
    if spec.get("edge", "step") == "gap":
        # A wide gap has a flat floor. A softer copy finds its middle without hiding a hairline gap.
        R = 0
        for soft, share in ((2, 0.75), (7, 0.25)):
            u = cv.GaussianBlur(val.astype(np.float32), (0, 0), sigmaX=soft, sigmaY=0.01)
            a, b = np.roll(u, 3 * q, 1), np.roll(u, -3 * q, 1)
            R = R + share * np.minimum((a + b) / 2 - u, 1.5 * (np.minimum(a, b) - u))
    else:
        R = np.roll(val, -2 * q, 1) - np.roll(val, 2 * q, 1)
        R = R if spec.get("bright") in ("above", "outside") else -R if spec.get("bright") else np.abs(R)
    # A strong edge counts little more than a clear one, but its peak has to stay a peak. A flat top would pull the line to one side.
    R = np.where(R > 40, 40 + 0.15 * (R - 40), R)
    R = np.maximum(np.where(np.abs(o) <= wide * sc, R, -50), -50) / 40
    D, B = np.zeros_like(R), np.zeros(R.shape, int)
    D[0] = R[0]
    for i in range(1, m):
        best, arg = np.full(len(o), -1e9), np.zeros(len(o), int)
        for j in range(-5, 6):
            c = np.roll(D[i - 1], j) - 0.06 * abs(j)
            if j > 0:
                c[:j] = -1e9
            elif j < 0:
                c[j:] = -1e9
            up = c > best
            best[up] = c[up]
            arg[up] = (np.arange(len(o)) - j)[up]
        D[i], B[i] = best + R[i], arg
    j = [int(D[-1].argmax())]
    for i in range(m - 1, 0, -1):
        j.append(int(B[i][j[-1]]))
    j = np.array(j[::-1])
    row = np.arange(m)
    off, strong = o[j], R[row, j]
    # Finish between the samples.
    a, b, c = R[row, np.maximum(j - 1, 0)], strong, R[row, np.minimum(j + 1, len(o) - 1)]
    bend = a - 2 * b + c
    off = off + np.where(bend < -1e-6, np.clip(0.5 * (a - c) / np.where(bend < -1e-6, bend, -1), -0.5, 0.5), 0) * (o[1] - o[0])
    q2 = p + off[:, None] * n
    inside = (q2 > 4).all(1) & (q2 < [w - 5, h - 5]).all(1)
    ok = inside & (strong > 0.12) & (np.abs(off) < (wide - 0.3) * sc)
    if inside.sum() < 8 or ok.sum() < 0.45 * inside.sum():
        return None
    return dict(t=t[ok], q=q2[ok], n=n[ok], part=float(ok.mean()))


def sided(p, view, far=False, here=1.0):
    """Which physical side of a mirrored line a picture shows."""
    if not p.get("mirror"):
        return 1.0
    near = float(np.sign(view.eye[1])) or 1.0
    return near * here * (-1 if far else 1)


def twin(Y):
    return (Y + Y[::-1] * [1, -1, 1]) / 2


def depth(Y, spec):
    """Pictures taken at eye level hardly see how far forward a level line lies. The car itself knows more:
    a line across it crosses the measured centre profile, and it curves in plan like its neighbours."""
    z = []
    mid = Y[int(np.abs(Y[:, 1]).argmin())]
    if spec.get("_meets") is not None:
        c = spec["_meets"]
        z.append(np.atleast_1d((mid[0] - np.interp(mid[2], c[:, 0], c[:, 1])) / float(spec.get("meets_mm", 4))))
    if spec.get("_plan") is not None:
        c = spec["_plan"]
        y = np.abs(Y[::8, 1])
        z.append(((Y[::8, 0] - mid[0]) - (np.interp(y, c[:, 0], c[:, 1]) - c[0, 1])) / 12)
    return z


def known(rule, paths):
    """Look up the lines that meets and plan name."""
    rule = dict(rule)
    for key, put in (("meets", "_meets"), ("plan", "_plan")):
        if not rule.get(key):
            continue
        if key == "meets" and isinstance(rule[key], (int, float)):
            rule[put] = np.array([[-1e4, rule[key]], [1e4, rule[key]]], float)
            continue
        row = next((p for p in paths if p["id"] == rule[key]), None)
        check(row, f"{key}: no line named {rule[key]}")
        X = even(np.asarray(row["marks_mm"], float), 400)
        a = 2 if key == "meets" else 1
        k = np.argsort(np.abs(X[:, a]) if a == 1 else X[:, a], kind="stable")
        rule[put] = np.c_[np.abs(X[k, 1]) if a == 1 else X[k, 2], X[k, 0]]
        if key == "plan":
            # Beyond its end the neighbour gives no advice, so it carries on with its last slope.
            c = rule[put]
            slope = (c[-1, 1] - c[-60, 1]) / max(c[-1, 0] - c[-60, 0], 1)
            rule[put] = np.vstack([c, [c[-1, 0] + 400, c[-1, 1] + 400 * slope]])
    return rule


def meeting(p, X, paths):
    """Ends that already lie on another line. A shut line that runs into the sill must still do so afterwards."""
    out = []
    for i in (0, -1):
        for q in paths:
            if q["id"] == p["id"]:
                continue
            Z = np.asarray(q["marks_mm"], float)
            if np.linalg.norm(np.clip(X[i], Z.min(0), Z.max(0)) - X[i]) < 3 and np.linalg.norm(even(Z, 1500) - X[i], axis=1).min() < 3:
                out.append(i)
                break
    return tuple(out)


def numbered(clicks, edges):
    """Clicks may also be numbers from the hunt pictures: "V02": ["#4", "#11 0.2-0.8"]. The range takes a part."""
    out = {}
    for key, pts in clicks.items():
        made = []
        for q in pts if isinstance(pts, list) else [pts]:
            if isinstance(q, str):
                q, _, part = q.partition(" ")
                a, b = (float(v) for v in part.split("-")) if part else (0.0, 1.0)
                row = next((r for r in edges.get(key.partition(" ")[0], []) if q == f"#{r['n']}"), None)
                check(row, f"{key} {q}: no such number in the hunt report")
                c = np.asarray(row["px"], float)
                n = max(2, int(np.linalg.norm(np.diff(c, axis=0), axis=1).sum() / 25))
                c = even(c, 101)[int(100 * a) : int(100 * b) + 1]
                made += even(c, n).tolist()
            else:
                made.append(q)
        out[key] = made
    return out


def from_clicks(p, views, rule):
    """A first 3D line from rough clicks. The clicks of two pictures need not be the same points,
    only points on the same line, because each picture just pulls the curve sideways."""
    check(p.get("start_mm") and p.get("clicks"), f"{p['id']}: a new line needs start_mm and clicks")
    k = int(p.get("control", 5))
    T = np.linspace(0, 1, 161)
    B = basis(k, T)
    X = even(np.asarray(p["start_mm"], float), 161)
    c0 = np.linalg.lstsq(np.vstack([B, 1e-3 * np.eye(k)]), np.vstack([X, np.zeros((k, 3))]), rcond=None)[0]
    D3 = np.diff(np.eye(k), min(3, k - 1), axis=0)
    here = float(np.sign(np.median(X[:, 1]))) or 1.0
    seen = []
    for key, pts in p["clicks"].items():
        name, _, far = key.partition(" ")
        check(name in views and far in ("", "far") and len(pts) >= 2, f"{p['id']}: clicks are listed per registered picture, add far for the hidden side")
        seen.append((key, views[name], sided(p, views[name], far == "far", here), np.asarray(pts, float)))
    check(len({v.name for _, v, _, _ in seen}) >= 2, f"{p['id']}: one picture cannot give depth. Click the line in a second one")
    ends = set(p.get("ends", []))

    def off(x, raw=False):
        Y = B @ x.reshape(k, 3)
        Y = twin(Y) if p.get("symmetric") else Y
        z, each = [], {}
        for key, v, side, q in seen:
            a = v.px(Y, side)
            u, d = a[:-1], np.diff(a, axis=0)
            t = np.clip(((q[:, None] - u) * d).sum(2) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
            gap = np.linalg.norm(u + t[..., None] * d - q[:, None], axis=2).min(1) / v.scale
            each[key] = float(np.median(gap))
            z.append(np.sqrt(2 * 4 * (np.sqrt(1 + (gap / 2) ** 2) - 1)))
            if key in ends:
                flip = np.linalg.norm(a[0] - q[0]) > np.linalg.norm(a[-1] - q[0])
                z.append(((a[[-1, 0] if flip else [0, -1]] - q[[0, -1]]) / v.scale / 2).ravel())
        c = x.reshape(k, 3)
        size = np.linalg.norm(np.diff(c, axis=0), axis=1)
        z += depth(Y, rule)
        z += [((D3 @ c) / 40).ravel(), ((c - c0) / 500).ravel(), (size / size.mean() - 1) * 2]
        return each if raw else np.concatenate(z)

    got = least_squares(off, c0.ravel(), max_nfev=200)
    Y = B @ got.x.reshape(k, 3)
    if p.get("symmetric"):
        return twin(Y), off(got.x, True)
    # Keep the stretch that at least two pictures were clicked on. Beyond it the spline is free to curl.
    lo, hi = {}, {}
    for _, v, side, q in seen:
        t = [int(np.linalg.norm(v.px(Y, side) - x, axis=1).argmin()) for x in q]
        lo[v.name] = min(lo.get(v.name, 160), *t)
        hi[v.name] = max(hi.get(v.name, 0), *t)
    a, b = sorted(lo.values())[1], sorted(hi.values())[-2]
    if b - a <= 20:
        return None, off(got.x, True)
    return even(Y[a : b + 1], 161), off(got.x, True)


def solve(X, views, spec, windows, skip=None):
    k = int(spec.get("control", 9))
    T = np.linspace(0, 1, len(X))
    B0 = basis(k, T)
    c0 = np.linalg.lstsq(np.vstack([B0, 1e-4 * np.eye(k)]), np.vstack([X, np.zeros((k, 3))]), rcond=None)[0]
    D3 = np.diff(np.eye(k), min(3, k - 1), axis=0)
    stiff = float(spec.get("stiff", 1.0))
    found = []
    for wide in windows:
        found = []
        for v, side in views:
            if (v.name, side) == skip:
                continue
            e = trace(v, v.px(B0 @ c0, side), spec, wide)
            if e:
                found.append((v, side, e, basis(k, e["t"])))
        if len({v.name for v, *_ in found}) < 2:
            return None
        seen = np.zeros(len(T))
        for _, _, e, _ in found:
            seen += np.array([np.abs(e["t"] - a).min() < 0.04 for a in T])
        hold = np.where(seen >= 2, 120.0 if spec.get("_new") else 30.0, np.where(seen == 1, 25.0 if spec.get("_new") else 12.0, 6.0))
        if spec.get("fixed_ends"):
            hold[[0, -1]] = 0.5

        def off(x):
            c = x.reshape(k, 3)
            z = []
            for v, side, e, B in found:
                d = ((v.px(B @ c, side) - e["q"]) * e["n"]).sum(1) / v.scale
                z.append(np.sign(d) * np.sqrt(2 * (np.sqrt(1 + d * d) - 1)) * np.sqrt(50 / len(d)))
            z.append(((B0 @ c - X) / hold[:, None])[::4].ravel())
            z += [4 * d for d in depth(B0 @ c, spec)]
            if spec.get("keep_depth") and not spec.get("_new"):
                # Pictures from the side say little about how far out a door gap lies. The body lines it crosses do.
                z.append((B0 @ c - X)[::4, 1] / 6)
            if not spec.get("_new"):
                # Other lines meet at the ends. The line may move sideways onto its edge but must not grow or shrink.
                Y = B0 @ c
                for i, j in ((0, 8), (-1, -9)):
                    z.append(np.atleast_1d((Y[i] - X[i]) @ (X[i] - X[j]) / max(np.linalg.norm(X[i] - X[j]), 1e-6) / 2))
                    if i in spec.get("_met", ()):
                        z.append((Y[i] - X[i]) * 4)
            z.append((D3 @ c * stiff / 40).ravel())  # prefer a calm curve, not the shape of the rough one
            return np.concatenate(z)

        c0 = least_squares(off, c0.ravel(), max_nfev=40).x.reshape(k, 3)
        if spec.get("symmetric"):
            c0 = twin(c0)
    return B0 @ c0, found, seen, k


def simplest(X, views, spec, windows):
    """Start almost straight and add one control point at a time, only while the pictures ask for it.
    A free spline follows every shaky click and shadow, and the line ends up wavy."""
    most = int(spec.get("control", 9))
    best = None
    for k in range(min(4, most), most + 1):
        got = solve(X, views, dict(spec, control=k), windows)
        if got is None:
            continue
        gap = [np.abs(((v.px(basis(k, e["t"]) @ np.linalg.lstsq(basis(k, np.linspace(0, 1, len(got[0]))), got[0], rcond=None)[0], side) - e["q"]) * e["n"]).sum(1)) / v.scale
               for v, side, e, _ in got[1]]  # fmt: skip
        off = float(np.mean([np.percentile(g, 80) for g in gap]))
        # A curve that is too plain cuts a real corner and simply loses sight of the edge there. That counts as an error.
        lost = 1 - float(np.mean([e["part"] for _, _, e, _ in got[1]]))
        off += 6 * max(0.0, lost - 0.05) + 1.5 * (len(views) - len(got[1])) / max(len(views), 1)
        worth = off + 0.6 * max(0, waves(got[0], side_only=bool(spec.get("_over")))[0] - 1)
        if best is None or worth < 0.85 * best[0]:
            best = (worth, got)
        if off < 0.9:
            break
    return best and best[1]


def miss(view, side, Y, spec, wide):
    e = trace(view, view.px(Y, side), spec, wide)
    if not e:
        return None
    s = np.linspace(0, 1, len(Y))
    q = view.px(np.stack([np.interp(e["t"], s, c) for c in Y.T], 1), side)
    d = np.abs(((q - e["q"]) * e["n"]).sum(1)) / view.scale
    return float(np.median(d)), float(np.percentile(d, 90)), e["part"]


def run(src, dst):
    spec = read(src)
    check(not set(spec) - {"request", "images", "hunt", "lines", "new"}, "Use request, images, hunt, lines and new")
    base = (src.parent / spec["request"]).resolve(strict=True)
    req = read(base)
    check(req.get("cameras") and req.get("paths"), "request is the draft request with cameras and paths")
    views = {n: View(n, c, (src.parent / spec["images"][n]).resolve(strict=True)) for n, c in req["cameras"].items() if n in spec["images"]}
    check(len(views) >= 2, "Give at least two registered pictures")
    issues, rows, sheet, fresh = [], {}, [], set()
    before = [dict(p, marks_mm=list(p["marks_mm"])) for p in req["paths"] if p.get("marks_mm")]  # as they met at the start
    edges = read((src.parent / spec["hunt"]).resolve(strict=True))["edges"] if spec.get("hunt") else {}
    for p in spec.get("new", []):
        check(p.get("id") and p["id"] not in {q["id"] for q in req["paths"]}, "Each new line needs its own id")
        rule = known(next((r for k, r in spec["lines"].items() if fnmatchcase(p["id"], k)), {}), req["paths"])
        Y, px = from_clicks(dict(p, clicks=numbered(p.get("clicks", {}), edges)), views, rule)
        if Y is None:
            flag(issues, "CLICKS_DISAGREE", p["id"], "The pictures were clicked on different stretches or different lines. Click the same stretch in two of them.", "REVIEW", median_px=px)
            continue
        worst = max(px.values())
        if worst > 4:
            flag(issues, "CLICKS_DISAGREE", p["id"], "These clicks are not on one line in space. Check the side and the edge in each picture.", "REVIEW", median_px=px)
        keep = {k: v for k, v in p.items() if k not in ("start_mm", "clicks", "ends", "control", "symmetric")}
        fresh.add(p["id"])
        req["paths"].append(dict(keep, marks_mm=Y.tolist()))
    for p in req["paths"]:
        rule = next((r for k, r in spec["lines"].items() if fnmatchcase(p["id"], k)), None)
        if rule is None:
            continue
        check(not set(rule) - FIELDS, f"{p['id']}: use " + ", ".join(sorted(FIELDS)))
        check(rule.get("edge", "step") in KINDS and rule.get("bright") in (None, "above", "below", "outside", "inside"),
              f"{p['id']}: edge is gap or step, bright is above, below, outside or inside")
        rule = dict(known(rule, req["paths"]), _new=p["id"] in fresh, _over=p.get("type") == "shut" and abs(np.median(np.asarray(p["marks_mm"], float)[:, 1])) > 400)
        check(not p.get("closed"), f"{p['id']}: split a closed line at its corners first")
        X = even(np.asarray(p["marks_mm"], float), 161)
        if not rule["_new"]:
            rule["_met"] = meeting(p, X, before)
        use = []
        for n, v in views.items():
            if rule.get("views") and n not in rule["views"]:
                continue
            here = float(np.sign(np.median(X[:, 1]))) or 1.0
            use.append((v, sided(p, v, False, here)))
            if rule.get("both_sides") and p.get("mirror"):
                use.append((v, sided(p, v, True, here)))
        wide = float(rule.get("window_px", 8))
        if X[:, 1].min() < -50 and X[:, 1].max() > 50 and not p.get("mirror"):
            rule = dict(rule, symmetric=rule.get("symmetric", True))
            if rule["symmetric"]:
                X = twin(X)
        got = simplest(X, use, rule, (wide, wide * 0.6, max(2.0, wide * 0.35)))
        if got is None:
            flag(issues, "NOT_ENOUGH_EDGES", p["id"], "Fewer than two pictures show a clear edge here. Correct the rough line, widen window_px or find more pictures.", "REVIEW")
            continue
        # How well do the other pictures predict each one? This cannot be fooled by fitting harder.
        # A picture that follows another edge is left out, one at a time, as long as three agree.
        dropped = []
        while True:
            Y, found, seen, k = got
            held = {}
            if len(found) >= 3:
                pool = [(v, side) for v, side, _, _ in found]
                for v, side in pool:
                    other = solve(X, pool, dict(rule, control=k), (wide, max(2.0, wide * 0.4)), (v.name, side))
                    m = miss(v, side, other[0], rule, wide) if other else None
                    held[f"{v.name}{'' if side > 0 else ' far'}"] = round(m[0], 2) if m else 99.0
            worst = max(held, key=held.get) if held else None
            if not worst or held[worst] <= max(2.0, 2.5 * np.median(list(held.values()))) or len(found) <= 3:
                break
            again = simplest(X, [(a, b) for a, b in pool if f"{a.name}{'' if b > 0 else ' far'}" != worst], rule, (wide, wide * 0.6, max(2.0, wide * 0.35)))
            if again is None:
                break
            dropped.append(worst)
            got = again
        # Sliding along the line is no error. Only the distance between the two curves counts.
        dense = even(X, 1601)
        move = np.array([np.linalg.norm(dense - q, axis=1).min() for q in Y])
        limit = float(rule.get("max_move_mm", 40))
        fit = {f"{v.name}{'' if side > 0 else ' far'}": [round(x, 2) for x in miss(v, side, Y, rule, wide) or (99, 99, 0)] for v, side, _, _ in found}
        # A new line has no history. Where fewer than two pictures show it, its end is only the spline running on.
        if p["id"] in fresh:
            good = np.flatnonzero(seen >= 2)
            if rule.get("symmetric"):
                good = np.intersect1d(good, 160 - good)
            a, b = (int(good[0]), int(good[-1])) if len(good) else (0, 160)
            if a > 2 or b < 158:
                size = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Y, axis=0), axis=1))]
                flag(issues, "END_NOT_SEEN", p["id"], "Cut back to the part that two pictures show. Look for a picture of the missing end.", "REVIEW",
                     cut_mm=[round(float(size[a]), 1), round(float(size[-1] - size[b]), 1)])
                Y = even(Y[a : b + 1], 161)
        rows[p["id"]] = dict(control=k, bends=waves(Y)[0], pictures=fit, held_out_px=held, other_edge=dropped, moved_mm=dict(median=float(np.median(move)), max=float(move.max())))
        if move.max() > limit:
            flag(issues, "MOVED_FAR", p["id"], "The line jumped to another edge or the rough line was far off. Look at the sheet before using it.", "REVIEW", mm=float(move.max()))
        if held and np.median(list(held.values())) > 2.5:
            flag(issues, "PICTURES_DISAGREE", p["id"], "The pictures do not show the same physical edge. Remove the wrong view or split the line.", "REVIEW", held_out_px=held)
        if not held:
            flag(issues, "TWO_VIEWS_ONLY", p["id"], "Nothing checks this line independently. Search for another picture.", "REVIEW")
        for v, side, e, _ in found:
            a, b = v.px(Y, side), v.px(X, side)
            lo, hi = np.maximum(np.minimum(a.min(0), b.min(0)) - 25 * v.scale, 0).astype(int), (np.maximum(a.max(0), b.max(0)) + 25 * v.scale).astype(int)
            cut = v.im[lo[1] : hi[1], lo[0] : hi[0]]
            if min(cut.shape) < 8:
                continue
            f = min(560 / cut.shape[1], 240 / cut.shape[0])
            t = cv.cvtColor(cv.resize(cut, None, fx=f, fy=f, interpolation=cv.INTER_CUBIC).clip(0, 255).astype(np.uint8), cv.COLOR_GRAY2BGR)
            for q, col in ((b, (90, 90, 255)), (a, (0, 220, 255))):
                cv.polylines(t, [np.round((q - lo) * f * 16).astype(int).reshape(-1, 1, 2)], False, col, 1, cv.LINE_AA, 4)
            tile = np.full((264, 564, 3), 24, np.uint8)
            tile[22 : 22 + t.shape[0], 2 : 2 + t.shape[1]] = t[:240, :560]
            cv.putText(tile, f"{p['id']}  {v.name}{'' if side > 0 else ' far'}  {fit[v.name + ('' if side > 0 else ' far')][0]:.1f} px", (6, 15), 0, 0.42, (255, 255, 255), 1, cv.LINE_AA)
            sheet.append(tile)
        p["marks_mm"] = np.round(Y[::2], 3).tolist()
        p.update(tol_mm=0.4, max_cv=48)  # already calm, so the draft must copy it and not smooth it again
    audit({p["id"]: (p["marks_mm"], p.get("closed")) for p in req["paths"] if p["id"] in rows}, issues,
          over={p["id"] for p in req["paths"] if p.get("type") == "shut"})
    check(rows or issues, "No path matches lines")
    write(dst / "request.json", req)
    for page in range(0, len(sheet), 30):
        tiles = sheet[page : page + 30]
        while len(tiles) % 3:
            tiles.append(np.full((264, 564, 3), 24, np.uint8))
        ok, data = cv.imencode(".jpg", np.vstack([np.hstack(tiles[i : i + 3]) for i in range(0, len(tiles), 3)]))
        (dst / f"snap-{page // 30 + 1}.jpg").write_bytes(data.tobytes())
    mids = [r["held_out_px"][k] for r in rows.values() for k in r["held_out_px"]]
    data = dict(status=result(issues), scope="Lines moved to measured edges. Draft them again and let the user confirm.", issues=issues, lines=rows,
                inputs={"request": file_id(base)}, ready_for_panel_trial=False,
                brief=dict(lines=len(rows), pictures=len(views), held_out_median_px=round(float(np.median(mids)), 2) if mids else None,
                           moved_max_mm=round(max([r["moved_mm"]["max"] for r in rows.values()] or [0]), 1), look_at="snap-1.jpg", next="draft with request.json"))  # fmt: skip
    write(dst / "report.json", data)
    return data
