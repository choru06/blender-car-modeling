"""Corners first. The corner of a lamp, a grille or a bumper facet is a real point: two photos fix it in all three directions, while the edges
between two corners often run level and say nothing about their own depth. So corners and edges are solved together, edges begin and end in
their corners, and what is one pressed face stays one face.

joints.json: {"cameras": "traced/request.json",
 "points": {"A": {"P2 left": [828, 555], "P17 right": [902, 692]}, "Mid": {"start": [-2124, 0, 727], "hold_mm": 15, "middle": true}},
 "lines": {"FogTop": {"from": "A", "to": "E", "photos": {"P2 left": [[690, 560], [760, 556]]}, "numbers": 1}},
 "faces": {"FogFrame": {"lines": ["FogTop", "FogSide"], "points": ["A"], "off_mm": 1.5, "shape": "bow"}},
 "round": {"A": {"lines": ["FogTop", "FogSide"], "radius_mm": 22}}}"""

import numpy as np
from scipy.optimize import least_squares
import edit
import law
from quality import check, flag, read, result, write
from stroke import View

SHAPES = dict(plane=((0, 0), (1, 0), (0, 1)), bow=((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)))


class Net:
    def __init__(self, spec, cams):
        self.views, self.spec = {}, spec
        self.names = list(spec["points"])
        self.at = {n: k for k, n in enumerate(self.names)}
        self.seen = [(self.at[n], self.view(v, cams), np.asarray(p, float), n, v) for n, r in spec["points"].items() for v, p in r.items() if v not in ("middle", "start", "hold_mm")]
        self.held = [(self.at[n], np.asarray(r["start"], float), float(r["hold_mm"])) for n, r in spec["points"].items() if r.get("hold_mm")]
        self.mid = [self.at[n] for n, r in spec["points"].items() if r.get("middle")]
        self.lines, k = {}, 3 * len(self.names)
        for n, r in spec["lines"].items():
            check(r.get("from") in self.at and r.get("to") in self.at, f"joints: line {n} needs from and to, both names of points")
            m = int(r.get("numbers", 1))
            check(0 <= m <= 5, f"joints: numbers of {n} is 0 for a straight line, 1 for one bow, up to 5")
            px = [(self.view(v, cams), np.asarray(p, float), v) for v, p in (r.get("photos") or {}).items()]
            self.lines[n] = dict(a=self.at[r["from"]], b=self.at[r["to"]], free=slice(k, k + 3 * m), m=m, px=px, level=[e for e, q in ((0, "from"), (-1, "to")) if spec["points"][r[q]].get("middle")], via=[self.at[p] for p in r.get("through", [])])
            k += 3 * m
        self.size = k
        self.B = {m: law.bezier(np.linspace(0, 1, 61), m + 1) for m in range(6)}
        self.faces = {n: dict(lines=f.get("lines", []), points=[self.at[p] for p in f.get("points", [])], off=float(f.get("off_mm", 1.5)), shape=SHAPES[f.get("shape", "bow")]) for n, f in (spec.get("faces") or {}).items()}

    def view(self, name, cams):
        if name not in self.views:
            w = name.split()
            check(w[0] in cams, f"joints: no camera {w[0]}")
            cam = cams[w[0]]
            self.views[name] = View(cam, -1 if "left" in w else 1 if "right" in w else (1 if cam["matrix_world"][1][3] > 0 else -1))
        return self.views[name]

    def ray(self, v, p):
        d = v.R @ np.array([(p[0] - v.c[0]) / v.f, -(p[1] - v.c[1]) / v.f, -1.0])
        return d / np.linalg.norm(d)

    def begin(self, old=None):
        x = np.zeros(self.size)
        for k, n in enumerate(self.names):
            A, b = np.eye(3) * 1e-6, np.zeros(3)
            for i, v, p, *_ in self.seen:
                if i == k:
                    d = self.ray(v, p)
                    M = np.eye(3) - np.outer(d, d)
                    A += M
                    b += M @ v.O
            s = self.spec["points"][n].get("start")
            q = np.asarray(s, float) if s is not None else np.linalg.solve(A, b)
            if k in self.mid:
                q[1] = 0
            x[3 * k : 3 * k + 3] = q
        for r in self.lines.values():
            t = (np.arange(r["m"]) + 1)[:, None] / (r["m"] + 1)
            x[r["free"]] = (x[3 * r["a"] : 3 * r["a"] + 3] * (1 - t) + x[3 * r["b"] : 3 * r["b"] + 3] * t).ravel()
        self.x0 = x.copy()
        return x

    def control(self, x, r):
        C = np.vstack([x[3 * r["a"] : 3 * r["a"] + 3], x[r["free"]].reshape(-1, 3), x[3 * r["b"] : 3 * r["b"] + 3]])
        if len(C) > 2:  # over the middle of the car a line runs level
            if 0 in r["level"]:
                C[1, [0, 2]] = C[0, [0, 2]]
            if -1 in r["level"]:
                C[-2, [0, 2]] = C[-1, [0, 2]]
        return C

    def curve(self, x, r):
        return self.B[r["m"]] @ self.control(x, r)

    def cost(self, x, full=False):
        out, told = [], {}
        for k, v, p, n, name in self.seen:
            e = v.px(x[None, 3 * k : 3 * k + 3])[0] - p
            out.append(e / 0.8)
            told.setdefault(n, {})[name] = float(np.linalg.norm(e))
        X = {}
        for n, r in self.lines.items():
            X[n] = c = self.curve(x, r)
            for v, p, name in r["px"]:
                u = v.px(c)
                i = np.clip(np.linalg.norm(p[:, None] - u[None], axis=2).argmin(1), 1, len(u) - 2)
                w = u[i + 1] - u[i - 1]
                w /= np.linalg.norm(w, axis=1)[:, None] + 1e-9
                q = p - u[i]
                off = q[:, 1] * w[:, 0] - q[:, 0] * w[:, 1]
                out.append(off / 0.7)
                told.setdefault(n, {})[name] = float(np.percentile(np.abs(off), 80))
            C = self.control(x, r)
            if r["m"]:
                even = np.linspace(0, 1, len(C))[:, None] * (C[-1] - C[0]) + C[0]
                out.append(((C - even)[1:-1] / 220.0).ravel())
                chord = C[-1] - C[0]  # the inner numbers stay in order between the two corners, so no end turns back into a hook
                out.append((C - even)[1:-1] @ chord / (chord @ chord + 1e-9) * (len(C) - 1) / 0.25)
                if len(C) > 3:
                    out.append((np.diff(C, 3, axis=0) / 60.0).ravel())
            for k in r["via"]:
                p = x[3 * k : 3 * k + 3]
                i = np.clip(np.linalg.norm(c - p, axis=1).argmin(), 1, len(c) - 2)
                t = c[i + 1] - c[i - 1]
                t /= np.linalg.norm(t) + 1e-9
                d = p - c[i]
                out.append((d - (d @ t) * t) / 0.7)
        for n, f in self.faces.items():
            P = np.vstack([X[k][::5] for k in f["lines"]] + [x[3 * k : 3 * k + 3][None] for k in f["points"]])
            if n not in self.frame:
                c = P.mean(0)
                self.frame[n] = c, np.linalg.svd(P - c, full_matrices=False)[2]
            c, R = self.frame[n]
            q = (P - c) @ R.T / 200.0
            A = np.stack([q[:, 0] ** a * q[:, 1] ** b for a, b in f["shape"]], 1)
            keep = np.array([0.0 if a + b < 2 else 0.02 for a, b in f["shape"]])
            h = (P - c) @ R[2]
            k = np.linalg.solve(A.T @ A + np.diag(keep * len(A) + 1e-9), A.T @ h)
            d = h - A @ k
            out.append(d / f["off"])
            told.setdefault("face " + n, {})["mm"] = float(np.sqrt(np.mean(d**2)))
        for k in self.mid:
            out.append(x[3 * k + 1 : 3 * k + 2] / 0.05)
        for k, p, mm in self.held:
            out.append((x[3 * k : 3 * k + 3] - p) / mm)
        out.append((x - self.x0) / 400.0)
        return told if full else np.concatenate(out)

    def solve(self):
        x = self.begin()
        for _ in range(3):
            self.frame = {}
            self.cost(x)
            z = least_squares(self.cost, x, loss="soft_l1", f_scale=2.0, x_scale=50.0, max_nfev=25)
            moved = np.abs(z.x - x).max()
            x = z.x
            if moved < 0.3:
                break
        J = z.jac
        self.unsure = np.sqrt(np.diag(np.linalg.inv(J.T @ J + np.eye(len(x)) * 1e-9)))
        return x


def arc(X, Y, radius):
    """Two runs that meet in a point, rounded there. The point of the net becomes the middle of the arc"""
    corner = X[-1]
    s, t = edit.measure(X), edit.measure(Y)
    a = X[-1] - np.array([np.interp(s[-1] - min(40, s[-1] / 3), s, c) for c in X.T])
    b = np.array([np.interp(min(40, t[-1] / 3), t, c) for c in Y.T]) - Y[0]
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    turn = np.arccos(np.clip(a @ b, -1, 1))
    back = min(radius * np.tan(turn / 2), 0.45 * s[-1], 0.45 * t[-1])
    if turn < np.radians(8) or back < 1:
        return X, Y
    p = np.array([np.interp(s[-1] - back, s, c) for c in X.T])
    q = np.array([np.interp(back, t, c) for c in Y.T])
    k = back * 4 / 3 * np.tan(turn / 4) / np.tan(turn / 2)
    A = law.bezier(np.linspace(0, 1, 25), 3) @ np.array([p, p + a * k, q - b * k, q])
    return np.vstack([X[s < s[-1] - back - 0.5], A[:13]]), np.vstack([A[12:], Y[t > back + 0.5]])


def run(src, dst):
    spec = read(src)
    ok = {"cameras", "points", "lines", "faces", "round"}
    check(not set(spec) - ok and spec.get("points") and spec.get("lines"), "joints.json holds cameras, points, lines, faces, round")
    cams = read(src.parent / spec["cameras"])
    net = Net(spec, cams.get("cameras", cams))
    x = net.solve()
    told = net.cost(x, True)
    lines = {n: net.curve(x, r) for n, r in net.lines.items()}
    points = {n: x[3 * k : 3 * k + 3] for n, k in net.at.items()}
    for n, r in (spec.get("round") or {}).items():
        a, b = r["lines"]
        check(a in lines and b in lines and n in net.at, f"joints: round {n} needs two lines that meet there")
        P = points[n]
        A = lines[a] if np.linalg.norm(lines[a][-1] - P) < np.linalg.norm(lines[a][0] - P) else lines[a][::-1]
        B = lines[b] if np.linalg.norm(lines[b][0] - P) < np.linalg.norm(lines[b][-1] - P) else lines[b][::-1]
        fa, fb = A is not lines[a], B is not lines[b]
        A, B = arc(A, B, float(r["radius_mm"]))
        lines[a], lines[b], points[n] = A[::-1] if fa else A, B[::-1] if fb else B, A[-1]
    issues = []
    for n, r in told.items():
        for v, e in r.items():
            if v != "mm" and e > 3.5:
                flag(issues, "PHOTOS_DISAGREE", f"{n} in {v}", f"{e:.1f} px off. Another corner or edge was read there, or the camera is off", "REVIEW")
    for n, k in net.at.items():
        if net.unsure[3 * k : 3 * k + 3].max() > 12:
            flag(issues, "DEPTH_UNSURE", n, f"Could still move {net.unsure[3 * k:3 * k + 3].max():.0f} mm. Read it in a photo from another side", "REVIEW")
    write(dst / "joints.json", dict(lines={n: np.round(X, 3).tolist() for n, X in lines.items()}, points={n: np.round(p, 2).tolist() for n, p in points.items()}))
    err = [e for r in told.values() for v, e in r.items() if v != "mm"]
    report = dict(status=result(issues), scope="Corners and edges read in photos and solved together", issues=issues, fits={n: {v: round(e, 1) for v, e in r.items()} for n, r in told.items()}, unsure_mm={n: np.round(net.unsure[3 * k : 3 * k + 3], 1).tolist() for n, k in net.at.items()},
                  brief=dict(points=len(points), lines=len(lines), median_px=round(float(np.median(err)), 2), worst_px=round(float(max(err)), 1), result="joints.json"))  # fmt: skip
    write(dst / "report.json", report)
    return report
