"""All lines and all cameras against all photos at once. Lines that were traced one by one, or taken from a drawing, are each a little off, and every camera is a
little off to suit them. Only together can they be right: every line looks for its own edge in every photo, all cameras and lines give way together, and again.

adjust.json: {"lines": "lines.json", "cameras": "request.json", "images": "request.json", "body": "body7", "hold_out": ["P7"], "stay": ["Roof*"], "gaps": ["Door*"]}
body: a built body of the car, to know what hides what. hold_out: photos whose edges move no line. They prove the rest. stay: lines that keep their place.
folds: lines where the metal only turns. The edge a photo shows there wanders with the light, so they say little"""

from fnmatch import fnmatchcase
import json
import os
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import map_coordinates, uniform_filter1d
from scipy.spatial import cKDTree

import blueprint
import edit
import law
from fit import _lines_at, as_world, depth_map, from_world, shoot, turn
from quality import check, flag, read, result, write
from rules import HELP

PX = 0.6  # how sharply an edge can be read
CAM = np.array([0.03] * 3 + [0.0] * 3 + [0.12, 0.05, 0.05])  # how far a camera may be off: radians, metres (by its distance), log focal length, middle of the picture


class Line:
    """A line may shift and bend a little, calmly. It keeps its own fine shape"""

    def __init__(self, name, X, long=170.0, least=2):
        self.name, self.X = name, np.array(X, float)
        s = edit.measure(self.X)
        self.m = int(np.clip(round(s[-1] / long) + 1, least, 20))
        k = np.linspace(0, s[-1], self.m)
        self.B = CubicSpline(k, np.eye(self.m), bc_type="natural")(s) if self.m > 2 else np.stack([1 - s / s[-1], s / s[-1]], 1)
        self.step = s[-1] / (self.m - 1)
        self.d = np.zeros((self.m, 3))

    def now(self):
        return self.X + self.B @ self.d


def joints(lines, near=2.0, plan=None):
    """Where lines meet: (line, row, other line, row, may slide along itself, may slide along the other). plan: a live file, whose corners say what crosses"""
    out = []
    if plan:
        at = _lines_at(plan["panels"])
        for k, p in plan["nodes"].items():
            some = []
            for n in sorted(at.get(k, ())) if not isinstance(p, str) else ():
                if n in lines:
                    _, gap, i = edit.near(lines[n].X, np.asarray(p, float))
                    if gap < 6:
                        r = int(round(i))
                        some.append((n, r, 1 < r < len(lines[n].X) - 2))
            for (n, r, a), (o, q, b) in zip(some[:-1], some[1:]):
                out.append((n, r, o, q, a, b))
        # two corners a finger's breadth apart move as one, or the short side between them closes
        P = {k: np.asarray(p, float) for k, p in plan["nodes"].items() if not isinstance(p, str)}
        for n, on in _lines_at(plan["panels"], turned=True).items():
            on = sorted((edit.near(lines[n].X, P[k])[2], k) for k in on if k in P) if n in lines else []
            for (_, a), (_, b) in zip(on[:-1], on[1:]):
                if 0.5 < np.linalg.norm(P[a] - P[b]) < 40:
                    la, lb = ([(o, int(round(edit.near(lines[o].X, P[k])[2]))) for o in sorted(at.get(k, ())) if o in lines and o != n] for k in (a, b))
                    if la and lb and la[0][0] != lb[0][0]:
                        out.append((*la[0], *lb[0], False, False))
    boxes = {n: (l.X.min(0) - near, l.X.max(0) + near) for n, l in lines.items()}
    for n, l in lines.items():
        for e in (0, len(l.X) - 1):
            p = l.X[e]
            for o, k in lines.items():
                if o == n or (p < boxes[o][0]).any() or (p > boxes[o][1]).any():
                    continue
                q, gap, at = edit.near(k.X, p)
                if gap > near:
                    continue
                end = at < 0.6 or at > len(k.X) - 1.6
                if end and n > o:
                    continue
                out.append((n, e, o, int(round(at)), False, not end))
    return out


def side_by_side(lines, near=30.0, every=50.0):
    """Two lines close to each other are the two edges of one strip, and err together. Let go one by one they would cross or swallow it.
    -> (line, row, other line, row, from one to the other, how much that may change)"""
    out, names = [], [n for n in lines if not n.startswith(HELP)]
    box = {n: (lines[n].X.min(0) - near, lines[n].X.max(0) + near) for n in names}
    for n in names:
        X = lines[n].X
        s = edit.measure(X)
        rows = np.unique(np.searchsorted(s, np.arange(every / 2, s[-1], every)).clip(0, len(X) - 1))
        for o in names:
            if o == n or (box[n][1] < box[o][0]).any() or (box[n][0] > box[o][1]).any():
                continue
            d, i = cKDTree(lines[o].X).query(X[rows])
            for r, gap, j in zip(rows, d, i):
                if 1.0 < gap < near and 0 < j < len(lines[o].X) - 1:
                    out.append((n, int(r), o, int(j), X[r] - lines[o].X[j], 0.4 + 0.12 * gap))
    return out


def far_off(cam):
    """Metres from the camera to the middle of the car, as deep as the picture goes"""
    return float((np.array([0, 0, 0.7]) - cam[3:6]) @ turn(cam[:3])[2])


def nearest_edge(g, w, reach, kind, step=3.0):
    """The clear edge nearest to a line, as one path. With it: which points are worth something, and how alone that edge stands (0 to 1). Beside a line runs often
    another edge just as strong, a lip, a shadow, a reflection. Then nobody can say from this photo alone which one is meant"""
    x0, y0 = np.maximum(np.floor(w.min(0) - reach - 14), 0).astype(int)
    x1, y1 = np.ceil(w.max(0) + reach + 15).astype(int)
    n = max(5, int(np.linalg.norm(np.diff(w, axis=0), axis=1).sum() / step))
    q = law.even(np.c_[w - [x0, y0], np.zeros(len(w))], n)[:, :2]
    t = np.gradient(q, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9
    side = np.stack([-t[:, 1], t[:, 0]], 1)
    r = np.arange(-reach - 3, reach + 3.01, 0.5)
    at = q[:, None] + r[None, :, None] * side[:, None]
    E = map_coordinates(blueprint.signal(g[y0:y1, x0:x1], kind, 0.9), [at[..., 1], at[..., 0]], order=1, mode="constant")
    # what runs along the line adds up, what crosses it does not
    k = max(3, min(n, int(60 / step)) | 1)
    A = uniform_filter1d(E, k, axis=0, mode="nearest")
    top = np.percentile(A.max(1), 70) + 1e-6
    pay = 4.0 * np.minimum((r[:, None] - r[None]) ** 2, 4.0)
    C = -np.minimum((0.4 * E + 0.6 * A) / top, 1.0) + 0.9 * (np.abs(r) / reach) ** 1.5
    best, back = C[0], []
    for i in range(1, n):
        a = best[None] + pay
        j = a.argmin(1)
        back.append(j)
        best = a[np.arange(len(r)), j] + C[i]
    j = [int(best.argmin())]
    for b in back[::-1]:
        j.append(int(b[j[-1]]))
    j = np.clip(np.array(j[::-1]), 3, len(r) - 4)
    j = j - 2 + np.stack([E[np.arange(n), j + d] for d in range(-2, 3)]).argmax(0)  # the path is smooth, the edge itself lies at the peak beside it
    a, b, c = (E[np.arange(n), j + d] for d in (-1, 0, 1))
    sub = np.clip(0.5 * (a - c) / np.minimum(a - 2 * b + c, -1e-6), -1, 1) * 0.5
    good = (E[np.arange(n), j] > 0.25 * top) & (np.abs(r[j]) <= reach + 1) & (b >= a) & (b >= c)
    mine = A[np.arange(n), j]
    away = np.abs(r[None] - r[j][:, None]) > 2.4
    rival = np.where(away & (np.abs(r)[None] <= reach + 2), A, 0).max(1)
    alone = float(np.median(np.clip(1.6 - rival / (mine + 1e-6), 0, 1)))
    return q + [x0, y0] + (r[j] + sub)[:, None] * side, good, alone


def looks(lines, cams, sizes, grey, hide, reach, gaps):
    """What every photo shows of every line: rows along it, the edge found there and how the line runs in the picture"""
    seen = []
    for v, cam in cams.items():
        size = sizes[v]
        Z, kz, was = hide.get(v, (None, 1, 0.0))
        near = was - far_off(cam)  # the camera may have come closer to the whole car
        paths = {(n, s): shoot(cam, l.now() * [1, s, 1], size) for n, l in lines.items() for s in (1, -1) if s > 0 or np.abs(l.X[:, 1]).max() > 1}
        names = list(paths)
        real = [i for i, (n, _) in enumerate(names) if not n.startswith(HELP)]
        who = np.concatenate([np.full(len(paths[names[i]]), i) for i in real])
        tree = cKDTree(np.vstack([paths[names[i]] for i in real]))
        for i in real:
            n, s = names[i]
            u, X = paths[n, s], lines[n].now() * [1, s, 1]
            d = ((X / 1000 - cam[3:6]) @ turn(cam[:3]).T)[:, 2]
            ok = (u[:, 0] > reach + 3) & (u[:, 1] > reach + 3) & (u[:, 0] < size[0] - reach - 4) & (u[:, 1] < size[1] - reach - 4) & (d > 0.3)
            if Z is not None:
                c = np.round(u * kz).astype(int)
                j = np.flatnonzero(ok)
                ok[j] = d[j] + near < Z[c[j, 1].clip(0, Z.shape[0] - 1), c[j, 0].clip(0, Z.shape[1] - 1)] + 0.03
            edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
            for a, b in zip(edges[::2], edges[1::2]):
                w = u[a:b]
                if b - a < 5 or np.linalg.norm(np.diff(w, axis=0), axis=1).sum() < 26:
                    continue
                p, good, alone = nearest_edge(grey[v], w, reach, "gap" if any(fnmatchcase(n, g) for g in gaps) else "border")
                t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(w, axis=0), axis=1))]
                at = np.interp(np.linspace(0, t[-1], len(p)), t, np.arange(a, b))
                m = np.stack([np.interp(at, np.arange(len(u)), k) for k in u.T], 1)
                g = np.gradient(m, axis=0)
                g /= np.linalg.norm(g, axis=1)[:, None] + 1e-9
                normal = np.stack([-g[:, 1], g[:, 0]], 1)
                own = np.abs(((p - m) * normal).sum(1))
                far, j = tree.query(p, k=min(48, len(who)))
                other = np.where(who[j] == i, 99.0, far).min(1)
                good &= ~((other < 2.2) & (own > other + 0.6))  # that edge belongs to the line beside it
                if good.mean() < 0.45 or good.sum() < 5:
                    continue
                seen.append(dict(line=n, side=s, photo=v, at=at[good], uv=p[good], normal=normal[good], alone=alone, mm=float(np.median(d[a:b]) * 1000 / np.exp(cam[6]) / size[0])))
    return seen


def _huber(q, k=9.0):
    """A little off costs as the square, far off as the distance"""
    return 2 * k * (np.sqrt(1 + q / k) - 1)


def _wish(l, rows):
    """What the metal wants of a line: how far along each way out, in units of how surely it says so"""
    rows = np.asarray(rows, float)
    at = np.array([edit.near(l.X, p)[2] for p in rows[:, :3]])
    i = np.clip(at.astype(int), 0, len(l.X) - 2)
    f = (at - i)[:, None]
    X, B = l.X[i] * (1 - f) + l.X[i + 1] * f, l.B[i] * (1 - f) + l.B[i + 1] * f
    way, sure = rows[:, 3:6], rows[:, 7] * np.sqrt(max(len(rows) / 12.0, 1.0))
    want = ((rows[:, :3] - X) * way).sum(1) + rows[:, 6]
    return (B[:, :, None] * way[:, None, :]).reshape(len(B), -1) / sure[:, None], want / sure


def solve(lines, cams, sizes, seen, ties, stay=(), held=(), start=None, rounds=6, soft=2.0, sure=8.0, weigh=None, loose={}, metal=(), rim=None, far=3.0, pairs=()):
    """Lines and cameras together, least squares with little said by what does not fit"""
    names = [n for n in lines if not any(fnmatchcase(n, k) for k in stay)]
    where, size = {}, 0
    for n in names:
        where[n] = size
        size += 3 * lines[n].m
    eyes = {v: size + 9 * i for i, v in enumerate(cams)}
    size += 9 * len(cams)
    start = start or {v: c.copy() for v, c in cams.items()}
    base = np.zeros((size, size))
    asked = {n for n, _ in metal}
    for n in names:
        l, o = lines[n], where[n]
        # a stretch read again by hand lay on a wrong edge, so where it was says little. The rest of the line keeps its hold
        k = np.arange(l.m) * l.step
        a, b = loose[n] if n in loose else (1.0, 0.0)
        wide = np.where((k > a - 60) & (k < b + 60), 8.0, 1.0)
        P = np.diag(1 / (sure * np.maximum(wide, 3.0 if n in asked else 1.0)) ** 2)  # where the metal has a say, the old drawing has less
        for j in range(1, l.m - 1):
            w = np.zeros(l.m)
            w[j - 1 : j + 2] = 1, -2, 1
            P += np.outer(w, w) / (0.8 * min(wide[j], 3.0) * (l.step / 170.0) ** 2) ** 2
        for a in range(3):
            i = o + np.arange(l.m) * 3 + a
            base[np.ix_(i, i)] += P
        for e in (0, -1):
            if abs(l.X[e, 1]) < 1e-6:  # what ends on the middle of the car stays on it, and crosses it square
                i = o + (0 if e == 0 else l.m - 1) * 3 + 1
                base[i, i] += 1e4
        if np.abs(l.X[:, 1]).max() < 1e-6:
            i = o + np.arange(l.m) * 3 + 1
            base[i, i] += 1e4
    pull, slack = np.zeros(size), 0.0
    for n, e, o, r, *slide in ties:
        A = np.zeros((3, size))
        gap = lines[n].X[e] - lines[o].X[r] - (slide[2] if len(slide) > 2 else 0.0)  # what was drawn anew may have left its corner
        free = []
        for k, row, s, along in ((n, e, 1.0, slide[0]), (o, r, -1.0, slide[1])):
            if k in where:
                for a in range(3):
                    A[a, where[k] + np.arange(lines[k].m) * 3 + a] += s * lines[k].B[row]
            if along:
                X = lines[k].X
                free.append(X[min(row + 1, len(X) - 1)] - X[max(row - 1, 0)])
        if free:  # lines that cross may cross elsewhere, but cross they must
            Q = np.linalg.qr(np.array([t / (np.linalg.norm(t) + 1e-9) for t in free]).T)[0]
            A, gap = (np.eye(3) - Q @ Q.T) @ A, (np.eye(3) - Q @ Q.T) @ gap
        base += A.T @ A / 0.25**2
        pull += A.T @ gap / 0.25**2
        slack += gap @ gap / 0.25**2
    for n, r, o, j, gap, sd in pairs:
        c, w = [], []
        for k, row, sign in ((n, r, 1.0), (o, j, -1.0)):
            if k in where:
                c.append(where[k] + 3 * np.arange(lines[k].m))
                w.append(sign * lines[k].B[row])
        if c:
            c, w, off = np.concatenate(c), np.concatenate(w), lines[n].X[r] - lines[o].X[j] - gap
            for a in range(3):
                base[np.ix_(c + a, c + a)] += np.outer(w, w) / sd**2
                pull[c + a] += w * off[a] / sd**2
            slack += off @ off / sd**2
    metal = [(where[n] + np.arange(3 * lines[n].m), *_wish(lines[n], rows)) for n, rows in metal if n in where]
    for v, i in eyes.items():
        s = CAM.copy()
        s[3:6] = 0.12 * np.linalg.norm(start[v][3:6])
        base[np.arange(i, i + 9), np.arange(i, i + 9)] += 1 / s**2
    h = np.array([1e-5] * 3 + [1e-4] * 3 + [1e-5] * 3)

    def places(r):
        l = lines[r["line"]]
        i = np.clip(r["at"].astype(int), 0, len(l.X) - 2)
        f = (r["at"] - i)[:, None]
        return l.X[i] * (1 - f) + l.X[i + 1] * f, l.B[i] * (1 - f) + l.B[i + 1] * f

    def weight(r, n):
        if r.get("hand"):
            return 2.0 / PX**2
        return min(1.0, 12.0 / n) * (0.05 + 0.95 * r["alone"]) * r.get("say", 1.0) * (weigh or {}).get((r["line"], r["photo"], r["side"]), 1.0) / PX**2

    fixed = [(r, *places(r)) for r in seen]
    # where the car stands against its background says where the camera stood: lines on one face of the car leave open how far away it was and how high.
    # The metal there may itself be off. Then every photo sees it off by as much, while a camera that is off sees all panels of its photo wrong
    rim = {v: r for v, r in (rim or {}).items() if v in eyes}
    panels = sorted({p for r in rim.values() for p in r["panel"]})
    skin = {p: size + i for i, p in enumerate(panels)}
    size += len(panels)
    base = np.pad(base, (0, len(panels)))
    pull = np.pad(pull, (0, len(panels)))
    for p, i in skin.items():
        base[i, i] = 1 / 12.0**2
    swell = np.zeros(len(panels))
    RIM = 1.0

    def against(v, cam, d):
        r = rim[v]
        return (((r["uv"] - shoot(cam, r["X"], sizes[v])) * r["way"]).sum(1) - d[r["k"]] / r["per_px"]) / r["sd"]

    for r in rim.values():
        r["k"] = np.array([panels.index(p) for p in r["panel"]])

    def cost(D, C, d):
        x = np.zeros(size)
        x[size - len(d) :] = d
        for n in names:
            x[where[n] : where[n] + 3 * lines[n].m] = D[n].ravel()
        for v, i in eyes.items():
            x[i : i + 9] = C[v] - start[v]
        total = x @ base @ x + 2 * x @ pull + slack
        for r, X, B in fixed:
            p = shoot(C[r["photo"]], (X + B @ D.get(r["line"], lines[r["line"]].d)) * [1, r["side"], 1], sizes[r["photo"]])
            q = ((r["uv"] - p) * r["normal"]).sum(1) ** 2
            far = r.get("soft", soft) ** 2
            total += weight(r, len(q)) * float((far * q / (far + q)).sum())
        for c, J, want in metal:
            total += float(_huber((J @ x[c] - want) ** 2).sum())
        for v in rim:
            q = against(v, C[v], d) ** 2
            total += RIM * float((far**2 * q / (far**2 + q)).sum())
        return total

    damp, last = 1e-3, cost({n: lines[n].d for n in names}, cams, swell)
    for _ in range(rounds):
        A, b = base.copy(), np.zeros(size)
        x0 = np.zeros(size)
        for n in names:
            x0[where[n] : where[n] + 3 * lines[n].m] = lines[n].d.ravel()
        for v, i in eyes.items():
            x0[i : i + 9] = cams[v] - start[v]
        x0[size - len(swell) :] = swell
        b -= base @ x0 + pull
        for r, X0, B in fixed:
            n, v, s = r["line"], r["photo"], r["side"]
            l, cam, z = lines[n], cams[v], sizes[v]
            X = (X0 + B @ l.d) * [1, s, 1]
            p = shoot(cam, X, z)
            off = ((r["uv"] - p) * r["normal"]).sum(1)
            w = weight(r, len(off)) / (1 + (off / r.get("soft", soft)) ** 2) ** 2
            G = np.stack([shoot(cam, X + e, z) - shoot(cam, X - e, z) for e in np.eye(3) * 0.5], 2)
            g = np.einsum("na,nab->nb", r["normal"], G) * [1, s, 1]
            J = np.stack([((shoot(cam + e, X, z) - shoot(cam - e, X, z)) * r["normal"]).sum(1) / 2 / k for e, k in zip(np.diag(h), h)], 1)
            c = eyes[v] + np.arange(9)
            if n in where and v not in held:
                q = where[n] + np.arange(3 * l.m)
                J = np.hstack([(B[:, :, None] * g[:, None, :]).reshape(len(B), -1), J])
                c = np.r_[q, c]
            A[np.ix_(c, c)] += J.T @ (J * w[:, None])
            b[c] += J.T @ (w * off)
        for c, J, want in metal:
            r_ = want - J @ x0[c]
            w = 1 / np.sqrt(1 + r_**2 / 9.0)
            A[np.ix_(c, c)] += J.T @ (J * w[:, None])
            b[c] += J.T @ (w * r_)
        for v, r in rim.items():
            off = against(v, cams[v], swell)
            w = RIM / (1 + (off / far) ** 2) ** 2
            J = np.stack([((shoot(cams[v] + e, r["X"], sizes[v]) - shoot(cams[v] - e, r["X"], sizes[v])) * r["way"]).sum(1) / 2 / k / r["sd"] for e, k in zip(np.diag(h), h)], 1)
            K = np.zeros((len(off), len(panels)))
            K[np.arange(len(off)), r["k"]] = 1 / r["per_px"] / r["sd"]
            J, c = np.hstack([J, K]), np.r_[eyes[v] + np.arange(9), size - len(panels) + np.arange(len(panels))]
            A[np.ix_(c, c)] += J.T @ (J * w[:, None])
            b[c] += J.T @ (w * off)
        # a step counts only when everything together lies better than before
        for _try in range(8):
            x = np.linalg.solve(A + np.diag(np.diag(A)) * damp + np.eye(size) * 1e-9, b)
            D = {n: lines[n].d + x[where[n] : where[n] + 3 * lines[n].m].reshape(-1, 3) for n in names}
            C = {v: cams[v] + x[i : i + 9] for v, i in eyes.items()}
            S = swell + x[size - len(swell) :]
            now = cost(D, C, S)
            if now < last:
                break
            damp = max(damp, 1e-4) * 6
        else:
            break
        damp = max(damp / 6, 1e-6)
        done = last - now < 1e-4 * last
        last = now
        for n in names:
            lines[n].d = D[n]
        for v in cams:
            cams[v] = C[v]
        swell = S
        if done:
            break
    return lines, cams, {p: round(float(x), 1) for p, x in zip(panels, swell)}


def certain(seen, lines, cams, sizes, px=1.3, blind=30.0, places=14, wide=60.0):
    """How well the photos know every line, each way on its own: {line: [[share of its length, xx, yy, zz, xy, xz, yz in mm²], ..]}.
    A photo sees a line only across. So a line that runs level tells cameras of one height nothing about how far forward it lies, however sharp
    its edge is, and there the metal has to say it"""
    know = {n: np.zeros((places, 3, 3)) for n in lines}
    for r in seen:
        l, cam, z = lines[r["line"]], cams[r["photo"]], sizes[r["photo"]]
        X = l.now()
        s = edit.measure(X)
        i = np.clip(r["at"].astype(int), 0, len(X) - 2)
        f = (r["at"] - i)[:, None]
        p, u = (X[i] * (1 - f) + X[i + 1] * f) * [1, r["side"], 1], s[i] * (1 - f[:, 0]) + s[i + 1] * f[:, 0]
        G = np.stack([shoot(cam, p + e, z) - shoot(cam, p - e, z) for e in np.eye(3) * 0.5], 2)
        g = np.einsum("na,nab->nb", r["normal"], G) * [1, r["side"], 1]
        off = ((r["uv"] - shoot(cam, p, z)) * r["normal"]).sum(1)
        say = r.get("say", 1.0) * (1.0 if r.get("hand") else 0.15 + 0.85 * r["alone"]) / (1 + (off / 2.5) ** 2)
        reach = max(wide, s[-1] / (places - 1))
        for k, at in enumerate(np.linspace(0, s[-1], places)):
            w = np.exp(-(((u - at) / reach) ** 2)) * say
            if w.sum() > 1e-3:  # rows side by side in one photo err together. They count as one look
                know[r["line"]][k] += np.einsum("n,na,nb->ab", w, g, g) / max(w.sum(), 1.0) / px**2
    out = {}
    for n, K in know.items():
        if not K.any():
            continue
        V = np.linalg.inv(K + np.eye(3) / blind**2)
        out[n] = [[round(k / (places - 1), 4), *(round(float(v[a, b]), 2) for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)))] for k, v in enumerate(V)]
    return out


def by_hand(clicks, lines, cams, sizes):
    """Clicks along a line, read again large. {photo: {line: [[x, y], ..]}}, on the side the camera stands on, or "left:line", "right:line".
    "line@start", "line@end": one click on the very end, which holds it both ways"""
    seen = []
    for v, some in clicks.items():
        for text, uv in some.items():
            where, _, n = text.rpartition(":")
            n, _, end = n.partition("@")
            check(n in lines and v in cams, f"clicks {v} {text}: no such line or photo")
            check(where in ("", "left", "right"), f"clicks {v} {text}: left or right, as the driver sees it")
            s = -1 if where == "left" or (not where and cams[v][4] < 0) else 1
            X = lines[n].now() * [1, s, 1]
            q = shoot(cams[v], X, sizes[v])
            uv = np.asarray(uv, float).reshape(-1, 2)
            if end:
                check(end in ("start", "end") and len(uv) == 1, f"clicks {v} {text}: line@start or line@end, one click")
                row = 0.0 if end == "start" else len(X) - 1.001
                seen.append(dict(line=n, side=s, photo=v, at=np.full(2, row), uv=np.repeat(uv, 2, 0), normal=np.eye(2), alone=1.0, hand=True, end=True, soft=25.0, mm=1.0))
                continue
            at = np.array([edit.near(np.c_[q, np.zeros(len(q))], [*p, 0])[2] for p in uv])
            g = np.gradient(q, axis=0)
            g /= np.linalg.norm(g, axis=1)[:, None] + 1e-9
            i = np.clip(np.round(at).astype(int), 0, len(q) - 1)
            seen.append(dict(line=n, side=s, photo=v, at=np.clip(at, 0, len(q) - 1.001), uv=uv, normal=np.stack([-g[i, 1], g[i, 0]], 1), alone=1.0, hand=True, soft=15.0, mm=1.0))
    return seen


def outside(r, a, b, lines, least=6):
    """Leaves only what was seen beside the clicked stretch. False when that is too little"""
    s = edit.measure(lines[r["line"]].now())
    u = np.interp(r["at"], np.arange(len(s)), s)
    keep = (u < a - 40) | (u > b + 40)
    if keep.sum() < least:
        return False
    for k in ("at", "uv", "normal"):
        r[k] = r[k][keep]
    return True


def table(seen, lines, cams, sizes):
    """How far every line lies from its edge in every photo: px and mm, to the same side on both halves"""
    rows = []
    for r in seen:
        l = lines[r["line"]].now()
        X = np.stack([np.interp(r["at"], np.arange(len(l)), c) for c in l.T], 1) * [1, r["side"], 1]
        off = ((r["uv"] - shoot(cams[r["photo"]], X, sizes[r["photo"]])) * r["normal"]).sum(1)
        rows.append(dict(line=r["line"], photo=r["photo"], side=r["side"], px=float(np.median(off)) * r["side"], wide=float(np.percentile(np.abs(off), 80)), mm=float(np.median(off)) * r["side"] * r["mm"], points=len(off), alone=r["alone"]))
    return rows


def text_other(n, e, lines, near_mm=6.0):
    """The line that passes where this one ends. None at a corner where nothing passes"""
    p = lines[n].X[0 if e == "start" else -1]
    for m, l in lines.items():
        if m != n and not m.startswith("F_"):
            q, d, _ = edit.near(l.X, p)
            if d < near_mm and min(np.linalg.norm(q - l.X[0]), np.linalg.norm(q - l.X[-1])) > 40:
                return m
    return None


def runs_on(spec, plan, lines, ties):
    """Ends that fade out: named, or known from the folds of the plan"""
    out = {}
    for k, f in ((plan or {}).get("folds") or {}).items():
        fade = np.atleast_1d(f.get("fade_mm", 0) if isinstance(f, dict) else 0).astype(float)
        fade = fade if len(fade) == 2 else np.repeat(fade, 2)
        for n in lines:
            if fnmatchcase(n, k):
                for e, mm in zip(("start", "end"), fade):
                    if mm >= 150:
                        out[f"{n}@{e}"] = min(0.8 * mm, 320.0)
    out.update(spec.get("runs_on") or {})
    return {k: v for k, v in out.items() if v and k.split("@")[0] in lines}


def meet(C, nodes, panels, L, old):
    """Corners after everything has moved. A line that runs through a corner stays as it is, and the lines that end there come to it, each as a whole and
    calmly. The other way round every corner pulls a bump into the lines that pass. L, old: lines and
    corners as they were, which say what ended where"""
    at, P = _lines_at(panels), {}
    C = {n: np.array(X, float) for n, X in C.items()}
    long = {n: edit.measure(X)[-1] for n, X in C.items()}
    shifts = {}
    for k, p in nodes.items():
        p = np.asarray(p, float)
        mine = [(n, *edit.near(C[n], p)) for n in sorted(at.get(k, ())) if n in C and n in L]
        if not mine:
            P[k] = p
            continue
        o = np.asarray(old[k], float)
        ends = lambda n, i: 0 if np.linalg.norm(L[n][0] - o) < 2.5 else 1 if np.linalg.norm(L[n][-1] - o) < 2.5 else None
        host = [m for m in mine if ends(m[0], m[3]) is None]
        guest = [m for m in mine if ends(m[0], m[3]) is not None]
        q = p
        if host:
            for _ in range(40):
                q = np.mean([edit.near(C[m[0]], q)[0] for m in host], 0)
            if len(host) == 1 and guest:  # where the guests come from, the host is met in their own direction
                q = edit.near(C[host[0][0]], np.mean([C[m[0]][0 if ends(m[0], m[3]) == 0 else -1] for m in guest], 0))[0]
        else:
            q = np.mean([C[m[0]][0 if ends(m[0], m[3]) == 0 else -1] for m in guest], 0)
        if np.abs(p[1]) < 1e-6:
            q = q * [1, 0, 1]
        P[k] = q
        for m in guest:
            shifts.setdefault(m[0], {})[ends(m[0], m[3])] = q
    for n, some in shifts.items():
        X, s = C[n], edit.measure(C[n]) / long[n]
        a, b = (some[e] - X[0 if e == 0 else -1] if e in some else None for e in (0, 1))
        both = lambda u: 3 * u**2 - 2 * u**3
        if a is None or b is None:
            d = a if b is None else b
            w = 1 - both(np.clip(s / 0.7, 0, 1)) if b is None else both(np.clip((s - 0.3) / 0.7, 0, 1))
            C[n] = X + w[:, None] * d
        else:
            C[n] = X + (1 - both(s))[:, None] * a + both(s)[:, None] * b
    # what lies on a line without ending there is read off again
    for k in P:
        some = [n for n in at.get(k, ()) if n in C]
        if len(some) == 1:
            P[k] = edit.near(C[some[0]], P[k])[0]
    return C, P


def _from(plan, f, dst):
    import os

    return os.path.relpath((Path(plan).resolve().parent / f).resolve(), Path(dst).resolve()).replace(os.sep, "/")


def rebased(d, old, new, keys=("lines", "cameras", "details", "paint", "surface", "images", "body", "net", "held", "design", "project_gaps", "layout")):
    """A live file that goes to another folder: whatever names a file beside the old place is named from the new one"""
    old, new = Path(old).resolve(), Path(new).resolve()

    def walk(x):
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v) for v in x]
        if isinstance(x, str) and 0 < len(x) < 300 and ("/" in x or "." in x or "\\" in x) and (old / x).exists():
            return os.path.relpath((old / x).resolve(), new).replace(os.sep, "/")
        return x

    result = {k: walk(v) if k in keys else v for k, v in d.items()}
    if "net" in keys and "net" in d:
        # An earlier live run often has a plain directory name such as "body7".
        def net_file(v):
            if isinstance(v, str) and v and (old / v).exists():
                return Path(os.path.relpath((old / v).resolve(), new)).as_posix()
            return v

        saved = d["net"]
        result["net"] = [net_file(x) for x in saved] if isinstance(saved, list) else net_file(saved)
    for key in ("held", "layout", "lines", "cameras", "design", "images"):
        # Extensionless files are valid. A named built-in layout must stay a name.
        if key in keys and isinstance(d.get(key), str):
            f = old / d[key]
            result[key] = Path(os.path.relpath(f.resolve(), new)).as_posix() if f.is_file() else d[key]
    if "project_gaps" in keys and isinstance(d.get("project_gaps"), dict):
        master = d["project_gaps"].get("master")
        if isinstance(master, str) and (old / master).is_dir():
            result["project_gaps"]["master"] = os.path.relpath((old / master).resolve(), new).replace(os.sep, "/")
    return result


def summary(rows):
    if not rows:
        return dict(places=0)
    a = np.array([abs(r["px"]) for r in rows])
    m = np.array([abs(r["mm"]) for r in rows])
    return dict(places=len(rows), px=round(float(np.median(a)), 2), mm=round(float(np.median(m)), 2), over_3mm=round(float((m > 3).mean()), 3), over_5mm=round(float((m > 5).mean()), 3))


def per_line(rows):
    by = {}
    for r in rows:
        by.setdefault(r["line"], []).append(r["mm"])
    return {n: dict(photos=len(x), bias_mm=round(float(np.median(x)), 1), disagree_mm=round(float(np.median(np.abs(np.array(x) - np.median(x)))), 1)) for n, x in by.items()}


def run(src, dst):
    src, dst = Path(src), Path(dst)
    spec, base = read(src), Path(src).parent
    ok = {"lines", "cameras", "images", "body", "hold_out", "stay", "gaps", "folds", "reach_px", "plan", "clicks", "runs_on", "keep_shape", "metal", "bands"}
    check(set(spec) <= ok, "adjust knows " + ", ".join(sorted(ok)))
    L = {n: np.array(X, float) for n, X in read((base / spec["lines"]).resolve(strict=True)).items()}
    for X in L.values():  # an end within a hair of the middle of the car is meant to lie on it
        for e in (0, -1):
            if abs(X[e, 1]) < 0.5:
                X[e, 1] = 0.0
    middle = {(n, e) for n, X in L.items() for e in (0, -1) if X[e, 1] == 0}
    lines = {n: Line(n, X) for n, X in L.items() if len(X) > 3}
    world = read((base / spec["cameras"]).resolve(strict=True))
    world = world.get("cameras", world)
    images, at = spec["images"], base
    if isinstance(images, str):
        at = (base / images).resolve(strict=True).parent
        images = read(base / images)
        images = images.get("images", images)
    cams, sizes, grey = {}, {}, {}
    for v, f in images.items():
        if v not in world:
            continue
        im = cv2.imread(str((at / f).resolve(strict=True)), 0)
        check(im is not None, f"{v}: no picture")
        grey[v], sizes[v], cams[v] = im, (im.shape[1], im.shape[0]), from_world(world[v])
        check(abs(im.shape[1] - world[v]["width"]) < 2, f"{v}: the camera was solved for a picture of another size")
    T = None
    if spec.get("body"):
        with np.load((base / spec["body"]).resolve(strict=True) / "skin.npz") as z:
            T = z["points"][z["tri"]]
    clicks = spec.get("clicks") or {}
    if isinstance(clicks, str):
        clicks = read((base / clicks).resolve(strict=True))
    metal, rim = [], {}
    if spec.get("metal"):
        f = (base / spec["metal"]).resolve(strict=True)
        if f.is_dir() and (f / "rim.json").exists():
            for r in read(f / "rim.json"):
                if r["photo"] in cams:
                    rim.setdefault(r["photo"], []).append(r)
            rim = {v: dict(X=np.array([np.array(r["at"]) * [1, r["half"], 1] for r in rows]), uv=np.array([r["uv"] for r in rows]), way=np.array([r["way"] for r in rows]), per_px=np.array([r["per_px"] for r in rows]),
                           sd=np.array([np.hypot(r["sure"], 5.0) / r["per_px"] for r in rows]), panel=[r["panel"] for r in rows]) for v, rows in rim.items()}  # fmt: skip
    held, gaps, stay = list(spec.get("hold_out") or ()), spec.get("gaps") or (), spec.get("stay") or ()
    plan = read((base / spec["plan"]).resolve(strict=True)) if spec.get("plan") else None
    ties = [(*t, lines[t[0]].X[t[1]] - lines[t[2]].X[t[3]]) for t in joints(lines, plan=plan)]
    first = {v: c.copy() for v, c in cams.items()}
    hide = {v: (*depth_map(T, c, sizes[v], 0.5), far_off(c)) for v, c in cams.items()} if T is not None else {}
    measure = lambda reach: looks(lines, cams, sizes, grey, hide, reach, gaps)
    # both times with the same rules: the nearest clear edge that belongs to no other line
    before = table(measure(7.0), lines, cams, sizes)
    log, bumps = [], {}
    bands = spec.get("bands") or (plan or {}).get("bands") or {}
    if bands:  # a moulding of one width
        import live

        B = {n: l.X.copy() for n, l in lines.items()}
        live.banded(B, {b: r for b, r in bands.items() if b in B and r["beside"] in B})
        for b in bands:
            if b in B:
                lines[b] = Line(b, B[b])
    pairs = side_by_side(lines)
    for n, l in lines.items():  # what sticks out of a line and comes back is no shape of a car
        if not n.startswith(HELP) and not any(fnmatchcase(n, k) for k in stay):
            l.X, found = law.calm(l.X)
            if found:
                bumps[n] = found
    # a stretch that is clicked anew forgets how it was drawn before, and a line that fades out goes on the way it was going
    where = {}
    for r in by_hand(clicks, lines, cams, sizes):
        if r.get("end"):
            continue
        s = edit.measure(lines[r["line"]].now())
        a = np.interp(r["at"], np.arange(len(s)), s)
        lo, hi = where.get(r["line"], (1e9, -1e9))
        where[r["line"]] = min(lo, a.min()), max(hi, a.max())
    for n, (a, b) in where.items():
        if not any(fnmatchcase(n, k) for k in spec.get("keep_shape") or ()):
            long_ = edit.measure(lines[n].X)[-1]
            a, b = a - 60, b + 60
            lines[n] = Line(n, law.even(law.anew(lines[n].X, -1 if a < 0 else a, long_ + 1 if b > long_ else b), len(lines[n].X)), float(np.clip(long_ / 6, 60, 260)), 4)  # clicks may shape it, not only shift it
            for e in (0, -1):
                if abs(L[n][e, 1]) < 1e-6:
                    lines[n].X[e, 1] = 0.0
    ran = {}
    for text, tail in runs_on(spec, plan, lines, ties).items():
        n, e = text.split("@")
        other = text_other(n, e, lines)
        if other:
            lines[n].X, went = law.run_on(lines[n].X, 0 if e == "start" else 1, lines[other].X, float(tail))
            row = 0 if e == "start" else len(lines[n].X) - 1
            ties = [t for t in ties if not ((t[0], t[1]) == (n, row) and t[2] == other or (t[2], t[3]) == (n, row) and t[0] == other)]
            ties.append((n, row, other, int(round(edit.near(lines[other].X, lines[n].X[row])[2])), False, True, np.zeros(3)))
            ran[text] = dict(on=other, mm=round(went))
    for reach in spec.get("reach_px") or (6.0, 5.0, 4.0, 4.0, 3.0):
        seen = measure(reach)
        for r in seen:
            r["say"] = 0.12 if any(fnmatchcase(r["line"], k) for k in spec.get("folds") or ()) else 1.0
        if clicks:
            seen = [r for r in seen if reach <= 4 or r["line"] not in where or outside(r, *where[r["line"]], lines)]  # first the clicked stretch has to leave the wrong edge
        weigh = {}
        for r, t in zip(seen, table(seen, lines, cams, sizes)):  # a photo that says something else than all others about a line has probably shown another edge
            weigh.setdefault(r["line"], []).append(((r["line"], r["photo"], r["side"]), t["mm"]))
        weigh = {k: float(1 / (1 + (max(0.0, abs(mm - np.median([x[1] for x in some])) - 2.0) / 3.0) ** 2)) for some in weigh.values() for k, mm in some}
        seen += by_hand(clicks, lines, cams, sizes)
        *_, swell = solve(lines, cams, sizes, seen, ties, stay, held, start=first, weigh=weigh, loose=where, metal=metal, rim=rim, pairs=pairs, far=max(3.0, 2.5 * reach - 5))
        at_rim = {v: round(float(np.median(np.abs(((r["uv"] - shoot(cams[v], r["X"], sizes[v])) * r["way"]).sum(1)))), 1) for v, r in rim.items()}
        log.append(dict(reach_px=reach, outline_px=at_rim, **summary(table([r for r in seen if not r.get("hand")], lines, cams, sizes))))
    after = table(measure(7.0), lines, cams, sizes)
    dst.mkdir(parents=True, exist_ok=True)
    C = {n: (lines[n].now() if n in lines else X) for n, X in L.items()}
    for n, e in middle:
        X = C[n] = np.array(C[n], float)
        u = edit.measure(X) / (edit.measure(X)[-1] + 1e-9)
        X[:, 1] -= X[e, 1] * (1 - u if e == 0 else u) ** 2
    if plan:  # the corners go along, and every line runs exactly through its own
        import live

        live_nodes = live.follow(plan["nodes"], {n: L[n] for n in lines}, {n: C[n].copy() for n in lines}, set(lines))
        P = {k: np.asarray(p, float) for k, p in live_nodes.items() if not isinstance(p, str)}
        S, P = meet({n: X for n, X in C.items() if n in lines}, P, plan["panels"], L, plan["nodes"])
        C.update(S)
        plan = dict(rebased(plan, (base / spec["plan"]).resolve().parent, dst), lines="lines.json", cameras="request.json", nodes={**live_nodes, **{k: np.round(p, 3).tolist() for k, p in P.items()}})
        if isinstance(plan.get("surface", {}), dict):
            plan["surface"] = {**plan.get("surface", {}), "certain": "certain.json"}
        write(dst / "live.json", plan)
    known = measure(4.0) + by_hand(clicks, lines, cams, sizes)
    for r in known:  # a roll in the metal shows in light and shade, not as an edge
        r["say"] = 0.12 if not r.get("hand") and any(fnmatchcase(r["line"], k) for k in spec.get("folds") or ()) else 1.0
    write(dst / "certain.json", certain(known, lines, cams, sizes))
    write(dst / "lines.json", {n: X.round(3).tolist() for n, X in C.items()})
    out_cams = {**world, **{v: as_world(c, sizes[v]) for v, c in cams.items()}}
    write(dst / "request.json", dict(cameras=out_cams, images={v: os.path.relpath((at / images[v]).resolve(), dst.resolve()).replace(os.sep, "/") for v in cams}, paths=[]))
    issues, rows = [], per_line(after)
    for n, r in sorted(rows.items(), key=lambda x: -x[1]["disagree_mm"]):
        if r["photos"] >= 3 and r["disagree_mm"] > 3.5:
            flag(issues, "PHOTOS_DISAGREE", n, "The photos show this line in different places. It was read on two different edges, or it is no edge at all but a reflection. Look at it large in three photos and trace it again.", "REVIEW", **r)
        elif r["photos"] >= 3 and abs(r["bias_mm"]) > 3:
            flag(issues, "LINE_BESIDE_EDGE", n, "This line still lies beside the edge the photos show.", "REVIEW", **r)
    unseen = sorted(n for n in lines if n not in rows and not n.startswith(HELP))
    moved = {n: round(float(np.linalg.norm(l.B @ l.d, axis=1).max()), 1) for n, l in lines.items()}
    key = lambda r: (r["line"], r["photo"], r["side"])
    clear = {key(r) for r in before if r["alone"] > 0.35} & {key(r) for r in after if r["alone"] > 0.35}  # the same places, and only edges that stand alone
    split = lambda rows, some: [r for r in rows if (r["photo"] in held) == some and key(r) in clear]
    lost = {key(r) for r in before if r["alone"] > 0.35 and abs(r["px"]) < 3} - {key(r) for r in after}  # a line that lost its edge altogether is worse off than any number says
    lost_by = {v: sum(k[1] == v for k in lost) for v in cams}
    for v, n in lost_by.items():
        some = sum(r["photo"] == v and r["alone"] > 0.35 for r in before)
        if n > 0.15 * max(some, 8):
            flag(issues, "PHOTO_LOST", v, "Lines that lay on their edges in this photo no longer do. Its camera has slipped. Do not use the result.", "FAIL", lost=n, of=some)
    brief = dict(outline_px=[log[0]["outline_px"], log[-1]["outline_px"]] if rim else None, metal_off_mm=dict(sorted(swell.items(), key=lambda x: -abs(x[1]))[:16]), before=summary(split(before, False)), after=summary(split(after, False)), held_out=dict(before=summary(split(before, True)), after=summary(split(after, True))) if held else None, ran_on=ran, bumps_removed={n: max(b[1] for b in some) for n, some in sorted(bumps.items(), key=lambda x: -max(b[1] for b in x[1]))[:12]}, lost=len(lost), moved_most=dict(sorted(moved.items(), key=lambda x: -x[1])[:8]), look_again=[i["where"] for i in issues][:12], no_photo_shows=unseen[:20], next="look at the lines on the photos, then build")
    out = dict(status=result(issues), scope="Lines and cameras that agree with all photos at once. A line on the wrong edge stays wrong: look at it", brief=brief, rounds=log, lines=rows, before=per_line(before), moved_mm=moved, bumps=bumps, issues=issues)
    write(dst / "report.json", out)
    return out


if __name__ == "__main__":
    import sys

    print(json.dumps(run(*sys.argv[1:3])["brief"]))
