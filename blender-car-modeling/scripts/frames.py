"""A frame has one width. Window frames, lamp bezels, grille surrounds: name the lines around the opening and one width, and the inner line,
its corners, the strips of the frame and the panel inside come by themselves. Nobody traces the inner line, so it cannot run crooked.

"frames": {"GlassF": {"around": ["DoorTop: dt > rsb", "DoorMU: rsb > bb", "Belt: bb > dt"], "mm": 44, "open": ["Belt"], "corner_mm": 25}}
open: lines the pane runs right up to. mm may also be {"DoorTop": 44, "*": 40}. New: panel GlassF, strips GlassFRim1.., lines GlassF_0.., nodes GlassF.0.."""

from fnmatch import fnmatchcase

import numpy as np
from scipy.spatial import cKDTree

import edit
from form import Flat, Form
from quality import check


def between(X, a, b):
    """The piece of a line from one place to the other"""
    X = np.asarray(X, float)
    s = edit.measure(X)
    at = [float(np.interp(edit.near(X, np.asarray(p, float))[2], np.arange(len(X)), s)) for p in (a, b)]
    n = max(12, int(abs(at[1] - at[0]) / 6))
    return np.stack([np.interp(np.linspace(*at, n), s, c) for c in X.T], 1)


class Skin:
    """The calm sheet through an opening, to measure widths on it"""

    def __init__(self, loop):
        from sheets import bending

        way = np.zeros(3)
        m = loop.mean(0)
        for p, q in zip(loop, np.roll(loop, -1, 0)):
            way += np.cross(p - m, q - m)
        self.chart = Flat(P=loop, way=way)
        uv, h = self.chart(loop)
        self.f = Form(self.chart, uv, [], (700.0, 350.0))
        R = self.f.rows(uv)
        self.f.c = np.linalg.solve(R.T @ R / 0.5**2 + bending(self.f), R.T @ h / 0.5**2)
        self.turn = 1 if way @ self.chart.R[2] > 0 else -1  # the loop runs against the clock seen from outside

    def up(self, uv):
        R = self.chart.R
        return self.chart.at + uv @ R[:2] + self.f.height(uv)[:, None] * R[2]

    def inward(self, uv, mm):
        """A line beside a line, so many mm further in, measured on the metal"""
        t = np.gradient(uv, axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None] + 1e-12
        n = self.turn * np.stack([-t[:, 1], t[:, 0]], 1)
        rise = (self.f.height(uv + n) - self.f.height(uv - n)) / 2
        q = uv + n * (mm / np.sqrt(1 + rise**2))[:, None]
        keep = cKDTree(uv).query(q)[0] > 0.985 * (mm / np.sqrt(1 + rise**2)) - 0.3  # inside a tight bend the line would loop
        return q[keep]


def longer(uv, by):
    a, b = uv[0] - uv[min(3, len(uv) - 1)], uv[-1] - uv[max(-4, -len(uv))]
    return np.vstack([uv[0] + a / (np.linalg.norm(a) + 1e-9) * by, uv, uv[-1] + b / (np.linalg.norm(b) + 1e-9) * by])


def crossing(A, B, near):
    """Where two flat lines cross, the place closest to a corner -> place, share of the way along each"""
    best = None
    a, b = A[:-1], B[:-1]
    da, db = np.diff(A, axis=0), np.diff(B, axis=0)
    den = da[:, None, 0] * db[None, :, 1] - da[:, None, 1] * db[None, :, 0]
    w = b[None] - a[:, None]
    with np.errstate(all="ignore"):
        t = (w[..., 0] * db[None, :, 1] - w[..., 1] * db[None, :, 0]) / den
        u = (w[..., 0] * da[:, None, 1] - w[..., 1] * da[:, None, 0]) / den
    for i, j in zip(*np.nonzero((t >= 0) & (t <= 1) & (u >= 0) & (u <= 1))):
        p = a[i] + da[i] * t[i, j]
        d = np.linalg.norm(p - near)
        if best is None or d < best[0]:
            best = d, p, i + t[i, j], j + u[i, j]
    return best


def cut(uv, i, j):
    k = np.arange(len(uv))
    n = max(8, int(np.abs(np.diff(np.interp([i, j], k, np.r_[0, np.cumsum(np.linalg.norm(np.diff(uv, axis=0), axis=1))])))[0] / 6))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(uv, axis=0), axis=1))]
    return np.stack([np.interp(np.linspace(*np.interp([i, j], k, s), n), s, c) for c in uv.T], 1)


def four(pane, nodes, C, name):
    """A panel has four sides. A pane with three corners gets its fourth where a side bends most, one with five has its two shortest neighbours joined"""
    size = lambda x: sum(np.linalg.norm(np.diff(between(C[n], nodes[a], nodes[b]), axis=0), axis=1).sum() for n, a, b in [parts(y) for y in (x if isinstance(x, list) else [x])])
    while len(pane) < 4:
        best = None
        for i, x in enumerate(pane):
            n, a, b = parts(x)
            L = between(C[n], nodes[a], nodes[b])
            s = edit.measure(L)
            w = max(2, int(60 / (s[1] - s[0] + 1e-9)))
            if len(L) < 2 * w + 3:
                continue
            u, v = L[w:-w] - L[: -2 * w], L[2 * w :] - L[w:-w]
            t = np.degrees(np.arccos(np.clip((u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-9), -1, 1)))
            far = np.minimum(s[w:-w], s[-1] - s[w:-w])
            t = np.where(far > 0.12 * s[-1], t, 0) + 1e-3 * s[-1] / 100
            k = int(t.argmax())
            if best is None or t[k] > best[0]:
                best = t[k], i, L[k + w]
        check(best is not None, f"frames {name}: the opening is too small")
        _, i, p = best
        n, a, b = parts(pane[i])
        q = f"{name}.{len(pane)}m"
        nodes[q] = p.tolist()
        pane = pane[:i] + [f"{n}: {a} > {q}", f"{n}: {q} > {b}"] + pane[i + 1 :]
    while len(pane) > 4:
        L = [size(x) for x in pane]
        i = min(range(len(pane) - 1), key=lambda i: L[i] + L[i + 1])
        as_list = lambda x: x if isinstance(x, list) else [x]
        pane = pane[:i] + [as_list(pane[i]) + as_list(pane[i + 1])] + pane[i + 2 :]
    return pane


def parts(x):
    n, _, ab = x.partition(":")
    a, _, b = (t.strip() for t in ab.partition(">"))
    return n, a, b


def framed(spec, C, where):
    """Adds the lines, nodes, panels and strips of every frame. where: name of a node -> its place"""
    for name, r in (spec.get("frames") or {}).items():
        check(isinstance(r, dict) and r.get("around") and r.get("mm") is not None and not set(r) - {"around", "mm", "open", "corner_mm"}, f"frames {name}: around, mm, open, corner_mm")
        sides = []
        for x in r["around"]:
            n, _, ab = str(x).partition(":")
            a, _, b = (t.strip() for t in ab.partition(">"))
            check(n in C and a and b, f"frames {name}: write 'Line: a > b', {x} is not")
            sides.append((n, a, b))
        check(all(p[2] == q[1] for p, q in zip(sides, sides[1:] + sides[:1])), f"frames {name}: the lines have to follow each other around the opening")
        mm = r["mm"] if isinstance(r["mm"], dict) else {"*": r["mm"]}
        wide = [0.0 if any(fnmatchcase(n, k) for k in r.get("open", ())) else float(next((v for k, v in mm.items() if fnmatchcase(n, k)), 0)) for n, _, _ in sides]
        check(any(wide), f"frames {name}: no side has a width")
        X = [between(C[n], where(a), where(b)) for n, a, b in sides]
        skin = Skin(np.vstack([x[:-1] for x in X]))
        flat = [skin.chart(x)[0] for x in X]
        inner = [longer(skin.inward(u, w), 3 * w + 20) if w else longer(u, 5) for u, w in zip(flat, wide)]
        m = len(sides)
        got = []
        for i in range(m):  # the corner before side i
            c = crossing(inner[i - 1], inner[i], flat[i][0])
            check(c is not None, f"frames {name}: no corner between {sides[i - 1][0]} and {sides[i][0]} at that width")
            got.append(c)
        lines = [cut(inner[i], got[i][3], got[(i + 1) % m][2]) for i in range(m)]
        round_ = float(r.get("corner_mm", 0))
        corner = [q[0] for q in lines]
        if round_:
            for i in range(m):
                a, b = lines[i - 1], lines[i]
                if not wide[i - 1] and not wide[i]:
                    continue
                if not wide[i - 1] or not wide[i]:  # it stands on a line that stays
                    continue
                sa, sb = (np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))] for q in (a, b))
                k = min(round_, sa[-1] * 0.35, sb[-1] * 0.35)
                p, q = (np.array([np.interp(x, s, c) for c in L.T]) for L, s, x in ((a, sa, sa[-1] - k), (b, sb, k)))
                t = np.linspace(0, 1, 17)[:, None]
                arc = p * (1 - t) ** 2 + 2 * b[0] * t * (1 - t) + q * t**2
                lines[i - 1], lines[i] = np.vstack([a[sa < sa[-1] - k], arc[:9]]), np.vstack([arc[8:], b[sb > k]])
                corner[i] = arc[8]
        node = [f"{name}.{i}" for i in range(m)]
        for i in range(m):
            p = skin.up(corner[i][None])[0]
            stay = next((k for k in (i - 1, i) if not wide[k]), None)
            if stay is not None:
                p = edit.near(C[sides[stay][0]], p)[0]
            spec["nodes"][node[i]] = p.tolist()
        pane, strips = [], []
        for i, (n, a, b) in enumerate(sides):
            j = (i + 1) % m
            if not wide[i]:
                pane.append(f"{n}: {node[i]} > {node[j]}")
                continue
            L = skin.up(lines[i])
            t = edit.measure(L)
            t = (t / t[-1])[:, None]
            L = L + (1 - t) * (np.array(spec["nodes"][node[i]]) - L[0]) + t * (np.array(spec["nodes"][node[j]]) - L[-1])
            C[f"{name}_{i}"] = L
            pane.append(f"{name}_{i}: {node[i]} > {node[j]}")
            before, after = sides[i - 1], sides[j]
            left = f"{node[i]} > {a}" if wide[i - 1] else f"{before[0]}: {node[i]} > {a}"
            right = f"{b} > {node[j]}" if wide[j] else f"{after[0]}: {b} > {node[j]}"
            spec["panels"][f"{name}Rim{i + 1}"] = [f"{n}: {a} > {b}", right, f"{name}_{i}: {node[j]} > {node[i]}", left]
            strips.append(f"{name}Rim{i + 1}")
            spec.setdefault("bands", {})[f"{name}_{i}"] = {"beside": n, "mm": wide[i], "fade_mm": max(1.6 * round_, 1.0)}
        spec["panels"][name] = four(pane, spec["nodes"], C, name)
        spec["strips"] = [*spec.get("strips", ()), *strips]
