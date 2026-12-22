"""Round every place where two openings, or an opening and the edge of the sheet, meet."""

import numpy as np
from mathutils import Vector
from quality import check


def dense(path, step=0.25):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    at = np.arange(0, s[-1] + step / 2, step)
    return np.stack([np.interp(at, s, x) for x in np.asarray(path, float).T], 1)


def branches(path, spot, closed, length):
    """The one or two arms of a line that leave a point, each starting at the point."""
    p = dense(path)
    k = int(np.linalg.norm(p - spot, axis=1).argmin())
    n = int(length / 0.25)
    if closed:
        ring = p[:-1] if np.linalg.norm(p[0] - p[-1]) < 0.3 else p
        idx = np.arange(1, min(n, len(ring) // 3))
        arms = [ring[(k + idx) % len(ring)], ring[(k - idx) % len(ring)]]
    else:
        arms = [p[k + 1 : k + n], p[max(0, k - n) : k][::-1]]
    return [np.vstack([spot, a]) for a in arms if len(a) >= 8]


def basis(normal, along):
    n = normal / np.linalg.norm(normal)
    x = along - n * (along @ n)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(n, x)])


def tangent(q):
    t = np.gradient(q, axis=0)
    return t / np.maximum(np.linalg.norm(t, axis=1), 1e-12)[:, None]


def fillet(a, b, spot, frame, radius):
    """Circle of one radius that touches both arms. Returns arm indices, centre and tangent angle."""
    p, q = (a - spot) @ frame.T, (b - spot) @ frame.T
    s, t = tangent(p), tangent(q)
    side = np.sign(s[4][0] * t[4][1] - s[4][1] * t[4][0]) or 1.0
    u = p + side * radius * np.stack([-s[:, 1], s[:, 0]], 1)
    v = q - side * radius * np.stack([-t[:, 1], t[:, 0]], 1)
    d = np.linalg.norm(u[:, None] - v[None], axis=2)
    i, j = np.unravel_index(int(d.argmin()), d.shape)
    if d[i, j] > 0.3 or i >= len(p) - 2 or j >= len(q) - 2:
        return None
    return int(i), int(j), (u[i] + v[j]) / 2


def inner_angle(a, b, frame):
    s, t = (a[min(12, len(a) - 1)] - a[0]) @ frame.T, (b[min(12, len(b) - 1)] - b[0]) @ frame.T
    return float(np.degrees(np.arccos(np.clip(s @ t / np.linalg.norm(s) / np.linalg.norm(t), -1, 1))))


def arc(a, b, spot, normal, radius, tree, extra=1.5, free=(False, False), shift=(0.0, 0.0)):
    """Path down one arm, around the corner and out along the other, on the skin.

    An arm marked free runs outside an open edge. The tool curves away from that edge, or its square
    end would scratch the rim. The bend stays wider than the tool, which would fold otherwise.
    """
    frame = basis(normal, a[min(12, len(a) - 1)] - spot)
    if any(shift):
        # Openings of different width: follow the wall of the wide one, not its middle. At an open edge
        # the line lies a little farther out, so the round leaves the rim at a clear angle.
        s, t = tangent((a - spot) @ frame.T), tangent((b - spot) @ frame.T)
        side = np.sign(s[4][0] * t[4][1] - s[4][1] * t[4][0]) or 1.0
        a = a + side * shift[0] * np.stack([-s[:, 1], s[:, 0]], 1) @ frame
        b = b - side * shift[1] * np.stack([-t[:, 1], t[:, 0]], 1) @ frame
    hit = fillet(a, b, spot, frame, radius)
    if hit is None:
        return None
    i, j, c = hit
    p, q = (a[i] - spot) @ frame.T - c, (b[j] - spot) @ frame.T - c
    start = np.arctan2(p[1], p[0])
    sweep = np.arctan2(q[1], q[0]) - start
    sweep = (sweep + np.pi) % (2 * np.pi) - np.pi
    th = start + np.linspace(0, sweep, max(5, int(abs(sweep) * radius / 0.5)))
    base = np.linspace(a[i], b[j], len(th))  # height over the plane, before it lands on the skin
    n = np.cross(frame[0], frame[1])
    flat = c + radius * np.stack([np.cos(th), np.sin(th)], 1)
    ring = spot + flat @ frame + ((base - spot) @ n)[:, None] * n
    ring = np.array([tuple(tree.find_nearest(Vector(x))[0]) if on(tree, x, n) else tuple(x) for x in ring])
    k = int(extra / 0.25)


    def run_out(q, m, loose):
        out = q[m + 1 : m + 1 + (int(4.5 / 0.25) if loose else k)].copy()
        if loose and len(out):
            away = (q[m] - spot) @ frame.T - c
            away = away / np.linalg.norm(away) @ frame
            out += away * (np.linspace(0, 1, len(out)) ** 2)[:, None] * 1.4
        return out

    path = np.vstack([run_out(a, i, free[0])[::-1], ring, run_out(b, j, free[1])])
    centre = spot + c @ frame + ((ring[len(ring) // 2] - spot) @ n) * n
    return dict(path=path, middle=ring[1:-1], centre=centre, reach=float(max(i, j) * 0.25), arms=(i * 0.25, j * 0.25))


def outward_reach(tree, points):
    """Distance along a straight walk to its last point above the sheet."""
    gone = np.linalg.norm(points - points[0], axis=1)
    here = []
    for q, g in zip(points, gone):
        foot, n, _, _ = tree.find_nearest(Vector(q))
        side = np.array(foot) - q
        side -= np.array(n) * (side @ np.array(n))
        if np.linalg.norm(side) < 0.05:
            here.append(g)
    return float(max(here, default=0.0))


def on(tree, x, n):
    return tree.ray_cast(Vector(x + n * 10), Vector(-n), 20)[0] is not None


def offcut(radius, angle, thickness):
    """Skin area, both faces and edges, of the tip that falls off when a corner is rounded."""
    half = np.radians(angle) / 2
    flat = radius**2 * (1 / np.tan(half) - (np.pi / 2 - half))
    return float(2 * flat + thickness * radius * (2 / np.tan(half) + np.pi - 2 * half))


def blunt(path, closed, radius, normal_at, tree, least_deg=18):
    """Replace every sharp turn inside one drawn opening by a round one. Returns path, turns, misses."""
    p = dense(path, 0.5)
    if closed and np.linalg.norm(p[0] - p[-1]) < 0.6:
        p = p[:-1]
    n, w = len(p), 3
    k = np.arange(n)
    if closed:
        before, after = p - np.roll(p, w, 0), np.roll(p, -w, 0) - p
    else:
        before, after = p - p[np.maximum(k - w, 0)], p[np.minimum(k + w, n - 1)] - p
    size = np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1)
    turn = np.degrees(np.arccos(np.clip((before * after).sum(1) / np.maximum(size, 1e-9), -1, 1)))
    if not closed:
        turn[: w + 1] = turn[-w - 1 :] = 0
    found = []
    while turn.max() > least_deg:
        c = int(turn.argmax())
        found.append((c, float(turn[c])))
        near = np.abs(k - c)
        turn[(np.minimum(near, n - near) if closed else near) < 12] = 0
    if not found:
        return path, [], []
    if closed:
        # Start in the middle of the longest straight stretch, so no corner sits on the seam.
        marks = np.sort([c for c, _ in found])
        room = np.diff(np.r_[marks, marks[0] + n])
        shift = int(marks[room.argmax()] + room.max() // 2) % n
        p = np.roll(p, -shift, 0)
        found = [((c - shift) % n, t) for c, t in found]
    keep, inserts, missed = np.ones(n, bool), {}, []
    for c, t in sorted(found):
        whole = np.vstack([p, p[:1]]) if closed else p
        arms = branches(whole, p[c], closed, radius * 6 + 20)
        r = arc(arms[1], arms[0], p[c], normal_at(p[c]), radius, tree, 0) if len(arms) == 2 else None
        if r is None:
            missed.append(p[c])
            continue
        a, b = r["arms"]
        keep[max(0, c - int(np.ceil(a * 2))) : c + int(np.ceil(b * 2)) + 1] = False
        inserts[c] = r["path"]
    out = []
    for x in range(n):
        if x in inserts:
            out.extend(inserts[x])
        elif keep[x]:
            out.append(p[x])
    if closed:
        out.append(out[0])
    return np.array(out), [t for _, t in found], missed


def follow(path, step=12.0, bend=0.35):
    """Stations for a fit: wide on calm stretches, close where the line turns."""
    p = dense(path, 0.5)
    t = tangent(p)
    k = np.arange(len(p))
    a, b = t[np.maximum(k - 3, 0)], t[np.minimum(k + 3, len(p) - 1)]
    turn = np.arccos(np.clip((a * b).sum(1), -1, 1)) / 3.0
    turn = np.convolve(np.pad(turn, 6, "edge"), np.ones(13) / 13, "valid")
    s = np.r_[0, np.cumsum(np.maximum(1 / step, turn / bend) * 0.5)][: len(p)]
    m = max(12, int(np.ceil(s[-1])))
    return np.stack([np.interp(np.linspace(0, s[-1], m + 1), s, x) for x in p.T], 1)


def through(points, closed):
    """Control points of the cubic that passes every station. A budgeted fit would cut round corners."""
    n = len(points)
    A = 4 * np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)
    if closed:
        A[0, -1] = A[-1, 0] = 1
    else:
        A[0], A[-1] = 6 * np.eye(n)[0], 6 * np.eye(n)[-1]
    return np.linalg.solve(A / 6, points)


def pairs(arms, normal):
    """Neighbouring arms around a joint, each pair enclosing the corner of one panel."""
    frame = basis(normal, arms[0][min(12, len(arms[0]) - 1)] - arms[0][0])
    d = [(a[min(12, len(a) - 1)] - a[0]) @ frame.T for a in arms]
    order = np.argsort([np.arctan2(v[1], v[0]) for v in d])
    out = []
    for x, y in zip(order, np.roll(order, -1)):
        angle = inner_angle(arms[x], arms[y], frame)
        if angle < 172:
            out.append((arms[x], arms[y], angle, (int(x), int(y))))
    return out


def crossing(line, other, near, normal):
    """Where two lines cross when seen along the normal. The point is taken from the first line."""
    n = normal / np.linalg.norm(normal)
    p, q = dense(line), dense(other)
    p = p[np.linalg.norm(p - near, axis=1) < 60]
    q = q[np.linalg.norm(q - near, axis=1) < 60]
    u, v = p - np.outer((p - near) @ n, n), q - np.outer((q - near) @ n, n)
    d = np.linalg.norm(u[:, None] - v[None], axis=2)
    return p[np.unravel_index(int(d.argmin()), d.shape)[0]]


def outside(ring, spot, way, normal, half):
    """The line a gap would follow along the outside of an open edge."""
    arms = branches(ring, spot, True, 80)
    line = np.vstack([arms[1][::-1], arms[0][1:]])
    n = normal / np.linalg.norm(normal)
    side = np.cross(n, tangent(line))
    side /= np.linalg.norm(side, axis=1)[:, None]
    if side[len(side) // 2] @ way < 0:
        side = -side
    return line + side * half


def curve(name, paths, mm, mat, collection):
    import bpy

    data = bpy.data.curves.new(name, "CURVE")
    data.dimensions = "3D"
    for path in paths:
        sp = data.splines.new("POLY")
        sp.points.add(len(path) - 1)
        for point, x in zip(sp.points, path / mm):
            point.co = (*x, 1.0)
    data.materials.append(mat)
    ob = bpy.data.objects.new(name, data)
    collection.objects.link(ob)
    return ob


def splines(ob, mm):
    check(ob.type == "CURVE" and all(s.type == "POLY" for s in ob.data.splines), "Corner guide was replaced")
    world = np.array(ob.matrix_world)
    out = []
    for s in ob.data.splines:
        p = np.array([q.co[:3] for q in s.points])
        out.append((p @ world[:3, :3].T + world[:3, 3]) * mm)
    return out
