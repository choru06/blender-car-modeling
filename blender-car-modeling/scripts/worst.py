"""The worst places side by side: what a photo shows, what our sheet would show in the same light, and where it waves."""

import cv2 as cv
import numpy as np
from judge import areas, fine, waves
import shell_net as net


def in_that_light(photo, c, size, X, tri, N, paint, ids):
    """Our paint under the sky of this photo: the surroundings are worked out from the photo, the shape is ours"""
    from sheen import eye_of, light, mirrored

    y, x = np.nonzero((ids >= 0) & paint[np.maximum(ids, 0)])
    out = (photo * 0.35).astype(np.uint8)
    if len(y) < 2000:
        return out
    t = ids[y, x]
    P, n = X[tri[t]].mean(1), N[tri[t]].mean(1)
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-9
    d = P - eye_of(c)
    d /= np.linalg.norm(d, axis=1)[:, None]
    A, g = light(mirrored(d, n), n), cv.cvtColor(photo, cv.COLOR_BGR2GRAY)[y, x].astype(float)
    k = np.random.default_rng(1).permutation(len(g))[:20000]
    w = np.ones(len(k))
    for _ in range(6):
        B = A[k] * w[:, None]
        co = np.linalg.solve(B.T @ A[k] + np.eye(A.shape[1]) * 2e-3 * len(k), B.T @ g[k])
        r = g[k] - A[k] @ co
        s = 1.4826 * np.median(np.abs(r)) + 1.5
        w = 1 / (1 + (r / 2.5 / s) ** 2)
    out[y, x] = np.clip(A @ co, 0, 255)[:, None]
    return out


def heat(w):
    """grey is calm, yellow leans half a degree, red two and more"""
    x = np.clip(w / 2.0, 0, 1)[:, None]
    a, b, c = np.array([120.0, 120, 120]), np.array([40.0, 215, 255]), np.array([30.0, 30, 230])
    return np.where(x < 0.25, a + (b - a) * x * 4, b + (c - b) * (x - 0.25) / 0.75)


def flown(X, q, N, colour, turn, tilt, width=860):
    """The whole car from one side without perspective. colour(normals, eye) paints each point"""
    a, b = np.radians(turn), np.radians(tilt)
    eye = np.array([np.sin(a) * np.cos(b), np.cos(a) * np.cos(b), np.sin(b)])  # from the car to the viewer
    right = np.cross([0, 0, 1.0], eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye, right)
    p = np.c_[X @ right, -(X @ up)]
    k = (width - 40) / np.ptp(p[:, 0])
    p = (p - p.min(0)) * k + 20
    out = np.full((int(p[:, 1].max()) + 30, width, 3), 28, np.uint8)
    see = np.flatnonzero((N[q].mean(1) @ eye) > 0.02)
    see = see[np.argsort((X[q[see]] @ eye).mean(1))]
    c = colour(N, eye)[q[see]].mean(1)
    for z, g in zip(np.round(p[q[see]] * 16).astype(np.int32), c.tolist()):
        cv.fillConvexPoly(out, z, g, cv.LINE_8, 4)
    return out


def stripes(N, eye):
    """Light tubes above and beside the car. Calm paint gives calm bands, every dent bends them"""
    d = 2 * (N @ eye)[:, None] * N - eye
    high = np.degrees(np.arcsin(np.clip(d[:, 2] / (np.linalg.norm(d, axis=1) + 1e-9), -1, 1)))
    s = 0.5 + 0.5 * np.clip(3 * np.sin(np.radians(high * 360 / 24)), -1, 1)
    return (45 + 190 * s)[:, None] * np.ones(3)


def whole(X, q, N, w, seen):
    """Three views of the whole car: where it waves, and how light tubes run over it"""
    q = q[seen]
    rows = []
    for turn, tilt in ((0, 6), (-52, 14), (128, 14)):
        rows.append(np.hstack([flown(X, q, N, lambda n, e: heat(w) * (0.55 + 0.45 * np.clip(n @ e, 0, 1))[:, None], turn, tilt), flown(X, q, N, stripes, turn, tilt)]))
    return np.vstack(rows)


def picture(state, m, r, file, count=6, side=430, reach=260.0):
    from tracer import shoot
    from wire import Body

    X, q, face, fold, _ = fine(m, 3)
    N = net.normals(X, q)
    w, _ = waves(X, q, fold)
    tri = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    parent = np.r_[face, face]
    from live import material

    look = state["spec"].get("look", [])
    paint = np.array([material(o, look) == "paint" for o in m["owner"]])[parent]
    body, views = Body(X, tri), (state["paint"] or {}).get("views", [])
    shots, rows, sight = {}, [], {}

    def visible(v, c, size, uv, Q):  # a camera behind the car has the nose in its picture frame too, only not in sight
        if v not in sight:
            sight[v] = body.seen(c, size, 0.5)
        ids = sight[v]
        y, x = min(int(uv[1] / 2), ids.shape[0] - 1), min(int(uv[0] / 2), ids.shape[1] - 1)
        t = ids[y, x]
        return t >= 0 and np.linalg.norm(X[tri[t]].mean(0) - Q) < 60

    for s in r["spots"][:count]:
        P = np.asarray(s["at_mm"], float)
        i = int(np.argmin(np.linalg.norm(X - P, axis=1)))
        best = None
        for v, im, c, size in views:
            for f in (np.array([1, 1, 1]), np.array([1, -1, 1])):
                from sheen import eye_of

                Q, n = X[i] * f, N[i] * f
                d = Q - eye_of(c)
                L = np.linalg.norm(d)
                uv = shoot(c, size, Q[None])[0]
                facing = -(d @ n) / L
                if facing < 0.25 or not (20 < uv[0] < size[0] - 20 and 20 < uv[1] < size[1] - 20):
                    continue
                if not visible(v, c, size, uv, Q):
                    continue
                gain = facing * np.exp(c[6]) * max(size) / L
                if best is None or gain > best[0]:
                    best = (gain, v, im, c, size, uv, np.exp(c[6]) * max(size) / L)
        tiles = []
        if best:
            _, v, im, c, size, uv, scale = best
            if v not in shots:
                ids = body.seen(c, size, 1.0)
                hot = (im * 0.3).astype(np.uint8)
                on = ids >= 0
                hot[on] = heat(w[tri[np.maximum(ids, 0)]].mean(-1)[on])
                shots[v] = (in_that_light(im, c, size, X, tri, N, paint, ids), hot)
            half = max(30.0, reach * scale)
            for k, p in enumerate((im, *shots[v])):
                T = np.array([[side / (2 * half), 0, side / 2 - uv[0] * side / (2 * half)], [0, side / (2 * half), side / 2 - uv[1] * side / (2 * half)]])
                tiles.append(cv.warpAffine(p, T, (side, side), flags=cv.INTER_CUBIC, borderValue=(28, 28, 28)))
                cv.circle(tiles[-1], (side // 2, side // 2), 14, (60, 220, 255), 1, cv.LINE_AA)
            note = f"{s['panel']}  {s['value']} deg  photo {v}"
        else:
            tiles = [np.full((side, side, 3), 28, np.uint8)] * 3
            note = f"{s['panel']}  {s['value']} deg  no photo shows it"
        row = np.hstack(tiles)
        for x, text in ((8, note), (side + 8, "our sheet in that light"), (2 * side + 8, "waves: red 2 deg")):
            cv.rectangle(row, (x - 8, 0), (x - 8 + 11 * len(text) + 16, 32), (28, 28, 28), -1)
            cv.putText(row, text, (x, 23), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv.LINE_AA)
        rows.append(row)
    if rows:
        cv.imwrite(str(file), np.vstack(rows))
    cv.imwrite(str(file.with_name("whole.jpg")), whole(X, q, N, w, np.isin(face, np.flatnonzero([material(o, look) in ("paint", "glass", "lamp", "red") for o in m["owner"]]))))
