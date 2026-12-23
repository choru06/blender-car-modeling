"""Compare how light runs over the real paint and over the model, photo by photo.

Paint is a mirror. In one photo the brightness of the paint depends on where the reflected ray goes: sky, horizon, ground.
From all paint pixels together the surroundings of that photo are worked out. Then the model says how bright each pixel
should be. Where photo and model disagree, the real sheet bends differently than ours."""

from fnmatch import fnmatchcase
import cv2 as cv
import numpy as np
from quality import check, flag, read, result, write
from tracer import pack
from wire import Body

FIELDS = {"cameras", "images", "body", "panels", "photos", "skip", "worst"}


def surroundings(R):
    """Smooth functions of a direction: many steps in height, where sky meets ground, few around the car"""
    z = np.clip(R[..., 2], -1, 1)
    a = np.arctan2(R[..., 1], R[..., 0])
    up = np.polynomial.legendre.legvander(z, 9)
    flat = np.sqrt(1 - z**2)
    out = [up]
    for k, steps in ((1, 7), (2, 5), (3, 4)):
        out += [up[..., :steps] * (flat**k * np.cos(k * a))[..., None], up[..., :steps] * (flat**k * np.sin(k * a))[..., None]]
    return np.concatenate(out, -1)


def smooth_normals(body):
    N = np.zeros_like(body.p)
    a, b, c = (body.p[body.tri[:, k]] for k in range(3))
    n = np.cross(b - a, c - a)
    for k in range(3):
        np.add.at(N, body.tri[:, k], n)
    return N / (np.linalg.norm(N, axis=1)[:, None] + 1e-12)


def eye_of(c):
    return -np.array(cv.Rodrigues(np.asarray(c[:3], float))[0]).T @ np.asarray(c[3:6]) * 1000


def one(photo, body, N, paint, c, size):
    scale = min(1.0, 1300 / max(size))
    ids = body.seen(c, size, scale)
    h, w = ids.shape
    im = cv.resize(photo, (w, h), interpolation=cv.INTER_AREA)
    grey = cv.GaussianBlur(cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.2)
    on = (ids >= 0) & paint[np.maximum(ids, 0)]
    front = ((body.p[body.tri[:, 0]] + 0 - eye_of(c)) * body.n).sum(1) < 0
    on &= front[np.maximum(ids, 0)]  # not the inside of the far wheel arch
    # Edges of a panel hold gaps, borders and small errors of the drawing. They say nothing about the bend.
    on = cv.erode(on.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if on.sum() < 3000:
        return None
    y, x = np.nonzero(on)
    t = ids[y, x]
    R = np.array(cv.Rodrigues(np.asarray(c[:3], float))[0])
    eye, L = -R.T @ np.asarray(c[3:6]) * 1000, max(size)
    d = np.c_[((np.c_[x, y] + 0.5) / scale - 0.5 - [size[0] / 2 + c[7] * L, size[1] / 2 + c[8] * L]) / np.exp(c[6]) / L, np.ones(len(x))] @ R
    d /= np.linalg.norm(d, axis=1)[:, None]
    a, n = body.p[body.tri[t, 0]], body.n[t]
    X = eye + d * ((n * (a - eye)).sum(1) / (n * d).sum(1))[:, None]
    p0, p1, p2 = (body.p[body.tri[t, k]] for k in range(3))
    area = lambda u, v: (np.cross(u, v) * n).sum(1)
    whole = area(p1 - p0, p2 - p0) + 1e-9
    b1, b2 = np.clip(area(X - p0, p2 - p0) / whole, 0, 1), np.clip(area(p1 - p0, X - p0) / whole, 0, 1)
    m = (1 - b1 - b2)[:, None] * N[body.tri[t, 0]] + b1[:, None] * N[body.tri[t, 1]] + b2[:, None] * N[body.tri[t, 2]]
    m /= np.linalg.norm(m, axis=1)[:, None] + 1e-9
    away = d - 2 * (d * m).sum(1)[:, None] * m
    A, g = surroundings(away), grey[y, x].astype(float)
    pick = np.random.default_rng(1).permutation(len(g))[:60000]
    k = np.ones(len(pick))
    for _ in range(12):
        B = A[pick] * k[:, None]
        co = np.linalg.solve(B.T @ A[pick] + np.eye(A.shape[1]) * 1e-3 * len(pick), B.T @ g[pick])
        off = np.abs(A[pick] @ co - g[pick])
        k = 1 / np.maximum(off / (1.5 * np.median(off) + 1), 1)
    want = np.zeros((h, w), np.float32)
    want[y, x] = np.clip(A @ co, 0, 255)
    return dict(im=im, grey=grey, want=want, on=on, ids=ids)


def band(g, on, low, high):
    """Only waves between two sizes, computed inside the mask"""
    k = on.astype(np.float32)
    soft = lambda s: cv.GaussianBlur(g * k, (0, 0), s) / np.maximum(cv.GaussianBlur(k, (0, 0), s), 1e-3)
    return (soft(low) - soft(high)) * k


def heat(v):
    v = np.clip(v / 40, -1, 1)
    out = np.full((*v.shape, 3), 235.0)
    out[..., 0] -= 190 * np.maximum(v, 0)
    out[..., 1] -= 190 * np.abs(v)
    out[..., 2] -= 190 * np.maximum(-v, 0)
    return out


def run(src, dst):
    spec = read(src)
    check(not set(spec) - FIELDS and all(spec.get(k) for k in ("images", "cameras", "body")), "gloss needs images, cameras and body")
    near = lambda p: (src.parent / p).resolve(strict=True)
    cams = read(near(spec["cameras"]))["cameras"]
    with np.load(near(spec["body"])) as z:
        body, mat, names = Body(z["points"], z["tri"]), z["mat"], [str(n) for n in z["names"]]
    paint = np.isin(mat, [i for i, n in enumerate(names) if n == "paint"])
    check(paint.any(), "The body has no paint. Give look a paint material")
    N = smooth_normals(body)
    owner = read(near(spec["panels"])) if spec.get("panels") else None
    if owner:
        check(len(body.tri) % len(owner) == 0, "panels and body are from different runs")
        owner = np.repeat([o.split("~")[0].split(".")[0] for o in owner], len(body.tri) // len(owner))
    panels, rows, issues, sheets = {}, [], [], []
    for v in spec.get("photos", list(spec["images"])):
        check(v in cams, f"{v} has no camera")
        photo = cv.imdecode(np.fromfile(near(spec["images"][v]), np.uint8), cv.IMREAD_COLOR)
        got = one(photo, body, N, paint, pack(cams[v]), (cams[v]["width"], cams[v]["height"]))
        if got is None:
            continue
        real, model, on = got["grey"], got["want"], got["on"]
        fit = float(np.corrcoef(real[on], model[on])[0, 1])
        size = max(real.shape) / 1000
        a, b = band(real, on, 2 * size, 14 * size), band(model, on, 2 * size, 14 * size)
        diff = (cv.GaussianBlur(model, (0, 0), 1.5) - real) * on
        marks = []
        if owner is not None:
            who = owner[np.maximum(got["ids"], 0)]
            for n in np.unique(who[on]):
                k = on & (who == n)
                if k.sum() < 500 or any(fnmatchcase(n, p) for p in spec.get("skip", [])):
                    continue
                sa, sb = float(np.sqrt((a[k] ** 2).mean())), float(np.sqrt((b[k] ** 2).mean()))
                same = float((a[k] * b[k]).mean() / (sa * sb + 1e-6))
                wrong = float(np.sqrt(((a[k] - b[k]) ** 2).mean()))
                panels.setdefault(n, []).append(dict(photo=v, wrong=wrong, same=same, wavier=sb / (sa + 1.0), weight=float(k.sum())))
                y, x = np.nonzero(k)
                marks.append((wrong, n, int(np.median(x)), int(np.median(y))))
        rows.append(dict(photo=v, paint_pixels=int(on.sum()), light_explained=round(fit, 2)))
        if fit < 0.45:
            flag(issues, "LIGHT_UNCLEAR", v, "The surroundings of this photo do not explain its paint. Many near reflections. Trust it less.", "REVIEW", light_explained=round(fit, 2))
        y, x = np.nonzero(on)
        box = slice(max(0, y.min() - 25), y.max() + 25), slice(max(0, x.min() - 25), x.max() + 25)
        dim = (got["im"] * 0.35).astype(np.float32)
        left = got["im"].astype(np.float32)
        mid, right = dim.copy(), dim.copy()
        mid[on] = model[on][:, None]
        right[on] = heat(diff)[on]
        left, mid, right = (p.clip(0, 255).astype(np.uint8) for p in (left, mid, right))
        for wrong, n, px, py in sorted(marks, reverse=True)[:6]:
            for pic in (left, right):
                cv.putText(pic, n, (px - 18, py), 0, 0.5, (0, 0, 0), 3, cv.LINE_AA)
                cv.putText(pic, n, (px - 18, py), 0, 0.5, (90, 255, 255), 1, cv.LINE_AA)
        three = np.vstack([p[box] for p in (left, mid, right)])
        cv.imencode(".jpg", three, [1, 90])[1].tofile(str(dst / f"gloss-{v}.jpg"))
        sheets.append((fit, f"gloss-{v}.jpg"))
    table = []
    for n, r in panels.items():
        w = np.array([x["weight"] for x in r])
        mean = lambda k: float((w * [x[k] for x in r]).sum() / w.sum())
        table.append(dict(panel=n, photos=len(r), difference=round(mean("wrong"), 1), runs_alike=round(mean("same"), 2), model_wavier=round(mean("wavier"), 2), worst_in=max(r, key=lambda x: x["wrong"])["photo"]))
    table.sort(key=lambda r: -r["difference"])
    for r in table[: int(spec.get("worst", 8))]:
        if r["photos"] >= 2 and r["difference"] > 4:
            how = "The model has waves the real paint does not show." if r["model_wavier"] > 1.4 else "The real paint shows a bend the model lacks." if r["model_wavier"] < 0.6 else "Light runs differently here."
            flag(issues, "BENDS_DIFFERENTLY", r["panel"], how + " Look at " + r["worst_in"] + " and correct the lines around it.", "REVIEW", **{k: r[k] for k in ("difference", "runs_alike", "model_wavier", "photos")})
    write(dst / "panels.json", table)
    good = [r for r in rows if r["light_explained"] >= 0.45]
    data = dict(status=result(issues), scope="Brightness of the paint in the photos against the same light on the model. Near objects, dirt and sun flecks also differ.", issues=issues, photos=rows, panels=table, ready_for_panel_trial=False,
                brief=dict(photos=len(rows), photos_with_clear_light=len(good), mean_difference=round(float(np.average([r["difference"] for r in table], weights=[r["photos"] for r in table])), 2) if table else None,
                           worst=[r["panel"] for r in table[:5]], look_at=[s for _, s in sorted(sheets, reverse=True)[:3]], next="Correct the lines around the worst panels and compare again. The number has to fall"))  # fmt: skip
    write(dst / "report.json", data)
    return data
