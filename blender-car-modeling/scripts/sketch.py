"""The faces between the lines, a minute after the lines were drawn, seen by the cameras of the photos and laid beside them. No net, no gaps, no Blender: only the sheets.

A face is the best judge of the lines around it. Where it is dented, twisted or stands apart from its neighbour a line is wrong, most of all in its depth, or two panels that are one sheet of metal were taken for two.
A body takes seven minutes and more to say the same. While lines are still being moved use desk.py, which answers in a second.

sketch.json: {"plan": "draw1/live.json"}, and if wanted "views": ["P3", "P5"], "width": 1000, "zoom": {"P3": [x0, y0, x1, y1]}, "images": "request.json", "sheets": {"Flank": ["DoorF2", "DoorR2"]}.
Or name live.json itself. sketch.jpg: photo and sheets side by side. bands.jpg: the same sheets under hard stripes, which run on calmly over good metal and break only at a crease."""

from fnmatch import fnmatchcase
from pathlib import Path

import cv2
import numpy as np

from scipy.sparse import coo_matrix, diags
from scipy.spatial import cKDTree

import closeup
import fill
import fit
import sheets
from quality import check, flag, read, result, write
from together import balanced

FINE = 5  # places along the side of a square of the scaffold


def sheets_of(home, told=None):
    """The sheets of a plan, worked out from its lines -> the whole car as one scaffold, its sheets, the state"""
    import live

    home = Path(home)
    spec = read(home)
    surface = spec.get("surface") if isinstance(spec.get("surface"), dict) else {}
    spec["surface"] = {**surface, "light": 0, "whole": True, "sketch": True}
    if told is not None:
        spec["surface"]["sheets"] = told
    state = live.prepare(spec, home.parent)
    made, _ = live.build(state["spec"], state["C"], float(spec.get("sag_mm", 2)), state["cams"], None, None, state["ties"], quick=True)
    return made[0], made[0]["sheets_made"], state


class Between:
    """The points of a scaffold between its lines go along with the lines, calmly"""

    def __init__(self, P, Q, held):
        n = len(P)
        E = np.unique(np.sort(np.stack([Q, np.roll(Q, -1, 1)], 2).reshape(-1, 2), 1), axis=0)
        w = 1 / np.maximum(np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1), 1.0)
        A = coo_matrix((np.r_[w, w], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)).tocsr()
        L = (diags(np.asarray(A.sum(1)).ravel() + 1e-9) - A).tocsr()
        on = np.zeros(n, bool)
        on[list(held)] = True
        self.held, self.free = np.flatnonzero(on), np.flatnonzero(~on)
        self.pull, self.hang = L[self.free][:, self.held], balanced(L[self.free][:, self.free])

    def __call__(self, D):
        """D: how far every held point goes, changed in place for the others"""
        D[self.free] = -self.hang.solve(np.asarray(self.pull @ D[self.held]))
        return D


def twins(P):
    """Point of the scaffold -> its mirror image in the other half"""
    far, i = cKDTree(P).query(P * [1, -1, 1])
    return np.where(far < 0.5, i, np.arange(len(P)))


def settled(P, S, between, twin):
    """The scaffold under the solved lines. From where they were read the two sheets beside a sharp edge are met in two places, and a hole gapes between them"""
    D = np.zeros_like(P)
    v = np.array(list(S.d), int)
    d = np.array([S.d[k] for k in v]).reshape(-1, 3)
    D[twin[v]] = d * [1, -1, 1]
    D[v] = d
    return P + between(D)


def skin(m, S, look, fine=FINE):
    """Every square of the scaffold cut up finely and laid on its own sheet, as triangles for closeup"""
    P, Q = np.asarray(m["points"], float), np.asarray(m["quads"])
    twin = twins(P)
    P = settled(P, S, Between(P, Q, {int(v) for v in S.d} | {int(twin[v]) for v in S.d}), twin)
    u = np.linspace(0, 1, fine)
    a, b = (x.ravel() for x in np.meshgrid(u, u, indexing="ij"))
    q = P[Q]
    X = ((1 - a) * (1 - b))[None, :, None] * q[:, None, 0] + (a * (1 - b))[None, :, None] * q[:, None, 1] + (a * b)[None, :, None] * q[:, None, 2] + ((1 - a) * b)[None, :, None] * q[:, None, 3]
    X, N = S.onto(X.reshape(-1, 3), np.repeat(np.arange(len(Q)), fine * fine))
    flat = np.repeat(sheets.outward(P, Q, S.belongs), fine * fine, 0)
    N = N * np.sign((N * flat).sum(1) + 1e-12)[:, None]
    i, j = (x.ravel() for x in np.meshgrid(np.arange(fine - 1), np.arange(fine - 1), indexing="ij"))
    c = np.stack([i * fine + j, (i + 1) * fine + j, (i + 1) * fine + j + 1, i * fine + j + 1], 1)
    T = np.concatenate([c[:, [0, 1, 2]], c[:, [0, 2, 3]]])
    tri = (T[None] + (np.arange(len(Q)) * fine * fine)[:, None, None]).reshape(-1, 3)
    who = [str(o).split("~")[0].split(".")[0] for o in m["owner"]]
    of = [next((c_ for k, c_ in look if fnmatchcase(o, k)), "paint") for o in who]
    names = sorted(set(of))
    mat = np.repeat([names.index(x) for x in of], len(T))
    good = np.isfinite(X[tri]).all((1, 2))
    return dict(points=np.nan_to_num(X), tri=tri[good], mat=mat[good], normal=N[tri[good]].astype(np.float32), names=names)


def sky(R):
    """An overcast day: no hard horizon that jumps at half a degree, but every turn of the metal still shows"""
    return np.interp(R[..., 2], [-1, -0.45, 0.35, 0.7, 1], [0.12, 0.25, 0.95, 0.75, 0.8])


def shot(s, cam, size, box, width, scale=2):
    """What this camera sees of the skin: which triangle in every pixel, the way out there and the way a look is thrown back, how far away"""
    x0, y0, x1, y1 = box
    k = width / (x1 - x0)
    W, H = width, int(round((y1 - y0) * k))
    R = fit.turn(cam[:3])
    P = s["points"]
    q = (P / 1000 - cam[3:6]) @ R.T
    uv = (fit.shoot(cam, P, size) - [x0, y0]) * k
    near = np.maximum(q[:, 2], 0.05)
    T = s["tri"]
    lo, hi = (f(f(uv[T[:, 0]], uv[T[:, 1]]), uv[T[:, 2]]) for f in (np.minimum, np.maximum))
    mine = np.flatnonzero((lo < [W, H]).all(1) & (hi > 0).all(1) & (np.minimum(np.minimum(q[T[:, 0], 2], q[T[:, 1], 2]), q[T[:, 2], 2]) > 0.3))
    T, normal = T[mine], s["normal"][mine]
    p = P[T]
    to = cam[3:6] * 1000 - p.mean(1)
    facing = np.einsum("ij,ij->i", to, normal.sum(1)) > 0  # which way a triangle runs says nothing here, the sheet does
    mine, T, normal, p, to = mine[facing], T[facing], normal[facing], p[facing], to[facing]
    turned = np.einsum("ij,ij->i", to, np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])) < 0
    T[turned], normal[turned] = T[turned][:, [0, 2, 1]], normal[turned][:, [0, 2, 1]]
    ids, z, n = closeup.cover(np.c_[uv * scale, -near * 1000], T, normal, W * scale, H * scale)
    seen = np.flatnonzero(ids >= 0)
    v, u = seen // (W * scale), seen % (W * scale)
    f = np.exp(cam[6]) * size[0]
    d = np.stack([(u / scale / k + x0 - size[0] * (0.5 + cam[7])) / f, (v / scale / k + y0 - size[1] / 2 - size[0] * cam[8]) / f, np.ones(len(seen))], -1) @ R
    eye = -d / np.linalg.norm(d, axis=1)[:, None]
    n = n[seen].astype(float)
    straight = (n * eye).sum(1)
    hide = np.full(len(ids), np.inf)
    hide[seen] = -z[seen]
    return dict(seen=seen, mat=s["mat"][mine[ids[seen]]], n=n, mirror=2 * straight[:, None] * n - eye, straight=np.abs(straight), hide=hide.reshape(H * scale, W * scale), wide=(W, H), scale=scale, k=k, box=box)


def shaded(a, names, stripes=False):
    """The picture of a shot: as an overcast day shows it, or under hard stripes"""
    if stripes:
        z = 0.5 + 0.5 * np.clip(np.sin(a["mirror"][:, 2] * 24 + a["mirror"][:, 0] * 3) * 6, -1, 1)
        c = np.repeat((35 + 205 * z)[:, None], 3, 1)
    else:
        base = np.array([next((c for t, c in closeup.COLOURS.items() if str(x).lower().startswith(t)), (140, 130, 122)) for x in names], float)[a["mat"]]
        light = np.clip(a["n"] @ np.array([0.15, 0.45, 0.88]), 0, 1)
        fresnel = 0.42 + 0.58 * (1 - a["straight"]) ** 3
        c = base * (0.35 + 0.45 * light)[:, None] + (sky(a["mirror"]) * fresnel * 130)[:, None]
    W, H = a["wide"]
    im = np.full((W * H * a["scale"] ** 2, 3), 60, np.uint8)
    im[a["seen"]] = np.clip(c, 0, 255)
    im = im.reshape(H * a["scale"], W * a["scale"], 3)
    return im if a["scale"] == 1 else cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)


def drawn_on(im, lines, cam, size, box, hide=None, colour=(25, 25, 25), thick=1):
    """Lines in space drawn into a picture of that camera, both halves, where nothing hides them"""
    x0, y0, x1, _ = box
    k = im.shape[1] / (x1 - x0)
    W, H = im.shape[1], im.shape[0]
    R = fit.turn(cam[:3])
    for L in lines:
        for flip in (1, -1):
            X = fill.even(L * [1, flip, 1], 15.0)[0]
            p = (fit.shoot(cam, X, size) - [x0, y0]) * k
            far = ((X / 1000 - cam[3:6]) @ R.T)[:, 2] * 1000
            ok = (p > 0).all(1) & (p < [W, H]).all(1) & (far > 300)
            if hide is not None and ok.any():
                i = np.clip((p * hide.shape[1] / W).astype(int), 0, [hide.shape[1] - 1, hide.shape[0] - 1])
                ok &= far < hide[i[:, 1], i[:, 0]] + 45
            p = np.round(p * 16).astype(np.int32)
            for a in np.flatnonzero(ok[:-1] & ok[1:]):
                cv2.line(im, tuple(int(x) for x in p[a]), tuple(int(x) for x in p[a + 1]), colour, thick, cv2.LINE_AA, 4)
    return im


def picture(s, cam, size, box, width, stripes=False, lines=()):
    """The skin as this camera sees it"""
    a = shot(s, cam, size, box, width)
    return drawn_on(shaded(a, s["names"], stripes), lines, cam, size, box, a["hide"])


def crop(s, cam, size, room=0.05):
    """The part of the photo that the car fills"""
    uv = fit.shoot(cam, s["points"][s["tri"][::7, 0]], size)
    lo, hi = np.percentile(uv, 0.2, axis=0), np.percentile(uv, 99.8, axis=0)
    pad = room * (hi - lo)
    lo, hi = np.maximum(lo - pad, 0), np.minimum(hi + pad, size)
    return [int(lo[0]), int(lo[1]), int(hi[0]), int(hi[1])]


def apart(m, S, C, least=4.0):
    """Lines where the two sheets beside them do not meet. In a car they always do, so one of the lines around has the wrong depth"""
    out = []
    P = np.asarray(m["points"], float)
    beside = {}
    Q = np.asarray(m["quads"])
    for f, q in enumerate(Q.tolist()):
        for i in range(4):
            beside.setdefault(tuple(sorted((q[i], q[(i + 1) % 4]))), []).append(f)
    rows = {}
    for e, names in m["on_line"].items():
        two = beside.get(tuple(sorted(map(int, e))), ())
        if len(two) != 2 or P[list(e), 1].mean() < 0:
            continue
        g = [S.belongs[f] for f in two]
        if g[0] == g[1]:
            continue
        x = P[list(e)].mean(0)
        T, N = S.onto(np.repeat(x[None], 2, 0), np.array(two))
        if not np.isfinite(T).all():
            continue
        gap = float(abs((T[0] - T[1]) @ (N[0] + N[1])) / (np.linalg.norm(N[0] + N[1]) + 1e-9))
        lean = float(np.degrees(np.arccos(np.clip(abs(N[0] @ N[1]), -1, 1))))
        for n in names:
            if not n.startswith(("F_", "C_")):
                rows.setdefault(n, []).append((gap, lean, x))
    for n, r in rows.items():
        gap = np.array([a for a, *_ in r])
        k = int(gap.argmax())
        out.append(dict(line=n, apart_mm=round(float(np.median(gap)), 1), worst_mm=round(float(gap[k]), 1), at_mm=r[k][2].round().astype(int).tolist(), turns_deg=round(float(np.median([b for _, b, _ in r])), 1)))
    return sorted(out, key=lambda r: -r["worst_mm"])


def run(src, dst):
    src, dst = Path(src), Path(dst)
    spec = read(src)
    if "panels" in spec:
        spec, home = {}, src.resolve(strict=True)
    else:
        known = {"plan", "views", "width", "zoom", "images", "sheets"}
        check({"plan"} <= set(spec) <= known, "sketch.json holds plan, and if wanted " + ", ".join(sorted(known - {"plan"})))
        home = (src.parent / spec["plan"]).resolve(strict=True)
    plan = read(home)
    check(isinstance(plan.get("cameras"), str), "The plan names no cameras, so there is no photo to look beside")
    eyes = (home.parent / plan["cameras"]).resolve(strict=True)
    world = read(eyes)["cameras"]
    files = (src.parent / spec["images"]).resolve(strict=True) if spec.get("images") else eyes
    images = read(files).get("images") or {}
    views = spec.get("views") or [v for v in world if v in images]
    check(views and all(v in world and v in images for v in views), "No photo or no camera for one of these views")
    m, S, state = sheets_of(home, spec.get("sheets"))
    s = skin(m, S, state["spec"].get("look") or [])
    C = {n: X for n, X in state["C"].items() if not n.startswith(("F_", "C_"))}
    joints = [X for n, X in C.items() if any(fnmatchcase(n, k) for k in state["spec"].get("gaps") or {})]
    dst.mkdir(parents=True, exist_ok=True)
    width, rows, bands = int(spec.get("width", 900)), [], []
    for v in views:
        im = cv2.imread(str((files.parent / images[v]).resolve(strict=True)))
        check(im is not None, f"{v}: no picture")
        cam, size = fit.from_world(world[v]), (im.shape[1], im.shape[0])
        box = (spec.get("zoom") or {}).get(v) or crop(s, cam, size)
        a = im[box[1] : box[3], box[0] : box[2]]
        look = shot(s, cam, size, box, width)
        b = drawn_on(shaded(look, s["names"]), joints, cam, size, box, look["hide"])
        a = cv2.resize(a, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_AREA if a.shape[1] > width else cv2.INTER_CUBIC)
        for x, t in ((a, f"{v} photo"), (b, "sheets")):
            cv2.putText(x, t, (10, 24), 0, 0.7, (0, 0, 0), 4, cv2.LINE_AA), cv2.putText(x, t, (10, 24), 0, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(np.hstack([a, b]))
        bands.append(shaded(look, s["names"], stripes=True))
    cv2.imwrite(str(dst / "sketch.jpg"), np.vstack(rows))
    cv2.imwrite(str(dst / "bands.jpg"), np.vstack(bands))
    np.savez(dst / "skin.npz", points=s["points"], tri=s["tri"], normal=s["normal"], mat=s["mat"], names=np.array(s["names"]))
    issues, far = [], apart(m, S, C)
    for r in far:
        if r["worst_mm"] > 6:
            flag(issues, "SHEETS_APART", r["line"], f"The sheets on its two sides pass each other by up to {r['worst_mm']} mm. One of the lines around them lies too deep or too high, or is no edge of metal", "REVIEW", **{k: v for k, v in r.items() if k != "line"})
    one = {}
    for p, g in S.root.items():
        one.setdefault(str(g), []).append(str(p))
    rep = dict(status=result(issues), scope="Sheets between the lines, before any net", brief=dict(sheets=len(one), look_at=["sketch.jpg", "bands.jpg"], apart=[r["line"] for r in far if r["worst_mm"] > 6][:8]), sheets=one, lines=far, issues=issues)
    write(dst / "report.json", rep)
    return rep
