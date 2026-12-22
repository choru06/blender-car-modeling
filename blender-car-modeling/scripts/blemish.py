"""Small things that spoil a body although every large check passes. Each finding gets a close-up."""

from collections import defaultdict
import cv2 as cv
import numpy as np

LIMITS = dict(corner_deg=22, jump=3.0, wave_deg=4.0, bump_mm=0.8, crease_deg=16)


def chains(pairs):
    """Order loose edges of one line into runs without branches."""
    near = defaultdict(list)
    for a, b in pairs:
        near[a].append(b)
        near[b].append(a)
    left = {tuple(sorted(p)) for p in pairs}
    out = []
    starts = [v for v in near if len(near[v]) != 2] + list(near)
    for s in starts:
        for n in near[s]:
            if tuple(sorted((s, n))) not in left:
                continue
            run = [s, n]
            left.discard(tuple(sorted((s, n))))
            while len(near[run[-1]]) == 2:
                nxt = next(v for v in near[run[-1]] if v != run[-2])
                e = tuple(sorted((run[-1], nxt)))
                if e not in left:
                    break
                left.discard(e)
                run.append(nxt)
            out.append(run)
    return out


def waves(groups, pts):
    """A drawn line may turn once and turn back. Left, right, left within a few points is a wobble."""
    out = []
    for name, pairs in groups.items():
        for run in chains([tuple(p) for p in pairs]):
            if len(run) < 5:
                continue
            p = pts[run]
            d = np.diff(p, axis=0)
            size = np.linalg.norm(d, axis=1)
            d /= np.maximum(size, 1e-9)[:, None]
            turn = np.cross(d[:-1], d[1:])
            deg = np.degrees(np.arcsin(np.clip(np.linalg.norm(turn, axis=1), 0, 1)))
            for i in range(len(turn) - 2):
                a, b, c = turn[i : i + 3]
                if min(deg[i : i + 3]) > LIMITS["wave_deg"] and a @ b < 0 and b @ c < 0:
                    out.append(dict(kind="wavy line", where=name, value=float(min(deg[i : i + 3])), unit="deg", xyz_mm=p[i + 2]))
                    break
    return out


def bad_quads(pts, quads, owner):
    p = pts[quads]
    out = []
    a = np.stack([p[:, (k + 1) % 4] - p[:, k] for k in range(4)], 1)
    size = np.linalg.norm(a, axis=2)
    u = a / np.maximum(size, 1e-9)[..., None]
    corner = np.degrees(np.arccos(np.clip(-(np.roll(u, 1, 1) * u).sum(2), -1, 1)))
    sharp = np.minimum(corner, 180 - np.minimum(corner, 180)).min(1)
    for f in np.flatnonzero(sharp < LIMITS["corner_deg"]):
        out.append(dict(kind="pinched quad", where=str(owner[f]), value=float(sharp[f]), unit="deg", xyz_mm=p[f].mean(0)))
    side = defaultdict(list)
    for f, q in enumerate(quads):
        for k in range(4):
            side[tuple(sorted((int(q[k]), int(q[(k + 1) % 4]))))].append((f, k))
    for users in side.values():
        if len(users) != 2:
            continue
        # Width across the shared edge. Neighbours that differ a lot show as a ripple after rounding.
        w = [(size[f, (k + 1) % 4] + size[f, (k + 3) % 4]) / 2 for f, k in users]
        r = max(w) / max(min(w), 1e-6)
        if r > LIMITS["jump"] and max(w) > 60:
            f, k = users[int(np.argmin(w))]
            out.append(dict(kind="sudden size change", where=str(owner[f]), value=float(r), unit="times", xyz_mm=p[f].mean(0)))
    return out


def bumps(pts, tri, lines):
    """Short dents and lumps on the rounded skin, away from the lines that are meant to be sharp."""
    n = len(pts)
    e = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    from scipy import sparse
    from scipy.spatial import cKDTree

    J = sparse.csr_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n))
    J = sparse.diags(1 / np.maximum(np.asarray(J.sum(1)).ravel(), 1)) @ J
    f = np.cross(pts[tri[:, 1]] - pts[tri[:, 0]], pts[tri[:, 2]] - pts[tri[:, 0]])
    nrm = np.zeros_like(pts)
    for k in range(3):
        np.add.at(nrm, tri[:, k], f)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-9)[:, None]
    wide = J @ (J @ (J @ pts))
    lift = ((pts - wide) * nrm).sum(1)
    rough = lift - J @ (J @ (J @ (J @ lift)))
    ring = np.bincount(np.r_[e[:, 0], e[:, 1]], minlength=n)
    border = np.zeros(n, bool)
    count = defaultdict(int)
    for t in tri:
        for k in range(3):
            count[tuple(sorted((int(t[k]), int(t[(k + 1) % 3]))))] += 1
    border[[v for k, c in count.items() if c == 1 for v in k]] = True
    clear = np.ones(n, bool)
    if len(lines):
        clear = cKDTree(lines).query(pts)[0] > 45
    if border.any():
        clear &= cKDTree(pts[border]).query(pts)[0] > 60
    clear &= ring > 2
    hits = np.flatnonzero(clear & (np.abs(rough) > LIMITS["bump_mm"]))
    out = []
    for i in hits[np.argsort(-np.abs(rough[hits]))]:
        if all(np.linalg.norm(pts[i] - r["xyz_mm"]) > 120 for r in out):
            out.append(dict(kind="dent" if rough[i] < 0 else "lump", where="skin", value=float(abs(rough[i])), unit="mm", xyz_mm=pts[i]))
    return out


def slits(pts, tri, lines):
    """Skin folded back on itself in a narrow strip. It looks like a tear and hides from distance checks."""
    f = np.cross(pts[tri[:, 1]] - pts[tri[:, 0]], pts[tri[:, 2]] - pts[tri[:, 0]])
    f /= np.maximum(np.linalg.norm(f, axis=1), 1e-9)[:, None]
    side = defaultdict(list)
    for k, t in enumerate(tri):
        for j in range(3):
            side[tuple(sorted((int(t[j]), int(t[(j + 1) % 3]))))].append(k)
    out = []
    for e, users in side.items():
        if len(users) == 2 and f[users[0]] @ f[users[1]] < np.cos(np.radians(75)):
            out.append(dict(kind="folded skin", where="skin", value=float(np.degrees(np.arccos(np.clip(f[users[0]] @ f[users[1]], -1, 1)))),
                            unit="deg", xyz_mm=pts[list(e)].mean(0)))  # fmt: skip
    return out


ORDER = {"folded skin": 0, "dent": 1, "lump": 1, "wavy line": 2, "pinched quad": 3, "sudden size change": 4}


def inspect(plan, body, groups, side):
    with np.load(plan) as f:
        pts, cage, quads, owner = f["target"], f["control"], f["quads"], f["owner"]
    with np.load(body) as f:
        skin, tri = f["points"], f["tri"]
    on = np.array(sorted({v for g in groups.values() for e in g for v in e}), int)
    from scipy.spatial import cKDTree

    line = []
    for g in groups.values():
        for a, b in g:
            line.append(pts[a] + (pts[b] - pts[a]) * np.linspace(0, 1, 5)[:, None])
    line = np.vstack(line) if line else np.empty((0, 3))
    found = slits(skin, tri, line) + bumps(skin, tri, line) + waves(groups, pts) + bad_quads(cage, quads, owner)
    found = [r for r in found if r["xyz_mm"][1] * side > -5]
    found.sort(key=lambda r: (ORDER[r["kind"]], -abs(r["value"]) if r["unit"] != "deg" or r["kind"] == "folded skin" else r["value"]))
    out = []
    for r in found:
        same = next((q for q in out if np.linalg.norm(np.subtract(q["xyz_mm"], r["xyz_mm"])) < 90), None)
        if same is None:
            out.append(dict(r, xyz_mm=np.asarray(r["xyz_mm"]).tolist(), also=[]))
        elif r["kind"] != same["kind"] and r["kind"] not in same["also"]:
            same["also"].append(r["kind"])
    return out


def sheet(found, plan, body, target, limit=12):
    """Look at every one of these before showing the body to anybody."""
    from cage_view import axes

    with np.load(body) as f:
        skin, tri = f["points"], f["tri"]
    with np.load(plan) as f:
        cage, quads = f["control"], f["quads"]
    n = np.cross(skin[tri[:, 1]] - skin[tri[:, 0]], skin[tri[:, 2]] - skin[tri[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
    mid = skin[tri].mean(1)
    tiles = []
    for i, r in enumerate(found[:limit]):
        c = np.array(r["xyz_mm"])
        near = np.linalg.norm(mid - c, axis=1) < 220
        look = n[near].mean(0) if near.any() else np.array([0, 1.0, 0.2])
        look = look / max(np.linalg.norm(look), 1e-9) + [0, 0, 0.15]
        rr, u, z = axes(look if np.linalg.norm(np.cross(look, [0, 0, 1])) > 0.05 else look + [0.2, 0.1, 0])
        s = 0.9
        im = np.full((340, 440, 3), 40, np.uint8)
        q = skin - c
        uv = np.stack([q @ rr * s + 220, -(q @ u) * s + 180], 1)
        pick = np.flatnonzero((np.abs(uv[tri] - [220, 180]).min(1) < [260, 220]).all(1) & (n @ z > -0.2) & (np.abs((mid - c) @ z) < 500))
        beam = (0.5 * rr + 0.5 * u + 0.7 * z) / np.sqrt(0.99)
        for k in pick[np.argsort((mid[pick] - c) @ z)]:
            t = int(np.clip(40 + 190 * max(n[k] @ beam, 0) ** 1.4, 0, 255))
            cv.fillConvexPoly(im, np.round(uv[tri[k]] * 16).astype(np.int32), (t, t, t), cv.LINE_8, 4)
        w = cage - c
        uc = np.stack([w @ rr * s + 220, -(w @ u) * s + 180], 1)
        for f in quads[np.linalg.norm(cage[quads].mean(1) - c, axis=1) < 330]:
            cv.polylines(im, [np.round(uc[f] * 16).astype(np.int32).reshape(-1, 1, 2)], True, (150, 110, 60), 1, cv.LINE_AA, 4)
        cv.circle(im, (220, 180), 26, (60, 60, 255), 2, cv.LINE_AA)
        text = f"{i + 1}. {r['kind']}  {r['where']}  {r['value']:.1f} {r['unit']}"
        cv.rectangle(im, (0, 0), (440, 24), (20, 20, 20), -1)
        cv.putText(im, text[:52], (6, 17), 0, 0.45, (255, 255, 255), 1, cv.LINE_AA)
        tiles.append(im)
    if not tiles:
        return False
    while len(tiles) % 4:
        tiles.append(np.full((340, 440, 3), 40, np.uint8))
    ok, data = cv.imencode(".jpg", np.vstack([np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)]), [cv.IMWRITE_JPEG_QUALITY, 90])
    if ok:
        target.write_bytes(data.tobytes())
    return ok
