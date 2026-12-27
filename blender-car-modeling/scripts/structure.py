"""structure: does this body hang together like a real car? Reads a finished body whose plan names an anatomy.

structure.json: {"body": "live7", "inner": true, "open": 0.8, "sections": [["DoorF2", "Fender2"]]}
- cuts through every kind of joint, as a drawing office shows them, with gap and step measured
- finds the hinge of every door, of hood and tailgate, turns them open and looks for what they hit
- lays the inner side of what opens and the frame it closes on
- writes the groups for asset"""

import json
from collections import defaultdict

import anatomy
import closeup
import cv2 as cv
import inner
import numpy as np
import swing
from iron import unit
from quality import check, flag, read, result, write
from scipy.spatial import cKDTree

TITLE = {"front_door": "Door front", "rear_door": "Door rear", "hood": "Bonnet", "gate": "Tailgate"}


def meeting(body, own, a, b):
    """A place in the middle of the joint of two sets of panels -> point on it, way along it, way out"""
    P, Q, sheet = body["points"], body["quads"], body["kind"] == 0
    y = P[Q].mean(1)[:, 1]
    of = lambda s: np.unique(Q[sheet & np.isin(own, list(s)) & (y > 5)])
    A, B = of(a), of(b)
    if not len(A) or not len(B):
        return None
    d, i = cKDTree(P[B]).query(P[A])
    k = np.flatnonzero(d < max(12.0, 1.6 * np.percentile(d, 0.5)))
    if len(k) < 6:
        return None
    M = (P[A[k]] + P[B[i[k]]]) / 2
    n = unit(body["normal"][A[k]] + body["normal"][B[i[k]]])
    c = int(np.linalg.norm(M - np.median(M, 0), axis=1).argmin())
    near = np.linalg.norm(M - M[c], axis=1) < 45
    if near.sum() < 4:
        return None
    t = np.linalg.svd(M[near] - M[near].mean(0))[2][0]
    out = unit(n[near].mean(0))
    return M[c], unit(t - (t @ out) * out), out


def cut(body, own, at, t, out, half):
    """What a plane square to a joint meets -> pieces (panel, kind, two points in mm: across, up)"""
    P, Q = body["points"], body["quads"]
    k = np.flatnonzero(np.linalg.norm(P[Q].mean(1) - at, axis=1) < 1.6 * half)
    s = (P[Q[k]] - at) @ t
    k, s = k[(s.min(1) < 0) & (s.max(1) > 0)], s[(s.min(1) < 0) & (s.max(1) > 0)]
    across, rows = np.cross(out, t), []
    for f, d in zip(k.tolist(), s):
        p, got = P[Q[f]], []
        for i in range(4):
            j = (i + 1) % 4
            if d[i] * d[j] < 0:
                got.append(p[i] + (p[j] - p[i]) * d[i] / (d[i] - d[j]))
        if len(got) >= 2:
            rows.append((own[f], int(body["kind"][f]), *[(float((g - at) @ across), float((g - at) @ out)) for g in got[:2]]))
    return rows


def told(rows, a, b):
    """Gap and step of a cut: the least width between the two edges, and how far the first part stands above the second beside them"""
    pts = lambda s, kinds: np.array([q for n, k, *two in rows if n in s and k in kinds for q in two]).reshape(-1, 2)
    A, B = pts(a, (0, 1)), pts(b, (0, 1))
    if len(A) < 2 or len(B) < 2:
        return None, None
    d, i = cKDTree(B).query(A)
    gap = float(d.min())
    sa, sb = pts(a, (0,)), pts(b, (0,))
    if not len(sa) or not len(sb):
        return gap, None
    k = int(d.argmin())
    edge = [s[np.argsort(np.abs(s[:, 0] - m[0]))[:4]] for s, m in ((sa, A[k]), (sb, B[i[k]]))]
    return gap, float(edge[0][:, 1].mean() - edge[1][:, 1].mean())


def drawing(cuts, file, half, side=430):
    """All cuts on one sheet, a grid of 5 mm behind them"""
    out = []
    for c in cuts:
        im = np.full((side, side, 3), 250, np.uint8)
        k = side / (2 * half)
        at = lambda q: (int(round((q[0] + half) * k * 16)), int(round((half * 0.7 - q[1]) * k * 16)))
        for g in np.arange(-half, half + 0.1, 5):
            cv.line(im, at((g, -99)), at((g, 99)), (232, 232, 232), 1, cv.LINE_8, 4), cv.line(im, at((-99, g)), at((99, g)), (232, 232, 232), 1, cv.LINE_8, 4)
        for n, kind, p, q in c["rows"]:
            colour = (40, 40, 40) if kind == 3 else (190, 90, 20) if n in c["a"] else (30, 60, 200) if n in c["b"] else (150, 150, 150)
            cv.line(im, at(p), at(q), colour, 1 if kind > 1 else 2, cv.LINE_AA, 4)
        cv.putText(im, f"{c['roles'][0]} | {c['roles'][1]}".replace("_", " "), (8, 20), 0, 0.5, (20, 20, 20), 1, cv.LINE_AA)
        cv.putText(im, f"gap {c['gap_mm']}  step {c['step_mm']}", (8, side - 10), 0, 0.5, (20, 20, 20), 1, cv.LINE_AA)
        out.append(cv.copyMakeBorder(im, 0, 6, 0, 6, cv.BORDER_CONSTANT, value=(120, 120, 120)))
    while len(out) % 4:
        out.append(np.full_like(out[0], 250))
    cv.imwrite(str(file), np.vstack([np.hstack(out[i : i + 4]) for i in range(0, len(out), 4)]), [1, 90])


def opened(body, mat, names, own, sets, hinges, pieces, share):
    """The car with everything open, as one mesh for closeup"""
    y = body["points"][body["quads"]].mean(1)[:, 1]
    names = [*names, "rubber", "interior"]
    P, T, M, N, n = [], [], [], [], 0

    def add(p, q, m, way):
        nonlocal n
        t = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        P.append(p), T.append(t + n), M.append(np.r_[m, m]), N.append(way[t])
        n += len(p)

    done = np.zeros(len(own), bool)
    which = lambda m: names.index(m) if m in names else 0
    for role, moving in sets.items():
        mine = np.isin(own, list(moving))
        if role not in hinges:
            continue
        done |= mine
        h = hinges[role]
        for side in (1, -1) if role in anatomy.DOORS else (0,):
            at, axis = np.array(h["hinge_mm"], float), np.array(h["axis"], float)
            if side == -1:
                at, axis = at * [1, -1, 1], axis * [-1, 1, -1]
            go = lambda X: swing.turned(X, at, axis, h["opens_deg"] * share)
            k = mine & (body["kind"] < 2) & ((y * side > 0) if side else True)
            X = go(body["points"])
            add(X, body["quads"][k], mat[k], go(body["points"] + body["normal"]) - X)
            for p in pieces:
                if p["part"] == role:
                    X, q = p["mesh"]
                    X, q = go(X * [1, side or 1, 1]), q[:, ::-1] if side == -1 else q
                    add(X, q, np.full(len(q), which(p["mat"])), inner.shading(X, q))
    k = ~done & (body["kind"] < 3)
    add(body["points"], body["quads"][k], mat[k], body["normal"])
    for p in pieces:
        if not p["part"]:
            for side in (1, -1) if "door" in p["name"] else (1,):
                X, q = p["mesh"]
                X, q = X * [1, side, 1], q[:, ::-1] if side == -1 else q
                add(X, q, np.full(len(q), which(p["mat"])), inner.shading(X, q))
    return dict(points=np.vstack(P), tri=np.vstack(T), mat=np.concatenate(M), normal=np.concatenate(N).astype(np.float32), names=names)


def run(src, dst):
    spec = read(src)
    check(set(spec) <= {"body", "inner", "open", "sections", "half_mm", "follows"} and spec.get("body"), "structure.json holds body, the folder of a finished live body, and if needed inner, open, sections, half_mm, follows")
    folder = (src.parent / spec["body"]).resolve(strict=True)
    s = (read(folder / "report.json").get("structure") or {}) if (folder / "report.json").exists() else {}
    check(s.get("roles") and (folder / "finished.npz").exists(), 'This body has no anatomy. Put "anatomy": {} into the plan and run live again: every panel gets its role from its name, and what stays unknown is told')
    with np.load(folder / "finished.npz") as z:
        body = {k: z[k] for k in ("points", "quads", "kind", "panel", "field", "cell")} | dict(normal=z["point_normal"].astype(float))
        mat, names = z["mat"][: len(z["quads"])], [str(n) for n in z["names"]]
    roles, own, issues = s["roles"], np.array([anatomy.base(p) for p in body["panel"]]), []
    by = defaultdict(set)
    for p, r in roles.items():
        by[r].add(p)
    half, cuts = float(spec.get("half_mm", 22)), []
    pairs = [((a, b), by[a], by[b]) for a, b in (k.split(" | ") for k, _ in sorted(s["joints"].items(), key=lambda j: -j[1]["length_mm"])) if a != b]
    pairs = [((a, b), {a}, {b}) for a, b in spec.get("sections", [])] + pairs
    for (a, b), A, B in pairs[:24]:
        got = meeting(body, own, A, B)
        if got is None:
            continue
        rows = cut(body, own, *got, half)
        gap, step = told(rows, A, B)
        cuts.append(dict(roles=(a, b), a=A, b=B, rows=rows, gap_mm=None if gap is None else round(gap, 1), step_mm=None if step is None else round(step, 1), at_mm=np.round(got[0]).astype(int).tolist()))
    if cuts:
        drawing(cuts, dst / "sections.jpg", half)
    sets = swing.groups(roles, s["touch"], spec.get("follows"))
    hinges = swing.run(body, roles, s["touch"], spec.get("follows"))
    for role in sorted(set(sets) - set(hinges)):
        flag(issues, "HINGE_UNTESTED", TITLE[role], "Too little usable seam geometry. Inspect the group and resolve the hinge.", "REVIEW")
    for r, h in hinges.items():
        if h["least_room_mm"] < swing.ROOM:
            flag(issues, "CANNOT_OPEN" if h["least_room_mm"] < 1 else "OPENS_TIGHT", TITLE[r], f"At its best hinge this part comes within {h['least_room_mm']} mm of the car when it is {h['at_deg']} degrees open. {swing.ROOM:.0f} mm must stay free. Look at the cut through that place: mostly one of the two edges leans over the other, or its line bends too far out for a straight hinge.",
                 "FAIL" if h["least_room_mm"] < 1 else "REVIEW", at_mm=h["at_mm"], mm=h["least_room_mm"])
    pieces, missed = inner.build(body, roles, sets) if spec.get("inner", True) else ([], [])
    for r in missed:
        flag(issues, "OUTLINE_OPEN", TITLE.get(r, r), "The outline of this part does not close, so its inner side cannot be laid. A line of its gap is missing from gaps, or a panel has the wrong role.", "REVIEW")
    write(dst / "inner.json", [dict(name=p["name"][0].upper() + p["name"][1:], part=p["part"], material=p["mat"], mirror="door" in p["name"], points=np.round(p["mesh"][0], 3).tolist(), faces=p["mesh"][1].tolist()) for p in pieces])
    m = opened(body, mat, names, own, sets, hinges, pieces, float(spec.get("open", 0.85)))
    lo, hi = body["points"].min(0), body["points"].max(0)
    c, L = (lo + hi) / 2 * [1, 0, 1], hi[0] - lo[0]
    views = [(c + [0, 0, 60], [0.35, 1.8, 0.55], 0.56 * L), (c + [-0.03 * L, 0.2 * L, 0.05 * L], [1.8, 1.4, 0.7], 0.24 * L), (c + [0.36 * L, 0, 0.12 * L], [2.4, 0.9, 0.5], 0.3 * L), (c + [-0.27 * L, 0, 0.1 * L], [-2.4, 1.3, 0.8], 0.3 * L)]
    ims = [closeup.draw(m, a, e, h, (960, 660)) for a, e, h in views]
    cv.imwrite(str(dst / "open.jpg"), np.vstack([np.hstack(ims[:2]), np.hstack(ims[2:])]), [1, 88])
    groups = {}
    for r, h in hinges.items():
        groups[TITLE[r]] = dict(panels=" ".join(h["panels"]), parts="|".join(p["name"][0].upper() + p["name"][1:] + "*" for p in pieces if p["part"] == r), sides=r in anatomy.DOORS, hinge=dict(at=h["hinge_mm"], axis=h["axis"], opens_deg=h["opens_deg"]))
    write(dst / "groups.json", groups)
    report = dict(status=result(issues), scope="How the parts of this body meet and move. Nothing of its skin is changed.", issues=issues, joints=[{k: v for k, v in c.items() if k not in ("rows", "a", "b")} for c in cuts], opens=hinges, inner=[dict(name=p["name"], quads=len(p["mesh"][1])) for p in pieces],
                  brief=dict(opens={TITLE[r]: f"{h['least_room_mm']} mm free" for r, h in hinges.items()}, sections="sections.jpg", open="open.jpg", inner_parts=len(pieces), next="parts: {\"type\": \"structure\", \"name\": \"Structure\", \"from\": this folder}. asset: groups.json"))  # fmt: skip
    report["follows"] = spec.get("follows", {})
    write(dst / "report.json", report)
    return json.loads(json.dumps(report))
