"""Local failures of an editable quad cage. Open borders are allowed. Coordinates in mm."""

from collections import defaultdict

import numpy as np

from quality import check, flag
import weave


def analyse(points, quads, owner, sharp=(), *, examples=3):
    """Inspect both halves, before subdivision and before any beauty shading."""
    P, Q = np.asarray(points, float), np.asarray(quads)
    check(P.ndim == 2 and P.shape[1] == 3 and np.isfinite(P).all(), "Expected finite XYZ points")
    check(Q.ndim == 2 and Q.shape[1] == 4 and len(Q) and len(owner) == len(Q), "Expected labelled quads")
    check(Q.dtype.kind in "iu" and Q.min() >= 0 and Q.max() < len(P), "Invalid quad index")
    Q = Q.astype(int, copy=False)
    # Each directed edge stores its incident face and direction. Face corners at a vertex
    # must form a single fan, even when every edge individually looks manifold.
    edge, faces, neighbours = defaultdict(list), defaultdict(set), defaultdict(set)
    duplicate, collapsed, seen = [], [], set()
    for i, face in enumerate(Q.tolist()):
        key = tuple(sorted(face))
        if key in seen:
            duplicate.append(i)
        if len(set(face)) != 4:
            collapsed.append(i)
        seen.add(key)
        for a, b in zip(face, face[1:] + face[:1]):
            edge[min(a, b), max(a, b)].append((i, a < b))
            faces[a].add(i)
            neighbours[a].add(b)
            neighbours[b].add(a)
    hard = {tuple(sorted(map(int, e))) for e in sharp}
    border, nonmanifold, winding, joints = set(), [], [], []
    fans = defaultdict(list)
    for e, rows in edge.items():
        if len(rows) == 1:
            border.update(e)
        elif len(rows) > 2:
            nonmanifold.append(rows[0][0])
        else:
            (a, da), (b, db) = rows
            if da == db:
                winding.append(a)
            if e not in hard:
                joints.append((a, b))
            for v in e:
                fans[v].append((a, b))
    broken = []
    for v, adj in faces.items():
        if len(adj) <= 1:
            continue
        group = {min(adj)}
        for _ in range(len(adj)):
            old = len(group)
            for a, b in fans[v]:
                if a in group or b in group:
                    group.update((a, b))
            if old == len(group):
                break
        if len(group) != len(adj):
            broken.append(v)
    poles = {v: len(n) for v, n in neighbours.items() if v not in border and len(n) != 4}
    features = {v for e in hard for v in e}
    high = [v for v, n in poles.items() if n > 5 or n < 3]
    crease = sorted(set(poles) & features)
    q = P[Q]
    l = np.linalg.norm(np.roll(q, -1, 1) - q, axis=2)
    sq = weave.squareness(P, Q)
    aspect = l.max(1) / np.maximum(l.min(1), 1e-9)
    diag = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
    area = 0.5 * np.linalg.norm(diag, axis=1)
    ids = np.asarray(joints, int).reshape(-1, 2)
    areas = area[ids]
    jump = areas.max(1) / np.maximum(areas.min(1), 1e-9)
    jump_order = np.argsort(-jump)
    small = np.argsort(sq)
    issues = []

    def locate(code, ids, action, *, vertex=False, severity="REVIEW"):
        if not len(ids):
            return
        bad = []
        for i in ids[:examples]:
            f = min(faces[i]) if vertex else int(i)
            xyz = P[i] if vertex else q[f].mean(0)
            bad.append(
                dict(
                    face=f,
                    panel=str(owner[f]),
                    at_mm=xyz.round(2).tolist(),
                    **(
                        dict(vertex=int(i), valence=len(neighbours[i]))
                        if vertex
                        else dict(square=round(float(sq[f]), 4), aspect=round(float(aspect[f]), 2))
                    ),
                )
            )
        flag(issues, code, bad[0]["panel"], action, severity, count=len(ids), samples=bad)

    locate("REPEATED_CORNER", collapsed, "Rebuild faces with four distinct corners.", severity="FAIL")
    locate("DUPLICATE_FACE", duplicate, "Remove overlapping copies of the same face.", severity="FAIL")
    locate("MULTI_FACE_EDGE", nonmanifold, "Separate sheets meeting on a common edge.", severity="FAIL")
    locate("SPLIT_FAN", broken, "Separate disconnected fans at this vertex.", vertex=True, severity="FAIL")
    locate("WINDING", winding, "Orient adjacent faces consistently.", severity="FAIL")
    fold = small[(sq[small] <= 0) | (area[small] <= 1e-8)]
    locate(
        "FOLDED_QUAD",
        fold,
        "Repair the corner ordering or split this patch before subdivision.",
        severity="FAIL",
    )
    locate(
        "PINCHED_QUAD", small[(sq[small] > 0) & (sq[small] < 0.30)], "Redirect a row before this narrow corner."
    )
    locate("POLE_VALENCE", high, "Route extra edges to separate 3/5 transitions in a quiet area.", vertex=True)
    locate("POLE_ON_CREASE", crease, "Move the transition off the character line.", vertex=True)
    ratio = np.argsort(-aspect)
    locate(
        "STRETCHED_QUAD",
        ratio[aspect[ratio] > 8],
        "Check the strip width and redistribute rows on broad panels.",
    )
    locate(
        "DENSITY_STEP",
        ids[jump_order[jump[jump_order] > 4], 0],
        "Gradually change spacing across this uncreased strip.",
    )
    unused = len(P) - len(faces)
    if unused:
        flag(issues, "UNUSED_VERTICES", "cage", "Inspect loose control points.", "REVIEW", count=unused)
    return dict(
        vertices=len(P),
        quads=len(Q),
        boundary_edges=sum(len(v) == 1 for v in edge.values()),
        minimum=round(float(sq.min()), 4),
        mean=round(float(sq.mean()), 4),
        low5=round(float(np.percentile(sq, 5)), 4),
        aspect95=round(float(np.percentile(aspect, 95)), 2),
        jump95=round(float(np.percentile(jump, 95)), 2) if len(jump) else None,
        poles=len(poles),
        high_poles=len(high),
        poles_on_folds=len(crease),
        folded=len(fold),
        issues=issues,
    )


def compact(result):
    return {k: result[k] for k in ("quads", "minimum", "low5", "poles", "folded")}


def from_plan(plan):
    sharp = np.asarray(plan["sharp"], int).reshape(-1, 2)
    if "strength" in plan:
        sharp = sharp[np.asarray(plan["strength"]).ravel() > 0]
    return analyse(plan["control"], plan["quads"], plan["owner"], sharp)
