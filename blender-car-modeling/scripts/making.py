"""Look at every panel the way the press shop would, before anything is cut."""

import numpy as np
from mathutils.kdtree import KDTree
from curve_math import by_length
from sheet import FLAT_MM, GAPS, PRESS_DEG


def gap_for(family, guest_family):
    """Usual opening for a line of this family. A line between two doors is the widest."""
    if family == "doors" and guest_family == "doors":
        return GAPS["between_doors"]
    return GAPS.get(family, GAPS["other"])


def split(panel, paths):
    """Label the skin triangles that stay together once every line is open. -1 lies in a gap."""
    f = np.asarray(panel.faces)
    p = np.asarray(panel.p, float)[f]
    if not paths:
        return np.zeros(len(f), int)
    centre = p.mean(1)
    radius = np.linalg.norm(p - centre[:, None], axis=2).max(1)
    dense = np.vstack([by_length(q, max(2, int(np.linalg.norm(np.diff(q, axis=0), axis=1).sum()))) for q in paths])
    tree = KDTree(len(dense))
    for i, q in enumerate(dense):
        tree.insert(q, i)
    tree.balance()
    blocked = np.array([tree.find(c)[2] < r + 0.5 for c, r in zip(centre, radius)])
    edge = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    owner = np.tile(np.arange(len(f)), 3)
    k = np.lexsort((edge[:, 1], edge[:, 0]))
    same = (edge[k][1:] == edge[k][:-1]).all(1)
    root = list(range(len(f)))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for a, b in zip(owner[k][1:][same].tolist(), owner[k][:-1][same].tolist()):
        if not blocked[a] and not blocked[b]:
            root[find(a)] = find(b)
    label = np.array([find(i) for i in range(len(f))])
    label[blocked] = -1
    return label


def press_direction(normals, area):
    """Direction from which the whole panel can be seen best, and the steepest wall left in it."""
    keep = normals
    d = (normals * area[:, None]).sum(0)
    d /= np.linalg.norm(d)
    for i in range(400):
        c = keep @ d
        d = d + keep[int(c.argmin())] / (i + 2)
        d /= np.linalg.norm(d)
    angle = np.degrees(np.arccos(np.clip(normals @ d, -1, 1)))
    order = np.argsort(angle)
    share = np.cumsum(area[order]) / area.sum()
    # A few triangles at a rim do not decide how a part is made.
    return d, float(angle[order][min(np.searchsorted(share, 0.998), len(angle) - 1)])


def crown(p, n):
    """Two principal radii per triangle from its corner normals, in mm. Flat is infinite."""
    e1 = p[:, 1] - p[:, 0]
    face = np.cross(e1, p[:, 2] - p[:, 0])
    face /= np.maximum(np.linalg.norm(face, axis=1), 1e-12)[:, None]
    u = e1 / np.maximum(np.linalg.norm(e1, axis=1), 1e-12)[:, None]
    v = np.cross(face, u)
    A, B = np.zeros((len(p), 3, 3)), np.zeros((len(p), 3))
    M, y = np.zeros((len(p), 6, 3)), np.zeros((len(p), 6))
    for i, (a, b) in enumerate(((0, 1), (1, 2), (2, 0))):
        d, m = p[:, b] - p[:, a], n[:, b] - n[:, a]
        x, z = (d * u).sum(1), (d * v).sum(1)
        M[:, 2 * i] = np.stack([x, z, 0 * x], 1)
        M[:, 2 * i + 1] = np.stack([0 * x, x, z], 1)
        y[:, 2 * i], y[:, 2 * i + 1] = (m * u).sum(1), (m * v).sum(1)
    A = np.einsum("nij,nik->njk", M, M) + 1e-9 * np.eye(3)
    B = np.einsum("nij,ni->nj", M, y)
    s = np.linalg.solve(A, B[..., None])[..., 0]
    mean, dev = (s[:, 0] + s[:, 2]) / 2, np.hypot((s[:, 0] - s[:, 2]) / 2, s[:, 1])
    k = np.sort(np.abs(np.stack([mean + dev, mean - dev], 1)), 1)[:, ::-1]
    return 1 / np.maximum(k, 1e-9)


def inspect(panel, paths, least_mm2=500):
    """One row per panel: size, press direction, steepest wall and crown."""
    label = split(panel, list(paths.values()))
    p = np.asarray(panel.p, float)[np.asarray(panel.faces)]
    raw = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    double = np.linalg.norm(raw, axis=1)
    normal, area = raw / np.maximum(double, 1e-12)[:, None], double / 2
    rows = []
    for k in np.unique(label[label >= 0]):
        m = label == k
        if area[m].sum() <= least_mm2:
            continue
        d, steep = press_direction(normal[m], area[m])
        q = p[m].reshape(-1, 3)
        flat = q - np.outer(q @ d, d)
        axes = np.linalg.svd(flat[:: max(1, len(flat) // 4000)] - flat.mean(0), full_matrices=False)[2][:2]
        size = [float(np.ptp(flat @ a)) for a in axes]
        r = crown(p[m], panel.loop_normals[m])
        order = np.argsort(r[:, 0])
        half = np.searchsorted(np.cumsum(area[m][order]), area[m].sum() / 2)
        slack = r[:, 0] > FLAT_MM
        touch = [
            key
            for key, path in paths.items()
            if np.min(np.linalg.norm(p[m].mean(1)[:, None] - by_length(path, 25)[None], axis=2)) < 45
        ]
        rows.append(
            dict(
                area_cm2=round(float(area[m].sum()) / 100),
                centre_mm=[round(float(x)) for x in (p[m].mean(1) * area[m][:, None]).sum(0) / area[m].sum()],
                lines=touch,
                blank_mm=[round(max(size)), round(min(size))],
                press_from=[round(float(x), 2) for x in d],
                steepest_deg=round(steep, 1),
                radius_mm=[round(float(np.median(r[:, 1]))), round(float(r[order[half], 0]))],
                flat_share=round(float(area[m][slack].sum() / area[m].sum()), 3),
            )
        )
    rows.sort(key=lambda r: -r["area_cm2"])
    return rows


def judge(rows):
    """Problems of single parts, and what a real body would still need."""
    issues, notes = [], []
    for i, r in enumerate(rows):
        name = "/".join(r["lines"]) or "body"
        if r["steepest_deg"] > 90:
            if i == 0 and len(rows) > 1 or len(rows) == 1:
                notes.append(
                    "The rest of the body wraps too far for one pressing. Real cars split it at the roof sides "
                    "and around the front fenders. Draw those joints from the photos."
                )
            else:
                issues.append(
                    ("PANEL_UNDERCUT", name, "This part cannot leave its die in one direction. Move a line or split it.",
                     dict(steepest_deg=r["steepest_deg"], centre_mm=r["centre_mm"]))
                )  # fmt: skip
        elif r["steepest_deg"] > PRESS_DEG:
            notes.append(f"{name} at {r['centre_mm']}: walls reach {r['steepest_deg']} degrees. Check it against photos.")
        if r["flat_share"] > 0.3:
            notes.append(
                f"{name} at {r['centre_mm']}: {r['flat_share']:.0%} is flatter than a {FLAT_MM / 1000:g} m radius. "
                "Outer panels keep a crown, or they sound hollow and dent."
            )
    return issues, notes
