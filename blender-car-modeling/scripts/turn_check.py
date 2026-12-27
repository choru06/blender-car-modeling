"""Verify signed fold profiles on the rolled, subdivided output in millimetres."""
import numpy as np
from scipy.spatial import cKDTree

import bite
import iron
import turn_profile
from quality import flag


def inspect(final, curves, rules, issues):
    q = final["quads"][final["kind"] == 0]
    idx = np.unique(q)
    X = final["points"]
    x, normals = X[idx], iron.lean(X, q)[idx] if len(q) else X[idx]
    tree = cKDTree(x)
    rows = []
    for name, rule in rules.items():
        goal = turn_profile.degrees(rule, name)
        if goal is None or rule.get("turn_kind") == "auto" or (not np.any(goal) and "turn_kind" not in rule):
            continue
        kind = rule.get("turn_kind") or ("mixed" if (goal < 0).any() and (goal > 0).any() else "hollow" if (goal < 0).any() else "ridge")
        row = dict(line=name, kind=kind, status="REVIEW", samples=0)
        rows.append(row)
        line = np.asarray(curves.get(name, []), float)
        if len(x) >= 24 and len(line) >= 2 and np.linalg.norm(np.diff(line, axis=0), axis=1).sum() >= 35:
            points, M, off, t, _, at, length = bite.across(line, tree, x, normals, None)
            i, j = len(off) // 2 - 3, len(off) // 2 + 3
            turn = -np.degrees(np.arcsin(np.clip((np.cross(M[:, i], M[:, j]) * t).sum(1), -1, 1)))
            distance = tree.query(points[:, [i, j]])[0].max(1)
            target = np.interp(at, np.linspace(0, length, len(goal)), goal)
            requested = np.abs(target) >= 1.5
            supported = (distance < 15) & np.isfinite(turn) & requested
            wanted = np.count_nonzero(requested)
            row.update(samples=int(supported.sum()), requested=int(wanted), offsets_mm=[float(off[i]), float(off[j])])
            # A well-sampled ridge cannot vouch for an unseen hollow on the same line.
            covered = all(np.count_nonzero(supported & (target * s > 0)) >= max(3, .6 * np.count_nonzero(target * s >= 1.5))
                          for s in (-1, 1) if np.any(goal * s >= 1.5))
            if supported.sum() >= max(3, .6 * wanted):
                actual = turn[supported]
                sign = np.sign(target[supported])
                row.update(median_deg=round(float(np.median(actual)), 2),
                           opposite=int(np.sum(sign * actual < -1)), matching=int(np.sum(sign * actual > 1)))
                if row["opposite"] > .5 * len(actual):
                    row["status"] = "FAIL"
                    flag(issues, "TURN_REVERSED", name, "The finished section turns opposite to the signed fold. Inspect orientation, edge mapping and support.", **row)
                    continue
                if covered and row["matching"] >= .8 * len(actual) and row["opposite"] == 0:
                    row["status"] = "PASS"
                    continue
        flag(issues, "TURN_UNCONFIRMED", name, "Probe both flanks of the completed surface. Weak, mixed or missing evidence.", "REVIEW", **row)
    return rows
