"""Every line of the finished skin, measured where it really runs. A line that wanders shows here, whatever the drawing says."""

import numpy as np
import edit
import fairing
import law


def runs(z, levels=2):
    """name -> points of the finished skin along that line, right half. z: plan.npz"""
    V, q = z["control"], z["quads"]
    P = z["points"]
    at = {tuple(sorted(map(int, e))): float(w) ** 2 * 10 for e, w in zip(z["sharp"], z["strength"])} | {(int(v),): float(s) for v, s in zip(z["pin"], z["pin_steps"])}
    edges = {tuple(sorted((int(a), int(b)))) for f in q for a, b in zip(f, np.roll(f, -1))}
    on = {}
    for v, n, t in zip(z["pair_v"], z["pair_line"], z["pair_t"]):
        if P[v, 1] > -0.5:
            on.setdefault(str(n), {})[int(v)] = float(t)
    chains = {}
    for n, at_ in on.items():
        seqs, seq = [], []
        for v in sorted(at_, key=at_.get):
            if seq and tuple(sorted((seq[-1], v))) not in edges:
                if len(seq) > 1:
                    seqs.append(seq)
                seq = []
            seq.append(v)
        if len(seq) > 1:
            seqs.append(seq)
        # two parts share a drawn line, each with points of its own: keep every chain
        chains[n] = seqs
    if any(len(s) == 0 for s in chains.values()):
        chains = split(chains, on, edges)
    chains = split(chains, on, edges)
    n = len(V)
    for _ in range(levels):
        M, q2, at, e, _of = fairing.subdivide(q, n, at)
        find = {(int(a), int(b)): n + i for i, (a, b) in enumerate(e)}
        chains = {k: [[w for a, b in zip(s[:-1], s[1:]) for w in (a, find[tuple(sorted((a, b)))])] + [s[-1]] for s in ss] for k, ss in chains.items()}
        V, q, n = M @ V, q2, M.shape[0]
    return {k: [V[s] for s in ss] for k, ss in chains.items()}


def split(chains, on, edges):
    out = {}
    near = {}
    for a, b in edges:
        near.setdefault(a, set()).add(b)
        near.setdefault(b, set()).add(a)
    for n, t in on.items():
        left, found = set(t), []
        while left:
            v = min(left, key=t.get)
            seq = [v]
            left.discard(v)
            while True:
                more = [w for w in near.get(seq[-1], ()) if w in left and t[w] > t[seq[-1]] - 1e-6]
                if not more:
                    break
                w = min(more, key=t.get)
                seq.append(w)
                left.discard(w)
            if len(seq) > 1:
                found.append(seq)
        out[n] = found
    return out


def measure(z, tol=0.6):
    """Rows sorted from the worst: line, mm it strays from the calmest rule through it, length"""
    rows = []
    for n, ss in runs(z).items():
        if n.startswith(("F_", "C_")):
            continue
        for X in ss:
            if len(X) < 5 or edit.measure(X)[-1] < 40:
                continue
            off, _ = law.wobble(X, 0.3)
            rows.append(dict(line=n, off_mm=round(off, 2), mm=round(float(edit.measure(X)[-1]))))
    best = {}
    for r in rows:
        if r["line"] not in best or r["off_mm"] > best[r["line"]]["off_mm"]:
            best[r["line"]] = r
    return sorted(best.values(), key=lambda r: -r["off_mm"])
