"""The metal says which line is wrong. The other way round from live, which makes metal out of the lines.

Metal is calm. So every sheet is laid through its lines once more, but stiff, and in a way that lets a few lines have no say. What nearly all lines of a sheet agree on
is the metal; the line that lies off it was read on another edge, or its depth is wrong. A sheet that is allowed to give way instead follows every wrong
line, and the car gets a hump where the mistake was.

out of this come two things: names of lines to look at again in the photos, and a wish for every line point (which way, how far, how surely) that
adjust takes together with what the photos say: "metal": "suspect1"."""

import numpy as np
from quality import flag, read, result, write

STIFF = (3.0, 1.0, 0.3, 0.1, 0.03, 0.01)  # from very calm down to where a sheet follows anything
NEAR, SHARE = 2.0, 0.8  # so many mm off counts as lying on it, and so many of the points have to


def points_of(S, g):
    """What a sheet was told: points on its lines, whose they are, and how well each is known"""
    f, on = S.made[g], [v for v in S.of if g in S.of[v] and v in S.real]
    loose = lambda v: np.linalg.inv(S.W[v]) if v in S.W else np.eye(3) * 80.0**2
    rows = [(S.P0[v], {n for n in S.real[v] if not n.startswith("F_")}, loose(v)) for v in on]
    for a, b, t, X in (x[:4] for x in S.more.get(g, ())):
        rows.append((X, {n for n in S.real[a] & S.real[b] if not n.startswith("F_")}, (1 - t) * loose(a) + t * loose(b)))
    rows = [r for r in rows if r[1]]
    return f, np.array([r[0] for r in rows]).reshape(-1, 3), [r[1] for r in rows], np.array([r[2] for r in rows]).reshape(-1, 3, 3)


def stiff_fit(R, y, s2, K, rounds=40, first=30.0, last=2.0):
    """Least squares in which what lies far off has less and less to say, from wide to narrow (graduated non-convexity after Blake and Zisserman)"""
    w = np.ones(len(y))
    for t in range(rounds):
        A = K + R.T @ (R * (w / s2)[:, None])
        c = np.linalg.solve(A, R.T @ (w / s2 * y))
        r = y - R @ c
        k = first * (last / first) ** (min(t, 25) / 25)
        w = 1 / (1 + r * r / s2 / k**2) ** 2
    return r, w, A


def ask(S, g):
    """One sheet -> its points with how far they lie off the calm metal (mm, along the way out), or None if this sheet cannot judge"""
    f, P, names, V = points_of(S, g)
    if len(P) < 12:
        return None
    wide = float(np.linalg.svd(P - P.mean(0), compute_uv=False)[1] / np.sqrt(len(P)) * 3.5)
    if wide < 70:  # a narrow strip turns with any of its edges
        return None
    uv, h = f.chart(P)
    R, G = f.rows(uv), f.slope(P)
    L = np.linalg.norm(G, axis=1)
    s2 = np.einsum("ni,nij,nj->n", G, V, G) + 0.35**2
    K = f.K if hasattr(f, "K") else f.energy()
    rest = S.rest.get(g)
    y = h - R @ rest if rest is not None else h
    for stiff in STIFF:
        r, w, A = stiff_fit(R, y, s2, K * stiff + np.eye(len(K)) * 1e-7)
        off = r / L
        if (np.abs(off) < NEAR).mean() >= SHARE:
            break
    else:
        return None  # it follows its lines only when it may do anything. Then it holds two surfaces, and says nothing about lines
    sd = np.sqrt(np.einsum("ni,in->n", R, np.linalg.solve(A, R.T))) / L
    out = G / L[:, None]
    away = np.sign((out * (P - [np.clip(P[:, 0].mean(), -900, 900), 0, 700])).sum())  # which way leads out of the car
    return dict(sheet=str(g), stiff=stiff, P=P, names=names, off=off * away, out=out * away, sd=sd, know=np.sqrt(s2) / L)


def judge(sheets):
    """All sheets of a car -> {line: {sheet: rows}}, worst first"""
    found = {}
    for S in sheets:
        for g in S.made:
            r = ask(S, g)
            if r is None:
                continue
            for i, ns in enumerate(r["names"]):
                for n in ns:
                    found.setdefault(n, {}).setdefault(r["sheet"], []).append((r["P"][i], r["out"][i], float(r["off"][i]), float(r["sd"][i])))
    return found


def wishes(found, least=1.5, most=160.0):
    """What adjust can use: place, way, how far the metal lies from there, and how surely it says so"""
    out = {}
    for n, by in found.items():
        for g, rows in by.items():
            for p, way, off, sd in rows:
                if sd < 6 and abs(off) < most:
                    out.setdefault(n, []).append([*np.round(p, 2).tolist(), *np.round(way, 4).tolist(), round(-off, 2), round(float(np.hypot(sd, 3.0)), 2)])
    return out


def rows_of(found, least=4.0):
    out = []
    for n, by in found.items():
        if n.startswith(("F_", "C_")):
            continue
        for g, rows in by.items():
            off = np.array([r[2] for r in rows])
            if len(off) < 3:
                continue
            i = int(np.abs(off).argmax())
            if abs(off[i]) > least:
                out.append(dict(line=n, sheet=g, mm=round(float(off[i]), 1), lies="outside" if off[i] > 0 else "inside", usual_mm=round(float(np.median(off)), 1), sure_mm=round(rows[i][3], 1), at_mm=rows[i][0].round().astype(int).tolist(), points=len(off)))
    return sorted(out, key=lambda r: -abs(r["mm"]))


def run(src, dst, spec=None):
    """live.json in, no skin out: only the metal between the lines, and what it thinks of them"""
    import live

    spec = dict(spec if spec is not None else read(src))
    if spec.get("surface") is not False:
        spec["surface"] = {**(spec.get("surface") or {}), "light": 0}
    state = live.prepare(spec, src.parent)
    made, _ = live.build(state["spec"], state["C"], float(spec.get("sag_mm", 2)), state["cams"], None, None, state["ties"], quick=True)
    found = judge([m["sheets_made"] for m in made if "sheets_made" in m])
    rows, issues = rows_of(found), []
    places = []
    for r in rows:
        p = np.array(r["at_mm"], float)
        near = next((q for q in places if np.linalg.norm(q["at_mm"] - p) < 45), None)
        if near is None:
            places.append(near := dict(at_mm=p, lines=[], mm=0.0))
        near["lines"] = sorted({*near["lines"], r["line"]})
        near["mm"] = max(near["mm"], abs(r["mm"]))
    for q in places[:40]:
        flag(issues, "LINE_OFF_METAL", " ".join(q["lines"][:4]), "The metal around it is calm and these lines leave it here. Look at this place in every photo with zoom at. Where the photos show the line elsewhere, click it again for adjust. Where they show it exactly here, there is an edge or a step in the metal that is not drawn yet.", "REVIEW", mm=q["mm"], at_mm=q["at_mm"].astype(int).tolist())
    dst.mkdir(parents=True, exist_ok=True)
    write(dst / "wishes.json", wishes(found))
    write(dst / "zoom.json", dict(cuts=[dict(at=q["at_mm"].astype(int).tolist(), half_mm=max(90, 40 + 2 * q["mm"]), lines=q["lines"], name=f"{i + 1:02d}") for i, q in enumerate(places[:24])]))
    out = dict(status=result(issues), scope="Which lines the metal does not believe. It judges depth, which photos hardly show, and nothing on strips narrower than a hand", issues=issues, suspects=rows,
               brief=dict(places=len(places), worst=[f"{' '.join(q['lines'][:3])} {q['mm']} mm" for q in places[:8]], next="zoom the places, click again what is wrong, then adjust with clicks and metal"))  # fmt: skip
    write(dst / "report.json", out)
    return out


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    print(json.dumps(run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))["brief"]))
