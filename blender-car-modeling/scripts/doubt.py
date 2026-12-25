"""The metal says which line is wrong. The other way round from live, which makes metal out of the lines.

Metal is calm. So every sheet is laid through its lines once more, but stiff, and in a way that lets a few lines have no say. What nearly all lines of a sheet agree on
is the metal; the line that lies off it was read on another edge, or its depth is wrong. A sheet that is allowed to give way instead follows every wrong
line, and the car gets a hump where the mistake was.

out of this come two things: names of lines to look at again in the photos, and a wish for every line point (which way, how far, how surely) that
adjust takes together with what the photos say: "metal": "suspect1"."""

from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np
from quality import flag, read, result, write
from sheets import evidence

import outline
import shell_net
from fit import from_world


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
    seen = S.rim.get(g, ()) if hasattr(S, "rim") else ()
    if len(seen):  # where the metal stands against the background
        P = np.vstack([P, [r["at"] + r["out"] * r["mm"] for r in seen]])
        names = names + [{"~" + r["photo"]} for r in seen]
        V = np.concatenate([V, [np.eye(3) * r["sure"] ** 2 for r in seen]])
    if len(P) < 12:
        return None
    wide = float(np.linalg.svd(P - P.mean(0), compute_uv=False)[1] / np.sqrt(len(P)) * 3.5)
    if wide < 70:  # a narrow strip turns with any of its edges
        return None
    uv, h = f.chart(P)
    R = f.rows(uv)
    K = f.K if hasattr(f, "K") else f.energy()
    rest = S.rest.get(g)
    y = h - R @ rest if rest is not None else h
    if not hasattr(f, "c"):  # nobody laid it yet. Its first shape only serves to know which way is out
        f.c = np.linalg.solve(K * 0.1 + np.eye(len(K)) * 1e-7 + R.T @ R, R.T @ y) + (rest if rest is not None else 0)
    G = f.slope(P)
    L = np.linalg.norm(G, axis=1)
    # Where a line has the wrong depth it has it for a good stretch. Its hundred points are no hundred opinions, and all of them agreeing says little
    many = np.ones(len(P))
    who = [min(n) for n in names]
    for n in set(who):
        i = np.flatnonzero([w == n for w in who])
        many[i] = max(1.0, len(i) / (1 + np.linalg.norm(np.ptp(P[i], axis=0)) / (120.0 if n[0] == "~" else 350.0)))
    s2 = np.einsum("ni,nij,nj->n", G, V, G) * many + 0.35**2
    stiff, w, _ = evidence(R, y, s2, K)
    if stiff < 1e-3:  # it follows its lines only when it may do anything. Then it holds two surfaces, and says nothing about lines
        return None
    r, w, A = stiff_fit(R, y, s2 * 3.0, K * stiff + np.eye(len(K)) * 1e-7, first=12.0, last=2.5)
    off = r / L
    sd = np.sqrt(np.einsum("ni,in->n", R, np.linalg.solve(A, R.T))) / L
    out = G / L[:, None]
    away = np.sign((out * (P - [np.clip(P[:, 0].mean(), -900, 900), 0, 700])).sum())  # which way leads out of the car
    return dict(sheet=str(g), stiff=stiff, P=P, names=names, off=off * away, out=out * away, sd=sd, know=np.sqrt(s2) / L)


def laid(m):
    """The net of the car lying on the sheets as they are now"""
    S, P, quads = m["sheets_made"], m["points"].copy(), m["quads"]
    T, n = np.zeros_like(P), np.zeros(len(P))
    for g, f in S.made.items():
        if not hasattr(f, "c") or g in S.silent:
            continue
        i = np.unique(quads[S.belongs == g])
        flip = np.where(P[i, 1:2] < 0, [[1, -1, 1]], [[1, 1, 1]])
        p = P[i] * flip
        for _ in range(2):
            s = f.slope(p)
            p = p - np.clip(f.off(p) / (s**2).sum(1), -80, 80)[:, None] * s
        T[i] += p * flip
        n[i] += 1
    P[n > 0] = T[n > 0] / n[n > 0, None]
    return P


def judge(sheets):
    """All sheets of a car -> {line: {sheet: rows}}, worst first"""
    found = {}
    for S in sheets:
        S.silent = set()
        for g in S.made:
            r = ask(S, g)
            if r is None:
                S.silent.add(g)
            if r is None:
                continue
            for i, ns in enumerate(r["names"]):
                for n in ns:
                    found.setdefault(n, {}).setdefault(r["sheet"], []).append((r["P"][i], r["out"][i], float(r["off"][i]), float(r["sd"][i])))
    return found


def wishes(found, most=110.0, cuts=()):
    """What adjust can use: place, way, how far the metal lies from there, and how surely it says so"""
    out = {}
    for n, by in found.items():
        if any(fnmatchcase(n, c) for c in cuts) and np.median([r[2] for rows in by.values() for r in rows]) < -6:
            continue  # a pane sits a finger's breadth deep in its seal all the way round. That is no mistake
        if n.startswith("~"):
            continue
        for g, rows in by.items():
            for p, way, off, sd in rows:
                if sd < 6 and abs(off) < most:
                    out.setdefault(n, []).append([*np.round(p, 2).tolist(), *np.round(way, 4).tolist(), round(-off, 2), round(float(np.hypot(sd, 3.0)), 2)])
    return out


def at_outline(sheets, rims, near=70.0):
    """A narrow strip cannot say where its edges belong. Where the photo shows it against the background, that says it for the edges themselves"""
    out = {}
    for S in sheets:
        seqs = {n: np.array([S.P0[int(v)] for v in seq]) for n, seq in S.on.items() if not n.endswith("~") and not n.startswith(("F_", "C_"))}
        edges = {}
        for n, seq in S.on.items():
            if n in seqs:
                for v in seq:
                    for g in S.of.get(int(v), ()):
                        edges.setdefault(g, set()).add(n)
        for r in rims:
            g = S.root.get(r["panel"])
            if g not in S.silent:
                continue
            for n in edges.get(g, ()):
                d = np.linalg.norm(seqs[n] - r["at"], axis=1)
                if d.min() < near:
                    p = seqs[n][int(d.argmin())]
                    out.setdefault(n, []).append([*np.round(p, 2).tolist(), *np.round(r["out"], 4).tolist(), round(r["mm"], 2), round(float(np.hypot(r["sure"], 3.0 + 0.1 * d.min())), 2)])
    return out


def rows_of(found, least=4.0):
    out = []
    for n, by in found.items():
        if n.startswith(("F_", "C_", "~")):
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
        spec["surface"] = {**(spec.get("surface") or {}), "light": 0, "ask": True, "whole": True}
    state = live.prepare(spec, src.parent)
    made, _ = live.build(state["spec"], state["C"], float(spec.get("sag_mm", 2)), state["cams"], None, None, state["ties"], quick=True)
    sheets_ = [m["sheets_made"] for m in made if "sheets_made" in m]
    found = judge(sheets_)
    rims, dst = [], Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    O = spec["surface"].get("outline") if spec["surface"] else None
    if O:
        O = read(Path(src.parent / O).resolve(strict=True) / "outline.json")
        whose, O = O["whose"], O["photos"]
        world = read((src.parent / spec["cameras"]).resolve(strict=True))["cameras"]
        cams, sizes = {v: from_world(world[v]) for v in O}, {v: (world[v]["width"], world[v]["height"]) for v in O}
        for turn in range(2):  # what the outline changes changes where the outline is
            rims = []
            for m in made:
                P = laid(m)
                m["laid"] = P
                rims += outline.against(P, m["quads"], m["owner"], shell_net.normals(P, m["quads"]), O, cams, sizes, whose)
            for v in O:  # a photo whose outline is off all around has a camera that is off
                mine = [r for r in rims if r["photo"] == v]
                off = 0.7 * float(np.median([abs(r["mm"]) for r in mine])) if mine else 0.0
                for r in mine:
                    r["sure"] = float(np.hypot(r["sure"], off))
            if turn:
                break
            for S in sheets_:
                S.rim = {}
                for r in rims:
                    if r["panel"] in S.root and r["round"]:
                        S.rim.setdefault(S.root[r["panel"]], []).append(r)
            found = judge(sheets_)
        n = np.cumsum([0] + [len(m["laid"]) for m in made])
        q = np.vstack([m["quads"] + k for m, k in zip(made, n)])
        np.savez(dst / "skin.npz", points=np.vstack([m["laid"] for m in made]), tri=np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]))  # a rough body for depth and outlines
        write(dst / "rim.json", [{k: (np.round(v, 3).tolist() if k in ("at", "out", "uv", "way") else round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in rims])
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
    wish = wishes(found, cuts=(spec.get("surface") or {}).get("cuts", ()))
    for n, more in at_outline(sheets_, rims).items():
        wish.setdefault(n, []).extend(more)
    write(dst / "wishes.json", wish)
    write(dst / "zoom.json", dict(cuts=[dict(at=q["at_mm"].astype(int).tolist(), half_mm=max(90, 40 + 2 * q["mm"]), lines=q["lines"], name=f"{i + 1:02d}") for i, q in enumerate(places[:24])]))
    out = dict(status=result(issues), scope="Which lines the metal does not believe. It judges depth, which photos hardly show, and nothing on strips narrower than a hand", issues=issues, suspects=rows,
               sheets=[dict(sheet=str(g), panels=sorted(str(p) for p, r in m['sheets_made'].root.items() if r == g)) for m in made for g in m['sheets_made'].made], brief=dict(places=len(places), worst=[f"{' '.join(q['lines'][:3])} {q['mm']} mm" for q in places[:8]], next="zoom the places, click again what is wrong, then adjust with clicks and metal"))  # fmt: skip
    write(dst / "report.json", out)
    return out


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    print(json.dumps(run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))["brief"]))
