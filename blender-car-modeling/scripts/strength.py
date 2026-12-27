"""How strong every character line is, and where along the way. The photos say it: a line that turns hard throws a hard change of light, and the same line may
come up out of a calm door, stand sharp over the wheel and run out again before the lamp.

strength.json: {"body": "run/live", "cameras": "request.json", "images": "request.json", "plan": "live.json"}. If wanted lines, views, paint, piece_mm.
body: a finished live body. The light of each photo is found on the paint first. Then each piece of each line is asked for how many degrees more or less the metal has
to turn there so that the change of light is the one in the photos.
Leaves strength.json with one row a piece and live.json, the plan with turn_deg along each line. Run live on it: finish.py leans the sheets towards the line until it turns that much"""

from fnmatch import fnmatchcase
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

import bite
import shell_net as net
from critique import Eye, fine_skin, in_its_light
from quality import check, read, result, write

LEAST, MOST = 1.0, 60.0  # degrees
CLOSE = 18.0  # mm. Two lines nearer than that have no metal between them whose light one could read


def believed(p):
    """The degrees a piece should have next. What the photos disagree about counts for less, and one round takes no giant step: a line beside another one borrows its light"""
    d, u = p["lacks_deg"], max(p["unsure_deg"], 1.0)
    if p["photos"] < 2:
        u *= 2
    step = min(8.0 + 0.4 * abs(p["model_deg"]), 14.0)  # the sheets on both sides have to follow, and the lines around them are only as good as this round
    return p["model_deg"] + step * np.tanh(d * d * d / (d * d + u * u) / step)


def along(row, count=9):
    """turn_deg as an even list along the line, + for a ridge, - for a hollow. Neighbouring pieces speak to each other, and a line that dies out does so gently"""
    s = np.array([p["at_mm"] for p in row["pieces"]], float)
    v = np.array([believed(p) for p in row["pieces"]])
    w = np.array([1 / max(p["unsure_deg"], 1.0) ** 2 for p in row["pieces"]])
    x = np.linspace(0, row["mm"], count)
    k = np.exp(-(((x[:, None] - s[None]) / max(140.0, row["mm"] / 8)) ** 2)) * w[None]
    k /= np.maximum(k.sum(1, keepdims=True), 1e-12)
    sign = np.sign(np.median(v)) or 1.0
    return [round(float(sign * np.clip(t * sign, 0, MOST)), 1) + 0.0 for t in k @ v], sign


def run(src, dst):
    src, dst = Path(src).resolve(), Path(dst)
    spec, base = read(src), src.parent
    ok = {"body", "cameras", "images", "plan", "lines", "views", "paint", "piece_mm"}
    check(not set(spec) - ok and all(spec.get(k) for k in ("body", "cameras", "images")), "strength.json holds body, cameras, images, and if wanted plan, lines, views, paint, piece_mm")
    folder = (base / spec["body"]).resolve(strict=True)
    cams = read((base / spec["cameras"]).resolve(strict=True))
    cams = cams.get("cameras", cams)
    images, at = spec["images"], base
    if isinstance(images, str):
        at = (base / images).resolve(strict=True).parent
        images = read(base / images)
        images = images.get("images", images)
    names = [v for v in spec.get("views") or images if v in cams and v in images]
    check(len(names) >= 2, "strength needs at least two photos with a solved camera")
    X, q, owner = fine_skin(folder)
    vert = np.empty(len(X), object)
    vert[q.ravel()] = np.repeat(owner, 4)
    N, body = net.normals(X, q), read(folder / "report.json")
    paint = set(spec["paint"]) if spec.get("paint") else {n for p in body.get("parts", []) if p["material"] == "paint" for n in p["panels"]}
    eyes = []
    for v in names:
        im = cv.imread(str((at / images[v]).resolve(strict=True)))
        check(im is not None, f"No picture for {v}")
        e = Eye(v, cams[v], im, X, q, owner)
        e.at_vertex, e.mid = vert, X[e.tri].mean(1)
        e.small = cv.resize(im, e.shape[::-1], interpolation=cv.INTER_AREA if e.k < 1 else cv.INTER_CUBIC)
        e.model, e.lit = in_its_light(e, X, q, N, vert, paint)
        eyes.append(e)
    lines = {n: np.asarray(P, float) for n, P in read(folder / ("laid.json" if (folder / "laid.json").exists() else "used.json")).items()}
    lines = {n: P for n, P in lines.items() if not n.startswith(("F_", "C_"))}
    made = [r["line"] for r in body.get("character_lines", []) if r.get("kind") in ("bevel", "soft crease", "none")]
    want = [n for n in (made if not spec.get("lines") else lines) if n in lines and (not spec.get("lines") or any(fnmatchcase(n, k) for k in spec["lines"]))]
    check(want, "strength: no character line to judge. Name them in lines")
    real = {n: cKDTree(P) for n, P in lines.items() if len(P) > 1}
    beside = {n: float(np.percentile(np.min([t.query(lines[n][len(lines[n]) // 8 : -(len(lines[n]) // 8) or None])[0] for k, t in real.items() if k != n] or [np.full(1, 1e9)], axis=0), 35)) for n in want}  # each line is judged on the metal that is its own: up to the next line, and no further
    reaches = {n: float(np.clip(0.8 * d, 14.0, bite.REACH)) for n, d in beside.items()}
    rows = [r for r in bite.measure(eyes, {n: [lines[n]] for n in want}, X, N, vert, paint, want, float(spec.get("piece_mm", 110)), reaches) if r["photos"] and r.get("pieces")]
    dst.mkdir(parents=True, exist_ok=True)
    told = {}
    for r in rows:
        r["turn_deg"], sign = along(r)
        r["kind"] = "ridge" if sign > 0 else "hollow"
        r["model"] = [abs(p["model_deg"]) for p in r["pieces"]]
        r["reach_mm"] = round(reaches[r["line"]], 1)
        r["crowded"] = bool(beside[r["line"]] < CLOSE)  # its light mixes with that of the line beside it. Judge such a pair by eye, in zoom
        if np.abs(r["turn_deg"]).max() >= LEAST and not r["crowded"]:
            told[r["line"]] = r["turn_deg"]
    write(dst / "turns.json", rows)
    if spec.get("plan"):
        from adjust import rebased

        plan = read((base / spec["plan"]).resolve(strict=True))
        folds = plan.setdefault("folds", {})
        for n, t in told.items():
            f = folds.get(n)
            if isinstance(f, dict) and f.get("step_mm"):
                continue  # a pressed step has a height of its own
            old = next((v for k, v in folds.items() if fnmatchcase(n, k)), {}) if f is None else f
            folds[n] = {**(old if isinstance(old, dict) else {"radius_mm": old}), "turn_deg": t}
        write(dst / "live.json", rebased(plan, (base / spec["plan"]).resolve().parent, dst))
    weak = sorted((r for r in rows if not r["crowded"]), key=lambda r: -max(abs(believed(p)) - abs(p["model_deg"]) for p in r["pieces"]))
    data = dict(status=result([]), issues=[], brief=dict(lines=len(rows), photos=len(names), too_weak=[dict(line=r["line"], has_deg=round(float(np.median(r["model"])), 1), wants_deg=r["turn_deg"]) for r in weak[:12]], judge_by_eye=[r["line"] for r in rows if r["crowded"]],
                next="Run live on live.json here, then strength again. A line that still lacks as much lies in the wrong place or on the wrong side of its hollow"))  # fmt: skip
    write(dst / "report.json", data)
    return data
