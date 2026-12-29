"""How strong every character line is, and where along the way. The photos say it: a line that turns hard throws a hard change of light, and the same line may
come up out of a calm door, stand sharp over the wheel and run out again before the lamp.

strength.json: {"body": "run/live", "cameras": "request.json", "images": "request.json", "plan": "live.json"}. If wanted lines, views, paint, piece_mm.
body: a finished live body. The light of each photo is found on the paint first. Then each piece of each line is asked for how many degrees more or less the metal has
to turn there so that the change of light is the one in the photos.
Leaves signed profiles in turns.json and the proposed folds in live.json. Run live on it: finish.py leans the sheets towards the line until it turns that much"""

from fnmatch import fnmatchcase
from glob import escape
from pathlib import Path

import cv2 as cv
import numpy as np

import bite
import law
import shell_net as net
from critique import Eye, fine_skin, in_its_light
from quality import check, file_id, flag, read, result, write
from sheets import fold_fade

LEAST, MOST = 1.0, 60.0  # degrees
GOES_ON = 10.0  # degrees at the drawn end of a line that is said to die out there
CLOSE = 18.0  # mm. Two lines nearer than that have no metal between them whose light one could read
REACH_SHARE = .8  # leave a margin before the next line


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
    sign = np.sign(np.median(v)) or np.sign(v.sum()) or 1.0  # a hollow may taper to zero over most of the run
    return [round(float(sign * np.clip(t * sign, 0, MOST)), 1) + 0.0 for t in k @ v], sign


def distinct(requested, cams, images, at):
    """One vote per image and camera centre, even when files have aliases."""
    keys, poses, unique = set(), [], []
    for v in dict.fromkeys(requested):
        if v not in cams or v not in images:
            continue
        p = (at / images[v]).resolve(strict=True)
        eye = np.asarray(cams[v]["matrix_world"], float)[:3, 3]
        stamp = file_id(p)
        if stamp in keys or any(np.linalg.norm(eye - c) < .01 for c in poses):
            continue
        keys.add(stamp)
        poses.append(eye)
        unique.append(v)
    return unique


def opinion(row, sign):
    """Require overlapping, independently lit profiles. A taper may run to zero.
    A sign change along the run needs separate, artist-named lines."""
    if row["crowded"]:
        return "nearby fold"
    strong, agreed = 0, 0
    for p in row["pieces"]:
        votes = {}
        for view, evidence in p.get("views", {}).items():
            target = evidence.get("model_deg", p["model_deg"]) + evidence["lacks_deg"]
            if abs(target) >= max(1.5, 2 * evidence["unsure_deg"]):
                votes[view] = 1 if target > 0 else -1
        proposed = believed(p)
        if proposed * sign <= -1.5 or any(value != sign for value in votes.values()):
            return "inconsistent direction or step too large"
        pairs = p.get("view_pairs")
        supported = p["photos"] >= 2 and len(votes) >= 2 and (
            pairs is None or any(a in votes and b in votes for a, b in pairs)
        )
        if p["model_deg"] * sign <= -1.5 and not supported:
            return "local reversal without two-view support"
        if abs(proposed) >= 1.5:
            strong += 1
            agreed += int(supported)
    if not agreed or 2 * agreed < strong:
        return "insufficient two-view support"
    return ""


def propose(rows, plan, issues):
    """Keep signed readings in turns.json and pair each plan magnitude with its direction."""
    from live import folded
    from turn_profile import degrees

    folds = plan.get("folds") or {}
    actual = folded(folds, [r["line"] for r in rows])
    for r in rows:
        n = r["line"]
        old = actual.get(n, {})
        signed = degrees(old, n) if "turn_kind" not in old else None
        r.pop("held", None)
        r["turn_deg"], sign = along(r)
        r["kind"] = "ridge" if sign > 0 else "hollow"
        fade = np.atleast_1d(old.get("fade_mm") or 0).astype(float)
        fade = np.where(fade < 0.5 * r["mm"] / max(len(r["turn_deg"]) - 1, 1), 0, fade)  # shorter than half the step between two entries of the list: that is the rounding of its end
        if (fade > 0).any():  # a list is taken as it stands, so where the plan lets the line die out the list has to say so
            for end, f in ((0, fade[0]), (-1, fade[-1])):
                if f > 0 and abs(r["turn_deg"][end]) > GOES_ON:
                    flag(issues, "CREASE_GOES_ON", n, f"The plan lets this line die out at its {'end' if end else 'start'}, but the photos still show {abs(r['turn_deg'][end]):.0f} degrees there. It is drawn too short: carry it on to where the light no longer breaks", "REVIEW")
            x = np.linspace(0, r["mm"], len(r["turn_deg"]))
            r["turn_deg"] = [round(float(t), 1) + 0.0 for t in np.array(r["turn_deg"]) * fold_fade(x, fade if len(fade) == 2 else np.repeat(fade, 2))]
        reason = opinion(r, sign)
        if old.get("step_mm"):
            reason = "preserve step"
        elif ((signed is not None and (signed * sign < 0).any()) or
              old.get("turn_kind", "auto") not in ("auto", r["kind"])):
            reason = "preserve explicit opposite direction"
        elif not reason and np.abs(r["turn_deg"]).max() < LEAST:
            reason = "turn too small after smoothing"
        if reason:
            r["held"] = reason
            flag(issues, "TURN_HELD", n, "Keep the existing fold and inspect its transverse section. " + reason, "REVIEW")
            continue
        # folded() uses the last matching glob. A measured name is always literal.
        key = escape(n)
        folds.pop(key, None)
        folds[key] = dict(old, turn_deg=[abs(t) for t in r["turn_deg"]], turn_kind=r["kind"])
        plan["folds"] = folds


def clearance(lines, want):
    """Distance to other real lines, even unselected ones, away from the end junctions."""
    bounds = {n: (P.min(0), P.max(0)) for n, P in lines.items() if len(P) > 1}
    limit = bite.REACH / REACH_SHARE
    beside = {}
    for n in want:
        p, _, at, length = bite.stations(lines[n])
        middle = p[(at >= length / 8) & (at <= length * 7 / 8)]
        lo, hi = middle.min(0) - limit, middle.max(0) + limit
        near = np.full(len(middle), limit)
        for k, (a, b) in bounds.items():
            if k != n and (a <= hi).all() and (b >= lo).all():
                # Control points on parallel lines need not be at matching stations.
                near = np.minimum(near, law.foot(middle, lines[k])[0])
        beside[n] = float(np.percentile(near, 35))
    return beside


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
    names = distinct(spec.get("views") or images, cams, images, at)
    check(len(names) >= 2, "strength needs two different photos with distinct solved camera centres")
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
    want = [n for n in (dict.fromkeys(made) if not spec.get("lines") else lines) if n in lines and (not spec.get("lines") or any(fnmatchcase(n, k) for k in spec["lines"]))]
    check(want, "strength: no character line to judge. Name them in lines")
    piece = float(spec.get("piece_mm", 110))
    check(np.isfinite(piece) and piece > 0, "piece_mm must be positive")
    beside = clearance(lines, want)
    reaches = {n: float(np.clip(REACH_SHARE * d, 14.0, bite.REACH)) for n, d in beside.items()}
    measured = bite.measure(eyes, {n: [lines[n]] for n in want}, X, N, vert, paint, want, piece, reaches, by_view=True)
    rows = [r for r in measured if r["photos"] and r.get("pieces")]
    dst.mkdir(parents=True, exist_ok=True)
    issues = []
    for n in sorted(set(want) - {r["line"] for r in rows}):
        flag(issues, "TURN_UNSEEN", n, "No usable profile. Check occlusion, lighting and camera registration.", "REVIEW")
    for r in rows:
        r["model"] = [abs(p["model_deg"]) for p in r["pieces"]]
        r["reach_mm"] = round(reaches[r["line"]], 1)
        r["crowded"] = bool(beside[r["line"]] < CLOSE)  # its light mixes with that of the line beside it. Judge such a pair by eye, in zoom
    plan = read((base / spec["plan"]).resolve(strict=True)) if spec.get("plan") else {}
    propose(rows, plan, issues)
    write(dst / "turns.json", rows)
    if spec.get("plan"):
        from adjust import rebased

        write(dst / "live.json", rebased(plan, (base / spec["plan"]).resolve().parent, dst))
    weak = sorted((r for r in rows if not r.get("held")), key=lambda r: -max(abs(believed(p)) - abs(p["model_deg"]) for p in r["pieces"]))
    data = dict(status=result(issues), issues=issues, brief=dict(lines=len(rows), photos=len(names), proposed=len(weak),
                too_weak=[dict(line=r["line"], kind=r["kind"], has_deg=round(float(np.median(r["model"])), 1), wants_deg=r["turn_deg"]) for r in weak[:12]],
                judge_by_eye=[i["where"] for i in issues], next="Review ambiguous sections. Check the signed result on the finished mesh."))
    write(dst / "report.json", data)
    return data
