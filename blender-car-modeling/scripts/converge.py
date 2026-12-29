"""Measure, mend, build again, measure again, until nothing gets better. What an agent would do by hand between two bodies, without waiting to be asked.

converge.json: {"plan": "live.json", "cameras": "request.json", "images": "request.json"}. If wanted rounds (4), minutes (240), body (a finished body of this plan, so the first
build is saved), from (the folder of an earlier run: goes on from its best body, also where that run was cut off), moves, pull, strength, witness (more keys for these tools), pictures (false leaves them out), views (which photos to show at the end), paint (colour of the paint in the pictures).

Every round goes on from the best body so far. A move is tried: pull brings lines, corners, cameras and outlines to where the photos saw them, strength gives every character line
the turn its light asks for, squares lays every part anew whose metal folded or waved, lay (2) times in other sizes, and gives each part the net on which it came out calmest. The new body is measured with the same tools, and it stays only if it is better as a whole: a line that came nearer is not bought with a wobbly sheet or
a door that no longer opens. Where photos that had no say do not fit better after a pull,
the lines stay and only the outlines go on to the sheets. A plan that does not build is tried again half the way. Leaves best/ (plan, cameras, folder of the body), report.json with every number of every round, and
pictures of first and best beside the photos"""

from collections import defaultdict
from glob import escape
import math
import os
import shutil
import time
from pathlib import Path

import edit
import numpy as np
from quality import check, file_id, flag, read, result, write

MOVES = [["pull", "strength"], ["pull"], ["strength"], ["squares"]]
FACES = ("SHEET_HOLLOW", "SHEET_WAVY", "SHEET_BLOTCHED", "SHEET_NICKED", "SHEET_CRUMPLED", "NET_FOLDED", "LIP_NIBBLED")
LOCAL = FACES + ("SHEET_CROSS", "TURN_REVERSED", "TURN_HELD", "TURN_UNSEEN", "GAP_NOT_CUT", "LINE_LOST", "CREASE_ELSEWHERE",
                 "CANNOT_OPEN", "HINGE_UNTESTED", "OPENS_TIGHT")
GAIN = 0.97  # a round has to take away 3 percent of what is wrong
SCALE = dict(joints_mm=1.5, joints_far_mm=6.0, outline_mm=3.0, outline_far_mm=9.0, crease_deg=6.0, edges_mm=3.0, edges_far_mm=12.0, creases_mm=6.0, lines_avg_mm=3.0)  # what each of them may be on a good first body: there each counts one


def loss(m):
    """One number for a body, and the parts it is made of. Lines, outline and creases count by how far they are off, a bad face like a few mm of line"""
    parts = {k: m[k] / s for k, s in SCALE.items() if m.get(k) is not None}
    return float(np.mean(list(parts.values()))) + 0.04 * m["bad_faces"] if parts else 9.9


class _Readings(dict):
    """Keep the inputs to the score in memory. Only the summary goes in rounds.json."""

    def __init__(self):
        super().__init__()
        self.samples = {}
        self.checks = set()
        self.photos = {}
        self.problems = []


def _place(issue):
    point = issue.get("at_mm", issue.get("xyz_mm"))
    if point is None:
        return None
    point = np.asarray(point, float)
    return point if point.shape == (3,) and np.isfinite(point).all() else None


def _new_problems(new, old, near=60.0):
    """Match each defect once, on the same part and within the local repair radius."""
    previous = defaultdict(list)
    for row in old:
        previous[row["code"], row.get("where")].append(row)
    for row in sorted(new, key=lambda r: r["severity"] != "FAIL"):
        group = previous[row["code"], row.get("where")]
        x = _place(row)
        choices = []
        for i, was in enumerate(group):
            if row["severity"] == "FAIL" and was["severity"] != "FAIL":
                continue
            y = _place(was)
            if x is None and y is None:
                choices.append((0, i))
            elif x is not None and y is not None:
                distance = np.linalg.norm(x - y)
                if distance < near:
                    choices.append((distance, i))
        if choices:
            group.pop(min(choices)[1])
        else:
            yield row


def judge(new, old):
    """Is this body better? -> yes or no, and why"""
    keys = [k for k in SCALE if old.get(k) is not None]
    if not keys:
        return False, "no measurements to compare with the proposed body"
    for m in (new, old):
        if m.get("opens") is not None and type(m["opens"]) is not bool:
            return False, "invalid opening check"
        for k in ("fails", "bad_faces", "joints_seen", *SCALE):
            v = m.get(k)
            if v is None and k not in ("fails", "bad_faces"):
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not math.isfinite(v) or v < 0:
                return False, f"invalid measurement: {k}"
    lost = [k for k in keys if new.get(k) is None]
    if new.get("joints_seen", 0) < old.get("joints_seen", 0):
        lost.append("joints_seen")
    if lost or (old.get("opens") is not None and new.get("opens") is None):
        return False, "measurement missing in the proposed body: " + ", ".join(lost or ["opens"])
    if new["fails"] > old["fails"]:
        return False, f"{new['fails'] - old['fails']} more rules are broken"
    if new.get("opens") is False and old.get("opens") is not False:
        return False, "a door, the hood or the tailgate no longer opens"
    if new["bad_faces"] > old["bad_faces"] + 1:
        return False, f"{new['bad_faces']} bad faces instead of {old['bad_faces']}"
    # Newly visible lines do not get a vote on how much the original ones improved.
    if isinstance(old, _Readings):
        if not isinstance(new, _Readings):
            return False, "missing individual measurements"
        missing = (old.checks - new.checks) | (old.samples.keys() - new.samples.keys())
        if missing:
            return False, "measurement missing in the proposed body: " + str(min(missing, key=str))
        for key, photos in old.photos.items():
            if new.photos.get(key, 0) < photos:
                return False, f"fewer supporting photos for {key}"
        problem = next(_new_problems(new.problems, old.problems), None)
        if problem:
            return False, f"new {problem['code']} at {problem.get('where', 'unknown')}"
        matched = {}
        for k, (before, weight) in old.samples.items():
            after = new.samples[k][0]
            if after - before > SCALE[k[0]]:
                return False, f"{k[0]} on {k[1]} worsened from {before:.2f} to {after:.2f}"
            matched[k] = after, weight
        comparable = _scores(matched)
    else:
        comparable = {k: new[k] for k in keys}
        for k in keys:
            if new[k] - old[k] > SCALE[k]:
                return False, f"{k} worsened from {old[k]:.2f} to {new[k]:.2f}"
    a, b = max(loss(new), loss(dict(comparable, bad_faces=new["bad_faces"]))), loss(old)
    if a >= b or a > GAIN * b:
        return False, f"all in all {b:.2f} became {a:.2f}, that is no gain"
    return True, f"all in all {b:.2f} became {a:.2f}"


def sore(new, old, near=60.0):
    """Where the new body broke that the old one was whole. Broken rules first; only without any the faces that are merely suspect"""
    rows = [[i for i in read(body / "report.json")["issues"] if i["severity"] == "FAIL" or i["code"] in FACES] for body in (new, old)]
    failed, faces = [], []
    for issue in _new_problems(*rows, near):
        point = _place(issue)
        if point is not None:
            (failed if issue["severity"] == "FAIL" else faces).append(point)
    return failed or faces


def _copy_turns(plan, source, names, *, restore=False):
    """Transfer each effective turn as a unit, without editing a shared wildcard."""
    if not names:
        return
    from live import folded

    current = folded(plan.get("folds") or {}, names)
    chosen = folded(source.get("folds") or {}, names)
    fields = ("turn_deg", "turn_kind")
    for n in sorted(names):
        dst, src = current.get(n, {}), chosen.get(n, {})
        if not restore and ("turn_deg" not in src or dst.get("step_mm")):
            continue
        if all(dst.get(k) == src.get(k) for k in fields):
            continue
        rule = {k: v for k, v in dst.items() if k not in fields}
        rule.update({k: src[k] for k in fields if k in src})
        if not plan.get("folds"):
            plan["folds"] = {}
        # Fold keys are patterns. A literal name like Edge* must not replace the wildcard.
        key = escape(n)
        plan["folds"].pop(key, None)  # the last matching pattern wins
        plan["folds"][key] = rule


def soothe(new, old, spots, dst, inner=110.0, outer=400.0):
    """The better lines everywhere but where the metal broke. There they stay as they were on the body that was whole, and in between one goes over into the other.
    Creases near such a place keep the turn they had. new, old: plans with the same lines. -> the plan"""
    from adjust import rebased

    plans = [read(p) for p in (new, old)]
    check(all(isinstance(p.get("lines"), str) for p in plans), "local repair needs both drawings")
    drawn = [read((p.parent / q["lines"]).resolve(strict=True)) for p, q in zip((new, old), plans)]
    spots = np.asarray(spots, float)

    def share(X):
        """How much of the way a point goes"""
        d = np.linalg.norm(X[:, None] * [1, -1, 1] - spots[None], axis=2).min(1)
        d = np.minimum(d, np.linalg.norm(X[:, None] - spots[None], axis=2).min(1))
        x = np.clip((d - inner) / (outer - inner), 0, 1)
        return (x * x * (3 - 2 * x))[:, None]

    lines, near = {}, set()
    for n, X in drawn[0].items():
        X = np.asarray(X, float)
        if n in drawn[1] and len(X) > 1:
            Y, s = np.asarray(drawn[1][n], float), edit.measure(X)
            t = edit.measure(Y)
            Y = np.stack([np.interp(s / max(s[-1], 1e-9), t / max(t[-1], 1e-9), c) for c in Y.T], 1)
            w = share(Y)
            X = Y + w * (X - Y)
            if w.min() < 0.5:
                near.add(n)
        lines[n] = X.round(3).tolist()
    plan = rebased(plans[0], new.parent, dst)
    for k, X in plan.get("nodes", {}).items():
        Y = plans[1].get("nodes", {}).get(k)
        if not isinstance(X, str) and Y is not None and not isinstance(Y, str):
            Y = np.asarray(Y, float)
            plan["nodes"][k] = (Y + share(Y[None])[0] * (np.asarray(X, float) - Y)).round(3).tolist()
    _copy_turns(plan, plans[1], near, restore=True)
    fresh = []
    for n, how in (plan.get("ridges") or {}).items():  # a crown that was moved is as much a line as any other: the roof stayed broken because only its borders came back
        was = (plans[1].get("ridges") or {}).get(n)
        X = np.asarray(how["points_mm"], float)
        if was and len(was["points_mm"]) > 1:
            Y, s = np.asarray(was["points_mm"], float), edit.measure(X)
            t = edit.measure(Y)
            Y = np.stack([np.interp(s / max(s[-1], 1e-9), t / max(t[-1], 1e-9), c) for c in Y.T], 1)
            plan["ridges"][n] = {**how, "points_mm": (Y + share(Y) * (X - Y)).round(1).tolist()}
        elif share(X).min() < 0.5:  # laid in this round, and it broke
            fresh.append(n)
    for n in fresh:
        plan["ridges"].pop(n)
    rims = [(p.get("surface") or {}).get("rim") if isinstance(p.get("surface"), dict) else None for p in plans]
    if any(rims):  # what the outlines said to the sheets there is what they had been told before
        far = lambda f: share(np.array([f["at"]], float))[0, 0] >= 0.5
        rows = [read((p.parent / r).resolve(strict=True)) if isinstance(r, str) else [] for p, r in zip((new, old), rims)]
        write(dst / "rim.json", [f for f in rows[0] if far(f)] + [f for f in rows[1] if not far(f)])
        if not isinstance(plan.get("surface"), dict):
            plan["surface"] = {}
        plan["surface"]["rim"] = "rim.json"
    write(dst / "lines.json", lines)
    plan["lines"] = "lines.json"
    write(dst / "live.json", plan)
    return dst / "live.json"


def said_of(row):
    """How far one line lies beside what the photos show, mm. None where they say nothing clear"""
    if row.get("planned_mm"):
        return row.get("off_mm") if row.get("photos") and row.get("says") == "joint" else None
    crease = [abs(x) for x in row.get("crease_mm") or [] if x is not None]
    return float(np.mean(crease)) if crease else row.get("edge_mm")


def won(new, old, spots=(), least=0.7, near=60.0):
    """The lines that came nearer to the photos on the new body, and by how much. One that runs through a place where the metal broke has not won"""
    rows = [{r["line"]: r for r in read(b["witness"] / "report.json")["lines"]} for b in (new, old)]
    plan = read(new["plan"])
    drawn = read((new["plan"].parent / plan["lines"]).resolve(strict=True)) if isinstance(plan.get("lines"), str) else {}
    # A missing or reclassified joint still holds its old corner in a sifted plan.
    out, asked = {}, {n for n, row in rows[1].items() if said_of(row) is not None}
    for n in rows[0].keys() & rows[1].keys() & drawn.keys():
        a, b = said_of(rows[0][n]), said_of(rows[1][n])
        if a is None or b is None or bool(rows[0][n].get("planned_mm")) != bool(rows[1][n].get("planned_mm")):
            continue
        stations = [{i for i, v in enumerate(table[n].get("crease_mm") or []) if v is not None} for table in rows]
        if stations[0] != stations[1]:
            continue
        asked.add(n)
        X = np.abs(np.asarray(drawn[n], float) * [0, 1, 0]) + np.asarray(drawn[n], float) * [1, 0, 1]
        if b - a >= least and not any(np.linalg.norm(X - np.abs(np.asarray(p, float) * [0, 1, 0]) - np.asarray(p, float) * [1, 0, 1], axis=1).min() < near for p in spots):
            out[n] = b - a
    return out, asked


def calmer(new, old):
    """Sift turns on the same supported sections and original weights as judge()."""
    now, was = new["is"], old["is"]
    lost = {k[1] for k in was.checks - now.checks if k[0] in ("turn", "turn_pair")}
    gain, weights = defaultdict(float), defaultdict(float)
    for key, (before, weight) in was.samples.items():
        metric, line, _ = key
        if metric != "crease_deg":
            continue
        if key not in now.samples or now.photos[key] < was.photos[key]:
            lost.add(line)
            continue
        gain[line] += (before - now.samples[key][0]) * weight
        weights[line] += weight
    return {n for n in gain if n not in lost and gain[n] > 1.5 * weights[n]}


def crowns(new, old):
    """New ridges, and those that were moved, that did what they were laid for: what stood out of their panel stands out less by a third"""
    a, b = (read(x["plan"]).get("ridges") or {} for x in (new, old))
    far = [[(abs(x["mm"]) * x["length_mm"], {str(o) for o in x["owner"]}) for x in read(q["witness"] / "report.json").get("stands") or []] for q in (new, old)]
    out = {}
    for n, how in a.items():
        if how == b.get(n):
            continue
        now, was = (sum(m for m, own in rows if own & {how["panel"], f"{how['panel']}_{n}"}) for rows in far)
        if now < 0.67 * was:
            out[n] = how
    return out


def bowls(new, old):
    """Panels that were told to bend one way, and in which less of a hollow is left than before"""
    left = []
    for b in (new, old):
        wide = {}
        for d in read(b["witness"] / "report.json").get("dents") or []:
            wide[d["panel"]] = wide.get(d["panel"], 0) + d["wide_mm"]
        left.append(wide)
    surface = [read(b["plan"]).get("surface") for b in (new, old)]
    told = [set((s if isinstance(s, dict) else {}).get("bowls") or ()) for s in surface]
    return sorted(told[1] | {p for p in told[0] if left[0].get(p, 0) < left[1].get(p, 0)})


def sifted(new, old, lines, asked, turns, dst, reach=120.0, ridges=None, one_way=None):
    """The plan of the body that stood, with nothing new in it but the lines that came nearer. Where such a line meets one that stays, it comes back to the old corner within `reach` mm,
    and a line nobody measured follows a corner that moved. new, old: files of plans. -> the plan"""
    from adjust import rebased

    plans = [read(p) for p in (new, old)]
    check(all(isinstance(p.get("lines"), str) for p in plans), "sifting needs both drawings")
    drawn = [{n: np.asarray(X, float) for n, X in read((p.parent / q["lines"]).resolve(strict=True)).items()} for p, q in zip((new, old), plans)]
    meet = {}

    def walk(x):
        for y in x if isinstance(x, list) else ():
            walk(y)
        if isinstance(x, str) and ":" in x:
            n, ends = x.split(":", 1)
            for k in ends.split(">"):
                meet.setdefault(k.strip(), set()).add(n.strip())

    walk(list(plans[1].get("panels", {}).values()))
    spots = {}  # corner: where it lies now, and whether that is new
    for k, was in plans[1].get("nodes", {}).items():
        now = plans[0].get("nodes", {}).get(k)
        if isinstance(was, str) or now is None or isinstance(now, str):
            continue
        here = [n for n in meet.get(k, ()) if n in asked]
        spots[k] = (np.asarray(now, float), np.asarray(was, float), bool(here) and all(n in lines for n in here))
    out = {}
    for n, Y in drawn[1].items():
        X = drawn[0].get(n)
        corners = [spots[k] for k, ns in meet.items() if n in ns and k in spots]
        if X is None or len(X) < 2 or (n not in lines and not any(c[2] for c in corners)):
            out[n] = Y.round(3).tolist()
            continue
        s, t = edit.measure(X), edit.measure(Y)
        Y = np.stack([np.interp(s / max(s[-1], 1e-9), t / max(t[-1], 1e-9), c) for c in Y.T], 1)
        base = 1.0 if n in lines else 0.0
        w = np.full(len(X), base)
        for now, was, is_new in corners:
            if is_new != bool(base):
                i = np.linalg.norm(X - now, axis=1).argmin()
                x = np.clip(np.abs(s - s[i]) / reach, 0, 1)
                x = x * x * (3 - 2 * x)
                w = np.minimum(w, x) if base else np.maximum(w, 1 - x)
        out[n] = (Y + w[:, None] * (X - Y)).round(3).tolist()
    plan = rebased(plans[1], old.parent, dst)
    plan["nodes"] = {k: (spots[k][0] if spots[k][2] else spots[k][1]).round(3).tolist() if k in spots else v for k, v in plan.get("nodes", {}).items()}
    _copy_turns(plan, plans[0], turns)
    if ridges:
        plan["ridges"] = {**(plan.get("ridges") or {}), **ridges}
    if one_way and isinstance(plan.get("surface"), dict):
        plan["surface"]["bowls"] = one_way
    write(dst / "lines.json", out)
    plan["lines"] = "lines.json"
    write(dst / "live.json", plan)
    return dst / "live.json"


def _scores(samples):
    """v2.30 loss inputs. Each soft crease counts once regardless of its length."""
    by, along = defaultdict(list), defaultdict(list)
    for (metric, name, _), (value, weight) in samples.items():
        if metric == "creases_mm":
            along[name].append(value)
        else:
            by[metric].append((value, weight) if metric == "crease_deg" else value)
    joints, edges, rim = by["joints_mm"], by["edges_mm"], by["outline_mm"]
    creases = [float(np.mean(values)) for values in along.values()]
    out = dict(
        joints_mm=float(np.median(joints)) if joints else None,
        joints_far_mm=float(np.percentile(joints, 90)) if joints else None,
        joints_seen=len(joints),
        edges_mm=float(np.median(edges)) if edges else None,
        edges_far_mm=float(np.percentile(edges, 90)) if edges else None,
        creases_mm=float(np.mean(np.minimum(creases, 15))) if creases else None,
        outline_mm=float(np.median(np.abs(rim))) if rim else None,
        outline_far_mm=float(np.percentile(np.abs(rim), 90)) if rim else None,
        lines_avg_mm=float(np.mean(np.minimum([*joints, *edges, *creases], 12))) if joints or edges or creases else None,  # a median does not hear of one door gap that came 6 mm nearer
    )
    if by["crease_deg"]:
        d, w = np.array(by["crease_deg"]).T
        i = d.argsort()
        out["crease_deg"] = float(d[i][np.searchsorted(np.cumsum(w[i]), 0.5 * w.sum())])
    return {k: round(v, 2) if isinstance(v, float) else v for k, v in out.items()}


def measured(body, seen, strong=None, room=None, *, piece_mm=110):
    """Keep the line, station, photo and opening identities behind each summary."""
    live, said = read(body / "report.json"), read(seen / "report.json")
    check(isinstance(said.get("lines"), list), "witness line observations missing")
    asked = said.get("asked", {})
    if asked.get("body"):
        check(Path(asked["body"]).resolve() == body.resolve(), "witness measured a different body")
    reports = [live, said]
    out = _Readings()
    count = defaultdict(int)

    def sample(metric, name, value, station=None, weight=1.0, photos=None):
        if value is None:
            return
        if station is None:
            station = count[metric, name]
            count[metric, name] += 1
        check(math.isfinite(value) and math.isfinite(weight) and weight > 0, f"invalid {metric} on {name}")
        out.samples[metric, name, station] = abs(value), weight
        if photos is not None:
            out.photos[metric, name, station] = photos

    for j, r in enumerate(said["lines"]):
        n = r.get("line", j)
        before = len(out.samples)
        if r.get("planned_mm"):
            if r["photos"] and r["says"] == "joint":
                sample("joints_mm", n, r["off_mm"], photos=r["photos"])
        else:
            sample("edges_mm", n, r.get("edge_mm"))
        for i, value in enumerate(r.get("crease_mm") or []):
            sample("creases_mm", n, value, i)
        if len(out.samples) > before:
            out.checks.update(("line", n, q["photo"], q.get("side")) for q in r.get("rows", []) if "photo" in q)
    for i, r in enumerate(said.get("outline", [])):
        sample("outline_mm", r.get("photo", i), r.get("off_mm"))
    out.checks.update(("photo", v) for v in asked.get("images", {}))
    if strong:
        out.checks.add(("report", "strength"))
        report = read(strong / "report.json") if (strong / "report.json").is_file() else {}
        reports.append(report)
        held = {i.get("where") for i in report.get("issues", []) if i["code"] in ("TURN_HELD", "TURN_UNSEEN")}
        piece_mm = float(piece_mm)
        check(math.isfinite(piece_mm) and piece_mm > 0, "piece_mm must be positive")
        for r in read(strong / "turns.json"):
            n = r["line"]
            if n in held:
                continue
            if r.get("held") or r["crowded"]:
                flag(out.problems, "TURN_HELD", n, r.get("held") or "nearby fold", "REVIEW")
                continue
            before = len(out.samples)
            for i, p in enumerate(r["pieces"]):
                if p["photos"] < 2:
                    continue
                views = p.get("views", {})
                pairs = {tuple(sorted((a, b))) for a, b in p.get("view_pairs") or [] if a != b and a in views and b in views}
                if "view_pairs" in p and not pairs:  # older reports have only photo counts
                    continue
                # bite omits unseen sections and centres the last one on its clipped span.
                section = math.floor(p["at_mm"] / piece_mm) if "at_mm" in p else i
                check(("crease_deg", n, section) not in out.samples, f"duplicate strength section on {n}")
                sample("crease_deg", n, p["lacks_deg"], section, 1 / max(p["unsure_deg"], 1.0), p["photos"])
                out.checks.update(("turn", n, section, v) for v in views)
                out.checks.update(("turn_pair", n, section, *pair) for pair in pairs)
            if len(out.samples) == before:
                flag(out.problems, "TURN_HELD", n, "No independent section to compare.", "REVIEW")
    if room:
        out.checks.add(("report", "structure"))
        structure = read(room / "report.json")
        reports.append(structure)
        out.checks.update(("opening", n) for n in structure.get("opens", {}))
        codes = {i["code"] for i in structure["issues"]}
        out["opens"] = "CANNOT_OPEN" not in codes
        if out["opens"] and ("HINGE_UNTESTED" in codes or structure.get("opens") == {}):
            out["opens"] = None
    out.update(_scores(out.samples))
    out["bad_faces"] = sum(i["code"] in FACES for i in live["issues"])
    out["fails"] = 0
    for report in reports:
        check(report.get("status") != "ERROR", "cannot score a broken report")
        issues = report.get("issues", [])
        failures = sum(i["severity"] == "FAIL" for i in issues)
        check(report.get("status") != "FAIL" or failures, "failed report has no blocking issue")
        out["fails"] += failures
        out.problems.extend(i for i in issues if i["severity"] == "FAIL" or i["code"] in LOCAL)
    return out


def _plan_files(path):
    """Inputs opened by live.prepare and pull, relative to the retained plan."""
    plan, base = read(path), path.parent
    yield path
    for key in ("lines", "cameras", "held", "design"):
        if isinstance(plan.get(key), str):
            yield base / plan[key]
    if plan.get("layout"):
        layout = base / plan["layout"]
        if not layout.is_file():
            layout = Path(__file__).resolve().parents[1] / "references/layouts" / (plan["layout"].removesuffix(".json") + ".json")
        yield layout
    for key in ("details", "net"):
        names = plan.get(key) or []
        for name in [names] if isinstance(names, str) else names:
            if not isinstance(name, str):
                continue
            source = (base / name).resolve(strict=True)
            if key == "net" and source.is_file():
                yield source
                continue
            yield source if key == "details" else source / "net.npz"
            report = (source.parent if key == "details" else source) / "report.json"
            if report.is_file():
                yield report
    if plan.get("project_gaps"):
        yield base / plan["project_gaps"]["master"] / "skin.npz"
    surface = plan.get("surface")
    if isinstance(surface, dict):
        for key in ("certain", "metal", "rim"):
            if isinstance(surface.get(key), str):
                yield base / surface[key]
    paint = plan.get("paint") or {}
    if paint.get("cameras"):
        yield base / paint["cameras"]
    images, folder = paint.get("images", {}), base
    if isinstance(images, str):
        request = (base / images).resolve(strict=True)
        yield request
        folder, data = request.parent, read(request)
        images = data.get("images", data)
    yield from (folder / name for name in images.values())
    if isinstance(paint.get("hold_out"), dict):
        yield from (base / name for name in paint["hold_out"].values())
    yield from (base / row["image"] for row in (paint.get("drawings") or {}).values())


def run(src, dst, tool):
    """tool(action, spec, folder): one command of this skill, its report comes back. Raises where it breaks"""
    spec, base, t0 = read(src), src.parent, time.monotonic()
    ok = {"plan", "cameras", "images", "rounds", "minutes", "body", "from", "moves", "pull", "strength", "witness", "pictures", "views", "paint", "ridges", "lay"}
    check(not set(spec) - ok and ({"plan", "cameras", "images"} <= set(spec) or {"from", "images"} <= set(spec)), "converge.json holds plan, cameras, images, and if needed rounds, minutes, body, from, moves, pull, strength, witness, pictures, views, paint, ridges")
    moves = spec.get("moves", MOVES)
    check(moves and all(isinstance(m, list) and m and set(m) <= {"pull", "strength", "squares"} for m in moves), 'converge: moves is a list of steps, each a list of "pull", "strength" and "squares"')
    check(isinstance(spec.get("lay", 2), int) and 1 <= spec.get("lay", 2) <= 6, "converge: lay from 1 to 6, how many nets the step squares tries")
    for key, reserved in (("witness", {"body", "images", "cameras", "model"}),
                          ("strength", {"body", "images", "cameras", "plan"}), ("pull", {"plan", "witness"})):
        options = spec.get(key, {})
        check(isinstance(options, dict) and reserved.isdisjoint(options), f"converge supplies the input files for {key}")
    there = lambda x: (base / x).resolve(strict=True)
    images, holder = spec["images"], base
    if isinstance(images, str):
        holder = there(images).parent
        images = read(there(images))
        images = images.get("images", images)
    images = {v: str((holder / f).resolve(strict=True)) for v, f in images.items()}
    minutes, rounds = spec.get("minutes", 240), spec.get("rounds", 4)
    check(type(rounds) is int and rounds >= 0, "rounds must be a nonnegative integer")
    check(type(minutes) in (int, float) and 0 <= minutes < float("inf"), "Use a nonnegative minute budget")
    limit = 60 * minutes
    # Never carry a digest cache across resumes. Accepted rounds often share large nets and photos.
    digests = {}

    def digest(path):
        path = Path(path)
        stat = path.stat()
        key = path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino
        if key not in digests:
            digests[key] = file_id(path)
        return digests[key]

    def sources(plan):
        return {str(p): digest(p) for p in (f.resolve(strict=True) for f in _plan_files(plan))}

    # Compare measurements made on the same photos and settings. Store no photo copies.
    evidence = dict(images={v: digest(f) for v, f in images.items()}, pictures=spec.get("pictures", True),
                    strength=spec.get("strength", {}), witness=spec.get("witness", {}),
                    measure_strength=any("strength" in move for move in moves), paint=spec.get("paint"))
    piece_mm = evidence["strength"].get("piece_mm", 110)
    table, issues, still, ridges = [], [], [], {}  # still: rounds in which the lines stayed and only the outlines went on to the sheets
    never = None

    def look(body, cams, folder):
        """Everything that is known about a body"""
        out, ask = dict(body=body, cams=cams, witness=folder / "witness"), {"body": str(body), "cameras": str(cams), "images": images}
        if spec.get("pictures", True):  # with them witness knows to a part of a mm where the model ends, and which edge belongs to a rail or a mirror
            tool("shots", {**ask, "whole": True, "samples": 4, **({"paint": spec["paint"]} if spec.get("paint") else {})}, folder / "pictures")
            ask["model"] = {v: str(folder / "pictures" / f"model-{v}.png") for v in read(folder / "pictures" / "shots.json")["cameras"]}
        tool("witness", {**ask, **spec.get("witness", {})}, out["witness"])
        if evidence["measure_strength"]:
            try:
                tool("strength", {"body": str(body), "cameras": str(cams), "images": images, **spec.get("strength", {})}, folder / "strength")
                out["strength"] = folder / "strength"
            except RuntimeError as error:  # no crease to judge is no reason to stop
                out["why_no_strength"] = str(error)[-200:]
        if (read(body / "report.json").get("structure") or {}).get("roles"):
            tool("structure", {"body": str(body)}, folder / "structure")
            out["structure"] = folder / "structure"
        out["is"] = measured(body, out["witness"], out.get("strength"), out.get("structure"), piece_mm=piece_mm)
        return out

    def note(name, did, now, kept, why):
        did = [("outline" if x == "pull" and name in still else x) for x in did] + [f"ridge {x}" for x in ridges.get(name, ())] if isinstance(did, list) else did
        table.append(dict(round=name, did=did, kept=kept, why=why, **(now or {}), loss=round(loss(now), 3) if now else None, minutes=round((time.monotonic() - t0) / 60, 1)))
        checkpoint("rounds.json", table)

    def checkpoint(name, record):
        path = dst / (name + ".new")
        write(path, record)
        path.replace(dst / name)

    def observations(b):
        """Bind the measurements to the body and reports, including the rendered witnesses."""
        inputs = {"body": ("report.json", "finished.npz", "lines.json", "gaps.json", "look.json", "laid.json", "used.json"),
                  "witness": ("report.json",), "strength": ("report.json", "turns.json"), "structure": ("report.json",)}
        files = [b[key] / name for key, names in inputs.items() if key in b for name in names]
        if evidence["pictures"]:
            pictures = b["witness"].parent / "pictures"
            files.extend([pictures / "shots.json", *pictures.glob("model-*.png")])
        return dict(evidence, cameras=digest(b["cams"]), camera_path=str(b["cams"]), image_paths=images,
                    artifacts={str(f): digest(f) for f in files if f.is_file()})

    def reusable(b, earlier):
        if "witness" not in b or (evidence["measure_strength"] and "strength" not in b):
            return None
        try:
            record = read(earlier / "observations.json")
        except (ValueError, OSError):  # interrupted, corrupt or pre-checkpoint run
            return None
        return record if record == observations(b) else None

    def version(plan, cameras):
        return sources(plan), digest(cameras)

    def unchanged(b):
        check(b["version"] == version(b["plan"], b["cams"])
              and all(digest(path) == evidence["images"][k] for k, path in images.items()),
              "converge: inputs changed during the build. Run again with the updated plan and references.")

    def build(plan, cams, folder):
        before = version(plan, cams)
        tool("live", plan, folder / "body")
        b = dict(look(folder / "body", cams, folder), plan=plan, version=before)
        unchanged(b)
        return b

    def keep(b, record=None):
        """Keep plan provenance with the body even if the observation record is lost."""
        paths = {k: str(b[k]) for k in ("body", "plan", "cams", "witness", "strength", "structure") if k in b}
        paths["plan_sources"] = b["version"][0]
        record = record or observations(b)
        unchanged(b)
        checkpoint("observations.json", record)
        checkpoint("best.json", paths)

    first = dst / "round0"
    first.mkdir()
    record, reason = None, "the start"
    if spec.get("from"):
        earlier = there(spec["from"])
        saved = read(earlier / "best.json")
        best = {k: Path(v) for k, v in saved.items() if k in ("body", "plan", "cams", "witness", "strength", "structure")}
        if spec.get("plan"):  # the lines as they were put right by hand since then
            best["plan"] = there(spec["plan"])
        if spec.get("cameras"):
            best["cams"] = there(spec["cameras"])
        check(all(k in best and best[k].exists() for k in ("plan", "body", "cams")) and (best["body"] / "report.json").is_file(),
              "converge: retained plan, body or cameras missing. Give plan, cameras and body instead")
        before = version(best["plan"], best["cams"])
        if before[0] != saved.get("plan_sources"):
            reason = "rebuilt the starting body: plan or sources changed or unverified"
            best["body"] = first / "body"
            tool("live", best["plan"], best["body"])
        else:
            record = reusable(best, earlier)
        if record:
            best["is"] = measured(best["body"], best["witness"], best.get("strength"), best.get("structure"), piece_mm=piece_mm)
        else:
            best = dict(look(best["body"], best["cams"], first), plan=best["plan"])
    else:
        plan, cams = there(spec["plan"]), there(spec["cameras"])
        before = version(plan, cams)
        if spec.get("body"):
            body = there(spec["body"])
            check((body / "finished.npz").exists() and (body / "report.json").exists(), "converge: body is the folder of a finished live body")
        else:
            body = first / "body"
            tool("live", plan, body)
        best = dict(look(body, cams, first), plan=plan)
    best["version"] = before
    start = best
    keep(best, record)
    note("0", "as it came", best["is"], True, reason)

    def propose(steps, folder, share):
        """The next plan from what the photos say about the best body"""
        nonlocal never
        now, eyes = best["plan"], best["cams"]
        if "pull" in steps:
            ask, where = {"plan": str(now), "witness": str(best["witness"]), **spec.get("pull", {})}, folder / "pull"
            ask["share"] = share * float(ask.get("share", 1))
            pulled = tool("pull", ask, where)
            unread = pulled.get("brief", {}).get("never_read")
            if unread is not None:
                rows = {x["line"]: x for x in unread}
                never = rows if never is None else {n: x for n, x in rows.items() if n in never}
            if any(i["code"] == "NO_HELD_VIEW" for i in pulled.get("issues", [])):
                flag(issues, "NO_HELD_VIEW", folder.name, "No independent pull comparison. Check a separate angle.", "REVIEW")
            if pulled["status"] == "FAIL":  # leave the lines alone and try only the outlines
                where = folder / "outline"
                fallback = tool("pull", {**ask, "stay": ["*"], "cameras_stay": True, "unseen": 0}, where)
                check(fallback["status"] != "FAIL", "outline-only pull also failed")
                still.append(folder.name[5:])
            now, eyes = where / "live.json", where / "cameras.json"
        if "strength" in steps:
            check("strength" in best, "no crease could be judged")
            tool("strength", {"body": str(best["body"]), "cameras": str(best["cams"]), "images": images, "plan": str(now), **spec.get("strength", {})}, folder / "turned")
            now = folder / "turned" / "live.json"
        if "squares" in steps:
            return relaid(now, folder), eyes
        return settled(crowned(now, folder) if "pull" in steps else now, folder), eyes

    def relaid(plan, folder):
        """The same lines and other squares. Every part whose metal folded or waved on all bodies so far gets a net of another size, a few times and without photos. In the end each part has the net on which it came out calmest"""
        check((best["body"] / "net.npz").exists(), "the best body kept no net")
        from adjust import rebased

        p = read(plan)
        before = [p["net"]] if isinstance(p.get("net"), str) else list(p.get("net") or ())
        nets = list(dict.fromkeys(str(x) for x in (best["body"].resolve(), *((plan.parent / x).resolve() for x in before))))

        def asked(name, **more):
            where = folder / name
            where.mkdir()
            out = {k: x for k, x in rebased(read(plan), plan.parent, where).items() if k != "anew"}
            write(where / "live.json", {**out, "net": [os.path.relpath(x, where).replace(os.sep, "/") for x in nets], **more})
            return where / "live.json"

        for k in range(spec.get("lay", 2)):
            if time.monotonic() - t0 >= limit:
                break
            said = tool("live", asked(f"lay{k + 1}", anew="hurt"), folder / f"lay{k + 1}" / "body")
            nets.insert(0, str((folder / f"lay{k + 1}" / "body").resolve()))
            if not any(i["code"] in FACES and i["severity"] == "FAIL" for i in said.get("issues", [])):
                break
        return asked("plan")

    def crowned(plan, folder):
        """A narrow panel that lies flat where the outlines of three photos show a crown gets a line along it"""
        if spec.get("ridges") is False:
            return plan
        from adjust import rebased
        from ridge import fitting, proposed

        p, stands = read(plan), read(best["witness"] / "report.json").get("stands") or []
        there_ = {h.get("panel") for h in (p.get("ridges") or {}).values()}
        lines = read((plan.parent / p["lines"]).resolve(strict=True)) if stands and isinstance(p.get("lines"), str) else {}
        more = {n: h for n, h in proposed(stands, p.get("panels") or {}, lines).items() if n not in lines and not any(h["panel"] == q or h["panel"].startswith(f"{q}_") for q in there_)} if lines else {}
        if not more:
            return plan
        out = folder / "crowned"
        out.mkdir()
        p = rebased(p, plan.parent, out)
        more = fitting(p, out, more)[0]  # the hand would try it, too, before it builds a whole car on it
        if not more:
            return plan
        write(out / "live.json", {**p, "ridges": {**(p.get("ridges") or {}), **more}})
        ridges[folder.name[5:]] = sorted(more)
        return out / "live.json"

    def settled(plan, folder):
        """The polygons of the best body stay, only the lines move: another count here or a cut corner there would break what was clean"""
        if not (best["body"] / "net.npz").exists() or not best["body"].exists():
            return plan
        out = folder / "plan"
        out.mkdir()
        from adjust import rebased

        p = rebased(read(plan), plan.parent, out)
        before = [p["net"]] if isinstance(p.get("net"), str) else list(p.get("net") or ())
        nets = list(dict.fromkeys(os.path.relpath(Path(x) if Path(x).is_absolute() else out / x, out).replace(os.sep, "/") for x in [str(best["body"].resolve()), *before]))
        gone = [os.path.relpath(x, out).replace(os.sep, "/") for x in let_go[-1:] if (x / "net.npz").exists() and x != best["body"]]  # and what folded in the last body that was let go has had its second chance
        write(out / "live.json", {**p, "net": [*nets[:3], *gone]})  # a part whose squares had folded there takes those of the body before
        return out / "live.json"

    turn, tried, let_go = 0, 0, []
    while turn < rounds and tried < len(moves):
        if time.monotonic() - t0 >= limit:
            break
        turn += 1
        steps, done = moves[tried], None
        for share in (1.0, 0.5):
            if share != 1.0 and time.monotonic() - t0 >= limit:
                break
            folder = dst / f"round{turn}{'' if share == 1 else '-half'}"
            folder.mkdir()
            try:
                plan, cams = propose(steps, folder, share)
                done = build(plan, cams, folder)
                break
            except (RuntimeError, ValueError, FileNotFoundError) as error:
                note(folder.name[5:], steps, None, False, "did not build: " + str(error)[-260:])
                if "pull" not in steps:
                    break
        good, why = judge(done["is"], best["is"]) if done else (False, "")
        if done:
            note(folder.name[5:], steps, done["is"], good, why)
            let_go += [] if good else [done["body"]]
        if done and not good and time.monotonic() - t0 < limit:  # not better as a whole, but some lines may have come nearer. They go into the plan that stood, the rest is let go
            gain, asked = won(done, best, sore(done["body"], best["body"]))
            turns, crown, flat, folder = calmer(done, best), crowns(done, best), bowls(done, best), dst / f"round{turn}-sifted"
            if (sum(gain.values()) >= 3.0 or len(turns) > 1 or crown or flat) and time.monotonic() - t0 < limit:
                folder.mkdir()
                try:
                    plan = settled(sifted(done["plan"], best["plan"], gain, asked, turns, folder, ridges=crown, one_way=flat), folder)
                    part = build(plan, best["cams"], folder)
                    ok, why = judge(part["is"], best["is"])
                    note(folder.name[5:], [*steps, "only " + ", ".join(sorted({*gain, *turns, *crown, *flat}))], part["is"], ok, why)
                    if ok or loss(part["is"]) < loss(done["is"]) and part["is"]["fails"] <= done["is"]["fails"]:
                        done, good = part, ok
                except (RuntimeError, ValueError, FileNotFoundError) as error:
                    note(folder.name[5:], steps, None, False, "did not build: " + str(error)[-260:])
        spots = []
        for again in range(2):  # better lines, but the metal broke in a few places: keep the lines there as they were, and the rest of the round is not lost
            if not done or good or time.monotonic() - t0 >= limit:
                break
            more = sore(done["body"], best["body"])
            for issue in _new_problems(done["is"].problems, best["is"].problems):
                if issue["code"] in ("CANNOT_OPEN", "OPENS_TIGHT") and (point := _place(issue)) is not None:
                    more.append(point)
            if not more or loss({**done["is"], "bad_faces": best["is"]["bad_faces"]}) > GAIN * loss(best["is"]):
                break
            spots, folder = spots + more, dst / f"round{turn}-mended{again or ''}"
            folder.mkdir()
            try:
                plan = soothe(done["plan"], best["plan"], spots, folder)
                done = build(plan, done["cams"], folder)
            except (RuntimeError, ValueError, FileNotFoundError) as error:
                note(folder.name[5:], steps, None, False, "did not build: " + str(error)[-260:])
                break
            good, why = judge(done["is"], best["is"])
            note(folder.name[5:], [*steps, f"{len(spots)} places left as they were"], done["is"], good, why)
        if good:
            best, tried = done, 0
            keep(best)
        else:
            tried += 1

    unchanged(best)
    out = dst / "best"
    out.mkdir()
    from adjust import rebased

    write(out / "live.json", rebased(read(best["plan"]), best["plan"].parent, out))
    shutil.copy(best["cams"], out / "cameras.json")
    if best is start and turn:
        flag(issues, "NOTHING_BETTER", "all rounds", "No improvement accepted. Inspect the reasons in rounds.json and review the feature locations.", "REVIEW")
    if best["is"]["fails"] or best["is"].get("opens") is False:
        flag(issues, "BEST_BLOCKED", "best", "The retained candidate still has blocking issues. Inspect the body, measurement and opening reports.", "FAIL")
    elif best["is"].problems and not issues:
        flag(issues, "BEST_UNRESOLVED", "best", "Review the remaining local issues in brief.left before continuing.", "REVIEW")
    if best.get("why_no_strength"):
        flag(issues, "STRENGTH_UNAVAILABLE", "best", best["why_no_strength"], "REVIEW")
    if not any(best["is"].get(k) is not None for k in SCALE):
        flag(issues, "NO_MEASUREMENTS", "best", "No comparable shape evidence. Check photo registration and visibility.", "REVIEW")
    if spec.get("pictures", True):
        of = lambda b: str(b["witness"].parent / "pictures")
        ask = {"images": images, "body": str(best["body"]), "cameras": str(best["cams"]), "pictures": of(best), "worst": str(best["witness"])}
        tool("shots", {**ask, **({"views": spec["views"]} if spec.get("views") else {}), **({"before": of(start)} if best is not start else {})}, dst / "pictures")
    said = read(best["witness"] / "report.json")
    pending = best["is"].problems + [i for i in said["issues"] if i["severity"] != "FAIL" and i["code"] not in LOCAL]
    pending.sort(key=lambda i: (i["severity"] != "FAIL", i["code"] not in ("LINE_LOST", "CREASE_ELSEWHERE", "HINGE_UNTESTED")))
    left = [dict(what=i["code"], where=i.get("where"), mm=i.get("mm")) for i in pending[:20]]
    report = dict(
        status=result(issues), issues=issues, rounds=table, best=dict(body=str(best["body"]), plan=str(out / "live.json"), cameras=str(out / "cameras.json"), witness=str(best["witness"])),
        brief=dict(first=start["is"], best=best["is"], rounds=[{k: r.get(k) for k in ("round", "did", "kept", "loss", "why")} for r in table], left=left, never_read=list((never or {}).values()), next="never_read first, and LINE_LOST and CREASE_ELSEWHERE in left: these lines stand where they were drawn, however many rounds run. Then open pictures/pairs.jpg and close.jpg. What the rounds could not mend is drawn wrong or not drawn: put it right in the lines and start converge again from best/live.json"),
    )  # fmt: skip
    brief = report["brief"]
    brief["finished"] = False
    brief["look_at"] = ["pictures/pairs.jpg", "pictures/close.jpg"] if spec.get("pictures", True) else ["rounds.json"]
    if not spec.get("pictures", True):
        brief["next"] = "Review rounds.json and the retained witness report. Inspect the next correction in best/live.json."
    unchanged(best)
    write(dst / "report.json", report)
    return report
