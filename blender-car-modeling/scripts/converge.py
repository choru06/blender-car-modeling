"""Measure, mend, build again, measure again, until nothing gets better. What an agent would do by hand between two bodies, without waiting to be asked.

converge.json: {"plan": "live.json", "cameras": "request.json", "images": "request.json"}. If wanted rounds (4), minutes (240), body (a finished body of this plan, so the first
build is saved), from (the folder of an earlier run: goes on from its best body, also where that run was cut off), moves, pull, strength, witness (more keys for these tools), pictures (false leaves them out), views (which photos to show at the end), paint (colour of the paint in the pictures).

Every round goes on from the best body so far. A move is tried: pull brings lines, corners, cameras and outlines to where the photos saw them, strength gives every character line
the turn its light asks for. The new body is measured with the same tools, and it stays only if it is better as a whole: a line that came nearer is not bought with a wobbly sheet or
a door that no longer opens. Where photos that had no say do not fit better after a pull,
the lines stay and only the outlines go on to the sheets. A plan that does not build is tried again half the way. Leaves best/ (plan, cameras, folder of the body), report.json with every number of every round, and
pictures of first and best beside the photos"""

import os
import shutil
import time
from pathlib import Path

import edit
import numpy as np
from quality import check, flag, read, result, write

MOVES = [["pull", "strength"], ["pull"], ["strength"]]
FACES = ("SHEET_HOLLOW", "SHEET_WAVY", "SHEET_BLOTCHED", "SHEET_NICKED", "NET_FOLDED", "LIP_NIBBLED")
GAIN = 0.97  # a round has to take away 3 percent of what is wrong
SCALE = dict(joints_mm=1.5, joints_far_mm=6.0, outline_mm=3.0, outline_far_mm=9.0, crease_deg=6.0, edges_mm=3.0, edges_far_mm=12.0, creases_mm=6.0, lines_avg_mm=3.0)  # what each of them may be on a good first body: there each counts one


def loss(m):
    """One number for a body, and the parts it is made of. Lines, outline and creases count by how far they are off, a bad face like a few mm of line"""
    parts = {k: m[k] / s for k, s in SCALE.items() if m.get(k) is not None}
    return float(np.mean(list(parts.values()))) + 0.04 * m["bad_faces"] if parts else 9.9


def judge(new, old):
    """Is this body better? -> yes or no, and why"""
    if new["fails"] > old["fails"]:
        return False, f"{new['fails'] - old['fails']} more rules are broken"
    if new.get("opens") is False and old.get("opens") is not False:
        return False, "a door, the hood or the tailgate no longer opens"
    if new["bad_faces"] > old["bad_faces"] + 1:
        return False, f"{new['bad_faces']} bad faces instead of {old['bad_faces']}"
    a, b = loss(new), loss(old)
    if a > GAIN * b:
        return False, f"all in all {b:.2f} became {a:.2f}, that is no gain"
    return True, f"all in all {b:.2f} became {a:.2f}"


def sore(new, old, near=60.0):
    """Where the new body broke that the old one was whole. Broken rules first; only without any the faces that are merely suspect"""
    rows = lambda body, bad: [(i["code"], np.asarray(i["at_mm"] if "at_mm" in i else i["xyz_mm"], float)) for i in read(body / "report.json")["issues"] if bad(i) and ("at_mm" in i or "xyz_mm" in i)]
    for bad in (lambda i: i["severity"] == "FAIL", lambda i: i["code"] in FACES):
        was = rows(old, bad)
        now = [X for c, X in rows(new, bad) if X.shape == (3,) and not any(c == d and Y.shape == (3,) and np.linalg.norm(X - Y) < near for d, Y in was)]
        if now:
            return now
    return []


def soothe(new, old, spots, dst, inner=110.0, outer=400.0):
    """The better lines everywhere but where the metal broke. There they stay as they were on the body that was whole, and in between one goes over into the other.
    Creases near such a place keep the turn they had. new, old: plans with the same lines. -> the plan"""
    from adjust import rebased

    plans = [read(p) for p in (new, old)]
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
    for k, X in plan["nodes"].items():
        Y = plans[1]["nodes"].get(k)
        if not isinstance(X, str) and Y is not None and not isinstance(Y, str):
            Y = np.asarray(Y, float)
            plan["nodes"][k] = (Y + share(Y[None])[0] * (np.asarray(X, float) - Y)).round(3).tolist()
    for n, f in (plan.get("folds") or {}).items():
        g = (plans[1].get("folds") or {}).get(n)
        if n in near and isinstance(f, dict) and isinstance(g, dict) and "turn_deg" in g:
            plan["folds"][n] = {**f, "turn_deg": g["turn_deg"]}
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
    out, asked = {}, set()
    for n in rows[0].keys() & rows[1].keys() & drawn.keys():
        a, b = said_of(rows[0][n]), said_of(rows[1][n])
        if a is None or b is None:
            continue
        asked.add(n)
        X = np.abs(np.asarray(drawn[n], float) * [0, 1, 0]) + np.asarray(drawn[n], float) * [1, 0, 1]
        if b - a >= least and not any(np.linalg.norm(X - np.abs(np.asarray(p, float) * [0, 1, 0]) - np.asarray(p, float) * [1, 0, 1], axis=1).min() < near for p in spots):
            out[n] = b - a
    return out, asked


def calmer(new, old):
    """Creases whose turn came nearer to what the light asks for"""
    lack = []
    for b in (new, old):
        table = {}
        for r in read(b["strength"] / "turns.json") if b.get("strength") else []:
            d = [(abs(p["lacks_deg"]), 1 / max(p["unsure_deg"], 1.0)) for p in r["pieces"] if p["photos"] > 1]
            if d and not r["crowded"]:
                table[r["line"]] = float(np.average([x for x, _ in d], weights=[w for _, w in d]))
        lack.append(table)
    return {n for n in lack[0].keys() & lack[1].keys() if lack[0][n] < lack[1][n] - 1.5}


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
    drawn = [{n: np.asarray(X, float) for n, X in read((p.parent / q["lines"]).resolve(strict=True)).items()} for p, q in zip((new, old), plans)]
    meet = {}

    def walk(x):
        for y in x if isinstance(x, list) else ():
            walk(y)
        if isinstance(x, str) and ":" in x:
            n, ends = x.split(":", 1)
            for k in ends.split(">"):
                meet.setdefault(k.strip(), set()).add(n.strip())

    walk(list(plans[1]["panels"].values()))
    spots = {}  # corner: where it lies now, and whether that is new
    for k, was in plans[1]["nodes"].items():
        now = plans[0]["nodes"].get(k)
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
    plan["nodes"] = {k: (spots[k][0] if spots[k][2] else spots[k][1]).round(3).tolist() if k in spots else v for k, v in plan["nodes"].items()}
    for n in turns:
        f, g = plan.get("folds", {}).get(n), plans[0].get("folds", {}).get(n)
        if isinstance(f, dict) and isinstance(g, dict) and "turn_deg" in g:
            f["turn_deg"] = g["turn_deg"]
    if ridges:
        plan["ridges"] = {**(plan.get("ridges") or {}), **ridges}
    if one_way and isinstance(plan.get("surface"), dict):
        plan["surface"]["bowls"] = one_way
    write(dst / "lines.json", out)
    plan["lines"] = "lines.json"
    write(dst / "live.json", plan)
    return dst / "live.json"


def measured(body, seen, strong=None, room=None):
    """The numbers of one finished body, from the reports of live, witness, strength and structure"""
    live, said = read(body / "report.json"), read(seen / "report.json")
    joints = [r["off_mm"] for r in said["lines"] if r["photos"] and r["planned_mm"] and r["says"] == "joint" and r["off_mm"] is not None]
    edges = [r["edge_mm"] for r in said["lines"] if not r["planned_mm"] and r.get("edge_mm") is not None]  # ledges and bevels, pressed on a tight radius
    rim = [r["off_mm"] for r in said.get("outline", []) if r.get("off_mm") is not None]
    creases = [float(np.mean(np.abs(x))) for x in ([v for v in r.get("crease_mm") or [] if v is not None] for r in said["lines"]) if x]  # shoulder and haunch, where three photos name one place
    codes = [i["code"] for i in live["issues"]]
    out = dict(
        joints_mm=float(np.median(joints)) if joints else None,
        joints_far_mm=float(np.percentile(joints, 90)) if joints else None,
        joints_seen=len(joints),
        edges_mm=float(np.median(edges)) if edges else None,
        edges_far_mm=float(np.percentile(edges, 90)) if edges else None,
        creases_mm=float(np.mean(np.minimum(creases, 15))) if creases else None,
        outline_mm=float(np.median(np.abs(rim))) if rim else None,
        outline_far_mm=float(np.percentile(np.abs(rim), 90)) if rim else None,
        bad_faces=sum(c in FACES for c in codes),
        fails=sum(i["severity"] == "FAIL" for i in live["issues"]),
        lines_avg_mm=float(np.mean(np.minimum([*joints, *edges, *creases], 12))) if joints or edges or creases else None,  # a median does not hear of one door gap that came 6 mm nearer
    )
    if strong:
        rows = [(abs(p["lacks_deg"]), 1 / max(p["unsure_deg"], 1.0)) for r in read(strong / "turns.json") if not r["crowded"] for p in r["pieces"] if p["photos"] > 1]
        if rows:
            d, w = np.array(rows).T
            i = d.argsort()
            out["crease_deg"] = float(d[i][np.searchsorted(np.cumsum(w[i]), 0.5 * w.sum())])
    if room:
        out["opens"] = not any(i["code"] == "CANNOT_OPEN" for i in read(room / "report.json")["issues"])
    return {k: round(v, 2) if isinstance(v, float) else v for k, v in out.items()}


def run(src, dst, tool):
    """tool(action, spec, folder): one command of this skill, its report comes back. Raises where it breaks"""
    spec, base, t0 = read(src), src.parent, time.time()
    ok = {"plan", "cameras", "images", "rounds", "minutes", "body", "from", "moves", "pull", "strength", "witness", "pictures", "views", "paint", "ridges"}
    check(not set(spec) - ok and ({"plan", "cameras", "images"} <= set(spec) or {"from", "images"} <= set(spec)), "converge.json holds plan, cameras, images, and if needed rounds, minutes, body, from, moves, pull, strength, witness, pictures, views, paint, ridges")
    moves = spec.get("moves", MOVES)
    check(moves and all(isinstance(m, list) and m and set(m) <= {"pull", "strength"} for m in moves), 'converge: moves is a list of steps, each a list of "pull" and "strength"')
    there = lambda x: (base / x).resolve(strict=True)
    images, holder = spec["images"], base
    if isinstance(images, str):
        holder = there(images).parent
        images = read(there(images))
        images = images.get("images", images)
    images = {v: str((holder / f).resolve(strict=True)) for v, f in images.items()}
    limit, rounds = 60 * float(spec.get("minutes", 240)), int(spec.get("rounds", 4))
    table, issues, still, ridges = [], [], [], {}  # still: rounds in which the lines stayed and only the outlines went on to the sheets

    def look(body, cams, folder):
        """Everything that is known about a body"""
        out, ask = dict(body=body, cams=cams, witness=folder / "witness"), {"body": str(body), "cameras": str(cams), "images": images}
        if spec.get("pictures", True):  # with them witness knows to a part of a mm where the model ends, and which edge belongs to a rail or a mirror
            tool("shots", {**ask, "whole": True, "samples": 4, **({"paint": spec["paint"]} if spec.get("paint") else {})}, folder / "pictures")
            ask["model"] = {v: str(folder / "pictures" / f"model-{v}.png") for v in read(folder / "pictures" / "shots.json")["cameras"]}
        tool("witness", {**ask, **spec.get("witness", {})}, out["witness"])
        if any("strength" in m for m in moves):
            try:
                tool("strength", {"body": str(body), "cameras": str(cams), "images": images, **spec.get("strength", {})}, folder / "strength")
                out["strength"] = folder / "strength"
            except RuntimeError as error:  # no crease to judge is no reason to stop
                out["why_no_strength"] = str(error)[-200:]
        if (read(body / "report.json").get("structure") or {}).get("roles"):
            tool("structure", {"body": str(body)}, folder / "structure")
            out["structure"] = folder / "structure"
        out["is"] = measured(body, out["witness"], out.get("strength"), out.get("structure"))
        return out

    def note(name, did, now, kept, why):
        did = [("outline" if x == "pull" and name in still else x) for x in did] + [f"ridge {x}" for x in ridges.get(name, ())] if isinstance(did, list) else did
        table.append(dict(round=name, did=did, kept=kept, why=why, **(now or {}), loss=round(loss(now), 3) if now else None, minutes=round((time.time() - t0) / 60, 1)))
        write(dst / "rounds.json", table) if not (dst / "rounds.json").exists() else (dst / "rounds.json").unlink() or write(dst / "rounds.json", table)

    def keep(b):
        """Where to go on if this run is cut off"""
        (dst / "best.json").unlink(missing_ok=True)
        write(dst / "best.json", {k: str(b[k]) for k in ("body", "plan", "cams", "witness", "strength", "structure") if k in b})

    first = dst / "round0"
    first.mkdir()
    if spec.get("from"):
        best = {k: Path(v) for k, v in read(there(spec["from"]) / "best.json").items()}
        check(all(v.exists() for v in best.values()), "converge: something of the earlier run is gone. Give plan, cameras and body instead")
        if spec.get("plan"):  # the lines as they were put right by hand since then
            best["plan"] = there(spec["plan"])
        best["is"] = measured(best["body"], best["witness"], best.get("strength"), best.get("structure"))
        plan, cams, body = best["plan"], best["cams"], best["body"]
    else:
        plan, cams = there(spec["plan"]), there(spec["cameras"])
    if spec.get("from"):
        pass
    elif spec.get("body"):
        body = there(spec["body"])
        check((body / "finished.npz").exists() and (body / "report.json").exists(), "converge: body is the folder of a finished live body")
    else:
        body = first / "body"
        tool("live", plan, body)
    if not spec.get("from"):
        best = dict(look(body, cams, first), plan=plan)
    start = best
    keep(best)
    note("0", "as it came", best["is"], True, "the start")

    def propose(steps, folder, share):
        """The next plan from what the photos say about the best body"""
        now, eyes = best["plan"], best["cams"]
        if "pull" in steps:
            ask, where = {"plan": str(now), "witness": str(best["witness"]), "share": share, **spec.get("pull", {})}, folder / "pull"
            if tool("pull", ask, where)["status"] == "FAIL":  # the lines are as good as these photos can make them. What the outlines say about the sheets between them is still worth having
                where = folder / "outline"
                tool("pull", {**ask, "stay": ["*"], "cameras_stay": True, "unseen": 0}, where)
                still.append(folder.name[5:])
            now, eyes = where / "live.json", where / "cameras.json"
        if "strength" in steps:
            check("strength" in best, "no crease could be judged")
            tool("strength", {"body": str(best["body"]), "cameras": str(best["cams"]), "images": images, "plan": str(now), **spec.get("strength", {})}, folder / "turned")
            now = folder / "turned" / "live.json"
        return settled(crowned(now, folder) if "pull" in steps else now, folder), eyes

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
        if time.time() - t0 > limit:
            break
        turn += 1
        steps, done = moves[tried], None
        for share in (1.0, 0.5):
            folder = dst / f"round{turn}{'' if share == 1 else '-half'}"
            folder.mkdir()
            try:
                plan, cams = propose(steps, folder, share)
                tool("live", plan, folder / "body")
                done = dict(look(folder / "body", cams, folder), plan=plan)
                break
            except (RuntimeError, ValueError) as error:
                note(folder.name[5:], steps, None, False, "did not build: " + str(error)[-260:])
                if "pull" not in steps:
                    break
        good, why = judge(done["is"], best["is"]) if done else (False, "")
        if done:
            note(folder.name[5:], steps, done["is"], good, why)
            let_go += [] if good else [done["body"]]
        if done and not good and time.time() - t0 < 1.2 * limit:  # not better as a whole, but some lines may have come nearer. They go into the plan that stood, the rest is let go
            gain, asked = won(done, best, sore(done["body"], best["body"]))
            turns, crown, flat, folder = calmer(done, best), crowns(done, best), bowls(done, best), dst / f"round{turn}-sifted"
            if sum(gain.values()) >= 3.0 or len(turns) > 1 or crown or flat:
                folder.mkdir()
                try:
                    plan = settled(sifted(done["plan"], best["plan"], gain, asked, turns, folder, ridges=crown, one_way=flat), folder)
                    tool("live", plan, folder / "body")
                    part = dict(look(folder / "body", best["cams"], folder), plan=plan)
                    ok, why = judge(part["is"], best["is"])
                    note(folder.name[5:], [*steps, "only " + ", ".join(sorted({*gain, *turns, *crown, *flat}))], part["is"], ok, why)
                    if ok or loss(part["is"]) < loss(done["is"]) and part["is"]["fails"] <= done["is"]["fails"]:
                        done, good = part, ok
                except (RuntimeError, ValueError) as error:
                    note(folder.name[5:], steps, None, False, "did not build: " + str(error)[-260:])
        spots = []
        for again in range(2):  # better lines, but the metal broke in a few places: keep the lines there as they were, and the rest of the round is not lost
            more = sore(done["body"], best["body"]) if done and not good else []
            if done and not good and done["is"].get("opens") is False and best["is"].get("opens") is not False:  # a door that hits something does so at a place, too
                more += [np.asarray(i["at_mm"], float) for i in read(done["structure"] / "report.json")["issues"] if i["code"] == "CANNOT_OPEN" and "at_mm" in i]
            if not more or loss({**done["is"], "bad_faces": best["is"]["bad_faces"]}) > GAIN * loss(best["is"]) or time.time() - t0 > 1.2 * limit:
                break
            spots, folder = spots + more, dst / f"round{turn}-mended{again or ''}"
            folder.mkdir()
            try:
                plan = soothe(done["plan"], best["plan"], spots, folder)
                tool("live", plan, folder / "body")
                done = dict(look(folder / "body", done["cams"], folder), plan=plan)
            except (RuntimeError, ValueError) as error:
                note(folder.name[5:], steps, None, False, "did not build: " + str(error)[-260:])
                break
            good, why = judge(done["is"], best["is"])
            note(folder.name[5:], [*steps, f"{len(spots)} places left as they were"], done["is"], good, why)
        if good:
            best, tried = done, 0
            keep(best)
        else:
            tried += 1

    out = dst / "best"
    out.mkdir()
    from adjust import rebased

    write(out / "live.json", rebased(read(best["plan"]), best["plan"].parent, out))
    shutil.copy(best["cams"], out / "cameras.json")
    if best is start and turn:
        flag(issues, "NOTHING_BETTER", "all rounds", "No round came out better than the start. What is left is not a matter of moving lines: a line is missing, a corner is wrong or a crease is not drawn. Open pairs.jpg and close.jpg and look.", "REVIEW")
    if spec.get("pictures", True):
        of = lambda b: str(b["witness"].parent / "pictures")
        ask = {"images": images, "body": str(best["body"]), "cameras": str(best["cams"]), "pictures": of(best), "worst": str(best["witness"])}
        tool("shots", {**ask, **({"views": spec["views"]} if spec.get("views") else {}), **({"before": of(start)} if best is not start else {})}, dst / "pictures")
    said = read(best["witness"] / "report.json")
    never = None
    for f in sorted(dst.glob("round*/pull/report.json")):  # a line no round has read stays wherever it was drawn, and nothing in the numbers says so
        rows = {x["line"]: x for x in read(f).get("brief", {}).get("never_read") or []}
        never = rows if never is None else {n: x for n, x in rows.items() if n in never}
    left = [dict(what=i["code"], where=i["where"], mm=i.get("mm")) for i in sorted(said["issues"], key=lambda i: i["code"] not in ("LINE_LOST", "CREASE_ELSEWHERE"))][:20]
    report = dict(
        status=result(issues), issues=issues, rounds=table, best=dict(body=str(best["body"]), plan=str(out / "live.json"), cameras=str(out / "cameras.json"), witness=str(best["witness"])),
        brief=dict(first=start["is"], best=best["is"], rounds=[{k: r.get(k) for k in ("round", "did", "kept", "loss", "why")} for r in table], left=left, never_read=list((never or {}).values()), next="never_read first, and LINE_LOST and CREASE_ELSEWHERE in left: these lines stand where they were drawn, however many rounds run. Then open pictures/pairs.jpg and close.jpg. What the rounds could not mend is drawn wrong or not drawn: put it right in the lines and start converge again from best/live.json"),
    )  # fmt: skip
    write(dst / "report.json", report)
    return report
