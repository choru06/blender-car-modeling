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
SCALE = dict(joints_mm=1.5, joints_far_mm=6.0, outline_mm=3.0, outline_far_mm=9.0, crease_deg=6.0, edges_mm=3.0, edges_far_mm=12.0)  # what each of them may be on a good first body: there each counts one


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
    write(dst / "lines.json", lines)
    plan["lines"] = "lines.json"
    write(dst / "live.json", plan)
    return dst / "live.json"


def measured(body, seen, strong=None, room=None):
    """The numbers of one finished body, from the reports of live, witness, strength and structure"""
    live, said = read(body / "report.json"), read(seen / "report.json")
    joints = [r["off_mm"] for r in said["lines"] if r["photos"] and r["planned_mm"] and r["says"] == "joint" and r["off_mm"] is not None]
    edges = [r["edge_mm"] for r in said["lines"] if not r["planned_mm"] and r.get("edge_mm") is not None]  # ledges and bevels, pressed on a tight radius
    rim = [r["off_mm"] for r in said.get("outline", []) if r.get("off_mm") is not None]
    codes = [i["code"] for i in live["issues"]]
    out = dict(
        joints_mm=float(np.median(joints)) if joints else None,
        joints_far_mm=float(np.percentile(joints, 90)) if joints else None,
        joints_seen=len(joints),
        edges_mm=float(np.median(edges)) if edges else None,
        edges_far_mm=float(np.percentile(edges, 90)) if edges else None,
        outline_mm=float(np.median(np.abs(rim))) if rim else None,
        outline_far_mm=float(np.percentile(np.abs(rim), 90)) if rim else None,
        bad_faces=sum(c in FACES for c in codes),
        fails=sum(i["severity"] == "FAIL" for i in live["issues"]),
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
    ok = {"plan", "cameras", "images", "rounds", "minutes", "body", "from", "moves", "pull", "strength", "witness", "pictures", "views", "paint"}
    check(not set(spec) - ok and ({"plan", "cameras", "images"} <= set(spec) or {"from", "images"} <= set(spec)), "converge.json holds plan, cameras, images, and if needed rounds, minutes, body, from, moves, pull, strength, witness, pictures, views, paint")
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
    table, issues, still = [], [], []  # still: rounds in which the lines stayed and only the outlines went on to the sheets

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
        did = [("outline" if x == "pull" and name in still else x) for x in did] if isinstance(did, list) else did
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
        return settled(now, folder), eyes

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
        write(out / "live.json", {**p, "net": nets[:3]})  # a part whose squares had folded there takes those of the body before
        return out / "live.json"

    turn, tried = 0, 0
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
    left = [dict(what=i["code"], where=i["where"], mm=i.get("mm")) for i in said["issues"]][:20]
    report = dict(
        status=result(issues), issues=issues, rounds=table, best=dict(body=str(best["body"]), plan=str(out / "live.json"), cameras=str(out / "cameras.json"), witness=str(best["witness"])),
        brief=dict(first=start["is"], best=best["is"], rounds=[{k: r.get(k) for k in ("round", "did", "kept", "loss", "why")} for r in table], left=left, next="Open pictures/pairs.jpg and close.jpg. What the rounds could not mend is drawn wrong or not drawn: put it right in the lines and start converge again from best/live.json"),
    )  # fmt: skip
    write(dst / "report.json", report)
    return report
