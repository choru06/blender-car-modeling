"""Make a body better by itself, round after round: measure, take the worst places, try cures, keep only what helps.

Every trial changes a few words of the live file (more calm here, a line may give way there, a row more in this panel).
Nothing is drawn by hand and no polygon is pushed, so each accepted step is a line in best.json that anyone can read and undo.
The agent adds its own ideas with tries: what a machine cannot see in the numbers, a look at worst.jpg tells."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from fnmatch import fnmatchcase
import json
import os
from pathlib import Path
import time
import numpy as np
from scipy.spatial import cKDTree
import edit
import live
from judge import TARGET, judge
from quality import check, read, write

FILES = ("lines", "details", "cameras")
KEEP_TURN, CLEAR = 0.75, 22.0  # a character line may lose a quarter of its angle in all, or keep 22 degrees, never be ironed flat
GRACE = dict(light=1.02, off_px=1.15)


def rebase(spec, old, new):
    """The same live file, readable from another folder"""
    move = lambda f: os.path.relpath((old / f).resolve(), new).replace("\\", "/")
    out = deepcopy(spec)
    for k in FILES:
        if isinstance(out.get(k), str):
            out[k] = move(out[k])
        elif isinstance(out.get(k), list):
            out[k] = [move(f) for f in out[k]]
    if out.get("layout") and (old / out["layout"]).is_file():
        out["layout"] = move(out["layout"])
    s = out.get("surface")
    for k in ("certain", "metal") if isinstance(s, dict) else ():
        if isinstance(s.get(k), str):
            s[k] = move(s[k])
    p = out.get("paint")
    if p:
        for k in ("images", "cameras"):
            if isinstance(p.get(k), str):
                p[k] = move(p[k])
        for k in ("images", "hold_out"):
            if isinstance(p.get(k), dict):
                p[k] = {v: move(f) for v, f in p[k].items()}
    return out


def patched(spec, patch):
    """patch: set {path: value}, times {path: factor}, plus {path: amount}, edit [commands], add {list: [entries]}. A path is a list of keys"""
    out = deepcopy(spec)

    def spot(path, usual):
        d = out
        for k in path[:-1]:
            d = d.setdefault(k, {})
        d.setdefault(path[-1], usual)
        return d

    for path, v in patch.get("set", []):
        spot(path, None)[path[-1]] = v
    for path, f in patch.get("times", []):
        d = spot(path, 1.0)
        d[path[-1]] = round(float(np.clip(d[path[-1]] * f, 0.03, 60)), 4)
    for path, v in patch.get("plus", []):
        d = spot(path, 0.0)
        d[path[-1]] = round(float(d[path[-1]] + v), 2)
    out["edits"] = [*out.get("edits", []), *patch.get("edit", [])]
    for k, rows in patch.get("add", {}).items():
        out[k] = [*out.get(k, []), *[r for r in rows if r not in out.get(k, [])]]
    return out


def key(patch):
    return json.dumps({k: v for k, v in patch.items() if k not in ("why", "kind", "at")}, sort_keys=True)


def measure_body(spec, base, parts=1):
    """One trial: shape the sheet and judge it. Errors are an answer too: this cure does not fit"""
    t = time.time()
    try:
        state = live.prepare(deepcopy(spec), Path(base))
        m, _ = live.shape(state, parts)
        r = judge(state, m, lambda o: live.material(o, spec.get("look", [])))
        r["faults"] = sorted({str(f[0]) for f in m["faults"]})
        r["open"] = m.get("depth_open", {})
        r["moved"] = (m.get("paint") or {}).get("moved_lines_mm", {})
        r["seconds"] = round(time.time() - t, 1)
        return r
    except Exception as e:  # noqa: BLE001 - any failure only rules out this one trial
        return dict(error=f"{type(e).__name__}: {e}"[:300], seconds=round(time.time() - t, 1))


def allowed(new, start, best):
    """What a better score may never be bought with"""
    if new.get("error"):
        return new["error"]
    for n, a in start["turns"].items():
        if a >= 6 and new["turns"].get(n, 0) < min(KEEP_TURN * a, CLEAR):
            return f"{n} loses its edge: {a} to {new['turns'].get(n, 0)} degrees"
    for k, g in GRACE.items():
        a, b = start["value"].get(k), new["value"].get(k)
        if a is not None and (b is None or b > max(a * g, TARGET[k] if k == "off_px" else 0)):
            return f"{k} gets worse: {a} to {b}"
    for n, v in new.get("off_photo", {}).items():  # one line may not pay for the others
        if v > max(4.0, 1.4 * start.get("off_photo", {}).get(n, 0)):
            return f"{n} leaves its photos: {v} thousandths"
    if len(new["flat"]) > len(best["flat"]):
        return "a character line went flat: " + ", ".join(sorted(set(new["flat"]) - set(best["flat"])))
    if len(new["broken"]) > len(best["broken"]) + 1:
        return "more folded squares"
    return None


def neighbours(spec, state_lines, at, reach):
    """Lines that pass near a place, nearest first"""
    p, rows = np.asarray(at, float), []
    for n, X in state_lines.items():
        g = min(edit.near(X, p)[1], edit.near(X, p * [1, -1, 1])[1])
        if g < reach:
            rows.append((g, n))
    return [n for _, n in sorted(rows)]


def beside(lines, reach=30.0):
    """Lines that run side by side, as the two rims of a chrome strip do. One of them alone would open or swallow the strip"""
    real = {n: X[:: max(1, len(X) // 40)] for n, X in lines.items() if not n.startswith(("F_", "C_"))}
    tree = {n: cKDTree(X) for n, X in lines.items() if n in real}
    out = {n: [] for n in real}
    for n, X in real.items():
        for k in real:
            if k != n and (np.abs(tree[k].query(X)[0]) < reach).mean() > 0.4:
                out[n].append(k)
    return out


def panels_at(spec, panels, r, at, reach=170.0):
    p = np.asarray(at, float)
    return [k for d, k in sorted((float(np.linalg.norm(np.asarray(q) - p)), k) for k, q in panels.items()) if d < reach]


def cures(spec, r, lines, middle, strong):
    """Things to try for the worst places. strong: how hard to turn the knobs, it falls when nothing helps any more"""
    out = []
    f = 1 + 3.0 * strong
    twins = beside(lines)
    give = lambda n, g: [(["loose", k], g) for k in (n, *twins.get(n, []))]
    chains = list(r.get("moved") or (spec.get("paint") or {}).get("known") or {})

    def add(kind, why, **patch):
        out.append(dict(patch, kind=kind, why=why))

    def redraw(kind, why, n, at):
        """The drawing itself may be the fault. How far a line may go is judged against the first drawing, in the photos"""
        if n in lines and len(lines[n]) > 8 and not twins.get(n):
            L = float(edit.measure(lines[n])[-1])
            for k in sorted({int(np.clip(L / 260 + 3, 4, 12)), int(np.clip(L / 520 + 3, 4, 8))}, reverse=True):
                add(kind, f"{why}, {n} drawn with {k} points", edit=[dict(op="smooth", line=n, points=k)], at=at)

    for s in r["spots"][:6]:
        at, p = s["at_mm"], s["panel"]
        near_p = [p] + [k for k in panels_at(spec, middle, r, at) if k != p][:3]
        near_l = neighbours(spec, lines, at, 160.0)[:4]
        tag = f"wave of {s['value']} degrees in {p}"
        add("calm panel", tag, times=[(["calm", p], f)], at=at)
        add("calm around", tag, times=[(["calm", k], f) for k in near_p], at=at)
        add("hold still", tag, times=[(["hold", k], f) for k in near_p], at=at)
        add("free to move", tag, times=[(["hold", k], 1 / f) for k in near_p], at=at)
        add("less calm", tag, times=[(["calm", k], 1 / f) for k in near_p], at=at)
        for n in near_l[:3]:
            add("line gives way", f"{tag}, beside {n}", times=give(n, f), at=at)
            add("calm line", f"{tag}, beside {n}", times=[(["calm", n], f)], at=at)
        for n in near_l[:2]:
            redraw("draw calmer", tag, n, at)
        if near_l:
            add("all lines give way", tag, times=[x for n in near_l if not twins.get(n) for x in give(n, f)] + [(["calm", p], f)], at=at)
        if spec.get("paint"):
            add("doubt the light", tag, times=[(["trust", k], 1 / f) for k in near_p], at=at)
            add("believe the light", tag, times=[(["trust", k], f) for k in near_p], at=at)
            for n in near_l[:2]:
                c = next((k for k in chains if n in k.split("|")[0].split("+")), None)
                if c:
                    for d in (4 * strong + 1, -4 * strong - 1):
                        add("move in depth", f"{tag}, {c} {d:+.0f} mm", plus=[(["paint", "known", c], round(d, 1))], at=at)
        for n in near_l[:3]:
            if not n.startswith("F_") and not any(fnmatchcase(n, k) for t in ("folds", "gaps") for k in spec.get(t, {})):
                add("fold here", f"{tag}, the slope beyond {n} may stop there", set=[(["folds", n], dict(radius_mm=20))], at=at)
        for n in near_l:
            fold = spec.get("folds", {}).get(n)
            if isinstance(fold, dict) and fold.get("fade_mm"):
                add("longer fade", f"{tag}, {n}", set=[(["folds", n, "fade_mm"], [round(x * (1 + strong), 0) for x in np.atleast_1d(fold["fade_mm"])])], at=at)
    for c in r["crooked"][:5]:
        n = c["line"]
        why = f"{n} leans {c['value']} degrees off its drawing"
        add("calm line", why, times=[(["calm", n], 2 * f)], at=c["at_mm"])
        add("line gives way", why, times=give(n, f), at=c["at_mm"])
        add("line stays put", why, times=[(["loose", n], 1 / f)], at=c["at_mm"])
        redraw("draw calmer", why, n, c["at_mm"])
        if n in lines and c.get("out") and not twins.get(n):
            X, by = lines[n], np.asarray(c["out"], float)
            q, _, i = edit.near(X, np.asarray(c["at_mm"], float))
            t = float(edit.share(X, i))
            t = 0.0 if t * edit.measure(X)[-1] < 40 else 1.0 if (1 - t) * edit.measure(X)[-1] < 40 else t  # near its end the corner itself is meant
            for d in (1 + 4 * strong, -1 - 4 * strong):
                add("point in or out", f"{why}, {d:+.0f} mm", edit=[dict(op="move", line=n, at=round(t, 4), by_mm=np.round(by * d, 1).tolist(), reach_mm=140)], at=c["at_mm"])
    for n, v in list(r["off_photo"].items())[:2]:
        if v > TARGET["off_px"]:
            add("line stays put", f"{n} is {v} off its photos", times=[(["loose", n], 1 / f)])
    for p in [*r["broken"][:4], *[s["panel"] for s in r["spots"][:4]], *[c["line"] for c in ()]]:
        q = p.split("Ring")[0] if p not in spec["panels"] else p
        if q not in spec["panels"]:
            continue
        a, b = r["rows"].get(q, [0, 0])
        why = f"{q}: folded or crowded squares"
        if a and b:
            for pair in ([a + 1, 0], [0, b + 1], [max(1, a - 1), 0], [0, max(1, b - 1)], [a + 2, 0], [0, b + 2]):
                if pair != [a, 0] and pair != [0, b]:
                    add("rows", f"{why}, {pair}", set=[(["rows", q], pair)])
        if not any(fnmatchcase(q, k) for k in spec.get("strips", [])):
            add("strip", why, add=dict(strips=[q]))
    for n, form in (spec.get("forms") or {}).items():
        now = float(form.get("stiff", 0.1))
        add("calmer form", f"{n}: one sheet, calmer", set=[(["forms", n, "stiff"], round(now * (1 + strong), 4))])
        add("form follows more", f"{n}: one sheet, closer to lines and light", set=[(["forms", n, "stiff"], round(now / (1 + strong), 4))])
    if strong > 0.6:
        add("fair", "whole body calmer", times=[(["fair"], 1.6)])
        add("fair", "whole body closer to its lines", times=[(["fair"], 0.6)])
    return out


class Bench:
    """Runs trials side by side and remembers every one of them"""

    def __init__(self, base, jobs):
        self.base, self.jobs, self.known, self.pool = str(base), jobs, {}, None

    def __enter__(self):
        for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[k] = "1"
        self.pool = ProcessPoolExecutor(self.jobs) if self.jobs > 1 else None
        return self

    def __exit__(self, *_):
        if self.pool:
            self.pool.shutdown(cancel_futures=True)

    def run(self, specs, parts=1):
        if not self.pool:
            for i, s in enumerate(specs):
                yield i, measure_body(s, self.base, parts)
            return
        from concurrent.futures import as_completed

        jobs = {self.pool.submit(measure_body, s, self.base, parts): i for i, s in enumerate(specs)}
        for j in as_completed(jobs):
            yield jobs[j], j.result()


def merge(patches):
    out = dict(set=[], times=[], plus=[], edit=[], add={}, why=" + ".join(p["why"] for p in patches), kind="together")
    for p in patches:
        for k in ("set", "times", "plus", "edit"):
            out[k] += p.get(k, [])
        for k, v in p.get("add", {}).items():
            out["add"][k] = [*out["add"].get(k, []), *v]
    return out


def touches(patch):
    return {json.dumps(p) for k in ("set", "times", "plus") for p, _ in patch.get(k, [])} | {json.dumps(e.get("line")) for e in patch.get("edit", [])} | {k for k in patch.get("add", {})}


def run(src, dst, background, minutes=30.0, tries=None, jobs=None):
    began = time.time()
    end = began + 60 * minutes
    spec = rebase(read(src), src.parent.resolve(), dst.resolve())
    check(0.2 <= minutes <= 600, "Use --minutes from 0.2 to 600")
    jobs = jobs or max(1, min(6, (os.cpu_count() or 2) - (0 if (os.cpu_count() or 2) <= 2 else 1)))
    log = (dst / "log.jsonl").open("w", encoding="utf8")
    ideas = read(tries) if tries else []
    ideas = ideas.get("tries", []) if isinstance(ideas, dict) else ideas
    for i in ideas:
        check(isinstance(i, dict) and i.get("why") and set(i) <= {"why", "set", "times", "plus", "edit", "add", "must"}, "tries holds a list of {why, set, times, plus, edit, add, must}")
    facts = [i for i in ideas if i.get("must")]
    ideas = [i for i in ideas if not i.get("must")]
    for i in facts:  # what a photo shows is no matter of score. It goes in first and the rounds build on it
        spec = patched(spec, i)
        check(len(i["why"]) > 20, "must needs a why that names the photo and what it shows there")

    def note(**row):
        log.write(json.dumps(dict(row, minute=round((time.time() - began) / 60, 1)), ensure_ascii=False) + "\n")
        log.flush()

    if spec.get("paint") and not spec["paint"].get("known"):  # the long search is done once and remembered
        state = live.prepare(deepcopy(spec), dst)
        m, _ = live.shape(state, 1)
        moved = (m.get("paint") or {}).get("moved_lines_mm")
        spec["paint"]["known"] = moved or {}
        note(step="search", moved=moved, used=(m.get("paint") or {}).get("used"))
    start = best = measure_body(spec, dst)
    check(not best.get("error"), "The body cannot be made: " + str(best.get("error")))
    note(step="start", score=best["score"], value=best["value"])
    history, luck, failed, strong, tested, accepted = [dict(round=0, score=best["score"], value=best["value"])], {}, {}, 1.0, 0, []
    offered, stage, before = [], 1, None  # paint first, as everything else takes its lines over from there. Then the whole car
    with Bench(dst, jobs) as bench:
        turn = 0
        while time.time() < end:
            if best["reached"] or strong < 0.1:
                if stage is None:
                    break
                paint = (start, best)
                begin = measure_body(spec, dst, None)
                if begin.get("error"):
                    note(step="whole car", error=begin["error"])
                    break
                before, stage, start, best, strong, failed = paint, None, begin, begin, 1.0, {}
                note(step="whole car", score=best["score"], value=best["value"])
                continue
            turn += 1
            state = live.prepare(deepcopy(spec), dst)
            lines = {n: X for n, X in state["C"].items() if not n.startswith("C_")}
            wish = [dict(i, kind="agent") for i in ideas] if turn == 1 else []
            pool = [c for c in cures(spec, best, lines, best["middle"], strong) if failed.get(key(c), -9) < len(accepted) - 3]
            # cures that helped before come first, but every kind gets its turn
            rate = lambda k: (luck.get(k, [0, 0])[0] + 0.6) / (luck.get(k, [0, 0])[1] + 2.0)
            order, seen, nth, worth = [], set(), {}, []
            for c in pool:  # the first cure of every kind stands for the worst place, the tenth for a small one
                nth[c["kind"]] = nth.get(c["kind"], -1) + 1
                worth.append(rate(c["kind"]) * 0.8 ** nth[c["kind"]])
            for c in sorted(range(len(pool)), key=lambda i: -worth[i]):
                if key(pool[c]) not in seen:
                    seen.add(key(pool[c]))
                    order.append(pool[c])
            batch = wish + order[: max(4 * jobs, 10)]
            if not batch:
                strong, failed = strong * 0.5, {}
                continue
            better, results = [], [None] * len(batch)
            for i, r in bench.run([patched(spec, c) for c in batch], stage):
                results[i], tested = r, tested + 1
                stop = allowed(r, start, best)
                gain = 0 if stop else best["score"] - r["score"]
                k = luck.setdefault(batch[i]["kind"], [0, 0])
                k[1] += 1
                if gain > max(0.15, 0.0015 * best["score"]):
                    k[0] += 1
                    better.append((gain, i))
                else:
                    failed[key(batch[i])] = len(accepted)
                note(step="trial", round=turn, kind=batch[i]["kind"], why=batch[i]["why"], score=r.get("score"), gain=round(gain, 2), refused=stop, seconds=r["seconds"])
                if batch[i]["kind"] == "agent":
                    offered.append(dict(why=batch[i]["why"], score=r.get("score"), gain=round(gain, 2), refused=stop))
            better.sort(reverse=True)
            if better:
                choice, result = batch[better[0][1]], results[better[0][1]]
                together, taken = [], set()
                for _, i in better[:8]:
                    if not touches(batch[i]) & taken:
                        together.append(batch[i])
                        taken |= touches(batch[i])
                groups = [together[:n] for n in {len(together), max(2, len(together) // 2)} if len(together) > 1 and n <= len(together)]
                for g, r in bench.run([patched(spec, merge(x)) for x in groups], stage):
                    tested += 1
                    stop = allowed(r, start, best)
                    note(step="together", round=turn, count=len(groups[g]), score=r.get("score"), refused=stop, seconds=r["seconds"])
                    if not stop and r["score"] < result["score"]:
                        choice, result = merge(groups[g]), r
                spec = patched(spec, choice)
                accepted.append(dict(round=turn, why=choice["why"], score=result["score"]))
                best = result
                write_over(dst / "best.json", spec)
                note(step="accepted", round=turn, why=choice["why"], score=best["score"], value=best["value"])
            elif len(order) <= len(batch) - len(wish):  # only when every cure had its turn
                strong *= 0.5
                failed = {}
                note(step="nothing helped", round=turn, strong=strong)
            history.append(dict(round=turn, on="paint" if stage else "whole car", score=best["score"], value=best["value"]))
    log.close()
    write_over(dst / "best.json", spec)
    body = finish(spec, dst, background, best)
    whole = body["judged"]
    whole_car = None if stage else [start["score"], best["score"]]
    if before:
        start = before[0]
    done = best["reached"] and stage is None  # calm paint alone is no finished car
    why = "all targets reached" if done else "no known cure helps any more" if strong < 0.1 else "time is up"
    data = dict(status="PASS" if done and not body["report"]["missing"] else "REVIEW", scope="Automatic rounds on the live file. best.json is the result and can go on from here.",
                stopped=why, facts=[i["why"] for i in facts], tested=tested, accepted=accepted, history=history, agent_ideas=offered, helps={k: dict(helped=a, tried=b) for k, (a, b) in sorted(luck.items(), key=lambda x: -x[1][0])},
                start={k: start[k] for k in ("score", "value", "spots", "crooked", "broken", "flat")}, end=whole, target=TARGET, missing=body["report"]["missing"], proof=(body["report"].get("paint") or {}).get("proof"), issues=[],
                brief=dict(finished=done and not body["report"]["missing"], score=[start["score"], (before or (0, best))[1]["score"]], whole_car=whole_car, stopped=why, rounds=len(history) - 1, tested=tested, accepted=len(accepted),
                           value={k: [start["value"][k], best["value"][k], TARGET[k]] for k in TARGET}, worst=[f"{s['panel']} {s['value']}" for s in best["spots"][:6]], missing=body["report"]["missing"][:4], look_at="worst.jpg", body="body/Live.blend",
                           next=advice(done, body["report"], why)))  # fmt: skip
    write(dst / "report.json", data)
    return data


def advice(done, report, why):
    if done and not report["missing"]:
        return "Finished. Look at large renders once more before you show it"
    return ("Open worst.jpg: photo, model in the same light, net, for the worst places. Say for each what is wrong in the drawing or the panel plan, write three to eight ideas as tries.json "
            "(edits, folds, nodes, panels, rows, hints) and run polish again on best.json with --tries")  # fmt: skip


def write_over(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf8")
    tmp.replace(path)


def finish(spec, dst, background, best):
    """The best body in full, with every part, its Blender file, and pictures of the worst places"""
    from worst import picture

    last = deepcopy(spec)
    if last.get("paint"):
        last["paint"]["prove"] = True
    folder = dst / "body"
    folder.mkdir()
    write(folder / "live.json", rebase(last, dst.resolve(), folder.resolve()))
    report = live.run(folder / "live.json", folder, background)
    state = live.prepare(deepcopy(spec), dst)
    m, _ = live.shape(state)
    r = judge(state, m, lambda o: live.material(o, spec.get("look", [])))
    picture(state, m, r, dst / "worst.jpg")
    return dict(report=report, judged={k: r[k] for k in ("score", "value", "spots", "panels", "crooked", "off_photo", "flat", "broken")})
