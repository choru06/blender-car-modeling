"""The bench: a few panels of the plan built alone and laid beside the photos that show them best. A whole body takes ten minutes, a bumper on the bench one or two, and it shows the same faults.

bench.json: {"plan": "live.json", "only": ["Block", "Band*"], "cameras": "request.json", "images": "request.json"}. If wanted around (1: how many rings of neighbours are built with them, so that they do not
end in the open), views, before (an earlier bench folder: its picture stands between photo and now), samples, paint, room (0.12: how much of the photo is seen around them).

Work goes like this: look at the photo, change lines, corners or faces in the plan, bench, look, change again. Only what is right on the bench goes into a whole body.
Leaves body/, plan/, bench.jpg and report.json: what is wrong with these panels, worst first. A bench body has open ends and is never the car"""

from fnmatch import fnmatchcase
import json
import time

import cv2 as cv
import numpy as np
from quality import check, flag, read, result, write
from tracer import shoot


def alone(plan, wanted, around=1):
    """The plan with these panels only, and rings of neighbours that share a line with them. What belongs to a panel that is left out goes with it"""
    panels = plan["panels"]
    keep = {k for k in panels if any(fnmatchcase(k, p) for p in wanted)}
    check(keep, "only: no panel is called " + ", ".join(wanted))
    core = set(keep)
    for _ in range(int(around)):
        keep |= {p for p in panels if touches(panels, p, keep)}  # in a stretch of a line, not only in a corner
    out = json.loads(json.dumps(plan))
    out["panels"] = {k: v for k, v in out["panels"].items() if k in keep}
    used = set().union(*(lines_in(panels[p]) for p in keep))
    named = lambda v, *keys: any(isinstance(v, dict) and v.get(k) and v[k] not in keep for k in keys)
    out["details"] = []
    for k in ("sweeps", "one_side", "inset", "paint", "held"):
        out.pop(k, None)
    for k in ("rows", "seats", "proud"):
        if isinstance(out.get(k), dict):
            out[k] = {a: b for a, b in out[k].items() if any(fnmatchcase(p, a) for p in keep)}
    for k, keys in (("gaps", ("edge",)), ("folds", ("step_side", "edge"))):
        if isinstance(out.get(k), dict):
            out[k] = {a: b for a, b in out[k].items() if not named(b, *keys)}
    if isinstance(out.get("ridges"), dict):
        out["ridges"] = {a: b for a, b in out["ridges"].items() if b.get("panel") in keep}
        if not out["ridges"]:
            out.pop("ridges")
    if isinstance(out.get("bands"), dict):
        out["bands"] = {a: b for a, b in out["bands"].items() if a in used}
    if out.get("surface", {}) is not False:  # a line that has lost the panel on its other side has nothing left to lean on, so it stays where it was drawn
        every = lines_and_panels(panels)
        cut = sorted(n for n in used if n in every and not every[n] <= keep and not n.startswith(("F_", "C_")))
        out["surface"] = {**(out.get("surface") or {}), "fixed": sorted({*(out.get("surface") or {}).get("fixed", ()), *cut})}
    if out.get("strips"):
        out["strips"] = [x for x in out["strips"] if any(fnmatchcase(p, x) for p in keep)]
    return out, core


def touches(panels, p, keep):
    """Whether a panel shares a stretch of a line, from one corner to the next, with one of these"""
    def stretches(q):
        for s in panels[q]:
            for x in s if isinstance(s, list) else [s]:
                n, _, ab = str(x).rpartition(":")
                yield n.strip(), frozenset(e.strip() for e in ab.split(">"))

    mine = list(stretches(p))
    for q in keep:
        for n, ab in stretches(q):
            if any((n and n == m and ab & cd) or (not n and not m and ab == cd) for m, cd in mine):
                return True
    return False


def where_next(issues, panels, most=3):
    """What fails, put together by place: panels that touch each other go on the bench together, the place with the most faults first. -> [{only, fails, what}]"""
    use, bad = lines_and_panels(panels), {}
    for i in issues:
        if i.get("severity") != "FAIL":
            continue
        names = {p.split("~")[0].split(".")[0].split("@")[0] for p in str(i.get("where", "")).replace(" / ", " ").replace(",", " ").split()}
        hit = {p for p in names if p in panels} or {p for n in names for p in use.get(n, ())}
        for p in hit:
            bad.setdefault(p, []).append(i)
    left, out = sorted(bad, key=lambda p: (-len(bad[p]), p)), []
    while left:
        group = {left.pop(0)}
        while more := [p for p in left if touches(panels, p, group)]:
            if len(group) + len(more) > 8:  # what is larger than that is no place any more
                more = more[: 8 - len(group)]
            if not more:
                break
            group |= set(more)
            left = [p for p in left if p not in group]
        faults = {id(i): i for p in group for i in bad[p]}
        out.append(dict(only=sorted(group), fails=len(faults), what=sorted({i["code"] for i in faults.values()})))
    return sorted(out, key=lambda g: -g["fails"])[:most]


def best_views(X, quads, cams, names, most=3):
    """The photos in which these faces are largest, seen from outside"""
    c = X[quads].mean(1)
    n = np.cross(X[quads[:, 2]] - X[quads[:, 0]], X[quads[:, 3]] - X[quads[:, 1]]) / 2
    rows = []
    for v in names:
        k = cams[v]
        eye = np.array(k["matrix_world"], float)[:3, 3] * 1000
        to = eye - c
        away = np.linalg.norm(to, axis=1)
        q = shoot_(k, c)
        seen = (q > 0).all(1) & (q < [k["width"], k["height"]]).all(1)
        faces = np.maximum((n * to).sum(1) / away, 0)
        rows.append((float((faces * (k["f_px"] / away) ** 2 * seen).sum()), v))
    return [v for a, v in sorted(rows, reverse=True) if a > 0][:most]


def shoot_(cam, X):
    from tracer import pack

    return shoot(pack(cam), (cam["width"], cam["height"]), np.asarray(X, float))


def run(src, dst, call):
    from adjust import rebased
    from witness import pictures

    began = time.time()
    spec, base = read(src), src.parent
    ok = {"plan", "only", "around", "cameras", "images", "views", "before", "samples", "paint", "room"}
    need = {"plan", "only", "cameras", "images"}
    check(not set(spec) - ok and need <= set(spec), "bench.json holds plan, only, cameras, images, and if needed around, views, before, samples, paint, room")
    wanted = [spec["only"]] if isinstance(spec["only"], str) else list(spec["only"])
    around = int(spec.get("around", 1))
    check(0 <= around <= 3, "around: 0 to 3 rings of neighbours")
    plan_file = (base / spec["plan"]).resolve(strict=True)
    cam_file = (base / spec["cameras"]).resolve(strict=True)
    cams = read(cam_file)
    cams = cams.get("cameras", cams)
    photos = pictures(base, spec.get("views"), cams, spec["images"])
    check(photos, "bench needs a photo with a solved camera")
    old = (base / spec["before"]).resolve(strict=True) if spec.get("before") else None
    plan, core = alone(read(plan_file), wanted, around)
    (dst / "plan").mkdir(parents=True, exist_ok=True)
    plan = rebased(plan, plan_file.parent, dst / "plan")
    write(dst / "plan" / "live.json", plan)
    said = call("live", dst / "plan" / "live.json", dst / "body")
    built = time.time()
    with np.load(dst / "body" / "finished.npz", allow_pickle=False) as z:
        X, quads, panel = z["points"].astype(float), z["quads"], np.array([str(p).split("~")[0].split(".")[0] for p in z["panel"]])
    mine = quads[np.isin(panel, sorted(core))]
    check(len(mine), "bench: these panels left no metal")
    views = list(spec.get("views") or best_views(X, mine, cams, list(photos)))
    check(views, "bench: no photo shows these panels")
    call("shots", dict(body=str(dst / "body"), cameras=str(cam_file), images={v: str(photos[v]) for v in views}, views=views, whole=True, samples=int(spec.get("samples", 10)), **({"paint": spec["paint"]} if spec.get("paint") else {})), dst / "shots")
    rows, c = [], X[mine].reshape(-1, 3)
    n = np.repeat(np.cross(X[mine[:, 2]] - X[mine[:, 0]], X[mine[:, 3]] - X[mine[:, 1]]), 4, 0)
    for v in views:
        k = cams[v]
        q = shoot_(k, c)
        eye = np.array(k["matrix_world"], float)[:3, 3] * 1000
        q = q[((n * (eye - c)).sum(1) > 0) & (q > 0).all(1) & (q < [k["width"], k["height"]]).all(1)]
        if len(q) < 8:
            continue
        lo, hi = np.percentile(q, 0.5, axis=0), np.percentile(q, 99.5, axis=0)
        room = float(spec.get("room", 0.12)) * max(hi - lo) + 6
        x0, y0 = np.maximum(lo - room, 0).astype(int)
        x1, y1 = np.minimum(hi + room, [k["width"], k["height"]]).astype(int)
        file = lambda folder: folder / "shots" / f"model-{v}.png"
        shown = [("photo", photos[v]), *([("before", file(old))] if old and file(old).exists() else []), ("now", file(dst))]
        shown = [(what, cv.imread(str(f))) for what, f in shown]
        wide = (x1 - x0) > 1.4 * (y1 - y0)
        s = min((1500 if wide else 1500 / len(shown)) / (x1 - x0), 520 / (y1 - y0) if wide else 900 / (y1 - y0), 6.0)
        tiles = []
        for what, A in shown:
            T = cv.resize(A[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv.INTER_CUBIC if s > 1 else cv.INTER_AREA)
            cv.putText(T, f"{v} {what}", (7, 19), cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv.LINE_AA)
            cv.putText(T, f"{v} {what}", (7, 19), cv.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv.LINE_AA)
            tiles.append(cv.copyMakeBorder(T, 0, 4, 0, 4, cv.BORDER_CONSTANT, value=(255, 255, 255)))
        rows.append(np.vstack(tiles) if wide else np.hstack(tiles))
    if rows:
        w = max(r.shape[1] for r in rows)
        cv.imwrite(str(dst / "bench.jpg"), np.vstack([cv.copyMakeBorder(r, 0, 6, 0, w - r.shape[1], cv.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]), [cv.IMWRITE_JPEG_QUALITY, 90])
    around_them = {n for n, ps in lines_and_panels(plan["panels"]).items() if ps & core}
    here = lambda i: any(p.split("~")[0].split(".")[0].split("@")[0] in core | around_them for p in str(i.get("where", "")).replace(" / ", " ").split())
    issues = [i for i in said.get("issues", []) if here(i)]
    issues.sort(key=lambda i: (i["severity"] != "FAIL", i["code"]))
    left_out = len(said.get("issues", [])) - len(issues)
    extra = []
    flag(extra, "BENCH_ONLY", "bench", "These panels were built alone. Their outer neighbours end in the open. Put what is right here into the plan and build the whole body.", "REVIEW")
    fails = [i for i in issues if i["severity"] == "FAIL"]
    brief = dict(panels=sorted(core), with_neighbours=len(plan["panels"]), fails=len(fails), worst=[f"{i['code']} {i['where']}" + (f" {i['at_mm']}" if i.get("at_mm") else "") for i in fails[:8]], photos=views, build_s=round(built - began), all_s=round(time.time() - began), look_at="bench.jpg", next="Look at bench.jpg, change the plan, bench again with before")
    report = dict(status=result(issues + extra), issues=extra + issues, elsewhere=left_out, body="body", brief=brief)
    write(dst / "report.json", report)
    return report


def lines_and_panels(panels):
    out = {}
    for p, sides in panels.items():
        for n in lines_in(sides):
            out.setdefault(n, set()).add(p)
    return out


def lines_in(sides):
    return {str(x).split(":", 1)[0].strip() for s in sides for x in (s if isinstance(s, list) else [s]) if ":" in str(x)}
