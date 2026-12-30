"""What comes next. There is one road from a folder of photos to a car that can be handed over, and this looks at a job folder and says where on it the job stands.

Nothing is remembered between two calls. Every tool leaves a folder with result.json behind, and what is there, and what is older than what it was made from, tells the whole story.
So any agent can go on with any job, and nobody has to choose between ninety commands."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path

PICTURES = {".jpg", ".jpeg", ".png", ".webp", ".avif", ".bmp", ".tif", ".tiff"}
STAGES = ("photos", "draft", "body", "true", "faces", "parts", "opens", "hand over")
SIZES = ("length", "width", "height", "wheelbase")
ENOUGH = 8  # photos to begin with
MISS = 4.0  # px on a picture 1000 px wide a photo may miss its clicks by
NEAR = dict(joints_mm=2.5, outline_mm=3.0)  # a body that lies closer to its photos than this may go on to its faces
FACES = ("SHEET_CRUMPLED", "SHEET_WAVY", "SHEET_BLOTCHED", "SHEET_NICKED", "SHEET_HOLLOW", "SHEET_CROSS", "FOLDED_QUAD", "FLOW_ACROSS", "LINE_WOBBLES", "FILLET_TORN")
LEDGER = ".drafts.json"  # what this has written, by its hash. A draft that reads otherwise now belongs to somebody and is left alone


def read(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None


def outputs(job, deep=3):
    """Every folder a tool has left, the oldest first. What a tool made inside its own folder is its own business"""
    out, todo = [], [(Path(job), 0)]
    while todo:
        here, level = todo.pop()
        said = read(here / "result.json") if level else None
        if isinstance(said, dict) and said.get("tool"):
            out.append(dict(folder=here, tool=said["tool"], status=said.get("status"), when=(here / "result.json").stat().st_mtime, codes=said.get("codes") or []))
        elif level < deep:
            todo += [(p, level + 1) for p in sorted(here.iterdir()) if p.is_dir() and not p.is_symlink() and not p.name.startswith(".")]
    return sorted(out, key=lambda r: r["when"])


def pictures(job, made):
    """Photos lie in the job folder or one below it, never in what a tool has made"""
    own = {r["folder"] for r in made}
    homes = [Path(job)] + [p for p in sorted(Path(job).iterdir()) if p.is_dir() and p not in own and p.name != "next" and not p.name.startswith(".")]
    return [f for h in homes for f in sorted(h.iterdir()) if f.is_file() and f.suffix.lower() in PICTURES]


def newest(paths):
    paths = [p for p in paths if p.is_file()]
    return max(paths, key=lambda p: p.stat().st_mtime) if paths else None


def state(job):
    job = Path(job).resolve(strict=True)
    made = [r for r in outputs(job) if r["status"] != "ERROR"]
    of = lambda *tools: [r for r in made if r["tool"] in tools]
    plans = [f for f in job.glob("*.json") if isinstance(read(f), dict) and {"panels", "lines"} <= set(read(f))]  # what an agent has gone on with by hand
    plans += [r["folder"] / "live.json" for r in of("fit", "draw", "fill", "settle", "loops", "pull")] + [r["folder"] / "best/live.json" for r in of("converge")]
    desks = sorted((f.parent for f in [*job.glob("*/desk.log"), *job.glob("*/*/desk.log")] if (f.parent / "draw.json").is_file()), key=lambda f: (f / "draw.json").stat().st_mtime)
    desk = [(f, newest(f.glob("plan*/live.json"))) for f in desks][-1:]  # the drawing that is being worked on, and the last complete plan from it
    plans += [plan for _, plan in desk if plan]
    eyes = [r["folder"] / f for r in of("aim", "trace", "fit") for f in ("request.json",)] + [r["folder"] / "cameras.json" for r in of("pull", "settle")] + [r["folder"] / "best/cameras.json" for r in of("converge")]
    named = [r["folder"] / "request.json" for r in of("aim", "fit")] + [job / "request.json"]
    s = dict(job=job, made=made, of=of, photos=pictures(job, made), car=read(job / "car.json") or {}, plan=newest(plans), cameras=newest(eyes), images=newest(named), body=None, desk=desk[0] if desk else None)
    for r in of("live"):
        if (r["folder"] / "Live.blend").exists():
            s["body"] = dict(folder=r["folder"], when=r["when"], report=read(r["folder"] / "report.json") or {})
    for r in of("converge")[-1:]:
        best = (read(r["folder"] / "report.json") or {}).get("best") or {}
        if best.get("body") and Path(best["body"]).is_dir() and (not s["body"] or r["when"] > s["body"]["when"]):
            s["body"] = dict(folder=Path(best["body"]), when=r["when"], report=read(Path(best["body"]) / "report.json") or {})
    return s


def sizes(car):
    return all(isinstance(car.get(k), (int, float)) and car[k] > 500 for k in SIZES)


def photos(s):
    n = len(s["photos"])
    if n >= ENOUGH and sizes(s["car"]):
        return None
    why = [f"{n} photos, {ENOUGH} are the least to begin with"] if n < ENOUGH else []
    drafts = {}
    if not sizes(s["car"]):
        why.append("car.json lacks the sizes from the data sheet: " + ", ".join(SIZES))
        drafts["car.json"] = {"name": s["car"].get("name", "make, model, year, trim"), "kind": "suv", **{k: s["car"].get(k, 0) for k in SIZES}, "front": 0, "tyre": 0}
    name = s["car"].get("name")
    drafts["gather.json"] = {"car": name or "make, model, year, trim", "focus": ["side", "front", "rear", "high", "package"]}
    return dict(why=why, drafts=drafts, run=[f"gather next/gather.json {fresh(s, 'seen')}"], read="gather.md", then="Save the photos in the folder photos and the sizes in mm in car.json. kind: suv, hatch or wagon. front: from the front axle to the nose. tyre: its height",
                enough="Side, nose, tail and both front and rear corners from more than one distance, and four sizes that are written somewhere")


def misread(s):
    """Photos whose clicks the last fit could not bring together, and the clicks that would help most"""
    last = s["of"]("fit")[-1:]
    if not last or s["plan"] != last[0]["folder"] / "live.json" or s["body"]:
        return None
    rep, eyes = read(last[0]["folder"] / "report.json") or {}, (read(last[0]["folder"] / "request.json") or {}).get("cameras") or {}
    px = {v: r["px"] * 1000 / (eyes.get(v) or {}).get("width", 1000) for v, r in ((rep.get("brief") or {}).get("photos") or {}).items() if isinstance(r, dict) and r.get("px") is not None}
    bad = sorted((v for v in px if px[v] > MISS), key=lambda v: -px[v])
    if not bad:
        return None
    wrong = [i.get("where") for i in rep.get("issues", []) if i.get("code") == "MARK_CONTRADICTS"][:6]
    return dict(why=[f"The clicks in {', '.join(bad)} do not go together: {', '.join(f'{px[v]:.1f}' for v in bad)} px on a picture 1000 px wide"], run=[f"fit next/fit.json {fresh(s, 'fit')}"], read="first-body.md",
                then=f"Read these again in next/fit.json, or drop them: {', '.join(wrong) or 'the marks of these photos'}. Then add what click_next in {show(s, last[0]['folder'])}/report.json asks for", enough=f"Every photo under {MISS:.0f} px at 1000 px width")


def draft(s):
    if s["plan"] and s["cameras"]:
        return misread(s)
    car, seeds = s["car"], s["of"]("seed")
    first = {"kind": car.get("kind") if car.get("kind") in ("suv", "hatch", "wagon") else "suv", **{k: car[k] for k in (*SIZES, "front", "tyre") if car.get(k)}}
    if not seeds:
        return dict(why=["No lines yet, and none has to be drawn: a neutral car of this size is bent onto the photos"], drafts={"seed.json": first}, run=[f"seed next/seed.json {fresh(s, 'seed')}"], read="first-body.md", then="Run next again. It prepares the list of clicks", enough="nodes.png and places.json")
    rel = lambda p: os.path.relpath(p, s["job"] / "next").replace("\\", "/")
    marks = {f"P{i + 1}": {"image": rel(f), "side": "right", "marks": {}} for i, f in enumerate(s["photos"][:16])}
    return dict(why=["The neutral car is there. It needs to know where its corners lie in the photos"], drafts={"fit.json": {"seed": rel(seeds[-1]["folder"]), "photos": marks, "edges": True}}, run=[f"fit next/fit.json {fresh(s, 'fit')}"], read="first-body.md",
                then=f"Open every photo large. side: the side of the car, as its driver sees it, that the photo shows. marks: fifteen to thirty names from {show(s, seeds[-1]['folder'])}/places.json with their pixels, {{\"ho\": [812, 402]}}. Leave out what is hidden. Delete photos you do not use, keep seven or more",
                enough="px under 4 for every photo in the report, and click_next has nothing far off")


def lines(s):
    """The draft has the right proportions and no features. What makes it this car is drawn before the first body, for a body takes ten times as long"""
    last = s["of"]("fit")[-1:]
    if s["body"] or not last or s["plan"] != last[0]["folder"] / "live.json":
        return None
    images = show(s, s["images"] or s["cameras"], "next")
    empty = {"plan": show(s, s["plan"], "next"), "cameras": show(s, s["cameras"], "next"), "images": images, "lines": {}, "drop": [], "inside": {}, "look": {}}
    return dict(why=["Right proportions, but the face of nobody: the lines of this car are missing"], drafts={"draw.json": empty}, run=[f"draw next/draw.json {fresh(s, 'draw')}"], read="draw.md",
                then="Go through the list in draw.md and click thirty to sixty lines, each in two photos, read from enlargements. Look at cells.jpg and the photos in the new folder, mend, and draw again until both are right", enough="Every crease, joint and change of material of this car lies on its photo, every cell of cells.jpg is a part you can name, and nothing is left in the issues")


def tuned(s):
    """Lines from photos are right when the metal between them looks like the car. That is found at the desk, a second for each change, and never with whole bodies"""
    at, plan = s["desk"] or (None, None)
    if plan and s["plan"] == plan:
        if (at / "draw.json").stat().st_mtime < plan.stat().st_mtime + 1:
            return None
        return dict(why=["Lines have moved at the desk since its last complete plan"], run=[f"desk {show(s, at)} whole"], read="desk.md", then="Look at it once more from all sides, look all. Then ask again", enough="The metal looks like this car beside every photo, and nothing is left in the issues of the plan")
    drew = [r for r in s["of"]("draw") if r["folder"] / "live.json" == s["plan"]]
    files = [f for f in [*s["job"].glob("*.json"), *s["job"].glob("next/*.json")] if isinstance((d := read(f)), dict) and {"plan", "cameras", "lines"} <= set(d) and isinstance(d["lines"], dict) and d["lines"]]
    if not drew or not files:
        return None
    return dict(why=["The lines are drawn, and nobody has seen the metal between them yet"], run=[f"desk open {show(s, newest(files))} {fresh(s, 'desk')}"], read="desk.md",
                then="Mend first what the issues of draw name. Then look at the car beside every photo, big forms before small ones, and move the clicks and turns of whatever does not look like it. End with whole", enough="A stranger would name the car from the metal alone, beside every photo")


def body(s):
    if s["body"] and s["body"]["when"] >= s["plan"].stat().st_mtime - 1:
        return None
    if draw := lines(s) or tuned(s):
        return draw
    return dict(why=["The plan is newer than the body" if s["body"] else "Lines, but no metal yet"], run=[f"live {show(s, s['plan'])} {fresh(s, 'body')}"], read="live.md", then="Look at net.jpg first, then at views.jpg. For a look at the proportions put the wheels on: parts.json beside the plan has them, name this body in it", enough="It builds. Faults come later")


def told(s):
    """How far the body lies from its photos, as the last tool measured that has seen it"""
    for r in reversed(s["of"]("converge", "witness")):
        rep = read(r["folder"] / "report.json") or {}
        if r["tool"] == "converge" and Path((rep.get("best") or {}).get("body", "?")) == s["body"]["folder"]:
            best = (rep.get("brief") or {}).get("best") or {}
            return {k: best.get(k) for k in NEAR}, r
        if r["tool"] == "witness" and r["when"] > s["body"]["when"]:
            b = rep.get("brief") or {}
            return dict(joints_mm=b.get("off_mm"), outline_mm=b.get("outline_off_mm")), r
    return None, None


def true(s):
    off, by = told(s)
    if off and all(v is None or v <= NEAR[k] for k, v in off.items()) and any(v is not None for v in off.values()):
        return None
    images = show(s, s["images"] or s["cameras"], "next")
    base = {"plan": show(s, s["plan"], "next"), "cameras": show(s, s["cameras"], "next"), "images": images, "body": show(s, s["body"]["folder"], "next")}
    if off and by["tool"] == "converge":  # the loop has done what it can by itself
        far = ", ".join(f"{k.split('_')[0]} {v} mm" for k, v in off.items() if v is not None and v > NEAR[k])
        loops = [r for r in s["of"]("loops") if r["when"] > by["when"]]
        if not loops:
            return dict(why=[f"converge has come as near as it could: {far}"], drafts={"loops.json": base}, run=[f"loops next/loops.json {fresh(s, 'lines')}"], read="bench.md", then=f"Then build {show(s, by['folder'])}/best/live.json anew with the lines it gives. never_read and LINE_UNSURE name what has to be drawn by hand, with zoom and stroke", enough="Nothing left in LINE_UNSURE")
        return dict(why=[f"Still {far}, and the loop has no better idea"], run=[f"zoom next/zoom.json {fresh(s, 'look')}", f"stroke next/strokes.json {fresh(s, 'drawn')}"], read="strokes.md", then="Draw the lines anew that never_read, LINE_UNSURE and the worst rows of strips.jpg name. A line nobody can see in two photos needs another photo: gather", enough="joints under 2.5 mm, outline under 3")
    return dict(why=["Nobody has held this body against the photos yet"], drafts={"converge.json": {**base, "rounds": 4, "minutes": 240}}, run=[f"converge next/converge.json {fresh(s, 'loop')}"], read="loop.md", then="Open pictures/close.jpg and say what a buyer of the car would see at once", enough="joints under 2.5 mm, outline under 3")


def faces(s):
    bad = [i for i in s["body"]["report"].get("issues", []) if i.get("severity") == "FAIL"]
    if not bad:
        return None
    where = Counter(p for i in bad if i.get("where") for p in {str(i["where"]).split(" / ")[0].split(".")[0]})
    only = [p for p, _ in where.most_common(4)]
    drafts = {"bench.json": {"plan": show(s, s["plan"], "next"), "only": only, "cameras": show(s, s["cameras"], "next"), "images": show(s, s["images"] or s["cameras"], "next")}}
    why = [f"{len(bad)} places no car has: " + ", ".join(f"{c} {n}" for c, n in Counter(i["code"] for i in bad).most_common(4))]
    return dict(why=why, drafts=drafts, run=[f"bench next/bench.json {fresh(s, 'bench')}"], read="sheets.md", then="Ugly metal names a wrong line. Mend the line in the plan, bench again, and build the body with net and anew only when the bench is clean", enough="No FAIL in the report of live",
                worst=[{k: i[k] for k in ("code", "where", "at_mm", "deg", "action") if k in i} for i in sorted(bad, key=lambda i: (i["code"] not in FACES, -float(i.get("deg") or 0)))[:3]])


def parts(s):
    done = [r for r in s["of"]("parts") if r["when"] > s["body"]["when"] and (r["folder"] / "Car.blend").exists()]
    if done:
        return None
    known = next((p for r in reversed(s["of"]("fit")) if (p := read(r["folder"] / "parts.json"))), {}).get("parts", [])  # wheels and wells, for fit knows where the hubs are
    drafts = {} if (s["job"] / "parts.json").exists() else {"parts.json": {"body": show(s, s["body"]["folder"], "next"), "parts": known}}
    return dict(why=["The body holds. Wheels, lamps, glass and trim are missing"], drafts=drafts, run=[f"parts {'parts.json' if not drafts else 'next/parts.json'} {fresh(s, 'car')}"], read="parts.md", then="Each part is a mesh of its own. Look at it beside the photo with shots and car", enough="Nothing in the photos that the car does not have")


def opens(s):
    done = [r for r in s["of"]("structure") if r["when"] > s["body"]["when"]]
    if done and not ({"CANNOT_OPEN", "OUTLINE_OPEN"} & set(done[-1]["codes"])):
        return None
    return dict(why=["Something hits when a door opens" if done else "Nobody has opened a door yet"], drafts={"structure.json": {"body": show(s, s["body"]["folder"], "next")}}, run=[f"structure next/structure.json {fresh(s, 'structure')}"], read="structure.md", then="Look at open.jpg and sections.jpg", enough="Doors, bonnet and tailgate open")


def hand_over(s):
    car = [r for r in s["of"]("parts") if (r["folder"] / "Car.blend").exists()]
    done = [r for r in s["of"]("asset") if car and r["when"] > car[-1]["when"]]
    if done or not car:
        return None
    groups = [r for r in s["of"]("structure")][-1:]
    ask = {"car": show(s, car[-1]["folder"] / "Car.blend", "next"), "name": s["car"].get("name", "Car")}
    if groups and (groups[0]["folder"] / "groups.json").exists():
        ask["groups"] = show(s, groups[0]["folder"] / "groups.json", "next")
    return dict(why=["The car is there, but not in a form others can use"], drafts={"asset.json": ask}, run=[f"asset next/asset.json {fresh(s, 'asset')}"], read="asset.md", then="Open the exported file once in a fresh scene", enough="A checked glb, fbx or usd")


def show(s, path, start="."):
    return os.path.relpath(path, s["job"] / start).replace("\\", "/")


def fresh(s, stem):
    """A folder that is not there yet"""
    n = 1
    while (s["job"] / f"{stem}{n}").exists():
        n += 1
    return f"{stem}{n}"


def where(job):
    """-> where the job stands and what to do, and the input files that go with it"""
    s = state(job)
    for k, stage in enumerate((photos, draft, body, true, faces, parts, opens, hand_over)):
        open_ = stage(s)
        if open_:
            return dict(stage=f"{k + 1} of {len(STAGES)}, {STAGES[k]}", done=list(STAGES[:k]), **open_), s
    return dict(stage="done", done=list(STAGES), why=["Every stage holds. Look at the car once more as its buyer would, beside the photos"], run=[], read="agreed.md"), s


def main(argv):
    if len(argv) != 1 or argv[0] in ("-h", "--help"):
        print('usage: car.py next JOB\nLooks at a job folder, says what to do next and prepares its input in JOB/next')
        return 0 if argv else 1
    job = Path(argv[0])
    if not job.is_dir():
        print(json.dumps(dict(status="ERROR", tool="next", reason=f"{job} is no folder. Make one for this car and put its photos in {job}/photos")))
        return 1
    said, s = where(job)
    ready, home = [], s["job"] / "next"
    mine = read(home / LEDGER) or {}
    of = lambda text: hashlib.sha256(text.encode("utf-8")).hexdigest()
    for name, content in (said.pop("drafts", None) or {}).items():
        at = s["job"] / name if name == "car.json" else home / name
        if at.exists() and mine.get(name) != of(at.read_text(encoding="utf-8")):
            ready.append(f"{show(s, at)} (yours, left as it is)")
            continue
        home.mkdir(exist_ok=True)
        text = json.dumps(content, ensure_ascii=False, indent=1)
        at.write_text(text, encoding="utf-8")
        mine[name] = of(text)
        ready.append(show(s, at))
    if mine:
        (home / LEDGER).write_text(json.dumps(mine), encoding="utf-8")
    said["run"] = [f"car.py {c}" for c in said["run"]]
    print(json.dumps(dict(status="INFO", tool="next", **said, inputs=ready, rules="agreed.md"), ensure_ascii=False))
    return 0
