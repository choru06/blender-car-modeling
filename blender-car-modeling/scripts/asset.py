"""From a finished car to a model other people can use: doors, bonnet, gate and wheels of their own, each with its hinge, clean names,
unwrapped, checked and exported in several densities.

asset.json: {"car": "c/Car.blend", "name": "Car", "groups": {"Door front": {"panels": "DoorF* GlassF", "parts": "Handle front*|Door mirror*", "sides": true,
"hinge": "front"}}, "wheels": {"front": "Wheel front*", ...}, "formats": ["glb", "fbx", "usd"], "levels": [2, 1, 0]}"""

from fnmatch import fnmatchcase
from pathlib import Path
import numpy as np
from quality import check, flag, read, result, write

HINGES = dict(front="the front edge", rear="the rear edge", top="the top edge", bottom="the lower edge", centre="its own centre", none="the origin of the car")
USUAL = {
    "Door front": dict(panels="DoorF* SpearF WinF* GlassF StripF", parts="*andle front*|*mirror*|*ard front*", sides=True, hinge="front"),
    "Door rear": dict(panels="DoorR* SpearR Haunch WinR* GlassR StripR", parts="*andle rear*|*ard rear*", sides=True, hinge="front"),
    "Bonnet": dict(panels="Hood*", hinge="rear"),
    "Tailgate": dict(panels="Gate* Ledge* RearGlass Spoil*", hinge="top"),
    "Fuel door": dict(panels="FuelDoor", hinge="front"),
}


def run(src, dst, background):
    spec = read(src)
    ok = {"true_mm", "car", "name", "groups", "wheels", "formats", "levels", "unwrap"}
    check(not set(spec) - ok, "asset.json holds " + ", ".join(sorted(ok)))
    check(spec.get("car"), "asset needs car, the .blend that parts wrote")
    base = src.parent
    car = (base / spec["car"]).resolve(strict=True)
    told = car.parent / "report.json"
    wobbly = [i["where"] for i in read(told).get("issues", []) if i["code"] in ("SHEET_HOLLOW", "SHEET_WAVY", "SHEET_BLOTCHED", "SHEET_NICKED") and i["severity"] == "FAIL"] if told.exists() else []
    check(not wobbly, "The body has wobbly faces: " + ", ".join(wobbly[:6]) + ". No such car is handed over. See references/finish.md")
    groups = spec.get("groups") or USUAL
    for n, g in groups.items():
        check(isinstance(g, dict) and (g.get("panels") or g.get("parts")), f"asset group {n}: needs panels, parts or both, as patterns")
        check((isinstance(g.get("hinge", "none"), str) and g.get("hinge", "none") in HINGES) or (isinstance(g.get("hinge"), list) and len(g["hinge"]) == 3) or (isinstance(g.get("hinge"), dict) and {"at", "axis"} <= set(g["hinge"])), f"asset group {n}: hinge is one of {', '.join(HINGES)}, a point in mm, or the at and axis that structure found")
    levels = [int(k) for k in spec.get("levels", [2, 1, 0])]
    check(levels and all(0 <= k <= 3 for k in levels) and levels == sorted(levels, reverse=True), "asset: levels are subdivision steps from fine to coarse, 0 to 3")
    formats = spec.get("formats", ["glb"])
    check(set(formats) <= {"glb", "fbx", "usd"}, "asset: formats are glb, fbx and usd")
    ask = dst / "ask.json"
    write(ask, dict(name=spec.get("name", "Car"), groups=groups, wheels=spec.get("wheels") or {}, levels=levels, formats=formats, unwrap=spec.get("unwrap", True), true_mm=spec.get("true_mm") or {}))
    background("asset_build.py", [car, ask, dst], None)
    data = read(dst / "made.json")
    issues = []
    for o in data["objects"]:
        if o["bad_faces"]:
            flag(issues, "FACE_WITHOUT_AREA", o["name"], f"{o['bad_faces']} faces have no area", "FAIL" if o["bad_faces"] > 0.01 * o["faces"] else "REVIEW")
        if o["edges_over_two"]:
            flag(issues, "EDGE_WITH_THREE_FACES", o["name"], f"{o['edges_over_two']} edges belong to more than two faces", "REVIEW")
        if spec.get("unwrap", True) and not o["unwrapped"]:
            flag(issues, "NOT_UNWRAPPED", o["name"], "This object has no UV map", "FAIL")
    for k, r in data["stretched"].items():
        flag(issues, "STRETCHED", k, f"The model was {r['was_mm']} mm, the data sheet says {r['true_mm']} mm. It was stretched by {100 * (r['by'] - 1):+.1f} percent" + ("" if abs(r["by"] - 1) < 0.03 else ". That is too much for a finish: repair cameras or scale instead"), "REVIEW" if abs(r["by"] - 1) < 0.03 else "FAIL")
    for n in data["empty_groups"]:
        flag(issues, "GROUP_IS_EMPTY", n, "No panel and no part matches its patterns", "REVIEW")
    for f, why in data["not_written"].items():
        flag(issues, "NOT_EXPORTED", f, why, "FAIL")
    sizes = {f: (dst / f).stat().st_size for f in data["files"]}
    quad = sum(o["quads"] for o in data["objects"]) / max(1, sum(o["faces"] for o in data["objects"]))
    report = dict(status=result(issues), scope="Taken apart for use elsewhere. The shape is that of the car file, nothing is modelled here.", issues=issues, objects=data["objects"], pivots=data["pivots"], densities=data["densities"], files=sizes,
                  brief=dict(objects=len(data["objects"]), moving=[n for n in data["pivots"]], triangles={k: v["triangles"] for k, v in data["densities"].items()}, quads_percent=round(100 * quad), size_mm=data["size_mm"], files=sorted(sizes)))  # fmt: skip
    write(dst / "report.json", report)
    return report
