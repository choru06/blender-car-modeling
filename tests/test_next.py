"""One command says what comes next, whatever an agent finds in a job folder."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
CODE = next(p for p in (HERE / "scripts", HERE / "blender-car-modeling" / "scripts") if p.exists())
sys.path.insert(0, str(CODE))
import route, seed  # noqa: E402

CAR = {"name": "Demo", "kind": "suv", "length": 4300, "width": 1800, "height": 1600, "wheelbase": 2600}


def put(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content), encoding="utf-8")


class Job:
    def __init__(self, home):
        self.home, self.clock = home, 1_000_000_000

    def tick(self, path):
        self.clock += 100
        os.utime(path, (self.clock, self.clock))

    def tool(self, folder, tool, files=(), report=None, **result):
        d = self.home / folder
        put(d / "report.json", report or {})
        for name, content in dict(files).items():
            if content is None:
                (d / name).parent.mkdir(parents=True, exist_ok=True)
                (d / name).write_bytes(b"")
            else:
                put(d / name, content)
            self.tick(d / name)
        put(d / "result.json", {"tool": tool, "status": "REVIEW", **result})
        self.tick(d / "result.json")
        return d

    def said(self):
        return route.where(self.home)[0]


@pytest.fixture
def job(tmp_path):
    (tmp_path / "photos").mkdir()
    for i in range(9):
        (tmp_path / "photos" / f"{i}.jpg").write_bytes(b"x")
    put(tmp_path / "car.json", CAR)
    return Job(tmp_path)


PLAN = {"lines": "lines.json", "panels": {}, "nodes": {}}


def test_an_empty_folder_asks_for_photos_and_sizes(tmp_path):
    said = Job(tmp_path).said()
    assert said["stage"].startswith("1 of 8") and set(said["drafts"]) == {"car.json", "gather.json"} and len(said["why"]) == 2


def test_the_whole_road(job):
    assert job.said()["run"] == ["seed next/seed.json seed1"]
    job.tool("seed1", "seed", status="INFO")
    said = job.said()
    assert said["run"] == ["fit next/fit.json fit1"] and len(said["drafts"]["fit.json"]["photos"]) == 9 and said["drafts"]["fit.json"]["photos"]["P1"]["image"] == "../photos/0.jpg"
    eyes = {"cameras": {"P1": {"width": 2000}, "P2": {"width": 1000}}, "images": {}}
    job.tool("fit1", "fit", {"live.json": PLAN, "request.json": eyes}, {"brief": {"photos": {"P1": {"px": 6.0}, "P2": {"px": 9.0}}}, "issues": [{"code": "MARK_CONTRADICTS", "where": "ho@P2"}]})
    said = job.said()
    assert said["run"] == ["fit next/fit.json fit2"] and "P2" in said["why"][0] and "P1" not in said["why"][0] and "ho@P2" in said["then"]
    job.tool("fit2", "fit", {"live.json": PLAN, "request.json": eyes}, {"brief": {"photos": {"P1": {"px": 6.0}, "P2": {"px": 3.0}}}})
    said = job.said()  # right proportions, no features: the lines of this car come before the first body
    assert said["stage"].startswith("3 of 8") and said["run"] == ["draw next/draw.json draw1"] and said["read"] == "draw.md"
    assert said["drafts"]["draw.json"]["plan"] == "../fit2/live.json" and said["drafts"]["draw.json"]["images"] == "../fit2/request.json"
    job.tool("draw1", "draw", {"live.json": PLAN})
    assert job.said()["run"] == ["live draw1/live.json body1"]  # drawn from a file that is gone
    put(job.home / "next/draw.json", {"plan": "../fit2/live.json", "cameras": "../fit2/request.json", "lines": {"Belt": {"P1": [[0, 0], [9, 9]]}}})
    job.tick(job.home / "next/draw.json")
    said = job.said()  # a line is tuned where it answers in a second, not with whole bodies
    assert said["run"] == ["desk open next/draw.json desk1"] and said["read"] == "desk.md"
    for name in ("desk.log", "draw.json", "plan1/live.json"):
        put(job.home / "desk1" / name, PLAN if "live" in name else {"plan": "", "cameras": "", "lines": {"Belt": {}}})
        job.tick(job.home / "desk1" / name)
    assert job.said()["run"] == ["live desk1/plan1/live.json body1"]
    job.tick(job.home / "desk1/draw.json")
    assert job.said()["run"] == ["desk desk1 whole"]
    put(job.home / "desk1/plan2/live.json", PLAN)
    job.tick(job.home / "desk1/plan2/live.json")
    assert job.said()["run"] == ["live desk1/plan2/live.json body1"]
    fail = {"code": "SHEET_CRUMPLED", "severity": "FAIL", "where": "Door.g1", "deg": 4, "at_mm": [1, 2, 3], "action": "look"}
    body = job.tool("body1", "live", {"Live.blend": None}, {"issues": [fail, {"code": "X", "severity": "REVIEW", "where": "Hood"}]})
    said = job.said()
    assert said["stage"].startswith("4 of 8") and said["run"] == ["converge next/converge.json loop1"] and said["drafts"]["converge.json"]["plan"] == "../desk1/plan2/live.json" and said["drafts"]["converge.json"]["cameras"] == "../fit2/request.json"
    far = {"best": {"body": str(body)}, "brief": {"best": {"joints_mm": 4.1, "outline_mm": 2.0}}}
    job.tool("loop1", "converge", {"best/live.json": PLAN, "best/cameras.json": {}}, far)
    said = job.said()
    assert said["run"] == ["loops next/loops.json lines1"] and "4.1" in said["why"][0]
    near = {"best": {"body": str(body)}, "brief": {"best": {"joints_mm": 1.9, "outline_mm": 2.6}}}
    job.tool("loop2", "converge", {"best/live.json": PLAN, "best/cameras.json": {}}, near)
    said = job.said()
    assert said["stage"].startswith("5 of 8") and said["drafts"]["bench.json"]["only"] == ["Door"] and said["worst"][0]["where"] == "Door.g1", "faces come before parts, and only what fails counts"
    put(body / "report.json", {"issues": []})
    assert job.said()["stage"].startswith("6 of 8")
    job.tool("car1", "parts", {"Car.blend": None})
    assert job.said()["run"] == ["structure next/structure.json structure1"]
    job.tool("structure1", "structure", {"groups.json": {}}, codes=["CANNOT_OPEN"])
    assert "hits" in job.said()["why"][0]
    job.tool("structure2", "structure", {"groups.json": {}})
    said = job.said()
    assert said["run"] == ["asset next/asset.json asset1"] and said["drafts"]["asset.json"]["car"] == "../car1/Car.blend"
    job.tool("asset1", "asset")
    assert job.said()["stage"] == "done"


def test_what_is_older_than_its_source_is_made_again(job):
    job.tool("seed1", "seed")
    job.tool("fit1", "fit", {"live.json": PLAN, "request.json": {}})
    job.tool("body1", "live", {"Live.blend": None}, {"issues": []})
    put(job.home / "live.json", PLAN)  # an agent went on with the plan by hand
    job.tick(job.home / "live.json")
    assert job.said()["run"] == ["live live.json body2"]


def test_an_error_is_no_result(job):
    job.tool("seed1", "seed", status="ERROR")
    assert job.said()["run"] == ["seed next/seed.json seed2"]


def test_drafts_never_overwrite_what_somebody_changed(job, capsys):
    assert route.main([str(job.home)]) == 0
    said = json.loads(capsys.readouterr().out)
    assert said["inputs"] == ["next/seed.json"] and said["run"] == ["car.py seed next/seed.json seed1"]
    route.main([str(job.home)])
    assert json.loads(capsys.readouterr().out)["inputs"] == ["next/seed.json"], "its own draft may be written again"
    put(job.home / "next/seed.json", {"kind": "wagon"})
    route.main([str(job.home)])
    assert "yours" in json.loads(capsys.readouterr().out)["inputs"][0] and json.loads((job.home / "next/seed.json").read_text())["kind"] == "wagon"


def test_the_drafts_are_what_the_tools_take(job):
    """seed and fit read the very files next has written"""
    call = lambda *a: subprocess.run([sys.executable, "-B", str(CODE / "car.py"), *map(str, a)], capture_output=True, text=True, cwd=job.home)
    p = call("next", ".")
    assert p.returncode == 0, p.stderr
    p = call(*json.loads(p.stdout)["run"][0].split()[1:])
    assert p.returncode == 0, p.stdout + p.stderr
    places = json.loads((job.home / "seed1/places.json").read_text(encoding="utf-8"))
    assert {"wf", "ho", "bb"} <= set(places)
    p = call("next", ".")
    said = json.loads(p.stdout)
    assert said["run"] == ["car.py fit next/fit.json fit1"] and "seed1/places.json" in said["then"]
    p = call("fit", "next/fit.json", "fit1")
    assert p.returncode == 1 and "no picture" in p.stdout, p.stdout  # it got as far as the photos, which are none here


def test_every_place_has_words():
    d = seed.plan({"kind": "suv"})
    L, N, *_ = seed.draw(d)
    X = np.array([p for p in N.values()])
    assert np.isfinite(X).all() and set(seed.PLACES) - {"wf", "wr", "awf", "awr"} <= set(N)
    middle = {n for n, p in N.items() if abs(p[1]) < 1}
    assert all("middle" in seed.PLACES[n] for n in middle if n in seed.PLACES)
