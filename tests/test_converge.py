"""The loop that measures, mends and builds again, with tools that only pretend. What counts is what it keeps, what it throws away and what it says about it"""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parents[1]
SCRIPTS = next(p for p in (HERE / "scripts", HERE / "blender-car-modeling" / "scripts") if p.exists())
sys.path.insert(0, str(SCRIPTS))

import converge  # noqa: E402
import shots  # noqa: E402


class Shop:
    """Bodies are numbers in a plan. pull halves what lies beside, strength halves what the creases lack. Some of what they propose does not build, some of it has a price"""

    def __init__(self, breaks=(), price=None, fails=False):
        self.calls, self.breaks, self.price, self.fails, self.built = [], set(breaks), price, fails, 0

    def __call__(self, action, spec, folder):
        folder = Path(folder)
        self.calls.append(action)
        folder.mkdir(parents=True)
        read, put = lambda f: json.loads(Path(f).read_text()), lambda f, x: Path(f).write_text(json.dumps(x))
        out = dict(status="PASS", issues=[])
        if action == "live":
            self.built += 1
            if self.built in self.breaks:
                raise RuntimeError("live: sides do not close")
            state = read(spec)["state"]
            put(folder / "state.json", state)
            out["issues"] = [dict(code="SHEET_WAVY", severity="REVIEW", where="Hood")] * state["bad"]
            out["structure"] = dict(roles=dict(Hood="hood"))
        elif action == "witness":
            state = read(Path(spec["body"]) / "state.json")
            out["lines"] = [dict(line=f"L{i}", photos=3, planned_mm=4, says="joint", off_mm=state["mm"]) for i in range(5)]
            out["outline"], out["asked"] = [dict(photo="P1", off_mm=state["rim"])], dict(body=spec["body"])
        elif action == "strength":
            state = read(Path(spec["body"]) / "state.json")
            put(folder / "turns.json", [dict(line="C", crowded=False, pieces=[dict(lacks_deg=state["deg"], unsure_deg=1, photos=3)] * 3)])
            if spec.get("plan"):
                plan = read(spec["plan"])
                plan["state"]["deg"] /= 2
                put(folder / "live.json", plan)
        elif action == "pull":
            plan, share = read(spec["plan"]), spec["share"]
            stay = spec.get("stay") == ["*"]
            for k in ("rim",) if stay else ("mm", "rim"):
                plan["state"][k] *= 1 - 0.5 * share
            plan["state"]["bad"] += self.price or 0
            put(folder / "live.json", plan)
            put(folder / "cameras.json", {"cameras": {}})
            out["status"] = "FAIL" if self.fails and not stay else "PASS"
        put(folder / "report.json", out)
        return out


class Converge(unittest.TestCase):
    def go(self, shop, **more):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "live.json").write_text(json.dumps(dict(state=dict(mm=4.0, rim=6.0, deg=12.0, bad=1))))
            (tmp / "cams.json").write_text(json.dumps({"cameras": {}}))
            (tmp / "p.jpg").write_bytes(b"x")
            (tmp / "c.json").write_text(json.dumps(dict(plan="live.json", cameras="cams.json", images={"P1": "p.jpg"}, pictures=False, **more)))
            (tmp / "out").mkdir()
            report = converge.run((tmp / "c.json").resolve(), (tmp / "out").resolve(), shop)
            best = json.loads((tmp / "out" / "best" / "live.json").read_text())["state"]
            self.assertTrue((tmp / "out" / "best" / "cameras.json").exists())
        return report, best

    def test_it_goes_on_from_the_best(self):
        report, best = self.go(Shop(), rounds=3)
        self.assertEqual([r["kept"] for r in report["rounds"]], [True] * 4)
        self.assertAlmostEqual(best["mm"], 0.5)
        self.assertAlmostEqual(best["deg"], 1.5)
        self.assertLess(report["brief"]["best"]["outline_mm"], report["brief"]["first"]["outline_mm"])

    def test_a_plan_that_does_not_build_is_tried_half_the_way(self):
        report, best = self.go(Shop(breaks=[2]), rounds=1)
        self.assertEqual([(r["round"], r["kept"]) for r in report["rounds"]], [("0", True), ("1", False), ("1-half", True)])
        self.assertIn("did not build", report["rounds"][1]["why"])
        self.assertAlmostEqual(best["mm"], 3.0)

    def test_nearer_lines_do_not_buy_wobbly_sheets(self):
        report, best = self.go(Shop(price=4), rounds=5)
        kept = [r for r in report["rounds"] if r["kept"]]
        self.assertTrue(all("pull" not in r["did"] for r in kept))
        self.assertLessEqual(best["bad"], 1)
        self.assertLess(best["deg"], 12, "what the creases lacked was mended all the same")

    def test_lines_that_are_as_good_as_the_photos_stay(self):
        report, best = self.go(Shop(fails=True), rounds=1, moves=[["pull"]])
        self.assertEqual((best["mm"], best["rim"]), (4.0, 3.0))
        self.assertEqual(report["rounds"][1]["did"], ["outline"])

    def test_it_goes_on_where_an_earlier_run_stopped(self):
        """The best body of the first run is not built and not measured again"""
        with tempfile.TemporaryDirectory() as tmp:
            tmp, shop = Path(tmp).resolve(), Shop()
            (tmp / "live.json").write_text(json.dumps(dict(state=dict(mm=4.0, rim=6.0, deg=12.0, bad=1))))
            (tmp / "cams.json").write_text(json.dumps({"cameras": {}}))
            (tmp / "p.jpg").write_bytes(b"x")
            ask = dict(images={"P1": "p.jpg"}, pictures=False, rounds=1)
            for name, more in (("one", dict(plan="live.json", cameras="cams.json")), ("two", {"from": "one"})):
                (tmp / f"{name}.json").write_text(json.dumps({**ask, **more}))
                (tmp / name).mkdir()
                (tmp / name / "report.json").unlink(missing_ok=True)
                report = converge.run(tmp / f"{name}.json", tmp / name, shop)
            self.assertEqual(shop.calls.count("live"), 3)
            self.assertAlmostEqual(json.loads((tmp / "two" / "best" / "live.json").read_text())["state"]["mm"], 1.0)
            self.assertEqual(report["rounds"][0]["joints_mm"], 2.0)

    def test_nothing_better_is_said(self):
        report, best = self.go(Shop(price=9), rounds=2, moves=[["pull"]])
        self.assertEqual(best, dict(mm=4.0, rim=6.0, deg=12.0, bad=1))
        self.assertEqual([i["code"] for i in report["issues"]], ["NOTHING_BETTER"])


class Relaid(unittest.TestCase):
    def test_parts_that_came_out_badly_get_other_squares(self):
        """Same lines, a net of its own for every part that folded. No photo is asked in between, and in the end the plan names all nets and asks for none anew"""
        asked = []

        class Weaver(Shop):
            def __call__(self, action, spec, folder):
                if action != "live":
                    return super().__call__(action, spec, folder)
                plan = json.loads(Path(spec).read_text())
                asked.append((plan.get("anew"), len(plan.get("net", ()))))
                assert all((Path(spec).parent / x / "net.npz").exists() for x in plan.get("net", ()))
                out = super().__call__(action, spec, folder)
                bad = 3 if len(asked) == 1 else 1 if plan.get("anew") else 0
                out["issues"] = [dict(code="SHEET_CRUMPLED", severity="FAIL", where="Shelf")] * bad
                (Path(folder) / "net.npz").write_bytes(b"x")
                (Path(folder) / "report.json").write_text(json.dumps(out))
                return out

        shop = Weaver()
        report, _ = Converge.go(self, shop, rounds=1, moves=[["squares"]], lay=3)
        self.assertEqual(asked, [(None, 0), ("hurt", 1), ("hurt", 2), ("hurt", 3), (None, 4)])
        self.assertEqual(shop.calls.count("witness"), 2)
        self.assertTrue(report["rounds"][1]["kept"], report["rounds"])


class Stopped(unittest.TestCase):
    def test_a_command_the_system_killed_runs_again(self):
        """Out of memory says nothing about the car. Once more, and only then is the round lost"""
        import subprocess
        from types import SimpleNamespace
        from unittest import mock

        import car

        for kills in (1, 2):
            with tempfile.TemporaryDirectory() as tmp:
                out, left = Path(tmp) / "strength", [kills]

                def run(cmd, **_):
                    out.mkdir(parents=True, exist_ok=False)
                    if left[0]:
                        left[0] -= 1
                        return SimpleNamespace(returncode=-9, stdout="")
                    (out / "report.json").write_text('{"status": "PASS"}')
                    return SimpleNamespace(returncode=0, stdout="")

                with mock.patch.object(subprocess, "run", run):
                    if kills == 1:
                        self.assertEqual(car.another("blender")("strength", {}, out)["status"], "PASS")
                    else:
                        self.assertRaisesRegex(RuntimeError, "memory", car.another("blender"), "strength", {}, out)


class Brittle:
    """A body with one line that belongs 4 mm higher. Pull says so, but the metal near x = 500 breaks as soon as the line moves there"""

    def __call__(self, action, spec, folder):
        folder = Path(folder)
        folder.mkdir(parents=True)
        put = lambda f, x: Path(f).write_text(json.dumps(x))
        plan_of = lambda f: (json.loads(Path(f).read_text()), Path(f).parent)
        out = dict(status="PASS", issues=[])
        if action == "live":
            plan, at = plan_of(spec)
            X = np.array(json.loads((at / plan["lines"]).read_text())["A"])
            put(folder / "A.json", X.tolist())
            if np.interp(500, X[:, 0], X[:, 2]) > 902:
                out["issues"] = [dict(code="SHEET_NICKED", severity="FAIL", where="Hood", at_mm=[500, 700, 900])]
        elif action == "witness":
            X = np.array(json.loads((Path(spec["body"]) / "A.json").read_text()))
            out["lines"] = [dict(line="A", photos=3, planned_mm=4, says="joint", off_mm=float(abs(z - 904))) for z in X[:, 2]]
        elif action == "pull":
            plan, at = plan_of(spec["plan"])
            X = np.array(json.loads((at / plan["lines"]).read_text())["A"])
            put(folder / "lines.json", {"A": (X + [0, 0, 4]).tolist()})
            put(folder / "live.json", {**plan, "lines": "lines.json", "nodes": dict(a=[500.0, 700, 904], b=[0.0, 700, 904])})
            put(folder / "cameras.json", {"cameras": {}})
        put(folder / "report.json", out)
        return out


class Mended(unittest.TestCase):
    def test_what_broke_stays_as_it_was_and_the_rest_is_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp).resolve()
            put = lambda f, x: (tmp / f).write_text(json.dumps(x))
            put("lines.json", {"A": [[x, 700, 900] for x in range(0, 2001, 20)]})
            put("live.json", dict(lines="lines.json", nodes=dict(a=[500, 700, 900], b=[0, 700, 900]), panels={}, folds={"A": dict(turn_deg=5)}))
            put("cams.json", {"cameras": {}})
            (tmp / "p.jpg").write_bytes(b"x")
            put("c.json", dict(plan="live.json", cameras="cams.json", images={"P1": "p.jpg"}, pictures=False, rounds=1, moves=[["pull"]]))
            (tmp / "out").mkdir()
            report = converge.run(tmp / "c.json", tmp / "out", Brittle())
            self.assertEqual([(r["round"], r["kept"]) for r in report["rounds"]], [("0", True), ("1", False), ("1-mended", True)])
            plan = json.loads((tmp / "out" / "best" / "live.json").read_text())
            X = np.array(json.loads((tmp / "out" / "best" / plan["lines"]).resolve().read_text())["A"])
            self.assertAlmostEqual(float(np.interp(500, X[:, 0], X[:, 2])), 900)
            self.assertAlmostEqual(float(X[-1, 2]), 904)
            self.assertLess(np.abs(np.diff(X[:, 2], 2)).max(), 0.15, "it goes over from one to the other calmly")
            self.assertEqual((plan["nodes"]["a"][2], plan["nodes"]["b"][2]), (900, 904))


    def test_a_crown_and_what_the_outlines_said_come_back_with_the_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp).resolve()
            for k, up in (("old", 0), ("new", 8)):
                at = tmp / k
                at.mkdir()
                put = lambda f, x: (at / f).write_text(json.dumps(x))
                put("lines.json", {"A": [[x, 700, 900 + up] for x in range(0, 2001, 20)]})
                crown = {"Crown": dict(panel="Roof", points_mm=[[x, 500, 950 + up] for x in range(0, 2001, 50)])}
                put("rim.json", [dict(at=[x, y, 950], mm=up, panel="Roof") for x in (450, 1800) for y in (500, -500)])
                put("live.json", dict(lines="lines.json", nodes={}, panels={}, surface=dict(rim="rim.json"), ridges={**crown, **({"Fresh": dict(panel="Side", points_mm=[[400, 600, 800], [600, 600, 800]])} if up else {})}))
            (tmp / "out").mkdir()
            plan = json.loads(converge.soothe(tmp / "new" / "live.json", tmp / "old" / "live.json", [[500, 500, 950]], tmp / "out").read_text())
            X = np.array(plan["ridges"]["Crown"]["points_mm"])
            self.assertEqual((np.interp(500, X[:, 0], X[:, 2]), X[-1, 2]), (950, 958))
            self.assertNotIn("Fresh", plan["ridges"])
            rim = json.loads((tmp / "out" / plan["surface"]["rim"]).read_text())
            self.assertEqual(sorted((f["at"][0], f["mm"]) for f in rim), [(450, 0), (450, 0), (1800, 8), (1800, 8)])


class Picky:
    """Two lines meet in a corner, a helper line starts there. Pull puts A right and B wrong"""

    true = dict(A=904.0, B=700.0)

    def __call__(self, action, spec, folder):
        folder = Path(folder)
        folder.mkdir(parents=True)
        put = lambda f, x: Path(f).write_text(json.dumps(x))
        plan_of = lambda f: (json.loads(Path(f).read_text()), Path(f).parent)
        out = dict(status="PASS", issues=[])
        if action == "live":
            plan, at = plan_of(spec)
            put(folder / "drawn.json", json.loads((at / plan["lines"]).read_text()))
            put(folder / "flat.json", plan["surface"].get("bowls", []))
        elif action == "witness":
            L = json.loads((Path(spec["body"]) / "drawn.json").read_text())
            flat = json.loads((Path(spec["body"]) / "flat.json").read_text())
            out["dents"] = [dict(panel=p, wide_mm=160 if p in flat and p == "P" else 200) for p in ("P", "Q")]  # P bends one way when it is told to, Q does not
            off = lambda n, i: float(np.mean(np.abs(np.array(L[n])[20:, i] - self.true[n])))
            out["lines"] = [dict(line="A", photos=3, planned_mm=None, says="no joint", off_mm=None, edge_mm=None, crease_mm=[None, off("A", 2)]), dict(line="B", photos=3, planned_mm=4, says="joint", off_mm=off("B", 1))]
        elif action == "pull":
            plan, at = plan_of(spec["plan"])
            L = {n: np.array(X) for n, X in json.loads((at / plan["lines"]).read_text()).items()}
            put(folder / "lines.json", {n: (X + dict(A=[0, 0, 4], B=[0, 9, 0], F_h=[0, 0, 4])[n]).tolist() for n, X in L.items()})
            put(folder / "live.json", {**plan, "surface": {"bowls": ["P", "Q"]}, "lines": "lines.json", "nodes": dict(a=[0.0, 700, 904], b=[1000.0, 700, 904], c=[0.0, 709, 300])})
            put(folder / "cameras.json", {"cameras": {}})
        put(folder / "report.json", out)
        return out


class Sifted(unittest.TestCase):
    def test_only_the_lines_that_came_nearer_are_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp).resolve()
            put = lambda f, x: (tmp / f).write_text(json.dumps(x))
            t = np.linspace(0, 1, 101)[:, None]
            seg = lambda a, b: (np.array(a) + t * (np.array(b, float) - a)).tolist()
            put("lines.json", {"A": seg([0, 700, 900], [1000, 700, 900]), "B": seg([0, 700, 900], [0, 700, 300]), "F_h": seg([1000, 700, 900], [1000, 700, 300])})
            panels = dict(P=["A: a > b", "F_h: b > d", "d > c", "B: c > a"])
            put("live.json", dict(lines="lines.json", nodes=dict(a=[0, 700, 900], b=[1000, 700, 900], c=[0, 700, 300], d="F_h@1"), panels=panels, folds={}, surface={}))
            put("cams.json", {"cameras": {}})
            (tmp / "p.jpg").write_bytes(b"x")
            put("c.json", dict(plan="live.json", cameras="cams.json", images={"P1": "p.jpg"}, pictures=False, rounds=1, moves=[["pull"]]))
            (tmp / "out").mkdir()
            report = converge.run(tmp / "c.json", tmp / "out", Picky())
            self.assertEqual([(r["round"], r["kept"]) for r in report["rounds"]], [("0", True), ("1", False), ("1-sifted", True)])
            plan = json.loads((tmp / "out" / "best" / "live.json").read_text())
            L = {n: np.array(X) for n, X in json.loads((tmp / "out" / "best" / plan["lines"]).resolve().read_text()).items()}
            self.assertAlmostEqual(float(L["A"][60, 2]), 904, msg="a round crease counts like any other line")
            self.assertEqual(plan["surface"]["bowls"], ["P"], "what cured a hollow is kept with the better lines")
            self.assertLess(np.abs(L["B"][:, 1] - 700).max(), 1e-6, "what got worse is let go")
            self.assertAlmostEqual(float(np.linalg.norm(L["A"][0] - L["B"][0])), 0, msg="the corner both share stays closed")
            self.assertAlmostEqual(float(np.linalg.norm(L["A"][-1] - L["F_h"][0])), 0, msg="a line nobody measured follows")
            self.assertEqual(plan["nodes"]["b"][2], 904)
            self.assertEqual(plan["nodes"]["a"], [0, 700, 900])


class Numbers(unittest.TestCase):
    def test_a_round_crease_that_lies_wrong_is_heard(self):
        """Joints and edges as before, and a haunch 18 mm beside its place: that body is worse"""
        with tempfile.TemporaryDirectory() as tmp:
            tmp, got = Path(tmp), []
            (tmp / "report.json").write_text(json.dumps({"issues": []}))
            for far in (18.0, 2.0):
                (tmp / "w").mkdir(exist_ok=True)
                (tmp / "w" / "report.json").unlink(missing_ok=True)
                rows = [dict(photos=5, planned_mm=4, says="joint", off_mm=2.0), dict(photos=5, planned_mm=None, says="no joint", off_mm=None, crease_mm=[-far, None, -far])]
                (tmp / "w" / "report.json").write_text(json.dumps({"lines": rows}))
                got.append(converge.measured(tmp, tmp / "w"))
            self.assertGreater(got[0]["creases_mm"], 10)
            self.assertLess(converge.loss(got[1]), 0.9 * converge.loss(got[0]))


class Shots(unittest.TestCase):
    def test_the_same_place_is_cut_out_of_photo_and_picture(self):
        """The picture shows a box of the photo at another scale. A mark on the car has to come out in the middle of both squares"""
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]], [0, -4, 1]
        c = dict(matrix_world=M.tolist(), f_px=1000.0, width=1200, height=800)
        P = np.array([300.0, 0, 1200])  # 4 m away: 75 px to the right of the middle, 50 up
        photo = np.zeros((800, 1200, 3), np.uint8)
        cv.circle(photo, (675, 350), 6, (255,) * 3, -1)
        box, k = [400, 200], 1.7
        part = cv.warpAffine(photo, np.array([[k, 0, -box[0] * k], [0, k, -box[1] * k]]), (900, 700))
        for im, z, b in ((photo, 1.0, [0, 0]), (part, k, box)):
            y, x = np.nonzero(shots.cut(im, z, b, c, P, 200.0)[..., 0] > 128)
            self.assertLess(np.hypot(x.mean() - shots.SIDE / 2, y.mean() - shots.SIDE / 2), 2.0)


if __name__ == "__main__":
    unittest.main()
