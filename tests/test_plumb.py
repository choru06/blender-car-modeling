"""A line drawn too far out covers its edge in every photo taken from the front. Photos from above and below give it away"""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(next(p for p in (HERE / "scripts", HERE / "blender-car-modeling" / "scripts") if p.exists())))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import finish  # noqa: E402
import live  # noqa: E402
import plumb  # noqa: E402
import strength  # noqa: E402
from test_finish import plan, sheet  # noqa: E402
from test_witness import camera, photo, true_joint, true_ledge, world  # noqa: E402

CAMS = {"P1": camera(0, 500, 2400), "P2": camera(-500, 2300, 2300), "P3": camera(600, -1200, 2300), "P4": camera(300, 1700, 2300)}  # from above and from below


def swept(lines, ledge=False):
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        world(t, ledge=ledge)
        for v, c in CAMS.items():
            cv.imwrite(str(t / f"{v}.png"), photo(c, ledge=ledge))
        (t / "request.json").write_text(json.dumps({"cameras": CAMS, "images": {v: f"{v}.png" for v in CAMS}}))
        (t / "drawn.json").write_text(json.dumps(lines))
        (t / "plumb.json").write_text(json.dumps({"body": "body", "cameras": "request.json", "images": "request.json", "drawn": "drawn.json"}))
        (t / "out").mkdir()
        r = plumb.run(t / "plumb.json", t / "out")
        return r, (t / "out/strips.jpg").is_file()


def line(z, y=800.0, a=-700, b=700):
    x = np.linspace(a, b, 120)
    return np.c_[x, np.full(120, y), z(x)].tolist()


class Plumb(unittest.TestCase):
    def test_a_line_in_its_place_is_left_alone(self):
        r, _ = swept({"Gap": line(true_joint)})
        self.assertEqual(r["issues"], [])
        self.assertLess(abs(r["lines"][0]["out_mm"]), 2.0)
        self.assertLess(r["brief"]["joints_off_mm"], 2.0)

    def test_the_depth_of_a_line_is_told_by_all_photos_together(self):
        r, shown = swept({"Gap": line(true_joint, 812.0)})
        self.assertEqual([i["code"] for i in r["issues"]], ["LINE_DEPTH"])
        self.assertAlmostEqual(r["lines"][0]["out_mm"], -12.0, delta=2.5)
        self.assertTrue(shown)

    def test_a_crease_that_is_drawn_too_short(self):
        r, _ = swept({"Gap": line(true_joint), "Ledge": line(true_ledge, 800.0, -700, 100)}, ledge=True)
        row = next(x for x in r["lines"] if x["line"] == "Ledge")
        end = next(g for g in row["goes_on"] if g["end"] == "end")
        self.assertGreater(end["mm"], 100)
        self.assertGreater(end["to_mm"][0], 200)
        self.assertIn("LINE_GOES_ON", [i["code"] for i in r["issues"]])

    def test_a_line_that_dies_out_says_so_in_its_profile(self):
        """The plan lets a crease fade over 200 mm at its end. The profile it gets is nothing there, and a fade where the photos still show 20 degrees is told"""
        piece = lambda at, deg: dict(at_mm=at, model_deg=deg, lacks_deg=0.0, unsure_deg=1.0, photos=3, views={v: dict(lacks_deg=0.0, unsure_deg=1.0) for v in "AB"})
        for end, told in ((0.0, False), (20.0, True)):
            row = dict(line="Edge", mm=800.0, crowded=False, pieces=[piece(x, 20.0 if x < 500 else end) for x in range(50, 800, 100)])
            plan, issues = {"folds": {"Edge": {"radius_mm": 8, "fade_mm": [0, 200]}}}, []
            strength.propose([row], plan, issues)
            got = plan["folds"]["Edge"]["turn_deg"]
            self.assertEqual(got[-1], 0.0)
            self.assertGreater(got[0], 15)
            self.assertEqual("CREASE_GOES_ON" in [i["code"] for i in issues], told)

    def test_a_found_width_follows_the_sheets(self):
        x = np.linspace(0, 1000, 80)
        C = {"Low": np.c_[x, 0 * x + 700, 0 * x + 500], "Up": np.c_[x, 0 * x + 700, 0 * x + 518.0]}
        found = live.as_wide(C, {"Up": {"beside": "Low", "mm": 15.0, "found": True}, "Asked": {"beside": "Low", "mm": 15.0}})
        self.assertAlmostEqual(float(np.mean(found["Up"]["mm"])), 18.0, delta=0.3)
        self.assertEqual(found["Asked"]["mm"], 15.0)

    def test_a_line_does_not_grow_past_its_end(self):
        """The squares behind the end of a line may still carry its name. The finished line ends where it was drawn"""
        P, Q, i = sheet()
        cut = [(i(4, b), i(4, b + 1)) for b in range(6)]
        short = np.stack([np.full(80, 160.0), np.linspace(40, 215, 80), np.zeros(80)], 1)
        r = finish.skin(plan(P, Q, ["Wing"] * len(Q), roll=cut, lines={"Edge": (cut, short)}, turn=0.0), {"Edge": short}, [["*", "paint"]], 3)
        got = r["told"]["lines"]["Edge"]
        self.assertLess(got[:, 1].max(), 218)


if __name__ == "__main__":
    unittest.main()
