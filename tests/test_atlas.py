"""No network, camera or Blender process is needed to inspect the local patch library."""

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

base = Path(__file__).resolve().parents[1] / "blender-car-modeling"
sys.path.insert(0, str(base / "scripts"))
import atlas
import mesh_quality


def test_part_lookup_in_both_languages(capsys):
    cards = json.loads((atlas.ROOT / "index.json").read_text(encoding="utf8"))
    assert len(cards) == len({row["id"] for row in cards}) == 16
    for key, expected in [
        ("도어 손잡이", "handle"),
        ("side mirror", "mirror"),
        ("wheel arch", "arch"),
        ("A필러", "glass"),
    ]:
        assert atlas.find(key, cards)["id"] == expected
    assert atlas.main(["door handle", "--compact"]) == 0
    answer = capsys.readouterr().out
    assert "handle.png" in answer and "https://" not in answer
    assert atlas.main(["unknown area", "--compact"]) == 2


def test_illustrations_and_independent_patch_topology():
    cards = json.loads((atlas.ROOT / "index.json").read_text(encoding="utf8"))
    for item in cards:
        name = item["id"]
        assert (atlas.ROOT / (name + ".md")).is_file()
        with Image.open(atlas.ROOT / (name + ".png")) as png:
            png.verify()
        rows = (atlas.ROOT / (name + ".obj")).read_text(encoding="utf8").splitlines()
        xyz = np.asarray([[float(a) for a in row.split()[1:]] for row in rows if row.startswith("v ")])
        topo = np.asarray([[int(a) - 1 for a in row.split()[1:]] for row in rows if row.startswith("f ")])
        report = mesh_quality.analyse(xyz, topo, [name] * len(topo))
        assert report["boundary_edges"] > 0 and not any(i["severity"] == "FAIL" for i in report["issues"]), name
