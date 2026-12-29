"""Calm lines, edge snapping, the search for missed lines, film stills, reference coverage and cage helpers."""

from pathlib import Path
import json, sys
import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import cage, flowline, frames, gather, hunt, snap
import shell_net as net
from quality import project, projection

T = np.linspace(0, 1, 161)


def put(path, data):
    path.write_text(json.dumps(data), encoding="utf8")
    return path


def test_car_lines_are_straight_or_calm():
    flat = np.c_[T * 1200, 0 * T + 600, 0 * T]
    arc = flat + np.c_[0 * T, 0 * T, 90 * T * (1 - T)]
    once = flat + np.c_[0 * T, 0 * T, 30 * np.sin(2 * np.pi * T)]
    wavy = flat + np.c_[0 * T, 0 * T, 8 * np.sin(6 * np.pi * T)]
    assert [flowline.waves(p)[0] for p in (flat, arc)] == [0, 0]
    assert flowline.waves(once)[0] == 1 and flowline.waves(wavy)[0] > 3
    big = flat + np.c_[0 * T, 0 * T, 45 * np.sin(6 * np.pi * T)]
    assert flowline.waves(big)[0] > 3, "A large wave is no corner"
    nibbled = arc + np.c_[0 * T, 0 * T, 1.6 * np.sin(np.arange(161) * 1.1)]
    corner = np.vstack([flat[:80], flat[79] + np.c_[0 * T[:80], 0 * T[:80], -T[:80] * 900]])
    assert flowline.rough(nibbled)[0] > 0.8 > flowline.rough(arc)[0]
    assert flowline.rough(corner)[0] < 0.8 and flowline.waves(corner)[0] <= 1


def test_mirror_and_exceptions():
    across = np.c_[1900 - 60 * (2 * T - 1) ** 2, 600 * (1 - 2 * T), 0 * T + 700]
    bent = across + np.c_[0 * T, 0 * T, 20 * T]
    issues = []
    flowline.audit(dict(good=(across, False), bad=(bent, False)), issues)
    assert [(i["code"], i["where"]) for i in issues] == [("NOT_MIRRORED", "bad")]
    with pytest.raises(ValueError):
        flowline.excuses({"bad": "because"}, {"bad"})
    assert flowline.excuses({"bad": dict(reason="One sided exhaust cut-out", seen_in=["rear.jpg"])}, {"bad"}) == {"bad"}


def test_door_gap_rides_over_the_ridges():
    z = 1100 - 750 * T
    gap = np.c_[260 + 12 * T * (1 - T), 760 + 100 * T + 14 * np.sin(5 * np.pi * T), z]
    issues = []
    flowline.audit(dict(Gap=(gap, False)), issues)
    assert [i["code"] for i in issues] == ["WAVY_LINE"]
    flowline.audit(dict(Gap=(gap, False)), quiet := [], over={"Gap"})
    assert not quiet
    flowline.audit(dict(Gap=(gap + np.c_[12 * np.sin(5 * np.pi * T), 0 * T, 0 * T], False)), bad := [], over={"Gap"})
    assert bad, "Shaky from the side is wrong for every line"


def camera(eye, look, f=1500, size=(1600, 1000)):
    z = np.subtract(eye, look).astype(float)
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    m = np.eye(4)
    m[:3] = np.c_[x, np.cross(z, x), z, eye]
    return dict(width=size[0], height=size[1], f_px=f, principal=[size[0] / 2, size[1] / 2], matrix_world=m.tolist())


@pytest.fixture
def scene(tmp_path):
    """One dark gap on a grey car side, photographed four times. Nothing else is known."""
    truth = np.c_[-800 + 1600 * T, 820 + 40 * T * (1 - T), 800 + 160 * T * (1 - T)]
    cams = dict(A=camera((-4, 5, 1.4), (0, 0.8, 0.8)), B=camera((0.2, 6, 1.0), (0, 0.8, 0.8)),
                C=camera((4, 4.5, 1.7), (0, 0.8, 0.8)), D=camera((1.5, 5, 2.8), (0, 0.8, 0.8)))  # fmt: skip
    rng = np.random.default_rng(4)
    for n, c in cams.items():
        im = np.full((1000, 1600), 128, np.uint8)
        q = project(projection(c), truth / 1000)
        cv.polylines(im, [np.round(q * 16).astype(int).reshape(-1, 1, 2)], False, 30, 5, cv.LINE_AA, 4)
        im = np.clip(im + rng.normal(0, 4, im.shape), 0, 255).astype(np.uint8)
        cv.imwrite(str(tmp_path / f"{n}.png"), im)
    return tmp_path, truth, cams


def spread(a, b):
    b = snap.even(np.asarray(b), 3000)
    return np.array([np.linalg.norm(b - q, axis=1).min() for q in np.asarray(a)])


def test_snap_repairs_a_shaky_line(scene):
    root, truth, cams = scene
    rough = truth + 7 * np.sin(T * 9)[:, None] * [0.2, 1, 1] + [0, 6, -5]
    path = dict(id="Gap", family="doors", type="shut", side="paired", mirror=True, source="test", marks_mm=rough.tolist())
    put(root / "paths.json", dict(cameras=cams, paths=[path]))
    src = put(root / "snap.json", dict(request="paths.json", images={n: n + ".png" for n in cams}, lines={"Gap": dict(edge="gap", window_px=14)}))
    (root / "out").mkdir()
    r = snap.run(src, root / "out")
    made = json.loads((root / "out/request.json").read_text())["paths"][0]["marks_mm"]
    assert np.percentile(spread(made, truth), 95) < 2.5 < np.median(spread(rough, truth))
    row = r["lines"]["Gap"]
    assert row["bends"] == 0 and row["control"] <= 5 and max(row["held_out_px"].values()) < 1.5


def test_snap_starts_from_unmatched_clicks(scene):
    root, truth, cams = scene
    rng = np.random.default_rng(2)
    clicks = {n: (project(projection(cams[n]), truth[rng.choice(161, 7, False)] / 1000) + rng.normal(0, 2, (7, 2))).tolist() for n in "ABC"}
    put(root / "paths.json", dict(cameras=cams, paths=[dict(id="Other", marks_mm=[[0, 0, 0], [1, 0, 0]])]))
    new = dict(id="Gap", family="doors", type="shut", side="paired", mirror=True, source="test", start_mm=[[-600, 700, 900], [700, 700, 900]], clicks=clicks)
    src = put(root / "snap.json", dict(request="paths.json", images={n: n + ".png" for n in cams}, new=[new], lines={"Gap": dict(edge="gap", window_px=12)}))
    (root / "out").mkdir()
    snap.run(src, root / "out")
    made = json.loads((root / "out/request.json").read_text())["paths"][-1]["marks_mm"]
    assert np.percentile(spread(made, truth)[4:-4], 90) < 4
    new["clicks"] = dict(A=clicks["A"])
    put(src, dict(request="paths.json", images={n: n + ".png" for n in cams}, new=[new], lines={}))
    with pytest.raises(ValueError, match="one picture"):
        snap.run(src, root / "out")


def test_snap_keeps_lines_together(scene):
    root, truth, cams = scene
    frame = dict(family="doors", type="shut", side="paired", mirror=True, source="test")
    rough = truth + 5 * np.sin(np.pi * T)[:, None] * [0, 1, 1]
    paths = [dict(frame, id="Gap", marks_mm=rough.tolist()), dict(frame, id="Post", marks_mm=[[800, 820, 400], [800, 820, 1200]])]
    put(root / "paths.json", dict(cameras=cams, paths=paths))
    src = put(root / "snap.json", dict(request="paths.json", images={n: n + ".png" for n in cams}, lines={"Gap": dict(edge="gap", window_px=10)}))
    (root / "out").mkdir()
    snap.run(src, root / "out")
    made = np.array(json.loads((root / "out/request.json").read_text())["paths"][0]["marks_mm"])
    assert np.linalg.norm(made[-1] - truth[-1]) < 2, "The end lay on the post and must stay there"
    assert np.percentile(spread(made, truth), 95) < 3


def test_hunt_marks_only_what_is_not_drawn(scene):
    root, truth, cams = scene
    frame = dict(family="doors", type="shut", side="paired", mirror=True, source="test")
    box = [[-1000, 800, 500], [1000, 800, 500]], [[-1000, 800, 1200], [1000, 800, 1200]]
    paths = [dict(frame, id=f"Edge{k}", marks_mm=b) for k, b in enumerate(box)]
    for drawn, extra in ((False, []), (True, [dict(frame, id="Gap", marks_mm=truth.tolist())])):
        put(root / "paths.json", dict(cameras=cams, paths=paths + extra))
        src = put(root / "hunt.json", dict(request="paths.json", images={"B": "B.png"}, found={}))
        out = root / f"out{drawn}"
        out.mkdir()
        r = hunt.run(src, out)
        assert bool(r["edges"]["B"]) != drawn, r["edges"]
    issues = []
    assert set(hunt.answered(dict(shoulder=["Gap"], hood_ribs="none, looked at A and C"), {"Gap"}, issues)) == set(hunt.CHECKLIST) - {"shoulder", "hood_ribs"}
    with pytest.raises(ValueError):
        hunt.answered(dict(shoulder=["Missing"]), {"Gap"}, issues)


def test_frames_keeps_new_views_and_drops_blur(tmp_path):
    out = cv.VideoWriter(str(tmp_path / "film.avi"), cv.VideoWriter_fourcc(*"MJPG"), 20, (640, 360))
    for seed, speed in ((1, 5), (2, 0)):
        rng = np.random.default_rng(seed)
        page = np.full((400, 1600, 3), rng.integers(60, 180, 3), np.uint8)
        for _ in range(220):
            p = rng.integers(0, (1500, 380))
            cv.rectangle(page, p.tolist(), (p + rng.integers(10, 70, 2)).tolist(), rng.integers(0, 255, 3).tolist(), -1)
        for k in range(60):
            im = page[20:300, 50 + k * speed : 690 + k * speed].copy()
            if seed == 1 and 20 < k < 30:
                im = cv.blur(im, (41, 1))
            f = np.zeros((360, 640, 3), np.uint8)
            f[40:320] = im
            out.write(f)
    out.release()
    (tmp_path / "out").mkdir()
    r = frames.run(put(tmp_path / "f.json", dict(videos=[dict(file="film.avi", source="test", variant="x", every_s=0.25)])), tmp_path / "out")
    shots = [s["shot"] for s in r["stills"]]
    assert len(set(shots)) == 2 and shots.count("1-2") == 1 and shots.count("1-1") >= 3
    assert all(s["size"][1] <= 284 for s in r["stills"]) and not any(1.0 < s["at_s"] < 1.45 for s in r["stills"])


def test_gather_turns_doubts_into_searches(tmp_path):
    put(tmp_path / "read.json", dict(issues=[dict(code="KNOWN_UNKNOWN", where="Grille depth")]))
    pile = [dict(url=f"u{k}", origin="one shoot", kind="photo", variant="x", shows=["side"]) for k in range(9)]
    src = put(tmp_path / "g.json", dict(car="Bench", items=pile, reports=["read.json"], exhausted=dict(low="no such film exists")))
    (tmp_path / "out").mkdir()
    r = gather.run(src, tmp_path / "out")
    assert r["coverage"]["side"]["have"] == 1, "Nine crops of one shoot are one source"
    assert r["next"][0]["cell"] == "face_depth" and r["next"][0]["search"]
    assert "low" not in {t["cell"] for t in r["next"]}


def test_focused_reference_search_by_question(tmp_path):
    items = [dict(url="ad", variant="current", kind="photo", shows=["side"], reflection="low"),
             dict(url="held", kind="film", shows=["side"], use="check"),
             dict(url="old", kind="film", shows=["jamb"], fits=False)]
    src = put(tmp_path/"ref.json",dict(car="Example",items=items,focus=["side","jamb","driver","structure"]))
    (tmp_path/"out").mkdir()
    result = gather.run(src,tmp_path/"out")
    assert result["brief"]["cells"] == 4 and result["brief"]["films"] == 0
    assert result["coverage"]["side"]["have"] == result["coverage"]["side"]["low_reflection"] == 1
    terms = {t["cell"]:" ".join(t["search"]) for t in result["next"]}
    assert "patent" in terms["side"] and "press" in terms["side"]
    assert "DIY" in terms["jamb"] and "used car" in terms["jamb"]
    assert "road test" in terms["driver"] and "body repair" in terms["structure"]


def test_layout_names_missing_lines_at_once(tmp_path):
    whole = cage.merge(dict(layout="hatch", drop=["Nose*", "Tail*"]), tmp_path)
    assert whole["panels"] and not any(k.startswith(("Nose", "Tail")) for k in whole["panels"])
    lines = cage.Lines({"Belt.direct": dict(points_mm=[[0, 700, 900], [900, 700, 950]], cyclic=False)}, {})
    with pytest.raises(ValueError) as e:
        cage.complete(whole, lines)
    assert "Sill" in str(e.value) and "RoofSide" in str(e.value) and "Belt (" not in str(e.value)
    with pytest.raises(ValueError):
        cage.merge(dict(layout="hatch", drop=["Wing*"]), tmp_path)


def test_ends_do_not_depend_on_drawing_direction():
    a = [[-900, 800, 300], [0, 820, 700], [800, 700, 500]]
    for pts in (a, a[::-1]):
        lines = cage.Lines({"L.direct": dict(points_mm=pts, cyclic=False)}, {})
        get = lambda w: cage.locate("L@" + w, lines, {})
        assert np.allclose(get("front"), a[0]) and np.allclose(get("rear"), a[2]) and np.allclose(get("lower"), a[0])
        assert np.allclose(get("top"), a[1], atol=1) and get("front+0.1")[0] < -600


def test_five_corners_get_a_pole():
    ring = np.array([[0, 0, 0], [300, 0, 0], [420, 0, 200], [150, 0, 420], [-120, 0, 200]], float)
    side = lambda i, j: dict(path=net.Path(f"s{i}", np.linspace(ring[i], ring[j], 9)), a=0.0, b=1.0, bridge=False, free=False)
    five = dict(id="Lamp", sides=[[side(0, 1)], [side(1, 2)], [side(2, 3)], [side(3, 4), side(4, 0)]])
    out, notes = cage.true_corners([five])
    assert notes == [dict(panel="Lamp", corners=5)] and [p["id"] for p in out] == [f"Lamp.{k}" for k in range(1, 6)]
    assert all(len(p["sides"]) == 4 for p in out) and not cage.corner_faults(out)


def numeric_limit(pts, quads, sharp, rounds):
    """Plain Catmull-Clark with semi-sharp edges, written independently of the tool."""
    pts, quads, sharp = np.asarray(pts, float), np.asarray(quads), dict(sharp)
    for _ in range(rounds):
        faces = {}
        for f, q in enumerate(quads):
            for k in range(4):
                faces.setdefault(tuple(sorted((int(q[k]), int(q[(k + 1) % 4])))), []).append(f)
        mid = pts[quads].mean(1)
        edge, ids = [], {}
        for e, fs in faces.items():
            s = np.inf if len(fs) == 1 else sharp.get(e, 0)
            hard = pts[list(e)].mean(0)
            soft = (pts[e[0]] + pts[e[1]] + mid[fs].sum(0)) / 4 if len(fs) == 2 else hard
            ids[e] = len(pts) + len(mid) + len(edge)
            edge.append(min(s, 1) * hard + (1 - min(s, 1)) * soft)
        new = pts.copy()
        for v in range(len(pts)):
            around = [e for e in faces if v in e]
            level = {e: np.inf if len(faces[e]) == 1 else sharp.get(e, 0) for e in around}
            fs = {f for e in around for f in faces[e]}
            n = len(around)
            plain = ((n - 2) * pts[v] + sum(pts[sum(e) - v] for e in around) / n + sum(mid[f] for f in fs) / n) / n if len(fs) == n else pts[v]

            def rule(on):
                if len(on) < 2:
                    return plain
                return (6 * pts[v] + sum(pts[sum(e) - v] for e in on)) / 8 if len(on) == 2 else pts[v]

            now, later = [e for e in around if level[e] > 0], [e for e in around if level[e] > 1]
            new[v] = rule(now)
            if len(now) != len(later):
                w = min(1, np.mean([level[e] for e in now if level[e] <= 1]))
                new[v] = w * new[v] + (1 - w) * rule(later)
        made = [(q[k], ids[tuple(sorted((int(q[k]), int(q[(k + 1) % 4]))))], len(pts) + f, ids[tuple(sorted((int(q[k - 1]), int(q[k]))))])
                for f, q in enumerate(quads) for k in range(4)]  # fmt: skip
        kids = {}
        for e, s in sharp.items():
            if s > 1:
                for v in e:
                    kids[tuple(sorted((v, ids[e])))] = s - 1
        pts, quads, sharp = np.vstack([new, mid, edge]), np.array(made), kids
    return pts


def test_fading_crease_limit():
    n = 5
    rng = np.random.default_rng(1)
    pts = np.array([[x, y, 0.4 * rng.random()] for y in range(n) for x in range(n)], float)
    quads = np.array([[y * n + x, y * n + x + 1, (y + 1) * n + x + 1, (y + 1) * n + x] for y in range(n - 1) for x in range(n - 1)])
    line = [(2 * n + x, 2 * n + x + 1) for x in range(3)]
    topo = net.Topology(quads, len(pts), line)
    topo.corner = set()
    topo.strength = {line[0]: 1.0, line[1]: 0.45, line[2]: 0.2}
    sharp = {e: np.inf if w >= 1 else 10 * w * w for e, w in topo.strength.items()}
    deep = numeric_limit(pts, quads, sharp, 6)[: len(pts)]
    inner = [y * n + x for y in range(1, n - 1) for x in range(1, n - 1)]
    assert np.abs((net.limit_matrix(topo) @ pts)[inner] - deep[inner]).max() < 2e-3


def test_older_surveys_open_the_new_slots():
    from vehicle_plan import ADDED, template, upgrade

    plan = template({})
    plan["features"]["hood"]["state"] = "present"
    for k in ADDED:
        plan["features"].pop(k)
    assert ADDED <= set(upgrade(plan)["features"]) and plan["features"]["hood"]["state"] == "present"
    assert upgrade(dict(features={})) == dict(features={})
