"""Host-only shape regressions with small, analytically measurable surfaces (mm)."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import body_sketch as body
import car
import shape
import shape_fit
import shape_view as view
import shape_warp as warp
from quality import read, write
from sketchbook import Sketch


D = dict(
    length=4000,
    width=1800,
    height=1500,
    wheelbase=2400,
    front=800,
    diameter=600,
    section=200,
    track=[1500, 1400],
    hub_height=280,
)
MOVE = dict(name="raise", axis="Z", at=[0, 600, 1000], radius=[300, 300, 300], max_mm=60)


def panel(h=1000):
    # Centre of the upper rail is (0, 600, h). Both elevations see the full face.
    return Sketch("Test", D, wheels=False).sheet(
        "Skin",
        lambda s, t: [-600 + 1200 * s, 400 + 400 * s, 200 + (h - 200) * t],
        [0, 1, 0],
        "flank",
        u=2,
        v=2,
        knots=(3, 2),
    )


def elevation(kind, use, x, y):
    return dict(
        ortho=kind,
        size=[320, 200],
        origin=[160, 160],
        px_per_m=100,
        use=use,
        features={"rim": dict(parts="role:flank", edge="up", mark=[[x, y]], mm=2)},
    )


def views(guide=60, check=60):
    return dict(side=elevation("side", "guide", 160, guide), front=elevation("front", "check", 100, check))


def photo():
    m = np.eye(4)
    m[2, 3] = 3
    return dict(width=320, height=200, principal=[160, 100], f_px=200, matrix_world=m.tolist())


def run(tmp_path, name, spec, previous=None):
    src, dst = tmp_path / (name + ".json"), tmp_path / name
    write(src, dict(board_width=160, **spec))
    dst.mkdir()
    shape.run(src, dst, background=None, previous=previous)
    return read(dst / "report.json")


def codes(report):
    return {i["code"] for i in report["issues"]}


def test_report_names_actual_support_and_does_not_guess_at_shared_seams(tmp_path):
    patch = panel()
    patch.sheet(
        "Cap",
        lambda u, t: [-600 + u * 1200, 605, 1000 + 24 * t],
        [0, 1, 0],
        "cap",
        "plastic",
        "gate",
        u=2,
        v=2,
        knots=(2, 2),
        mirror=False,
    )
    v = views()
    v["side"]["features"]["rim"]["parts"] = "*"
    r = run(tmp_path, "dressed", dict(sketch=patch.data, views=v, preview=False, storage="report"))
    row = r["features"][0]
    assert row["support_part"] == "Cap" and row["support_owner"] == "gate"
    assert "@ Cap" in r["brief"]["first"][0]
    packed = body.pack(body.surface(panel().data))
    packed["tri"][8, 0:2] = [0, 1]
    rows = [dict(info={}, err=[1.0], ends=np.array([[0, 1]]))]
    shape.annotate_support(packed, rows, [])
    assert rows[0]["info"]["shared_by"] == ["Skin", "Skin~"]
    assert "support_part" not in rows[0]["info"]


def test_shift_from_bounds_changes_world_origin_exactly_once(tmp_path):
    d = dict(D, front=835)
    camera = photo()
    camera["matrix_world"][0][3] = 0.15
    shifted = view.Camera(dict(camera=camera, size=[320, 200], camera_frame="bounds"), d)
    np.testing.assert_allclose(shifted.centre, [115, 0, 3000])
    assert camera["matrix_world"][0][3] == 0.15
    restored = view.Camera(shifted.spec(), d)
    np.testing.assert_allclose(shifted.centre, restored.centre)
    scene = body.pack(body.surface(panel().data))
    scene["points"] += np.array([35.0, 0.0, 0.0])
    np.savez(tmp_path / "local.npz", **scene)
    report = run(
        tmp_path,
        "view",
        dict(geometry="local.npz", geometry_frame="bounds", dimensions=d, views=views(), storage="full"),
    )
    assert report["source_shift_x_mm"] == -35
    with np.load(tmp_path / "view" / "geometry.npz") as f:
        np.testing.assert_allclose(f["points"], scene["points"] - [35.0, 0.0, 0.0])


def test_preview_only_filters_drawings(tmp_path):
    job = dict(sketch=panel().data, views=views(), storage="report")
    full = run(tmp_path, "all", job)
    for tag, p, kept in [("fast", False, {}), ("part", ["front"], {"front": "view-01.jpg"})]:
        r = run(tmp_path, tag, dict(job, preview=p), tmp_path / "all")
        assert r["scores"] == full["scores"] and r["features"] == full["features"]
        assert r["evidence"] == full["evidence"] and r["image_views"] == kept
        assert (tmp_path / tag / "board.jpg").is_file() == bool(p)
        assert not (tmp_path / tag / "geometry.npz").exists()
    with pytest.raises(ValueError, match="preview"):
        run(tmp_path, "wrong", dict(job, preview=["other"]))


def test_shape_reports_declared_joints_before_release(tmp_path):
    job = dict(
        sketch=panel().data,
        views=views(),
        preview=False,
        storage="report",
        joints={
            "closure": dict(a=["Skin", "left"], b=["Skin~", "left"], gap_mm=4, tol_mm=1, owners="different")
        },
    )
    r = run(tmp_path, "pair", job)
    assert r["status"] == "FAIL"
    assert r["joints"]["closure"]["max_error_mm"] > 750
    assert "FORM_JOINT_GAP" in codes(r)
    assert "closure" in r["brief"]["first"][0]


def test_different_front_rear_tires_and_axles():
    d = body.check_dimensions(dict(D, rear_diameter=650, rear_section=245, rear_hub_height=315))
    assert body.datums(d)["front_hub"][-1] == 280
    assert body.datums(d)["rear_hub"][-1] == 315
    parts = list(body.wheel_parts(d))
    rear = next(p.points for p in parts if p.name == "Rear Tyre")
    assert np.ptp(rear[:, 1]) == pytest.approx(245)
    assert rear[:, 2].min() == 0 and rear[:, 2].max() == pytest.approx(640)
    cam = view.Camera(dict(ortho="side", size=[3000, 900], axles=[[300, 500], [2700, 465]]), d)
    np.testing.assert_allclose(cam.origin, [1500, 780])
    for option in [dict(rear_section=700), dict(rear_hub_height=-1), dict(rear_diameter=False)]:
        with pytest.raises(ValueError):
            body.check_dimensions(dict(d, **option))


def test_envelope_rejects_out_of_bounds_fit(tmp_path):
    s = panel().data
    s["dimensions"] = dict(D, height=1000)
    job = dict(sketch=s, views=views(56, 56), moves=[MOVE], preview=False, storage="report")
    free = run(tmp_path, "free", job)
    assert free["scores"]["guide"]["p95"] < 1
    locked = run(tmp_path, "bounded", dict(job, envelope=dict(tol_mm=0.1)))
    assert locked["envelope"]["rejected_steps"] > 0
    assert locked["envelope"]["extents_mm"]["roof"] == 1000
    assert "FORM_UNCHANGED" in codes(locked)


def test_optional_physical_reach_limits(tmp_path):
    job = dict(sketch=panel().data, views=views(), preview=False, storage="report")
    assert run(tmp_path, "body", dict(job, envelope={}))["status"] == "PASS"
    r = run(tmp_path, "undersize", dict(job, envelope=dict(reach=["roof"], tol_mm=20)))
    assert "FORM_ENVELOPE" in codes(r) and r["status"] == "FAIL"
    assert r["envelope"]["size_mm"] == [1200.0, 1600.0, 800.0]
    for k, bad in enumerate([dict(reach=["unknown"]), dict(tol_mm=-1), dict(parts="missing")]):
        with pytest.raises(ValueError):
            run(tmp_path, "bad" + str(k), dict(job, envelope=bad))


def test_sketch_border_reversed_rail_bulge_and_mirror(tmp_path):
    s = Sketch("Quarter", D, wheels=False)
    a, b, c, d = [0, 600, 100], [400, 600, 100], [0, 600, 300], [400, 600, 300]
    for name, rail in zip("btLR", ([a, b], [d, c], [a, c], [b, d])):
        s.rail(name, rail)
    s.border("Door", "b", "-t", "L", "R", [0, 1, 0], "closure", "glass", "cab", u=2, v=2, bulge=[0, 20, 0])
    path = tmp_path / "design.json"
    s.save(path)
    pos, neg = body.surface(read(path))
    np.testing.assert_allclose(pos.points[[0, 2, 6, 8, 4]], [a, b, c, d, [200, 620, 200]])
    np.testing.assert_allclose(neg.points, pos.points * [1, -1, 1])
    for part, sign in ((pos, 1), (neg, -1)):
        p, q, _, r = part.points[part.quads].transpose(1, 0, 2)
        assert (sign * np.cross(q - p, r - p)[:, 1] > 0).all()
    model = body.pack([pos, neg])
    assert model["tri"].shape == (16, 3)
    assert (model["tri"] // 9 == model["part"][:, None]).all()
    for pattern in ("Door", "role:clos*", "mat:glass", "owner:cab"):
        assert body.select(model, pattern).all()
    with pytest.raises(ValueError, match="Duplicate"):
        s.rail("b", [a, b])
    s.data["patches"][0]["border"][1] = "t"
    with pytest.raises(ValueError, match="Corners"):
        body.surface(s.data)


def test_wheel_datums_and_axle_calibration():
    wheels = list(body.wheel_parts(D))
    assert len(wheels) == 8
    assert all(p.role == "wheel" for p in wheels)
    tyre = wheels[0].points
    np.testing.assert_allclose(tyre.min(0), [-1500, 650, 0])
    np.testing.assert_allclose(tyre.max(0), [-900, 850, 580])
    anchors = body.datums(D)
    hubs = np.array([anchors["front_hub"], anchors["rear_hub"]])
    np.testing.assert_allclose(hubs, [[-1200, 750, 280], [1200, 700, 280]])
    for kind, first, last in (("side", 40, 280), ("right", 280, 40)):
        axles = [[first, 132], [last, 132]]
        cam = view.Camera(dict(ortho=kind, size=[320, 200], axles=axles), D)
        np.testing.assert_allclose(cam.origin, [160, 160])
        np.testing.assert_allclose(cam.project(hubs)[0], axles)
        with pytest.raises(ValueError):
            view.Camera(dict(ortho=kind, size=[320, 200], axles=axles[::-1]), D)


@pytest.mark.parametrize(
    "kind,uv,z",
    [
        ("side", [180, 80], -300),
        ("right", [140, 80], 300),
        ("top", [180, 100], 400),
        ("front", [130, 80], -200),
        ("rear", [190, 80], 200),
    ],
)
def test_ortho_axes_and_signed_depth(kind, uv, z):
    cam = view.Camera(dict(ortho=kind, size=[320, 200], origin=[160, 160], px_per_m=[100, 200]), D)
    p = np.array([[200.0, 300.0, 400.0]])
    xy, depth = cam.project(p)
    np.testing.assert_allclose(xy, [uv])
    np.testing.assert_allclose(depth, [z])
    np.testing.assert_allclose(cam.lift(xy, depth), p)


@pytest.mark.parametrize(
    "edge,hit,depth,slope",
    [
        ("up", [4, 1], 14, 0.5),
        ("down", [4, 23 / 3], 82 / 3, -1 / 6),
        ("left", [2, 4], 18, 0),
        ("right", [10, 4], 26, 2),
    ],
)
def test_ortho_actual_triangle_intersections(edge, hit, depth, slope):
    # Both scans cross edge interiors, away from all three vertices.
    uv = np.array([[2.0, 0], [14, 6], [2, 8]])
    edges = np.array([[1, 0], [2, 1], [0, 2]])
    found, dep, grad, ok = view.at_scanlines(
        uv, np.array([10.0, 34.0, 26.0]), edges, np.array([[4.0, 4.0], [20.0, 20.0]]), edge
    )
    assert ok.tolist() == [True, False]
    np.testing.assert_allclose(found[0], hit)
    assert dep[0] == pytest.approx(depth)
    assert grad[0] == pytest.approx(slope)


def test_perspective_intersection_uses_reciprocal_depth_and_world_fraction():
    cam = view.Camera(dict(camera=photo(), size=[320, 200]), D)
    p = np.array([[-400.0, 100, 2000], [800, 600, 1000], [-400, -400, 2000]])
    uv, depth = cam.project(p)
    np.testing.assert_allclose(uv, [[80, 80], [240, 40], [80, 180]])
    np.testing.assert_allclose(depth, [-1000, -2000, -1000])
    # A farther coincident contour must lose even with reversed winding and shuffled scans.
    xy, z, slope, ok, ends, t = view.at_scanlines(
        np.vstack((uv, uv[:2])),
        np.r_[depth, -3000.0, -3000.0],
        np.array([[4, 3], [0, 1], [1, 2], [2, 0]]),
        np.array([[200.0, 0], [160, 90], [80, 3], [160, 0]]),
        "up",
        perspective=True,
        support=True,
    )
    assert ok.all()
    np.testing.assert_allclose(xy, [[200, 50], [160, 60], [80, 80], [160, 60]])
    np.testing.assert_allclose(z, [-1600, -4000 / 3, -1000, -4000 / 3])
    np.testing.assert_allclose(slope, -0.25)
    np.testing.assert_array_equal(ends, [[0, 1]] * 4)
    np.testing.assert_allclose(t, [0.6, 1 / 3, 0, 1 / 3])
    world = cam.lift(xy, z)
    np.testing.assert_allclose(world, p[0] + t[:, None] * (p[1] - p[0]), atol=1e-9)
    with pytest.raises(ValueError):
        cam.project(np.array([[0.0, 0.0, 3001.0]]))


@pytest.mark.parametrize("i,value", [(0, -1), (1, 2), (3, 2)])
def test_camera_requires_right_handed_rigid_affine_pose(i, value):
    camera = photo()
    camera["matrix_world"][i][i] = value
    with pytest.raises(ValueError):
        view.Camera(dict(camera=camera, size=[320, 200]), D)


def test_directional_budgets_sides_and_missing_part(tmp_path):
    model = body.pack(body.surface(panel().data))
    side = elevation("side", "check", 160, 60)
    side.update(
        px_per_m=[100, 150],
        features={
            "near": dict(edge="up", mark=[[130, 7]], mm=20),
            "far": dict(edge="up", mark=[[130, 7]], mm=19, side="right"),
            "end": dict(edge="right", mark=[[222, 80]], mm=20),
            "excluded": {"edge": "up", "mark": [[130, 7]], "except": "Skin", "mm": 20},
        },
    )
    cases = view.prepare(model, {"side": side}, D, tmp_path)
    rows = view.evaluate(model["points"], cases)
    near, far, end, excluded = [r["info"] for r in rows]
    assert near["near_mm"] == [-300, -500, 1000] and far["near_mm"] == [-300, 500, 1000]
    assert near["state"] == end["state"] == "IN_BUDGET"
    assert near["budget"] == 9.375 and end["budget"] == 6.25
    assert far["state"] == "OUTSIDE" and far["shift_mm"] == 20 and far["sense"] == "up"
    assert excluded["state"] == "MISSING" and "peak" not in excluded
    assert view.scores(rows)["check"] == dict(
        groups=4, missing=1, outside=1, n=3, p50=9.375, p95=9.375, worst=9.375
    )


@pytest.mark.parametrize("limits", [dict(mm=2), dict(per_1000=-1), dict(per_1000=1, mm=2)])
def test_reject_invalid_budgets(tmp_path, limits):
    camera = dict(camera=photo()) if len(limits) == 1 else views()["side"]
    camera["features"] = {"rim": dict(edge="up", mark=[[160, 40]], **limits)}
    model = body.pack(body.surface(panel().data))
    with pytest.raises(ValueError):
        view.prepare(model, {"p": camera}, D, tmp_path)


def test_no_pass_without_independent_measurements_and_budgets(tmp_path):
    v = views()
    spec = dict(sketch=panel().data, storage="report")
    for name, evidence, expected in (
        ("empty", {}, "FORM_NO_REFERENCE"),
        ("guide", {"one": v["side"]}, "FORM_NO_CHECK"),
        ("blank", dict(v, front=dict(v["front"], features={})), "FORM_NO_CHECK"),
    ):
        report = run(tmp_path, name, dict(spec, views=evidence))
        assert report["status"] == "REVIEW" and expected in codes(report)
    v["front"]["features"]["rim"].pop("mm")
    report = run(tmp_path, "unbounded", dict(spec, views=v, required=["missing"]))
    assert report["status"] == "REVIEW"
    assert {"FORM_UNBUDGETED", "FORM_REQUIRED"} <= codes(report)
    assert report["features"][1]["state"] == "MEASURED"


def test_same_photograph_cannot_serve_as_guide_and_check(tmp_path):
    from PIL import Image

    v = views()
    for name, camera in v.items():
        camera["image"] = name + ".png"
        Image.new("RGB", (320, 200)).save(tmp_path / camera["image"])
    with pytest.raises(ValueError, match="same image"):
        run(tmp_path, "duplicate", dict(sketch=panel().data, views=v))


def test_renamed_copy_of_guide_cannot_certify_itself(tmp_path, monkeypatch):
    side = views()["side"]
    spec = dict(sketch=panel().data, board_width=160, views=dict(guide=side, copy=dict(side, use="check")))
    src, dst = tmp_path / "job.json", tmp_path / "copy"
    write(src, spec)
    monkeypatch.setattr(sys, "argv", ["car.py", "shape", str(src), str(dst)])
    # Input rejection and an inconclusive measurement both keep this out of PASS.
    assert car.main() in (1, 2)
    assert read(dst / "result.json")["status"] in ("ERROR", "REVIEW")


def test_previous_separates_regression_from_lost_coverage(tmp_path):
    spec = dict(sketch=panel().data, views=views(), storage="report")
    baseline = run(tmp_path, "baseline", spec)
    assert baseline["status"] == "PASS" and not baseline["brief"]["finished"]
    assert baseline["brief"]["measured"] == 2
    previous = tmp_path / "baseline"
    outside = run(tmp_path, "outside", dict(spec, sketch=panel(980).data), previous)
    assert outside["status"] == "FAIL"
    assert {"FORM_OUTSIDE", "FORM_REGRESSION"} <= codes(outside)
    assert [c["p95_change"] for c in outside["changes"]] == [6.25, 6.25]
    assert all(c["new_misses"] == 0 for c in outside["changes"])
    changed = panel().data
    changed["patches"][0]["role"] = "glass"
    missing = run(tmp_path, "missing", dict(spec, sketch=changed), previous)
    assert missing["status"] == "REVIEW" and missing["brief"]["measured"] == 0
    assert {"FORM_MISSING", "FORM_REGRESSION", "FORM_NO_CHECK"} <= codes(missing)
    assert all(c["new_misses"] == 1 and "p95_change" not in c for c in missing["changes"])
    assert missing["evidence"] == outside["evidence"] == baseline["evidence"]
    assert read(previous / "report.json") == baseline


def test_partial_coverage_counts_only_true_hits(tmp_path):
    v = views()
    v["front"]["features"]["rim"]["mark"] = [[100, 60], [160, 60]]
    r = run(tmp_path, "partial", dict(sketch=panel().data, views=v))
    assert r["status"] == "REVIEW" and "FORM_MISSING" in codes(r)
    assert r["features"][1]["state"] == "MISSING"
    assert r["scores"]["check"] == dict(n=1, missing=1, groups=1, outside=0, p50=0, p95=0, worst=0)


def test_clean_contours_do_not_hide_folded_cage(tmp_path):
    model = body.pack(body.surface(panel().data))
    # Pull one interior vertex across the diagonal, staying inside the silhouette.
    model["points"][4] = [450, 750, 900]
    np.savez(tmp_path / "fold.npz", **model)
    r = run(tmp_path, "fold", dict(geometry="fold.npz", dimensions=D, views=views()))
    assert all(f["state"] == "IN_BUDGET" for f in r["features"])
    assert r["status"] == "FAIL" and "FORM_FOLDED" in codes(r)
    assert r["brief"]["topology"]["folded"] >= 1


@pytest.mark.parametrize("change", ["camera", "pose", "mark", "budget", "role"])
def test_cli_previous_rejects_different_evidence(tmp_path, monkeypatch, change):
    spec = dict(sketch=panel().data, views=views(), storage="report")
    if change == "pose":
        f = dict(edge="up", mark=[[160, 40]], per_1000=0.5)
        spec["views"]["front"] = dict(camera=photo(), use="check", features={"rim": f})
    assert run(tmp_path, "old", spec)["status"] == "PASS"
    front = spec["views"]["front"]
    if change == "camera":
        front["origin"][0] += 1
    elif change == "pose":
        front["camera"]["matrix_world"][0][3] += 0.001
    elif change == "mark":
        front["features"]["rim"]["mark"][0][1] += 0.1
    elif change == "budget":
        front["features"]["rim"]["mm"] += 1
    else:
        front["use"] = "guide"
    src, dst = tmp_path / "job.json", tmp_path / "new"
    write(src, spec)
    monkeypatch.setattr(
        sys, "argv", ["car.py", "shape", str(src), str(dst), "--previous", str(tmp_path / "old")]
    )
    assert car.main() == 1
    gate = read(dst / "result.json")
    assert gate["status"] == "ERROR" and gate["error"] == "ValueError"
    assert "changed" in gate["reason"] and not (dst / "report.json").exists()


def test_live_excludes_seals_and_relabels_exterior(tmp_path):
    pos, neg = body.surface(panel().data)
    # Put the excluded face first so that retained corner indices need remapping.
    np.savez(
        tmp_path / "finished.npz",
        points=np.vstack([neg.points + [0, 0, 200], pos.points]),
        quads=np.vstack([neg.quads, pos.quads + len(neg.points)]),
        kind=[1] * 4 + [0] * 4,
        panel=["Seal"] * 4 + ["Skin~.001"] * 4,
        names=["rubber", "paint"],
        mat=[0] * 4 + [1] * 4,
    )
    spec = dict(
        live=".", dimensions=D, classes=[dict(match=["Skin"], role="flank")], views=views(), storage="full"
    )
    report = run(tmp_path, "live", spec)
    assert report["status"] == "PASS" and report["brief"]["topology"]["quads"] == 4
    with np.load(tmp_path / "live/geometry.npz", allow_pickle=False) as z:
        np.testing.assert_allclose(z["points"], pos.points)
        np.testing.assert_array_equal(z["quads"], pos.quads)
        assert z["names"].tolist() == ["Skin"] and z["materials"].tolist() == ["paint"]
        assert z["roles"].tolist() == ["flank"]


@pytest.mark.parametrize("policy", ["full", "lean", "report"])
def test_storage_keeps_only_requested_design_and_geometry(tmp_path, policy):
    sketch = panel()
    sketch.save(tmp_path / "sketch.json")
    spec = dict(sketch="sketch.json", views=views(), storage=policy)
    r = run(tmp_path, "first", spec)
    dst = tmp_path / "first"
    assert r["status"] == "PASS" and r["storage"]["policy"] == policy
    assert (dst / "guides.json").exists() == (policy == "full")
    if policy == "full":
        assert read(dst / "guides.json") == sketch.data
    assert (dst / "geometry.npz").exists() == (policy != "report")
    assert r["storage"]["geometry"] == (None if policy == "report" else "geometry.npz")
    assert r["storage"]["assets_bytes"] == sum(
        f.stat().st_size for f in dst.iterdir() if f.name != "report.json"
    )
    for name in ["board.jpg", *r["images"]]:
        assert (dst / name).stat().st_size > 0
    if policy == "report":
        return
    again = run(
        tmp_path,
        "again",
        dict(geometry="first/geometry.npz", dimensions=D, views=views(), storage=policy),
        dst,
    )
    assert again["features"] == r["features"] and again["evidence"] == r["evidence"]
    assert (tmp_path / "again/geometry.npz").exists() == (policy == "full")


def test_check_cannot_drive_fit_or_veto_descent(tmp_path):
    model = body.pack(body.surface(panel().data))
    np.savez(tmp_path / "base.npz", **model)
    spec = dict(geometry="base.npz", dimensions=D, moves=[MOVE])
    results = []
    for name, target in (("agrees", 56), ("opposes", 60)):
        v = views(guide=56, check=target)
        v["front"]["features"]["rim"]["importance"] = 1000
        r = run(tmp_path, name, dict(spec, views=v))
        field = read(tmp_path / name / "moves.json")
        with np.load(tmp_path / name / "geometry.npz", allow_pickle=False) as z:
            after = z["points"]
        np.testing.assert_allclose(after, warp.apply(model["points"], field))
        assert r["before"]["guide"]["worst"] == 12.5
        assert r["scores"]["guide"]["worst"] < 0.2
        assert field["guide_after"] == r["scores"]["guide"]
        assert 39 < field["controls"][0]["applied_mm"] <= 40
        assert len(field["loss"]) >= 2 and np.all(np.diff(field["loss"]) < 0)
        results.append((r, field, after))
    good, bad = results
    assert good[0]["status"] == "PASS"
    assert bad[0]["status"] == "FAIL" and {"FORM_OUTSIDE", "FORM_CHECK_WORSE"} <= codes(bad[0])
    assert good[1]["loss"] == bad[1]["loss"] and good[1]["controls"] == bad[1]["controls"]
    np.testing.assert_array_equal(good[2], bad[2])
    with pytest.raises(ValueError, match="guide"):
        run(tmp_path, "check_only", dict(spec, views={"front": v["front"]}))


@pytest.mark.parametrize("use", ["guide", "check"])
def test_lost_scanline_blocks_only_guide_steps(tmp_path, use):
    # Moving the entire aft edge toward the nose loses the opposite scan at x=600.
    v = views()
    v["side"]["features"]["rim"].update(edge="right", mark=[[216, 60]])
    v["opposite"] = elevation("right", use, 100, 60)
    move = dict(MOVE, axis="X", at=[600, 800, 1000], radius=[300, 300, 2000])
    r = run(tmp_path, "trial", dict(sketch=panel().data, views=v, moves=[move]))
    field = read(tmp_path / "trial/moves.json")
    if use == "guide":
        assert field["max_motion_observed_mm"] == 0
        assert r["scores"]["guide"]["missing"] == 0 and "FORM_UNCHANGED" in codes(r)
    else:
        assert field["max_motion_observed_mm"] > 39
        assert r["scores"]["guide"]["outside"] == 0 and r["scores"]["check"]["missing"] == 1
        assert {"FORM_CHECK_WORSE", "FORM_MISSING"} <= codes(r) and r["status"] == "REVIEW"


@pytest.mark.parametrize("use", ["guide", "check"])
@pytest.mark.parametrize("side, sign", [("right", 1), ("left", -1)])
def test_reselect_sides_when_an_asymmetric_panel_crosses_the_centre(tmp_path, use, side, sign):
    # A lateral correction can move a whole face across Y=0 while its side elevation is unchanged.
    p = np.array([[-20., 3., 300.], [20., 3., 300.], [20., 7., 400.], [-20., 7., 400.]])
    p[:, 1] *= sign
    model = dict(points=p, tri=np.array([[0, 1, 2], [0, 2, 3]]), part=np.zeros(2, int),
                 names=["Fin"], roles=["flank"], owners=["body"], materials=["paint"])
    top = elevation("top", "guide", 160, 160 + 0.8 * sign)
    top["features"]["rim"].update(edge="up" if sign > 0 else "down")
    flank = elevation("side", use, 160, 120)
    flank["features"]["rim"].update(side=side)
    specs = dict(plan=top, flank=flank)
    cases = view.prepare(model, specs, D, tmp_path)
    move = dict(MOVE, axis="Y", at=[0, 5 * sign, 350], radius=[5000] * 3, mirror=False)
    issues = []
    result, rows, field = shape_fit.correct(
        model, cases, view.evaluate(p, cases), [move], {"damping": 0.0001}, issues, D
    )
    repeated = view.evaluate(result["points"], view.prepare(result, specs, D, tmp_path))
    assert [r["info"] for r in rows] == [r["info"] for r in repeated]
    if use == "check":
        assert field["max_motion_observed_mm"] > 14
        assert rows[1]["info"]["state"] == "MISSING"
        assert "FORM_CHECK_WORSE" in {i["code"] for i in issues}
    else:
        assert 0 < field["max_motion_observed_mm"] < 7
        assert rows[1]["info"]["state"] == "IN_BUDGET"


def test_small_motion_budget_scales_an_otherwise_useful_step(tmp_path):
    config = dict(sketch=panel().data, views=views(56, 56), moves=[MOVE],
                  fit=dict(max_motion_mm=2), preview=False)
    report = run(tmp_path, "small", config)
    field = read(tmp_path / "small/moves.json")
    assert field["max_motion_observed_mm"] == pytest.approx(2, abs=1e-5)
    assert "FORM_UNCHANGED" not in codes(report) and field["loss"][-1] < field["loss"][0]
    p = body.pack(body.surface(config["sketch"]))["points"]
    with np.load(tmp_path / "small/geometry.npz", allow_pickle=False) as saved:
        np.testing.assert_allclose(warp.apply(p, field), saved["points"])


def test_limit_first_contact_for_a_change_of_direction():
    # Do not scale toward the original position. Current controls are already in effect.
    base = np.array([[100, 30, 10], [20, 50, 70]], dtype=float)
    current = base + [[3, 0, 0], [0, 0, 5]]
    end = base + [[3, 8, 0], [0, 0, -7]]
    fraction = shape_fit._step_limit(base, current, end, np.linalg.norm(end - base, axis=1), 5)
    assert fraction == pytest.approx(0.5)
    np.testing.assert_allclose(current + fraction * (end - current) - base, [[3, 4, 0], [0, 0, -1]])


def test_perspective_fit_accounts_for_scanline_slide(tmp_path):
    # Move only the second vertex horizontally. Its projected x changes from 240 to 248.
    p = np.array([[-400.0, 100, 2000], [800, 600, 1000], [-400, -400, 2000]])
    model = dict(
        points=p,
        tri=np.array([[0, 1, 2]]),
        part=np.array([0]),
        names=["Rail"],
        roles=["flank"],
        owners=["body"],
        materials=["paint"],
    )
    y = 80 - 40 * 80 / (248 - 80)
    f = dict(edge="up", mark=[[160, y]], per_1000=0.01)
    case = dict(camera=photo(), use="guide", features={"rail": f})
    cases = view.prepare(model, {"photo": case}, D, tmp_path)
    move = dict(MOVE, axis="X", at=p[1], max_mm=100)
    result, rows, field = shape_fit.correct(
        model, cases, view.evaluate(p, cases), [move], dict(damping=0.0001), [], D
    )
    assert field["controls"][0]["applied_mm"] == pytest.approx(80, abs=0.01)
    assert rows[0]["info"]["state"] == "IN_BUDGET" and "shift_mm" not in rows[0]["info"]
    np.testing.assert_allclose(result["points"] - p, [[0, 0, 0], [80, 0, 0], [0, 0, 0]], atol=0.01)


def test_locked_wheel_and_explicit_lock_protect_shared_edge_end(tmp_path):
    # Only vertex 1 is free. Ten mm at midspan requires a 20 mm endpoint move.
    p = np.array(
        [
            [-600.0, 600, 1000],
            [600, 600, 1000],
            [600, 600, 200],
            [-600, 600, 200],
            [-700, 600, 500],
            [700, 600, 400],
            [700, 600, 200],
        ]
    )
    model = dict(
        points=p.copy(),
        tri=np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [2, 5, 6]]),
        part=np.array([0, 0, 1, 2]),
        names=["Skin", "Tyre", "Door"],
        roles=["flank", "wheel", "closure"],
        owners=["body", "axle", "cab"],
        materials=["paint", "rubber", "paint"],
    )
    cases = view.prepare(model, {"side": views(guide=59)["side"]}, D, tmp_path)
    move = dict(MOVE, at=p[1], radius=[3000] * 3)
    options = dict(lock=["owner:cab"], damping=0.001)
    result, rows, field = shape_fit.correct(model, cases, view.evaluate(p, cases), [move], options, [], D)
    fixed = np.arange(len(p)) != 1
    assert field["locked_points"] == 6 and rows[0]["info"]["state"] == "IN_BUDGET"
    np.testing.assert_array_equal(model["points"], p)
    np.testing.assert_array_equal(result["points"][fixed], p[fixed])
    np.testing.assert_allclose(result["points"][1], [600, 600, 1020], atol=0.01)
    np.testing.assert_allclose(result["points"], warp.apply(p, field, fixed))


@pytest.mark.parametrize("limit,cap,count", [(5, 100, 1), (60, 9, 2)])
def test_control_bound_and_combined_motion_cap(tmp_path, limit, cap, count):
    moves = [dict(MOVE, name=str(i), max_mm=limit) for i in range(count)]
    spec = dict(sketch=panel().data, views=views(52, 52), moves=moves, fit=dict(max_motion_mm=cap))
    r = run(tmp_path, "bounded", spec)
    field = read(tmp_path / "bounded/moves.json")
    assert r["status"] == "FAIL" and "FORM_OUTSIDE" in codes(r)
    assert all(0 < c["applied_mm"] <= limit for c in field["controls"])
    p = body.pack(body.surface(spec["sketch"]))["points"]
    with np.load(tmp_path / "bounded/geometry.npz", allow_pickle=False) as z:
        after = z["points"]
    np.testing.assert_allclose(warp.apply(p, field), after)
    motion = np.linalg.norm(after - p, axis=1).max()
    assert 0 < motion <= cap + 1e-6
    assert motion == pytest.approx(field["max_motion_observed_mm"], abs=1e-5)
    if count == 1:
        assert motion == pytest.approx(limit)


def test_unobserved_control_and_no_progress_are_not_a_pass(tmp_path):
    spec = dict(
        sketch=panel().data, views=views(), moves=[dict(MOVE, at=[2000, 600, 1000])], storage="report"
    )
    r = run(tmp_path, "unsupported", spec)
    assert r["status"] == "REVIEW" and {"FORM_UNCHANGED", "FORM_UNOBSERVED"} <= codes(r)
    field = read(tmp_path / "unsupported/moves.json")
    assert field["unobserved"] == ["raise"] and field["max_motion_observed_mm"] == 0
    assert not (tmp_path / "unsupported/geometry.npz").exists()


@pytest.mark.parametrize(
    "fit",
    [
        dict(rounds=13),
        dict(rounds=True),
        dict(max_motion_mm=0),
        dict(max_motion_mm=301),
        dict(robust=0),
        dict(damping=-1),
    ],
)
def test_invalid_fit_limits(tmp_path, fit):
    model = body.pack(body.surface(panel().data))
    cases = view.prepare(model, views(guide=56), D, tmp_path)
    rows = view.evaluate(model["points"], cases)
    with pytest.raises(ValueError):
        shape_fit.correct(model, cases, rows, [MOVE], fit, [], D)


def test_invalid_controls():
    for moves in (
        [MOVE, MOVE],
        [dict(MOVE, max_mm=301)],
        [dict(MOVE, radius=[1, 0, 1])],
        [dict(MOVE, at=[0, -1, 0])],
        [dict(MOVE, name=str(i)) for i in range(97)],
    ):
        with pytest.raises(ValueError):
            shape_fit.controls(moves)


def test_selected_guide_controls_ignore_held_and_use_author_limits(tmp_path):
    rule = dict(from_guides={"rim": "Z"}, max_mm=18, limit=2)
    results = []
    for target in (57, 67):
        d = tmp_path / str(target)
        r = run(
            tmp_path,
            str(target),
            dict(
                sketch=panel().data,
                views=views(guide=57, check=target),
                moves=rule,
                storage="report",
                preview=False,
            ),
        )
        fields = read(d / "moves.json")
        assert len(fields["controls"]) == 1
        control = fields["controls"][0]
        assert control["axis"] == "Z" and control["max_mm"] == 18
        assert 0 < control["applied_mm"] <= 18
        assert control["at"] == [0, 600, 1000]
        results.append(fields["controls"])
    assert results[0] == results[1]
    with pytest.raises(ValueError, match="No measured guide"):
        run(
            tmp_path,
            "no",
            dict(sketch=panel().data, views=views(), moves=dict(from_guides={"nonexistent": "X"}, max_mm=8)),
        )


def test_warp_mirrored_lateral_motion_has_compact_support():
    p = np.array(
        [
            [0.0, 600, 1000],
            [0, -600, 1000],
            [0, 0, 1000],
            [150, 600, 1000],
            [300, 600, 1000],
            [301, 600, 1000],
        ]
    )
    move = dict(MOVE, axis="Y", radius=[300, 1200, 300], mirror=True, applied_mm=16)
    field = dict(dimensions=D, controls=[move])
    delta = warp.apply(p, field) - p
    np.testing.assert_allclose(delta[:, 1], [16, -16, 0, 3, 0, 0])
    np.testing.assert_allclose(delta[:, [0, 2]], 0)
    move["mirror"] = False
    np.testing.assert_allclose(warp.apply(p, field)[:, 1] - p[:, 1], [16, 0, 3, 3, 0, 0])
