"""Math, evidence and native-mesh tools used directly by a modelling agent."""

from pathlib import Path
import json
import sys

import numpy as np
import pytest

S = Path(__file__).resolve().parents[1] / "blender-car-modeling"
sys.path.insert(0, str(S / "scripts"))
from car_tools import Skin, Shots, grid, patch, sample, ring, three_sided, arch_rows, stitch, squareness
from quality import write
import delta
import aim
import focus
import master_fit
from preview_raster import visible


def camera(x):
    M = np.eye(4)
    M[:3, 3] = (x, 0, 5)
    return dict(width=800, height=600, f_px=850, matrix_world=M.tolist())


def opening(n, r, z):
    t = np.linspace(np.pi, 0, n + 1)
    arc = np.c_[r * np.cos(t), z + r * np.sin(t)]
    return np.vstack(
        [np.linspace([-r + 3, 144], arc[0], 6)[:-1], arc, np.linspace(arc[-1], [r - 3, 152], 6)[1:]]
    )


@pytest.mark.parametrize(
    "n,r,z,pad,room", [(32, 361, 324, 47, 38), (24, 339, 335, 109, 134), (48, 380, 340, 62, 70)]
)
def test_fender_keeps_lip_and_routes_to_legs(n, r, z, pad, room):
    import mesh_quality

    lip = opening(n, r, z)
    x = np.linspace(-r - pad, r + pad, 41)
    cap = np.c_[x, z + r + room + 0.03 * x - 26 * (x / r) ** 2]
    plan = arch_rows(lip, cap)
    assert np.array_equal(plan[0], lip)
    assert np.array_equal(plan[-1, [0, -1], 0], x[[0, -1]])
    assert np.array_equal(plan[-1, [0, -1], 1], lip[[0, -1], 1])
    xyz = np.insert(plan, 1, 900, axis=2)
    p, q = grid(xyz, [0, 1, 0])
    assert np.all(np.cross(p[q[:, 1]] - p[q[:, 0]], p[q[:, 3]] - p[q[:, 0]])[:, 1] > 0)
    audit = mesh_quality.analyse(p, q, ["arch"] * len(q))
    assert audit["folded"] == 0 and audit["minimum"] > 0.3
    assert audit["poles"] == 0 and audit["quads"] == 3 * (n + 10)


def test_fender_explicit_splits_and_bent_boundary():
    lip = opening(32, 364, 334)
    cap = np.c_[np.linspace(-424, 438, 17), np.linspace(719, 777, 17)]
    cap[6:11, 1] += 6
    left = np.linspace([-440, 144], cap[0], 14)
    left[6, 0] -= 4
    right = np.linspace([470, 152], cap[-1], 14)
    plan = arch_rows(lip, cap, corners=(13, 29), legs=(left, right), steps=[0, 0.17, 0.56, 1])
    assert np.array_equal(plan[-1], np.vstack([left[:-1], cap, right[-2::-1]]))
    assert np.allclose(plan[1], 0.83 * lip + 0.17 * plan[-1])
    with pytest.raises(ValueError, match="lip indices"):
        arch_rows(lip, cap, corners=(1.1, 19))
    with pytest.raises(ValueError, match="legs|leg"):
        arch_rows(lip, cap, legs=[left[::-1], right])
    with pytest.raises(ValueError, match="fold|cross"):
        arch_rows(lip, cap - [0, 214])
    with pytest.raises(ValueError, match="Steps"):
        arch_rows(lip, cap, steps=[0, 0.5, 0.1, 1])
    with pytest.raises(ValueError, match="distinct"):
        arch_rows(np.vstack([lip, lip[-1]]), cap)


def test_stitch_only_declared_boundary_with_consistent_normals():
    import mesh_quality

    a = np.array([[[x, 800, z] for x in range(3)] for z in range(4)], float)
    b = a + [2, 0, 0]
    b[:, 0, 1] += 0.0008
    nets = [grid(x, [0, 1, 0]) for x in [a, b]]
    seam = (0, [2, 5, 8, 11], 1, [0, 3, 6, 9])
    p, q = stitch(nets, [seam])
    assert len(p) == 20 and len(q) == 12 and not mesh_quality.analyse(p, q, ["test"] * len(q))["issues"]
    assert np.array_equal(p[:12], a.reshape(-1, 3))
    assert np.allclose(squareness(p, q), 1)
    with pytest.raises(ValueError, match="stations do not meet"):
        stitch(nets, [seam], tolerance_mm=0.0001)
    with pytest.raises(ValueError, match="Match"):
        stitch(nets, [(0, [2, 5], 1, [0, 3, 6])])
    with pytest.raises(ValueError, match="boundary"):
        stitch(nets, [seam, seam])
    with pytest.raises(ValueError, match="wound"):
        stitch([nets[0], grid(b, [0, -1, 0])], [seam])
    p, _ = stitch(nets, [seam[:1] + ([2, 5], 1, [0, 3])])
    assert len(p) == 22


def test_stitch_four_quads_reuses_corner_and_rejects_undeclared_seam():
    a = np.array([[[x, 800, z] for x in range(2)] for z in range(2)], float)
    nets = [grid(a + [x, 0, z], [0, 1, 0]) for z in (0, 1) for x in (0, 1)]
    ab = [(0, [1, 3], 1, [0, 2]), (2, [1, 3], 3, [0, 2])]
    cd = [(0, [2, 3], 2, [0, 1]), (1, [2, 3], 3, [0, 1])]
    p, q = stitch(nets, ab + cd)
    assert len(p) == 9 and len(q) == 4 and (q == 3).sum() == 4
    with pytest.raises(ValueError, match="Duplicate face"):
        stitch([nets[0], grid(a, [0, -1, 0])], [(0, [0, 1, 3, 2, 0], 1, [0, 1, 3, 2, 0])])
    a3 = np.array([[[x, 800, z] for x in range(4)] for z in range(2)], float)
    with pytest.raises(ValueError, match="Undeclared seam"):
        stitch(
            [grid(a3, [0, 1, 0]), grid(a3 + [0, 0, 1], [0, 1, 0])],
            [(0, [4, 5], 1, [0, 1]), (0, [6, 7], 1, [2, 3])],
        )


def test_three_sided_panel_welds_by_index_and_preserves_nonuniform_borders():
    import mesh_quality

    a, b, c = np.array([(0, 70, 40), (215, 70, 50), (58, 70, 222)], float)
    sides = [np.linspace(a, b, 9), np.linspace(b, c, 9), np.linspace(c, a, 7)]
    boundary = np.vstack([s[:-1] for s in sides])
    for direction in (1, -1):
        p, q = three_sided(*sides, [0, direction, 0])
        assert np.array_equal(p[:22], boundary)
        assert len(p) - len(q) - 11 == 1
        assert np.all(np.cross(p[q[:, 1]] - p[q[:, 0]], p[q[:, 3]] - p[q[:, 0]])[:, 1] * direction > 0)
        r = mesh_quality.analyse(p, q, ["lid"] * len(q))
        assert r["boundary_edges"] == 22 and r["poles"] == 1 and not r["issues"]
        assert np.count_nonzero(q == 22) == 3
    mid = [5, 11, 19]
    # n=(8,8,6), x=(5,3,3). The shared spokes have 3,3,5 intervals.
    pivot = p[22] + [0, 2, 0]
    spokes = [np.linspace(boundary[i], pivot, n + 1) for i, n in zip(mid, [3, 3, 5])]
    out, faces = three_sided(*sides, [0, 1, 0], spokes=spokes)
    assert np.allclose(out[22], pivot) and faces.shape == q.shape
    with pytest.raises(ValueError, match="corners|corner"):
        three_sided(*sides, [0, 1, 0], centre=[240, 70, -20])
    with pytest.raises(ValueError, match="even perimeter"):
        three_sided(*sides[:2], np.linspace(c, a, 8), [0, 1, 0])
    with pytest.raises(ValueError, match="fewer spans"):
        three_sided(np.linspace(a, b, 15), *sides[1:], [0, 1, 0])


def test_surface_pick_has_perspective_correct_depth_and_keeps_holes():
    # Unequal camera depths. Linear interpolation in screen space would give a wrong answer.
    points = np.array([[-320, -280, 400], [350, -260, 1200], [360, 290, 1800], [-400, 295, 200]], float)
    tri = np.array([[0, 1, 2], [2, 3, 0]])
    skin = Skin(dict(points=points, tri=tri), "top")
    xyz = np.stack([points[tri[0]].mean(0), points[tri[1]].mean(0)])
    shots = Shots({"A": camera(0.03), "B": camera(-0.08)})
    for key in ["A", "A", "B"]:
        uv = shots.pixel(key, xyz)
        assert np.allclose(skin.pick(shots, key, uv), xyz, atol=1e-6)
        partial = skin.pick(shots, key, np.vstack([uv, [[1, 2]]]), partial=True)
        assert np.isfinite(partial[:2]).all() and np.isnan(partial[-1]).all()
    with pytest.raises(ValueError, match="missed"):
        skin.pick(shots, "A", [[1, 2]])


def test_skin_strip_uses_miter_distances_both_sides_and_names(tmp_path):
    surface(tmp_path / "test", 0)
    sheet = Skin(tmp_path / "test/skin.npz", "right", "paint")
    control = np.array([[20, 20], [40, 65], [61, 74], [85, 31]], float)
    delta = np.diff(control, axis=0)
    normal = delta[:, [1, 0]] * [-1, 1] / np.linalg.norm(delta, axis=1)[:, None]
    for sign in (-1, 1):
        bands = sheet.rows(control, [2 * sign, 4 * sign], lift_mm=[0, -1, 1])
        assert np.allclose(bands[:, :, 1], np.array([70, 69, 71])[:, None])
        assert np.allclose(((bands[-1][:, [0, 2]] - control)[:-1] * normal).sum(1), 4 * sign)
        assert np.allclose(((bands[-1][:, [0, 2]] - control)[1:] * normal).sum(1), 4 * sign)
    with pytest.raises(ValueError, match="repeated"):
        sheet.rows([[5, 5], [5, 5], [10, 10]], [1])
    with pytest.raises(ValueError, match="Unknown"):
        Skin(tmp_path / "test/skin.npz", "right", "glass")
    with pytest.raises(ValueError, match="missed"):
        Skin(tmp_path / "test/skin.npz", "left", "paint").project([[30, 30]])


def test_agent_pixels_and_rays_agree_in_mm():
    shots = Shots({"a": camera(-1), "b": camera(1)})
    x = np.array([[230, 418, 940], [-50, 60, 210.0]])
    uv = shots.pixel("a", x)
    assert np.allclose(shots.on("a", uv[0], z=940), x[0])
    assert np.allclose(shots.on("b", shots.pixel("b", x[1]), x=-50), x[1])
    xyz, report = shots.tie({k: shots.pixel(k, x[0]) for k in ("a", "b")})
    assert np.allclose(xyz, x[0], atol=1e-7) and report["angle_deg"] > 15
    with pytest.raises(ValueError, match="parallel"):
        shots.on("a", [400, 300], y=850)
    with pytest.raises(ValueError, match="one fixed"):
        shots.on("a", [420, 305], x=0, y=100)


def test_four_sides_keep_exact_stations_and_order():
    low = sample([[0, 45, 0], [7, 50, 0], [10, 49, 0]], 9)
    high = low + [0, 1, 10]
    sides = [sample([low[i], high[i]], 4) for i in (0, -1)]
    rows = patch(low, high, *sides)
    assert np.allclose(rows[:, 0], sides[0]) and np.allclose(rows[:, -1], sides[1])
    assert np.allclose(rows[0], low) and np.allclose(rows[-1], high)
    p, q = grid(rows, [0, 1, 0])
    assert len(q) == 24 and (np.cross(p[q[:, 1]] - p[q[:, 0]], p[q[:, 3]] - p[q[:, 0]])[:, 1] > 0).all()
    with pytest.raises(ValueError, match="Corners"):
        patch(low, high, sides[0][::-1], sides[1])
    with pytest.raises(ValueError):
        grid([low, low], [0, 1, 0])


def test_rim_box_convention():
    from types import SimpleNamespace

    p = SimpleNamespace(
        name="front",
        who=[(0, 1)],
        names=["hub_front"],
        px=1,
        hint=dict(rims={"front right": dict(box_px=[360, 240, 440, 320], radius_mm=200)}),
        w=1000,
        middle=lambda c: np.array([400, 280]),
    )
    _, _, ring, bounds, _ = aim.rim_for(p)[0]
    R = aim.aimed(90, 0)
    from scipy.spatial.transform import Rotation

    c = np.r_[Rotation.from_matrix(R).as_rotvec(), 0, 0, 5.0, 0, 0, 0]
    assert np.allclose(aim.rim_box(c, p, np.zeros(3), ring), bounds)


@pytest.mark.parametrize("axis", [(0, 1, 0), (0, -1, 0), (3, 2, 0.7)])
def test_closed_profile_outward_and_shared_seam(axis):
    import mesh_quality

    section = [[200, -90], [240, -90], [240, 90], [200, 90]]
    for profile in [section, section[::-1]]:
        p, q = ring(profile, 24, axis)
        faces = p[q]
        normal = np.cross(faces[:, 1] - faces[:, 0], faces[:, 3] - faces[:, 0])
        assert len(p) == len(q) == 96
        assert (np.min(np.linalg.norm(faces, axis=2), axis=1) > 250).sum() == 24
        outer = np.min(np.linalg.norm(faces, axis=2), axis=1) > 250
        assert np.all(np.sum(normal[outer] * faces[outer, 0], axis=1) > 0)
        r = mesh_quality.analyse(p, q, ["wheel"] * len(q))
        assert r["boundary_edges"] == r["folded"] == r["poles"] == 0
    with pytest.raises(ValueError, match="duplicate"):
        ring([*section, section[0]])


def test_check_mirror_has_no_effect_on_topology_ids():
    flip = np.eye(4)
    flip[1, 1] = -1
    p = np.array([[0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]], float)
    d = dict(base=p, base_tri=np.array([[0, 1, 2], [2, 3, 0]]), face=np.array([0, 0]), reflections=[flip])
    V, T, F = focus.joined([(dict(faces=1), d)], True)
    assert len(V) == 8 and len(T) == 4 and set(F) == {0, 1}
    assert np.allclose(V[:4, 1], -V[4:, 1])


def test_crossing_faces_resolve_per_pixel_and_can_isolate_far_side():
    xy = np.tile([[0.0, 0.0], [16, 0], [0, 16]], (2, 1))
    z = np.array([0, 16, 0, 9, 9, 9], float)
    t = np.array([[0, 1, 2], [3, 4, 5]])
    ids = visible(xy, z, t, (18, 18))
    assert ids[1, 1] == 1 and ids[1, 12] == 0 and ids[15, 15] == -1
    assert visible(xy, z, t, (18, 18), np.array([-1] * 3 + [1] * 3))[1, 12] == 1
    assert visible(xy, z, t, (18, 18), np.array([1] * 3 + [-1] * 3))[1, 1] == 0


def test_large_triangle_is_processed_in_bounded_tiles_and_degenerate_is_ignored():
    xy = np.array([[-5.0, -5], [1024, 0], [0, 1024]])
    ids = visible(xy, np.ones(3), np.array([[0, 1, 2], [2, 2, 1]]), (480, 480))
    assert (ids == 0).all()


def test_camera_visibility_interpolates_reciprocal_depth():
    # At (3,1), 1/z of the first triangle is .6625. Linear Z would put it behind.
    points = np.array([[0, 0, -1], [8, 0, -10], [0, 8, -1], [0, 0, -2], [8, 0, -2], [0, 8, -2]], float)
    t = np.array([[0, 1, 2], [3, 4, 5]])

    def camera(p):
        return p[:, :2], p[:, 2]

    camera.eye = np.zeros(3)
    _, _, ids = focus.raster(points, t, camera, (9, 9))
    assert ids[1, 3] == 0 and ids[1, 6] == 1


def surface(folder, shift):
    folder.mkdir()
    V = np.array([[x, 70.0 + shift, z] for x, z in ((0, 0), (0, 100), (100, 100), (100, 0))])
    np.savez(
        folder / "skin.npz",
        points=V,
        tri=np.array([[0, 1, 2], [0, 2, 3]]),
        names=["paint"],
        mat=np.array([0, 0]),
    )


def test_fixed_grid_checks_peak_and_unmeasured(tmp_path):
    surface(tmp_path / "master", 0)
    surface(tmp_path / "new", 0.2)
    surface(tmp_path / "bad", 2)
    for i, (extent, budget, status) in enumerate(
        ((90, 0.1, "FAIL"), (90, 0.3, "PASS"), (120, 0.3, "REVIEW"))
    ):
        src = tmp_path / f"test{i}.json"
        write(
            src,
            dict(
                master="master",
                body="new",
                before="bad",
                view="right",
                box_mm=[5, 5, extent, 95],
                samples=[11, 11],
                limit_mm=budget,
            ),
        )
        out = tmp_path / f"out{i}"
        out.mkdir()
        r = delta.run(src, out)
        assert r["status"] == status and r["scores"]["body"]["max_mm"] == 0.2
        assert (r["measured"] < 121) == (extent == 120)
        assert "/*DATA*/null" not in (out / "compare.html").read_text(encoding="utf8")


def test_selected_mirrored_blender_capture_measures_a_tilt_on_the_far_side(tmp_path):
    p = np.array([[x, 70, z] for x, z in ((0, 0), (0, 100), (100, 100), (100, 0))], float)
    f = np.array([[0, 1, 2], [0, 2, 3]])
    flip = np.eye(4)
    flip[1, 1] = -1
    for name, amount in [("ref", 0), ("test", 0.01)]:
        points = p.copy()
        points[:, 1] += amount * p[:, 0]
        np.savez(
            tmp_path / (name + ".npz"),
            objects=json.dumps([dict(name="Wing")]),
            **{
                "0_points": np.vstack([points, points * [1, -1, 1]]),
                "0_tri": np.vstack([f, f + 4]),
                "0_base": points,
                "0_quads": [[0, 1, 2, 3]],
                "0_reflections": [flip],
            },
        )
    src = tmp_path / "job.json"
    dest = tmp_path / "review"
    dest.mkdir()
    write(
        src,
        dict(
            master="ref.npz",
            body="test.npz",
            view="left",
            box_mm=[5, 5, 95, 95],
            samples=[11, 9],
            limit_mm=1,
            normal_limit_deg=0.4,
        ),
    )
    result = delta.run(src, dest)
    assert result["normal_samples"] == 63 and result["measured"] == 99
    assert result["status"] == "FAIL" and [x["code"] for x in result["issues"]] == ["NORMAL_DRIFT"]
    assert result["scores"]["body"]["normal_p95_deg"] == pytest.approx(np.degrees(np.arctan(0.01)), abs=1e-5)
    assert result["scores"]["body"]["max_mm"] == 0.95


def test_missing_before_cannot_hide_peak_depth_or_tilt_in_new_body(tmp_path):
    surface(tmp_path / "master", 0)
    surface(tmp_path / "before", 0)
    surface(tmp_path / "new", 0)
    for name in ("before", "new"):
        file = tmp_path / name / "skin.npz"
        with np.load(file) as z:
            data = dict(z)
        if name == "before":
            data["points"][:, 0] *= 0.45
        else:
            data["points"][:, 1] += data["points"][:, 0] * 0.01
        np.savez(file, **data)
    src = tmp_path / "test.json"
    dst = tmp_path / "out"
    dst.mkdir()
    write(
        src,
        dict(
            master="master",
            before="before",
            body="new",
            view="right",
            box_mm=[5, 5, 95, 95],
            samples=[11, 11],
            limit_mm=0.5,
            normal_limit_deg=0.4,
        ),
    )
    r = delta.run(src, dst)
    assert r["status"] == "FAIL"
    assert {"MASTER_DRIFT", "NORMAL_DRIFT", "GRID_INCOMPLETE"} <= {i["code"] for i in r["issues"]}


def test_retention_bound_and_protected_rows(tmp_path):
    from quality import file_id

    surface(tmp_path / "master", 0)
    p = np.array(
        [[x, y, z] for y in (73.0, -73.0) for x in np.linspace(5, 95, 5) for z in np.linspace(5, 95, 5)]
    )
    ids = np.arange(25).reshape(5, 5)[:-1, :-1].ravel()
    Q = np.c_[ids, ids + 1, ids + 6, ids + 5]
    raw = dict(
        control=p.copy(),
        quads=np.vstack([Q, Q[:, ::-1] + 25]),
        owner=["Door"] * 32,
        sharp=[],
        pins={},
        strength=[],
        on_line={(0, 1): ["Sill"], (25, 26): ["Sill"]},
    )
    ref = dict(
        uncut_sha256=file_id(tmp_path / "master" / "skin.npz"),
        cuts={"Seam": dict(view="right", material="paint")},
    )
    cfg = dict(cuts={"Seam": "right"}, master="master", retain=dict(view="right", cap_mm=1, panels=["Door"]))
    r = master_fit.retain(cfg, tmp_path, raw, ref)
    assert r["applied"] and r["after_p95_mm"] < r["before_p95_mm"]
    assert np.abs(raw["control"] - p).max() <= 1.00001
    assert np.array_equal(raw["control"][[0, 1, 25, 26]], p[[0, 1, 25, 26]])
    assert np.allclose(raw["control"][:25] * [1, -1, 1], raw["control"][25:])
