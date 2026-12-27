"""Fast production regressions. No Blender and no external photographs."""

import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import aim
import car
import critique
import infer
import mesh_quality
import preview_cache
import view_evidence
import weave
from quality import write


def test_critique_records_and_invalidates_written_mask_fingerprints(tmp_path):
    from quality import file_id

    assert critique.mask_ids(tmp_path) == {}
    path = tmp_path / "masks" / "P1.png"
    path.parent.mkdir()
    path.write_bytes(cv.imencode(".png", np.eye(8, dtype=np.uint8) * 255)[1].tobytes())
    first = critique.mask_ids(tmp_path)
    assert first == {"P1": file_id(path)}
    path.write_bytes(cv.imencode(".png", np.zeros((8, 8), np.uint8))[1].tobytes())
    assert first != critique.mask_ids(tmp_path)


def grid(n=9):
    u = np.arange(n, dtype=float) * 50
    x, z = np.meshgrid(u, u)
    P = np.c_[x.ravel(), np.full(n * n, 850.0), z.ravel()]
    v = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    Q = np.c_[v, v + n, v + n + 1, v + 1]
    return P, Q


def inspect(P, Q):
    return mesh_quality.analyse(P, Q, ["Wing"] * len(Q))


def codes(r):
    return {x["code"] for x in r["issues"]}


def test_one_bad_quad_cannot_hide_in_a_clean_average():
    p, q = grid(41)
    assert not codes(inspect(p, q))
    p[840, 0] += 70
    audit = inspect(p, q)
    assert audit["mean"] > 0.99 and audit["folded"] > 0 and "FOLDED_QUAD" in codes(audit)
    folded = next(i for i in audit["issues"] if i["code"] == "FOLDED_QUAD")
    assert folded["severity"] == "FAIL" and folded["samples"][0]["panel"] == "Wing"
    p[:, 1] *= -1
    assert inspect(p, q)["folded"] == audit["folded"]


def test_nonmanifold_winding_and_duplicate_are_distinct():
    p, q = grid(4)
    q[0] = q[0, ::-1]
    assert "WINDING" in codes(inspect(p, q))
    assert {"MULTI_FACE_EDGE", "DUPLICATE_FACE"} <= codes(inspect(p, np.vstack([q, q[3]])))
    assert "SPLIT_FAN" in codes(inspect(p, q[[0, 4]]))
    q[0, 1] = q[0, 0]
    assert "REPEATED_CORNER" in codes(inspect(p, q))


def test_relax_acute_corners_without_leaving_the_sheet():
    p, q = grid()
    p[40, [0, 2]] += [26, 15]
    locks = set(range(27, 36))
    old = weave.squareness(p, q)
    out = weave.improve_angles(p, q, locks)
    assert np.min(weave.squareness(out, q)) > old.min() + 0.2
    assert np.allclose(out[:, 1], 850)
    assert np.array_equal(out[27:36], p[27:36])
    assert np.linalg.norm(out - p, axis=1).max() <= 17.50001
    assert np.array_equal(p, weave.improve_angles(p, q, set(range(len(p)))))


def test_triangle_projection_matches_scalar_pairs():
    rng = np.random.default_rng(31)
    P, Q = grid(7)
    P[:, 1] += rng.normal(size=len(P)) * 10
    tri = np.vstack([Q[:, :3], Q[:, [0, 2, 3]]])
    X = P[:8] + rng.normal(size=(8, 3)) * 2
    Y = weave.onto(P, tri, X, near=len(tri))
    ref = []
    for p in X:
        got = weave.closest(np.repeat(p[None], len(tri), 0), *P[tri].transpose(1, 0, 2))
        ref.append(got[np.linalg.norm(got - p, axis=1).argmin()])
    assert np.allclose(Y, ref, atol=1e-10)
    assert weave.onto(P, tri[:1], X).shape == X.shape


def photo_case(tmp_path):
    images, cams = {}, {}
    for i in range(3):
        M = np.eye(4)
        M[1, 3] = i + 1
        name = f"Photo{i}"
        cams[name] = dict(matrix_world=M.tolist(), f_px=100, width=64, height=48)
        images[name] = f"{i}.png"
        cv.imwrite(
            str(tmp_path / images[name]), np.random.default_rng(i).integers(0, 256, (48, 64, 3), np.uint8)
        )
    return images, cams


def test_critique_blank_photos_never_pass_or_render(tmp_path):
    images, cams = photo_case(tmp_path)
    for f in images.values():
        cv.imwrite(str(tmp_path / f), np.full((48, 64, 3), 90, np.uint8))
    write(tmp_path / "c.json", cams)
    write(tmp_path / "job.json", dict(body=".", car="bogus", images=images, cameras="c.json"))
    r = critique.run(tmp_path / "job.json", tmp_path, lambda *a: pytest.fail("unnecessary render"))
    assert "NO_IMAGE_DETAIL" in codes(r) and r["status"] == "REVIEW"
    assert r["finished"] is False and r["score"]["outline_mm"] is None


def test_named_views_cannot_disappear_or_count_twice(tmp_path):
    images, cams = photo_case(tmp_path)
    audit = lambda spec: view_evidence.collect(spec, images, tmp_path, cams, critique.PASS)
    assert not audit({})[2]
    assert "VIEW_MISSING" in {r["code"] for r in audit(dict(views=[*images, "Absent"]))[2]}
    assert "DUPLICATE_VIEW" in {r["code"] for r in audit(dict(views=["Photo0", "Photo0"]))[2]}
    images["Photo1"] = images["Photo0"]
    assert "REPEATED_EXPOSURE" in {r["code"] for r in audit({})[2]}
    cams["Photo2"]["height"] = 47
    assert "FRAME_MISMATCH" in {r["code"] for r in audit({})[2]}


def test_compare_photos_pose_measurements_and_rules(tmp_path):
    images, cams = photo_case(tmp_path)
    audit = lambda spec={}: view_evidence.collect(spec, images, tmp_path, cams, critique.PASS)[1]
    was = dict(evidence=audit(), score=dict(lines_mm=4))
    assert not view_evidence.changes(was, audit(dict(views=sorted(images, reverse=True))))
    assert "requested" in view_evidence.changes(was, audit(dict(views=list(images)[:2])))
    cams["Photo0"]["f_px"] += 1
    assert "frames" in view_evidence.changes(was, audit())
    cams["Photo0"]["f_px"] -= 1
    cv.imwrite(str(tmp_path / images["Photo0"]), np.eye(48, 64, dtype=np.uint8) * 255)
    assert "frames" in view_evidence.changes(was, audit())
    assert view_evidence.lost_metrics(was, dict(lines_mm=None)) == ["lines_mm"]
    assert not view_evidence.incomparable(["frames"])["keep"]
    assert set(view_evidence.coverage([], [], [], [], images, False, None)) == set(critique.STAGES)


def test_fit_and_hold_are_disjoint(tmp_path):
    images, _ = photo_case(tmp_path)
    clicks = {"Photo0": {"hub_front right": [21, 20]}}
    spec = dict(images=images, clicks=clicks, car=dict(length=4100, width=1800, height=1420, wheelbase=2540))
    with pytest.raises(ValueError, match="disjoint"):
        aim.Rig(dict(spec, hold=clicks), tmp_path)
    with pytest.raises(ValueError, match="requires original"):
        aim.crop_prior(tmp_path / images["Photo0"], [64, 48])


def test_no_triangle_jump_through_the_far_side():
    p, q = grid()
    tri = np.vstack([q[:, :3], q[:, [2, 3, 0]]])
    skin = dict(
        points=np.vstack([p, p * [1, -1, 1]]),
        tri=np.vstack([tri, tri + len(p)]),
        names=np.array(["paint"]),
        mat=np.zeros(2 * len(tri), int),
    )
    right, left = [infer.Master(skin, s, "paint") for s in ("right", "left")]
    uv = np.array([[10.0, 0], [11, 50], [15, 100]])
    assert np.allclose(right.project(uv)[:, 1], 850) and np.allclose(left.project(uv)[:, 1], -850)
    with pytest.raises(ValueError, match="missed"):
        right.project(np.array([[999, 210]]))
    # Duplicate triangles at the seam do not break a closed ring.
    a = np.linspace(0, 2 * np.pi, 33)
    uv = np.c_[200 + 120 * np.cos(a), 200 + 120 * np.sin(a)]
    lines, (P, Q) = infer.bands(uv, [-20, -42], right, "Lid")
    assert len(lines) == 3 and len(Q) == 64 and inspect(P, Q)["folded"] == 0
    assert (np.cross(P[Q[:, 1]] - P[Q[:, 0]], P[Q[:, 3]] - P[Q[:, 0]])[:, 1] > 0).all()
    with pytest.raises(ValueError, match="crosses"):
        infer.bands(uv, [140], right, "Bad")


def test_local_section_follows_taper_and_preserves_anchors():
    x = np.arange(0, 1001, 50.0)
    lower = np.c_[x, 800 + 12 * np.sin(x / 320), x * 0.06 + 300]
    upper = np.c_[x, 830 + 14 * np.sin(x / 320), 900 + 0.09 * x]
    expected = lower + 0.75 * (upper - lower) + [0, 11, 0]
    anchors = [0, 5, 15, 20]
    lines = dict(L=lower, U=upper, Ridge=expected[anchors])
    job = dict(kind="shoulder", rails=["L", "U"], at_x_mm=x[6:15])
    proposed, info = infer.section(lines, job, "Ridge")
    assert np.allclose(proposed[2:-2], expected[6:15]) and info["withheld_max_mm"] < 0.001
    assert np.array_equal(proposed[[0, 1, -2, -1]], expected[anchors])
    with pytest.raises(ValueError, match="extrapolation"):
        infer.section(lines, dict(job, at_x_mm=[1050]), "Ridge")


def test_exact_preview_cache_invalidates_inputs_and_artifacts(tmp_path):
    src, path = tmp_path / "live.json", tmp_path / "lines.json"
    write(src, dict(lines=path.name))
    write(path, dict(A=[[0, 0, 0], [1, 2, 3]]))
    key = preview_cache.key(src)
    old, out = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    out.mkdir()
    for f in preview_cache.FILES:
        write(old / f, dict(brief=dict(finished=False, cage_only=True)))
    write(
        old / "preview.json",
        dict(key=key, files={f: preview_cache.file_id(old / f) for f in preview_cache.FILES}),
    )
    assert preview_cache.reuse(old, out, key)["brief"]["reused"]
    (old / "plan.npz").write_bytes(b"changed")
    assert preview_cache.reuse(old, out, key) is None
    path.write_text("{}")
    assert preview_cache.key(src) != key


def test_compact_keeps_rejection_and_uncertainty():
    gate = dict(
        tool="live",
        status="REVIEW",
        codes=["NET_FOLDED"],
        brief=dict(finished=False, missing=["fix roof"], heavy=[0] * 2000),
    )
    out = car.compact(gate)
    assert out["finished"] is False and "NET_FOLDED" in out["codes"] and len(json.dumps(out)) < 180


def test_cut_identity_survives_only_reindexing():
    from types import SimpleNamespace
    from cut_identity import same_cut

    p = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.1], [0.0, 2.0, 0.0]])
    a = SimpleNamespace(
        p=p, e=np.array([[0, 1], [1, 2], [2, 3], [3, 0]]), faces=np.array([[0, 1, 2], [0, 2, 3]])
    )
    perm = np.array([2, 0, 3, 1])
    inv = np.argsort(perm)
    b = SimpleNamespace(p=p[perm], e=inv[a.e][::-1], faces=np.roll(inv[a.faces][::-1], 1, 1))
    assert same_cut(a, b)
    b.faces[0] = b.faces[0, ::-1]
    assert not same_cut(a, b)
    b.faces[0] = b.faces[0, ::-1]
    b.p[0, 0] += 0.002
    assert not same_cut(a, b)
    b.p[0, 0] -= 0.002
    b.e[0] = b.e[1]
    assert not same_cut(a, b)


def test_a_gap_is_projected_before_welding(tmp_path):
    P, Q = grid()
    tris = np.vstack([Q[:, :3], Q[:, [2, 3, 0]]])
    np.savez(tmp_path / "skin.npz", points=P, tri=tris, names=["paint"], mat=np.zeros(len(tris), int))
    spec = dict(gaps={"Door*": 4})
    config = dict(master=".", cuts={"Door1": "right"})
    curves = dict(Door1=np.array([[15.0, 850.0, 16.0], [17.0, 885.0, 176.0], [18.0, 705.0, 300.0]]))
    uv = curves["Door1"][:, [0, 2]].copy()
    stats = infer.project_gaps(config, tmp_path, curves, spec)
    assert stats["cuts"]["Door1"]["replaced_depth_mm"] == 145
    assert np.array_equal(curves["Door1"][:, [0, 2]], uv) and np.allclose(curves["Door1"][:, 1], 850)
    with pytest.raises(ValueError, match="fold"):
        infer.project_gaps(config, tmp_path, curves, dict(spec, folds={"Door*": 8}))
