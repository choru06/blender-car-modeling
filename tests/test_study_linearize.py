"""Sparse guide derivatives on authored XYZ, including reflected and stationary support."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from test_study_probe import D, TOP, grid, make, standard
from mesh_study import Study
from quality import write


def test_all_xyz_and_modes_match_subpixel_trials(tmp_path):
    features = dict(
        # Each side filter blocks the opposite half from winning the scan.
        left_inner=dict(edge="up", side="left", parts="Skin", mark=[[155.5, 111], [180.2, 113]]),
        right_inner=dict(edge="down", side="right", parts="Skin", mark=[[160, 88], [184, 82]]),
        start=dict(edge="left", parts="Trim", mark=[[110, 96]]),
        end=dict(edge="right", parts="Trim", mark=[[230, 108]]),
    )
    M = np.eye(4)
    M[:2, :2] = [[.96, -.28], [.28, .96]]
    M[:3, 3] = [.22, .01, 2.6]
    cam = dict(width=320, height=200, matrix_world=M.tolist(), principal=[157, 104], f_px=218)
    views = dict(plan=dict(TOP, features=features, px_per_m=[190, 120]),
                 photo=dict(camera=cam, features=features),
                 other=dict(TOP, ortho="side", use="check", features={"held": None}))
    write(tmp_path / "input.json", dict(dimensions=D, views=views))
    s = Study(tmp_path / "input.json", geometry_frame="bounds")
    P = np.array([[-490, 100, 690], [430, 150, 850], [510, 430, 1150], [-410, 480, 900]], float)
    s.add("Skin", P, [[3, 2, 1, 0]], mirror=True)
    s.add("Trim", P + [50, -265, -125], [[0, 1, 2, 3]])
    p = s.probe("Trim", "Skin")
    original = p.points.copy()
    rng = np.random.default_rng(37)
    for q, modes in [(original, np.eye(original.size).reshape(-1, *original.shape)),
                     (original + rng.normal(size=original.shape), rng.normal(size=(7, *original.shape)))]:
        err, J = p.linearize(q)
        assert isinstance(J, csr_matrix) and J.shape == (12, 24)
        assert J.has_canonical_format and np.isfinite(J.data).all()
        np.testing.assert_array_equal(np.diff(J.indptr), [4] * 6 + [6] * 6)
        np.testing.assert_array_equal(err, p.residuals(q))
        np.testing.assert_allclose(err, standard(p.review(q)[0]))
        h = .001
        diff = np.column_stack([(p.residuals(q + h * d) - p.residuals(q - h * d)) / (2 * h) for d in modes])
        np.testing.assert_allclose(J @ modes.reshape(len(modes), -1).T, diff, atol=1e-8, rtol=0)
    np.testing.assert_array_equal(original, p.points)
    with pytest.raises(ValueError, match="behind"):
        p.linearize(original + [0, 0, 3000])


def test_stationary_takeover_depth_ties_and_misses(tmp_path):
    features = dict(
        roof=dict(edge="up", mark=[[160, 60], [32, 60]]),
        moving={"edge": "up", "mark": [[160, 60]], "except": "Stop"},
        fixed=dict(edge="up", mark=[[160, 60]], parts="Stop"),
    )
    s = make(tmp_path, dict(TOP, features=features))
    for name, z in [("Near", 950), ("Stop", 800), ("Far", 600)]:
        s.grid(grid([-400, 400], [150, 450], z), [0, 0, 1], name)
    p = s.probe("Far", "Near")
    err, J = p.linearize()
    np.testing.assert_array_equal(err, p.residuals(p.points))
    assert np.isnan(err[1]) and J[[0, 1, 3]].nnz == 0
    assert J[2, :12].nnz == 0 and J[2, 12:].nnz == 2
    for dy, nnz in [(-30, 0), (30, 2)]:
        q = p.points + [0, dy, 0]
        err, J = p.linearize(q)
        np.testing.assert_array_equal(err, p.residuals(q))
        assert J[0].nnz == nnz and J[3].nnz == 0


def test_no_gradient_for_offscreen_grazing_endpoint_or_extrapolation(tmp_path):
    features = dict(
        high=dict(edge="up", mark=[[160, 32]], parts="High"),
        steep=dict(edge="up", mark=[[160, 58]], parts="Steep"),
        end=dict(edge="up", mark=[[120, 52], [120 - 5e-9, 52]], parts="Flat"),
    )
    s = make(tmp_path, dict(TOP, features=features))
    s.grid(grid([-400, 400], [50, 1250]), [0, 0, 1], "High")
    steep = grid([-10, 10], [50, 250])
    steep[:, 1, 1] += 300
    s.grid(steep, [0, 0, 1], "Steep")
    s.grid(grid([-400, 400], [50, 350]), [0, 0, 1], "Flat")
    p = s.probe("High", "Steep", "Flat")
    err, J = p.linearize()
    np.testing.assert_array_equal(err, p.residuals(p.points))
    assert np.isfinite(err).all() and J.nnz == 0


def test_perspective_endpoint_rounded_just_inside_the_edge(tmp_path):
    M = np.eye(4)
    M[2, 3] = 2
    cam = dict(width=320, height=200, matrix_world=M.tolist(), principal=[160, 100], f_px=148.8)
    edge = dict(edge="up", mark=[[200, 52], [199.99, 52]])
    s = make(tmp_path, dict(camera=cam, features=dict(roof=edge)))
    # At 1488 mm depth, (1 / (1 / depth)) / depth rounds below one.
    s.grid(grid([-400, 400], [50, 350], 512), [0, 0, 1], "Flat")
    err, J = s.probe("Flat").linearize()
    assert np.isfinite(err).all() and J[0].nnz == 0 and J[1].nnz > 0


def test_seam_column_and_trial_guards(tmp_path):
    s = make(tmp_path, dict(TOP, features=dict(edge=dict(edge="right", side="right", mark=[[190, 85]]))))
    sheet = grid([-300, 300], [0, 300])
    sheet[1, :, 0] += 60
    s.grid(sheet, [0, 0, 1], "Panel", mirror=True)
    s.grid(grid([-100, 100], [10, 20]), [0, 0, 1], "Strip")
    p = s.probe("Panel", "Strip")
    _, J = p.linearize()
    assert J.nnz == 3 and J[:, 4].nnz == 0  # X at both ends, Y only away from the seam.
    with pytest.raises(ValueError, match="seam"):
        p.linearize(p.points + [0, 1, 0])
    moved = p.points.copy()
    moved[p.slices["Strip"], 1] -= 40
    with pytest.raises(ValueError, match="changed sides"):
        p.linearize(moved)
    with pytest.raises(ValueError, match="patch coordinates"):
        p.linearize(p.points[:-1])
