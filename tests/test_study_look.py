"""Studio previews use only a guide pose, visible geometry and the export palette."""
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import study_look
from mesh_study import Study
from quality import write
from study_look import look


D = dict(length=4200, width=1800, height=1500, wheelbase=2400, front=800,
         diameter=600, section=200, track=[1500, 1500])
TOP = dict(ortho="top", origin=[160, 100], px_per_m=100, size=[320, 200])
UP = [0, 0, 1]
PHOTO = [15, 36, 72]


def study(folder, guide=TOP, **others):
    path = folder / "case.json"
    write(path, dict(dimensions=D, views=dict(g=guide, **others)))
    return Study(path)


def patch(x, y, z):
    u, v = np.meshgrid(x, y)
    return np.stack((u, v, np.broadcast_to(z, u.shape)), axis=-1).astype(float)


def photo(folder, name, colour=PHOTO):
    cv.imencode(".png", np.full((200, 320, 3), colour, np.uint8))[1].tofile(folder / name)
    return name


def test_pair_uses_one_visibility_pass_no_hidden_edges_diagonals_or_mirror_split(tmp_path, monkeypatch):
    g = dict(TOP, image=photo(tmp_path, "guide.png"))
    held = dict(TOP, image=photo(tmp_path, "held.png", 40), ortho="front", use="check", features={"secret": None})
    s = study(tmp_path, g, held=held)
    s.grid(patch([-700, 0, 700], [0, 500], 700), UP, "skin", mirror=True)
    s.grid(patch([-500, 500], [-350, 350], 600), UP, "hidden")
    s.grid(patch([300, 500], [-200, 200], 800), UP, "trim")
    original, decodes, calls = cv.imdecode, [], []
    raster = study_look.visible

    def decode(data, flags):
        decodes.append(data.tobytes())
        return original(data, flags)

    def count(*args):
        calls.append(1)
        return raster(*args)

    monkeypatch.setattr(cv, "imdecode", decode)
    monkeypatch.setattr(study_look, "visible", count)
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    clean = s.look("g", width=320)
    assert not decodes and len(calls) == 1
    board = s.look("g", width=320, edges=True)
    assert len(calls) == 2 and decodes == [before[tmp_path / "guide.png"]]
    assert board.shape == (200, 640, 3) and board.dtype == np.uint8
    np.testing.assert_array_equal(board[:, :320], clean)
    ref = board[:, 320:]
    assert (ref[54:147, 94:189] == PHOTO).all()
    assert (ref[100, 190] == [246, 195, 30]).all()
    assert (ref[50, 160] == [88, 246, 56]).all()
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_rolled_guide_and_rounded_pixel_grid(tmp_path):
    pose = [[0, -1, 0, .04], [1, 0, 0, -.06], [0, 0, 1, 3], [0, 0, 0, 1]]
    cam = dict(width=320, height=200, principal=[147, 89], f_px=200, matrix_world=pose)
    g = dict(camera=cam, camera_frame="bounds", image=photo(tmp_path, "guide.png"))
    s = study(tmp_path, g)
    s.grid(patch([-260, 540], [-560, 440], 1000), UP)
    width = 257
    pair = look(s, "g", width=width, edges=True)
    assert pair.shape == (161, 514, 3)
    y, x = np.indices((161, width))
    u, v = (x + .5) * 320 / width - .5, (y + .5) * 200 / 161 - .5
    mask = ((u >= 97) & (u <= 197) & (v >= 49) & (v <= 129)).astype(np.uint8)
    outline = cv.morphologyEx(mask, cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    np.testing.assert_array_equal((pair[:, width:] != PHOTO).any(2), outline)


def test_perspective_depth_and_bgr_palette(tmp_path):
    pose = np.eye(4)
    pose[2, 3] = 3
    cam = dict(width=320, height=200, principal=[160, 100], f_px=200, matrix_world=pose.tolist())
    ramp = [[-500, -300, 2000], [1500, -900, 0], [1500, 900, 0], [-500, 300, 2000]]
    s = study(tmp_path, dict(camera=cam)).add("ramp", ramp, [[0, 1, 2, 3]], material="warm")
    s.grid(patch([-720, 720], [-405, 405], 1200), UP, material="cold")
    img = look(s, "g", width=320, palette={"warm": [1, 0, 0], "cold": {"rgb": [0, 0, 1]}})
    # Reciprocal depth crosses at x=193 1/3. Affine depth would cross at 140.
    assert img[100, 182, 2] > img[100, 182, 0]
    assert img[100, 201, 0] > img[100, 201, 2]


def test_perspective_highlight_matches_world_space_tangent(tmp_path):
    pose = np.eye(4)
    pose[2, 3] = 3
    cam = dict(width=320, height=200, principal=[160, 100], f_px=200, matrix_world=pose.tolist())
    rows = patch([-500, 1500, 2500], [-700, 700], [2000, 0, 2000])
    skin = study(tmp_path, dict(camera=cam)).grid(rows, UP)
    # The principal ray hits the first span at 1/4 in space but 1/2 on screen.
    # Its end normals are [1,0,1]/sqrt(2) and [0,0,1].
    slope = 3 / (3 + np.sqrt(2))
    tangent = patch([-600, 600], [-700, 700], [1500 + 600 * slope, 1500 - 600 * slope])
    plane = Study(tmp_path / "case.json").grid(tangent, UP, smooth=False)
    a, b = (model.look("g", width=320)[100, 160] for model in (skin, plane))
    np.testing.assert_allclose(a, b, atol=1)


def test_smooth_centre_normals_and_flat_quads(tmp_path):
    rows = patch([-600, 600], [0, 400, 700], [[900], [800], [500]])
    s = study(tmp_path).grid(rows, UP, "roof", mirror=True)
    smooth = look(s, "g", width=320)
    flat = Study(tmp_path / "case.json").grid(rows, UP, "roof", mirror=True, smooth=False)
    result = look(flat, "g", width=320)
    assert np.ptp(result[63:95, 110:210, 0]) == 0
    assert np.unique(smooth[63:95, 160, 0]).size >= 4
    # A mirrored smooth half has the same centre normals as a single continuous panel.
    both = np.vstack((rows[:0:-1] * [1, -1, 1], rows))
    whole = Study(tmp_path / "case.json").grid(both, UP)
    np.testing.assert_array_equal(look(whole, "g", width=320), smooth)
    s.grid(patch([-100, 100], [-100, 100], 1000), UP, "insert", material="rubber")
    assert look(s, "g", width=320)[100, 160, 0] < smooth[100, 160, 0]


def test_reflection_roughness_metallic_and_linear_emission(tmp_path):
    # Reflect the top view into the main strip at Rz = .39.
    slope = np.sqrt((1 - .39) / (1 + .39))
    rows = patch([-600, 600], [-400, 400], [[800 + 400 * slope], [800 - 400 * slope]])
    s = study(tmp_path).grid(rows, UP, material="foil")

    def pixel(**fields):
        return look(s, "g", width=160, palette={"foil": fields})[50, 80].astype(float) / 255

    matte = pixel(rgb=[.2, .1, .01], metallic=1, roughness=1)
    bright = pixel(rgb=[.2, .1, .01], metallic=1, roughness=0)
    plastic = pixel(rgb=[.2, .1, .01], metallic=0, roughness=0)
    assert (bright > matte).all() and plastic[0] > bright[0] and plastic[2] < bright[2]
    glow = pixel(rgb=[.2, .1, .01], metallic=1, roughness=1, emission=1)

    def linear(v):
        return ((v + .055) / 1.055) ** 2.4

    np.testing.assert_allclose(linear(glow) - linear(matte), [.01, .1, .2], atol=.005)


def test_guide_identity_and_output_guards(tmp_path):
    points = patch([-700, 700], [-400, 400], 700)
    s = study(tmp_path, TOP, held=dict(TOP, use="check", origin=[0, 0])).grid(points, UP)
    for name in ("held", "missing"):
        with pytest.raises(ValueError, match="guide"):
            look(s, name)
    with pytest.raises(ValueError, match="independent check"):
        look(s, "g")
    g = dict(TOP, image=photo(tmp_path, "one.png"))
    check = dict(TOP, ortho="front", use="check", image=photo(tmp_path, "two.png"))
    study_in = tmp_path / "other.json"
    write(study_in, dict(dimensions=D, views=dict(g=g, held=check)))
    with pytest.raises(ValueError, match="same image"):
        look(Study(study_in).grid(points, UP), "g")


def test_fresh_files_and_validation(tmp_path):
    s = study(tmp_path, uncalibrated={"size": [320, 200]}).grid(patch([-700, 700], [-400, 400], 700), UP)
    with pytest.raises(ValueError, match="calibrated guide"):
        s.look("uncalibrated")
    for ext in ("png", "jpg"):
        path = tmp_path / ("preview." + ext)
        result = look(s, "g", path, width=160)
        before = path.read_bytes()
        decoded = cv.imdecode(np.frombuffer(before, np.uint8), cv.IMREAD_COLOR)
        assert decoded.shape == result.shape == (100, 160, 3)
        if ext == "png":
            np.testing.assert_array_equal(decoded, result)
        with pytest.raises(FileExistsError):
            look(s, "g", path, width=80)
        assert path.read_bytes() == before
    for opts in (dict(width=True), dict(width=31), dict(edges=1), dict(edges=True),
                 dict(palette={"paint": {"roughness": -1}}), dict(palette={"odd": [0, 0, np.nan]}),
                 dict(width=80, path=tmp_path / "preview.bmp")):
        with pytest.raises(ValueError):
            look(s, "g", **opts)
