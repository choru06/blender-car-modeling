"""What pressed car panels can do. Nothing on a real car is folded to a line."""

import numpy as np
from quality import check

# Smallest outer radius reached on a feature line, by how far the sheet turns. Measured with
# pressed steel in Lee et al., Int. J. Automotive Technology 2021, doi 10.1007/s12239-021-0089-0.
TURN_DEG = [5, 10, 15, 20]
RADIUS_MM = [20.0, 8.0, 7.0, 4.0]
FOLD_MM = 8.0  # assumed when nobody measured the line; a line of 10 mm or less already reads as sharp
SHEET_MM = 0.75  # one skin of the body
HEM_MM = 2.2  # outer skin folded around the inner one: two outer sheets and one inner
EDGE_MM = 1.0  # outside radius of that hem, sheet thickness plus 0.2 to 1.0 mm
CORNER_MM = 8.0  # corner of a door or lid in side view, assumed when not measured
STEP_DEG = 35.0  # one step of a round edge stays well below this; anything above is a hard edge

FLANGE_MM = 15.0  # inward fold at a wheel arch, assumed
FLANGE_BEND_MM = 3.0
LIP_MM = 2.5  # flat border next to that bend where it is still opening
# Fitted parts, assumed unless a source is named in references/making.md.
SCREEN_MM = 5.0  # laminated windscreen
PANE_MM = 4.0  # side window
SCREEN_DEEP_MM = 1.5  # glass surface below the sheet beside it
PANE_DEEP_MM = 4.0  # a window that slides behind its frame lies deeper than a bonded one
FRIT_MM = 25.0  # black ceramic border that hides the glue
LENS_MM = 3.0
BOWL_MM = 60.0  # depth of the lamp housing behind the lens
FLAT_MM = 10000.0  # an outer panel is rarely flatter than this in both directions
PRESS_DEG = 87.0  # a wall this steep barely leaves the die; beyond 90 it cannot
# Usual openings in mm. Sources are listed in references/making.md. A measured gap always wins.
GAPS = {
    "between_doors": 4.5,
    "doors": 4.0,
    "hood": 3.5,
    "deck": 4.0,
    "front_bumper": 2.0,
    "rear_bumper": 2.0,
    "headlamp": 2.5,
    "tail_lamp": 2.0,
    "windscreen": 4.0,
    "rear_glass": 4.0,
    "side_glass": 4.0,
    "roof": 10.0,  # ditch between roof and body side, closed by a moulding
    "other": 4.0,
}


def strip_mm(radius):
    """Width of skin that a quarter turn and its flat border use up beside an opening."""
    return radius * np.pi / 2 + LIP_MM


def least_radius(turn_deg):
    """Below 5 degrees the sheet hardly takes a line at all, so the first value stays."""
    return np.interp(np.asarray(turn_deg, float), TURN_DEG, RADIUS_MM)


def setback(turn_deg, radius):
    """Distance from the theoretical line to where the round starts, on either side."""
    return np.asarray(radius, float) * np.tan(np.radians(np.asarray(turn_deg, float)) / 2)


def hard_edges(p, faces, least_mm=0.3, noise_mm=0.0):
    """Edges where two well shaped triangles meet at more than STEP_DEG.

    noise_mm is how far a corner may be off by calculation alone. It tilts a needle by degrees and a
    normal triangle by nothing worth mentioning, so only the needle gets that allowance.
    """
    p, f = np.asarray(p, float), np.asarray(faces)
    q = p[f]
    n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    double = np.linalg.norm(n, axis=1)
    longest = np.linalg.norm(q - np.roll(q, -1, 1), axis=2).max(1)
    height = double / np.maximum(longest, 1e-12)
    solid = height > 0.02  # needles have no direction
    n /= np.maximum(double, 1e-12)[:, None]
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    owner = np.tile(np.arange(len(f)), 3)
    k = np.lexsort((e[:, 1], e[:, 0]))
    e, owner = e[k], owner[k]
    same = np.where((e[1:] == e[:-1]).all(1))[0]
    a, b = owner[same], owner[same + 1]
    turn = np.degrees(np.arccos(np.clip((n[a] * n[b]).sum(1), -1, 1)))
    size = np.linalg.norm(p[e[same, 0]] - p[e[same, 1]], axis=1)
    doubt = np.degrees(np.arctan(noise_mm / np.maximum(height, 1e-12)))
    bad = (turn - doubt[a] - doubt[b] > STEP_DEG) & (size > least_mm) & solid[a] & solid[b]
    where = p[e[same[bad]]].mean(1)
    return dict(count=int(bad.sum()), length_mm=float(size[bad].sum()), turn_deg=turn[bad], xyz_mm=where)


def radius_field(value, name, low=0.3, high=200):
    value = float(value)
    check(low <= value <= high, f"{name} must be a radius between {low} and {high} mm")
    return value
