"""Automatic patch layout: wrapped ends, wheel openings and refusals with a usable reason."""

from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
import shell_net as net
import shell_plan as plan

A, B, C = 2100.0, 850.0, 1100.0


def skin(x, z, side=-1):
    """Closed ellipsoid nose and tail, cut open at Z=250."""
    y = B * np.sqrt(np.clip(1 - (x / A) ** 2 - (z / C) ** 2, 0, None))
    return np.stack([x, side * y, z], -1)


def off(p):
    f = np.sqrt((p[:, 0] / A) ** 2 + (p[:, 1] / B) ** 2 + (p[:, 2] / C) ** 2)
    g = np.linalg.norm(p / [A * A, B * B, C * C], axis=1) / f
    return np.abs(f - 1) / g


def curves():
    t = np.linspace(-1, 1, 121)
    zc = lambda x: C * np.sqrt(np.clip(1 - (x / A) ** 2, 0, None))
    edge = A * np.sqrt(1 - (500 / C) ** 2)
    x = edge * np.sin(t * np.pi / 2)
    low = A * np.sqrt(1 - (250 / C) ** 2)
    out = {"Top": np.c_[x, 0 * x, zc(x)]}
    for name, s in (("Nose", -1), ("Tail", 1)):
        z = np.linspace(500, 250, 21)
        out[name] = np.c_[s * A * np.sqrt(1 - (z / C) ** 2), 0 * z, z]
    x = np.linspace(-1500, 1500, 61)
    out["Shoulder"] = skin(x, np.full_like(x, 420))
    halfwide = B * np.sqrt(1 - (250 / C) ** 2)
    # Full-width lips in front and behind, a sill between the wheels.
    for name, s in (("LipF", -1), ("LipR", 1)):
        k = np.linspace(-1, 1, 81) * np.arccos(1420 / low)
        out[name] = np.c_[s * low * np.cos(k), halfwide * np.sin(k), 250 + 0 * k]
    k = np.linspace(np.arccos(860 / low), np.arccos(-860 / low), 41)
    out["Sill"] = np.c_[low * np.cos(k), -halfwide * np.sin(k), 250 + 0 * k]
    for name, c in (("ArchF", -1140), ("ArchR", 1140)):
        th = np.linspace(np.pi, 0, 61)
        ax, az = c + 280 * np.cos(th), 250 + 130 * np.sin(th)
        out[name] = skin(ax, az)
    for x0 in (-1700, -1140, -500, 0, 500, 1140, 1700):
        z = np.linspace(260 if abs(x0) != 1140 else 400, C * np.sqrt(1 - (x0 / A) ** 2), 41)
        q = skin(np.full_like(z, x0), z)
        out[f"Sec{x0}"] = q
    return {n: net.Path(n, p) for n, p in out.items()}


def roles(c):
    return {n: dict(role="section" if n.startswith(("Sec", "Top", "Nose", "Tail")) else "trim") for n in c}


GRID = dict(rows=["Top", "Shoulder", ["LipF", "Sill", "LipR"]], arches=["ArchF", "ArchR"], nose="Nose", tail="Tail")


def test_wrapped_body_is_closed_and_accurate():
    c = curves()
    p = plan.expand(GRID, c, roles(c), 5)
    r = net.build(dict(patches=p["patches"], fit=p["fit"], mirror=True), p["curves"], 110)
    assert net.pieces(r["quads"], len(r["target"])) == 1 and not r["topo"].bad
    # One open rim only: sill, lips and wheel openings form the underside.
    assert len(net.loops(r["topo"])) == 1
    d = off(r["target"])
    assert np.median(d) < 2 and np.percentile(d, 95) < 14, (np.median(d), np.percentile(d, 95), d.max())
    assert net.health(r["target"], r["quads"])["fold"].min() > 0.35
    assert [i["code"] for i in p["issues"]].count("ROW_GAP") == 2


def test_missing_tail_profile_is_reported():
    c = curves()
    p = plan.expand({k: v for k, v in GRID.items() if k != "tail"}, c, roles(c), 5)
    assert [i["where"] for i in p["issues"] if i["code"] == "OPEN_END"] == ["tail"]


@pytest.mark.parametrize(
    "change,message",
    [
        (dict(rows=["Top", "Shoulder", "Sill"]), "in front of this wheel opening"),
        (dict(rows=["Top", "Shoulder", ["LipF", "Sill"]]), "behind this wheel opening"),
        (dict(rows=["Top", "Nope"]), "No approved curve matches Nope"),
        (dict(rows=["Top"]), "at least two rows"),
        (dict(nose="Shoulder"), "center plane"),
        (dict(rows=["Top", ["Shoulder", "Sill"], ["LipF", "LipR"]]), "overlap"),
    ],
)
def test_refusals_name_the_curve(change, message):
    c = curves()
    with pytest.raises(ValueError, match=message):
        plan.expand({**GRID, **change}, c, roles(c), 5)


def test_starved_side_keeps_even_quads():
    # The short sill stub beside a wheel must not force huge quads on the long opposite edge.
    c = curves()
    p = plan.expand(GRID, c, roles(c), 5)
    longest = {}
    keep = net.STARVE
    for weight in (1, keep):
        net.STARVE = weight
        r = net.build(dict(patches=p["patches"], fit=p["fit"], mirror=True), p["curves"], 110)
        q = r["target"][r["quads"]]
        longest[weight] = np.percentile(np.linalg.norm(np.roll(q, -1, 1) - q, axis=2), 99)
    net.STARVE = keep
    assert longest[keep] < 0.85 * longest[1] and longest[keep] < 275, longest


def test_curvature_ignores_sideways_grid_lines():
    # A flat, sheared and kinked grid has no bending at all.
    x, y = np.meshgrid(np.arange(7.0) * 100, np.arange(7.0) * 100)
    x = x + 0.5 * np.abs(y - 300)
    pts = np.stack([x, y, 0.2 * x - 0.1 * y], -1).reshape(-1, 3)
    i = np.arange(49).reshape(7, 7)
    quads = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    topo = net.Topology(quads, 49)
    _, rhs = net.curvature(topo, pts, net.normals(pts, quads))
    assert np.abs(rhs).max() < 1e-6


def test_a_row_still_knows_its_own_curves():
    # A fold is declared by the name of a saved curve. Inside a chained row that name must survive.
    x = np.linspace(-2000, 2000, 41)
    line = np.c_[x, np.full(41, -800.0), np.full(41, 900.0)]
    row = plan.Row("row", [net.Path("Front", line[:18]), net.Path("Back", line[22:])], side=-1)
    assert [n for n, _, _ in row.spans] == ["Front", "Back"]
    assert row.source(0.1) == "Front" and row.source(0.9) == "Back" and row.source(0.5) is None
