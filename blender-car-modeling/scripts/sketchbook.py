"""Authoring helper for the shape command. Use in a normal host Python session, in millimetres.
A Sketch records editable rails; writing the JSON does not open Blender or modify a scene.
"""

from pathlib import Path
import numpy as np
from body_sketch import check_dimensions, integer, vec
from quality import check, write


class Sketch:
    def __init__(self, name, dimensions, wheels=True):
        self.data = dict(
            name=name, dimensions=check_dimensions(dimensions), wheels=wheels, rails={}, patches=[]
        )

    def rail(self, name, points, *, mode="pchip", stationed=False):
        check(name not in self.data["rails"], "Duplicate rail " + name)
        p = np.asarray(points, float)
        check(
            p.ndim == 2 and p.shape[1] == 3 and len(p) >= 2 and np.isfinite(p).all(),
            name + ": expected XYZ stations",
        )
        row = dict(points=p.round(6).tolist(), mode=mode)
        if stationed:
            row["knots"] = list(range(len(p)))
        self.data["rails"][name] = row
        return name

    def loft(
        self,
        name,
        rails,
        out,
        role="body",
        material="paint",
        owner="body",
        *,
        u=24,
        v=8,
        mirror=True,
        smooth=True,
        mode="pchip",
        knots=None,
    ):
        spec = dict(
            name=name,
            rails=rails,
            out=vec(out).tolist(),
            role=role,
            material=material,
            owner=owner,
            u=integer(u),
            v=integer(v),
            mirror=mirror,
            smooth=smooth,
            mode=mode,
        )
        if knots is not None:
            spec["knots"] = list(knots)
        self.data["patches"].append(spec)
        return self

    def sheet(
        self,
        name,
        fn,
        out,
        role="body",
        material="paint",
        owner="body",
        *,
        u=24,
        v=8,
        knots=(9, 4),
        mirror=True,
        smooth=True,
        mode="pchip",
    ):
        nu, nv = knots
        U = np.linspace(0, 1, integer(nu))
        stations = np.linspace(0, 1, integer(nv))
        rails = [
            self.rail(name + "." + str(i), [fn(float(x), float(t)) for x in U], mode=mode, stationed=True)
            for i, t in enumerate(stations)
        ]
        return self.loft(
            name,
            rails,
            out,
            role,
            material,
            owner,
            u=u,
            v=v,
            mirror=mirror,
            smooth=smooth,
            mode=mode,
            knots=stations,
        )

    def border(
        self, name, bottom, top, left, right, out, role="body", material="paint", owner="body", **options
    ):
        self.data["patches"].append(
            dict(
                name=name,
                border=[bottom, top, left, right],
                out=vec(out).tolist(),
                role=role,
                material=material,
                owner=owner,
                **options,
            )
        )
        return self

    def save(self, path):
        write(Path(path), self.data)


def marks(uv, view, origin, px_per_m, depth):
    """Lift an orthographic drawing onto agent-supplied depths in the missing world axis.
    Do not use on an uncalibrated photograph or estimate view-depth from brightness."""
    from shape_view import AXES

    check(view in AXES and px_per_m > 0, "Choose a supported orthographic view with a positive scale")
    x, y, s, _ = AXES[view]
    ab = (np.asarray(uv, float) - np.asarray(origin, float)) * 1000 / px_per_m
    P = np.zeros((len(ab), 3))
    P[:, x], P[:, y], P[:, 3 - x - y] = ab[:, 0] * s, -ab[:, 1], depth
    check(np.isfinite(P).all(), "Invalid registration")
    return P
