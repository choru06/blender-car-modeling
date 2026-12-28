"""A vehicle's own guide network. Rail lofts, four-sided patches and wheel datums, in mm."""

from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache

import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline
from quality import check
from car_tools import grid, patch


@dataclass
class Part:
    name: str
    role: str
    material: str
    owner: str
    points: np.ndarray
    quads: np.ndarray
    triangles: np.ndarray = None
    smooth: bool = True


def vec(value):
    p = np.asarray(value, dtype=float)
    check(p.shape == (3,) and np.isfinite(p).all(), "Use finite [X,Y,Z] coordinates in millimetres")
    return p


def integer(n, lo=2, hi=256):
    check(type(n) is int and lo <= n <= hi, f"Choose a count in [{lo},{hi}]")
    return n


def interpolate(points, t, mode="pchip", knots=None):
    """Arc stations for a rail. Traverse rails can specify homologous parameter values."""
    points = np.asarray(points, float)
    steps = np.linalg.norm(np.diff(points, axis=0), axis=-1)
    if steps.ndim > 1:
        steps = np.mean(steps, axis=tuple(range(1, steps.ndim)))
    x = np.r_[0.0, np.cumsum(steps)] if knots is None else np.asarray(knots, float)
    check(
        x.shape == (len(points),) and np.all(np.diff(x) > 1.0e-8),
        "Separate consecutive rail points and stations",
    )
    u = x[0] + np.asarray(t) * (x[-1] - x[0])
    if mode == "line" or len(x) == 2:
        j = np.clip(np.searchsorted(x, u) - 1, 0, len(x) - 2)
        f = ((u - x[j]) / (x[j + 1] - x[j])).reshape((len(u),) + (1,) * (points.ndim - 1))
        return points[j] + (points[j + 1] - points[j]) * f
    check(mode in ("pchip", "spline"), "Use line, pchip or spline interpolation")
    if mode == "spline":
        return CubicSpline(x, points, axis=0, bc_type="natural")(u)
    return PchipInterpolator(x, points, axis=0)(u)


def check_dimensions(d):
    check(
        isinstance(d, dict)
        and set(d)
        <= {
            "length",
            "width",
            "height",
            "wheelbase",
            "front",
            "diameter",
            "section",
            "track",
            "hub_height",
            "rear_diameter",
            "rear_section",
            "rear_hub_height",
        },
        "Supply length, width, height, wheelbase, front, diameter, section, track and optional hub_height in mm",
    )
    for k in ("length", "width", "height", "wheelbase", "front", "diameter", "section"):
        check(type(d.get(k)) in (int, float) and 0 < d[k] < 50000, f"Missing or invalid {k} in mm")
    check(
        d["front"] + d["wheelbase"] < d["length"]
        and d["diameter"] < d["height"]
        and d["section"] < d["diameter"],
        "Check units, front overhang, wheelbase and tyre dimensions",
    )
    t = d.get("track")
    check(
        isinstance(t, list) and len(t) == 2 and all(0 < a <= d["width"] for a in t),
        "track uses front and rear tread mm",
    )
    for field in ("hub_height", "rear_diameter", "rear_section", "rear_hub_height"):
        if field in d:
            check(type(d[field]) in (int, float) and np.isfinite(d[field]), f"Invalid {field}")
    check(0 < d.get("hub_height", d["diameter"] / 2) < d["diameter"], "Check hub_height")
    diameter = d.get("rear_diameter", d["diameter"])
    check(0 < d.get("rear_section", d["section"]) < diameter < d["height"], "Check rear tyre dimensions")
    check(0 < heights(d)[1] < diameter, "Check rear_hub_height")
    return d


def heights(d):
    h = d.get("hub_height", d["diameter"] * 0.5)
    rear = d["rear_diameter"] * 0.5 if "rear_diameter" in d else h
    return h, d.get("rear_hub_height", rear)


def datums(d):
    x = d["wheelbase"] * 0.5
    h, r = heights(d)
    return {
        "front_hub": [-x, d["track"][0] * 0.5, h],
        "rear_hub": [x, d["track"][1] * 0.5, r],
        "front_x": -x - d["front"],
        "rear_x": d["length"] - x - d["front"],
        "roof_z": d["height"],
        "half_width": d["width"] * 0.5,
    }


def axle_shift(d, frame):
    """X translation in mm from the given frame to axle midpoint, once for scene or pose."""
    check(frame in ("bounds", "axles"), "frame must be bounds or axles")
    return (d["length"] - d["wheelbase"]) * 0.5 - d["front"] if frame == "bounds" else 0.0


def wheel_parts(d):
    """Unstyled wheel proxies only. Datum, true nominal outer diameter, width and ground are separate."""
    b = datums(d)
    angle = np.linspace(0, 2 * np.pi, 65)[:-1]
    for tag in ("front", "rear"):
        R = d.get(tag + "_diameter", d["diameter"]) / 2
        w = d.get(tag + "_section", d["section"]) / 2
        centre = np.array(b[tag + "_hub"])
        profile = [
            (-w, 0.68 * R),
            (-w, 0.87 * R),
            (-w * 0.86, R),
            (0.86 * w, R),
            (w, 0.87 * R),
            (w, 0.68 * R),
        ]
        # A stub hub stays behind the visible tyre sidewall.
        for label, stations, mat in (
            ("Tyre", profile, "rubber"),
            ("Rim", [(w * 0.87, 0.05 * R), (w * 0.91, 0.65 * R), (w, 0.68 * R)], "rim"),
        ):
            rings = np.asarray(
                [
                    np.column_stack((r * np.cos(angle), np.full_like(angle, y), r * np.sin(angle)))
                    for y, r in stations
                ]
            )
            rings += centre
            rings[:, :, 2] = np.maximum(rings[:, :, 2], 0)
            v = np.arange(rings.shape[0] * 64).reshape(-1, 64)
            a, b1 = v[:-1], v[1:]
            q = np.stack((a, b1, np.roll(b1, -1, axis=1), np.roll(a, -1, axis=1)), axis=-1).reshape(-1, 4)
            if mat == "rim":
                q = q[:, ::-1]
            part = Part(tag.title() + " " + label, "wheel", mat, tag + "_wheel", rings.reshape(-1, 3), q)
            yield part
            yield reflected(part)


def reflected(part):
    return Part(
        part.name + "~",
        part.role,
        part.material,
        part.owner,
        part.points * [1, -1, 1],
        part.quads[:, ::-1],
        smooth=part.smooth,
    )


def surface(spec):
    """No car class, inferred crease or generic SUV is inserted into the design."""
    check(
        set(spec) <= {"dimensions", "nodes", "rails", "patches", "wheels", "name", "notes", "schema"},
        "Unknown sketch key",
    )
    d = check_dimensions(spec["dimensions"])
    nodes = {k: vec(v) for k, v in spec.get("nodes", {}).items()}
    rails = spec["rails"]
    check(
        isinstance(rails, dict) and rails and all(not k.startswith("-") for k in rails),
        "Name the primary rails",
    )

    @lru_cache(maxsize=512)
    def path(k, count):
        if k.startswith("-"):
            return path(k[1:], count)[::-1]
        check(k in rails, "No such design rail " + k)
        r = rails[k]
        opt = dict(points=r) if isinstance(r, list) else r
        check(
            isinstance(opt, dict) and "points" in opt and set(opt) <= {"points", "knots", "mode"},
            k + ": specify points, knots or mode",
        )
        P = np.array([nodes[v] if isinstance(v, str) else vec(v) for v in opt["points"]])
        check(len(P) >= 2, k + ": a rail needs two or more points")
        return interpolate(P, np.linspace(0, 1, count), opt.get("mode", "pchip"), opt.get("knots"))

    parts = []
    names = set()
    check(0 < len(spec["patches"]) <= 400, "Use 1..400 primary patches")
    for item in spec["patches"]:
        check(
            set(item)
            <= {
                "name",
                "role",
                "material",
                "owner",
                "rails",
                "border",
                "u",
                "v",
                "mode",
                "out",
                "mirror",
                "smooth",
                "knots",
                "bulge",
            },
            "Unknown patch option: " + str(item.get("name")),
        )
        name = item["name"]
        check(
            isinstance(name, str)
            and name
            and len(name.encode()) <= 59
            and name not in names
            and not name.endswith("~"),
            "Use unique patch names under 60 bytes",
        )
        names.add(name)
        out = vec(item["out"])
        check(np.linalg.norm(out) > 1.0e-5, name + ": give the typical outward direction")
        nu, nv = integer(item.get("u", 24)), integer(item.get("v", 8))
        check(("border" in item) != ("rails" in item), name + ": choose rails or border")
        if "rails" in item:
            keys = item["rails"]
            check(isinstance(keys, list) and len(keys) >= 2, name + ": need two or more rails")
            along = np.stack([path(k, nu + 1) for k in keys])
            R = interpolate(along, np.linspace(0, 1, nv + 1), item.get("mode", "pchip"), item.get("knots"))
        else:
            keys = item["border"]
            check(isinstance(keys, list) and len(keys) == 4, name + ": bottom, top, left, right")
            R = patch(*(path(k, (nu if i < 2 else nv) + 1) for i, k in enumerate(keys)))
        if "bulge" in item:
            a, b = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
            R = R + (16 * a * b * (1 - a) * (1 - b))[..., None] * vec(item["bulge"])
        P, Q = grid(R, out)
        # The graph must resolve the side of the car explicitly.
        part = Part(
            name,
            item["role"],
            item.get("material", "paint"),
            item.get("owner", "body"),
            np.asarray(P, float),
            np.asarray(Q, int),
            smooth=item.get("smooth", True),
        )
        check(
            isinstance(part.role, str)
            and part.role
            and isinstance(part.owner, str)
            and part.owner
            and isinstance(part.material, str),
            name + ": supply role, material and owner",
        )
        parts.append(part)
        if item.get("mirror", True):
            check(
                np.min(part.points[:, 1]) >= -0.05 and np.max(part.points[:, 1]) > 0.05,
                name + ": draw +Y only or disable mirror on this patch",
            )
            parts.append(reflected(part))
    if spec.get("wheels", True):
        parts.extend(wheel_parts(d))
    check(len(set(p.name for p in parts)) == len(parts), "Part and wheel names must differ")
    return parts


def pack(parts):
    P, tri, quads, ti, qi, names, roles, materials, owners, smooth = [], [], [], [], [], [], [], [], [], []
    n = 0
    for i, p in enumerate(parts):
        check(
            np.asarray(p.points).ndim == 2 and p.points.shape[1] == 3 and np.isfinite(p.points).all(),
            p.name + ": invalid points",
        )
        f = p.quads
        t = p.triangles if p.triangles is not None else np.vstack((f[:, [0, 1, 2]], f[:, [0, 2, 3]]))
        check(len(t) and t.min() >= 0 and t.max() < len(p.points), p.name + ": triangle indices")
        P.append(p.points)
        quads.append(f + n)
        tri.append(t + n)
        ti.append(np.full(len(t), i, np.int32))
        qi.append(np.full(len(f), i, np.int32))
        n += len(p.points)
        names.append(p.name)
        roles.append(p.role)
        materials.append(p.material)
        owners.append(p.owner)
        smooth.append(p.smooth)
    check(n and n < 8000000, "Empty or excessive preview")
    return dict(
        points=np.vstack(P),
        tri=np.vstack(tri).astype(np.int32),
        quads=np.vstack(quads).astype(np.int32),
        part=np.concatenate(ti),
        quad_part=np.concatenate(qi),
        names=np.array(names),
        roles=np.array(roles),
        materials=np.array(materials),
        owners=np.array(owners),
        smooth=np.array(smooth),
    )


def select(model, patterns):
    """Match part names, role:name, mat:name or owner:name. Ignore the mirror suffix for names."""
    if isinstance(patterns, str):
        patterns = [patterns]
    check(isinstance(patterns, list) and all(isinstance(v, str) for v in patterns), "Use part patterns")
    if not patterns or "*" in patterns:
        return np.full(len(model["names"]), bool(patterns), dtype=bool)
    keys = list(zip(model["names"], model["roles"], model["materials"], model["owners"]))
    if not any(char in pattern for pattern in patterns for char in "*?["):
        wanted = set(patterns)
        return np.array([not wanted.isdisjoint((n, n.rstrip("~"), "role:" + r, "mat:" + m, "owner:" + o))
                         for n, r, m, o in keys], dtype=bool)
    return np.array(
        [
            any(
                any(fnmatchcase(k, s) for k in (n, n.rstrip("~"), "role:" + r, "mat:" + m, "owner:" + o))
                for s in patterns
            )
            for n, r, m, o in keys
        ]
    )
