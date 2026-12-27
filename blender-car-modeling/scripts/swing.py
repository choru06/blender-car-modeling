"""Doors, hood and tailgate have to open. Finds for each the hinge axis with the most room and turns it all the way, looking for whatever is hit.

A door hinge stands a little behind the front edge and a little below the skin. While the door opens, that edge goes forward and in, behind the fender. How far
forward depends on how deep the axis lies: the deeper, the sooner the edge meets the fender. So a gap of 4 mm allows only certain places for the axis, and where the
front edge bends too much in side view there is none at all. That is a fault of the drawing, not of the hinge."""

from collections import defaultdict

import anatomy
import numpy as np
from iron import unit
from scipy.spatial import cKDTree

FOLLOWERS = {"front_door": ("frame", "trim", "door_glass", "fixed_glass", "cladding"), "rear_door": ("frame", "trim", "door_glass", "fixed_glass", "cladding"), "gate": ("rear_glass", "spoiler", "trim", "plate"), "hood": ("grille", "trim", "mesh")}
OPENS = {"front_door": 68, "rear_door": 70, "hood": 50, "gate": 82}  # degrees
ROOM = 2.0  # mm that must stay free on the way. Rivian asks for 2 between door and hood
SHELL = 12.0  # mm, how deep the edge flange of a fixed panel goes


def groups(roles, touch, follows=None):
    """closure -> its panels. Whatever is fixed to a door more than to anything that stays goes with it"""
    out = {r: {p for p, q in roles.items() if q == r} for r in anatomy.MOVING if r in roles.values()}
    of = {p: r for r, ps in out.items() for p in ps}
    if follows is not None and not isinstance(follows, dict):
        raise ValueError("follows maps panel names to a closure role or fixed")
    for panel, parent in (follows or {}).items():
        if panel not in roles or panel in of or not isinstance(parent, str) or (parent != "fixed" and parent not in out):
            raise ValueError(f"follows.{panel}: choose an attachment and an existing closure or fixed")
        if parent != "fixed":
            of[panel] = parent
    for _ in range(6):
        for p, role in roles.items():
            if p in of or p in (follows or {}):
                continue
            hold, stay = defaultdict(float), 0.0
            for a, b, kind, mm in touch:
                if p in (a, b) and kind != "open":
                    o = b if a == p else a
                    if of.get(o) in FOLLOWERS and role in FOLLOWERS[of[o]]:
                        hold[of[o]] += mm
                    elif roles.get(o) in anatomy.STEEL or roles.get(o) in anatomy.BUMPERS or roles.get(o) in ("cladding", "skid"):
                        stay += mm
            if hold and (max(hold.values()) > stay or role == "door_glass"):
                of[p] = max(hold, key=hold.get)
    for p, r in of.items():
        out[r].add(p)
    return out


def dense(P, Q, step=1.5):
    """Points all over these squares, none more than about step apart"""
    a, b, c, d = (P[Q[:, i]] for i in range(4))
    n = int(np.clip(np.ceil(max(np.percentile(np.linalg.norm(b - a, axis=1), 90), np.percentile(np.linalg.norm(d - a, axis=1), 90)) / step), 1, 6))
    u, v = (x.ravel()[None, :, None] for x in np.meshgrid(*[(np.arange(n) + 0.5) / n] * 2))
    return (a[:, None] * (1 - u) * (1 - v) + b[:, None] * u * (1 - v) + c[:, None] * u * v + d[:, None] * (1 - u) * v).reshape(-1, 3)


def turned(X, at, axis, deg):
    """Turned about an axis by so many degrees"""
    k, t, v = unit(np.asarray(axis, float)), np.radians(deg), X - at
    return at + v * np.cos(t) + np.cross(k, v) * np.sin(t) + np.outer(v @ k, k) * (1 - np.cos(t))


def way_round(role):
    """The axis, and the sense in which the free end goes out"""
    return np.array([0, 0, 1.0]) if role in anatomy.DOORS else np.array([0, -1.0, 0]) if role == "gate" else np.array([0, 1.0, 0])


def edges_of(body, own, moving, fixed, half):
    """The edge of the part that opens, with its hem, and what stands around it, with its flange"""
    P, Q, kind, Z = body["points"], body["quads"], body["kind"], body["deep"]
    y = P[Q].mean(1)[:, 1]
    here = y > -1 if half else np.full(len(Q), True)
    m = np.isin(own, list(moving)) & here
    rim = m & (kind == 1) & (Z[Q].max(1) < 3.2)
    M = dense(P, Q[rim], 3.0)
    reach = cKDTree(M)
    f = np.isin(own, list(fixed)) & here & (kind < 3) & (Z[Q].max(1) < SHELL)
    f &= reach.query(P[Q].mean(1), distance_upper_bound=90.0)[0] < 90
    F = dense(P, Q[f])
    near = cKDTree(F).query(M, distance_upper_bound=60.0)[0] < 60
    return M[near], F, P[np.unique(Q[m & (kind == 0)])]


def depth(body):
    """How far below its own skin each point lies: 0 on the sheet, counted down the walls of the gaps"""
    P, Q, kind = body["points"], body["quads"], body["kind"]
    z, skin = np.full(len(P), np.inf), np.unique(Q[kind == 0])
    z[skin] = 0
    E = np.vstack([Q[kind > 0][:, [0, 3]], Q[kind > 0][:, [1, 2]]])  # from ring to ring
    d = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
    for _ in range(12):
        new = z.copy()
        np.minimum.at(new, E[:, 1], z[E[:, 0]] + d)
        np.minimum.at(new, E[:, 0], z[E[:, 1]] + d)
        if np.array_equal(new, z):
            break
        z = new
    return np.where(np.isfinite(z), z, 99.0)


def room(M, F, at, axis, most, fine=False):
    """Least distance on the way open -> mm, at which angle, where. fine: the first degrees in steps so small that nothing thin is passed over"""
    tree, best = F if isinstance(F, cKDTree) else cKDTree(F), (np.inf, 0, None)
    F = tree.data
    first = tree.query(M)[0]
    for deg in [*(np.arange(1, 25) * 0.125 if fine else ()), *np.arange(4 if fine else 1, 24, 1.0), *np.arange(24, most + 0.1, 4.0)]:
        X = turned(M, at, axis, deg)
        d, i = tree.query(X, distance_upper_bound=25.0)
        d = np.where(first < ROOM, 99.0, d)  # what lies closer than that when shut was drawn so. gap_widths speaks of it
        k = int(d.argmin())
        if d[k] < best[0]:
            best = (float(d[k]), float(deg), F[i[k]] if i[k] < len(F) else X[k])
        if best[0] < 0.3:
            break
    return best


def hinge(role, M, F, S):
    """The axis with the most room, of those that can be built. S: the skin of the part"""
    tries = []
    if role in anatomy.DOORS:
        zone = np.percentile(S[:, 2], (12, 62))
        E = M[(M[:, 0] < np.percentile(M[:, 0], 45)) & (M[:, 2] > zone[0]) & (M[:, 2] < zone[1])]
        lo = [E[np.abs(E[:, 2] - z) < 25] for z in zone + [30, -30]]
        lo = [e[e[:, 0] < e[:, 0].min() + 6] for e in lo]
        for back in (30, 45, 60, 80, 105, 135):
            for low in (6, 12, 18, 25, 35, 50):
                for lean in (0.0, 2.0, 3.5):  # the top leans in, so the door falls shut by itself
                    x = max(e[:, 0].min() for e in lo) + back
                    mid = np.mean([[x, e[:, 1].max() - low, e[:, 2].mean()] for e in lo], 0)
                    axis = unit(np.array([0, -np.tan(np.radians(lean)), 1.0]))
                    tries.append((mid, axis, dict(behind_edge_mm=back, below_skin_mm=low, leans_in_deg=lean)))
    else:
        end = M[:, 0].max() if role == "hood" else M[:, 0].min()
        E = M[np.abs(M[:, 0] - end) < 60]
        mid_ = E[np.abs(E[:, 1]) < 250] if (np.abs(E[:, 1]) < 250).any() else E
        x0, z0 = (mid_[:, 0].max() if role == "hood" else mid_[:, 0].min()), mid_[:, 2].max()
        for along in (-90, -60, -30, 0, 30, 60, 90):
            for low in (10, 20, 35, 50, 70, 100):
                tries.append((np.array([x0 + along, 0, z0 - low]), way_round(role), dict(behind_edge_mm=along if role == "hood" else -along, below_skin_mm=low)))
    few, F = M[:: max(1, len(M) // 1500)], cKDTree(F)
    rough = sorted((-room(few, F, at, axis, 24)[0], k) for k, (at, axis, _) in enumerate(tries))[:4]
    out = []
    for _, k in rough:
        at, axis, words = tries[k]
        mm, deg, where = room(M[:: max(1, len(M) // 6000)], F, at, axis, OPENS[role], fine=True)
        out.append((mm, deg, where, at, axis, words))
    return max(out, key=lambda r: r[0])


def run(body, roles, touch, follows=None):
    """body: points, quads, kind, panel of finished.npz -> rows, one per part that opens"""
    body = dict(body, deep=depth(body))
    own = np.array([anatomy.base(p) for p in body["panel"]])
    sets, out = groups(roles, touch, follows), {}
    for role, moving in sets.items():
        fixed = {p for p in roles if p not in moving and not (role == "rear_door" and roles[p] == "front_door") and p not in (sets.get("rear_door", ()) if role == "front_door" else ())}
        if role == "rear_door":
            fixed |= {p for p in sets.get("front_door", ())}
        M, F, S = edges_of(body, own, moving, fixed, role in anatomy.DOORS)
        if len(M) < 20 or len(F) < 20:
            continue
        mm, deg, where, at, axis, words = hinge(role, M, F, S)
        out[role] = dict(panels=sorted(moving), hinge_mm=np.round(at, 1).tolist(), axis=np.round(axis, 4).tolist(), opens_deg=OPENS[role], least_room_mm=round(min(mm, 25.0), 1), at_deg=round(deg), at_mm=np.round(where, 0).astype(int).tolist() if where is not None else None, **words)
    return out
