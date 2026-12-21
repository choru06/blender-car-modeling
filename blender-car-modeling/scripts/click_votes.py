"""Decide whether a mismatch comes from one click or from the 3D curve. Contrast alone cannot:
a reflection and a door handle look just as sharp as a seam."""

from collections import defaultdict
import numpy as np
from photo_data import base
from quality import flag, intersect, project


def pair(name):
    """Both halves of a mirrored guide are one shape, so their clicks can vouch for each other."""
    for end in (".direct", ".opposite", ".L", ".R", ".Yp", ".Yn"):
        if name.endswith(end):
            return name[: -len(end)]
    return name


def triage(samples, issues, factor=3.0, floor_px=4.0):
    """Compare each held click with its own photo and with other clicks on the same curve."""
    by_view, by_curve = defaultdict(list), defaultdict(list)
    for key, r in samples.items():
        by_view[r["view"]].append(r["error_px"])
        by_curve[pair(r["curve"])].append((key, r))
    typical = {k: max(float(np.median(v)), 0.5) for k, v in by_view.items()}
    out = {}
    for key, r in samples.items():
        limit = max(floor_px, factor * typical[r["view"]])
        if r["error_px"] <= limit:
            continue
        mates = [o for k, o in by_curve[pair(r["curve"])] if k != key]
        fine = [o for o in mates if o["error_px"] <= max(floor_px, 2 * typical[o["view"]])]
        # One steady neighbour can be luck. Two, and a clear majority, are evidence.
        if len(fine) >= 2 and len(fine) >= 0.6 * len(mates):
            out[key] = "click"
            flag(
                issues,
                "CLICK_SUSPECT",
                key,
                "Other points support this curve. Reopen the original photo and recheck this click first.",
                "REVIEW",
                px=r["error_px"],
                curve=r["curve"],
            )
        elif len(mates) >= 2:
            out[key] = "curve"
            flag(
                issues,
                "CURVE_SUSPECT",
                r["curve"],
                "Several clicks disagree with this curve. Check the curve or the camera.",
                "REVIEW",
                px=r["error_px"],
                sample=key,
            )
        else:
            out[key] = "unknown"
            flag(
                issues,
                "CLICK_UNCONFIRMED",
                key,
                "Too few points on this curve to blame either one. Recheck the click, then add two more.",
                "REVIEW",
                px=r["error_px"],
                curve=r["curve"],
            )
    return out


def odd_view(P, observations, limit):
    """Leave out one photo at a time. Returns (status, view, error) for one physical point."""
    obs = {k: np.asarray(v, float) for k, v in observations.items() if k in P}
    views = sorted({base(k) for k in obs})
    if len(views) < 3:
        return None

    def spread(keys):
        x, info = intersect(P, {k: obs[k] for k in keys})
        return x, max(info["errors_px"].values()), info["angle_deg"]

    try:
        _, whole, _ = spread(obs)
    except (ValueError, np.linalg.LinAlgError):
        return None
    if whole <= limit:
        return None
    rows = []
    for v in views:
        rest = [k for k in obs if base(k) != v]
        if len({base(k) for k in rest}) < 2:
            continue
        try:
            x, left, angle = spread(rest)
            gone = [k for k in obs if base(k) == v]
            miss = max(float(np.linalg.norm(project(P[k], x) - obs[k])) for k in gone)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if angle >= 5:
            rows.append((left, v, miss))
    if not rows:
        return None
    rows.sort()
    left, v, miss = rows[0]
    clear = left <= limit * 0.6 and (len(rows) == 1 or rows[1][0] > max(limit, 2.5 * left))
    # Any two rays nearly meet. With three photos the odd one cannot be named with confidence.
    return ("click" if clear and len(views) >= 4 else "unclear"), v, max(miss, whole)


def tracks(P, table, issues, limit=5.0):
    """Screen named points before any curve exists."""
    found = {}
    for name, t in table.items():
        hit = odd_view(P, t.get("observations", {}), limit)
        if not hit:
            continue
        status, view, px = hit
        found[name] = dict(status=status, view=view, px=px)
        if status == "click":
            flag(issues, "CLICK_SUSPECT", view + "/" + name,
                 "The other photos agree without this one. Recheck this click first.", "REVIEW", px=px)  # fmt: skip
        else:
            flag(issues, "TRACK_DISAGREES", name,
                 "These photos do not show one physical point. Enlarge every click of this track.",
                 "REVIEW", px=px, first=view)  # fmt: skip
    return found
