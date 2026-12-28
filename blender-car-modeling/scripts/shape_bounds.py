"""Optional package constraints on explicitly chosen components, independent of camera evidence."""

import numpy as np
from body_sketch import datums, select
from quality import check, flag

FACES = ("front", "left", "ground", "rear", "right", "roof")
ACCESSORIES = ("mirror", "antenna", "wheel", "interior")


def within_body(data, dimensions, proposed_points):
    """Keep the existing excess as a ceiling for trials on a Study with fixed topology."""
    excluded = ["role:" + role for role in ACCESSORIES]
    return (not select(data, excluded).all()
            and Envelope(data, dimensions, {"except": excluded}).fits(proposed_points))


class Envelope:
    def __init__(self, data, d, spec):
        check(
            isinstance(spec, dict) and set(spec) <= {"parts", "except", "tol_mm", "reach"},
            "envelope takes parts, except, tol_mm and optional reach",
        )
        selected = select(data, spec.get("parts", "*")) & ~select(
            data, spec.get("except", ["role:mirror", "role:antenna"])
        )
        self.ids = np.unique(data["tri"][selected[data["part"]]].ravel())
        check(len(self.ids) > 0, "No envelope parts matched")
        self.tol = spec.get("tol_mm", 0.0)
        check(
            type(self.tol) in (int, float) and np.isfinite(self.tol) and self.tol >= 0,
            "Invalid envelope tolerance",
        )
        reach = spec.get("reach", [])
        check(
            isinstance(reach, list) and all(k in FACES for k in reach),
            "reach takes front, rear, ground, roof, left or right",
        )
        self.reach = np.array([k in reach for k in FACES])
        m = datums(d)
        self.limit = np.array(
            [m["front_x"], -m["half_width"], 0.0, m["rear_x"], m["half_width"], m["roof_z"]]
        )
        self.reference = self.extra(data["points"])[0]
        self.rejected = 0
        self.blocked = {}

    def extra(self, P):
        p = P[self.ids]
        ext = np.r_[p.min(0), p.max(0)]
        signed = (ext - self.limit) * [-1, -1, -1, 1, 1, 1]
        return np.where(self.reach, abs(signed), signed), ext

    def fits(self, P):
        err, _ = self.extra(P)
        passed = bool(np.all(err <= np.maximum(self.tol, self.reference) + 1.0e-6))
        if not passed:
            self.rejected += 1
        return passed

    def blockers(self, P):
        """Current violated limits as vertex, coordinate, direction to avoid and name."""
        errors, ext = self.extra(P)
        for j in np.flatnonzero(errors > np.maximum(self.tol, self.reference) + 1e-6):
            axis = int(j % 3)
            edge = np.argmin if j < 3 else np.argmax
            vertex = int(self.ids[edge(P[self.ids, axis])])
            # A mandatory reach can also be violated by receding into the package.
            yield vertex, axis, float(np.sign(ext[j] - self.limit[j])), FACES[j]

    def report(self, P, issues):
        err, ext = self.extra(P)
        for j in np.flatnonzero(err > self.tol + 1.0e-6):
            label = FACES[j]
            i = np.argmin(P[self.ids, j % 3]) if j < 3 else np.argmax(P[self.ids, j % 3])
            flag(
                issues,
                "FORM_ENVELOPE",
                label,
                "Confirm scale, datum and part selection. Revisit the station that sets this extent.",
                actual_mm=float(ext[j]),
                target_mm=float(self.limit[j]),
                tol_mm=self.tol,
                near_mm=np.round(P[self.ids[i]], 2).tolist(),
                vertex=int(self.ids[i]),
            )
        return dict(
            extents_mm={k: float(v) for k, v in zip(FACES, ext)},
            size_mm=(ext[3:] - ext[:3]).round(4).tolist(),
            reach=[k for k, v in zip(FACES, self.reach) if v],
            tol_mm=self.tol,
            rejected_steps=self.rejected,
            blocked_controls={k: sorted(v) for k, v in self.blocked.items()},
        )
