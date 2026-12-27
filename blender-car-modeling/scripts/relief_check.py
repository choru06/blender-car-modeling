"""Check the sign of ONE proposed stamp on an uncut skin, a registered section or photo cues."""

import numpy as np
from quality import array, check, flag, file_id, read, write
from relief import SIGNS, positive, unknown, relief_profile, photo_relief
from skin_cast import VIEWS


def _cuts(d, photo):
    cuts = d.get("cuts")
    check(isinstance(cuts, list) and 1 <= len(cuts) <= 32, "Use 1..32 cuts across the same feature")
    names = {"a", "b", "span"} | ({"view"} if photo else set())
    for cut in cuts:
        check(
            isinstance(cut, dict) and set(cut) <= names and {"a", "b"} <= set(cut),
            "Give a, b and optionally span per cut",
        )
        a, b = array([cut["a"], cut["b"]], (2, 2), "cut")
        check(np.linalg.norm(b - a) > 1e-5, "Use two different endpoints")
        if photo:
            check(isinstance(cut.get("view"), str), "Name the source view on each cut")
    return cuts


def _photos(d, base, sources):
    from cue_view import Cues

    primary = Cues(base / d["bundle"])
    sources["bundle"] = file_id(primary.folder / "report.json")
    second = Cues(base / d["cross"]) if "cross" in d else None
    if second is not None:
        check(primary.report["backend"] != second.report["backend"], "Use a different depth model for cross")
        sources["cross"] = file_id(second.folder / "report.json")
    cuts = _cuts(d, True)
    seen = set()
    rows = []
    for cut in cuts:
        key = cut["view"]
        check(key in primary.views, "Unknown cue view")
        meta = primary.views[key]
        stamp = meta["source_sha256"]
        check(stamp not in seen, "Use each photo only once per feature")
        seen.add(stamp)

        def sample(c):
            return photo_relief(c, key, cut["a"], cut["b"], span=cut.get("span", (0.2, 0.8)), trace=True)

        first = sample(primary)
        item = dict(cut=cut, primary=first, sign=first["sign"])
        if second is not None:
            check(
                key in second.views
                and second.views[key]["source_sha256"] == stamp
                and second.views[key]["size_px"] == meta["size_px"],
                "Cross must use the same source photo",
            )
            item["cross"] = sample(second)
            if item["cross"]["sign"] != first["sign"]:
                item.update(unknown("models disagree"))
        if item["sign"] not in SIGNS:
            item.setdefault("reason", first.get("reason", "inconclusive photo"))
        rows.append(item)
    return rows


def _depth(base, d, key, uv, sources):
    from delta import sample

    vals, _, sha = sample(base / d[key], d["view"], d.get("material"), np.r_[uv.min(0), uv.max(0)], uv)
    sources[key] = sha
    return vals


def _body(d, base, sources, minimum):
    rows = _cuts(d, False)
    # One geometry read and one projection index per object, even with many cuts.
    q = np.array([np.linspace(r["a"], r["b"], 121) for r in rows]).reshape(-1, 2)
    z = _depth(base, d, "body", q, sources).reshape(-1, 121)
    ref = _depth(base, d, "master", q, sources).reshape(-1, 121) if "master" in d else [None] * len(rows)
    return [
        dict(
            cut=cut,
            **relief_profile(v, reference=r, span=cut.get("span", (0.2, 0.8)), minimum=minimum, trace=True),
        )
        for cut, v, r in zip(rows, z, ref)
    ]


def _ties(d, base, sources, minimum):
    from car_tools import Shots

    rig = Shots(base / d["rig"])
    sources["rig"] = file_id(base / d["rig"])
    noise = positive(d.get("noise_px", 1.0), "noise_px")
    ties = d["ties"]
    check(isinstance(ties, list) and 5 <= len(ties) <= 257, "Give 5..257 ordered physical ties")
    points = []
    stats = []
    for pixels in ties:
        check(
            isinstance(pixels, dict) and len(pixels) >= 2 and set(pixels) <= set(rig.P),
            "Each tie requires at least two known views",
        )
        for key, p in pixels.items():
            uv = array(p, (2,), "pixel")
            cam = rig.cameras[key]
            check((uv >= 0).all() and (uv < [cam["width"], cam["height"]]).all(), "Tie outside photo")
        try:
            point, metrics = rig.tie(pixels, noise)
        except (ValueError, np.linalg.LinAlgError):
            return [unknown("invalid triangulation or repeated view")]
        points.append(point)
        stats.append(metrics)
    xyz = np.stack(points)
    i, j, k, sign = VIEWS[d["view"]]
    q = xyz[:, [i, j]]
    vec = q[-1] - q[0]
    length = float(np.linalg.norm(vec))
    sigma = max(u["sigma_mm"] for u in stats)
    info = dict(
        min_angle_deg=min(u["angle_deg"] for u in stats),
        sigma_mm=sigma,
        max_error_px=max(max(u["errors_px"].values()) for u in stats),
    )
    if info["min_angle_deg"] < 8 or length < 10 * sigma:
        return [unknown("weak parallax or short section", geometry=info)]
    if info["max_error_px"] > max(0.35, 3 * noise):
        return [unknown("high reprojection error", geometry=info)]
    t = (q - q[0]) @ vec / length**2
    off = np.linalg.norm(q - q[0] - t[:, None] * vec, axis=1).max()
    if (np.diff(t) * length <= sigma).any() or off > max(0.01 * length, 3 * sigma):
        return [unknown("unordered or crooked tie section", geometry=info)]
    if np.min(xyz[:, k] * sign) < 0:
        return [unknown("check exterior side", geometry=info)]
    ref = _depth(base, d, "master", q, sources) if "master" in d else None
    record = relief_profile(
        xyz[:, k] * sign,
        reference=ref,
        stations=t,
        minimum=max(minimum, 3 * float(sigma)),
        span=d.get("span", (0.2, 0.8)),
        trace=True,
    )
    if record["sign"] == "flat":
        record.update(unknown("within the uncertainty of camera ties"))
    return [dict(geometry=info, xyz_mm=xyz.round(5), **record)]


def _summary(rows, photo):
    votes = [row["sign"] for row in rows]
    if photo and len(rows) < 2:
        return "unknown", "supply another angle on the same exterior"
    if len(set(votes)) == 1:
        return votes[0], rows[0].get("reason")
    if "mixed" in votes or set(SIGNS) <= set(votes):
        return ("unknown" if photo else "mixed"), "cuts disagree"
    return "unknown", "incomplete support across cuts"


def svg(rows, unit, dst):
    # A section diagram, not a photograph or a depth-to-geometry conversion.
    source = next((r.get("primary", r) for r in rows if "trace" in r.get("primary", r)), None)
    if source is None:
        return
    d = source["trace"]
    z = np.asarray(d["outward"])
    base = np.asarray(d["base"])
    t = np.asarray(d["t"])
    lo, hi = d["span"]
    chord = z[0] * (1 - t) + t * z[-1]
    # Detrend both curves against the same chord, so sloping panels stay legible.
    span = max(1e-9, float(np.ptp(np.r_[z - chord, base - chord])))
    mid = (np.max([z - chord, base - chord]) + np.min([z - chord, base - chord])) / 2

    def path(y, color, dash=""):
        coords = " ".join(f"{40 + 640 * x:.2f},{154 - 172 * (v - mid) / span:.2f}" for x, v in zip(t, y))
        return f'<polyline stroke="{color}" stroke-width="2.8" fill="none" {dash} points="{coords}"/>'

    s = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="720" height="316" viewBox="0 0 720 316">',
        '<rect width="720" height="316" fill="#121c26"/>',
        f'<rect x="{40 + 640 * lo}" y="49" width="{640 * (hi - lo)}" height="210" fill="#1e3040"/>',
        path(np.zeros_like(t), "#52667a", 'stroke-dasharray="3 6"'),
        path(base - chord, "#eeba74", 'stroke-dasharray="7 5"'),
        path(z - chord, "#6ed9dc"),
        '<g font-family="monospace" font-size="14" fill="#d5e9f5">',
        f'<text x="40" y="31">Trace* / {source["sign"]} / centre {source["center"]:+.5g} {unit} / axis exaggerated</text>',
        '<text x="40" y="285"><tspan fill="#6ed9dc">surface</tspan>    <tspan fill="#eeba74">support</tspan>    dotted chord   /   up = outward or toward camera</text>',
        '<text x="40" y="306">* First available trace only. Use report.json for the combined decision.</text></g></svg>',
    ]
    (dst / "section.svg").write_text("".join(s), encoding="utf8")
    return "section.svg"


def run(src, dst):
    d = read(src)
    check(
        isinstance(d, dict) and len(set(d) & {"bundle", "rig", "body"}) == 1,
        "Choose one source: body, bundle or rig",
    )
    expected = d.get("expected")
    check(expected is None or expected in SIGNS, "Expected must be raised or recessed")
    reflection = "probe" in d
    photo = "bundle" in d or reflection
    geometry = "body" in d
    allowed = {"expected"}
    if reflection:
        allowed |= {"probe", "rig", "view", "master", "material", "masks", "select"}
        check(
            "rig" in d and "master" in d and d.get("view") in VIEWS,
            "A reflection test needs rig, master and exterior view",
        )
    elif photo:
        allowed |= {"bundle", "cross", "cuts"}
    else:
        allowed |= {"master", "min_mm", "view", "material"}
        allowed |= {"body", "cuts"} if geometry else {"rig", "ties", "span", "noise_px"}
        check(d.get("view") in VIEWS, "Choose an exterior view")
        check("material" not in d or geometry or "master" in d, "Material requires a surface")
    check(set(d) <= allowed, "Unknown relief fields: " + str(sorted(set(d) - allowed)))
    sources = {}
    if reflection:
        from relief_reflection import probe

        rows, (sign, reason) = probe(d, src.parent, sources)
        mode, unit = "reflection", "RGB error"
    elif photo:
        rows = _photos(d, src.parent, sources)
        mode, unit = "photo", "view-range"
    else:
        minimum = positive(d.get("min_mm", 0.5), "min_mm")
        rows = (_body if geometry else _ties)(d, src.parent, sources, minimum)
        mode, unit = ("surface" if geometry else "ties"), "axis-mm"
    if not reflection:
        sign, reason = _summary(rows, photo)
    measured = geometry and "master" in d
    issues = []
    if sign in ("unknown", "mixed") or (sign == "flat" and expected):
        flag(issues, "UNCERTAIN_RELIEF", "feature", reason or "Verify the support", "REVIEW")
    elif expected and sign != expected:
        flag(
            issues,
            "REVERSED_RELIEF",
            "feature",
            "Check exterior, support and sign before editing",
            "FAIL" if measured else "REVIEW",
            expected=expected,
            observed=sign,
        )
    status = issues[0]["severity"] if issues else "PASS" if measured else "ESTIMATE"
    brief = dict(relief=sign, basis=mode if not geometry else ("master" if measured else "fitted"))
    if sign in SIGNS and not photo:
        brief["center_mm"] = round(float(np.median([r["center"] for r in rows])), 4)
    if reflection:
        brief["first"] = [[s["view"], s.get("reason", s["sign"])] for s in rows[:2]]
    if issues:
        brief["why"] = issues[0]["action"]
        brief["next"] = (
            "Check registered ties or the uncut skin"
            if photo
            else "Verify support, direction and section placement"
        )
    preview = svg(rows, unit, dst)
    if preview:
        brief["look_at"] = [preview]
    report = dict(
        schema="car-relief/1",
        status=status,
        view=d.get("view"),
        scope=(
            "Image hint only. No metric depth."
            if photo
            else "Signed exterior-axis displacement. Fixed-camera ties and fitted shoulders are estimates."
        ),
        sign=sign,
        unit=unit,
        source=sources,
        expected=expected,
        issues=issues,
        sections=rows,
        brief=brief,
    )
    if reflection:
        report.update(
            probe=d["probe"],
            levels=[0, -0.5, -1, 0.5, 1],
            scope="Conditional appearance comparison on one unobstructed glossy sheet. No measured depth.",
        )
    write(dst / "report.json", report)
    return report
