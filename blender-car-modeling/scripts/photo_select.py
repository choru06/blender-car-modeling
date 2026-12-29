"""Rank working thumbnails for inspection. Appearance has no camera or identity semantics."""

from io import BytesIO
import math

import cv2 as cv
import numpy as np
from PIL import Image
from quality import check


REFLECTION_WEIGHT = {"low": 1.0, "medium": 0.9, "high": 0.73}
LIGHT_WEIGHT = {"studio": 1.32, "diffuse": 1.16, "direct": .82, "unknown": 1.}


def validate_hint(hint):
    check(
        isinstance(hint, dict) and hint and set(hint) <= {"azimuth_deg", "elevation_deg", "reflection", "lighting", "fits"},
        "view_hints entries take azimuth_deg, elevation_deg, lighting, fits and reflection",
    )
    for field, bound in (("azimuth_deg", 360), ("elevation_deg", 90)):
        if field in hint:
            angle = hint[field]
            check(type(angle) in (int, float) and -bound <= angle <= bound, f"Invalid {field}")
    check("elevation_deg" not in hint or "azimuth_deg" in hint, "elevation_deg requires azimuth_deg")
    if "reflection" in hint:
        level = hint["reflection"]
        check(isinstance(level, str) and level in REFLECTION_WEIGHT, "Use low, medium or high reflection")
    if "lighting" in hint:
        light = hint["lighting"]
        check(isinstance(light, str) and light in LIGHT_WEIGHT, "Use studio, diffuse, direct or unknown lighting")
    check(type(hint.get("fits", True)) is bool, "fits is a boolean for this particular subject and part")


def _separation(a, b):
    """Compare declared camera bearings only. Unknown heights give azimuth-only spacing."""
    if "azimuth_deg" not in a or "azimuth_deg" not in b:
        return None
    delta = abs(math.remainder(a["azimuth_deg"] - b["azimuth_deg"], 360))
    if "elevation_deg" not in a or "elevation_deg" not in b:
        return delta
    x, y = math.radians(a["elevation_deg"]), math.radians(b["elevation_deg"])
    dot = math.sin(x) * math.sin(y) + math.cos(x) * math.cos(y) * math.cos(math.radians(delta))
    return math.degrees(math.acos(max(-1, min(1, dot))))


class Sample:
    def __init__(self, thumb, view):
        rgb = np.asarray(thumb)
        gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
        mean, contrast = cv.meanStdDev(gray)
        mean, contrast = mean.item(), contrast.item()
        sharp = cv.meanStdDev(cv.Laplacian(gray, cv.CV_32F))[1].item()
        dark, light = (gray < 8).mean(), (gray > 247).mean()
        advice = []
        if mean < 45 or dark > 0.25:
            advice.append("dark")
        if mean > 210 or light > 0.25:
            advice.append("bright")
        if sharp < 7 or contrast < 12:
            advice.append("soft")
        view["thumb"] = dict(luma=round(mean), laplacian_sd=round(sharp, 1), advice=advice)
        w, h = view["size_px"]
        self.aspect = w / h
        self.resolution = min(w, h)
        # Saturate detail so that noisy backgrounds don't dominate the shortlist.
        self.quality = (
            0.35 * min(1, sharp / 20)
            + 0.25 * min(1, contrast / 42)
            + 0.25 * (1 - dark - light)
            + 0.15 * min(1, self.resolution / 1000)
        ) * (0.6 if advice else 1)
        self.rgb = cv.resize(rgb, (64, 48), interpolation=cv.INTER_AREA)
        layout = cv.resize(gray, (24, 18), interpolation=cv.INTER_AREA).astype(np.float32)
        self.layout = cv.normalize(layout - layout.mean(), None)
        # Retain a small preview, never re-open the original to draw the ranked page.
        self.preview = BytesIO()
        thumb.save(self.preview, "JPEG", quality=94)

    def matches(self, other):
        if abs(self.aspect - other.aspect) > 0.015 * min(self.aspect, other.aspect):
            return False
        if cv.norm(self.rgb, other.rgb, cv.NORM_L1) > 4.5 * self.rgb.size:
            return False
        # A similar background can mask a change confined to one wheel or pillar.
        delta = cv.absdiff(self.rgb, other.rgb)
        return cv.resize(delta, (16, 12), interpolation=cv.INTER_AREA).max() <= 20


def choose(samples, views, limit):
    """Form direct matches to a representative, then prefer variety among usable images."""
    hints = {k: views.get(k, {}).get("hint", {}) for k in samples}
    clarity = {}
    for k, hint in hints.items():
        if hint.get("fits") is False:
            continue
        light = LIGHT_WEIGHT.get(hint.get("lighting"), 1.)
        if hint.get("reflection") == "high":
            light = min(light, 1.)
        clarity[k] = REFLECTION_WEIGHT.get(hint.get("reflection"), 1.0) * light
    check(clarity, "No matching working views. Collect this variant or part")
    order = sorted(clarity, key=lambda k: (samples[k].resolution * clarity[k], samples[k].quality), reverse=True)
    unique = []
    merit = {}
    for name in order:
        hint = hints[name]
        other = next(
            (k for k in unique if samples[name].matches(samples[k]) and (_separation(hint, hints[k]) or 0) < 15),
            None,
        )
        if other is None:
            unique.append(name)
            merit[name] = samples[name].quality * clarity[name]
            if "azimuth_deg" in hint:
                # Favour straight ends and profiles, then fill the gaps with separated quarters.
                offset = abs(math.remainder(hint["azimuth_deg"], 90))
                merit[name] *= 1 + 0.5 * max(0, 1 - offset / 22.5)
        else:
            views[name]["near_copy_of"] = other

    # Distance to the nearest pick, updated only for the requested 1..16 picks.
    distance = dict.fromkeys(unique, 1.0)
    rows = []
    while distance and len(rows) < limit:
        pick = max(distance, key=lambda k: merit[k] * distance[k])
        rows.append((pick, Image.open(samples[pick].preview)))
        del distance[pick]
        for k in distance:
            angle = _separation(hints[k], hints[pick])
            if angle is None:
                gap = 0.3 + 0.7 * cv.norm(samples[k].layout, samples[pick].layout)
            else:
                gap = 0.1 + 0.9 * (angle / 90)
            distance[k] = min(distance[k], gap)
    return rows
