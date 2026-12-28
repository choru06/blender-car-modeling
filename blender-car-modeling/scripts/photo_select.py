"""Rank working thumbnails for inspection. Appearance has no camera or identity semantics."""

from io import BytesIO

import cv2 as cv
import numpy as np
from PIL import Image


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
    order = sorted(samples, key=lambda k: (samples[k].resolution, samples[k].quality), reverse=True)
    unique = []
    for name in order:
        other = next((k for k in unique if samples[name].matches(samples[k])), None)
        if other is None:
            unique.append(name)
        else:
            views[name]["near_copy_of"] = other

    # Distance to the nearest pick, updated only for the requested 1..16 picks.
    distance = dict.fromkeys(unique, 1.0)
    rows = []
    while distance and len(rows) < limit:
        pick = max(distance, key=lambda k: samples[k].quality * (0.3 + 0.7 * distance[k]))
        rows.append((pick, Image.open(samples[pick].preview)))
        del distance[pick]
        for k in distance:
            distance[k] = min(distance[k], cv.norm(samples[k].layout, samples[pick].layout))
    return rows
