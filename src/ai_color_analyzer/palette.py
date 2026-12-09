"""Palette & Tone module (absorbing core concepts from Color_Card without Qt):
1. MMCQ (Modified Median Cut Quantization) dominant color extraction
2. 9-Zone luminance distribution (Zone 0 - Zone VIII) & Tone Key / Tone Range classification
3. Objective Color Harmony measurement
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .color_math import compute_rec709_luma, rgb_tuple_to_all_spaces, srgb_to_hsv


# ==================== 1. MMCQ Dominant Colors ====================


class _VBox:
    """Color cube box for Modified Median Cut Quantization."""

    def __init__(self, pixels: np.ndarray):
        self.pixels = pixels  # shape (N, 3), uint8
        self.rmin, self.gmin, self.bmin = pixels.min(axis=0).tolist()
        self.rmax, self.gmax, self.bmax = pixels.max(axis=0).tolist()

    @property
    def count(self) -> int:
        return int(len(self.pixels))

    @property
    def volume(self) -> int:
        return (self.rmax - self.rmin + 1) * (self.gmax - self.gmin + 1) * (self.bmax - self.bmin + 1)

    @property
    def priority(self) -> int:
        return self.count * self.volume

    def longest_axis(self) -> int:
        ranges = [self.rmax - self.rmin, self.gmax - self.gmin, self.bmax - self.bmin]
        return int(np.argmax(ranges))

    def can_split(self) -> bool:
        return self.count > 1 and (
            (self.rmax > self.rmin) or (self.gmax > self.gmin) or (self.bmax > self.bmin)
        )

    def split(self) -> tuple[_VBox, _VBox]:
        axis = self.longest_axis()
        sorted_idx = np.argsort(self.pixels[:, axis], kind="mergesort")
        sorted_px = self.pixels[sorted_idx]
        mid = len(sorted_px) // 2
        # Ensure we don't split identical values awkwardly if avoidable
        return _VBox(sorted_px[:mid]), _VBox(sorted_px[mid:])

    def average_rgb(self) -> tuple[int, int, int]:
        mean = np.round(self.pixels.mean(axis=0)).astype(int)
        return int(mean[0]), int(mean[1]), int(mean[2])


def extract_dominant_colors_mmcq(rgb: np.ndarray, count: int = 6) -> list[dict[str, Any]]:
    """Extract dominant colors via MMCQ on uint8 RGB array."""
    px = np.clip(np.round(rgb.reshape(-1, 3) * 255.0), 0, 255).astype(np.uint8)
    total = len(px)
    if total == 0:
        return []

    boxes: list[_VBox] = [_VBox(px)]
    # Target slightly more boxes then merge/take top-N by count so minor accents aren't lost
    target_boxes = max(count * 2, 12)
    while len(boxes) < target_boxes:
        splittable = [b for b in boxes if b.can_split()]
        if not splittable:
            break
        # Split highest priority box
        splittable.sort(key=lambda b: b.priority, reverse=True)
        chosen = splittable[0]
        boxes.remove(chosen)
        b1, b2 = chosen.split()
        boxes.extend([b1, b2])

    boxes.sort(key=lambda b: b.count, reverse=True)
    top_boxes = boxes[:count]

    results = []
    for rank, box in enumerate(top_boxes, start=1):
        r, g, b = box.average_rgb()
        info = rgb_tuple_to_all_spaces(r, g, b)
        results.append(
            {
                "rank": rank,
                "ratio_pct": round(box.count / total * 100.0, 2),
                **info,
            }
        )
    return results


# ==================== 2. 9-Zone Luminance & Tone Analysis ====================

ZONE_LABELS = [
    "Zone 0 (Pure Black / 0-11%)",
    "Zone I (Near Black / 11-22%)",
    "Zone II (Deep Shadow / 22-33%)",
    "Zone III (Shadow Detail / 33-44%)",
    "Zone IV (Dark Midtone / 44-56%)",
    "Zone V (Middle Gray / 56-67%)",
    "Zone VI (Light Skin / 67-78%)",
    "Zone VII (Bright Highlight / 78-89%)",
    "Zone VIII (Pure White / 89-100%)",
]


def analyze_zones_and_tone(rgb: np.ndarray) -> dict[str, Any]:
    """Compute 9-Zone luminance distribution and objective Tone Key / Tone Range."""
    luma_255 = np.clip(compute_rec709_luma(rgb) * 255.0, 0.0, 255.0).ravel()
    total = max(1, luma_255.size)

    edges = np.linspace(0.0, 256.0, 10)
    counts, _ = np.histogram(luma_255, bins=edges)
    zone_pcts = [round(float(c) / total * 100.0, 2) for c in counts]
    dominant_zone_idx = int(np.argmax(counts))

    mean_255 = float(np.mean(luma_255))
    median_255 = float(np.median(luma_255))
    std_255 = float(np.std(luma_255))
    p01, p99 = np.percentile(luma_255, [1, 99])

    shadows_pct = float(np.mean(luma_255 <= 85.0) * 100.0)
    midtones_pct = float(np.mean((luma_255 > 85.0) & (luma_255 <= 170.0)) * 100.0)
    highlights_pct = float(np.mean(luma_255 > 170.0) * 100.0)

    # Peak position from 256-bin histogram
    hist_256, _ = np.histogram(luma_255, bins=256, range=(0.0, 256.0))
    peak_pos = int(np.argmax(hist_256))

    # Objective Tone Key classification
    if highlights_pct >= 50.0 and mean_255 >= 150.0:
        tone_key = "high"
    elif shadows_pct >= 50.0 and mean_255 <= 105.0:
        tone_key = "low"
    elif shadows_pct >= 25.0 and highlights_pct >= 25.0:
        tone_key = "full"
    else:
        tone_key = "mid"

    # Objective Tone Range (contrast span using p99 - p01 to avoid single outlier pixels)
    effective_span = float(p99 - p01)
    if effective_span >= 180.0:
        tone_range = "long"
    elif effective_span >= 100.0:
        tone_range = "medium"
    else:
        tone_range = "short"

    zones = [
        {
            "zone": idx,
            "label": ZONE_LABELS[idx],
            "pixel_pct": zone_pcts[idx],
        }
        for idx in range(9)
    ]

    return {
        "tone_key": tone_key,
        "tone_range": tone_range,
        "luma_mean_255": round(mean_255, 2),
        "luma_median_255": round(median_255, 2),
        "luma_std_255": round(std_255, 2),
        "effective_span_p99_p01_255": round(effective_span, 2),
        "peak_level_255": peak_pos,
        "thirds_pct": {
            "shadows_0_85": round(shadows_pct, 2),
            "midtones_86_170": round(midtones_pct, 2),
            "highlights_171_255": round(highlights_pct, 2),
        },
        "dominant_zone": dominant_zone_idx,
        "zones_9": zones,
    }


# ==================== 3. Objective Color Harmony ====================


def _hue_dist(h1: float, h2: float) -> float:
    d = abs(h1 - h2) % 360.0
    return min(d, 360.0 - d)


def analyze_palette_harmony(dominant_colors: list[dict[str, Any]]) -> dict[str, Any]:
    """Quantify objective hue relationships, saturation consistency, and brightness spread."""
    if not dominant_colors:
        return {"harmony_type": "unknown", "overall_score": 0.0}

    # Filter chromatic colors (saturation >= 8%) for hue relationship classification
    chromatic = [c for c in dominant_colors if c["hsb"][1] >= 8.0]
    hues = [c["hsb"][0] for c in chromatic]
    sats = [c["hsb"][1] for c in dominant_colors]
    vals = [c["hsb"][2] for c in dominant_colors]

    if len(hues) <= 1:
        harmony_type = "achromatic_or_monochromatic"
        hue_score = 92.0
    else:
        dists = []
        for i in range(len(hues)):
            for j in range(i + 1, len(hues)):
                dists.append(_hue_dist(hues[i], hues[j]))
        max_dist = max(dists)

        if max_dist <= 25.0:
            harmony_type = "monochromatic"
            hue_score = 92.0
        elif max_dist <= 65.0:
            harmony_type = "analogous"
            hue_score = 88.0
        elif any(155.0 <= d <= 180.0 for d in dists) and len(hues) <= 3:
            harmony_type = "complementary"
            closest_180 = min(abs(d - 180.0) for d in dists)
            hue_score = max(65.0, 95.0 - closest_180)
        elif any(135.0 <= d <= 165.0 for d in dists) and any(d <= 55.0 for d in dists):
            harmony_type = "split_complementary"
            hue_score = 86.0
        elif any(105.0 <= d <= 135.0 for d in dists):
            harmony_type = "triadic"
            hue_score = 84.0
        else:
            harmony_type = "polychromatic"
            hue_score = max(55.0, 80.0 - max(0.0, (len(hues) - 4) * 5.0))

    sat_std = float(np.std(sats)) if len(sats) > 1 else 0.0
    sat_consistency = max(0.0, min(100.0, 100.0 - sat_std * 1.4))

    val_range = (max(vals) - min(vals)) if len(vals) > 1 else 0.0
    # Ideal value contrast spread around 40-80%
    val_balance = max(0.0, min(100.0, 100.0 - abs(val_range - 55.0) * 1.1))

    overall = 0.5 * hue_score + 0.25 * sat_consistency + 0.25 * val_balance

    return {
        "harmony_type": harmony_type,
        "chromatic_color_count": len(chromatic),
        "overall_score": round(overall, 1),
        "components": {
            "hue_relationship_score": round(hue_score, 1),
            "saturation_consistency_score": round(sat_consistency, 1),
            "brightness_contrast_score": round(val_balance, 1),
        },
        "metrics": {
            "saturation_std_pct": round(sat_std, 2),
            "brightness_range_pct": round(val_range, 2),
        },
    }
