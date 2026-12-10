"""Color palette & tonal architecture analysis:
1. MMCQ dominant palette extraction with full-image nearest-centroid reassignment (sum(ratio_pct) == 100.0)
2. Area-weighted harmony scoring & hue relationship detection
3. 9-Zone perceptual luminance distribution (Zone 0 - Zone VIII, 1-EV aligned to 18% Middle Gray)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .color_math import compute_rec709_luma, fast_quantiles, rgb_tuple_to_all_spaces

# ==================== 1. MMCQ Dominant Palette ====================


class _VBox:
    """Axis-aligned RGB quantization box for Modified Median Cut Quantization."""

    def __init__(self, pixels: np.ndarray) -> None:
        self.pixels = pixels  # (N, 3) uint8
        self.count = int(len(pixels))
        if self.count == 0:
            self.mins = np.zeros(3, dtype=np.int32)
            self.maxs = np.zeros(3, dtype=np.int32)
            self.volume = 0
        else:
            self.mins = pixels.min(axis=0).astype(np.int32)
            self.maxs = pixels.max(axis=0).astype(np.int32)
            ranges = np.maximum(self.maxs - self.mins + 1, 1)
            self.volume = int(ranges[0] * ranges[1] * ranges[2])

    @property
    def largest_axis(self) -> int:
        return int(np.argmax(self.maxs - self.mins))

    @property
    def max_span(self) -> int:
        return int((self.maxs - self.mins).max())

    def centroid(self) -> np.ndarray:
        if self.count == 0:
            return np.zeros(3, dtype=np.float64)
        return self.pixels.mean(axis=0)

    def split(self) -> tuple[_VBox, _VBox]:
        axis = self.largest_axis
        order = np.argsort(self.pixels[:, axis], kind="mergesort")
        sorted_px = self.pixels[order]
        mid = self.count // 2
        if mid <= 0:
            mid = 1
        elif mid >= self.count:
            mid = self.count - 1
        return _VBox(sorted_px[:mid]), _VBox(sorted_px[mid:])


def _hamilton_round_100(counts: np.ndarray) -> list[float]:
    """Round pixel counts into 2-decimal percentages guaranteed to sum to 100.00."""
    total = int(counts.sum())
    if total <= 0:
        return [0.0] * len(counts)
    exact_bp = (counts.astype(np.float64) / float(total)) * 10000.0  # basis points (0.01%)
    floors = np.floor(exact_bp).astype(np.int64)
    remainder = int(10000 - floors.sum())
    if remainder > 0:
        fracs = exact_bp - floors
        top_idx = np.argsort(-fracs, kind="stable")[:remainder]
        floors[top_idx] += 1
    elif remainder < 0:
        fracs = exact_bp - floors
        bot_idx = np.argsort(fracs, kind="stable")[:-remainder]
        floors[bot_idx] -= 1
    return [round(float(x) / 100.0, 2) for x in floors]


def extract_dominant_colors_mmcq(rgb: np.ndarray, count: int = 6) -> list[dict[str, Any]]:
    """Extract top `count` dominant colors using MMCQ + full-image nearest-centroid assignment."""
    px = np.clip(np.round(rgb.reshape(-1, 3) * 255.0), 0, 255).astype(np.uint8)
    total = int(len(px))
    if total == 0:
        return []

    # Stride sample only for box cutting on very large full-res images (> 500k px)
    if total > 500_000:
        step = max(1, total // 250_000)
        cut_px = px[::step]
    else:
        cut_px = px

    boxes: list[_VBox] = [_VBox(cut_px)]
    target_boxes = max(count * 2, 12)

    while len(boxes) < target_boxes:
        splittable = [b for b in boxes if b.count > 1 and b.max_span > 1]
        if not splittable:
            break
        splittable.sort(key=lambda b: b.count * max(b.volume, 1), reverse=True)
        chosen = splittable[0]
        boxes.remove(chosen)
        b1, b2 = chosen.split()
        if b1.count > 0:
            boxes.append(b1)
        if b2.count > 0:
            boxes.append(b2)

    boxes.sort(key=lambda b: b.count, reverse=True)
    seed_boxes = boxes[:count]
    centroids = np.stack([b.centroid() for b in seed_boxes], axis=0).astype(np.float32)  # (K, 3)
    k = len(centroids)

    # Reassign 100% of analyzed pixels to nearest centroid in chunks so sum(ratio_pct) == 100.0
    counts = np.zeros(k, dtype=np.int64)
    rgb_sums = np.zeros((k, 3), dtype=np.float64)
    chunk_size = 500_000
    for start in range(0, total, chunk_size):
        chunk = px[start : start + chunk_size].astype(np.float32)
        diff = chunk[:, None, :] - centroids[None, :, :]
        dist_sq = np.einsum("nki,nki->nk", diff, diff)
        labels = np.argmin(dist_sq, axis=1)
        counts += np.bincount(labels, minlength=k)
        for c_idx in range(3):
            rgb_sums[:, c_idx] += np.bincount(labels, weights=chunk[:, c_idx], minlength=k)

    non_empty = np.where(counts > 0)[0]
    counts = counts[non_empty]
    mean_rgbs = rgb_sums[non_empty] / counts[:, None]

    order = np.argsort(-counts, kind="stable")
    counts = counts[order]
    mean_rgbs = mean_rgbs[order]
    ratios = _hamilton_round_100(counts)

    swatches: list[dict[str, Any]] = []
    for rank, (cnt, mean_rgb, ratio_pct) in enumerate(zip(counts, mean_rgbs, ratios), start=1):
        r, g, b_val = [int(np.clip(round(float(x)), 0, 255)) for x in mean_rgb]
        entry = rgb_tuple_to_all_spaces(r, g, b_val)
        entry["rank"] = rank
        entry["pixel_count"] = int(cnt)
        entry["ratio_pct"] = ratio_pct
        swatches.append(entry)
    return swatches


# ==================== 2. 9-Zone Luminance & Tone Analysis ====================

# Logarithmic 1-EV sRGB boundaries centered on Zone V = 18% linear middle gray (~46.1% sRGB)
ZONE_EDGES_PCT = np.array([0.0, 4.0, 11.0, 19.0, 29.0, 40.0, 52.0, 68.0, 88.0, 100.001], dtype=np.float64)

ZONE_LABELS = [
    "Zone 0 (Pure Black / 0-4%)",
    "Zone I (Near Black / 4-11%)",
    "Zone II (Deep Shadow / 11-19%)",
    "Zone III (Shadow Detail / 19-29%)",
    "Zone IV (Dark Midtone / 29-40%)",
    "Zone V (Middle Gray 18% / 40-52%)",
    "Zone VI (Light Midtone / 52-68%)",
    "Zone VII (Bright Highlight / 68-88%)",
    "Zone VIII (Specular White / 88-100%)",
]


def analyze_zones_and_tone(
    rgb: np.ndarray,
    *,
    luma: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute 1-EV aligned 9-Zone luminance distribution and Tone Key / Tone Range."""
    if luma is None:
        luma = np.clip(compute_rec709_luma(rgb), 0.0, 1.0)
    flat_luma = luma.ravel()
    total = int(flat_luma.size)

    luma_pct = flat_luma * 100.0
    luma_255 = flat_luma * 255.0

    counts, _ = np.histogram(luma_pct, bins=ZONE_EDGES_PCT)
    dominant_zone_idx = int(np.argmax(counts)) if total > 0 else 0

    pct_list = _hamilton_round_100(counts)
    zones = []
    for idx, (label, pct) in enumerate(zip(ZONE_LABELS, pct_list)):
        zones.append(
            {
                "zone_index": idx,
                "zone": label,
                "pixel_pct": pct,
            }
        )

    mean_255 = float(np.mean(luma_255))
    p01, median_255, p99 = fast_quantiles(luma_255, [1.0, 50.0, 99.0], 0.0, 255.001)
    span_255 = float(p99 - p01)

    shadow_pct = float(pct_list[0] + pct_list[1] + pct_list[2] + pct_list[3])  # Zones 0-III (0-29%)
    highlight_pct = float(pct_list[6] + pct_list[7] + pct_list[8])  # Zones VI-VIII (52-100%)

    if span_255 >= 175.0:
        tone_range = "long"
    elif span_255 >= 95.0:
        tone_range = "medium"
    else:
        tone_range = "short"

    if mean_255 >= 158.0 and shadow_pct < 20.0:
        tone_key = "high"
    elif mean_255 <= 92.0 and highlight_pct < 20.0:
        tone_key = "low"
    elif shadow_pct >= 20.0 and highlight_pct >= 20.0 and span_255 >= 175.0:
        tone_key = "full"
    else:
        tone_key = "mid"

    return {
        "tone_key": tone_key,
        "tone_range": tone_range,
        "dominant_zone": dominant_zone_idx,
        "luma_mean_255": round(mean_255, 2),
        "luma_median_255": round(median_255, 2),
        "effective_span_p99_p01_255": round(span_255, 2),
        "shadow_pct_zones_0_iii": round(shadow_pct, 2),
        "highlight_pct_zones_vi_viii": round(highlight_pct, 2),
        "zones_9": zones,
    }


# ==================== 3. Area-Weighted Palette Harmony ====================


def _hue_dist(h1: float, h2: float) -> float:
    d = abs(h1 - h2) % 360.0
    return min(d, 360.0 - d)


def _hue_temperature(hue_deg: float, sat_pct: float) -> str:
    if sat_pct < 8.0:
        return "neutral"
    if hue_deg <= 65.0 or hue_deg >= 300.0:
        return "warm"
    if 150.0 <= hue_deg <= 275.0:
        return "cool"
    return "neutral"


def analyze_palette_harmony(dominant_colors: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute area-weighted color harmony metrics, warm/cool ratios, and contrast."""
    if not dominant_colors:
        return {
            "harmony_type": "unknown",
            "overall_score": 0.0,
            "weighting": "area_pct",
        }

    weights = np.array([max(0.0, float(c["ratio_pct"])) for c in dominant_colors], dtype=np.float64)
    w_sum = float(weights.sum())
    w = weights / w_sum if w_sum > 0.0 else np.full(len(dominant_colors), 1.0 / len(dominant_colors))

    sats = np.array([float(c["hsb"][1]) for c in dominant_colors], dtype=np.float64)
    vals = np.array([float(c["hsb"][2]) for c in dominant_colors], dtype=np.float64)

    sat_mean = float(np.sum(w * sats))
    sat_std = float(np.sqrt(np.sum(w * (sats - sat_mean) ** 2)))
    val_mean = float(np.sum(w * vals))
    val_std = float(np.sqrt(np.sum(w * (vals - val_mean) ** 2)))

    warm_pct = 0.0
    cool_pct = 0.0
    neutral_pct = 0.0
    for c in dominant_colors:
        temp = _hue_temperature(float(c["hsb"][0]), float(c["hsb"][1]))
        rp = float(c["ratio_pct"])
        if temp == "warm":
            warm_pct += rp
        elif temp == "cool":
            cool_pct += rp
        else:
            neutral_pct += rp

    chromatic = [c for c in dominant_colors if float(c["hsb"][1]) >= 8.0 and float(c["ratio_pct"]) > 0.0]

    hue_spread_deg = 0.0
    weighted_mean_pair_dist = 0.0
    if not chromatic or (warm_pct + cool_pct) < 10.0:
        harmony_type = "achromatic_or_monochromatic"
        hue_cohesion_score = 88.0
    else:
        cw = np.array([float(c["ratio_pct"]) for c in chromatic], dtype=np.float64)
        cw = cw / cw.sum()
        ch_hues = [float(c["hsb"][0]) for c in chromatic]

        # Weighted pairwise hue distances & weighted min distance to top-1 chromatic color
        pair_dists: list[float] = []
        pair_weights: list[float] = []
        max_dist = 0.0
        for i in range(len(ch_hues)):
            for j in range(i + 1, len(ch_hues)):
                d = _hue_dist(ch_hues[i], ch_hues[j])
                max_dist = max(max_dist, d)
                pair_dists.append(d)
                pair_weights.append(float(cw[i] * cw[j]))

        hue_spread_deg = round(max_dist, 1)
        if pair_weights and sum(pair_weights) > 0:
            pw_arr = np.array(pair_weights, dtype=np.float64)
            pd_arr = np.array(pair_dists, dtype=np.float64)
            weighted_mean_pair_dist = float(np.sum(pw_arr * pd_arr) / np.sum(pw_arr))

        if max_dist <= 22.0 or (cw[0] >= 0.85):
            harmony_type = "monochromatic"
            hue_cohesion_score = 92.0 - min(max_dist * 0.4, 10.0)
        elif max_dist <= 75.0 or weighted_mean_pair_dist <= 45.0:
            harmony_type = "analogous"
            hue_cohesion_score = 88.0 - abs(weighted_mean_pair_dist - 28.0) * 0.25
        else:
            # Check primary weighted angular relation between top two chromatic clusters (or weighted pairs)
            if pair_weights:
                dom_idx = int(np.argmax(pair_weights))
                dom_dist = pair_dists[dom_idx]
            else:
                dom_dist = max_dist

            if abs(dom_dist - 180.0) <= 32.0:
                harmony_type = "complementary"
                hue_cohesion_score = 90.0 - abs(dom_dist - 180.0) * 0.45
            elif abs(dom_dist - 150.0) <= 25.0:
                harmony_type = "split_complementary"
                hue_cohesion_score = 84.0 - abs(dom_dist - 150.0) * 0.4
            elif abs(dom_dist - 120.0) <= 25.0:
                harmony_type = "triadic"
                hue_cohesion_score = 82.0 - abs(dom_dist - 120.0) * 0.4
            else:
                harmony_type = "polychromatic"
                hue_cohesion_score = max(45.0, 78.0 - (len(chromatic) - 2) * 5.0)

    # Saturation uniformity & tonal separation components
    sat_uniformity = max(0.0, 100.0 - sat_std * 2.2)
    tonal_separation = min(100.0, val_std * 2.8)
    overall_score = 0.55 * hue_cohesion_score + 0.25 * sat_uniformity + 0.20 * tonal_separation

    return {
        "harmony_type": harmony_type,
        "overall_score": round(float(np.clip(overall_score, 0.0, 100.0)), 1),
        "hue_cohesion_score": round(float(np.clip(hue_cohesion_score, 0.0, 100.0)), 1),
        "hue_spread_deg": round(float(hue_spread_deg), 1),
        "weighted_mean_hue_pair_deg": round(float(weighted_mean_pair_dist), 1),
        "warm_ratio_pct": round(warm_pct, 2),
        "cool_ratio_pct": round(cool_pct, 2),
        "neutral_ratio_pct": round(neutral_pct, 2),
        "saturation_mean_pct": round(sat_mean, 2),
        "saturation_std_pct": round(sat_std, 2),
        "saturation_uniformity": round(sat_uniformity, 1),
        "brightness_std_pct": round(val_std, 2),
        "weighting": "area_pct",
    }
