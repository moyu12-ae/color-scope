"""Histogram engine for Luma and R/G/B channels."""

from __future__ import annotations

from typing import Any

import numpy as np

from .color_math import compute_rec709_luma, fast_quantiles


def _channel_stats(values_255: np.ndarray, bins: int) -> dict[str, Any]:
    flat = values_255.ravel()
    total = max(1, flat.size)
    counts, _ = np.histogram(flat, bins=bins, range=(0.0, 256.0))
    pct_bins = [round(float(c) / total * 100.0, 3) for c in counts]

    hist_256, _ = np.histogram(flat, bins=256, range=(0.0, 256.0))
    peak_bin_256 = int(np.argmax(hist_256))

    mean = float(np.mean(flat))
    std = float(np.std(flat))
    if std > 1e-6:
        m3_sum = 0.0
        chunk_size = 2_000_000
        for start in range(0, total, chunk_size):
            ch = flat[start : start + chunk_size]
            m3_sum += float(np.sum(((ch - mean) / std) ** 3))
        skewness = m3_sum / total
    else:
        skewness = 0.0

    return {
        "mean_255": round(mean, 2),
        "median_255": round(fast_quantiles(flat, [50.0], 0.0, 256.0)[0], 2),
        "std_255": round(std, 2),
        "skewness": round(skewness, 3),
        "peak_level_255": peak_bin_256,
        "shadow_clip_0_pct": round(float(np.mean(flat < 1.0) * 100.0), 3),
        "highlight_clip_255_pct": round(float(np.mean(flat > 254.0) * 100.0), 3),
        "bins_pct": pct_bins,
    }


def analyze_histogram(
    rgb: np.ndarray,
    bins: int = 16,
    *,
    luma: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute compact Luma and R/G/B histograms plus clipping & skewness."""
    luma_arr = luma if luma is not None else compute_rec709_luma(rgb)
    luma_255 = luma_arr * 255.0
    r_255 = rgb[..., 0] * 255.0
    g_255 = rgb[..., 1] * 255.0
    b_255 = rgb[..., 2] * 255.0

    return {
        "bin_count": bins,
        "luma": _channel_stats(luma_255, bins=bins),
        "red": _channel_stats(r_255, bins=bins),
        "green": _channel_stats(g_255, bins=bins),
        "blue": _channel_stats(b_255, bins=bins),
    }


def compute_histogram_256(
    rgb: np.ndarray,
    *,
    luma: np.ndarray | None = None,
) -> dict[str, list[int]]:
    """Compute 256-bin raw counts for high-resolution HTML chart rendering."""
    luma_arr = luma if luma is not None else compute_rec709_luma(rgb)
    luma_255 = np.clip(luma_arr * 255.0, 0.0, 255.0)
    r_255 = np.clip(rgb[..., 0] * 255.0, 0.0, 255.0)
    g_255 = np.clip(rgb[..., 1] * 255.0, 0.0, 255.0)
    b_255 = np.clip(rgb[..., 2] * 255.0, 0.0, 255.0)

    def _h256(arr: np.ndarray) -> list[int]:
        h, _ = np.histogram(arr.ravel(), bins=256, range=(0.0, 256.0))
        return h.astype(np.int32).tolist()

    return {
        "luma": _h256(luma_255),
        "red": _h256(r_255),
        "green": _h256(g_255),
        "blue": _h256(b_255),
    }
