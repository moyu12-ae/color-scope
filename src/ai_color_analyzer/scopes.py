"""DaVinci Resolve-style numerical scopes engine:
1. Luma Waveform (IRE / 0-100%, clipping, spatial left-to-right profile)
2. RGB Parade (Lift/Gamma/Gain channel separation & balance)
3. Vectorscope (6/12 hue sectors, saturation quantiles, skin-tone line analysis)
4. CIE 1931 xy / CIE 1976 u'v' Chromaticity & CCT/Duv
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .color_math import (
    compute_rec709_luma,
    fast_quantiles,
    srgb_to_hsv,
    srgb_to_xyz,
    xy_to_cct_and_duv,
    xyz_to_xy_uv,
)

# 12 standard hue sectors (30 deg each, centered at 0, 30, 60, ..., 330)
HUE_SECTOR_NAMES = [
    "red_0",
    "orange_30",
    "yellow_60",
    "chartreuse_90",
    "green_120",
    "spring_150",
    "cyan_180",
    "azure_210",
    "blue_240",
    "violet_270",
    "magenta_300",
    "rose_330",
]

# Rec.709 Vectorscope Skin Tone Line (I-line) is ~123° in Cb/Cr vectorscope,
# which corresponds to ~20-35° in standard HSV hue (warm orange-red skin tones).
SKIN_TONE_HSV_CENTER = 27.5
SKIN_TONE_HSV_HALF_WIDTH = 15.0


def analyze_luma_waveform(
    rgb: np.ndarray,
    spatial_columns: int = 8,
    *,
    luma: np.ndarray | None = None,
) -> dict[str, Any]:
    """Analyze Luma Waveform in IRE-equivalent [0, 100] scale."""
    luma_arr = luma if luma is not None else compute_rec709_luma(rgb)
    luma_ire = luma_arr * 100.0  # [0, 100] IRE
    flat = luma_ire.ravel()

    p0_1, p01, p05, p25, p50, p75, p95, p99, p99_9 = fast_quantiles(
        flat, [0.1, 1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0, 99.9], 0.0, 100.001
    )
    min_ire = float(np.min(flat))
    max_ire = float(np.max(flat))

    # IRE bands
    bands = {
        "crush_0_5": round(float(np.mean(flat < 5.0) * 100.0), 3),
        "shadows_0_25": round(float(np.mean(flat < 25.0) * 100.0), 3),
        "midtones_25_75": round(float(np.mean((flat >= 25.0) & (flat <= 75.0)) * 100.0), 3),
        "highlights_75_100": round(float(np.mean(flat > 75.0) * 100.0), 3),
        "peak_95_100": round(float(np.mean(flat > 95.0) * 100.0), 3),
    }

    # Horizontal spatial waveform profile (left -> right columns)
    w = luma_ire.shape[1]
    col_edges = np.linspace(0, w, spatial_columns + 1, dtype=int)
    spatial_profile = []
    for i in range(spatial_columns):
        col_slice = luma_ire[:, col_edges[i] : col_edges[i + 1]]
        p10_c, p90_c = fast_quantiles(col_slice, [10.0, 90.0], 0.0, 100.001)
        spatial_profile.append(
            {
                "col_index": i,
                "mean_ire": round(float(np.mean(col_slice)), 2),
                "p10_ire": round(p10_c, 2),
                "p90_ire": round(p90_c, 2),
            }
        )

    return {
        "mean_ire": round(float(np.mean(flat)), 2),
        "std_ire": round(float(np.std(flat)), 2),
        "min_ire": round(min_ire, 2),
        "max_ire": round(max_ire, 2),
        "percentiles_ire": {
            "p0_1": round(float(p0_1), 2),
            "p01": round(float(p01), 2),
            "p05": round(float(p05), 2),
            "p25": round(float(p25), 2),
            "p50_median": round(float(p50), 2),
            "p75": round(float(p75), 2),
            "p95": round(float(p95), 2),
            "p99": round(float(p99), 2),
            "p99_9": round(float(p99_9), 2),
        },
        "dynamic_range_p99_p01": round(float(p99 - p01), 2),
        "black_clip_pct_le_1": round(float(np.mean(flat <= 1.0) * 100.0), 3),
        "white_clip_pct_ge_99": round(float(np.mean(flat >= 99.0) * 100.0), 3),
        "ire_bands_pct": bands,
        "spatial_horizontal_profile": spatial_profile,
    }


def analyze_rgb_parade(
    rgb: np.ndarray,
    *,
    luma: np.ndarray | None = None,
) -> dict[str, Any]:
    """Analyze RGB Parade across global and Lift(0-25%)/Gamma(25-75%)/Gain(75-100%) luma ranges."""
    luma_arr = luma if luma is not None else compute_rec709_luma(rgb)
    r = rgb[..., 0].ravel() * 100.0
    g = rgb[..., 1].ravel() * 100.0
    b = rgb[..., 2].ravel() * 100.0
    l_flat = (luma_arr * 100.0).ravel()

    def _stats(mask: np.ndarray) -> dict[str, Any]:
        count = int(np.sum(mask))
        if count == 0:
            return {"pixel_pct": 0.0, "r_mean": None, "g_mean": None, "b_mean": None, "rg_diff": None, "bg_diff": None}
        rm = float(np.mean(r[mask]))
        gm = float(np.mean(g[mask]))
        bm = float(np.mean(b[mask]))
        r_med = fast_quantiles(r[mask], [50.0], 0.0, 100.001)[0]
        g_med = fast_quantiles(g[mask], [50.0], 0.0, 100.001)[0]
        b_med = fast_quantiles(b[mask], [50.0], 0.0, 100.001)[0]
        return {
            "pixel_pct": round(count / len(l_flat) * 100.0, 2),
            "r_mean": round(rm, 2),
            "g_mean": round(gm, 2),
            "b_mean": round(bm, 2),
            "r_median": round(r_med, 2),
            "g_median": round(g_med, 2),
            "b_median": round(b_med, 2),
            # Positive rg_diff => warmer/redder vs green; positive bg_diff => cooler/bluer vs green
            "rg_diff": round(rm - gm, 2),
            "bg_diff": round(bm - gm, 2),
            "rb_diff": round(rm - bm, 2),
        }

    global_all = np.ones_like(l_flat, dtype=bool)
    lift_mask = l_flat < 25.0
    gamma_mask = (l_flat >= 25.0) & (l_flat <= 75.0)
    gain_mask = l_flat > 75.0

    def _channel_bounds(ch: np.ndarray) -> dict[str, float]:
        p01, p05, p95, p99, p99_9 = fast_quantiles(ch, [1.0, 5.0, 95.0, 99.0, 99.9], 0.0, 100.001)
        return {
            "min": round(float(np.min(ch)), 2),
            "p01": round(float(p01), 2),
            "p05": round(float(p05), 2),
            "p95": round(float(p95), 2),
            "p99": round(float(p99), 2),
            "p99_9": round(float(p99_9), 2),
            "max": round(float(np.max(ch)), 2),
        }

    return {
        "global": _stats(global_all),
        "lift_shadows_0_25": _stats(lift_mask),
        "gamma_midtones_25_75": _stats(gamma_mask),
        "gain_highlights_75_100": _stats(gain_mask),
        "channel_bounds": {
            "r": _channel_bounds(r),
            "g": _channel_bounds(g),
            "b": _channel_bounds(b),
        },
        "channel_clipping_pct": {
            "r_low_le_1": round(float(np.mean(r <= 1.0) * 100.0), 3),
            "g_low_le_1": round(float(np.mean(g <= 1.0) * 100.0), 3),
            "b_low_le_1": round(float(np.mean(b <= 1.0) * 100.0), 3),
            "r_high_ge_99": round(float(np.mean(r >= 99.0) * 100.0), 3),
            "g_high_ge_99": round(float(np.mean(g >= 99.0) * 100.0), 3),
            "b_high_ge_99": round(float(np.mean(b >= 99.0) * 100.0), 3),
        },
    }


def analyze_vectorscope(
    rgb: np.ndarray,
    *,
    hsv: np.ndarray | None = None,
) -> dict[str, Any]:
    """Analyze Vectorscope: hue sectors, saturation quantiles, neutral ratio, and skin-tone line."""
    hsv_arr = hsv if hsv is not None else srgb_to_hsv(rgb)
    h = hsv_arr[..., 0].ravel()
    s = hsv_arr[..., 1].ravel() * 100.0  # [0, 100]
    v = hsv_arr[..., 2].ravel() * 100.0

    # Chromatic pixels (exclude near-black and near-achromatic noise)
    chroma_mask = (s > 5.0) & (v > 3.0)
    total_px = len(h)
    neutral_pct = round(float(np.mean(s <= 5.0) * 100.0), 2)

    # 12 hue sectors (each centered at i*30°, spanning [i*30-15, i*30+15)) via single-pass bincount
    h_ch = h[chroma_mask]
    s_ch = s[chroma_mask]
    v_ch = v[chroma_mask]
    sec_ch = np.floor(((h_ch + 15.0) % 360.0) / 30.0).astype(np.int32) % 12
    sec_counts = np.bincount(sec_ch, minlength=12)
    sec_s_sums = np.bincount(sec_ch, weights=s_ch, minlength=12)

    sectors = []
    for idx, name in enumerate(HUE_SECTOR_NAMES):
        center = idx * 30.0
        cnt = int(sec_counts[idx])
        if cnt > 0:
            mean_s = float(sec_s_sums[idx] / cnt)
            p90_s = fast_quantiles(s_ch[sec_ch == idx], [90.0], 0.0, 100.001)[0]
        else:
            mean_s = 0.0
            p90_s = 0.0
        sectors.append(
            {
                "sector": name,
                "center_deg": int(center),
                "pixel_pct": round(cnt / total_px * 100.0, 2),
                "mean_saturation": round(mean_s, 2),
                "p90_saturation": round(p90_s, 2),
            }
        )

    # Skin-tone line (I-line ~27.5° HSV +- 15°, moderate saturation 10-75%, value > 15%)
    skin_ang_dist = ((h - SKIN_TONE_HSV_CENTER + 180.0) % 360.0) - 180.0
    skin_mask = (np.abs(skin_ang_dist) <= SKIN_TONE_HSV_HALF_WIDTH) & (s >= 10.0) & (s <= 75.0) & (v >= 15.0)
    skin_cnt = int(np.sum(skin_mask))

    # Circular mean hue weighted by saturation * value on chromatic pixels
    if len(h_ch) > 0:
        rad = np.deg2rad(h_ch)
        w = s_ch * (v_ch / 100.0)
        w_sum = float(np.sum(w))
        if w_sum > 1e-8:
            mean_hue = float(np.rad2deg(np.arctan2(np.sum(w * np.sin(rad)), np.sum(w * np.cos(rad)))) % 360.0)
        else:
            mean_hue = 0.0
    else:
        mean_hue = 0.0

    p25, p50, p75, p95, p99 = fast_quantiles(s, [25.0, 50.0, 75.0, 95.0, 99.0], 0.0, 100.001)

    # Hue clutter / convergence metrics across the 12 chromatic sectors
    sec_pcts = np.array([sec["pixel_pct"] for sec in sectors], dtype=np.float64)
    sec_sum = float(np.sum(sec_pcts))
    if sec_sum > 1e-6:
        probs = sec_pcts / sec_sum
        nz = probs[probs > 0]
        entropy_norm = float(-np.sum(nz * np.log2(nz)) / np.log2(len(sectors)))
        sorted_probs = np.sort(probs)[::-1]
        top2_cov = float(np.sum(sorted_probs[:2]) * 100.0)
        top3_cov = float(np.sum(sorted_probs[:3]) * 100.0)
    else:
        entropy_norm = 0.0
        top2_cov = 0.0
        top3_cov = 0.0

    return {
        "saturation_stats": {
            "mean": round(float(np.mean(s)), 2),
            "p25": round(float(p25), 2),
            "p50_median": round(float(p50), 2),
            "p75": round(float(p75), 2),
            "p95": round(float(p95), 2),
            "p99": round(float(p99), 2),
        },
        "neutral_achromatic_pct_s_le_5": neutral_pct,
        "weighted_mean_hue_deg": round(mean_hue, 2),
        "hue_clutter_metrics": {
            "hue_entropy_norm": round(entropy_norm, 3),
            "top2_sectors_coverage_pct": round(top2_cov, 2),
            "top3_sectors_coverage_pct": round(top3_cov, 2),
        },
        "skin_tone_line": {
            "reference_hue_deg": SKIN_TONE_HSV_CENTER,
            "pixel_pct": round(skin_cnt / total_px * 100.0, 2),
            "mean_hue_offset_deg": round(float(np.mean(skin_ang_dist[skin_mask])), 2) if skin_cnt > 0 else None,
            "mean_saturation": round(float(np.mean(s[skin_mask])), 2) if skin_cnt > 0 else None,
        },
        "hue_sectors_12": sectors,
    }


def analyze_cie_chromaticity(rgb: np.ndarray) -> dict[str, Any]:
    """Analyze CIE 1931 (x, y) & CIE 1976 (u', v') chromaticity, CCT, and Duv (chunked for low RAM)."""
    flat = rgb.reshape(-1, 3)
    total = len(flat)
    chunk_size = 1_000_000
    sum_xY = 0.0
    sum_yY = 0.0
    sum_uY = 0.0
    sum_vY = 0.0
    sum_Y = 0.0
    for start in range(0, total, chunk_size):
        xyz = srgb_to_xyz(flat[start : start + chunk_size])
        x, y, u_p, v_p = xyz_to_xy_uv(xyz)
        Y = xyz[..., 1]
        sum_Y += float(np.sum(Y))
        sum_xY += float(np.sum(x * Y))
        sum_yY += float(np.sum(y * Y))
        sum_uY += float(np.sum(u_p * Y))
        sum_vY += float(np.sum(v_p * Y))

    if sum_Y > 1e-8:
        mean_x = sum_xY / sum_Y
        mean_y = sum_yY / sum_Y
        mean_u = sum_uY / sum_Y
        mean_v = sum_vY / sum_Y
    else:
        mean_x, mean_y, mean_u, mean_v = 0.31271, 0.32902, 0.19784, 0.46832

    cct, duv = xy_to_cct_and_duv(mean_x, mean_y)

    # D65 white point: x=0.31271, y=0.32902
    return {
        "cie1931_xy_weighted_mean": [round(mean_x, 5), round(mean_y, 5)],
        "cie1976_uv_weighted_mean": [round(mean_u, 5), round(mean_v, 5)],
        "d65_reference_xy": [0.31271, 0.32902],
        "d65_delta_xy": [round(mean_x - 0.31271, 5), round(mean_y - 0.32902, 5)],
        "estimated_cct_kelvin": cct,
        "duv_tint": duv,
    }
