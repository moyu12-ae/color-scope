"""DaVinci Resolve Color Warper 3D Color Sphere numerical model:
1. Chroma-Luma Orthogonal Cross-Section Grids (default 6x6, matching DaVinci's Chroma-Luma dual panels)
   with per-luma-band chromaticity trajectory (mean offset & spread).
2. Hue-Saturation Spiderweb (12 hue sectors x 6 saturation rings) & 3D sphere centroid.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .color_math import fast_quantiles, srgb_to_hsv, srgb_to_oklab


def _compute_plane_stats(
    coord: np.ndarray,
    luma: np.ndarray,
    grid_size: int,
) -> dict[str, Any]:
    """Compute 6x6 density grid (bottom-to-top luma, left-to-right chroma [-1, 1])
    and per-luma-layer trajectory.
    """
    # Clamp coordinates strictly inside bin range
    c_clipped = np.clip(coord, -1.0, 1.0 - 1e-9)
    l_clipped = np.clip(luma, 0.0, 1.0 - 1e-9)

    col_idx = np.floor((c_clipped + 1.0) * 0.5 * grid_size).astype(np.int32)
    row_idx = np.floor(l_clipped * grid_size).astype(np.int32)
    col_idx = np.clip(col_idx, 0, grid_size - 1)
    row_idx = np.clip(row_idx, 0, grid_size - 1)

    flat_bins = row_idx * grid_size + col_idx
    grid = np.bincount(flat_bins.ravel(), minlength=grid_size * grid_size).reshape(grid_size, grid_size)
    total = max(1, coord.size)
    density_pct = np.round(grid / total * 100.0, 3)

    # Per-luma-band trajectory (band 0 = darkest [0, 1/N], band N-1 = brightest)
    trajectory = []
    for r in range(grid_size):
        mask = row_idx == r
        cnt = int(np.sum(mask))
        l_low = round(r / grid_size, 3)
        l_high = round((r + 1) / grid_size, 3)
        if cnt == 0:
            trajectory.append(
                {
                    "luma_band": r,
                    "luma_range": [l_low, l_high],
                    "pixel_pct": 0.0,
                    "mean_offset": None,
                    "median_offset": None,
                    "p10_offset": None,
                    "p90_offset": None,
                }
            )
        else:
            vals = coord[mask]
            p10, p50, p90 = fast_quantiles(vals, [10.0, 50.0, 90.0], -1.0, 1.0001)
            trajectory.append(
                {
                    "luma_band": r,
                    "luma_range": [l_low, l_high],
                    "pixel_pct": round(cnt / total * 100.0, 2),
                    "mean_offset": round(float(np.mean(vals)), 4),
                    "median_offset": round(float(p50), 4),
                    "p10_offset": round(float(p10), 4),
                    "p90_offset": round(float(p90), 4),
                }
            )

    return {
        # row 0 = bottom (darkest), row N-1 = top (brightest); col 0 = -1 (neg axis), col N-1 = +1 (pos axis)
        "density_grid_pct": density_pct.tolist(),
        "luma_trajectory": trajectory,
    }


def analyze_color_warper(
    rgb: np.ndarray,
    grid_size: int = 6,
    pivot_deg: float = 0.0,
    space: str = "hsv",
    hue_sectors: int = 12,
    sat_rings: int = 6,
    *,
    hsv: np.ndarray | None = None,
) -> dict[str, Any]:
    """Analyze 3D Color Warper sphere distribution:
    - Orthogonal Chroma-Luma cross-section planes (grid_size x grid_size)
    - Hue-Saturation spiderweb (hue_sectors x sat_rings)
    - 3D sphere centroid (x, y, luma)
    """
    if space == "oklab":
        lab = srgb_to_oklab(rgb)
        L = np.clip(lab[..., 0].ravel(), 0.0, 1.0)
        # Normalize Oklab a, b by ~0.32 practical sRGB chroma bound for [-1, 1] grid mapping
        raw_a = lab[..., 1].ravel() / 0.32
        raw_b = lab[..., 2].ravel() / 0.32
        theta = np.deg2rad(pivot_deg)
        axis_a = np.clip(raw_a * np.cos(theta) + raw_b * np.sin(theta), -1.0, 1.0)
        axis_b = np.clip(-raw_a * np.sin(theta) + raw_b * np.cos(theta), -1.0, 1.0)
        luma = L
        hue = np.rad2deg(np.arctan2(raw_b, raw_a)) % 360.0
        sat = np.clip(np.hypot(raw_a, raw_b), 0.0, 1.0)
        axis_a_desc = f"oklab_a_rot_{pivot_deg}deg (green/cyan <-> red/magenta)"
        axis_b_desc = f"oklab_b_rot_{pivot_deg}deg (blue <-> yellow)"
    else:
        hsv_arr = hsv if hsv is not None else srgb_to_hsv(rgb)
        hue = hsv_arr[..., 0].ravel()
        sat = hsv_arr[..., 1].ravel()
        luma = hsv_arr[..., 2].ravel()
        rel_rad = np.deg2rad(hue - pivot_deg)
        axis_a = sat * np.cos(rel_rad)
        axis_b = sat * np.sin(rel_rad)
        axis_a_desc = f"hsv_cos_axis_pivot_{pivot_deg}deg (cyan_180 <-> red_0)"
        axis_b_desc = f"hsv_sin_axis_pivot_{pivot_deg}deg (violet_270 <-> chartreuse_90)"

    plane_a = _compute_plane_stats(axis_a, luma, grid_size=grid_size)
    plane_b = _compute_plane_stats(axis_b, luma, grid_size=grid_size)

    # Hue-Saturation spiderweb (sectors x rings) via fast vectorized bincount
    h_clipped = hue % 360.0
    s_clipped = np.clip(sat, 0.0, 1.0 - 1e-9)
    sec_idx = np.floor(h_clipped / (360.0 / hue_sectors)).astype(np.int32) % hue_sectors
    ring_idx = np.clip(np.floor(s_clipped * sat_rings).astype(np.int32), 0, sat_rings - 1)

    web_grid = np.bincount(
        (sec_idx * sat_rings + ring_idx).ravel(),
        minlength=hue_sectors * sat_rings,
    ).reshape(hue_sectors, sat_rings)
    total = max(1, hue.size)
    web_pct = np.round(web_grid / total * 100.0, 3)

    # 3D sphere centroid
    centroid_a = float(np.mean(axis_a))
    centroid_b = float(np.mean(axis_b))
    centroid_l = float(np.mean(luma))
    centroid_sat = float(np.hypot(centroid_a, centroid_b))
    centroid_hue = float(np.rad2deg(np.arctan2(centroid_b, centroid_a)) % 360.0)

    return {
        "color_space": space,
        "grid_size": grid_size,
        "pivot_angle_deg": pivot_deg,
        "sphere_centroid": {
            "axis_a": round(centroid_a, 4),
            "axis_b": round(centroid_b, 4),
            "luma": round(centroid_l, 4),
            "resultant_chroma": round(centroid_sat, 4),
            "resultant_hue_deg": round(centroid_hue, 2),
        },
        "chroma_luma_plane_a": {
            "axis_description": axis_a_desc,
            **plane_a,
        },
        "chroma_luma_plane_b": {
            "axis_description": axis_b_desc,
            **plane_b,
        },
        "hue_saturation_spiderweb": {
            "hue_sectors": hue_sectors,
            "sat_rings": sat_rings,
            "density_matrix_pct": web_pct.tolist(),
        },
    }


def compute_warper_scatter_bins(
    rgb: np.ndarray,
    bins: int = 72,
    pivot_deg: float = 0.0,
    space: str = "hsv",
    *,
    hsv: np.ndarray | None = None,
) -> dict[str, Any]:
    """High-resolution 2D density maps (bins x bins) for HTML Color Warper rendering."""
    if space == "oklab":
        lab = srgb_to_oklab(rgb)
        luma = np.clip(lab[..., 0].ravel(), 0.0, 1.0)
        raw_a = lab[..., 1].ravel() / 0.32
        raw_b = lab[..., 2].ravel() / 0.32
        theta = np.deg2rad(pivot_deg)
        axis_a = np.clip(raw_a * np.cos(theta) + raw_b * np.sin(theta), -1.0, 1.0)
        axis_b = np.clip(-raw_a * np.sin(theta) + raw_b * np.cos(theta), -1.0, 1.0)
    else:
        hsv_arr = hsv if hsv is not None else srgb_to_hsv(rgb)
        hue = hsv_arr[..., 0].ravel()
        sat = hsv_arr[..., 1].ravel()
        luma = hsv_arr[..., 2].ravel()
        rel_rad = np.deg2rad(hue - pivot_deg)
        axis_a = sat * np.cos(rel_rad)
        axis_b = sat * np.sin(rel_rad)

    def _hist2d(x_vals: np.ndarray, y_vals: np.ndarray) -> list[list[int]]:
        h, _, _ = np.histogram2d(
            y_vals,
            x_vals,
            bins=bins,
            range=[[0.0, 1.0], [-1.0, 1.0]],
        )
        return h.astype(np.int32).tolist()

    return {
        "bins": bins,
        "plane_a_hist": _hist2d(axis_a, luma),
        "plane_b_hist": _hist2d(axis_b, luma),
    }
