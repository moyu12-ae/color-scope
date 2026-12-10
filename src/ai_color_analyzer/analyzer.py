"""Unified analysis entry point for single-image diagnostics and dual-image objective comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .color_math import compute_rec709_luma, srgb_to_hsv, srgb_to_xyz, xyz_to_xy_uv
from .histogram import analyze_histogram, compute_histogram_256
from .media_io import load_image, make_preview_thumbnail_data_url
from .palette import (
    analyze_palette_harmony,
    analyze_zones_and_tone,
    extract_dominant_colors_mmcq,
)
from .scopes import (
    analyze_cie_chromaticity,
    analyze_luma_waveform,
    analyze_rgb_parade,
    analyze_vectorscope,
)
from .warper import analyze_color_warper, compute_warper_scatter_bins

ALL_SECTIONS = ("scopes", "warper", "histogram", "palette")


def load_image_rgb(
    image_path: str | Path,
    max_dim: int = 0,
    *,
    raw_highlight_mode: str = "blend",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load raster, ICC-tagged 16-bit TIFF, or camera RAW image as normalized sRGB float32 (H, W, 3).
    RAW files preserve wide-gamut AP0 & headroom diagnostics in `meta` before display-referred mapping.
    """
    return load_image(
        image_path,
        max_dim=max_dim,
        working_space="srgb_display",
        dtype=np.float32,
        raw_highlight_mode=raw_highlight_mode,
    )


def _build_visual_payload(
    rgb: np.ndarray,
    warper_pivot_deg: float,
    warper_space: str,
    *,
    luma: np.ndarray | None = None,
    hsv: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build compact 2D density matrices + thumbnail for the interactive HTML viewer."""
    h_img, w_img, _ = rgb.shape

    # 1. Embedded preview thumbnail (base64 JPEG — downsampled strictly for visual inspection)
    thumb_b64 = make_preview_thumbnail_data_url(rgb, max_edge=560, quality=85)

    # 2. Luma Waveform 2D matrix (64 rows [0..1] x 128 cols [left..right])
    luma_arr = np.clip(luma if luma is not None else compute_rec709_luma(rgb), 0.0, 1.0)
    xs = np.broadcast_to(np.linspace(0.0, 1.0 - 1e-6, w_img, dtype=np.float32), (h_img, w_img)).ravel()
    wf_hist, _, _ = np.histogram2d(
        luma_arr.ravel(), xs, bins=[64, 128], range=[[0.0, 1.0], [0.0, 1.0]]
    )

    # 3. RGB Parade 2D matrices (64 rows x 48 cols per channel)
    parade = {}
    for idx, ch_name in enumerate(("r", "g", "b")):
        ch_vals = np.clip(rgb[..., idx], 0.0, 1.0).ravel()
        ph, _, _ = np.histogram2d(
            ch_vals, xs, bins=[64, 48], range=[[0.0, 1.0], [0.0, 1.0]]
        )
        parade[ch_name] = ph.astype(np.int32).tolist()

    # 4. Vectorscope 2D polar density (96 x 96 in [-1, 1] x [-1, 1], with Red~103° or HSV Cartesian)
    # Standard DaVinci Vectorscope places Red at ~103° (11 o'clock), Cyan at ~283°, Yellow at ~167°, Blue at ~347°.
    # Using standard Rec.709 Cb/Cr projection scaled to [-1, 1] matches broadcast vectorscopes accurately!
    r_c, g_c, b_c = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cb = (-0.1146 * r_c - 0.3854 * g_c + 0.5 * b_c) * 2.0  # [-1, 1]
    cr = (0.5 * r_c - 0.4542 * g_c - 0.0458 * b_c) * 2.0  # [-1, 1]
    vec_hist, _, _ = np.histogram2d(
        cr.ravel(), cb.ravel(), bins=[96, 96], range=[[-1.0, 1.0], [-1.0, 1.0]]
    )

    # 5. CIE 1931 xy 2D scatter density (80 x 80 in x:[0,0.8], y:[0,0.9]) — chunked for low RAM
    cie_hist = np.zeros((80, 80), dtype=np.int64)
    flat_rgb = rgb.reshape(-1, 3)
    for start in range(0, len(flat_rgb), 1_000_000):
        xyz = srgb_to_xyz(flat_rgb[start : start + 1_000_000])
        cx, cy, _, _ = xyz_to_xy_uv(xyz)
        valid_cie = xyz[..., 1] > 0.005
        if np.any(valid_cie):
            h_chunk, _, _ = np.histogram2d(
                cy[valid_cie],
                cx[valid_cie],
                bins=[80, 80],
                range=[[0.0, 0.9], [0.0, 0.8]],
            )
            cie_hist += h_chunk.astype(np.int64)

    # 6. Color Warper 72x72 dual plane density maps
    warper_maps = compute_warper_scatter_bins(
        rgb, bins=72, pivot_deg=warper_pivot_deg, space=warper_space, hsv=hsv
    )

    # 7. High-res 256-bin histogram
    hist_256 = compute_histogram_256(rgb, luma=luma_arr)

    return {
        "thumbnail_data_url": thumb_b64,
        "waveform_2d": wf_hist.astype(np.int32).tolist(),
        "parade_2d": parade,
        "vectorscope_cbcr_2d": vec_hist.astype(np.int32).tolist(),
        "cie1931_xy_2d": cie_hist.astype(np.int32).tolist(),
        "warper_2d": warper_maps,
        "histogram_256": hist_256,
    }


def _compact_report(result: dict[str, Any]) -> dict[str, Any]:
    """Strip large 2D/bin arrays and secondary fields while preserving identical JSON Schema keys."""
    if "scopes" in result:
        sc = result["scopes"]
        sc["luma_waveform"].pop("spatial_horizontal_profile", None)
        if "rgb_parade" in sc:
            for zkey in ("global", "lift_shadows_0_25", "gamma_midtones_25_75", "gain_highlights_75_100"):
                z = sc["rgb_parade"].get(zkey, {})
                for k in ("r_median", "g_median", "b_median", "rb_diff"):
                    z.pop(k, None)
        if "vectorscope" in sc and "hue_sectors_12" in sc["vectorscope"]:
            sc["vectorscope"]["hue_sectors_12"] = [
                s for s in sc["vectorscope"]["hue_sectors_12"] if s["pixel_pct"] >= 1.0
            ]
    if "color_warper" in result:
        wp = result["color_warper"]
        for pkey in ("chroma_luma_plane_a", "chroma_luma_plane_b"):
            wp[pkey].pop("density_grid_pct", None)
        wp["hue_saturation_spiderweb"].pop("density_matrix_pct", None)
    if "histogram" in result:
        for ch in ("luma", "red", "green", "blue"):
            if ch in result["histogram"]:
                result["histogram"][ch].pop("bins_pct", None)
    if "palette_and_tone" in result:
        pt = result["palette_and_tone"]
        for c in pt["dominant_colors"]:
            for k in ("rgb", "hsl", "oklab", "pixel_count"):
                c.pop(k, None)
    return result


def _summarize_report(report: dict[str, Any]) -> dict[str, Any]:
    """Extract a tiny high-signal summary for delta comparison mode."""
    summary: dict[str, Any] = {
        "file_name": report["image_meta"]["file_name"],
        "resolution": report["image_meta"]["original_resolution"],
    }
    if "scopes" in report:
        sc = report["scopes"]
        summary["mean_ire"] = sc["luma_waveform"]["mean_ire"]
        summary["median_ire"] = sc["luma_waveform"]["percentiles_ire"]["p50_median"]
        summary["p99_9_ire"] = sc["luma_waveform"]["percentiles_ire"]["p99_9"]
        summary["max_ire"] = sc["luma_waveform"]["max_ire"]
        summary["dynamic_range_ire"] = sc["luma_waveform"]["dynamic_range_p99_p01"]
        summary["cct_kelvin"] = sc["cie_chromaticity"]["estimated_cct_kelvin"]
        summary["duv_tint"] = sc["cie_chromaticity"]["duv_tint"]
        summary["mean_saturation_pct"] = sc["vectorscope"]["saturation_stats"]["mean"]
        summary["hue_entropy_norm"] = sc["vectorscope"]["hue_clutter_metrics"]["hue_entropy_norm"]
    if "palette_and_tone" in report:
        tz = report["palette_and_tone"]["tone_and_zones"]
        summary["tone"] = f"{tz['tone_key']} / {tz['tone_range']}"
    return summary


def analyze_image(
    image_path: str | Path,
    *,
    max_dim: int = 0,
    sections: list[str] | tuple[str, ...] | None = None,
    warper_grid: int = 6,
    warper_pivot_deg: float = 0.0,
    warper_space: str = "hsv",
    palette_count: int = 6,
    histogram_bins: int = 16,
    detail: str = "standard",
    include_visual_payload: bool = False,
    raw_highlight_mode: str = "blend",
) -> dict[str, Any]:
    """Run objective DaVinci-style color analysis on a single image."""
    selected = set(sections) if sections else set(ALL_SECTIONS)
    rgb, meta = load_image_rgb(image_path, max_dim=max_dim, raw_highlight_mode=raw_highlight_mode)

    need_luma = bool(selected & {"scopes", "histogram", "palette"}) or include_visual_payload
    need_hsv = ("scopes" in selected) or (("warper" in selected or include_visual_payload) and warper_space == "hsv")
    luma_shared = np.clip(compute_rec709_luma(rgb), 0.0, 1.0) if need_luma else None
    hsv_shared = srgb_to_hsv(rgb) if need_hsv else None

    result: dict[str, Any] = {
        "schema_version": "1.0",
        "mode": "objective_measurement_only",
        "detail": detail,
        "image_meta": meta,
    }

    if "scopes" in selected:
        result["scopes"] = {
            "luma_waveform": analyze_luma_waveform(rgb, luma=luma_shared),
            "rgb_parade": analyze_rgb_parade(rgb, luma=luma_shared),
            "vectorscope": analyze_vectorscope(rgb, hsv=hsv_shared),
            "cie_chromaticity": analyze_cie_chromaticity(rgb),
        }

    if "warper" in selected:
        result["color_warper"] = analyze_color_warper(
            rgb,
            grid_size=warper_grid,
            pivot_deg=warper_pivot_deg,
            space=warper_space,
            hsv=hsv_shared if warper_space == "hsv" else None,
        )

    if "histogram" in selected:
        result["histogram"] = analyze_histogram(rgb, bins=histogram_bins, luma=luma_shared)

    if "palette" in selected:
        dominant = extract_dominant_colors_mmcq(rgb, count=palette_count)
        zones_tone = analyze_zones_and_tone(rgb, luma=luma_shared)
        harmony = analyze_palette_harmony(dominant)
        result["palette_and_tone"] = {
            "dominant_colors": dominant,
            "harmony": harmony,
            "tone_and_zones": zones_tone,
        }

    if detail == "compact" and not include_visual_payload:
        result = _compact_report(result)

    if include_visual_payload:
        result["visual_payload"] = _build_visual_payload(
            rgb,
            warper_pivot_deg=warper_pivot_deg,
            warper_space=warper_space,
            luma=luma_shared,
            hsv=hsv_shared if warper_space == "hsv" else None,
        )

    return result


def _delta(val_target: float | None, val_ref: float | None, digits: int = 3) -> float | None:
    if val_target is None or val_ref is None:
        return None
    return round(float(val_target) - float(val_ref), digits)


def _compute_objective_delta(ref: dict[str, Any], target: dict[str, Any]) -> dict[str, Any]:
    """Compute objective target - reference numerical deltas across all shared sections."""
    delta: dict[str, Any] = {"convention": "target_minus_reference"}

    if "scopes" in ref and "scopes" in target:
        rw, tw = ref["scopes"]["luma_waveform"], target["scopes"]["luma_waveform"]
        rp, tp = ref["scopes"]["rgb_parade"], target["scopes"]["rgb_parade"]
        rv, tv = ref["scopes"]["vectorscope"], target["scopes"]["vectorscope"]
        rc, tc = ref["scopes"]["cie_chromaticity"], target["scopes"]["cie_chromaticity"]

        parade_delta = {}
        for zone_key in ("global", "lift_shadows_0_25", "gamma_midtones_25_75", "gain_highlights_75_100"):
            rz, tz = rp[zone_key], tp[zone_key]
            parade_delta[zone_key] = {
                "r_mean_diff": _delta(tz.get("r_mean"), rz.get("r_mean"), 2),
                "g_mean_diff": _delta(tz.get("g_mean"), rz.get("g_mean"), 2),
                "b_mean_diff": _delta(tz.get("b_mean"), rz.get("b_mean"), 2),
                "rg_diff_delta": _delta(tz.get("rg_diff"), rz.get("rg_diff"), 2),
                "bg_diff_delta": _delta(tz.get("bg_diff"), rz.get("bg_diff"), 2),
            }
        if "channel_bounds" in rp and "channel_bounds" in tp:
            parade_delta["channel_bounds_diff"] = {
                ch: {
                    f"{stat}_diff": _delta(tp["channel_bounds"][ch].get(stat), rp["channel_bounds"][ch].get(stat), 2)
                    for stat in ("min", "p01", "p95", "p99", "p99_9", "max")
                }
                for ch in ("r", "g", "b")
            }
        if "channel_clipping_pct" in rp and "channel_clipping_pct" in tp:
            parade_delta["clipping_diff"] = {
                k: _delta(tp["channel_clipping_pct"].get(k), rp["channel_clipping_pct"].get(k), 3)
                for k in ("r_low_le_1", "g_low_le_1", "b_low_le_1", "r_high_ge_99", "g_high_ge_99", "b_high_ge_99")
            }

        sector_deltas = []
        for rs, ts in zip(rv["hue_sectors_12"], tv["hue_sectors_12"]):
            sector_deltas.append(
                {
                    "sector": rs["sector"],
                    "pixel_pct_diff": _delta(ts["pixel_pct"], rs["pixel_pct"], 2),
                    "mean_sat_diff": _delta(ts["mean_saturation"], rs["mean_saturation"], 2),
                }
            )

        delta["scopes_delta"] = {
            "luma_waveform": {
                "mean_ire_diff": _delta(tw["mean_ire"], rw["mean_ire"], 2),
                "median_ire_diff": _delta(
                    tw["percentiles_ire"]["p50_median"], rw["percentiles_ire"]["p50_median"], 2
                ),
                "p99_9_ire_diff": _delta(
                    tw["percentiles_ire"]["p99_9"], rw["percentiles_ire"]["p99_9"], 2
                ),
                "max_ire_diff": _delta(tw["max_ire"], rw["max_ire"], 2),
                "min_ire_diff": _delta(tw["min_ire"], rw["min_ire"], 2),
                "dynamic_range_diff": _delta(
                    tw["dynamic_range_p99_p01"], rw["dynamic_range_p99_p01"], 2
                ),
                "std_ire_diff": _delta(tw["std_ire"], rw["std_ire"], 2),
            },
            "rgb_parade": parade_delta,
            "vectorscope": {
                "mean_saturation_diff": _delta(
                    tv["saturation_stats"]["mean"], rv["saturation_stats"]["mean"], 2
                ),
                "median_saturation_diff": _delta(
                    tv["saturation_stats"]["p50_median"], rv["saturation_stats"]["p50_median"], 2
                ),
                "neutral_pct_diff": _delta(
                    tv["neutral_achromatic_pct_s_le_5"], rv["neutral_achromatic_pct_s_le_5"], 2
                ),
                "hue_entropy_diff": _delta(
                    tv["hue_clutter_metrics"]["hue_entropy_norm"],
                    rv["hue_clutter_metrics"]["hue_entropy_norm"],
                    3,
                ),
                "skin_tone_hue_offset_diff": _delta(
                    tv["skin_tone_line"]["mean_hue_offset_deg"],
                    rv["skin_tone_line"]["mean_hue_offset_deg"],
                    2,
                ),
                "hue_sectors_12_diff": sector_deltas,
            },
            "cie_chromaticity": {
                "xy_diff": [
                    _delta(tc["cie1931_xy_weighted_mean"][0], rc["cie1931_xy_weighted_mean"][0], 5),
                    _delta(tc["cie1931_xy_weighted_mean"][1], rc["cie1931_xy_weighted_mean"][1], 5),
                ],
                "cct_kelvin_diff": _delta(tc["estimated_cct_kelvin"], rc["estimated_cct_kelvin"], 1),
                "duv_tint_diff": _delta(tc["duv_tint"], rc["duv_tint"], 5),
            },
        }

    if "color_warper" in ref and "color_warper" in target:
        rwarp, twarp = ref["color_warper"], target["color_warper"]

        def _traj_diff(r_traj: list[dict], t_traj: list[dict]) -> list[dict]:
            out = []
            for rb, tb in zip(r_traj, t_traj):
                out.append(
                    {
                        "luma_band": rb["luma_band"],
                        "luma_range": rb["luma_range"],
                        "mean_offset_diff": _delta(tb["mean_offset"], rb["mean_offset"], 4),
                        "pixel_pct_diff": _delta(tb["pixel_pct"], rb["pixel_pct"], 2),
                    }
                )
            return out

        delta["color_warper_delta"] = {
            "centroid_axis_a_diff": _delta(
                twarp["sphere_centroid"]["axis_a"], rwarp["sphere_centroid"]["axis_a"], 4
            ),
            "centroid_axis_b_diff": _delta(
                twarp["sphere_centroid"]["axis_b"], rwarp["sphere_centroid"]["axis_b"], 4
            ),
            "centroid_luma_diff": _delta(
                twarp["sphere_centroid"]["luma"], rwarp["sphere_centroid"]["luma"], 4
            ),
            "plane_a_trajectory_diff": _traj_diff(
                rwarp["chroma_luma_plane_a"]["luma_trajectory"],
                twarp["chroma_luma_plane_a"]["luma_trajectory"],
            ),
            "plane_b_trajectory_diff": _traj_diff(
                rwarp["chroma_luma_plane_b"]["luma_trajectory"],
                twarp["chroma_luma_plane_b"]["luma_trajectory"],
            ),
        }

    if "palette_and_tone" in ref and "palette_and_tone" in target:
        rt, tt = ref["palette_and_tone"]["tone_and_zones"], target["palette_and_tone"]["tone_and_zones"]
        zone_diffs = [
            {"zone": rz["zone"], "pixel_pct_diff": _delta(tz["pixel_pct"], rz["pixel_pct"], 2)}
            for rz, tz in zip(rt["zones_9"], tt["zones_9"])
        ]
        delta["tone_and_zones_delta"] = {
            "ref_tone": f"{rt['tone_key']} / {rt['tone_range']}",
            "target_tone": f"{tt['tone_key']} / {tt['tone_range']}",
            "luma_mean_255_diff": _delta(tt["luma_mean_255"], rt["luma_mean_255"], 2),
            "effective_span_255_diff": _delta(
                tt["effective_span_p99_p01_255"], rt["effective_span_p99_p01_255"], 2
            ),
            "zones_9_diff": zone_diffs,
        }

    return delta


def compare_images(
    reference_path: str | Path,
    target_path: str | Path,
    *,
    max_dim: int = 0,
    sections: list[str] | tuple[str, ...] | None = None,
    warper_grid: int = 6,
    warper_pivot_deg: float = 0.0,
    warper_space: str = "hsv",
    palette_count: int = 6,
    histogram_bins: int = 16,
    only_delta: bool = True,
    detail: str = "standard",
    include_visual_payload: bool = False,
    raw_highlight_mode: str = "blend",
) -> dict[str, Any]:
    """Compare target image against reference image and return objective measurements + deltas.

    When only_delta=True (default for AI token efficiency), omits full reference/target payloads
    and returns compact summaries alongside delta_target_minus_reference.
    """
    internal_detail = "standard" if (not only_delta and detail == "standard") or include_visual_payload else "standard"
    ref_report = analyze_image(
        reference_path,
        max_dim=max_dim,
        sections=sections,
        warper_grid=warper_grid,
        warper_pivot_deg=warper_pivot_deg,
        warper_space=warper_space,
        palette_count=palette_count,
        histogram_bins=histogram_bins,
        detail=internal_detail,
        include_visual_payload=include_visual_payload,
        raw_highlight_mode=raw_highlight_mode,
    )
    target_report = analyze_image(
        target_path,
        max_dim=max_dim,
        sections=sections,
        warper_grid=warper_grid,
        warper_pivot_deg=warper_pivot_deg,
        warper_space=warper_space,
        palette_count=palette_count,
        histogram_bins=histogram_bins,
        detail=internal_detail,
        include_visual_payload=include_visual_payload,
        raw_highlight_mode=raw_highlight_mode,
    )
    delta = _compute_objective_delta(ref_report, target_report)

    if detail == "compact" and "scopes_delta" in delta:
        # Keep only hue sectors with noticeable change (>= 0.5% pixel shift or >= 1.5% sat shift)
        sectors = delta["scopes_delta"]["vectorscope"]["hue_sectors_12_diff"]
        delta["scopes_delta"]["vectorscope"]["hue_sectors_12_diff"] = [
            s for s in sectors
            if abs(s["pixel_pct_diff"]) >= 0.5 or abs(s["mean_sat_diff"]) >= 1.5
        ]

    if only_delta and not include_visual_payload:
        return {
            "schema_version": "1.0",
            "mode": "objective_comparison_delta_only",
            "reference_summary": _summarize_report(ref_report),
            "target_summary": _summarize_report(target_report),
            "delta_target_minus_reference": delta,
        }

    return {
        "schema_version": "1.0",
        "mode": "objective_comparison_only",
        "reference": ref_report if detail == "standard" or include_visual_payload else _compact_report(ref_report),
        "target": target_report if detail == "standard" or include_visual_payload else _compact_report(target_report),
        "delta_target_minus_reference": delta,
    }
