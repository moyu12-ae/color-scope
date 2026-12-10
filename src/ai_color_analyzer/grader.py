"""Headless DaVinci-native color grading engine & .cube 3D LUT baker.

Backed by OpenColorIO 2.6 (GradingPrimary, GradingRGBCurve, GradingHueCurve, Matrix)
plus Lightroom-style 8-band HSL and pixel-level HSL/Luma Qualifiers.
Every per-pixel node is deterministic and bakes 1:1 into standard .cube 3D LUTs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import PyOpenColorIO as OCIO
from PIL import Image

from .color_math import (
    _SRGB_TO_XYZ,
    VALID_COLOR_SPACES,
    compress_gamut_aces13,
    compute_rec709_luma,
    convert_color_space,
    srgb_to_hsl,
    srgb_to_hsv,
)
from .media_io import is_raw_file, load_image, save_image

# Standard 8 Lightroom HSL anchor hues in degrees
_LR_HSL_BANDS: list[tuple[str, float]] = [
    ("red", 0.0),
    ("orange", 30.0),
    ("yellow", 60.0),
    ("green", 120.0),
    ("aqua", 180.0),
    ("blue", 240.0),
    ("purple", 275.0),
    ("magenta", 315.0),
]

_OCIO_STYLES = {
    "video": OCIO.GradingStyle.GRADING_VIDEO,
    "lin": OCIO.GradingStyle.GRADING_LIN,
    "log": OCIO.GradingStyle.GRADING_LOG,
}

_WORKSPACE_DEFAULT_OCIO_STYLE = {
    "srgb_display": "video",
    "display_p3": "video",
    "linear_srgb": "lin",
    "aces_ap0": "lin",
    "dwg_intermediate": "log",
    "acescct": "log",
}

_STYLE_TO_EXEC_SPACE = {
    "video": "srgb_display",
    "lin": "linear_srgb",
    "log": "dwg_intermediate",
}

_RAW_CONFIG = OCIO.Config.CreateRaw()
_ACES2_SDR_PROCESSOR: OCIO.CPUProcessor | None = None


def _get_aces2_sdr_processor() -> OCIO.CPUProcessor:
    """Lazy-cached OCIO 2.6 ACES 2.0 SDR 100-nit Rec.709 tone-scale CPU processor."""
    global _ACES2_SDR_PROCESSOR
    if _ACES2_SDR_PROCESSOR is None:
        xyz_to_srgb_m = np.linalg.inv(_SRGB_TO_XYZ)
        m_fwd = [
            float(_SRGB_TO_XYZ[0, 0]), float(_SRGB_TO_XYZ[0, 1]), float(_SRGB_TO_XYZ[0, 2]), 0.0,
            float(_SRGB_TO_XYZ[1, 0]), float(_SRGB_TO_XYZ[1, 1]), float(_SRGB_TO_XYZ[1, 2]), 0.0,
            float(_SRGB_TO_XYZ[2, 0]), float(_SRGB_TO_XYZ[2, 1]), float(_SRGB_TO_XYZ[2, 2]), 0.0,
            0.0, 0.0, 0.0, 1.0,
        ]
        m_inv = [
            float(xyz_to_srgb_m[0, 0]), float(xyz_to_srgb_m[0, 1]), float(xyz_to_srgb_m[0, 2]), 0.0,
            float(xyz_to_srgb_m[1, 0]), float(xyz_to_srgb_m[1, 1]), float(xyz_to_srgb_m[1, 2]), 0.0,
            float(xyz_to_srgb_m[2, 0]), float(xyz_to_srgb_m[2, 1]), float(xyz_to_srgb_m[2, 2]), 0.0,
            0.0, 0.0, 0.0, 1.0,
        ]
        g = OCIO.GroupTransform()
        g.appendTransform(OCIO.MatrixTransform(m_fwd))
        t_inv = OCIO.BuiltinTransform("UTILITY - ACES-AP0_to_CIE-XYZ-D65_BFD")
        t_inv.setDirection(OCIO.TransformDirection.TRANSFORM_DIR_INVERSE)
        g.appendTransform(t_inv)
        g.appendTransform(OCIO.BuiltinTransform("ACES-OUTPUT - ACES2065-1_to_CIE-XYZ-D65 - SDR-100nit-REC709_2.0"))
        g.appendTransform(OCIO.MatrixTransform(m_inv))
        _ACES2_SDR_PROCESSOR = _RAW_CONFIG.getProcessor(g).getDefaultCPUProcessor()
    return _ACES2_SDR_PROCESSOR


# ==================== Vectorized Helpers ====================


def _hsl_to_srgb_vec(h_deg: np.ndarray, s: np.ndarray, l: np.ndarray) -> np.ndarray:
    """Vectorized HSL (H in [0, 360), S in [0, 1], L in [0, 1]) -> sRGB [0, 1]."""
    h = (h_deg % 360.0) / 60.0
    s = np.clip(s, 0.0, 1.0)
    l = np.clip(l, 0.0, 1.0)
    c = (1.0 - np.abs(2.0 * l - 1.0)) * s
    x = c * (1.0 - np.abs((h % 2.0) - 1.0))
    m = l - c * 0.5

    r = np.zeros_like(h)
    g = np.zeros_like(h)
    b = np.zeros_like(h)

    i0 = (h >= 0.0) & (h < 1.0)
    i1 = (h >= 1.0) & (h < 2.0)
    i2 = (h >= 2.0) & (h < 3.0)
    i3 = (h >= 3.0) & (h < 4.0)
    i4 = (h >= 4.0) & (h < 5.0)
    i5 = h >= 5.0

    r[i0], g[i0] = c[i0], x[i0]
    r[i1], g[i1] = x[i1], c[i1]
    g[i2], b[i2] = c[i2], x[i2]
    g[i3], b[i3] = x[i3], c[i3]
    r[i4], b[i4] = x[i4], c[i4]
    r[i5], b[i5] = c[i5], x[i5]

    return np.clip(np.stack([r + m, g + m, b + m], axis=-1), 0.0, 1.0).astype(np.float32)


def _to_rgbm(val: float | list[float] | tuple[float, ...], default: float) -> OCIO.GradingRGBM:
    if isinstance(val, (int, float)):
        v = float(val)
        return OCIO.GradingRGBM(0.0, 0.0, 0.0, v) if default == 0.0 else OCIO.GradingRGBM(1.0, 1.0, 1.0, v)
    lst = list(val)
    if len(lst) == 3:
        lst.append(default)
    return OCIO.GradingRGBM(float(lst[0]), float(lst[1]), float(lst[2]), float(lst[3]))


def _deg_to_ocio_x(deg: float) -> float:
    """OCIO GradingHueCurve places Magenta(300°) at 0.0 and Red(0°) at 1/6."""
    return float(((deg + 60.0) % 360.0) / 360.0)


def _interpolate_sparse_periodic(anchors: list[tuple[float, float]], base_val: float, is_hue_hue: bool = False) -> list[float]:
    """Interpolate sparse user control points in standard degrees onto 12 periodic OCIO anchors."""
    # Evaluate on 12 standard degrees [0, 30, ..., 330], then reorder to OCIO x-axis [300, 330, 0, ..., 270]
    if not anchors:
        pts_ocio_deg = [300.0, 330.0, 0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0]
        coords: list[float] = []
        for d in pts_ocio_deg:
            x = _deg_to_ocio_x(d)
            coords.extend([x, x if is_hue_hue else base_val])
        return coords

    # Sort anchors by standard deg
    sorted_a = sorted((float(d) % 360.0, float(v)) for d, v in anchors)

    def _eval_deg(target_deg: float) -> float:
        # Nearest-two circular linear interpolation, or single point Gaussian influence
        if len(sorted_a) == 1:
            d0, v0 = sorted_a[0]
            dist = abs(((target_deg - d0 + 180.0) % 360.0) - 180.0)
            w = max(0.0, 1.0 - dist / 60.0)
            return base_val + w * v0 if is_hue_hue else base_val + w * (v0 - base_val)

        # Build cyclic array for linear interpolation
        degs = [d - 360.0 for d, _ in sorted_a] + [d for d, _ in sorted_a] + [d + 360.0 for d, _ in sorted_a]
        vals = [v for _, v in sorted_a] * 3
        interp = float(np.interp(target_deg, degs, vals))
        return interp

    pts_ocio_deg = [300.0, 330.0, 0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0]
    coords = []
    for d in pts_ocio_deg:
        x = _deg_to_ocio_x(d)
        val = _eval_deg(d)
        if is_hue_hue:
            # val is delta_deg (e.g. -45 deg turns 240 -> 195)
            y = x + val / 360.0
        else:
            y = val
        coords.extend([x, y])
    return coords


# ==================== Node Executors ====================


def _apply_soft_clip_node(arr: np.ndarray, node: dict[str, Any], *, working_space: str) -> np.ndarray:
    """C1-continuous endpoint soft shoulder (highlight roll-off), shadow toe, and optional ACES 2.0 roll-off.

    Parameters (all optional, bakeable 1:1 into .cube):
    - tone_mapper: "aces2" applies OCIO 2.6 ACES 2.0 SDR-100nit-REC709_2.0 before manual endpoint shaping.
    - high_knee: Display-normalized onset (e.g. 0.68 = 68 IRE). Identity below knee.
    - high_ceil: Asymptotic top ceiling (e.g. 0.88 = 88 IRE). Compress HDR >1.0 smoothly below ceiling.
    - highlight_desat: Path-to-white filmic desaturation weight on shoulder [0..1] (default 0.2).
    - low_knee: Display-normalized shadow onset (e.g. 0.14 = 14 IRE). Identity above knee.
    - low_floor: Asymptotic soft black floor (e.g. 0.025 = 2.5 IRE), eliminating harsh 0 IRE crush.
    """
    work = arr
    if node.get("tone_mapper") == "aces2":
        lin = (
            work.copy()
            if working_space == "linear_srgb"
            else np.ascontiguousarray(convert_color_space(work, working_space, "linear_srgb", clip_output=False), dtype=np.float32)
        )
        _get_aces2_sdr_processor().applyRGB(lin)
        work = (
            lin
            if working_space == "linear_srgb"
            else convert_color_space(lin, "linear_srgb", working_space, clip_output=False).astype(np.float32)
        )

    high_knee = node.get("high_knee")
    low_knee = node.get("low_knee")
    if high_knee is None and low_knee is None:
        return work.astype(np.float32, copy=False)

    srgb = (
        work.copy()
        if working_space == "srgb_display"
        else convert_color_space(work, working_space, "srgb_display", clip_output=False).astype(np.float32)
    )

    if high_knee is not None:
        hk = float(high_knee)
        hc = float(node.get("high_ceil", 1.0))
        span_hi = max(1e-4, hc - hk)
        desat = float(np.clip(node.get("highlight_desat", 0.20), 0.0, 1.0))
        peak = np.max(srgb, axis=-1)
        above = peak > hk
        if np.any(above):
            d_hi = np.maximum(0.0, peak - hk)
            comp_frac = d_hi / (d_hi + span_hi)
            peak_new = hk + span_hi * comp_frac
            ratio = np.where(above, peak_new / np.maximum(peak, 1e-6), 1.0).astype(np.float32)
            srgb = srgb * ratio[:, None]
            if desat > 0.0:
                blend = np.where(above, desat * comp_frac, 0.0).astype(np.float32)
                srgb = srgb * (1.0 - blend[:, None]) + peak_new[:, None] * blend[:, None]

    if low_knee is not None:
        lk = float(low_knee)
        lf = float(node.get("low_floor", 0.0))
        span_lo = max(1e-4, lk - lf)
        d_lo = np.maximum(0.0, lk - srgb)
        srgb = np.where(srgb < lk, lk - span_lo * (d_lo / (d_lo + span_lo)), srgb)

    if working_space == "srgb_display":
        return srgb.astype(np.float32, copy=False)
    return convert_color_space(srgb, "srgb_display", working_space, clip_output=False).astype(np.float32)


def _apply_subtractive_node(arr: np.ndarray, node: dict[str, Any], *, working_space: str) -> np.ndarray:
    """Orthogonal optical subtractive density & CMY/printer-point filtration in unclipped linear light.

    Supports:
    - density: Beer-Lambert chromatic absorption (-1.0..+2.0). Neutral grays (cmax == cmin) remain untouched.
    - cyan / magenta / yellow: subtractive filtration stops (2^-c, 2^-m, 2^-y).
    - printer_points: Cineon 12-pts/stop RGB log exposure shifts ([r, g, b] or scalar).
    - preserve_luma: if True, luminance-normalizes CMY/printer gains while preserving density absorption.
    """
    density = float(node.get("density", 0.0))
    cyan = float(node.get("cyan", 0.0))
    magenta = float(node.get("magenta", 0.0))
    yellow = float(node.get("yellow", 0.0))
    pts = node.get("printer_points")
    preserve_luma = bool(node.get("preserve_luma", False))

    if pts is None:
        pr, pg, pb = 0.0, 0.0, 0.0
    elif isinstance(pts, (int, float)):
        pr = pg = pb = float(pts)
    else:
        pr, pg, pb = float(pts[0]), float(pts[1]), float(pts[2])

    lin = (
        arr
        if working_space == "linear_srgb"
        else convert_color_space(arr, working_space, "linear_srgb", clip_output=False).astype(np.float32)
    )

    if any(v != 0.0 for v in (cyan, magenta, yellow, pr, pg, pb)):
        gains = np.array(
            [
                2.0 ** (-cyan + pr / 12.0),
                2.0 ** (-magenta + pg / 12.0),
                2.0 ** (-yellow + pb / 12.0),
            ],
            dtype=np.float32,
        )
        if preserve_luma:
            norm = float(0.2126 * gains[0] + 0.7152 * gains[1] + 0.0722 * gains[2])
            if norm > 1e-6:
                gains = gains / norm
        lin = (lin * gains[None, :]).astype(np.float32, copy=False)

    if density != 0.0:
        lin_pos = np.maximum(lin, 0.0)
        cmax = np.max(lin_pos, axis=-1)
        cmin = np.min(lin_pos, axis=-1)
        purity = np.where(cmax > 1e-6, (cmax - cmin) / np.maximum(cmax, 1e-6), 0.0)
        exponent = np.clip(-density * 0.9 * (purity ** 1.2), -6.0, 2.5)
        atten = np.exp(exponent).astype(np.float32)
        lin = (lin * atten[:, None]).astype(np.float32, copy=False)

    if working_space == "linear_srgb":
        return lin.astype(np.float32, copy=False)
    return convert_color_space(lin, "linear_srgb", working_space, clip_output=False).astype(np.float32)


def _apply_wb_node(arr: np.ndarray, node: dict[str, Any], *, working_space: str) -> np.ndarray:
    """Linear-light white balance adjustment without intermediate clipping."""
    temp = float(node.get("temp_shift", 0.0))
    tint = float(node.get("tint_shift", 0.0))
    rg_gain = node.get("rg_gain")
    bg_gain = node.get("bg_gain")

    if rg_gain is not None or bg_gain is not None:
        r_mul = float(rg_gain) if rg_gain is not None else 1.0
        g_mul = 1.0
        b_mul = float(bg_gain) if bg_gain is not None else 1.0
    else:
        r_mul = 2.0 ** (0.45 * temp / 100.0)
        b_mul = 2.0 ** (-0.45 * temp / 100.0)
        g_mul = 2.0 ** (-0.35 * tint / 100.0)

    # Normalize luminance preservation for neutral gray
    norm = 0.2126 * r_mul + 0.7152 * g_mul + 0.0722 * b_mul
    gains = np.array([r_mul / norm, g_mul / norm, b_mul / norm], dtype=np.float32)

    if working_space == "linear_srgb":
        return (arr * gains[None, :]).astype(np.float32)

    lin = convert_color_space(arr, working_space, "linear_srgb", clip_output=False)
    lin_out = lin * gains[None, :]
    return convert_color_space(lin_out, "linear_srgb", working_space, clip_output=False).astype(np.float32)


def _apply_hsl_node(arr: np.ndarray, node: dict[str, Any], *, working_space: str) -> np.ndarray:
    """Lightroom-compatible 8-band HSL preserving HDR highlight headroom (> 1.0)."""
    srgb_arr = (
        arr
        if working_space == "srgb_display"
        else convert_color_space(arr, working_space, "srgb_display", clip_output=False).astype(np.float32)
    )
    peak = np.max(srgb_arr, axis=-1, keepdims=True)
    hdr_scale = np.where(peak > 1.0, peak, 1.0).astype(np.float32)
    sdr_in = np.clip(srgb_arr / hdr_scale, 0.0, 1.0)

    hsl = srgb_to_hsl(sdr_in)  # (N, 3): H in [0,360), S in [0,1], L in [0,1]
    h = hsl[..., 0]
    s = hsl[..., 1]
    l = hsl[..., 2]

    delta_h = np.zeros_like(h)
    delta_s = np.zeros_like(s)
    delta_l = np.zeros_like(l)

    centers = [deg for _, deg in _LR_HSL_BANDS]
    n_bands = len(_LR_HSL_BANDS)

    for idx, (name, center) in enumerate(zip([b[0] for b in _LR_HSL_BANDS], centers)):
        cfg = node.get(name)
        if not cfg:
            continue
        h_adj = float(cfg.get("hue", 0.0))
        s_adj = float(cfg.get("sat", 0.0))
        l_adj = float(cfg.get("lum", 0.0))
        if h_adj == 0.0 and s_adj == 0.0 and l_adj == 0.0:
            continue

        prev_c = centers[(idx - 1) % n_bands]
        next_c = centers[(idx + 1) % n_bands]
        left_span = (center - prev_c) % 360.0 or 45.0
        right_span = (next_c - center) % 360.0 or 45.0

        signed_dist = ((h - center + 180.0) % 360.0) - 180.0
        span = np.where(signed_dist >= 0.0, right_span, left_span)
        t = np.clip(np.abs(signed_dist) / span, 0.0, 1.0)
        # Raised cosine window guarantees smooth partition of unity across bands
        w = 0.5 * (1.0 + np.cos(np.pi * t))

        delta_h += w * (h_adj / 100.0 * 45.0)
        delta_s += w * (s_adj / 100.0)
        delta_l += w * (l_adj / 100.0 * 0.35)

    new_h = (h + delta_h) % 360.0
    new_s = np.where(
        delta_s >= 0.0,
        s + (1.0 - s) * np.clip(delta_s, 0.0, 1.0) * np.clip(s * 3.5, 0.0, 1.0),
        s * (1.0 + np.clip(delta_s, -1.0, 0.0)),
    )
    sat_gate = np.clip(s * 2.5, 0.0, 1.0)
    new_l = l + delta_l * sat_gate * (1.0 - np.abs(2.0 * l - 1.0) * 0.65)

    graded_srgb = _hsl_to_srgb_vec(new_h, new_s, new_l) * hdr_scale
    if working_space == "srgb_display":
        return graded_srgb.astype(np.float32)
    return convert_color_space(graded_srgb, "srgb_display", working_space, clip_output=False).astype(np.float32)


def _build_ocio_transform(
    node: dict[str, Any],
    *,
    default_style: str = "video",
) -> tuple[OCIO.Transform, str]:
    """Build a single OCIO Transform from primaries, rgb_curves, hue_curves, or rgb_mixer node."""
    ntype = node["type"]
    style_name = node.get("style") or default_style
    if style_name not in _OCIO_STYLES:
        raise ValueError(f"Unsupported OCIO grading style '{style_name}'. Use 'video', 'lin', or 'log'.")
    style = _OCIO_STYLES[style_name]

    if ntype == "primaries":
        gp = OCIO.GradingPrimary(style)
        if "exposure" in node:
            gp.exposure = _to_rgbm(node["exposure"], 0.0)
        if "contrast" in node:
            gp.contrast = _to_rgbm(node["contrast"], 1.0)
        if "pivot" in node:
            gp.pivot = float(node["pivot"])
        elif style_name == "video":
            gp.pivot = 0.45
        if "saturation" in node:
            gp.saturation = float(node["saturation"])
        if "lift" in node:
            gp.lift = _to_rgbm(node["lift"], 0.0)
        if "gamma" in node:
            gp.gamma = _to_rgbm(node["gamma"], 1.0)
        if "gain" in node:
            gp.gain = _to_rgbm(node["gain"], 1.0)
        if "offset" in node:
            gp.offset = _to_rgbm(node["offset"], 0.0)
        if "clamp_black" in node and node["clamp_black"] is not None:
            gp.clampBlack = float(node["clamp_black"])
        if "clamp_white" in node and node["clamp_white"] is not None:
            gp.clampWhite = float(node["clamp_white"])
        gp.validate(style)
        return OCIO.GradingPrimaryTransform(gp, style), style_name

    if ntype == "rgb_curves":
        rc = OCIO.GradingRGBCurve(style)
        for ch in ("master", "red", "green", "blue"):
            pts = node.get(ch)
            if pts:
                flat = [float(v) for pair in pts for v in pair]
                setattr(rc, ch, OCIO.GradingBSplineCurve(flat))
        rc.validate()
        return OCIO.GradingRGBCurveTransform(rc, style), style_name

    if ntype == "hue_curves":
        hc = OCIO.GradingHueCurve(style)
        if node.get("hue_hue"):
            coords = _interpolate_sparse_periodic(node["hue_hue"], 0.0, is_hue_hue=True)
            hc.hue_hue = OCIO.GradingBSplineCurve(coords, OCIO.HueCurveType.HUE_HUE)
        for cname, ctype, base in (
            ("hue_sat", OCIO.HueCurveType.HUE_SAT, 1.0),
            ("hue_lum", OCIO.HueCurveType.HUE_LUM, 1.0),
            ("hue_fx", OCIO.HueCurveType.HUE_FX, 0.0),
        ):
            if node.get(cname):
                coords = _interpolate_sparse_periodic(node[cname], base, is_hue_hue=False)
                setattr(hc, cname, OCIO.GradingBSplineCurve(coords, ctype))
        for cname, ctype in (
            ("lum_sat", OCIO.HueCurveType.LUM_SAT),
            ("sat_sat", OCIO.HueCurveType.SAT_SAT),
            ("lum_lum", OCIO.HueCurveType.LUM_LUM),
            ("sat_lum", OCIO.HueCurveType.SAT_LUM),
        ):
            pts = node.get(cname)
            if pts:
                flat = [float(v) for pair in pts for v in pair]
                setattr(hc, cname, OCIO.GradingBSplineCurve(flat, ctype))
        hc.validate()
        return OCIO.GradingHueCurveTransform(hc, style), style_name

    if ntype == "rgb_mixer":
        mat = node.get("matrix")
        if not mat or len(mat) != 3 or any(len(row) != 3 for row in mat):
            raise ValueError("rgb_mixer requires a 3x3 'matrix'.")
        m44 = [
            float(mat[0][0]), float(mat[0][1]), float(mat[0][2]), 0.0,
            float(mat[1][0]), float(mat[1][1]), float(mat[1][2]), 0.0,
            float(mat[2][0]), float(mat[2][1]), float(mat[2][2]), 0.0,
            0.0, 0.0, 0.0, 1.0,
        ]
        return OCIO.MatrixTransform(m44), default_style

    if ntype == "grading_tone":
        gt = OCIO.GradingTone(style)
        for attr in ("blacks", "shadows", "midtones", "highlights", "whites"):
            if attr not in node:
                continue
            cfg_val = node[attr]
            zone = getattr(gt, attr)
            if isinstance(cfg_val, dict):
                if "rgbm" in cfg_val:
                    v = _to_rgbm(cfg_val["rgbm"], 1.0)
                    zone.red, zone.green, zone.blue, zone.master = v.red, v.green, v.blue, v.master
                elif "master" in cfg_val:
                    zone.master = float(cfg_val["master"])
                if "start" in cfg_val and hasattr(zone, "start"):
                    zone.start = float(cfg_val["start"])
                if "width" in cfg_val and hasattr(zone, "width"):
                    zone.width = float(cfg_val["width"])
                if "center" in cfg_val and hasattr(zone, "center"):
                    zone.center = float(cfg_val["center"])
            else:
                v = _to_rgbm(cfg_val, 1.0)
                zone.red, zone.green, zone.blue, zone.master = v.red, v.green, v.blue, v.master
        if "scontrast" in node:
            gt.scontrast = float(node["scontrast"])
        gt.validate()
        return OCIO.GradingToneTransform(gt, style), style_name

    raise ValueError(f"Not an OCIO transform node: {ntype}")


def _compute_qualifier_mask(arr: np.ndarray, node: dict[str, Any], *, working_space: str) -> np.ndarray:
    """Compute per-pixel soft HSL + Luma qualifier alpha mask in [0, 1]."""
    key_rgb = (
        np.clip(arr, 0.0, 1.0)
        if working_space == "srgb_display"
        else convert_color_space(arr, working_space, "srgb_display", clip_output=True)
    )
    mask = np.ones(arr.shape[0], dtype=np.float32)

    if "hue_center" in node:
        hsv = srgb_to_hsv(key_rgb)
        h = hsv[..., 0]
        center = float(node["hue_center"]) % 360.0
        half_w = float(node.get("hue_width", 40.0)) * 0.5
        feather = max(1e-3, float(node.get("hue_feather", 15.0)))
        dist = np.abs(((h - center + 180.0) % 360.0) - 180.0)
        hue_m = np.clip(1.0 - np.maximum(0.0, dist - half_w) / feather, 0.0, 1.0)
        mask *= hue_m.astype(np.float32)

    if any(k in node for k in ("sat_min", "sat_max")):
        hsv = srgb_to_hsv(key_rgb)
        s = hsv[..., 1]
        s_min = float(node.get("sat_min", 0.0))
        s_max = float(node.get("sat_max", 1.0))
        s_f = max(1e-3, float(node.get("sat_feather", 0.08)))
        low_m = np.clip((s - (s_min - s_f)) / s_f, 0.0, 1.0) if s_min > 0.0 else 1.0
        high_m = np.clip(((s_max + s_f) - s) / s_f, 0.0, 1.0) if s_max < 1.0 else 1.0
        mask *= (low_m * high_m).astype(np.float32)

    if any(k in node for k in ("luma_min", "luma_max")):
        luma = compute_rec709_luma(key_rgb)
        l_min = float(node.get("luma_min", 0.0))
        l_max = float(node.get("luma_max", 1.0))
        l_f = max(1e-3, float(node.get("luma_feather", 0.08)))
        low_m = np.clip((luma - (l_min - l_f)) / l_f, 0.0, 1.0) if l_min > 0.0 else 1.0
        high_m = np.clip(((l_max + l_f) - luma) / l_f, 0.0, 1.0) if l_max < 1.0 else 1.0
        mask *= (low_m * high_m).astype(np.float32)

    if node.get("invert", False):
        mask = 1.0 - mask

    return np.clip(mask, 0.0, 1.0)


def apply_node_chain(
    rgb_flat_f32: np.ndarray,
    nodes: list[dict[str, Any]],
    *,
    working_space: str = "srgb_display",
    input_space: str | None = None,
    output_space: str | None = None,
    clip_output: bool = True,
) -> np.ndarray:
    """Apply a list of per-pixel grading nodes in a unified unclipped float32 working space."""
    if working_space not in VALID_COLOR_SPACES:
        raise ValueError(f"Unsupported working_space={working_space!r}; choose from {VALID_COLOR_SPACES}")

    arr = np.ascontiguousarray(rgb_flat_f32, dtype=np.float32)
    if input_space is not None and input_space != working_space:
        arr = np.ascontiguousarray(
            convert_color_space(arr, input_space, working_space, clip_output=False),
            dtype=np.float32,
        )

    default_style = _WORKSPACE_DEFAULT_OCIO_STYLE[working_space]
    i = 0
    while i < len(nodes):
        node = nodes[i]
        ntype = node.get("type")

        if ntype == "wb":
            arr = _apply_wb_node(arr, node, working_space=working_space)
            i += 1
        elif ntype == "subtractive":
            arr = _apply_subtractive_node(arr, node, working_space=working_space)
            i += 1
        elif ntype == "soft_clip":
            arr = _apply_soft_clip_node(arr, node, working_space=working_space)
            i += 1
        elif ntype == "hsl":
            arr = _apply_hsl_node(arr, node, working_space=working_space)
            i += 1
        elif ntype == "qualifier":
            alpha = _compute_qualifier_mask(arr, node, working_space=working_space)
            sub_nodes = node.get("nodes", [])
            if sub_nodes:
                graded = apply_node_chain(
                    arr.copy(),
                    sub_nodes,
                    working_space=working_space,
                    input_space=working_space,
                    output_space=working_space,
                    clip_output=False,
                )
                arr = arr * (1.0 - alpha[:, None]) + graded * alpha[:, None]
            i += 1
        elif ntype in ("primaries", "rgb_curves", "hue_curves", "rgb_mixer", "grading_tone"):
            first_tf, batch_style = _build_ocio_transform(node, default_style=default_style)
            group = OCIO.GroupTransform()
            group.appendTransform(first_tf)
            j = i + 1
            while j < len(nodes) and nodes[j].get("type") in ("primaries", "rgb_curves", "hue_curves", "rgb_mixer", "grading_tone"):
                nxt_style = nodes[j].get("style") or default_style
                if nxt_style != batch_style:
                    break
                nxt_tf, _ = _build_ocio_transform(nodes[j], default_style=default_style)
                group.appendTransform(nxt_tf)
                j += 1

            proc = _RAW_CONFIG.getProcessor(group).getDefaultCPUProcessor()
            if batch_style == "log" and working_space in ("dwg_intermediate", "acescct"):
                exec_space = working_space
            elif batch_style == "lin" and working_space in ("linear_srgb", "aces_ap0"):
                exec_space = working_space
            elif batch_style == "video" and working_space in ("srgb_display", "display_p3"):
                exec_space = working_space
            else:
                exec_space = _STYLE_TO_EXEC_SPACE.get(batch_style, working_space)
            if exec_space == working_space:
                work = np.ascontiguousarray(arr, dtype=np.float32)
                proc.applyRGB(work)
                arr = work
            else:
                work = np.ascontiguousarray(
                    convert_color_space(arr, working_space, exec_space, clip_output=False),
                    dtype=np.float32,
                )
                proc.applyRGB(work)
                arr = convert_color_space(work, exec_space, working_space, clip_output=False).astype(np.float32)
            i = j
        else:
            raise ValueError(f"Unknown grading node type: {ntype}")

    if output_space is not None and output_space != working_space:
        arr = convert_color_space(arr, working_space, output_space, clip_output=clip_output).astype(np.float32)
    elif clip_output:
        arr = np.clip(arr, 0.0, 1.0).astype(np.float32)

    return arr


# ==================== Spatial Post-Effects (Render Only) ====================


def _apply_post_effects(img_hwc: np.ndarray, post_effects: dict[str, Any] | None) -> np.ndarray:
    """Apply spatial effects (vignette, film_grain) that cannot be baked into a 3D LUT."""
    if not post_effects:
        return img_hwc

    out = img_hwc.copy()
    h, w, _ = out.shape

    vig = post_effects.get("vignette")
    if vig and float(vig.get("amount", 0.0)) != 0.0:
        amount = float(vig.get("amount", 0.0))  # negative darkens corners, e.g. -0.3
        midpoint = float(vig.get("midpoint", 0.5))
        feather = max(0.05, float(vig.get("feather", 0.5)))
        yy, xx = np.mgrid[0:h, 0:w]
        nx = (xx - w * 0.5) / (w * 0.5)
        ny = (yy - h * 0.5) / (h * 0.5)
        dist = np.sqrt(nx * nx + ny * ny) / np.sqrt(2.0)
        falloff = np.clip((dist - midpoint * 0.8) / feather, 0.0, 1.0)
        falloff = falloff * falloff * (3.0 - 2.0 * falloff)
        gain_map = 1.0 + amount * falloff
        out = np.clip(out * gain_map[..., None], 0.0, 1.0)

    grain = post_effects.get("film_grain")
    if grain and float(grain.get("amount", 0.0)) > 0.0:
        amount = float(grain.get("amount", 0.0))  # e.g. 0.04..0.15
        size = max(1.0, float(grain.get("size", 1.5)))
        seed = int(grain.get("seed", 42))
        rng = np.random.default_rng(seed)
        gh = max(4, int(round(h / size)))
        gw = max(4, int(round(w / size)))
        noise_small = rng.normal(0.0, 1.0, size=(gh, gw)).astype(np.float32)
        if gh != h or gw != w:
            noise_img = Image.fromarray(noise_small, mode="F").resize((w, h), Image.Resampling.BILINEAR)
            noise = np.asarray(noise_img, dtype=np.float32)
        else:
            noise = noise_small
        # Midtone-weighted organic grain
        luma = compute_rec709_luma(out).astype(np.float32)
        weight = 1.0 - np.abs(2.0 * luma - 1.0) * 0.7
        out = np.clip(out + (noise * amount * 0.25 * weight)[..., None], 0.0, 1.0)

    return out


# ==================== Public API: Render Image & Bake .cube ====================


def grade_image(
    image_path: str | Path,
    output_path: str | Path,
    nodes: list[dict[str, Any]],
    *,
    working_space: str = "srgb_display",
    output_space: str = "srgb_display",
    post_effects: dict[str, Any] | None = None,
    quality: int = 95,
    bit_depth: int | None = None,
    raw_highlight_mode: str = "blend",
) -> dict[str, Any]:
    """Apply a grading node chain to a raster or camera RAW image in a unified wide-gamut working space."""
    if working_space not in VALID_COLOR_SPACES:
        raise ValueError(f"Unsupported working_space={working_space!r}; choose from {VALID_COLOR_SPACES}")
    if output_space not in VALID_COLOR_SPACES:
        raise ValueError(f"Unsupported output_space={output_space!r}; choose from {VALID_COLOR_SPACES}")

    src = Path(image_path).resolve()
    dst = Path(output_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    # Decode camera RAW directly from ACES AP0 into working_space (preserving full sensor gamut without sRGB clipping)
    io_space = working_space if is_raw_file(src) else "srgb_display"
    arr, meta = load_image(
        src,
        max_dim=0,
        working_space=io_space,
        dtype=np.float32,
        raw_highlight_mode=raw_highlight_mode,
    )
    h, w, _ = arr.shape

    flat = arr.reshape(-1, 3)
    n_px = len(flat)
    chunk_size = 4_000_000
    if n_px > chunk_size:
        out_chunks = []
        for start in range(0, n_px, chunk_size):
            out_chunks.append(
                apply_node_chain(
                    flat[start : start + chunk_size],
                    nodes,
                    working_space=working_space,
                    input_space=io_space,
                    output_space=output_space,
                    clip_output=True,
                )
            )
        graded_flat = np.concatenate(out_chunks, axis=0)
    else:
        graded_flat = apply_node_chain(
            flat,
            nodes,
            working_space=working_space,
            input_space=io_space,
            output_space=output_space,
            clip_output=True,
        )
    graded_hwc = graded_flat.reshape(h, w, 3)
    graded_hwc = _apply_post_effects(graded_hwc, post_effects)

    # Keep Display P3 / sRGB display outputs directly; map scene/log outputs to srgb_display for file writing
    if output_space not in ("srgb_display", "display_p3"):
        file_hwc = convert_color_space(graded_hwc, output_space, "srgb_display", clip_output=True, gamut_compress=True)
    else:
        file_hwc = graded_hwc

    written_bit_depth = save_image(dst, file_hwc, quality=quality, bit_depth=bit_depth)

    out_info: dict[str, Any] = {
        "source": str(src),
        "output": str(dst),
        "is_raw": bool(meta["is_raw"]),
        "input_space": meta["source_space"] if meta["is_raw"] else io_space,
        "working_space": working_space,
        "output_space": output_space,
        "bit_depth": written_bit_depth,
        "resolution": [w, h],
        "node_count": len(nodes),
        "applied_post_effects": list(post_effects.keys()) if post_effects else [],
    }
    if meta["is_raw"]:
        out_info["raw_highlight_mode"] = raw_highlight_mode
        out_info["out_of_srgb_gamut_pct"] = meta.get("out_of_srgb_gamut_pct", 0.0)
    return out_info


def export_cube_lut(
    output_cube_path: str | Path,
    nodes: list[dict[str, Any]],
    *,
    size: int = 33,
    title: str = "AI Color Scope Grade",
    working_space: str = "srgb_display",
    input_space: str = "srgb_display",
    output_space: str = "srgb_display",
    post_effects: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Bake per-pixel grading nodes into a standard .cube 3D LUT with explicit color-space metadata."""
    if size < 2 or size > 129:
        raise ValueError("LUT size must be between 2 and 129 (typically 33 or 65).")
    for label, sp in (("working_space", working_space), ("input_space", input_space), ("output_space", output_space)):
        if sp not in VALID_COLOR_SPACES:
            raise ValueError(f"Unsupported {label}={sp!r}; choose from {VALID_COLOR_SPACES}")

    dst = Path(output_cube_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    # Standard .cube lattice ordering: R varies fastest (innermost), then G, then B (outermost)
    axis = np.linspace(0.0, 1.0, size, dtype=np.float32)
    bb, gg, rr = np.meshgrid(axis, axis, axis, indexing="ij")
    lattice = np.stack([rr.ravel(), gg.ravel(), bb.ravel()], axis=-1)

    baked = apply_node_chain(
        lattice,
        nodes,
        working_space=working_space,
        input_space=input_space,
        output_space=output_space,
        clip_output=True,
    )

    header = [
        "# Generated by AI Color Scope (OpenColorIO + NumPy)",
        f"# INPUT_SPACE: {input_space}",
        f"# WORKING_SPACE: {working_space}",
        f"# OUTPUT_SPACE: {output_space}",
        f'TITLE "{title}"',
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
        "",
    ]
    lines = [f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in baked]
    dst.write_text("\n".join(header + lines) + "\n", encoding="utf-8")

    skipped = list(post_effects.keys()) if post_effects else []
    return {
        "cube_path": str(dst),
        "size": size,
        "entries": int(size**3),
        "node_count": len(nodes),
        "input_space": input_space,
        "working_space": working_space,
        "output_space": output_space,
        "skipped_spatial_post_effects": skipped,
    }
