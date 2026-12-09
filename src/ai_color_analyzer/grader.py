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
from PIL import Image, ImageOps

from .color_math import (
    compute_rec709_luma,
    linear_to_srgb,
    srgb_to_hsl,
    srgb_to_hsv,
    srgb_to_linear,
)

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

_RAW_CONFIG = OCIO.Config.CreateRaw()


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


def _apply_wb_node(arr: np.ndarray, node: dict[str, Any]) -> np.ndarray:
    """Linear-light white balance adjustment via temp_shift/tint_shift [-100..100] or rg_gain/bg_gain."""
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

    lin = srgb_to_linear(arr)
    lin_out = lin * gains[None, :]
    return linear_to_srgb(lin_out).astype(np.float32)


def _apply_hsl_node(arr: np.ndarray, node: dict[str, Any]) -> np.ndarray:
    """Lightroom-compatible 8-band HSL (red, orange, yellow, green, aqua, blue, purple, magenta)."""
    hsl = srgb_to_hsl(arr)  # (N, 3): H in [0,360), S in [0,1], L in [0,1]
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

    # Apply hue shift
    new_h = (h + delta_h) % 360.0

    # Apply saturation scale (positive pushes toward 1, negative scales toward 0; protects neutrals)
    new_s = np.where(
        delta_s >= 0.0,
        s + (1.0 - s) * np.clip(delta_s, 0.0, 1.0) * np.clip(s * 3.5, 0.0, 1.0),
        s * (1.0 + np.clip(delta_s, -1.0, 0.0)),
    )

    # Apply luminance weighted by pixel saturation so pure gray is untouched
    sat_gate = np.clip(s * 2.5, 0.0, 1.0)
    new_l = l + delta_l * sat_gate * (1.0 - np.abs(2.0 * l - 1.0) * 0.65)

    return _hsl_to_srgb_vec(new_h, new_s, new_l)


def _build_ocio_transform(node: dict[str, Any]) -> tuple[OCIO.Transform, str]:
    """Build a single OCIO Transform from primaries, rgb_curves, hue_curves, or rgb_mixer node."""
    ntype = node["type"]
    style_name = node.get("style", "video")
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
        return OCIO.MatrixTransform(m44), "video"

    raise ValueError(f"Not an OCIO transform node: {ntype}")


def _compute_qualifier_mask(arr: np.ndarray, node: dict[str, Any]) -> np.ndarray:
    """Compute per-pixel soft HSL + Luma qualifier alpha mask in [0, 1]."""
    mask = np.ones(arr.shape[0], dtype=np.float32)

    if "hue_center" in node:
        hsv = srgb_to_hsv(arr)
        h = hsv[..., 0]
        center = float(node["hue_center"]) % 360.0
        half_w = float(node.get("hue_width", 40.0)) * 0.5
        feather = max(1e-3, float(node.get("hue_feather", 15.0)))
        dist = np.abs(((h - center + 180.0) % 360.0) - 180.0)
        hue_m = np.clip(1.0 - np.maximum(0.0, dist - half_w) / feather, 0.0, 1.0)
        mask *= hue_m.astype(np.float32)

    if any(k in node for k in ("sat_min", "sat_max")):
        hsv = srgb_to_hsv(arr)
        s = hsv[..., 1]
        s_min = float(node.get("sat_min", 0.0))
        s_max = float(node.get("sat_max", 1.0))
        s_f = max(1e-3, float(node.get("sat_feather", 0.08)))
        low_m = np.clip((s - (s_min - s_f)) / s_f, 0.0, 1.0) if s_min > 0.0 else 1.0
        high_m = np.clip(((s_max + s_f) - s) / s_f, 0.0, 1.0) if s_max < 1.0 else 1.0
        mask *= (low_m * high_m).astype(np.float32)

    if any(k in node for k in ("luma_min", "luma_max")):
        luma = compute_rec709_luma(arr)
        l_min = float(node.get("luma_min", 0.0))
        l_max = float(node.get("luma_max", 1.0))
        l_f = max(1e-3, float(node.get("luma_feather", 0.08)))
        low_m = np.clip((luma - (l_min - l_f)) / l_f, 0.0, 1.0) if l_min > 0.0 else 1.0
        high_m = np.clip(((l_max + l_f) - luma) / l_f, 0.0, 1.0) if l_max < 1.0 else 1.0
        mask *= (low_m * high_m).astype(np.float32)

    if node.get("invert", False):
        mask = 1.0 - mask

    return np.clip(mask, 0.0, 1.0)


def apply_node_chain(rgb_flat_f32: np.ndarray, nodes: list[dict[str, Any]]) -> np.ndarray:
    """Apply a list of per-pixel color grading nodes to a contiguous float32 (N, 3) array."""
    arr = np.ascontiguousarray(rgb_flat_f32, dtype=np.float32)

    i = 0
    while i < len(nodes):
        node = nodes[i]
        ntype = node.get("type")

        if ntype == "wb":
            arr = _apply_wb_node(arr, node)
            i += 1
        elif ntype == "hsl":
            arr = _apply_hsl_node(arr, node)
            i += 1
        elif ntype == "qualifier":
            alpha = _compute_qualifier_mask(arr, node)
            sub_nodes = node.get("nodes", [])
            if sub_nodes:
                graded = apply_node_chain(arr.copy(), sub_nodes)
                arr = arr * (1.0 - alpha[:, None]) + graded * alpha[:, None]
            i += 1
        elif ntype in ("primaries", "rgb_curves", "hue_curves", "rgb_mixer"):
            # Batch contiguous OCIO transforms with the same style
            first_tf, batch_style = _build_ocio_transform(node)
            group = OCIO.GroupTransform()
            group.appendTransform(first_tf)
            j = i + 1
            while j < len(nodes) and nodes[j].get("type") in ("primaries", "rgb_curves", "hue_curves", "rgb_mixer"):
                nxt_style = nodes[j].get("style", "video")
                if nodes[j].get("type") == "rgb_mixer":
                    nxt_style = "video"
                if nxt_style != batch_style:
                    break
                nxt_tf, _ = _build_ocio_transform(nodes[j])
                group.appendTransform(nxt_tf)
                j += 1

            proc = _RAW_CONFIG.getProcessor(group).getDefaultCPUProcessor()
            if batch_style == "lin":
                work = np.ascontiguousarray(srgb_to_linear(arr), dtype=np.float32)
                proc.applyRGB(work)
                arr = linear_to_srgb(work).astype(np.float32)
            else:
                work = np.ascontiguousarray(arr, dtype=np.float32)
                proc.applyRGB(work)
                arr = np.clip(work, 0.0, 1.0).astype(np.float32)
            i = j
        else:
            raise ValueError(f"Unknown grading node type: {ntype}")

    return np.clip(arr, 0.0, 1.0).astype(np.float32)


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
    post_effects: dict[str, Any] | None = None,
    quality: int = 95,
) -> dict[str, Any]:
    """Apply a grading node chain directly to an image and render the final file."""
    src = Path(image_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Source image not found: {src}")

    dst = Path(output_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(src) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        w, h = img.size
        arr = np.asarray(img, dtype=np.float32) / 255.0

    flat = arr.reshape(-1, 3)
    graded_flat = apply_node_chain(flat, nodes)
    graded_hwc = graded_flat.reshape(h, w, 3)
    graded_hwc = _apply_post_effects(graded_hwc, post_effects)

    out_u8 = np.clip(np.round(graded_hwc * 255.0), 0, 255).astype(np.uint8)
    out_img = Image.fromarray(out_u8, mode="RGB")

    ext = dst.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        out_img.save(dst, format="JPEG", quality=quality, subsampling=0)
    elif ext == ".webp":
        out_img.save(dst, format="WEBP", quality=quality)
    else:
        out_img.save(dst)

    return {
        "source": str(src),
        "output": str(dst),
        "resolution": [w, h],
        "node_count": len(nodes),
        "applied_post_effects": list(post_effects.keys()) if post_effects else [],
    }


def export_cube_lut(
    output_cube_path: str | Path,
    nodes: list[dict[str, Any]],
    *,
    size: int = 33,
    title: str = "AI Color Scope Grade",
    post_effects: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Bake all per-pixel grading nodes into a standard DaVinci-compatible .cube 3D LUT."""
    if size < 2 or size > 129:
        raise ValueError("LUT size must be between 2 and 129 (typically 33 or 65).")

    dst = Path(output_cube_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    # Standard .cube lattice ordering: R varies fastest (innermost), then G, then B (outermost)
    axis = np.linspace(0.0, 1.0, size, dtype=np.float32)
    bb, gg, rr = np.meshgrid(axis, axis, axis, indexing="ij")
    lattice = np.stack([rr.ravel(), gg.ravel(), bb.ravel()], axis=-1)

    baked = apply_node_chain(lattice, nodes)

    header = [
        "# Generated by AI Color Scope (OpenColorIO + NumPy)",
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
        "skipped_spatial_post_effects": skipped,
    }
