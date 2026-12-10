"""MCP Server (`color-scope-mcp`) exposing objective DaVinci-style color analysis tools."""

from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import MCPServer

from .analyzer import analyze_image, compare_images
from .grader import export_cube_lut, grade_image
from .renderer import render_ffmpeg_scopes
from .visualizer import (
    build_html_report_for_comparison,
    build_html_report_for_image,
)

mcp = MCPServer(
    name="color-scope",
    instructions=(
        "Objective, headless DaVinci-style color science analyzer. "
        "Provides Luma Waveform, RGB Parade (Lift/Gamma/Gain), Vectorscope (12 sectors + skin-tone line), "
        "CIE 1931/1976 chromaticity (CCT/Duv), Color Warper 6x6 Chroma-Luma dual planes & Hue-Saturation spiderweb, "
        "Histograms, 9-Zone tone classification, and MMCQ dominant palette measurements.\n\n"
        "Canonical 4-Stage Node Order for `grade_image_nodes` & `export_cube_lut_file`:\n"
        "  1. White Balance (`wb`): linear-light illuminant calibration.\n"
        "  2. Tone Foundation (`primaries`, `rgb_curves`, `grading_tone`, `soft_clip`): establish global contrast, "
        "midtone pivot, and scope upper/lower bounds (highlight shoulder roll-off & shadow toe) FIRST.\n"
        "  3. Subtractive & Color Design (`subtractive`, `hue_curves`, `hsl`, `rgb_mixer`, `qualifier`): "
        "apply optical dye density, CMY/printer-point filtration, and hue convergence on the shaped tonal canvas. "
        "When `working_space` is `acescct` or `dwg_intermediate`, keep OCIO nodes (`primaries`, `hue_curves`, `qualifier` sub-nodes) "
        "in `style=\"log\"` (avoid `style=\"video\"` mid-chain so wide-gamut colors do not go negative in narrow Rec.709). "
        "If color boosts push channels past 1.0, add a gentle final `soft_clip` ceiling guard before display output.\n"
        "  4. Spatial Post-Effects (`post_effects`: `vignette`, `film_grain`): render-only optical finishing.\n\n"
        "Numeric-Gate Iterative Grading Protocol (Token-Saving Rule):\n"
        "1. During intermediate grading/matching passes, DO NOT call image-returning preview tools (e.g. render_photo) "
        "or read intermediate image files visually. Instead, render/export the intermediate grade to disk (e.g. `grade_image_nodes` or LightCraft `export`) "
        "and call `compare_image_colors(only_delta=True, detail='compact')` to evaluate pure numerical Deltas.\n"
        "2. Gate visual inspection on numerical convergence: only inspect the rendered image visually AFTER key objective "
        "Deltas meet target expectations — including tone structure (`tone_key/tone_range`, `zones_9`), "
        "BOTH Luma (`mean_ire`, `p99_9/max_ire`, `dynamic_range_ire`) AND "
        "per-channel RGB Parade bounds (`rgb_parade.channel_bounds` `p01/p99/p99_9/max`, `channel_bounds_diff`, `clipping_diff`, "
        "Lift/Gamma/Gain channel balances), Vectorscope clutter/sectors, and CIE CCT/Duv. Never rely on Luma alone: "
        "strongly tinted grades can flat-clip a single R/G/B channel at 99-100% while Luma still reads below 85 IRE.\n"
        "3. If final visual inspection reveals local aesthetic or tonal flaws, refine/rework and re-verify against the numeric gate."
    ),
)


@mcp.tool()
def analyze_image_colors(
    image_path: str,
    sections: list[str] | None = None,
    detail: str = "compact",
    max_dim: int = 0,
    warper_grid: int = 6,
    warper_pivot_deg: float = 0.0,
    warper_space: str = "hsv",
    palette_count: int = 6,
    histogram_bins: int = 16,
    raw_highlight_mode: str = "blend",
) -> dict[str, Any]:
    """Analyze a single raster, ICC-tagged 16-bit TIFF, or camera RAW image and return objective color science measurements.

    Args:
        image_path: Absolute or relative path to the image or camera RAW file (.dng/.cr2/.arw/.nef/...).
        sections: Optional subset of ["scopes", "warper", "histogram", "palette"]. Omit for all.
        detail: "compact" (default, omits large 2D/bin arrays to minimize AI tokens while keeping identical keys) or "standard".
        max_dim: Max edge resolution for sampling (default 0 preserves full native pixels).
        warper_grid: Color Warper grid resolution (default 6 for 6x6).
        warper_pivot_deg: Color Warper pivot rotation angle in degrees (default 0.0).
        warper_space: Color Warper coordinate space ("hsv" or "oklab").
        palette_count: Number of MMCQ dominant colors to extract (default 6).
        histogram_bins: Number of histogram bins per channel (default 16).
        raw_highlight_mode: Camera RAW highlight recovery ("blend", "reconstruct", "clip", "ignore").
    """
    return analyze_image(
        image_path,
        max_dim=max_dim,
        sections=sections,
        warper_grid=warper_grid,
        warper_pivot_deg=warper_pivot_deg,
        warper_space=warper_space,
        palette_count=palette_count,
        histogram_bins=histogram_bins,
        detail=detail,
        include_visual_payload=False,
        raw_highlight_mode=raw_highlight_mode,
    )


@mcp.tool()
def compare_image_colors(
    reference_path: str,
    target_path: str,
    sections: list[str] | None = None,
    only_delta: bool = True,
    detail: str = "compact",
    max_dim: int = 0,
    warper_grid: int = 6,
    warper_pivot_deg: float = 0.0,
    warper_space: str = "hsv",
    palette_count: int = 6,
    raw_highlight_mode: str = "blend",
) -> dict[str, Any]:
    """Compare a target image against a reference image and return objective Delta (target - reference).

    Args:
        reference_path: Path to the reference image or camera RAW file.
        target_path: Path to the target image or camera RAW file being evaluated.
        sections: Optional subset of ["scopes", "warper", "histogram", "palette"]. Omit for all.
        only_delta: If True (default), returns compact summaries + delta only (saves ~85% tokens).
        detail: "compact" (default, filters tiny hue sector noise) or "standard".
        max_dim: Max edge resolution for sampling (default 0 preserves full native pixels).
        warper_grid: Color Warper grid resolution (default 6).
        warper_pivot_deg: Color Warper pivot angle in degrees.
        warper_space: Color Warper coordinate space ("hsv" or "oklab").
        palette_count: Number of dominant colors per image.
        raw_highlight_mode: Camera RAW highlight recovery ("blend", "reconstruct", "clip", "ignore").
    """
    return compare_images(
        reference_path,
        target_path,
        max_dim=max_dim,
        sections=sections,
        warper_grid=warper_grid,
        warper_pivot_deg=warper_pivot_deg,
        warper_space=warper_space,
        palette_count=palette_count,
        only_delta=only_delta,
        detail=detail,
        include_visual_payload=False,
        raw_highlight_mode=raw_highlight_mode,
    )


@mcp.tool()
def generate_color_report_html(
    image_path: str,
    output_html_path: str,
    target_image_path: str | None = None,
    warper_grid: int = 6,
    warper_pivot_deg: float = 0.0,
    warper_space: str = "hsv",
    palette_count: int = 6,
) -> dict[str, Any]:
    """Generate a self-contained interactive HTML visualization report for human inspection.

    Includes Luma Waveform, RGB Parade, Vectorscope, CIE 1931 Chromaticity,
    Color Warper 6x6 Chroma-Luma dual planes + Spiderweb, 256-bin Histogram,
    9-Zone luminance breakdown, and MMCQ Palette swatches.

    Args:
        image_path: Primary image path (or reference image if target_image_path is provided).
        output_html_path: Output path for the .html report file.
        target_image_path: Optional second image path for side-by-side comparison mode.
        warper_grid: Color Warper grid size (default 6).
        warper_pivot_deg: Color Warper pivot angle in degrees.
        warper_space: "hsv" or "oklab".
        palette_count: Dominant colors count.
    """
    if target_image_path:
        return build_html_report_for_comparison(
            image_path,
            target_image_path,
            output_html_path,
            warper_grid=warper_grid,
            warper_pivot_deg=warper_pivot_deg,
            warper_space=warper_space,
            palette_count=palette_count,
        )
    return build_html_report_for_image(
        image_path,
        output_html_path,
        warper_grid=warper_grid,
        warper_pivot_deg=warper_pivot_deg,
        warper_space=warper_space,
        palette_count=palette_count,
    )


@mcp.tool()
def render_ffmpeg_scopes_png(
    image_path: str,
    output_png_path: str,
    tile_width: int = 640,
    tile_height: int = 360,
) -> dict[str, str]:
    """Render a 2x2 quad DaVinci-style scopes monitor PNG using FFmpeg.

    Args:
        image_path: Input image path.
        output_png_path: Output PNG path.
        tile_width: Width of each quadrant tile (default 640).
        tile_height: Height of each quadrant tile (default 360).
    """
    return render_ffmpeg_scopes(
        image_path,
        output_png_path,
        tile_width=tile_width,
        tile_height=tile_height,
    )


@mcp.tool()
def grade_image_nodes(
    image_path: str,
    output_path: str,
    nodes: list[dict[str, Any]],
    working_space: str = "srgb_display",
    output_space: str = "srgb_display",
    lut_input_space: str = "srgb_display",
    post_effects: dict[str, Any] | None = None,
    output_cube_path: str | None = None,
    lut_size: int = 33,
    lut_title: str = "AI Color Scope Grade",
    quality: int = 95,
    bit_depth: int | None = None,
    raw_highlight_mode: str = "blend",
) -> dict[str, Any]:
    """Apply a DaVinci-native grading node chain to a raster or RAW image and optionally bake a .cube 3D LUT.

    Color working spaces (`working_space`, `output_space`, `lut_input_space`):
    - `"srgb_display"`: Display-referred sRGB gamma (unclipped intermediate float32)
    - `"display_p3"`: Wide-gamut Display P3 (D65) output/working space
    - `"linear_srgb"`: Scene-linear Rec.709/sRGB primaries (unclipped wide-gamut values preserved)
    - `"aces_ap0"`: Academy ACES2065-1 AP0 linear (full camera sensor wide gamut)
    - `"dwg_intermediate"`: DaVinci Wide Gamut / DaVinci Intermediate log curve
    - `"acescct"`: Academy ACES AP1 / ACEScct log curve

    Supported node types in `nodes` (recommended order: wb -> tone/soft_clip -> subtractive/hue/hsl -> qualifier):
    - `wb`: {"type": "wb", "temp_shift": -100..100, "tint_shift": -100..100} (or rg_gain/bg_gain)
    - `primaries`: [Tone] OCIO GradingPrimary (style="video"|"lin"|"log", exposure, contrast, pivot, saturation, lift, gamma, gain, offset)
    - `rgb_curves`: [Tone] OCIO B-Spline curves (style, master/red/green/blue as [[x,y], ...] in 0..1)
    - `grading_tone`: [Tone] OCIO HDR zones (`blacks`, `shadows`, `midtones`, `highlights`, `whites`, `scontrast`)
    - `soft_clip`: [Tone Bounds] C1 highlight roll-off & shadow toe (`high_knee`, `high_ceil`, `highlight_desat`, `low_knee`, `low_floor`, `tone_mapper`: `"aces2"`)
    - `subtractive`: [Color] Beer-Lambert optical density & CMY/printer-point filtration (`density`, `cyan`, `magenta`, `yellow`, `printer_points`, `preserve_luma`)
    - `hue_curves`: [Color] OCIO 8 Hue Curves (hue_hue: [[deg, delta_deg]], hue_sat/hue_lum: [[deg, scale]], lum_sat/sat_sat/lum_lum/sat_lum: [[x,y]])
    - `hsl`: [Color] Lightroom 8-band HSL (red/orange/yellow/green/aqua/blue/purple/magenta -> {"hue": -100..100, "sat": -100..100, "lum": -100..100})
    - `rgb_mixer`: [Color] {"type": "rgb_mixer", "matrix": [[3x3]]}
    - `qualifier`: [Local] Pixel-level HSL/Luma mask (hue_center, hue_width, hue_feather, sat_min/max, luma_min/max, invert, nodes: [...])

    `post_effects` (applied uniformly in final display space; skipped when baking .cube):
    - `vignette`: {"amount": -0.3, "midpoint": 0.5, "feather": 0.5}
    - `film_grain`: {"amount": 0.08, "size": 1.5, "seed": 42}

    `raw_highlight_mode` (camera RAW only): `"blend"` (default), `"reconstruct"` (wavelet LCH recovery), `"clip"`, `"ignore"`.
    """
    res = grade_image(
        image_path,
        output_path,
        nodes,
        working_space=working_space,
        output_space=output_space,
        post_effects=post_effects,
        quality=quality,
        bit_depth=bit_depth,
        raw_highlight_mode=raw_highlight_mode,
    )
    if output_cube_path:
        res["cube_lut"] = export_cube_lut(
            output_cube_path,
            nodes,
            size=lut_size,
            title=lut_title,
            working_space=working_space,
            input_space=lut_input_space,
            output_space=output_space,
            post_effects=post_effects,
        )
    return res


@mcp.tool()
def export_cube_lut_file(
    output_cube_path: str,
    nodes: list[dict[str, Any]],
    size: int = 33,
    title: str = "AI Color Scope Grade",
    working_space: str = "srgb_display",
    input_space: str = "srgb_display",
    output_space: str = "srgb_display",
) -> dict[str, Any]:
    """Bake any per-pixel grading node chain into a standard .cube 3D LUT with explicit space metadata."""
    return export_cube_lut(
        output_cube_path,
        nodes,
        size=size,
        title=title,
        working_space=working_space,
        input_space=input_space,
        output_space=output_space,
    )


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
