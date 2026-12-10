"""Headless CLI entry point for AI Color Analyzer (`color-scope`)."""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path
from typing import Any

from .analyzer import ALL_SECTIONS, analyze_image, compare_images
from .grader import export_cube_lut, grade_image
from .renderer import render_ffmpeg_scopes
from .visualizer import (
    build_html_report_for_comparison,
    build_html_report_for_image,
)


def _parse_sections(raw: str | None) -> list[str] | None:
    if not raw or raw.strip().lower() == "all":
        return None
    parts = [p.strip().lower() for p in raw.split(",") if p.strip()]
    invalid = [p for p in parts if p not in ALL_SECTIONS]
    if invalid:
        raise ValueError(f"Unknown sections: {invalid}. Valid options: {list(ALL_SECTIONS)} or 'all'")
    return parts


def _format_markdown_summary(data: dict[str, Any]) -> str:
    """Render concise Markdown summary for human/AI quick reading."""
    if "delta_target_minus_reference" in data:
        d = data["delta_target_minus_reference"]
        ref_name = (
            data["reference"]["image_meta"]["file_name"]
            if "reference" in data
            else data["reference_summary"]["file_name"]
        )
        tgt_name = (
            data["target"]["image_meta"]["file_name"]
            if "target" in data
            else data["target_summary"]["file_name"]
        )
        lines = [
            "# Objective Color Comparison (Target − Reference)",
            f"- Reference: `{ref_name}`",
            f"- Target: `{tgt_name}`",
        ]
        if "scopes_delta" in d:
            sd = d["scopes_delta"]
            lines += [
                "## Scopes Delta",
                f"- Mean Luma: `{sd['luma_waveform']['mean_ire_diff']:+.2f} IRE` | Dynamic Range: `{sd['luma_waveform']['dynamic_range_diff']:+.2f} IRE`",
                f"- CIE CCT: `{sd['cie_chromaticity']['cct_kelvin_diff']:+.1f} K` | Duv: `{sd['cie_chromaticity']['duv_tint_diff']:+.5f}`",
                f"- Vectorscope Mean Saturation: `{sd['vectorscope']['mean_saturation_diff']:+.2f}%`",
            ]
        return "\n".join(lines)

    meta = data["image_meta"]
    lines = [
        f"# Objective Color Analysis: `{meta['file_name']}`",
        f"- Resolution: `{meta['original_resolution'][0]}x{meta['original_resolution'][1]}` (analyzed `{meta['analyzed_resolution'][0]}x{meta['analyzed_resolution'][1]}`)",
    ]
    if "scopes" in data:
        wf = data["scopes"]["luma_waveform"]
        cie = data["scopes"]["cie_chromaticity"]
        vec = data["scopes"]["vectorscope"]
        lines += [
            "## DaVinci Scopes",
            f"- Luma Waveform: mean `{wf['mean_ire']} IRE`, median `{wf['percentiles_ire']['p50_median']} IRE`, DR `{wf['dynamic_range_p99_p01']} IRE`",
            f"- CIE 1931 xy: `{cie['cie1931_xy_weighted_mean']}` | CCT `{cie['estimated_cct_kelvin']} K` | Duv `{cie['duv_tint']}`",
            f"- Vectorscope: mean sat `{vec['saturation_stats']['mean']}%`, neutral `{vec['neutral_achromatic_pct_s_le_5']}%`, skin-line `{vec['skin_tone_line']['pixel_pct']}%`",
        ]
    if "palette_and_tone" in data:
        tz = data["palette_and_tone"]["tone_and_zones"]
        harm = data["palette_and_tone"]["harmony"]
        swatches = ", ".join(f"{c['hex']}({c['ratio_pct']}%)" for c in data["palette_and_tone"]["dominant_colors"])
        lines += [
            "## Tone & Palette",
            f"- Tone: `{tz['tone_key']} / {tz['tone_range']}` (dominant Zone `{tz['dominant_zone']}`)",
            f"- Harmony: `{harm['harmony_type']}` (score `{harm['overall_score']}`)",
            f"- Dominant Colors: {swatches}",
        ]
    return "\n".join(lines)


def _add_common_analysis_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-dim", type=int, default=0, help="Max edge resolution for sampling (default: 0 = native full-res)")
    parser.add_argument("--sections", type=str, default="all", help="Comma-separated: scopes,warper,histogram,palette or all")
    parser.add_argument("--detail", choices=["standard", "compact"], default="standard", help="Compact omits large 2D/bin arrays to save tokens")
    parser.add_argument("--warper-grid", type=int, default=6, help="Color Warper grid size (default: 6)")
    parser.add_argument("--warper-pivot", type=float, default=0.0, help="Color Warper pivot angle in degrees")
    parser.add_argument("--warper-space", choices=["hsv", "oklab"], default="hsv", help="Color Warper space")
    parser.add_argument("--palette-count", type=int, default=6, help="Number of dominant colors to extract")
    parser.add_argument("--histogram-bins", type=int, default=16, help="Histogram bin count for AI JSON")
    parser.add_argument(
        "--raw-highlight",
        choices=["blend", "reconstruct", "clip", "ignore"],
        default="blend",
        help="LibRaw highlight recovery mode (blend=smooth neutral roll-off, reconstruct=wavelet highlight recovery)",
    )


def _emit_formatted(data: dict[str, Any], fmt: str, out_path: str | None) -> None:
    if fmt == "markdown":
        output_text = _format_markdown_summary(data)
    elif fmt == "compact-json":
        output_text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    else:
        output_text = json.dumps(data, ensure_ascii=False, indent=2)

    if out_path:
        Path(out_path).write_text(output_text, encoding="utf-8")
    else:
        print(output_text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="color-scope",
        description="Headless AI-optimized objective color science & DaVinci-style scopes analyzer.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. analyze
    p_an = sub.add_parser("analyze", help="Analyze a single image and output objective measurements.")
    p_an.add_argument("image", help="Path to the image file")
    _add_common_analysis_args(p_an)
    p_an.add_argument("--format", choices=["json", "compact-json", "markdown"], default="json")
    p_an.add_argument("--out", help="Optional output file path")

    # 2. compare
    p_cmp = sub.add_parser("compare", help="Compare target image against reference image (objective delta).")
    p_cmp.add_argument("reference", help="Path to reference image")
    p_cmp.add_argument("target", help="Path to target image")
    _add_common_analysis_args(p_cmp)
    p_cmp.add_argument("--full", action="store_true", help="Include full reference and target payloads instead of summaries + delta only")
    p_cmp.add_argument("--format", choices=["json", "compact-json", "markdown"], default="json")
    p_cmp.add_argument("--out", help="Optional output file path")

    # 3. report (interactive HTML visualizer)
    p_rep = sub.add_parser("report", help="Generate self-contained interactive HTML visualization report.")
    p_rep.add_argument("image", help="Primary image path (or reference image if --target is set)")
    p_rep.add_argument("--target", help="Optional target image path for dual-image comparison report")
    p_rep.add_argument("--out", "-o", default="color_report.html", help="Output HTML path")
    p_rep.add_argument("--open", action="store_true", help="Open the HTML report in default browser")
    p_rep.add_argument("--max-dim", type=int, default=0)
    p_rep.add_argument("--warper-grid", type=int, default=6)
    p_rep.add_argument("--warper-pivot", type=float, default=0.0)
    p_rep.add_argument("--warper-space", choices=["hsv", "oklab"], default="hsv")
    p_rep.add_argument("--palette-count", type=int, default=6)

    # 4. render-scopes (FFmpeg 2x2 quad PNG)
    p_ren = sub.add_parser("render-scopes", help="Render 2x2 DaVinci-style PNG scopes using FFmpeg.")
    p_ren.add_argument("image", help="Input image path")
    p_ren.add_argument("--out", "-o", default="scopes_quad.png", help="Output PNG path")
    p_ren.add_argument("--width", type=int, default=640, help="Tile width")
    p_ren.add_argument("--height", type=int, default=360, help="Tile height")

    # 5. grade (render image + optional .cube LUT)
    p_gr = sub.add_parser("grade", help="Apply DaVinci-native grading node chain JSON and render image (and optional .cube LUT).")
    p_gr.add_argument("image", help="Input raster or camera RAW image path")
    p_gr.add_argument("--spec", "-s", required=True, help="JSON file with {\"nodes\": [...], \"post_effects\": {...}}")
    p_gr.add_argument("--out", "-o", required=True, help="Output graded image path")
    p_gr.add_argument("--working-space", choices=["srgb_display", "display_p3", "linear_srgb", "dwg_intermediate", "acescct", "aces_ap0"], default="srgb_display")
    p_gr.add_argument("--output-space", choices=["srgb_display", "display_p3", "linear_srgb", "dwg_intermediate", "acescct", "aces_ap0"], default="srgb_display")
    p_gr.add_argument("--bit-depth", type=int, choices=[8, 16], default=None, help="Output bit depth (default: 16 for TIFF, 8 otherwise)")
    p_gr.add_argument(
        "--raw-highlight",
        choices=["blend", "reconstruct", "clip", "ignore"],
        default="blend",
        help="LibRaw highlight recovery mode (default: blend; reconstruct=wavelet recovery)",
    )
    p_gr.add_argument("--cube", help="Optional output .cube 3D LUT path")
    p_gr.add_argument("--lut-size", type=int, default=33, help="3D LUT lattice size (default: 33)")
    p_gr.add_argument("--lut-input-space", choices=["srgb_display", "display_p3", "linear_srgb", "dwg_intermediate", "acescct", "aces_ap0"], default="srgb_display")
    p_gr.add_argument("--quality", type=int, default=95, help="JPEG/WEBP quality (default: 95)")

    # 6. export-lut (bake .cube LUT only)
    p_lut = sub.add_parser("export-lut", help="Bake a grading node chain JSON into a standard .cube 3D LUT.")
    p_lut.add_argument("--spec", "-s", required=True, help="JSON file with {\"nodes\": [...]}")
    p_lut.add_argument("--out", "-o", required=True, help="Output .cube file path")
    p_lut.add_argument("--size", type=int, default=33, help="3D LUT lattice size (default: 33)")
    p_lut.add_argument("--title", default="AI Color Scope Grade", help="LUT title")
    p_lut.add_argument("--working-space", choices=["srgb_display", "display_p3", "linear_srgb", "dwg_intermediate", "acescct", "aces_ap0"], default="srgb_display")
    p_lut.add_argument("--input-space", choices=["srgb_display", "display_p3", "linear_srgb", "dwg_intermediate", "acescct", "aces_ap0"], default="srgb_display")
    p_lut.add_argument("--output-space", choices=["srgb_display", "display_p3", "linear_srgb", "dwg_intermediate", "acescct", "aces_ap0"], default="srgb_display")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "analyze":
        data = analyze_image(
            args.image,
            max_dim=args.max_dim,
            sections=_parse_sections(args.sections),
            warper_grid=args.warper_grid,
            warper_pivot_deg=args.warper_pivot,
            warper_space=args.warper_space,
            palette_count=args.palette_count,
            histogram_bins=args.histogram_bins,
            detail=args.detail,
            raw_highlight_mode=args.raw_highlight,
        )
        _emit_formatted(data, args.format, args.out)
        return 0

    if args.command == "compare":
        data = compare_images(
            args.reference,
            args.target,
            max_dim=args.max_dim,
            sections=_parse_sections(args.sections),
            warper_grid=args.warper_grid,
            warper_pivot_deg=args.warper_pivot,
            warper_space=args.warper_space,
            palette_count=args.palette_count,
            histogram_bins=args.histogram_bins,
            only_delta=not args.full,
            detail=args.detail,
            raw_highlight_mode=args.raw_highlight,
        )
        _emit_formatted(data, args.format, args.out)
        return 0

    if args.command == "report":
        if args.target:
            res = build_html_report_for_comparison(
                args.image,
                args.target,
                args.out,
                max_dim=args.max_dim,
                warper_grid=args.warper_grid,
                warper_pivot_deg=args.warper_pivot,
                warper_space=args.warper_space,
                palette_count=args.palette_count,
            )
        else:
            res = build_html_report_for_image(
                args.image,
                args.out,
                max_dim=args.max_dim,
                warper_grid=args.warper_grid,
                warper_pivot_deg=args.warper_pivot,
                warper_space=args.warper_space,
                palette_count=args.palette_count,
            )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if args.open:
            webbrowser.open(Path(res["html_report"]).as_uri())
        return 0

    if args.command == "render-scopes":
        res = render_ffmpeg_scopes(args.image, args.out, tile_width=args.width, tile_height=args.height)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "grade":
        spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
        nodes = spec if isinstance(spec, list) else spec.get("nodes", [])
        post_effects = None if isinstance(spec, list) else spec.get("post_effects")
        res = grade_image(
            args.image,
            args.out,
            nodes,
            working_space=args.working_space,
            output_space=args.output_space,
            post_effects=post_effects,
            quality=args.quality,
            bit_depth=args.bit_depth,
            raw_highlight_mode=args.raw_highlight,
        )
        if args.cube:
            res["cube_lut"] = export_cube_lut(
                args.cube,
                nodes,
                size=args.lut_size,
                working_space=args.working_space,
                input_space=args.lut_input_space,
                output_space=args.output_space,
                post_effects=post_effects,
            )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "export-lut":
        spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
        nodes = spec if isinstance(spec, list) else spec.get("nodes", [])
        post_effects = None if isinstance(spec, list) else spec.get("post_effects")
        res = export_cube_lut(
            args.out,
            nodes,
            size=args.size,
            title=args.title,
            working_space=args.working_space,
            input_space=args.input_space,
            output_space=args.output_space,
            post_effects=post_effects,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
