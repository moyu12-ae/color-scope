"""Tests for AI Color Scope engine, CLI, HTML visualizer, and FFmpeg renderer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from ai_color_analyzer import analyze_image, compare_images
from ai_color_analyzer.cli import main as cli_main
from ai_color_analyzer.renderer import render_ffmpeg_scopes
from ai_color_analyzer.visualizer import (
    build_html_report_for_comparison,
    build_html_report_for_image,
)


def _make_synthetic_image(path: Path, kind: str = "gradient") -> Path:
    h, w = 180, 240
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    if kind == "gradient":
        # Rich test image: warm skin/orange highlights, teal shadows, neutral midtones
        x = np.linspace(0.0, 1.0, w)[None, :]
        y = np.linspace(0.0, 1.0, h)[:, None]
        # Top bright warm, bottom dark teal-blue
        r = np.clip((1.0 - y) * 235 + x * 20, 0, 255)
        g = np.clip((1.0 - y) * 165 + y * 75, 0, 255)
        b = np.clip(y * 160 + (1.0 - x) * 65, 0, 255)
        arr[..., 0] = r.astype(np.uint8)
        arr[..., 1] = g.astype(np.uint8)
        arr[..., 2] = b.astype(np.uint8)
    elif kind == "warm_shift":
        x = np.linspace(0.0, 1.0, w)[None, :]
        y = np.linspace(0.0, 1.0, h)[:, None]
        r = np.clip((1.0 - y) * 245 + 10, 0, 255)
        g = np.clip((1.0 - y) * 175 + y * 50, 0, 255)
        b = np.clip(y * 100 + (1.0 - x) * 40, 0, 255)
        arr[..., 0] = r.astype(np.uint8)
        arr[..., 1] = g.astype(np.uint8)
        arr[..., 2] = b.astype(np.uint8)
    elif kind == "red":
        arr[..., 0] = 255
    Image.fromarray(arr, mode="RGB").save(path)
    return path


def test_single_image_full_analysis(tmp_path: Path) -> None:
    img_path = _make_synthetic_image(tmp_path / "test_grad.png", "gradient")
    res = analyze_image(img_path, warper_pivot_deg=-23.98)

    assert res["mode"] == "objective_measurement_only"
    assert res["image_meta"]["original_resolution"] == [240, 180]

    # Scopes
    scopes = res["scopes"]
    wf = scopes["luma_waveform"]
    assert 0.0 <= wf["mean_ire"] <= 100.0
    assert len(wf["spatial_horizontal_profile"]) == 8

    parade = scopes["rgb_parade"]
    assert "lift_shadows_0_25" in parade
    assert "gamma_midtones_25_75" in parade
    assert "gain_highlights_75_100" in parade
    assert "channel_bounds" in parade
    for ch in ("r", "g", "b"):
        cb = parade["channel_bounds"][ch]
        assert 0.0 <= cb["min"] <= cb["p01"] <= cb["p99"] <= cb["p99_9"] <= cb["max"] <= 100.0

    vec = scopes["vectorscope"]
    assert len(vec["hue_sectors_12"]) == 12
    assert "skin_tone_line" in vec

    cie = scopes["cie_chromaticity"]
    assert 1000.0 <= cie["estimated_cct_kelvin"] <= 25000.0

    # Color Warper 6x6
    warper = res["color_warper"]
    assert warper["grid_size"] == 6
    assert warper["pivot_angle_deg"] == -23.98
    grid_a = warper["chroma_luma_plane_a"]["density_grid_pct"]
    assert len(grid_a) == 6 and len(grid_a[0]) == 6
    assert abs(sum(sum(row) for row in grid_a) - 100.0) < 0.5
    assert len(warper["hue_saturation_spiderweb"]["density_matrix_pct"]) == 12

    # Histogram
    hist = res["histogram"]
    assert hist["bin_count"] == 16
    assert len(hist["luma"]["bins_pct"]) == 16

    # Palette & 9-Zone
    pt = res["palette_and_tone"]
    assert len(pt["dominant_colors"]) == 6
    assert len(pt["tone_and_zones"]["zones_9"]) == 9
    assert pt["tone_and_zones"]["tone_key"] in {"high", "mid", "low", "full"}
    assert pt["tone_and_zones"]["tone_range"] in {"long", "medium", "short"}
    assert 0.0 <= pt["harmony"]["overall_score"] <= 100.0


def test_oklab_warper_and_section_filtering(tmp_path: Path) -> None:
    img_path = _make_synthetic_image(tmp_path / "red.png", "red")
    res = analyze_image(
        img_path,
        sections=["scopes", "warper"],
        warper_space="oklab",
        warper_grid=6,
    )
    assert "scopes" in res and "color_warper" in res
    assert "histogram" not in res and "palette_and_tone" not in res
    assert res["color_warper"]["color_space"] == "oklab"
    assert res["scopes"]["vectorscope"]["hue_sectors_12"][0]["pixel_pct"] > 95.0


def test_compare_images_delta(tmp_path: Path) -> None:
    ref = _make_synthetic_image(tmp_path / "ref.png", "gradient")
    tgt = _make_synthetic_image(tmp_path / "tgt.png", "warm_shift")
    # Default only_delta=True omits full reference/target payloads
    cmp_res = compare_images(ref, tgt)
    assert "reference_summary" in cmp_res and "target_summary" in cmp_res
    assert "reference" not in cmp_res and "target" not in cmp_res
    delta = cmp_res["delta_target_minus_reference"]
    assert "scopes_delta" in delta
    assert "color_warper_delta" in delta
    assert "tone_and_zones_delta" in delta
    # Target has reduced blue vs ref => negative B-G delta or warmer CCT (lower Kelvin)
    assert delta["scopes_delta"]["cie_chromaticity"]["cct_kelvin_diff"] < 0

    # Full mode still works when requested
    full_res = compare_images(ref, tgt, only_delta=False)
    assert "reference" in full_res and "target" in full_res


def test_compact_single_image_mode(tmp_path: Path) -> None:
    img_path = _make_synthetic_image(tmp_path / "compact.png", "gradient")
    std_res = analyze_image(img_path, detail="standard")
    cmp_res = analyze_image(img_path, detail="compact")
    assert "density_grid_pct" not in cmp_res["color_warper"]["chroma_luma_plane_a"]
    assert "luma_trajectory" in cmp_res["color_warper"]["chroma_luma_plane_a"]
    std_traj_pt = std_res["color_warper"]["chroma_luma_plane_a"]["luma_trajectory"][0]
    traj_pt = cmp_res["color_warper"]["chroma_luma_plane_a"]["luma_trajectory"][0]
    assert set(traj_pt.keys()) == set(std_traj_pt.keys())
    assert "bins_pct" not in cmp_res["histogram"]["luma"]
    assert len(cmp_res["palette_and_tone"]["tone_and_zones"]["zones_9"]) == 9
    std_swatch = std_res["palette_and_tone"]["dominant_colors"][0]
    cmp_swatch = cmp_res["palette_and_tone"]["dominant_colors"][0]
    assert set(cmp_swatch.keys()).issubset(set(std_swatch.keys()))
    assert {"rank", "hex", "ratio_pct", "hsb", "cielab"}.issubset(set(cmp_swatch.keys()))
    assert len(json.dumps(cmp_res)) < len(json.dumps(std_res)) * 0.70


def test_html_visual_reports(tmp_path: Path) -> None:
    ref = _make_synthetic_image(tmp_path / "ref.png", "gradient")
    tgt = _make_synthetic_image(tmp_path / "tgt.png", "warm_shift")

    single_html = tmp_path / "single.html"
    r1 = build_html_report_for_image(ref, single_html)
    assert Path(r1["html_report"]).exists()
    content1 = single_html.read_text(encoding="utf-8")
    assert "cv-warper-a" in content1 and "cv-vectorscope" in content1

    cmp_html = tmp_path / "compare.html"
    r2 = build_html_report_for_comparison(ref, tgt, cmp_html)
    assert Path(r2["html_report"]).exists()
    content2 = cmp_html.read_text(encoding="utf-8")
    assert "delta_target_minus_reference" in content2


def test_cli_and_ffmpeg_renderer(tmp_path: Path) -> None:
    img_path = _make_synthetic_image(tmp_path / "cli_test.png", "gradient")
    out_json = tmp_path / "out.json"
    rc = cli_main(["analyze", str(img_path), "--format", "compact-json", "--out", str(out_json)])
    assert rc == 0
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert "scopes" in parsed

    out_png = tmp_path / "quad.png"
    ren = render_ffmpeg_scopes(img_path, out_png, tile_width=320, tile_height=180)
    assert Path(ren["output"]).exists()
    with Image.open(out_png) as quad:
        assert quad.size == (640, 360)


def test_palette_sum_100_and_zone_alignment(tmp_path: Path) -> None:
    grad = _make_synthetic_image(tmp_path / "palette_check.png", "gradient")
    res = analyze_image(grad, palette_count=6)
    dom = res["palette_and_tone"]["dominant_colors"]
    assert round(sum(c["ratio_pct"] for c in dom), 2) == 100.0
    zones = res["palette_and_tone"]["tone_and_zones"]["zones_9"]
    assert round(sum(z["pixel_pct"] for z in zones), 2) == 100.0

    # Verify 18% linear gray (~118 sRGB = 46.3%) maps cleanly into Zone V (Middle Gray 18%)
    mid_gray_path = tmp_path / "midgray18.png"
    Image.fromarray(np.full((64, 64, 3), 118, dtype=np.uint8), mode="RGB").save(mid_gray_path)
    mid_res = analyze_image(mid_gray_path, sections=["palette"])
    tz = mid_res["palette_and_tone"]["tone_and_zones"]
    assert tz["dominant_zone"] == 5
    assert "Zone V (Middle Gray 18%" in tz["zones_9"][5]["zone"]


def test_area_weighted_harmony_and_full_res_default(tmp_path: Path) -> None:
    from ai_color_analyzer.palette import analyze_palette_harmony

    # Full-res default (max_dim=0) must not downsample a 1400x1100 image
    hi_path = tmp_path / "hires.png"
    arr = np.full((1100, 1400, 3), 60, dtype=np.uint8)
    arr[10:20, 10:20] = 250
    Image.fromarray(arr, mode="RGB").save(hi_path)
    res = analyze_image(hi_path, sections=["scopes"])
    assert res["image_meta"]["original_resolution"] == [1400, 1100]
    assert res["image_meta"]["analyzed_resolution"] == [1400, 1100]

    # Verify area weighting: 95% low-sat swatch vs 5% high-sat swatch -> weighted sat mean stays low
    harmony = analyze_palette_harmony(
        [
            {"ratio_pct": 95.0, "hsb": [35.0, 20.0, 50.0]},
            {"ratio_pct": 5.0, "hsb": [210.0, 90.0, 80.0]},
        ]
    )
    assert harmony["weighting"] == "area_pct"
    assert harmony["saturation_mean_pct"] < 26.0


def test_raw_pipeline_mocked(tmp_path: Path, monkeypatch) -> None:
    import rawpy
    from ai_color_analyzer.grader import grade_image

    dummy_raw = tmp_path / "sample.dng"
    dummy_raw.write_bytes(b"MOCK_DNG")

    class _FakeRaw:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def postprocess(self, **kwargs):
            assert kwargs.get("output_bps") == 16
            assert kwargs.get("no_auto_bright") is True
            # Return synthetic 16-bit linear sRGB gradient
            grad = np.linspace(1000, 45000, 80 * 100 * 3, dtype=np.uint16).reshape(80, 100, 3)
            return grad

    monkeypatch.setattr(rawpy, "imread", lambda _p: _FakeRaw())
    res = analyze_image(dummy_raw, sections=["scopes", "palette"])
    assert res["image_meta"]["is_raw"] is True
    assert res["image_meta"]["bit_depth"] == 16
    assert res["image_meta"]["original_resolution"] == [100, 80]

    out_jpg = tmp_path / "graded_from_raw.jpg"
    gr = grade_image(
        dummy_raw,
        out_jpg,
        [{"type": "wb", "temp_shift": 12.0}],
        working_space="linear_srgb",
    )
    assert gr["is_raw"] is True
    assert gr["working_space"] == "linear_srgb"
    assert out_jpg.exists()


def test_raw_reconstruct_mode_and_cie_stats_mocked(tmp_path: Path, monkeypatch) -> None:
    import rawpy
    from ai_color_analyzer.grader import grade_image

    dummy_raw = tmp_path / "bright_clip.dng"
    dummy_raw.write_bytes(b"MOCK_DNG_REC")

    class _FakeRecRaw:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def postprocess(self, **kwargs):
            assert kwargs.get("output_bps") == 16
            assert kwargs.get("no_auto_bright") is True
            assert kwargs.get("highlight_mode") == rawpy.HighlightMode.ReconstructDefault
            return np.full((60, 80, 3), 58000, dtype=np.uint16)

    monkeypatch.setattr(rawpy, "imread", lambda _p: _FakeRecRaw())
    res = analyze_image(dummy_raw, sections=["scopes"], raw_highlight_mode="reconstruct")
    meta = res["image_meta"]
    assert meta["raw_highlight_mode"] == "reconstruct"
    assert abs(meta["raw_peak_linear"] - (58000.0 / 65535.0)) < 1e-3
    assert len(meta["raw_cie1931_xy"]) == 2

    out_tiff = tmp_path / "recovered_p3.tiff"
    gr = grade_image(
        dummy_raw,
        out_tiff,
        [{"type": "soft_clip", "tone_mapper": "aces2", "high_knee": 0.65, "high_ceil": 0.88}],
        working_space="acescct",
        output_space="display_p3",
        raw_highlight_mode="reconstruct",
    )
    assert gr["raw_highlight_mode"] == "reconstruct"
    assert gr["icc_embedded"] is True
    assert gr["bit_depth"] == 16
    assert analyze_image(out_tiff, sections=["scopes"])["scopes"]["luma_waveform"]["max_ire"] <= 89.0
