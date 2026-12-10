"""Unit and parity tests for DaVinci-native grader and .cube 3D LUT baker."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import PyOpenColorIO as OCIO
from PIL import Image

from ai_color_analyzer import analyze_image, export_cube_lut, grade_image
from ai_color_analyzer.cli import main as cli_main


def _make_sample_image(path: Path) -> Path:
    h, w = 120, 160
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    x = np.linspace(0.0, 1.0, w)[None, :]
    y = np.linspace(0.0, 1.0, h)[:, None]
    # Left half: cool blue-cyan sky/window; right half: warm orange wood + bright lamp spot
    arr[..., 0] = np.clip(x * 220 + (1 - y) * 35, 0, 255).astype(np.uint8)
    arr[..., 1] = np.clip((1 - y) * 150 + x * 60, 0, 255).astype(np.uint8)
    arr[..., 2] = np.clip((1 - x) * 230 + (1 - y) * 25, 0, 255).astype(np.uint8)
    # Bright specular lamp patch at top-right (255, 255, 255)
    arr[10:25, 120:145] = [255, 255, 255]
    Image.fromarray(arr, mode="RGB").save(path)
    return path


def test_highlight_rolloff_and_scopes_ceiling(tmp_path: Path) -> None:
    src = _make_sample_image(tmp_path / "src.png")
    out = tmp_path / "rolled.png"

    nodes = [
        {
            "type": "rgb_curves",
            "style": "video",
            "master": [[0.0, 0.06], [0.25, 0.27], [0.6, 0.58], [0.85, 0.74], [1.0, 0.78]],
        }
    ]
    res = grade_image(src, out, nodes)
    assert Path(res["output"]).exists()

    an = analyze_image(out, sections=["scopes"])
    wf = an["scopes"]["luma_waveform"]
    assert wf["min_ire"] >= 5.0
    assert wf["max_ire"] <= 80.5
    assert wf["percentiles_ire"]["p99_9"] <= 80.5


def test_full_node_chain_and_cube_parity(tmp_path: Path) -> None:
    src = _make_sample_image(tmp_path / "src.png")
    graded_png = tmp_path / "graded.png"
    cube_path = tmp_path / "grade.cube"

    nodes = [
        {"type": "wb", "temp_shift": 18.0, "tint_shift": -4.0},
        {
            "type": "primaries",
            "style": "video",
            "exposure": 0.15,
            "contrast": 1.08,
            "saturation": 0.95,
            "lift": [0.01, 0.015, 0.02, 0.02],
            "gamma": [1.02, 1.0, 0.95, 1.0],
            "gain": [1.02, 1.0, 0.92, 0.92],
        },
        {
            "type": "hsl",
            "blue": {"hue": -45, "sat": -15, "lum": -5},
            "orange": {"hue": 12, "sat": 20, "lum": 4},
        },
        {
            "type": "hue_curves",
            "style": "video",
            "hue_sat": [[180, 1.15], [300, 0.6]],
            "lum_sat": [[0.0, 0.75], [0.5, 1.0], [1.0, 0.7]],
        },
        {
            "type": "qualifier",
            "hue_center": 200.0,
            "hue_width": 50.0,
            "hue_feather": 20.0,
            "nodes": [{"type": "primaries", "style": "video", "saturation": 0.85}],
        },
        {
            "type": "rgb_mixer",
            "matrix": [[0.98, 0.02, 0.0], [0.0, 1.0, 0.0], [0.0, 0.02, 0.98]],
        },
    ]

    grade_image(src, graded_png, nodes)
    lut_info = export_cube_lut(cube_path, nodes, size=33, title="Test Grade")
    assert Path(lut_info["cube_path"]).exists()
    assert lut_info["entries"] == 33**3

    # Apply the baked .cube to src using OCIO FileTransform and verify parity with direct render
    with Image.open(src) as im_src, Image.open(graded_png) as im_dir:
        arr_src = (np.asarray(im_src.convert("RGB"), dtype=np.float32) / 255.0).reshape(-1, 3)
        arr_dir = np.asarray(im_dir.convert("RGB"), dtype=np.float32) / 255.0

    cfg = OCIO.Config.CreateRaw()
    ft = OCIO.FileTransform(str(cube_path), interpolation=OCIO.INTERP_LINEAR)
    proc = cfg.getProcessor(ft).getDefaultCPUProcessor()
    arr_lut = np.ascontiguousarray(arr_src, dtype=np.float32)
    proc.applyRGB(arr_lut)
    arr_lut = arr_lut.reshape(arr_dir.shape)

    mean_abs_err = float(np.mean(np.abs(arr_dir - arr_lut)))
    assert mean_abs_err < 0.008, f"Direct render vs 33^3 .cube LUT mismatch: {mean_abs_err}"


def test_post_effects_and_cli_grade(tmp_path: Path) -> None:
    src = _make_sample_image(tmp_path / "src.png")
    spec_path = tmp_path / "recipe.json"
    out_img = tmp_path / "cli_out.jpg"
    out_cube = tmp_path / "cli_out.cube"

    spec = {
        "nodes": [
            {"type": "wb", "temp_shift": 10.0},
            {"type": "hsl", "red": {"hue": 20, "sat": 10, "lum": 0}},
        ],
        "post_effects": {
            "vignette": {"amount": -0.25, "midpoint": 0.5, "feather": 0.5},
            "film_grain": {"amount": 0.06, "size": 1.5, "seed": 7},
        },
    }
    spec_path.write_text(json.dumps(spec), encoding="utf-8")

    rc = cli_main(
        ["grade", str(src), "--spec", str(spec_path), "--out", str(out_img), "--cube", str(out_cube)]
    )
    assert rc == 0
    assert out_img.exists() and out_cube.exists()
    cube_txt = out_cube.read_text(encoding="utf-8")
    assert "LUT_3D_SIZE 33" in cube_txt


def test_unclipped_linear_workspace_headroom_and_cube_metadata(tmp_path: Path) -> None:
    from ai_color_analyzer.color_math import convert_color_space
    from ai_color_analyzer.grader import apply_node_chain, export_cube_lut

    # Verify round-trip unclipped HDR headroom across DWG Intermediate and ACEScct
    hdr_in = np.array([[2.5, 1.2, 0.18]], dtype=np.float64)
    for space in ("dwg_intermediate", "acescct"):
        encoded = convert_color_space(hdr_in, "linear_srgb", space, clip_output=False)
        back = convert_color_space(encoded, space, "linear_srgb", clip_output=False)
        assert np.allclose(hdr_in, back, atol=1e-5)

    # Boost exposure +2 stops then recover -2 stops in linear_srgb; bright highlights (>1.0 after node 1) must not clip
    ramp = np.array([[0.2, 0.2, 0.2], [0.6, 0.6, 0.6], [0.9, 0.9, 0.9]], dtype=np.float32)
    nodes = [
        {"type": "primaries", "exposure": 2.0},
        {"type": "primaries", "exposure": -2.0},
    ]
    out = apply_node_chain(
        ramp,
        nodes,
        working_space="linear_srgb",
        input_space="linear_srgb",
        output_space="linear_srgb",
        clip_output=False,
    )
    assert np.allclose(out, ramp, atol=1e-4)

    # Verify explicit space metadata in exported .cube LUT header
    lut_path = tmp_path / "dwg_grade.cube"
    lut_res = export_cube_lut(
        lut_path,
        [{"type": "wb", "temp_shift": 10.0}],
        size=17,
        working_space="dwg_intermediate",
        input_space="dwg_intermediate",
        output_space="dwg_intermediate",
    )
    assert lut_res["input_space"] == "dwg_intermediate"
    cube_txt = lut_path.read_text(encoding="utf-8")
    assert "# INPUT_SPACE: dwg_intermediate" in cube_txt
    assert "# WORKING_SPACE: dwg_intermediate" in cube_txt
    assert "# OUTPUT_SPACE: dwg_intermediate" in cube_txt


def test_subtractive_density_cmy_and_acescct_lut(tmp_path: Path) -> None:
    from ai_color_analyzer.grader import apply_node_chain, export_cube_lut, grade_image

    # 1. Optical density darkens vivid colors without altering neutral gray
    pixels = np.array(
        [
            [0.18, 0.18, 0.18],  # pure neutral gray
            [0.75, 0.25, 0.04],  # vivid orange
        ],
        dtype=np.float32,
    )
    dense_out = apply_node_chain(
        pixels,
        [{"type": "subtractive", "density": 0.8}],
        working_space="linear_srgb",
        input_space="linear_srgb",
        output_space="linear_srgb",
        clip_output=False,
    )
    assert np.allclose(dense_out[0], pixels[0], atol=1e-6)  # Neutral gray invariance
    assert np.mean(dense_out[1]) < np.mean(pixels[1]) * 0.65  # Saturated color absorbs light

    # 2. CMY filtration & Cineon printer points in linear light
    pp_out = apply_node_chain(
        np.array([[0.25, 0.25, 0.25]], dtype=np.float32),
        [{"type": "subtractive", "printer_points": [12.0, 0.0, 0.0], "yellow": 1.0}],
        working_space="linear_srgb",
        input_space="linear_srgb",
        output_space="linear_srgb",
        clip_output=False,
    )
    # +12 R printer points => 2^1 = 2x R (0.5), G unchanged (0.25), +1 yellow filter => 2^-1 = 0.5x B (0.125)
    assert np.allclose(pp_out[0], [0.5, 0.25, 0.125], atol=1e-5)

    # 3. ACEScct end-to-end grading + .cube baking
    src = _make_sample_image(tmp_path / "src_acct.png")
    out_img = tmp_path / "graded_acct.jpg"
    out_cube = tmp_path / "grade_acct.cube"
    nodes = [
        {"type": "subtractive", "density": 0.45, "yellow": 0.15},
        {"type": "primaries", "contrast": 1.08},
    ]
    gr = grade_image(src, out_img, nodes, working_space="acescct")
    assert gr["working_space"] == "acescct"
    assert out_img.exists()

    lut = export_cube_lut(
        out_cube,
        nodes,
        size=17,
        working_space="acescct",
        input_space="srgb_display",
        output_space="srgb_display",
    )
    assert lut["working_space"] == "acescct"
    assert "# WORKING_SPACE: acescct" in out_cube.read_text(encoding="utf-8")


def test_soft_clip_aces2_and_grading_tone(tmp_path: Path) -> None:
    from ai_color_analyzer.grader import apply_node_chain, export_cube_lut

    # 1. C1 soft_clip shoulder & toe: midtones untouched, HDR highlights monotonic below ceil, blacks above floor
    ramp = np.array(
        [
            [-0.10, -0.10, -0.10],
            [0.00, 0.00, 0.00],
            [0.45, 0.45, 0.45],
            [0.90, 0.90, 0.90],
            [1.60, 1.60, 1.60],
            [3.00, 3.00, 3.00],
        ],
        dtype=np.float32,
    )
    sc_out = apply_node_chain(
        ramp,
        [{"type": "soft_clip", "high_knee": 0.68, "high_ceil": 0.88, "low_knee": 0.14, "low_floor": 0.025}],
        working_space="srgb_display",
        input_space="srgb_display",
        output_space="srgb_display",
        clip_output=False,
    )
    assert np.allclose(sc_out[2], ramp[2], atol=1e-6)  # Exact identity in midtones
    assert 0.025 < sc_out[0, 0] < sc_out[1, 0] < 0.14  # Soft toe lifts negative/zero above floor monotonically
    assert 0.68 < sc_out[3, 0] < sc_out[4, 0] < sc_out[5, 0] < 0.88  # HDR shoulder monotonic below 0.88

    # 2. OCIO GradingTone + ACES 2.0 tone_mapper + .cube baking
    hdr_ramp = np.array([[0.18, 0.18, 0.18], [1.5, 1.5, 1.5], [8.0, 8.0, 8.0]], dtype=np.float32)
    aces_out = apply_node_chain(
        hdr_ramp,
        [
            {"type": "grading_tone", "whites": {"master": 0.85, "start": 0.0, "width": 6.0}, "scontrast": 1.05},
            {"type": "soft_clip", "tone_mapper": "aces2", "high_knee": 0.72, "high_ceil": 0.90},
        ],
        working_space="linear_srgb",
        input_space="linear_srgb",
        output_space="srgb_display",
        clip_output=False,
    )
    assert 0.20 < aces_out[0, 0] < aces_out[1, 0] < aces_out[2, 0] <= 0.90

    lut_path = tmp_path / "aces2_softclip.cube"
    lut_res = export_cube_lut(
        lut_path,
        [{"type": "soft_clip", "tone_mapper": "aces2", "high_knee": 0.70, "high_ceil": 0.88, "low_knee": 0.12, "low_floor": 0.02}],
        size=17,
        working_space="linear_srgb",
        input_space="linear_srgb",
        output_space="srgb_display",
    )
    assert lut_res["entries"] == 17**3
    assert lut_path.exists()


def test_wide_gamut_aces_ap0_gamut_compression_and_16bit_tiff(tmp_path: Path) -> None:
    from ai_color_analyzer.color_math import compress_gamut_aces13, convert_color_space
    from ai_color_analyzer.grader import grade_image
    from ai_color_analyzer.media_io import load_image

    # 1. ACES AP0 and Display P3 HDR round-trips
    hdr_in = np.array([[2.2, 0.9, 0.18], [0.5, 0.5, 0.5]], dtype=np.float64)
    for sp in ("aces_ap0", "display_p3"):
        enc = convert_color_space(hdr_in, "linear_srgb", sp, clip_output=False)
        back = convert_color_space(enc, sp, "linear_srgb", clip_output=False)
        assert np.allclose(hdr_in, back, atol=1e-4)

    # 2. Hue-preserving gamut compression: interior colors untouched, out-of-gamut folded smoothly >= 0
    gamut_test = np.array([[0.50, 0.25, 0.12], [-0.25, 0.85, 0.04]], dtype=np.float32)
    comp = compress_gamut_aces13(gamut_test)
    assert np.allclose(comp[0], gamut_test[0], atol=1e-6)  # Interior color bit-exact
    assert comp[1].min() >= 0.0
    # Verify hue direction (G > B > R preserved smoothly without snapping G)
    assert comp[1, 1] > comp[1, 2] > comp[1, 0]

    # 3. 16-bit Display P3 TIFF export + 16-bit readback round-trip
    src = _make_sample_image(tmp_path / "src_p3.png")
    out_tiff = tmp_path / "out_p3_16bit.tiff"
    gr = grade_image(
        src,
        out_tiff,
        [{"type": "subtractive", "density": 0.35}],
        working_space="acescct",
        output_space="display_p3",
    )
    assert gr["bit_depth"] == 16
    assert gr["output_space"] == "display_p3"
    assert out_tiff.exists()

    reloaded, meta = load_image(out_tiff, max_dim=0, working_space="srgb_display", dtype=np.float32)
    assert meta["bit_depth"] == 16
    assert meta["original_mode"] == "RGB_16"
    assert meta["source_space"] == "display_p3"
    assert gr["icc_embedded"] is True
    assert reloaded.shape == (120, 160, 3)

    # Verify closed-loop analysis parity: Display P3 TIFF vs direct sRGB export must measure matching chromaticity
    out_srgb = tmp_path / "out_srgb.png"
    grade_image(
        src,
        out_srgb,
        [{"type": "subtractive", "density": 0.35}],
        working_space="acescct",
        output_space="srgb_display",
    )
    cie_p3 = analyze_image(out_tiff, sections=["scopes"])["scopes"]["cie_chromaticity"]["cie1931_xy_weighted_mean"]
    cie_srgb = analyze_image(out_srgb, sections=["scopes"])["scopes"]["cie_chromaticity"]["cie1931_xy_weighted_mean"]
    assert abs(cie_p3[0] - cie_srgb[0]) < 0.004
    assert abs(cie_p3[1] - cie_srgb[1]) < 0.004


def test_native_space_wb_subtractive_post_effects_and_bit_depth_guard(tmp_path: Path) -> None:
    import pytest
    from ai_color_analyzer.media_io import save_image

    # 1. Explicit bit_depth=16 on PNG/JPEG must fail loudly instead of silently truncating to 8-bit
    dummy = np.full((16, 16, 3), 0.5, dtype=np.float32)
    with pytest.raises(ValueError, match="16-bit output"):
        save_image(tmp_path / "bad16.png", dummy, bit_depth=16)

    # 2. Native-space WB & Subtractive keep neutral gray invariant across ACEScct and DWG
    from ai_color_analyzer.grader import apply_node_chain

    gray = np.full((4, 3), 0.45, dtype=np.float32)
    for ws in ("acescct", "dwg_intermediate"):
        res = apply_node_chain(
            gray,
            [
                {"type": "wb", "temp_shift": 0.0, "tint_shift": 0.0},
                {"type": "subtractive", "density": 0.9},
            ],
            working_space=ws,
            input_space=ws,
            output_space=ws,
            clip_output=False,
        )
        assert np.allclose(res, gray, atol=1e-5)

    # 3. Vignette post-effect produces consistent display darkening even when output_space="acescct"
    src = _make_sample_image(tmp_path / "src_post.png")
    out_srgb = tmp_path / "vig_srgb.png"
    out_acct = tmp_path / "vig_acct.png"
    nodes = [{"type": "primaries", "contrast": 1.05}]
    eff = {"vignette": {"amount": -0.35, "midpoint": 0.5, "feather": 0.5}}
    r_srgb = grade_image(src, out_srgb, nodes, working_space="srgb_display", output_space="srgb_display", post_effects=eff)
    r_acct = grade_image(src, out_acct, nodes, working_space="acescct", output_space="acescct", post_effects=eff)
    assert r_acct["file_output_space"] == "srgb_display"
    m_srgb = analyze_image(out_srgb, sections=["scopes"])["scopes"]["luma_waveform"]["mean_ire"]
    m_acct = analyze_image(out_acct, sections=["scopes"])["scopes"]["luma_waveform"]["mean_ire"]
    assert abs(m_srgb - m_acct) < 1.5
