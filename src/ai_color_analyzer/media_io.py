"""Unified full-resolution & camera RAW media loader shared across analyzer and grader."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import numpy as np
import rawpy
from PIL import Image, ImageOps

from .color_math import VALID_COLOR_SPACES, convert_color_space

RAW_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".3fr",
        ".arw",
        ".cr2",
        ".cr3",
        ".dcr",
        ".dng",
        ".erf",
        ".fff",
        ".iiq",
        ".kdc",
        ".mef",
        ".mos",
        ".mrw",
        ".nef",
        ".nrw",
        ".orf",
        ".pef",
        ".raf",
        ".raw",
        ".rw2",
        ".rwl",
        ".sr2",
        ".srf",
        ".srw",
        ".x3f",
    }
)


def is_raw_file(path: str | Path) -> bool:
    """Return True if file extension is a supported camera RAW format."""
    return Path(path).suffix.lower() in RAW_EXTENSIONS


def _downsample_float_rgb(arr: np.ndarray, max_dim: int) -> np.ndarray:
    """Area/bilinear-like float downsampling without dropping float precision."""
    h, w, _ = arr.shape
    if max_dim <= 0 or max(h, w) <= max_dim:
        return arr
    scale = max_dim / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    # Resize channel-by-channel using float32 Pillow ('F' mode) to preserve full precision
    channels = []
    for c in range(3):
        ch_img = Image.fromarray(arr[..., c].astype(np.float32), mode="F")
        ch_resized = ch_img.resize((new_w, new_h), Image.Resampling.BILINEAR)
        channels.append(np.asarray(ch_resized, dtype=arr.dtype))
    return np.stack(channels, axis=-1)


def load_image(
    image_path: str | Path,
    *,
    max_dim: int = 0,
    working_space: str = "srgb_display",
    dtype: Any = np.float64,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load raster or camera RAW image as a normalized float array (H, W, 3).

    Args:
        image_path: File path to PNG/JPEG/TIFF/WEBP or camera RAW (.dng/.cr2/.arw/.nef/...).
        max_dim: Optional max edge resize. Default 0 preserves 100% native pixels.
        working_space: Target array encoding: 'srgb_display' or 'linear_srgb'.
        dtype: Output numpy floating dtype (e.g. np.float64 or np.float32).
    """
    if working_space not in VALID_COLOR_SPACES:
        raise ValueError(f"Unsupported working_space={working_space!r}; choose from {VALID_COLOR_SPACES}")

    p = Path(image_path)
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {p}")

    raw_flag = is_raw_file(p)
    if raw_flag:
        with rawpy.imread(str(p)) as raw:
            rgb16 = raw.postprocess(
                use_camera_wb=True,
                no_auto_bright=True,
                output_bps=16,
                output_color=rawpy.ColorSpace.sRGB,
                gamma=(1, 1),
            )
        orig_h, orig_w, _ = rgb16.shape
        orig_mode = "RAW_16"
        source_space = "camera_raw_linear_srgb"
        bit_depth = 16
        arr = rgb16.astype(dtype) / 65535.0
        if max_dim > 0 and max(orig_w, orig_h) > max_dim:
            arr = _downsample_float_rgb(arr, max_dim)
        if working_space != "linear_srgb":
            arr = convert_color_space(arr, "linear_srgb", working_space, clip_output=(working_space == "srgb_display")).astype(dtype, copy=False)
    else:
        with Image.open(p) as img:
            img = ImageOps.exif_transpose(img)
            orig_w, orig_h = img.size
            orig_mode = img.mode
            rgb_img = img.convert("RGB")
            if max_dim > 0 and max(orig_w, orig_h) > max_dim:
                scale = max_dim / float(max(orig_w, orig_h))
                new_w = max(1, int(round(orig_w * scale)))
                new_h = max(1, int(round(orig_h * scale)))
                rgb_img = rgb_img.resize((new_w, new_h), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb_img, dtype=dtype) / 255.0
        source_space = "srgb_display"
        bit_depth = 8
        if working_space != "srgb_display":
            arr = convert_color_space(arr, "srgb_display", working_space, clip_output=False).astype(dtype, copy=False)

    new_h, new_w, _ = arr.shape
    meta = {
        "file_name": p.name,
        "file_path": str(p.resolve()),
        "is_raw": raw_flag,
        "bit_depth": bit_depth,
        "source_space": source_space,
        "working_space": working_space,
        "original_resolution": [int(orig_w), int(orig_h)],
        "original_mode": orig_mode,
        "analyzed_resolution": [int(new_w), int(new_h)],
        "pixel_count_analyzed": int(new_w * new_h),
    }
    return arr, meta


def make_preview_thumbnail_data_url(
    rgb_srgb: np.ndarray,
    *,
    max_edge: int = 560,
    quality: int = 85,
) -> str:
    """Create a compressed JPEG base64 data URL strictly for visual inspection / HTML report."""
    thumb_pil = Image.fromarray(np.clip(np.round(rgb_srgb * 255.0), 0, 255).astype(np.uint8))
    thumb_pil.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    thumb_pil.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
